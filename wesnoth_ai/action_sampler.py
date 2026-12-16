"""Sample an action from a model's output, and re-compute the same
action's log-prob / entropy under updated weights at training time.

Two public entry points for the two phases of a typical on-policy RL
loop:

- ``sample_action(encoded, output, game_state)`` — stochastic sampling
  during rollout. Returns a ``SampledAction`` carrying the action dict
  AND the slot indices we chose (actor_idx, target_idx, weapon_idx).
  Intended to be called under ``torch.no_grad()`` — doesn't build a
  retained graph.

- ``reforward_logprob_entropy(encoded, output, game_state, actor_idx,
  target_idx, weapon_idx)`` — at training time, given stored indices,
  build grad-tracked log_prob and entropy tensors for the action we
  took, using the CURRENT model logits. This is the crucial trick
  that lets the trainer re-do the forward pass (with grads) without
  keeping thousands of forward graphs in memory across rollouts.

Masking rules (shared between the two paths):
  - Actor must be our side's (unit or recruit) or end_turn.
  - Actors with NO valid targets (e.g. a unit with 0 moves and
    has_attacked, or a recruit when leader isn't on a keep) are
    masked out. This is required for correctness — sampling an
    all-invalid actor would make every action a no-op.
  - Target hex mask per actor:
      * Unit actor MOVE: TRUE single-turn reachability from the
        acting side's observable state, the Rust core's reach rows
        (`observe(reach=True)`, the planner `tools/pathfind_sim`
        routes with): terrain costs, visible-enemy blocking + ZoC,
        ally pass-through.
        Landing hexes exclude visibly-occupied ones; hexes under
        HIDDEN units stay offered (a human could order that move
        too -- the sim resolves it with Wesnoth's blocked/ambush
        semantics).
      * Unit actor ATTACK: the attackable enemies on the hexes that
        touch the unit's own (no attack from a distance since
        2026-11-24).
      * Recruit actor: BFS from leader's keep through connected
        castle/keep hexes; targets are empty hexes in that network.
        Leader must be on a keep for any recruit to be valid.
      * End-turn: no target sampled; always legal.
    Contract (2026-07-17): the mask offers exactly what a HUMAN
    could attempt through the same fog -- everything it marks
    invalid is truly unorderable, and everything it offers, the sim
    can route (same planner, same observable state). Residual
    god-view divergence (hidden blockers/ambushers) resolves at
    execution, Wesnoth-faithfully, never by burning the turn.
  - Weapon index is capped to the attacker's actual attack count.

Computing the masks is deterministic in game_state, so both paths
(sampling and re-forward) rebuild them rather than storing them in
the Transition. Cost is ~0.1-1ms per decision with the vectorized
numpy helper below — see profile for current numbers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import os

import numpy as np
import torch
import torch.nn.functional as F

from wesnoth_ai.classes import GameState, Position, Unit
from wesnoth_ai.encoder import EncodedState
from wesnoth_ai.model import ActorKind, ModelOutput


log = logging.getLogger("action_sampler")


# Safer-than-torch.inf fill for "this slot is invalid". -inf sometimes
# produces NaNs in downstream softmax under pathological conditions.
_NEG_INF = -1e9


def _sample_from_logits(logits: torch.Tensor) -> int:
    """Draw one sample from a 1-D logits tensor via Gumbel-max.

    Avoids torch.distributions.Categorical.sample() because some
    backends (notably torch-directml's RX-6600 path) don't implement
    the multinomial/scatter ops Categorical uses. Gumbel-max is
    `argmax(logits + Gumbel(0,1))` and lands on the same distribution
    using only basic elementwise ops + argmax.
    """
    # Gumbel(0,1): -log(-log(U)) where U ~ Uniform(0,1).
    u = torch.rand_like(logits).clamp_(min=1e-9, max=1.0 - 1e-9)
    gumbel = -torch.log(-torch.log(u))
    return int((logits + gumbel).argmax().item())


def _logprob_entropy_1d(logits: torch.Tensor, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (log_prob, entropy) for a categorical over a 1-D logits
    vector, using only log_softmax + gather + elementwise ops. No
    scatter, no multinomial — DirectML-friendly."""
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    idx_t = torch.tensor(idx, device=logits.device, dtype=torch.long)
    log_prob = log_probs.gather(0, idx_t.unsqueeze(0)).squeeze(0)
    entropy = -(probs * log_probs).sum()
    return log_prob, entropy


@dataclass
class ActionPriors:
    """Legality-masked, normalized action priors for MCTS / PUCT.

    Shapes (batch dim = 1):
      A = num_units + num_recruits + 1       (actor slots)
      H = num_hex_tokens
      T = UnitActionType.COUNT (= 2: ATTACK, MOVE)
      W = MAX_ATTACKS

    Each conditional sums to 1 over its legal support, with mass on
    illegal actions exactly 0. For non-UNIT actors, `type_`,
    `target_attack`, and `target_move` are all-zero (those dims
    are undefined for RECRUIT / END_TURN). For non-RECRUIT actors,
    `target_recruit` is all-zero. For non-UNIT actors, `weapon` is
    all-zero. Degenerate rows (no legal options for a conditional)
    are also zero rather than NaN.

    PUCT consumes these as a factored joint:
      P(end_turn)              = actor[0, A-1]
      P(unit u attacks h, w)   = actor[0, u] * type_[0, u, ATTACK]
                                 * target_attack[0, u, h]
                                 * weapon[0, u, w]
      P(unit u moves to h)     = actor[0, u] * type_[0, u, MOVE]
                                 * target_move[0, u, h]
      P(recruit slot r at h)   = actor[0, U+r] * target_recruit[0, U+r, h]

    `masks` is the underlying LegalityMasks.
    """
    actor:          torch.Tensor   # [1, A]
    type_:          torch.Tensor   # [1, A, T]
    target_attack:  torch.Tensor   # [1, A, H]
    target_move:    torch.Tensor   # [1, A, H]
    target_recruit: torch.Tensor   # [1, A, H]
    weapon:         torch.Tensor   # [1, A, W]
    value:          torch.Tensor   # [1, 1]
    masks:          "LegalityMasks"


@dataclass
class SampledAction:
    """What sample_action returns.

    `action` is the internal-format dict (0-indexed Positions) that
    game_manager hands to Lua. The `*_idx` fields record which slot
    of each distribution we drew from — the trainer replays these to
    compute the grad-enabled log_prob at training time.
    """
    action:      Dict
    actor_idx:   int
    type_idx:    Optional[int]   # None unless actor is UNIT (then ATTACK/MOVE)
    target_idx:  Optional[int]   # None iff action.type == 'end_turn'
    weapon_idx:  Optional[int]   # None unless action.type == 'attack'
    value_est:   float           # pooled from output.value; debug/logging


# ---------------------------------------------------------------------
# Sampling (no grads expected)
# ---------------------------------------------------------------------

def sample_action(
    encoded:    EncodedState,
    output:     ModelOutput,
    game_state: GameState,
) -> SampledAction:
    """Stochastic sampling. Caller should be in torch.no_grad context
    to avoid retaining the forward graph — this function only reads
    logits and samples indices.

    Chain (for UNIT actors): actor -> type (ATTACK/MOVE) -> target.
    For RECRUIT: actor -> target (recruit hex). For END_TURN: actor.

    The type sample uses `output.type_logits[actor]` masked by
    `masks.type_valid[actor]`; the target sample uses the
    type-conditional mask (`target_valid_attack` or
    `target_valid_move`). This separates "should I attack at all?"
    from "if I'm attacking, where?", giving cleaner PUCT priors and
    cleaner supervised CE.
    """
    from wesnoth_ai.model import UnitActionType

    value_est = float(output.value.squeeze().item())

    masks = _build_legality_masks(encoded, game_state)

    actor_logits = _masked_actor_logits(encoded, output, masks.actor_valid)
    actor_idx = _sample_from_logits(actor_logits.squeeze(0))

    kind = int(output.actor_kind[0, actor_idx].item())

    if kind == ActorKind.END_TURN:
        return SampledAction(
            action={'type': 'end_turn'},
            actor_idx=actor_idx, type_idx=None,
            target_idx=None, weapon_idx=None,
            value_est=value_est,
        )

    if kind == ActorKind.RECRUIT:
        # Recruit: no type sample (type is implicit). Sample target
        # from the union mask (recruit-hex network).
        target_logits = _masked_target_logits(output, masks.target_valid, actor_idx)
        if target_logits.numel() == 0:
            return SampledAction(
                action={'type': 'end_turn'},
                actor_idx=actor_idx, type_idx=None,
                target_idx=None, weapon_idx=None,
                value_est=value_est,
            )
        target_idx = _sample_from_logits(target_logits)
        target_pos = encoded.hex_positions[target_idx]
        recruit_type = encoded.recruit_types[actor_idx - output.num_units]
        return SampledAction(
            action={
                'type':       'recruit',
                'unit_type':  recruit_type,
                'target_hex': target_pos,
            },
            actor_idx=actor_idx, type_idx=None,
            target_idx=target_idx, weapon_idx=None,
            value_est=value_est,
        )

    # ActorKind.UNIT: type -> target (with type-conditional mask)
    # -> weapon (only for ATTACK).
    type_logits = _masked_type_logits(output, masks.type_valid, actor_idx)
    if type_logits.numel() == 0 or torch.isinf(type_logits).all():
        # No legal type for this unit (shouldn't happen since
        # actor_valid already gates on that, but guard against
        # empty distributions). Fall through to end_turn.
        return SampledAction(
            action={'type': 'end_turn'},
            actor_idx=actor_idx, type_idx=None,
            target_idx=None, weapon_idx=None,
            value_est=value_est,
        )
    type_idx = _sample_from_logits(type_logits)

    # Pick the type-conditional target mask.
    if type_idx == UnitActionType.ATTACK:
        type_target_row = masks.target_valid_attack[actor_idx]
    else:
        type_target_row = masks.target_valid_move[actor_idx]
    target_logits = _masked_target_logits_from_row(output, type_target_row, actor_idx)
    if target_logits.numel() == 0:
        return SampledAction(
            action={'type': 'end_turn'},
            actor_idx=actor_idx, type_idx=type_idx,
            target_idx=None, weapon_idx=None,
            value_est=value_est,
        )
    target_idx = _sample_from_logits(target_logits)
    target_pos = encoded.hex_positions[target_idx]
    unit_pos = encoded.unit_positions[actor_idx]

    if type_idx == UnitActionType.MOVE:
        return SampledAction(
            action={'type': 'move',
                    'start_hex': unit_pos,
                    'target_hex': target_pos},
            actor_idx=actor_idx, type_idx=type_idx,
            target_idx=target_idx, weapon_idx=None,
            value_est=value_est,
        )

    # ATTACK: pick a weapon.
    unit_id = encoded.unit_ids[actor_idx]
    attacker = _unit_by_id(game_state, unit_id)
    num_attacks = len(attacker.attacks) if attacker else 0
    if num_attacks == 0:
        # Shouldn't happen (mask gated on attackability via
        # has_attacked + adjacency), but degrade safely to end_turn
        # rather than emit an attack with no weapon.
        return SampledAction(
            action={'type': 'end_turn'},
            actor_idx=actor_idx, type_idx=type_idx,
            target_idx=None, weapon_idx=None,
            value_est=value_est,
        )
    weapon_logits = _masked_weapon_logits(output, actor_idx, num_attacks, target_idx)
    weapon_idx = _sample_from_logits(weapon_logits)
    return SampledAction(
        action={
            'type':         'attack',
            'start_hex':    unit_pos,
            'target_hex':   target_pos,
            'attack_index': weapon_idx,
        },
        actor_idx=actor_idx, type_idx=type_idx,
        target_idx=target_idx, weapon_idx=weapon_idx,
        value_est=value_est,
    )


# ---------------------------------------------------------------------
# Re-forward: grad-enabled log_prob / entropy for a stored action
# ---------------------------------------------------------------------

def reforward_logprob_entropy(
    encoded:    EncodedState,
    output:     ModelOutput,
    game_state: GameState,
    *,
    actor_idx:  int,
    target_idx: Optional[int],
    weapon_idx: Optional[int],
    type_idx:   Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Given stored action indices, compute (log_prob, entropy) as
    scalar grad-enabled tensors. The trainer sums these across a
    batch to form the policy-gradient loss.

    Chain (must mirror `sample_action`):
        actor -> [type if UNIT] -> target -> [weapon if ATTACK]

    `type_idx` is None for non-UNIT actors (recruit / end_turn) and
    for legacy callers that pre-date the type head; in both cases
    we fall back to the old chain-rule (actor -> target -> weapon)
    so transitions stored before this change keep training without
    re-collection. Once new transitions land, type_idx is non-None
    for unit actions.

    Must be called with grads enabled (normal mode, NOT under no_grad).
    """
    from wesnoth_ai.model import UnitActionType

    masks = _build_legality_masks(encoded, game_state)

    actor_logits = _masked_actor_logits(encoded, output, masks.actor_valid)
    log_prob, entropy = _logprob_entropy_1d(actor_logits.squeeze(0), actor_idx)

    if target_idx is None:
        return log_prob, entropy

    # Type term -- only for UNIT actors with a stored type_idx.
    is_unit_actor = actor_idx < output.num_units
    if is_unit_actor and type_idx is not None:
        type_logits = _masked_type_logits(output, masks.type_valid, actor_idx)
        lp_type, ent_type = _logprob_entropy_1d(type_logits, type_idx)
        log_prob = log_prob + lp_type
        entropy  = entropy  + ent_type

        # Target term: type-conditional mask.
        if type_idx == UnitActionType.ATTACK:
            row = masks.target_valid_attack[actor_idx]
        else:
            row = masks.target_valid_move[actor_idx]
        target_logits = _masked_target_logits_from_row(output, row, actor_idx)
    else:
        # Recruit / end_turn / legacy transitions: use the union mask.
        target_logits = _masked_target_logits(output, masks.target_valid, actor_idx)
    lp_t, ent_t = _logprob_entropy_1d(target_logits, target_idx)
    log_prob = log_prob + lp_t
    entropy = entropy + ent_t

    if weapon_idx is None:
        return log_prob, entropy

    # Defensive bounds check: `encoded.unit_ids` indexes only the on-
    # board unit slots (length = output.num_units). Recruit slots use
    # `actor_idx >= num_units` and `encoded.recruit_types[actor_idx -
    # num_units]` instead. Today the `weapon_idx is None` short-circuit
    # above catches recruit actions (they have no weapon), but a future
    # change that gives recruits a weapon idx would IndexError here.
    # Bail safely with the partial log_prob/entropy we already have so
    # the trainer's loss accumulator stays well-defined.
    if actor_idx >= len(encoded.unit_ids):
        log.debug(
            f"reforward: actor_idx={actor_idx} is a recruit slot but "
            f"weapon_idx={weapon_idx} is set; skipping weapon term")
        return log_prob, entropy

    # Weapon mask needs the attacker's actual attack count — same as
    # at sampling time. We look up the unit by its slot index (which
    # indexes into encoded.unit_ids).
    unit_id = encoded.unit_ids[actor_idx]
    attacker = _unit_by_id(game_state, unit_id)
    num_attacks = len(attacker.attacks) if attacker else 0
    if num_attacks == 0:
        # Shouldn't happen if collection was consistent with state;
        # bail with current log_prob/entropy rather than failing loudly.
        return log_prob, entropy

    weapon_logits = _masked_weapon_logits(output, actor_idx, num_attacks, target_idx)
    lp_w, ent_w = _logprob_entropy_1d(weapon_logits, weapon_idx)
    log_prob = log_prob + lp_w
    entropy = entropy + ent_w
    return log_prob, entropy


# ---------------------------------------------------------------------
# MCTS expansion: enumerate every legal action with its prior
# ---------------------------------------------------------------------
# The single-action sampler (`sample_action`) is fine for REINFORCE,
# but MCTS-PUCT needs the FULL prior distribution over the legal
# action set: per node expansion, `argmax(Q + cpuct*P*sqrt(N)/(1+n))`
# scores every legal child, and visit-count training distills `P`
# back from the search's empirical distribution.
#
# The factorization is:
#   P(action) = P(actor) * P(target | actor) [* P(weapon | actor) for attacks]
# All three factors come from masked softmaxes (same masks the
# sampler uses, so legality is consistent between sampling and MCTS
# expansion).

@dataclass(slots=True)
class LegalActionPrior:
    """One element of the MCTS expansion list. `prior` is the joint
    probability under the current policy; the trainer's distillation
    target replaces it with MCTS visit counts at training time.

    `actor_idx / type_idx / target_idx / weapon_idx` are the same
    indices the REINFORCE trainer uses via
    `reforward_logprob_entropy`, so MCTS + REINFORCE can share
    trainer code without re-deriving them. `type_idx` is the
    UnitActionType (ATTACK / MOVE) for unit actors; None for
    recruit / end_turn."""
    action:     Dict
    prior:      float
    actor_idx:  int
    target_idx: Optional[int]
    weapon_idx: Optional[int]
    type_idx:   Optional[int] = None


# Set WESNOTH_ENUM_REFERENCE=1 to route enumeration through the
# per-actor loop implementation (the differential oracle for the
# vectorized path; 2026-09-04 baseline: 6.9 ms per decision, the
# largest Python cost outside the network).
_ENUM_REFERENCE = os.environ.get("WESNOTH_ENUM_REFERENCE", "") not in ("", "0")


def enumerate_legal_actions_with_priors(
    encoded:    EncodedState,
    output:     ModelOutput,
    game_state: GameState,
) -> List[LegalActionPrior]:
    """Enumerate every legal action with its joint prior under the
    model's chain rule (see `_enumerate_legal_actions_reference` for
    the rule; this is the vectorized implementation of it).

    Same list, same order, same priors as the reference: actors in
    slot order; for a unit actor its attack actions (targets in hex
    order, weapons inner) then its move actions; recruit actors by
    target hex; end_turn last. Priors are products of the same
    float32 softmax outputs. Caller MUST be in `torch.no_grad()`.
    """
    compact = getattr(output, "legal_compact", None)
    if compact is not None:
        from wesnoth_ai.server_priors import unpack_compact
        return unpack_compact(compact, encoded)
    if _ENUM_REFERENCE:
        return _enumerate_legal_actions_reference(encoded, output, game_state)
    from wesnoth_ai.model import UnitActionType

    masks = _build_legality_masks(encoded, game_state)
    actor_logits = _masked_actor_logits(encoded, output, masks.actor_valid)
    actor_p = F.softmax(actor_logits.squeeze(0), dim=-1)
    p_actor = actor_p.detach().cpu().numpy().astype(np.float64)
    A = p_actor.shape[0]
    U = output.num_units
    R = output.num_recruits
    actor_kind = output.actor_kind[0].detach().cpu().numpy()
    actor_valid = masks.actor_valid[0].detach().cpu().numpy()
    live = (actor_valid != 0.0) & (p_actor > 0.0)
    if not live.any():
        return []
    hex_positions = encoded.hex_positions
    out: List[LegalActionPrior] = []

    # ----- unit actors: type, weapon and target rows in one shot -----
    unit_rows = [a for a in range(U) if live[a] and actor_kind[a] == ActorKind.UNIT]
    if unit_rows:
        idx = torch.as_tensor(unit_rows, dtype=torch.long,
                              device=output.type_logits.device)
        type_logits = output.type_logits[0].index_select(0, idx)
        type_mask = masks.type_valid[0].index_select(0, idx)
        type_p = F.softmax(type_logits.masked_fill(type_mask == 0, _NEG_INF),
                           dim=-1).detach().cpu().numpy().astype(np.float64)
        tgt = output.target_logits[0].index_select(0, idx)          # [n, H]
        atk_mask = masks.target_valid_attack.index_select(0, idx)
        mv_mask = masks.target_valid_move.index_select(0, idx)
        atk_logits = tgt.masked_fill(atk_mask == 0, _NEG_INF)
        mv_logits = tgt.masked_fill(mv_mask == 0, _NEG_INF)
        atk_p = F.softmax(atk_logits, dim=-1).detach().cpu().numpy().astype(np.float64)
        mv_p = F.softmax(mv_logits, dim=-1).detach().cpu().numpy().astype(np.float64)
        by_id = {u.id: u for u in game_state.map.units}
        n_attacks = []
        for a in unit_rows:
            attacker = by_id.get(encoded.unit_ids[a])
            n_attacks.append(len(attacker.attacks) if attacker else 0)
        per_target = getattr(output, "weapon_q", None) is not None
        if not per_target:
            W = output.weapon_logits.shape[-1]
            wl = output.weapon_logits[0].index_select(0, idx).clone()     # [n, W]
            slot = torch.arange(W, device=wl.device).unsqueeze(0)
            n_att_t = torch.as_tensor(n_attacks, device=wl.device).unsqueeze(1)
            wl = wl.masked_fill(slot >= n_att_t, _NEG_INF)
            weapon_p = F.softmax(wl, dim=-1).detach().cpu().numpy().astype(np.float64)

        for r, a in enumerate(unit_rows):
            pa = p_actor[a]
            unit_pos = encoded.unit_positions[a]
            p_attack = type_p[r, UnitActionType.ATTACK]
            n_att = n_attacks[r]
            if p_attack > 0.0 and n_att > 0:
                base = pa * p_attack
                if not per_target:
                    wp = weapon_p[r, :n_att]
                    w_idx = np.nonzero(wp > 0.0)[0]
                for h in np.nonzero(atk_p[r] > 0.0)[0]:
                    target_pos = hex_positions[h]
                    joint = base * atk_p[r, h]
                    if per_target:
                        # The weapon's law for this target; every slot the
                        # unit has is an entry (server_priors.priors_outputs).
                        wp = F.softmax(_masked_weapon_logits(output, a, n_att, int(h)), dim=-1
                                       ).detach().cpu().numpy().astype(np.float64)[:n_att]
                        w_idx = range(n_att)
                    for w in w_idx:
                        out.append(LegalActionPrior(
                            action={"type": "attack", "start_hex": unit_pos,
                                    "target_hex": target_pos,
                                    "attack_index": int(w)},
                            prior=float(joint * wp[w]),
                            actor_idx=a, target_idx=int(h), weapon_idx=int(w),
                            type_idx=UnitActionType.ATTACK))
            p_move = type_p[r, UnitActionType.MOVE]
            if p_move > 0.0:
                base = pa * p_move
                for h in np.nonzero(mv_p[r] > 0.0)[0]:
                    out.append(LegalActionPrior(
                        action={"type": "move", "start_hex": unit_pos,
                                "target_hex": hex_positions[h]},
                        prior=float(base * mv_p[r, h]),
                        actor_idx=a, target_idx=int(h), weapon_idx=None,
                        type_idx=UnitActionType.MOVE))
            # Reference ordering: a recruit or end_turn slot never sits
            # between two unit slots, so per-actor emission matches it.

    # ----- recruit actors -------------------------------------------
    rec_rows = [a for a in range(U, U + R) if live[a] and actor_kind[a] == ActorKind.RECRUIT]
    if rec_rows:
        idx = torch.as_tensor(rec_rows, dtype=torch.long,
                              device=output.target_logits.device)
        rows = output.target_logits[0].index_select(0, idx)
        rmask = masks.target_valid.index_select(0, idx)
        rec_p = F.softmax(rows.masked_fill(rmask == 0, _NEG_INF),
                          dim=-1).detach().cpu().numpy().astype(np.float64)
        for r, a in enumerate(rec_rows):
            recruit_type = encoded.recruit_types[a - U]
            pa = p_actor[a]
            for h in np.nonzero(rec_p[r] > 0.0)[0]:
                out.append(LegalActionPrior(
                    action={"type": "recruit", "unit_type": recruit_type,
                            "target_hex": hex_positions[h]},
                    prior=float(pa * rec_p[r, h]),
                    actor_idx=a, target_idx=int(h), weapon_idx=None,
                    type_idx=None))

    # ----- end_turn (always the last slot) ---------------------------
    a = A - 1
    if live[a] and actor_kind[a] == ActorKind.END_TURN:
        out.append(LegalActionPrior(
            action={"type": "end_turn"}, prior=float(p_actor[a]),
            actor_idx=a, target_idx=None, weapon_idx=None, type_idx=None))
    return out


def _enumerate_legal_actions_reference(
    encoded:    EncodedState,
    output:     ModelOutput,
    game_state: GameState,
) -> List[LegalActionPrior]:
    """Per-actor loop enumeration (the reference implementation and
    the differential oracle for the vectorized path above). Every
    legal action with its joint prior under the model's chain rule:

      P(action) = P(actor)
                * P(type | actor)        # only for UNIT actors
                * P(target | actor, type)
                * P(weapon | actor)      # only for ATTACK

    For RECRUIT actors: P(actor) * P(target | actor) (no type, no weapon).
    For END_TURN: just P(actor).

    Caller MUST be in `torch.no_grad()` (inference-only path).

    Priors over the returned list sum to ~1; MCTS treats them as a
    normalized probability distribution.
    """
    from wesnoth_ai.model import UnitActionType

    masks = _build_legality_masks(encoded, game_state)
    actor_logits = _masked_actor_logits(encoded, output, masks.actor_valid)
    actor_p = F.softmax(actor_logits.squeeze(0), dim=-1)  # [A]
    A = actor_p.shape[0]

    actor_kind = output.actor_kind[0]      # [A] long
    num_units = output.num_units
    actor_valid_row = masks.actor_valid[0]   # [A] float

    # Bulk-copy the per-actor tensors to Python lists ONCE. Reading
    # tensor elements one at a time inside the loops below
    # (`t[i].item()`) costs a tensor-index op + a device sync per
    # element; profiling (2026-06-11, MCTS @25 sims) showed 4.28M
    # `.item()` calls eating ~13% of search wall-clock and the
    # surrounding tensor indexing far more -- enumeration was 2.6x
    # the model forward. `.tolist()` is one bulk transfer.
    actor_p_l     = actor_p.tolist()
    actor_kind_l  = actor_kind.tolist()
    actor_valid_l = actor_valid_row.tolist()

    out: List[LegalActionPrior] = []
    for actor_idx in range(A):
        # Skip actors the legality mask filtered out -- their masked
        # logit was -inf, so their softmax probability is 0 too. The
        # explicit skip is just to avoid the per-target inner loop.
        if actor_valid_l[actor_idx] == 0.0:
            continue
        p_actor = actor_p_l[actor_idx]
        if p_actor <= 0.0:
            continue
        kind = int(actor_kind_l[actor_idx])

        if kind == ActorKind.END_TURN:
            out.append(LegalActionPrior(
                action={"type": "end_turn"},
                prior=p_actor,
                actor_idx=actor_idx, target_idx=None, weapon_idx=None,
                type_idx=None,
            ))
            continue

        if kind == ActorKind.RECRUIT:
            target_logits = _masked_target_logits(output, masks.target_valid, actor_idx)
            if target_logits.numel() == 0:
                continue
            target_p = F.softmax(target_logits, dim=-1)  # [H]
            recruit_type = encoded.recruit_types[actor_idx - num_units]
            for target_idx, p_t in enumerate(target_p.tolist()):
                if p_t <= 0.0:
                    continue
                target_pos = encoded.hex_positions[target_idx]
                out.append(LegalActionPrior(
                    action={
                        "type": "recruit",
                        "unit_type": recruit_type,
                        "target_hex": target_pos,
                    },
                    prior=p_actor * p_t,
                    actor_idx=actor_idx, target_idx=target_idx,
                    weapon_idx=None, type_idx=None,
                ))
            continue

        # ActorKind.UNIT: chain over (type, target, [weapon]).
        unit_pos = encoded.unit_positions[actor_idx]
        unit_id  = encoded.unit_ids[actor_idx]
        attacker = _unit_by_id(game_state, unit_id)
        num_attacks = len(attacker.attacks) if attacker else 0

        # Type distribution.
        type_logits = _masked_type_logits(output, masks.type_valid, actor_idx)
        if type_logits.numel() == 0:
            continue
        type_p = F.softmax(type_logits, dim=-1).tolist()  # [T]

        # Pre-compute weapon distribution once for this unit (used
        # for all ATTACK targets).
        per_target = getattr(output, "weapon_q", None) is not None
        weapon_p = None
        if num_attacks > 0 and not per_target:
            weapon_logits = _masked_weapon_logits(output, actor_idx, num_attacks)
            weapon_p = F.softmax(weapon_logits, dim=-1).tolist()

        # ATTACK branch.
        p_attack = type_p[UnitActionType.ATTACK]
        if p_attack > 0.0 and num_attacks > 0:
            attack_target_logits = _masked_target_logits_from_row(
                output, masks.target_valid_attack[actor_idx], actor_idx)
            if attack_target_logits.numel() > 0:
                attack_target_p = F.softmax(attack_target_logits, dim=-1)
                for target_idx, p_t in enumerate(attack_target_p.tolist()):
                    if p_t <= 0.0:
                        continue
                    target_pos = encoded.hex_positions[target_idx]
                    joint_atype = p_actor * p_attack * p_t
                    if per_target:
                        weapon_p = F.softmax(_masked_weapon_logits(
                            output, actor_idx, num_attacks, target_idx), dim=-1).tolist()
                    for weapon_idx in range(num_attacks):
                        p_w = weapon_p[weapon_idx]
                        if p_w <= 0.0 and not per_target:
                            continue
                        out.append(LegalActionPrior(
                            action={
                                "type":         "attack",
                                "start_hex":    unit_pos,
                                "target_hex":   target_pos,
                                "attack_index": weapon_idx,
                            },
                            prior=joint_atype * p_w,
                            actor_idx=actor_idx,
                            target_idx=target_idx,
                            weapon_idx=weapon_idx,
                            type_idx=UnitActionType.ATTACK,
                        ))

        # MOVE branch.
        p_move = type_p[UnitActionType.MOVE]
        if p_move > 0.0:
            move_target_logits = _masked_target_logits_from_row(
                output, masks.target_valid_move[actor_idx], actor_idx)
            if move_target_logits.numel() > 0:
                move_target_p = F.softmax(move_target_logits, dim=-1)
                for target_idx, p_t in enumerate(move_target_p.tolist()):
                    if p_t <= 0.0:
                        continue
                    target_pos = encoded.hex_positions[target_idx]
                    out.append(LegalActionPrior(
                        action={
                            "type":       "move",
                            "start_hex":  unit_pos,
                            "target_hex": target_pos,
                        },
                        prior=p_actor * p_move * p_t,
                        actor_idx=actor_idx,
                        target_idx=target_idx, weapon_idx=None,
                        type_idx=UnitActionType.MOVE,
                    ))
    return out


# ---------------------------------------------------------------------
# Helpers (shared by sample + reforward)
# ---------------------------------------------------------------------

def _masked_actor_logits(
    encoded: EncodedState,
    output: ModelOutput,
    actor_valid: torch.Tensor,
) -> torch.Tensor:
    """Mask actor logits by both side-ownership and legality.

    `actor_valid` is [1, A] with 1 = this actor can produce at least one
    valid action. Combined with the ownership mask so only OUR actors
    with a valid target survive. End_turn is always both.
    """
    device = output.actor_logits.device
    ownership = torch.cat([
        encoded.unit_is_ours,     # [1, U]
        encoded.recruit_is_ours,  # [1, R]
        torch.ones(1, 1, device=device),  # end_turn always ours
    ], dim=1)
    mask = ownership * actor_valid
    return output.actor_logits.masked_fill(mask == 0, _NEG_INF)


def _masked_type_logits(
    output: ModelOutput,
    type_valid: torch.Tensor,    # [1, A, T] float
    actor_idx: int,
) -> torch.Tensor:
    """Pull `output.type_logits[actor]` and mask types whose
    legality bit is zero. Returns [T] tensor; if every type is
    masked off, returns the unmasked row (caller should treat
    that as a degenerate state and degrade gracefully)."""
    row = output.type_logits[0, actor_idx]   # [T]
    if row.numel() == 0:
        return row
    mask = type_valid[0, actor_idx]          # [T]
    if mask.sum().item() == 0:
        return row
    return row.masked_fill(mask == 0, _NEG_INF)


def _masked_target_logits_from_row(
    output: ModelOutput,
    target_valid_row: torch.Tensor,    # [H] float for ONE actor
    actor_idx: int,
) -> torch.Tensor:
    """Variant of `_masked_target_logits` that takes a pre-sliced
    [H] row instead of the full [A, H] tensor. Used by the new
    type-conditional sampling path where we choose between
    `target_valid_attack[actor]` and `target_valid_move[actor]`
    BEFORE the masked logit comes out."""
    row = output.target_logits[0, actor_idx]  # [H]
    if row.numel() == 0:
        return row
    if target_valid_row.sum().item() == 0:
        return row
    return row.masked_fill(target_valid_row == 0, _NEG_INF)


def _masked_target_logits(
    output: ModelOutput,
    target_valid: torch.Tensor,
    actor_idx: int,
) -> torch.Tensor:
    """Pull the target-logit row for `actor_idx` and mask invalid hexes.

    target_valid is [A, H]. If the row is all-zero (shouldn't happen
    because _masked_actor_logits already filtered out such actors),
    we return the unmasked logits to keep sampling well-defined.
    """
    row = output.target_logits[0, actor_idx]  # [H]
    if row.numel() == 0:
        return row
    mask = target_valid[actor_idx]  # [H] float
    if mask.sum().item() == 0:
        # No valid targets for this actor — shouldn't reach here because
        # actor masking would have zeroed the actor's probability. Falling
        # back to unmasked avoids a zero-probability Categorical.
        return row
    return row.masked_fill(mask == 0, _NEG_INF)


def _masked_weapon_logits(
    output: ModelOutput, actor_idx: int, num_attacks: int, target_idx: Optional[int] = None,
) -> torch.Tensor:
    """The actor's weapon scores, the slots past its attack count masked.
    A network whose weapon score reads the target needs `target_idx`, the
    hex token attacked (model_output.weapon_logits_for)."""
    if getattr(output, "weapon_q", None) is not None:
        if target_idx is None:
            raise ValueError("this network scores a weapon for a target: the caller must name the hex attacked")
        from wesnoth_ai.model_output import weapon_logits_for
        device = output.weapon_q.device
        at = [torch.tensor(v, device=device) for v in (0, actor_idx, target_idx)]
        weapons = weapon_logits_for(output, *at).to(output.weapon_actor_logits.dtype).clone()
    else:
        weapons = output.weapon_logits[0, actor_idx].clone()
    if num_attacks < weapons.shape[0]:
        weapons[num_attacks:] = _NEG_INF
    return weapons


def _safe_softmax(logits: torch.Tensor, dim: int) -> torch.Tensor:
    """Softmax that returns 0 for slices with no legal entries.

    Without this:
      - All entries == -inf -> softmax NaN
      - All entries == _NEG_INF (-1e9) -> softmax uniform (= wrong:
        every entry is "equally illegal", but the right answer is
        zero mass everywhere)

    Detect the all-masked case by checking if the max of the slice
    is below a threshold real logits won't reach (-1e8 << -1e9 won't
    happen organically) and zero those slices' outputs. Partially-
    masked slices (some entries at _NEG_INF, others real) work
    correctly under plain softmax because exp(-1e9) ≈ 0."""
    max_v = logits.max(dim=dim, keepdim=True).values
    has_legal = (max_v > -1e8).to(logits.dtype)
    p = F.softmax(logits, dim=dim)
    p = torch.where(torch.isnan(p), torch.zeros_like(p), p)
    return p * has_legal


def _weapon_count_mask(
    encoded: EncodedState,
    game_state: GameState,
    *,
    A: int,
    W: int,
    device,
) -> torch.Tensor:
    """[1, A, W] float. 1 = weapon slot is within the actor's actual
    attack count (UNIT actor), 0 elsewhere (slots beyond an actor's
    weapons, OR non-UNIT actors -- their weapon distribution is
    undefined). Mirrors the per-decision masking sample_action does
    via `_masked_weapon_logits`. Without this, weapon slots beyond
    the actor's attack count keep their uninitialized noise (no
    gradient flow in supervised since reforward_logprob_entropy
    masks them) and leak into the prior."""
    mask = np.zeros((A, W), dtype=np.float32)
    for u_idx, uid in enumerate(encoded.unit_ids):
        unit = _unit_by_id(game_state, uid)
        if unit is None:
            continue
        n = min(len(unit.attacks), W)
        if n > 0:
            mask[u_idx, :n] = 1.0
    return torch.from_numpy(mask).to(device).unsqueeze(0)


def predict_priors(
    output:     ModelOutput,
    encoded:    EncodedState,
    game_state: GameState,
    *,
    masks:         Optional["LegalityMasks"] = None,
) -> ActionPriors:
    """Compute legality-masked, normalized action priors for MCTS.

    Mirrors `sample_action`'s decision chain but exposes the
    *distributions* rather than sampling one. Output is a factored
    prior (actor, type|actor, target|actor,type, weapon|actor) --
    PUCT multiplies factors as needed when expanding child actions.

    Doesn't call torch.no_grad(); the caller decides. The trainer's
    soft-target loss path needs a grad-tracked variant, so leaving
    the gradient choice to the caller keeps one code path.

    Re-uses an existing `LegalityMasks` if passed -- handy for MCTS
    nodes that cache masks alongside priors so re-visits don't
    rebuild them.
    """
    from wesnoth_ai.model import ActorKind  # local: avoid model<->sampler cycle

    if masks is None:
        masks = _build_legality_masks(encoded, game_state)

    device = output.actor_logits.device

    # 1) Actor distribution.
    actor_logits = _masked_actor_logits(encoded, output, masks.actor_valid)
    actor_p = _safe_softmax(actor_logits, dim=-1)            # [1, A]

    A = actor_logits.size(-1)
    W = output.weapon_logits.size(-1)

    # 2) Type | actor (UNIT actors only). type_valid is 0 for
    # non-UNIT rows, so masking yields all-(-inf) → safe_softmax → 0.
    type_logits = output.type_logits.masked_fill(masks.type_valid == 0, _NEG_INF)
    type_p = _safe_softmax(type_logits, dim=-1)              # [1, A, T]

    # 3) Target | actor, type. UNIT/ATTACK and UNIT/MOVE use the
    # type-conditional masks.
    target_attack_logits = output.target_logits.masked_fill(
        masks.target_valid_attack.unsqueeze(0) == 0, _NEG_INF,
    )
    target_attack_p = _safe_softmax(target_attack_logits, dim=-1)

    target_move_logits = output.target_logits.masked_fill(
        masks.target_valid_move.unsqueeze(0) == 0, _NEG_INF,
    )
    target_move_p = _safe_softmax(target_move_logits, dim=-1)

    # 4) Target | recruit_actor. RECRUIT actors store the recruit
    # hex set in masks.target_valid (the union mask); UNIT rows of
    # target_valid are the union of attack/move and we don't want
    # to mix those into the recruit prior, so gate by actor_kind.
    actor_kind = output.actor_kind                            # [1, A]
    is_recruit = (actor_kind == ActorKind.RECRUIT).float()    # [1, A]
    recruit_mask = (masks.target_valid.unsqueeze(0)
                    * is_recruit.unsqueeze(-1))               # [1, A, H]
    target_recruit_logits = output.target_logits.masked_fill(
        recruit_mask == 0, _NEG_INF,
    )
    target_recruit_p = _safe_softmax(target_recruit_logits, dim=-1)

    # 5) Weapon | actor. Mask slots beyond each unit's attack count.
    weapon_mask = _weapon_count_mask(encoded, game_state, A=A, W=W,
                                     device=device)
    weapon_logits = output.weapon_logits.masked_fill(
        weapon_mask == 0, _NEG_INF,
    )
    weapon_p = _safe_softmax(weapon_logits, dim=-1)           # [1, A, W]

    return ActionPriors(
        actor=actor_p,
        type_=type_p,
        target_attack=target_attack_p,
        target_move=target_move_p,
        target_recruit=target_recruit_p,
        weapon=weapon_p,
        value=output.value,
        masks=masks,
    )


def _unit_by_id(gs: GameState, unit_id: str) -> Optional[Unit]:
    for u in gs.map.units:
        if u.id == unit_id:
            return u
    return None


# ---------------------------------------------------------------------
# Legality masks — produced once per decision
# ---------------------------------------------------------------------

@dataclass
class LegalityMasks:
    """Per-decision legality: which actor slots can act, which target
    hexes are valid for each actor. Both are float tensors for
    straightforward multiplication with logits.
    """
    actor_valid:  torch.Tensor  # [1, A] float — 1 = actor has ≥1 valid target
    target_valid: torch.Tensor  # [A, H] float — 1 = hex is a valid target
                                #                  (union of attack ∪ move
                                #                  for unit actors; recruit-
                                #                  hex set for recruit
                                #                  actors). Kept for
                                #                  legacy callers; new
                                #                  code should consult
                                #                  the type-conditional
                                #                  pair below.
    target_valid_attack: torch.Tensor  # [A, H] -- enemy-attack legal
    target_valid_move:   torch.Tensor  # [A, H] -- empty-move legal
    type_valid: torch.Tensor    # [1, A, T] float -- 1 = action type
                                #                  legal for actor.
                                #                  Computed from the
                                #                  per-type target masks:
                                #                  ATTACK legal iff
                                #                  target_valid_attack
                                #                  has any 1; MOVE
                                #                  similarly. Always 0
                                #                  for non-UNIT actors.


def _rows_from_observation(observation, encoded, U, H, hex_xs, hex_ys, enemy_mask):
    """The move/attack rows in token space from the observation's
    landable rows (wesnoth_ai/observe.py, `observe(reach=True)`): the
    encoded unit slots pick their rows by unit id, and the kernel
    carries the rows into the basis the observation's `tok_of_hex`
    names (the full board or the relevant subset) and finds the
    attackable enemies there."""
    from wesnoth_core import rows_from_reach
    geom = observation.geometry
    Hm = len(geom.keys)
    obs_index = {uid: k for k, uid in enumerate(observation.unit_ids)}
    unit_hexidx = np.full(U, -1, dtype=np.int64)
    can_move = np.zeros(U, dtype=np.uint8)
    can_attack = np.zeros(U, dtype=np.uint8)
    landable = np.zeros((U, Hm), dtype=np.uint8)
    for i in range(U):
        k = obs_index.get(encoded.unit_ids[i])
        if k is None or not observation.acting[k]:
            continue
        unit_hexidx[i] = observation.unit_hex[k]
        can_move[i] = observation.unit_can_move[k]
        can_attack[i] = observation.unit_can_attack[k]
        landable[i] = observation.landable[k]
    enemy_hexids = []
    for j in np.flatnonzero(enemy_mask).tolist():
        mi = geom.pos_index.get((int(hex_xs[j]), int(hex_ys[j])))
        if mi is not None:
            enemy_hexids.append(mi)
    mv, at = rows_from_reach(landable.reshape(-1), geom.nbrs, observation.tok_of_hex, unit_hexidx,
                             can_move, can_attack, np.asarray(enemy_hexids, dtype=np.int64), H)
    return (np.asarray(mv).reshape(U, H).astype(bool),
            np.asarray(at).reshape(U, H).astype(bool))


def _build_legality_masks(encoded: EncodedState, game_state: GameState) -> LegalityMasks:
    """Assemble actor + target validity masks from the game state.

    Uses numpy internally to vectorize the hex-distance and occupancy
    checks. Transfers to the model's device at the end. Cost budget
    is ~1ms per decision on Caves-of-the-Basilisk scale; if that
    grows, the per-unit loop is the thing to flatten further.
    """
    device = encoded.unit_is_ours.device
    U = encoded.unit_tokens.size(1)
    R = encoded.recruit_tokens.size(1)
    H = encoded.hex_tokens.size(1)
    A = U + R + 1  # +1 for end_turn
    current_side = game_state.global_info.current_side

    from wesnoth_ai.model import UnitActionType
    T = UnitActionType.COUNT
    actor_valid_np  = np.zeros(A, dtype=np.float32)
    target_valid_np = np.zeros((A, H), dtype=np.float32)
    target_attack_np = np.zeros((A, H), dtype=np.float32)
    target_move_np   = np.zeros((A, H), dtype=np.float32)
    type_valid_np   = np.zeros((A, T), dtype=np.float32)

    # End_turn actor is the LAST slot; always valid, no target.
    actor_valid_np[A - 1] = 1.0

    if H == 0:
        return LegalityMasks(
            actor_valid  = torch.from_numpy(actor_valid_np).to(device).unsqueeze(0),
            target_valid = torch.from_numpy(target_valid_np).to(device),
            target_valid_attack = torch.from_numpy(target_attack_np).to(device),
            target_valid_move   = torch.from_numpy(target_move_np).to(device),
            type_valid   = torch.from_numpy(type_valid_np).to(device).unsqueeze(0),
        )

    # Per-hex arrays used by every subsequent check.
    hex_xs = np.array([p.x for p in encoded.hex_positions], dtype=np.int32)
    hex_ys = np.array([p.y for p in encoded.hex_positions], dtype=np.int32)

    # Occupancy per hex: 0 empty, 1 friendly, 2 enemy. Lookups off the
    # hex-position list make sure we only mark hexes the encoder emits.
    # `pos_to_hex` is now cached on EncodedState (encoder builds it
    # once per decision instead of here per call). Saves rebuild
    # work when reforward_logprob_entropy or
    # enumerate_legal_actions_with_priors hits the same encoded
    # state multiple times.
    pos_to_hex = encoded.pos_to_hex

    # A unit of the side waits for the type it becomes: the side's legal
    # orders are its options alone. They stand in the recruit rows
    # (game_core's view), each on the unit's own hex; no unit acts and the
    # turn does not end before the choice. It is the core's rule
    # (core_masks.rs, the masks the served players read), kept here for a
    # player that builds its masks in Python. Without it such a player
    # was offered the turn's ordinary orders, which the simulator refuses
    # while the unit waits (found 2026-11-27).
    waits = _advance_wait(game_state, current_side)
    if waits is not None:
        where, options = waits
        j = pos_to_hex.get((where.x, where.y))
        rows = [r for r in range(R) if encoded.recruit_types[r] in options]
        if j is None or sorted(encoded.recruit_types[r] for r in rows) != sorted(options):
            raise ValueError(
                f"the unit that waits to advance at ({where.x}, {where.y}) has no hex token, or the "
                f"recruit rows {list(encoded.recruit_types)} do not hold its options {list(options)}")
        actor_valid_np[A - 1] = 0.0
        for r in rows:
            target_valid_np[U + r, j] = 1.0
            actor_valid_np[U + r] = 1.0
        return LegalityMasks(
            actor_valid  = torch.from_numpy(actor_valid_np).to(device).unsqueeze(0),
            target_valid = torch.from_numpy(target_valid_np).to(device),
            target_valid_attack = torch.from_numpy(target_attack_np).to(device),
            target_valid_move   = torch.from_numpy(target_move_np).to(device),
            type_valid   = torch.from_numpy(type_valid_np).to(device).unsqueeze(0),
        )

    # `occupancy`: 0=empty, 1=friendly, 2=attackable enemy, 3=inert
    # (occupies a hex for movement/recruit purposes but cannot be
    # attacked). Inert covers petrified scenery units (statues on
    # Thousand Stings Garrison / Caves of the Basilisk) -- Wesnoth's
    # mouse_events.cpp:753 sets `target_eligible &= !target_unit->
    # incapacitated();` so a petrified unit is NOT a legal click-to-
    # attack target. We mirror that here so the policy never picks a
    # statue as an attack target.
    # Fog-of-war filter for occupancy/enemy_mask: hidden enemies
    # are treated as empty hexes for legality purposes. This
    # matches Wesnoth's behavior -- you can attempt to MOVE into
    # a fog-hidden hex (the engine reveals the enemy on contact
    # and may stop your unit), but you cannot click-to-attack a
    # unit you can't see. The CLAUDE.md legality-mask contract:
    # "what the policy can validly attempt given the information
    # it has observed."
    #
    # The side's observation (wesnoth_ai/observe.py, from the Rust
    # core) gives the occupancy, each acting unit's landable row and
    # the recruit network, all in map space. The sim's
    # `_action_to_command` plans on the same core's reach, which is what
    # makes "mask offers it => sim can route it" hold.
    observation = _observation_with_reach(encoded, game_state, current_side)
    occupancy = _occupancy_from_observation(observation, pos_to_hex, H)
    enemy_mask = occupancy == 2

    unit_id_to_obj = {u.id: u for u in game_state.map.units}
    move_rows, attack_rows = _rows_from_observation(
        observation, encoded, U, H, hex_xs, hex_ys, enemy_mask)

    # ----- Unit actors (slots 0..U-1) -----
    for i in range(U):
        u = unit_id_to_obj.get(encoded.unit_ids[i])
        if (u is None or u.side != current_side
                or "petrified" in (u.statuses or set())):
            continue
        if not (u.current_moves > 0 or not u.has_attacked):
            continue
        # An enemy is attackable iff it stands on a hex that touches
        # the unit's own (rows_from_reach; the user removed the attack
        # from a distance on 2026-11-24).
        move_row = move_rows[i]
        attack_row = attack_rows[i]

        # Per-type legality + union into legacy target_valid_np.
        if attack_row.any():
            target_attack_np[i] = attack_row.astype(np.float32)
            type_valid_np[i, UnitActionType.ATTACK] = 1.0
        if move_row.any():
            target_move_np[i] = move_row.astype(np.float32)
            type_valid_np[i, UnitActionType.MOVE] = 1.0
        union_row = attack_row | move_row
        if union_row.any():
            target_valid_np[i] = union_row.astype(np.float32)
            actor_valid_np[i] = 1.0

    # ----- Recruit actors (slots U..U+R-1) -----
    if R > 0:
        recruit_hex_row = _row_from_map(observation.recruit_row, observation, pos_to_hex, H)
        if observation.leader_on_keep and recruit_hex_row.any():
            side_gold = 0
            side_idx = current_side - 1
            if 0 <= side_idx < len(game_state.sides):
                side_gold = int(game_state.sides[side_idx].current_gold)
            if encoded.recruit_is_ours_np is not None:
                recruit_is_ours_np = encoded.recruit_is_ours_np
            else:
                recruit_is_ours_np = encoded.recruit_is_ours.detach().cpu().numpy()[0]
            from tools.wesnoth_sim import _recruit_cost_for
            for r_off in range(R):
                if recruit_is_ours_np[r_off] == 0:
                    continue
                if _recruit_cost_for(encoded.recruit_types[r_off]) > side_gold:
                    continue
                a = U + r_off
                target_valid_np[a] = recruit_hex_row.astype(np.float32)
                actor_valid_np[a] = 1.0
    return LegalityMasks(
        actor_valid  = torch.from_numpy(actor_valid_np).to(device).unsqueeze(0),
        target_valid = torch.from_numpy(target_valid_np).to(device),
        target_valid_attack = torch.from_numpy(target_attack_np).to(device),
        target_valid_move   = torch.from_numpy(target_move_np).to(device),
        type_valid   = torch.from_numpy(type_valid_np).to(device).unsqueeze(0),
    )


def _advance_wait(game_state: GameState, side: int):
    """(the hex of the unit of `side` whose advancement waits for the
    side's choice, the types it may become in the order a choice indexes),
    or None when nothing waits on `side`. The core that answers for the
    state decides (`advance_options`); the state's own record of a wait
    (`_pending_advance`, game_core.py) is read first, so that a state with
    none costs no call."""
    if getattr(game_state.global_info, "_pending_advance", None) is None:
        return None
    from wesnoth_ai.game_core import core_for
    waits = core_for(game_state).core.advance_options(int(side))
    if waits is None:
        return None
    unit = next((u for u in game_state.map.units if u.id == waits[0]), None)
    where = unit.position if unit is not None else Position(int(waits[1]), int(waits[2]))
    return where, list(waits[3])


def _observation_with_reach(encoded, game_state: GameState, side: int):
    """The encoding's observation when it carries the acting units'
    landable rows (the relevant-set basis), else the side's observation
    with them from the core that answers for the state
    (`game_core.core_for`), in the encoding's token space."""
    observation = getattr(encoded, "observation", None)
    if (observation is not None and observation.landable is not None
            and observation.tok_of_hex is not None):
        return observation
    from wesnoth_ai.game_core import core_for
    full = core_for(game_state).observe(side, reach=True)
    if observation is not None and observation.tok_of_hex is not None:
        full.tok_of_hex = observation.tok_of_hex
    else:
        tok_of_hex = np.full(len(full.geometry.keys), -1, dtype=np.int64)
        for pos, j in encoded.pos_to_hex.items():
            mi = full.geometry.pos_index.get(pos)
            if mi is not None:
                tok_of_hex[mi] = j
        full.tok_of_hex = tok_of_hex
    return full


def _row_from_map(row_map: np.ndarray, observation, pos_to_hex, H: int) -> np.ndarray:
    """A map-space flag row as a token-space bool row (hexes absent
    from the token stream are dropped: full-board streams only)."""
    keys = observation.geometry.keys
    out = np.zeros(H, dtype=bool)
    for i in np.nonzero(row_map)[0].tolist():
        j = pos_to_hex.get(keys[i])
        if j is not None:
            out[j] = True
    return out


def _occupancy_from_observation(observation, pos_to_hex, H: int) -> np.ndarray:
    """Token-space occupancy (0 empty, 1 friendly, 2 attackable enemy,
    3 inert) from the kernel's map-space flags."""
    keys = observation.geometry.keys
    occupancy = np.zeros(H, dtype=np.int8)
    for i in np.nonzero(observation.occupied)[0].tolist():
        j = pos_to_hex.get(keys[i])
        if j is None:
            continue
        if observation.inert[i]:
            occupancy[j] = 3
        elif observation.ally[i]:
            occupancy[j] = 1
        else:
            occupancy[j] = 2
    return occupancy
