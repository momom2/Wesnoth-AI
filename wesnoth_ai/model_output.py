"""The model's interface types: what WesnothModel's outputs are made of.

- The fixed vocabulary: TokenKind (stream tags), ActorKind (actor
  slots), UnitActionType (a unit actor's sub-decision), MAX_ATTACKS
  (the weapon head's width) and the value head's categorical support
  (VALUE_N_ATOMS, VALUE_V_MIN, VALUE_V_MAX).
- ModelOutput: one state's head outputs, what the sampler consumes.
- PaddedOutput: one batch's head outputs ([B, ...], padded) plus the
  per-sample sizes; its samples are ModelOutput views.

wesnoth_ai/model.py (the nn.Module) re-exports every name here, so
`from wesnoth_ai.model import ModelOutput` keeps working.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from wesnoth_ai.tables import look_up


# How many attack slots per unit the weapon head predicts. Wesnoth
# units have 1–4 attacks typically; MAX_ATTACKS=4 covers them.
MAX_ATTACKS = 4

# Distributional value head (C51 / categorical-K). The head emits a
# softmax over K bins on a fixed support [V_MIN, V_MAX]; the scalar
# value the rest of the codebase reads is the distribution's mean,
# and `cliffness = std(Z(s))` is the same distribution's spread.
# Both come "for free" from one head with one categorical-CE loss
# (training is implicit: noisy returns → wider distribution →
# higher std). See trainer.py::_project_returns_to_atoms for the
# loss-side projection.
#
# The support is fixed to match the trainer's existing `value_clip`
# range. If you raise value_clip above 1.0, widen V_MIN/V_MAX
# accordingly or returns clip to the support edges and lose
# resolution.
#
# K=51 is the Bellemare et al. (2017) default. With our [-1, +1]
# range that's 0.04 / bin — plenty of resolution.
VALUE_N_ATOMS = 51
VALUE_V_MIN   = -1.0
VALUE_V_MAX   = +1.0

# Token-kind tags added to every stream so the transformer can tell
# "this is a hex" from "this is a recruit" during self-attention.
# COUNT rows are the token-kind table of every model; the parity-memory
# recipe's two streams (docs/parity_memory_design_20260929.md) add rows
# SIGHTING and MEMORY, up to COUNT_EXTENDED, in a model built with
# `observation_parity` or memory slots.
class TokenKind:
    HEX      = 0
    UNIT     = 1
    RECRUIT  = 2
    GLOBAL   = 3
    END_TURN = 4
    COUNT    = 5
    SIGHTING = 5    # an enemy unit seen during the enemy's last turn, not visible now
    MEMORY   = 6    # one active slot of the side's learned memory
    COUNT_EXTENDED = 7


# Mutually-exclusive categorization for ACTOR tokens. Sampler uses this
# to decide what to sample next (target hex? end the turn? weapon?).
class ActorKind:
    UNIT     = 0
    RECRUIT  = 1
    END_TURN = 2
    COUNT    = 3


# Action sub-type for UNIT actors. Recruit / end_turn actors don't
# need this sub-decision -- their action type is implicit in the
# actor kind. The type head only fires for UNIT actors and chooses
# between attacking an enemy or moving to an empty hex (HOLD is not
# modeled in v1; see CLAUDE.md design discussion).
class UnitActionType:
    ATTACK = 0
    MOVE   = 1
    COUNT  = 2



def _compute_marginal_type_logits(
    actor_logits: torch.Tensor,
    type_logits:  torch.Tensor,
    U: int, R: int,
    device,
) -> torch.Tensor:
    """Aggregate per-leaf-action-type probabilities by marginalizing
    over the actor distribution. Returns log-probabilities (for
    consistency with the rest of the model output). Layout
    [1, T+2] = [ATTACK, MOVE, RECRUIT, END_TURN].

    Done WITHOUT the legality mask -- the sampler's `_masked_*`
    helpers compose the legality on top. This is a debug / coarse-
    prior signal, not an exact distribution.
    """
    # Softmax over actors (joint actor probability).
    actor_probs = torch.softmax(actor_logits, dim=-1)   # [1, A]
    # Softmax over type axis (per-actor type prior).
    type_probs = torch.softmax(type_logits, dim=-1)     # [1, A, T]
    # Layout-dependent slicing: actor index 0..U-1 = UNIT,
    # U..U+R-1 = RECRUIT, U+R = END_TURN.
    if U > 0:
        unit_actor_p = actor_probs[:, :U]                   # [1, U]
        unit_type_p  = type_probs[:, :U, :]                  # [1, U, T]
        # Sum P(actor) * P(type | actor) over UNIT actors.
        attack_mass = (unit_actor_p * unit_type_p[:, :, UnitActionType.ATTACK]).sum(dim=-1)
        move_mass   = (unit_actor_p * unit_type_p[:, :, UnitActionType.MOVE]).sum(dim=-1)
    else:
        attack_mass = torch.zeros(1, device=device)
        move_mass   = torch.zeros(1, device=device)
    if R > 0:
        recruit_mass = actor_probs[:, U:U + R].sum(dim=-1)   # [1]
    else:
        recruit_mass = torch.zeros(1, device=device)
    end_turn_mass = actor_probs[:, U + R]                    # [1]

    # Stack and convert to log-probs. Clamp the inner sum to avoid
    # log(0) when an entire actor-class has zero mass.
    masses = torch.stack([attack_mass, move_mass, recruit_mass, end_turn_mass],
                         dim=-1)                              # [1, 4]
    return torch.log(masses.clamp_min(1e-10))


@dataclass
class ModelOutput:
    """Everything the sampler needs from one forward pass.

    Shapes (batch dim = 1 in Phase 3.1):
      A = num_units + num_recruits + 1   — # of actor slots, incl. end_turn
      H = # hex tokens
      T = UnitActionType.COUNT (= 2: ATTACK, MOVE)
    """
    actor_logits:  torch.Tensor  # [1, A]            pick an actor
    actor_kind:    torch.Tensor  # [1, A] long       UNIT / RECRUIT / END_TURN
    type_logits:   torch.Tensor  # [1, A, T]         per-actor ATTACK/MOVE
                                 #                   prior. Meaningful only
                                 #                   for UNIT slots; sampler
                                 #                   ignores T-axis for
                                 #                   non-UNIT actors.
    target_logits: torch.Tensor  # [1, A, H]         pick a hex per actor
    weapon_logits: torch.Tensor  # [1, A, MAX_ATTACKS]
    value:         torch.Tensor  # [1, 1]            mean of value distribution
    # Distributional value head outputs (categorical over K atoms).
    # Trainer's value loss reads `value_logits`; rollout / MCTS read
    # `value` (the mean). `cliffness` is the std of the predicted
    # distribution at this state -- a heteroscedastic uncertainty
    # estimate that comes for free from the categorical head and
    # marks states where small perturbations imply big value swings.
    value_logits:  torch.Tensor  # [1, K]            raw softmax logits
    cliffness:     torch.Tensor  # [1, 1]            std(Z(s))
    num_units:     int
    num_recruits:  int
    # Optional moves-left head (Lc0-style, 2026-07-04): predicted
    # FRACTION of the turn budget still to be played from this state,
    # sigmoid-bounded to (0, 1) (fraction of MOVES_LEFT_NORM_TURNS).
    # Trains as a dense regression alongside z; intended search-side
    # consumer (prefer shorter wins / longer losses) is wired
    # SEPARATELY and default-off pending calibration. `None` when the
    # model was built without the head (default).
    moves_left:    Optional[torch.Tensor] = None  # [1, 1] or None

    # GBC event-supervision tap (2026-08-14, docs/archive/gbc_spec.md):
    # contextualized token slices, populated ONLY when the model was
    # built with `gbc=True` and only on the single-state forward
    # path (the trainer's loss path). References to tensors already
    # computed in the forward -- zero extra compute; None by default
    # so eval/search paths pay nothing.
    unit_ctx:      Optional[torch.Tensor] = None  # [1, U, d] or None
    hex_ctx:       Optional[torch.Tensor] = None  # [1, H, d] or None
    global_ctx:    Optional[torch.Tensor] = None  # [1, 1, d] or None
    # Server-side priors (wesnoth_ai/server_priors.py): when set, the
    # legal actions with priors were computed on the inference server
    # from actor-shipped masks; enumerate_legal_actions_with_priors
    # unpacks them instead of reading the logits (which the server
    # then ships as placeholders).
    legal_compact: Optional[object] = None
    # The parity-memory recipe (docs/parity_memory_design_20260929.md):
    # one logit per hex token, in the hex stream's order (hex_positions),
    # that an enemy unit the side cannot see stands there (a model built
    # with `observation_parity`); and the side's memory after this
    # decision, float32, one row per active slot (a model with memory
    # slots). None otherwise.
    belief_logits: Optional[torch.Tensor] = None  # [1, H] or None
    memory:        Optional[torch.Tensor] = None  # [k, d] float32 or None
    # A network whose weapon score reads the target (model.py,
    # `weapon_target`): the per-actor scores [1, A, W], a query per weapon
    # slot from each actor's token [1, A, W, R] and a key from each hex
    # token [1, H, R]. Its `weapon_logits` is None, so a reader of the
    # per-actor scores alone fails instead of leaving the target out; the
    # scores are `weapon_logits_for`'s. None for a network without it.
    weapon_actor_logits: Optional[torch.Tensor] = None
    weapon_q: Optional[torch.Tensor] = None
    weapon_k: Optional[torch.Tensor] = None

    # Diagnostic: marginal-over-actors probability of each action
    # type. Layout [1, T+2]:
    #   0: ATTACK   (sum_unit_actors P(unit) * P(attack | unit))
    #   1: MOVE     (sum_unit_actors P(unit) * P(move   | unit))
    #   2: RECRUIT  (sum_recruit_actors P(recruit_slot))
    #   3: END_TURN (P(end_turn_slot))
    #
    # LAZY (optimization #2, 2026-06-14): this was a per-forward field
    # costing ~5-9% of every forward (two extra softmaxes + reductions),
    # but the ONLY reader is test_action_type_head.py -- self-play and
    # the trainer never touch it. It is now computed on demand from the
    # logits already stored on this dataclass, so the hot path pays
    # nothing. Recompute-on-access (no cache) is fine: the sole reader
    # touches it a handful of times.
    @property
    def marginal_type_logits(self) -> torch.Tensor:  # [1, T+2]
        return _compute_marginal_type_logits(
            self.actor_logits, self.type_logits,
            self.num_units, self.num_recruits,
            self.actor_logits.device,
        )


@dataclass
class PaddedOutput:
    """Batched head outputs ([B, ...], padded) plus per-sample sizes.
    `samples()` yields the per-sample ModelOutputs as views; `to_cpu()`
    moves each batched field ONCE (one transfer per field per batch)
    and yields CPU views -- the inference server's path."""
    actor_logits: torch.Tensor          # [B, A_max]
    actor_kind: torch.Tensor            # [B, A_max] long, CPU
    type_logits: torch.Tensor           # [B, A_max, T]
    target_logits: Optional[torch.Tensor]       # [B, A_max, H_max]; None with `hex_row`
    weapon_logits: torch.Tensor         # [B, A_max, W]
    value: torch.Tensor                 # [B, 1]
    value_logits: torch.Tensor          # [B, K]
    cliffness: torch.Tensor             # [B, 1]
    moves_left: Optional[torch.Tensor]
    sizes: List[Tuple[int, int, int]]   # (U_b, R_b, H_b)
    unit_ctx: Optional[torch.Tensor] = None
    hex_ctx: Optional[torch.Tensor] = None
    global_ctx: Optional[torch.Tensor] = None
    # [B, H_max]: one logit per hex slot (ModelOutput.belief_logits);
    # padded slots hold finite values no consumer reads.
    belief_logits: Optional[torch.Tensor] = None
    # The new memory, float32 [B, K_max, d], and each sample's slot count:
    # rows past a sample's count hold no state. `memory` lists the states.
    memory_padded: Optional[torch.Tensor] = None
    memory_counts: Optional[List[int]] = None
    # A network whose weapon score reads the target (ModelOutput's fields
    # of the same names): [B, A_max, W], [B, A_max, W, R] and [B, H_max, R],
    # with `weapon_logits` None.
    weapon_actor_logits: Optional[torch.Tensor] = None
    weapon_q: Optional[torch.Tensor] = None
    weapon_k: Optional[torch.Tensor] = None
    # Whole turns read as sequences (WesnothModel.forward_turns): a hex row
    # counts at many decisions, so its keys are held once. `hex_row`, int64
    # [B, H_max]: the row in force for each hex of each sample; `target_q`
    # [B, A_max, d] and `target_k` [rows, d]: the target score's two sides,
    # in the type they were computed in, and `weapon_k` is [rows, R].
    # `target_logits_for` and `weapon_logits_for` read them.
    hex_row: Optional[torch.Tensor] = None
    target_q: Optional[torch.Tensor] = None
    target_k: Optional[torch.Tensor] = None

    _TENSOR_FIELDS = ("actor_logits", "type_logits", "target_logits", "weapon_logits",
                      "value", "value_logits", "cliffness", "moves_left",
                      "unit_ctx", "hex_ctx", "global_ctx", "belief_logits", "memory_padded",
                      "weapon_actor_logits", "weapon_q", "weapon_k", "hex_row", "target_q", "target_k")
    _AS_COMPUTED = ("target_q", "target_k")             # half precision or not: their product is still to be taken
    _PLAIN_FIELDS = ("actor_kind", "sizes", "memory_counts")

    @property
    def memory(self) -> Optional[List[torch.Tensor]]:
        """The new memory per sample, float32 [k_b, d] views
        (ModelOutput.memory); None for a model without memory."""
        if self.memory_padded is None:
            return None
        return [self.memory_padded[b, :k] for b, k in enumerate(self.memory_counts)]

    def to_cpu(self) -> "PaddedOutput":
        kw = {f: getattr(self, f) for f in self._PLAIN_FIELDS}
        for f in self._TENSOR_FIELDS:
            v = getattr(self, f)
            kw[f] = v.cpu() if v is not None else None
        return PaddedOutput(**kw)

    def float32(self) -> "PaddedOutput":
        """Cast bf16 or fp16 autocast outputs back to float32 (numpy
        consumers never see either, as in `forward`). The memory is float32
        already."""
        kw = {f: getattr(self, f) for f in self._PLAIN_FIELDS}
        for f in self._TENSOR_FIELDS:
            v = getattr(self, f)
            half = v is not None and v.dtype in (torch.bfloat16, torch.float16) and f not in self._AS_COMPUTED
            kw[f] = v.float() if half else v
        return PaddedOutput(**kw)

    def sample(self, b: int) -> ModelOutput:
        if self.hex_row is not None:
            raise ValueError("the outputs of whole turns are read by target_logits_for and weapon_logits_for")
        U_b, R_b, H_b = self.sizes[b]
        A_b = U_b + R_b + 1
        return ModelOutput(
            actor_logits=self.actor_logits[b:b + 1, :A_b],
            actor_kind=self.actor_kind[b:b + 1, :A_b].to(self.actor_logits.device),
            type_logits=self.type_logits[b:b + 1, :A_b],
            target_logits=self.target_logits[b:b + 1, :A_b, :H_b],
            weapon_logits=self.weapon_logits[b:b + 1, :A_b] if self.weapon_logits is not None else None,
            value=self.value[b:b + 1] if self.value is not None else None,
            value_logits=self.value_logits[b:b + 1] if self.value_logits is not None else None,
            cliffness=self.cliffness[b:b + 1] if self.cliffness is not None else None,
            num_units=U_b, num_recruits=R_b,
            moves_left=self.moves_left[b:b + 1] if self.moves_left is not None else None,
            unit_ctx=self.unit_ctx[b:b + 1, :U_b] if self.unit_ctx is not None else None,
            hex_ctx=self.hex_ctx[b:b + 1, :H_b] if self.hex_ctx is not None else None,
            global_ctx=self.global_ctx[b:b + 1] if self.global_ctx is not None else None,
            belief_logits=(self.belief_logits[b:b + 1, :H_b]
                           if self.belief_logits is not None else None),
            memory=(self.memory_padded[b, :self.memory_counts[b]]
                    if self.memory_padded is not None else None),
            weapon_actor_logits=(self.weapon_actor_logits[b:b + 1, :A_b]
                                 if self.weapon_actor_logits is not None else None),
            weapon_q=self.weapon_q[b:b + 1, :A_b] if self.weapon_q is not None else None,
            weapon_k=self.weapon_k[b:b + 1, :H_b] if self.weapon_k is not None else None)

    def samples(self) -> List[ModelOutput]:
        return [self.sample(b) for b in range(len(self.sizes))]



def weapon_slots(out) -> int:
    """W: the weapon slots a ModelOutput or PaddedOutput scores."""
    base = out.weapon_logits if out.weapon_logits is not None else out.weapon_actor_logits
    return int(base.shape[-1])


def reads_target(out) -> bool:
    """Whether the output is of a network whose weapon score reads the
    target. An output built without the pointer's fields is not."""
    return getattr(out, "weapon_q", None) is not None


def _by_row(out) -> bool:
    """Whether the output holds its hexes' keys by row (PaddedOutput.hex_row)."""
    return getattr(out, "hex_row", None) is not None


def hexes_scored(out) -> int:
    """H_max: the hexes a PaddedOutput's samples are laid out over."""
    return int(out.hex_row.shape[1] if _by_row(out) else out.target_logits.shape[2])


def target_logits_for(out, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """float32 [..., H_max]: the scores of actor `a` of sample `b` for each of
    the sample's hexes (index tensors of one shape). Over whole turns they
    are taken against every hex row of the batch in one product, and each
    hex's is the one of its row in force: rows that do not count cost less
    than a copy of the keys for each decision."""
    if not _by_row(out):
        return out.target_logits.float()[b, a]
    rows, d = out.target_k.shape
    scores = out.target_q[b, a].reshape(-1, d) @ out.target_k.T / d ** 0.5
    return scores.gather(1, out.hex_row[b.reshape(-1)]).float().view(*b.shape, -1)


def weapon_logits_for(out, b: torch.Tensor, a: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """float32 [..., W]: the weapon scores of actor `a` of sample `b`
    attacking the hex token `h` (index tensors of one shape; an `h` below 0,
    an entry that is no attack, reads token 0 and is the caller's to
    ignore). A network whose weapon score reads the target adds its
    pointer's term to the per-actor scores:

        weapon_actor_logits[b, a, w] + q[b, a, w] . k[b, h] / sqrt(R)

    The other kind's scores are per actor, whatever the target."""
    if not reads_target(out):
        return out.weapon_logits[b, a].float()
    q = out.weapon_q[b, a].float()                                   # [..., W, R]
    at = b, h.clamp_min(0)
    k = (look_up(out.weapon_k, out.hex_row[at]) if _by_row(out) else out.weapon_k[at]).float()       # [..., R]
    return out.weapon_actor_logits[b, a].float() + (q * k.unsqueeze(-2)).sum(dim=-1) / (k.shape[-1] ** 0.5)
