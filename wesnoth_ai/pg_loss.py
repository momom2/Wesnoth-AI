"""The policy-gradient loss and the readings taken from the same forward
(docs/training_design_20261019/current_design.md §1, §3.4).

Each row of a batch is one logged decision: the action the player sampled
(`pg_records.Decision.action`) under the masks it decided under, staged as
a one-action `own_loss.OwnBatch`. Its log probability is the network's
masked joint law (`own_loss.legal_log_probs`), and the pass's loss is

    pg_loss = - sum_rows w * log pi(a | h)

with w the row's signed weight R. A row may hold more actions, drawn beside
the one played, each with a weight of its own (`weights_beside`). The weight
is applied here, outside `own_loss.own_policy_loss`, whose `prob > 0` filter
would drop every negative weight and turn the update into imitation of the
winners. The
whole-game pass (tools/pg_game_pass.py) takes w from `lambda_weights` and
adds the value head's loss, `value_cross_entropy`.

The joint law factors as actor, then for a unit its action type, then the
target hex, then for an attack its weapon, each a softmax masked to the
legal choices. From the same factors:

- `class_masses`: the law's mass on end_turn, on attacks and on recruits.
- `probe_offsets`: the forward with three scalars added to the end_turn
  actor's logit, the attack-type logit of every unit actor and every
  recruit actor's logit. At zero, d log pi(a)/d e is 1[a in c] - p(c) for
  end_turn and recruits, and 1[a is an attack] - p(attack | a's actor) for
  attacks (0 for an actor that is not a unit): probe P1.
- `head_scores`: d log pi(a) / d tau when a head's final linear map is
  scaled by (1 + tau): the logit of the chosen entry less the law's mean
  logit, per factor. The four heads' maps are `HEAD_PARAMETERS`.
- `legal_kl`: KL(p || q) between two networks' joint laws on the same
  positions, by the chain rule over the factors.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from wesnoth_ai.host_copy import to_device
from wesnoth_ai.model_output import VALUE_V_MAX, VALUE_V_MIN
from wesnoth_ai.own_loss import OwnBatch, _log_softmax_masked, legal_log_probs, stage_own_batch
from wesnoth_ai.sequence_records import OwnTarget
from wesnoth_ai.server_priors import (_SLOT_END, _SLOT_RECRUIT, _SLOT_UNIT, KIND_ATTACK, KIND_END_TURN,
                                      KIND_MOVE, _unpack_bits)

CLASSES = ("end_turn", "attack", "recruit")
# The heads whose final linear map scales their logits, and that map's
# parameters (the target logits are q.k / sqrt(d), linear in the query's
# projection, which has no bias).
HEADS = ("actor", "type", "target", "weapon")
HEAD_PARAMETERS: Dict[str, Tuple[str, ...]] = {
    "actor": ("model.actor_head.weight", "model.actor_head.bias"),
    "type": ("model.type_head.weight", "model.type_head.bias"),
    "target": ("model.target_q_proj.weight",),
    "weapon": ("model.weapon_head.2.weight", "model.weapon_head.2.bias"),
}


def stage_actions(rows: Sequence[int], packs: Sequence, actions: Sequence[Tuple[int, int, int, int]],
                  A_max: int, H_max: int, n_types: int, n_weapons: int, device: torch.device,
                  beside: Optional[Sequence[Sequence[Tuple[int, ...]]]] = None) -> OwnBatch:
    """The rows' sampled actions under their masks (column 0 of the batch),
    and behind each those drawn `beside` it, whose first four numbers name
    them. A row's actions share a probability of 1, which says only which
    columns are its own."""
    targets = []
    for i, action in enumerate(actions):
        a, k, t, w = np.array([action, *(b[:4] for b in beside[i])] if beside and beside[i] else [action], dtype=np.int32).T
        targets.append(OwnTarget(actor=a, kind=k.astype(np.int8), target=t, weapon=w.astype(np.int8), prior=np.ones(len(a)),
                                 end_prior=float((k == KIND_END_TURN).sum())))
    return stage_own_batch(rows, packs, targets, A_max, H_max, n_types, n_weapons, device)


def action_log_probs(padded, batch: OwnBatch) -> torch.Tensor:
    """[n] float32: each row's log pi of its sampled action (column 0).
    With one action a row (`stage_actions`) the column is taken as a view
    whose backward is a view too. `[:, 0]`'s backward would copy the
    gradient into a zeroed [n, 1], a card-to-card copy, which
    --wait-copies-only waits for
    (training/metrics/one_copy_staging_20261218/DESIGN.md, note 1). The
    values and the gradient are the same to the bit."""
    lp = legal_log_probs(padded, batch)
    return lp.squeeze(1) if lp.shape[1] == 1 else lp[:, 0]


def pg_loss(padded, batch: OwnBatch, w: torch.Tensor) -> torch.Tensor:
    """- sum_rows w * log pi(a | h): the signed weights applied outside
    the imitation loss's `prob > 0` filter."""
    return -(w * action_log_probs(padded, batch)).sum()


def value_cross_entropy(logits: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """[B]: the cross-entropy of the value head's categorical law (logits
    [B, K] over K atoms evenly spaced on [VALUE_V_MIN, VALUE_V_MAX]) against
    each row's result z projected on the atoms: the two atoms around z share
    its mass in proportion (the categorical projection of Bellemare et al.
    2017), so z on an atom puts all of it there."""
    K = logits.size(-1)
    b = (z.clamp(VALUE_V_MIN, VALUE_V_MAX) - VALUE_V_MIN) * (K - 1) / (VALUE_V_MAX - VALUE_V_MIN)
    lo = b.floor().long().clamp(0, K - 2)
    upper = b - lo.to(b.dtype)
    logp = torch.log_softmax(logits, dim=-1)
    at_lo = logp.gather(1, lo.unsqueeze(1)).squeeze(1)
    at_hi = logp.gather(1, (lo + 1).unsqueeze(1)).squeeze(1)
    return -((1.0 - upper) * at_lo + upper * at_hi)


def result_cross_entropy(logits: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """[B]: `value_cross_entropy` against each row's result z, which may also
    be a chance: a z that is no result (none of -1, 0 and 1) stands for a game
    won with the probability (1 + z) / 2 and lost otherwise, whose law lies on
    the ends of the atoms. As a point between them it would be a result that
    no game has."""
    logp = torch.log_softmax(logits, dim=-1)
    ends = -((1 + z) * logp[:, -1] + (1 - z) * logp[:, 0]) / 2
    return torch.where((z == 0) | (z.abs() == 1), value_cross_entropy(logits, z), ends)


# What a pass adds up over its decisions, in this order: the differences between the logged log probabilities
# and its own (their absolute values, the largest of these, their sum, their squares), the value head's
# cross-entropies and the squared errors of its expectation.
READINGS = 6


def signed_loss(out, value_logits: Optional[torch.Tensor], batch: OwnBatch, w: torch.Tensor, z: torch.Tensor,
                logged: torch.Tensor):
    """(the summed loss of a forward's decisions, and each one's readings:
    the logged log probability less its own, the value head's cross-entropy
    against `z`, the squared error of its expectation). The loss is minus
    each weight times the log probability of the action, plus the
    cross-entropies of `value_logits` ([n, K], from the trunk's detached rows)
    where given. `out`: the forward's outputs in float32. `w`: [n], or
    [n, actions] where the batch holds more than one a decision."""
    if w.ndim == 1:
        lp = action_log_probs(out, batch)
        loss = -(w * lp).sum()
    else:
        every = legal_log_probs(out, batch)
        loss = -(w * torch.where(batch.prob > 0, every, torch.zeros_like(every))).sum()       # past a row's actions stands -inf
        lp = every.detach()[:, 0]
    ce = torch.zeros(len(w), dtype=torch.float64, device=w.device)
    if value_logits is not None:
        rows = result_cross_entropy(value_logits.float(), z)
        loss = loss + rows.sum()
        ce = rows.detach().double()
    with torch.no_grad():
        diff = logged - lp.detach().double()
        error = (out.value.detach().double().squeeze(1) - z.double()) ** 2
    return loss, diff, ce, error


def add_readings(sums: torch.Tensor, diff: torch.Tensor, ce: torch.Tensor, error: torch.Tensor) -> None:
    """A forward's readings added into `sums` ([READINGS]) in place. The
    maximum is written into its element: assigned, it would be copied there,
    a card-to-card copy, which --wait-copies-only waits for
    (training/metrics/one_copy_staging_20261218/DESIGN.md, note 1)."""
    sums[0] += diff.abs().sum()
    torch.maximum(sums[1], diff.abs().max(), out=sums[1])
    sums[2] += diff.sum()
    sums[3] += (diff * diff).sum()
    sums[4] += ce.sum()
    sums[5] += error.sum()


def both_sides_estimates(own: Sequence[Tuple[int, float]], other: Sequence[Tuple[int, float]]) -> List[float]:
    """A game-side's chances at each of its decisions, read twice and
    averaged: its own estimate, and the other side's latest one with its
    sign turned. Before the other side's first decision its own stands
    alone. `own` and `other`: (place in the game's log, estimate) of each
    side's decisions, in play order.

    Both readings were made before the decision's action was drawn, so the
    mean is as valid a baseline as either. Each side sees what the other
    does not, and the part of their errors that they do not share is what
    the mean takes off. It has nothing to fit."""
    out: List[float] = []
    latest: Optional[float] = None
    k = 0
    for place, v in own:
        while k < len(other) and other[k][0] < place:
            latest = other[k][1]
            k += 1
        out.append(v if latest is None else 0.5 * (v - latest))
    return out


# An estimate is taught on a network's games against itself and knows nothing of
# its opponent. Of what the better player has at a game's start over what the
# estimate says, in the log-odds of winning, exp(-t / EDGE_TURNS) is left at its
# turn t: the rest has been played out into what the estimate reads
# (docs/design_constants.md).
EDGE_TURNS = 9.0
# One standard deviation of an edge before any game is seen, some 350 Elo. It
# tells nothing beside hundreds of games, and keeps a few that were all won from
# asking for an endless edge.
EDGE_PRIOR = 2.0
SURE = 1.0 - 1e-6                         # an estimate of a certain result has no finite log-odds


def _log_odds(v: Sequence[float]) -> np.ndarray:
    """The log-odds of winning of estimates in -1..1."""
    return 2.0 * np.arctanh(np.clip(np.asarray(v, dtype=np.float64), -SURE, SURE))


def _edge_left(turns: Sequence[int]) -> np.ndarray:
    return np.exp(-np.asarray(turns, dtype=np.float64) / EDGE_TURNS)


def own_turns(places: Sequence[int]) -> List[int]:
    """The player's own turn, from 0, that each of its decisions belongs to,
    from their places in the game's log: a turn is a run that no decision of
    the other side breaks."""
    return np.cumsum(np.diff(places, prepend=places[0]) > 1).tolist()


def with_edge(v: Sequence[float], turns: Sequence[int], edge: float) -> List[float]:
    """The estimates `v` (-1..1) as they are for a player who is better than its
    opponent by `edge`, the log-odds of winning that this adds at the game's
    start (under 0: worse). `turns`: the player's own turn that each belongs to,
    from 0."""
    return np.tanh(0.5 * (_log_odds(v) + edge * _edge_left(turns))).tolist()


def fitted_edge(v: Sequence[float], turns: Sequence[int], won: Sequence[float], counts: Sequence[float]) -> float:
    """The `edge` under which `with_edge`'s estimates best tell the results of
    some games against one opponent: the likeliest one, by EDGE_PRIOR and by the
    chance they give what happened. Per estimate: whether its player won (0..1),
    and how much it counts."""
    x, left = _log_odds(v), _edge_left(turns)
    won, counts = (np.asarray(a, dtype=np.float64) for a in (won, counts))
    edge, stiff = 0.0, EDGE_PRIOR ** -2
    for _ in range(100):
        chance = 1.0 / (1.0 + np.exp(-(x + edge * left)))
        step = ((counts * left * (won - chance)).sum() - stiff * edge) / (
            (counts * left ** 2 * chance * (1.0 - chance)).sum() + stiff)
        edge += float(np.clip(step, -1.0, 1.0))
        if abs(step) < 1e-9:
            break
    return edge


def later_changes(changes: Sequence[float], lam: float) -> List[float]:
    """At each place the change there and those after it, each later one counting for `lam` times the one before it."""
    out, later = [0.0] * len(changes), 0.0
    for t in range(len(changes) - 1, -1, -1):
        out[t] = later = changes[t] + lam * later
    return out


def weights_beside(played: float, others: Sequence[float], times: Sequence[int], ends: Sequence[bool]) -> List[float]:
    """The weights of a decision's moves where the same law gave more of them
    beside the one played: the played one's, then the others'. `played` and
    `others` say how good the board is that the turn ends on with each
    (tools/finished_turns.py), `times` how often each other was drawn, `ends`
    which of them end the turn. The mean over the M draws of the policy
    gradient by two, the move played and that one, each the other's baseline
    (Kool et al. 2020, https://arxiv.org/abs/2002.06043):

        (Q_j - Q_0) / 2M  a draw, the move played the rest.

    The drawn ones are not held against each other. The turn as it was played
    has a gain of its own, the rest of it was meant for the move it holds; that
    one of two moves is played and the other drawn is as likely as the reverse,
    so between those two the gain falls out. Where one of the two ends the turn
    there is no such gain, but where the end was played nobody knows what would
    have followed the other move. So those decisions have no weight
    (`others` are as good as `played` there) and the reverse counts twice.

    The weights sum to nought: that a move was drawn pushes it nowhere."""
    m = sum(times)
    w = [n * (q - played) * (1.0 if end else 0.5) / m for q, n, end in zip(others, times, ends)]
    return [-sum(w), *w]


def lambda_weights(v: Sequence[float], z: float, lam: float) -> List[float]:
    """One game-side's weights in play order: generalised advantage
    estimation (Schulman et al. 2016) with no discount and the result as
    the only reward,

        a_t = sum_{k>=0} lam^k (v_{t+k+1} - v_{t+k}),

    v_t the estimate logged at decision t, and the one after the last
    decision the result z. Each later change of the estimate counts for lam
    times the one before it: lam = 1 sums them all to z - v_t, and lam = 0
    keeps the first alone. Written as a comparison, a_t is a blend of the
    later estimates and the result, less the present estimate (T the last
    decision):

        a_t = (1 - lam) sum_{k>=1} lam^(k-1) v_{t+k}  +  lam^(T-t) z  -  v_t
    """
    return later_changes([after - now for now, after in zip(v, [*v[1:], float(z)])], lam)


# ---------------------------------------------------------------------------
# The factors
# ---------------------------------------------------------------------------

@dataclass
class FactorLaws:
    """Each factor's masked log law over a batch's rows, with its legal
    entries: the actor [n, A]; per actor the action type [n, A, T], the
    target among attacks, moves and recruit hexes [n, A, H] each, the
    weapon [n, A, W]. Entries outside a mask hold no law (read them
    through the masks)."""
    actor: torch.Tensor
    actor_ok: torch.Tensor
    type: torch.Tensor
    type_ok: torch.Tensor
    attack: torch.Tensor
    attack_ok: torch.Tensor
    move: torch.Tensor
    move_ok: torch.Tensor
    recruit: torch.Tensor
    recruit_ok: torch.Tensor
    weapon: torch.Tensor
    weapon_ok: torch.Tensor
    slot: torch.Tensor                    # [n, A] the actor slot kinds (server_priors._SLOT_*)


def factor_laws(padded, views: Dict[str, torch.Tensor], rows: torch.Tensor) -> FactorLaws:
    """The factors of the rows `rows` of `padded` under the staged mask
    views (one row of views per row of `rows`)."""
    H, W = padded.target_logits.shape[2], padded.weapon_logits.shape[2]
    actor_ok = views["actor_mask"] != 0
    type_ok = views["type_valid"] != 0
    attack_ok = _unpack_bits(views["attack_bits"], H)
    move_ok = _unpack_bits(views["move_bits"], H)
    recruit_ok = _unpack_bits(views["union_bits"], H)
    weapon_ok = torch.arange(W, device=actor_ok.device).view(1, 1, W) < views["n_attacks"].long().unsqueeze(2)
    target = padded.target_logits.float()[rows]
    return FactorLaws(
        actor=_log_softmax_masked(padded.actor_logits.float()[rows], actor_ok), actor_ok=actor_ok,
        type=_log_softmax_masked(padded.type_logits.float()[rows], type_ok), type_ok=type_ok,
        attack=_log_softmax_masked(target, attack_ok), attack_ok=attack_ok,
        move=_log_softmax_masked(target, move_ok), move_ok=move_ok,
        recruit=_log_softmax_masked(target, recruit_ok), recruit_ok=recruit_ok,
        weapon=_log_softmax_masked(padded.weapon_logits.float()[rows], weapon_ok), weapon_ok=weapon_ok,
        slot=views["slot_kind"].long())


def _law(log_law: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """The probabilities of a masked log law, exactly 0 off the mask."""
    return torch.where(ok, log_law.exp(), torch.zeros_like(log_law))


def class_masses(padded, batch: OwnBatch) -> torch.Tensor:
    """[n, 3] float32: the joint law's mass on end_turn, on attacks and on
    recruits (`CLASSES`) at each row, differentiable."""
    f = factor_laws(padded, batch.views, batch.rows)
    p_actor = _law(f.actor, f.actor_ok)
    p_attack = _law(f.type, f.type_ok)[:, :, KIND_ATTACK]
    end = (p_actor * (f.slot == _SLOT_END)).sum(dim=1)
    attack = (p_actor * p_attack * (f.slot == _SLOT_UNIT)).sum(dim=1)
    recruit = (p_actor * (f.slot == _SLOT_RECRUIT)).sum(dim=1)
    return torch.stack([end, attack, recruit], dim=1)


def probe_offsets(padded, batch: OwnBatch, offsets: torch.Tensor):
    """`padded` with the probe scalars `offsets` [3] (end_turn, attack,
    recruit, the order of `CLASSES`) added at the batch's rows: to the
    end_turn actor's logit, to every unit actor's attack-type logit and to
    every recruit actor's logit. The other fields are shared."""
    B, A = padded.actor_logits.shape
    slot = torch.zeros(B, A, dtype=torch.long, device=padded.actor_logits.device)
    slot[batch.rows] = batch.views["slot_kind"].long()
    end, attack, recruit = offsets[0], offsets[1], offsets[2]
    actor = padded.actor_logits.float() + end * (slot == _SLOT_END) + recruit * (slot == _SLOT_RECRUIT)
    type_logits = padded.type_logits.float()
    attack_column = torch.zeros(type_logits.shape[2], device=type_logits.device)
    attack_column[KIND_ATTACK] = 1.0
    type_logits = type_logits + attack * (slot == _SLOT_UNIT).unsqueeze(2) * attack_column
    return dataclasses.replace(padded, actor_logits=actor, type_logits=type_logits)


def _score(logits: torch.Tensor, log_law: torch.Tensor, ok: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
    """d log softmax((1 + tau) l)[chosen] / d tau at 0: l[chosen] less the
    law's mean of l over the legal entries ([..., E] rows, chosen [...])."""
    mean = (_law(log_law, ok) * logits.masked_fill(~ok, 0.0)).sum(dim=-1)
    return logits.gather(-1, chosen.unsqueeze(-1)).squeeze(-1) - mean


def head_scores(padded, batch: OwnBatch) -> torch.Tensor:
    """[n, 4] float32: d log pi(a) / d tau for each head of `HEADS` scaled
    by (1 + tau), at each row's sampled action (column 0); 0 for a factor
    the action does not have."""
    rows = batch.rows
    f = factor_laws(padded, batch.views, rows)
    n = rows.shape[0]
    b = torch.arange(n, device=rows.device)
    a, kind = batch.actor[:, 0], batch.kind[:, 0]
    zero = torch.zeros(n, device=rows.device)
    actor = _score(padded.actor_logits.float()[rows], f.actor, f.actor_ok, a)
    unit = kind <= KIND_MOVE
    type_ = torch.where(unit, _score(padded.type_logits.float()[rows][b, a], f.type[b, a], f.type_ok[b, a],
                                     kind.clamp(max=KIND_MOVE)), zero)
    target_logits = padded.target_logits.float()[rows][b, a]
    is_attack, is_move = (kind == KIND_ATTACK).unsqueeze(1), (kind == KIND_MOVE).unsqueeze(1)
    log_target = torch.where(is_attack, f.attack[b, a], torch.where(is_move, f.move[b, a], f.recruit[b, a]))
    ok_target = torch.where(is_attack, f.attack_ok[b, a], torch.where(is_move, f.move_ok[b, a], f.recruit_ok[b, a]))
    target = torch.where(kind != KIND_END_TURN,
                         _score(target_logits, log_target, ok_target, batch.target[:, 0]), zero)
    weapon = torch.where(kind == KIND_ATTACK,
                         _score(padded.weapon_logits.float()[rows][b, a], f.weapon[b, a], f.weapon_ok[b, a],
                                batch.weapon[:, 0]), zero)
    return torch.stack([actor, type_, target, weapon], dim=1)


def head_direction(named_parameters: Dict[str, torch.Tensor], head: str) -> Dict[str, torch.Tensor]:
    """The weight-space direction that scales `head`'s logits: its final
    map's parameters, zero elsewhere (only the named entries are given)."""
    return {name: named_parameters[name].detach().clone() for name in HEAD_PARAMETERS[head]}


# ---------------------------------------------------------------------------
# The divergence between two networks
# ---------------------------------------------------------------------------

def _kl(lp: torch.Tensor, lq: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """KL of two masked log laws over their last dimension (0 for a row
    with no legal entry)."""
    terms = torch.where(ok, lp.exp() * (lp - lq), torch.zeros_like(lp))
    return terms.sum(dim=-1)


def legal_kl(p, q, views: Dict[str, torch.Tensor], rows: Optional[torch.Tensor] = None) -> torch.Tensor:
    """[n] float32: KL(p || q) of two networks' joint legal laws at the
    rows `rows` (default all) of their padded outputs `p` and `q`, under
    the staged mask views of those rows (`legal_kl_laws`)."""
    if rows is None:
        rows = torch.arange(p.actor_logits.shape[0], device=p.actor_logits.device)
    return legal_kl_laws(factor_laws(p, views, rows), factor_laws(q, views, rows))


# The factors of a FactorLaws, each with its mask `<name>_ok`.
LAW_KEYS = ("actor", "type", "attack", "move", "recruit", "weapon")


def compact_laws(laws: FactorLaws) -> Dict[str, torch.Tensor]:
    """Each factor's log law at its legal entries only, flat in the mask's
    order, on the CPU: a decision's share is about its legal actions, its
    actors and their types, not the padded actors x hexes."""
    return {k: getattr(laws, k)[getattr(laws, k + "_ok")].detach().float().cpu() for k in LAW_KEYS}


def expand_laws(compact: Dict[str, torch.Tensor], like: FactorLaws) -> FactorLaws:
    """`compact` laid back on the masks of `like` (the same positions'
    factors, another network's), 0 off them."""
    out = {}
    for k in LAW_KEYS:
        ok = getattr(like, k + "_ok")
        values = to_device(compact[k], ok.device)
        if values.numel() != int(ok.sum()):
            raise ValueError(f"{k}: {values.numel()} stored entries for {int(ok.sum())} legal ones: other positions")
        dense = torch.zeros_like(getattr(like, k))
        dense[ok] = values
        out[k] = dense
    return dataclasses.replace(like, **out)


def legal_kl_laws(P: FactorLaws, Q: FactorLaws) -> torch.Tensor:
    """[n] float32: KL(P || Q) of two joint legal laws given by their factors
    on the same masks. By the chain rule: the actor's KL, plus under each
    actor's probability its type's KL and, under each type's probability,
    its target's and (attacks) its weapon's."""
    p_actor = _law(P.actor, P.actor_ok)
    p_type = _law(P.type, P.type_ok)
    unit_terms = (_kl(P.type, Q.type, P.type_ok)
                  + p_type[:, :, KIND_ATTACK] * (_kl(P.attack, Q.attack, P.attack_ok)
                                                 + _kl(P.weapon, Q.weapon, P.weapon_ok))
                  + p_type[:, :, KIND_MOVE] * _kl(P.move, Q.move, P.move_ok))
    recruit_terms = _kl(P.recruit, Q.recruit, P.recruit_ok)
    zero = torch.zeros_like(unit_terms)
    per_actor = torch.where(P.slot == _SLOT_UNIT, unit_terms,
                            torch.where(P.slot == _SLOT_RECRUIT, recruit_terms, zero))
    return _kl(P.actor, Q.actor, P.actor_ok) + (p_actor * per_actor).sum(dim=1)
