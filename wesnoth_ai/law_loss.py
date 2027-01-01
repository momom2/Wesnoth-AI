"""A whole law as the policy's target: the exact KL from one network's legal law
to another's at the same decision.

A decision's law is factored: an actor; for a unit its type (attack or move);
for each of these a target hex, and for a recruit its castle hex; for an
attack a weapon, whose score may read the target. Each factor is a softmax
over its legal choices, and the KL of the joint law is the chain rule's sum:

    KL(P || Q) = KL(actor) + sum_a P(a) [ KL(type | a)
                 + sum_kind P(kind | a) ( KL(target | a, kind)
                 + [attack] sum_t P(t | a, attack) KL(weapon | a, t) ) ]

A decision has a few hundred legal actions among tens of thousands of
(actor, hex) pairs, so the choices are kept by row: one row for each actor
and kind that is legal, with its targets' bits, and one hit for each legal
(attacker, target) pair, with the attacker's weapons (`Choices`, made from the
masks the player decided under). A teacher's law is kept as the log
probabilities of the legal entries alone, in the order of `Choices`: from a
file (`Law`), or on the device from its outputs at the same decisions
(`taught_by`). Several readings of the same decisions, by more networks or from
the boards' other ends, teach the law on which they agree: the normalized
geometric mean of their joint laws.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from wesnoth_ai.host_copy import host_buffer, to_device, to_host
from wesnoth_ai.model_output import target_logits_for, weapon_logits_for, weapon_slots
from wesnoth_ai.own_loss import _log_softmax_masked
from wesnoth_ai.packed_trunk import FlatLayout
from wesnoth_ai.server_priors import KIND_ATTACK, KIND_MOVE, KIND_RECRUIT, PackedMasks
from wesnoth_ai.tables import add_rows


@dataclass(slots=True)
class Choices:
    """One decision's legal choices (numpy)."""
    actor_ok: np.ndarray                # uint8 [A], A = units + recruits + 1 (end_turn last)
    type_ok: np.ndarray                 # uint8 [A, 2]: attack, move, of the units that may act
    row_actor: np.ndarray               # int64 [rows]: the attack rows, then the moves', then the recruits'
    row_kind: np.ndarray                # int64 [rows]
    row_bits: np.ndarray                # uint8 [rows, ceil(H / 8)], numpy packbits order
    hit_row: np.ndarray                 # int64 [hits]: the attack rows' legal targets, row after row
    hit_target: np.ndarray              # int64 [hits]
    hit_weapons: np.ndarray             # int64 [hits]: the attacker's weapons


@dataclass(slots=True)
class Law:
    """A law's log probabilities at a decision's legal entries, in the order
    of its `Choices`, and the log probabilities of the value's atoms."""
    actor: np.ndarray                   # [legal actors]
    type: np.ndarray                    # [legal (actor, type)]
    target: np.ndarray                  # [legal (row, hex)]
    weapon: np.ndarray                  # [legal (hit, weapon)]
    value: np.ndarray                   # [atoms]


def choices_of(masks: PackedMasks) -> Choices:
    """The choices the masks leave."""
    U, R = int(masks.n_units), int(masks.n_recruits)
    actor_ok = (np.asarray(masks.actor_mask) != 0)
    type_ok = np.zeros((U + R + 1, 2), dtype=np.uint8)
    type_ok[:U] = (np.asarray(masks.type_valid)[:U, :2] != 0) & actor_ok[:U, None]
    attackers, movers = np.flatnonzero(type_ok[:, KIND_ATTACK]), np.flatnonzero(type_ok[:, KIND_MOVE])
    recruits = U + np.flatnonzero(actor_ok[U:U + R])
    bits = np.concatenate([masks.attack_valid[attackers], masks.move_valid[movers], masks.union_valid[recruits]])
    hits = np.unpackbits(np.asarray(masks.attack_valid)[attackers], axis=1)[:, :int(masks.n_hexes)]
    hit_row, hit_target = np.nonzero(hits)
    return Choices(
        actor_ok=actor_ok.astype(np.uint8), type_ok=type_ok,
        row_actor=np.concatenate([attackers, movers, recruits]).astype(np.int64),
        row_kind=np.repeat(np.array([KIND_ATTACK, KIND_MOVE, KIND_RECRUIT], dtype=np.int64),
                           [len(attackers), len(movers), len(recruits)]),
        row_bits=bits, hit_row=hit_row.astype(np.int64), hit_target=hit_target.astype(np.int64),
        hit_weapons=np.asarray(masks.n_attacks)[attackers][hit_row].astype(np.int64))


def law_fits(law: Law, choices: Choices) -> bool:
    """Whether the law has as many entries as these choices, factor by factor."""
    return ((law.actor.size, law.type.size, law.target.size, law.weapon.size)
            == (np.count_nonzero(choices.actor_ok), np.count_nonzero(choices.type_ok),
                np.count_nonzero(np.unpackbits(choices.row_bits)), int(choices.hit_weapons.sum())))


@dataclass
class ChoiceBatch:
    """A batch's choices on the device, and the teacher's laws where given."""
    actor_ok: torch.Tensor              # bool [n, A_max]
    type_ok: torch.Tensor               # bool [n, A_max, 2]
    row_b: torch.Tensor                 # long [rows]
    row_actor: torch.Tensor
    row_kind: torch.Tensor
    row_ok: torch.Tensor                # bool [rows, H_max]
    hit_row: torch.Tensor               # long [hits]
    hit_target: torch.Tensor
    hit_weapons: torch.Tensor
    values: Optional[Dict[str, torch.Tensor]] = None      # the laws' entries, decision after decision (float32)


_FACTORS = ("actor", "type", "target", "weapon", "value")


def _row_mask(bits: torch.Tensor, H: int) -> torch.Tensor:
    """bool [rows, H] from uint8 [rows, ceil(H / 8)] in numpy packbits
    order (server_priors._unpack_bits, for a batch of no rows too)."""
    shifts = 7 - torch.arange(8, dtype=torch.uint8, device=bits.device)
    return ((bits.unsqueeze(-1) >> shifts) & 1).view(bits.shape[0], 8 * bits.shape[1])[:, :H] != 0


def stage_choices(choices: Sequence[Choices], A_max: int, H_max: int, device: torch.device,
                  laws: Optional[Sequence[Law]] = None) -> ChoiceBatch:
    """The batch's choices, and `laws` when given, on `device` in one copy.
    `A_max`, `H_max`: the outputs' actor and hex widths."""
    n = len(choices)
    n_rows = np.array([len(c.row_actor) for c in choices], dtype=np.int64)
    n_hits = np.array([len(c.hit_row) for c in choices], dtype=np.int64)
    rows, hits, hb = int(n_rows.sum()), int(n_hits.sum()), (H_max + 7) // 8
    fields = [("actor_ok", torch.uint8, (n, A_max)), ("type_ok", torch.uint8, (n, A_max, 2)),
              ("row_bits", torch.uint8, (rows, hb))]
    fields += [(name, torch.int64, (rows,)) for name in ("row_b", "row_actor", "row_kind")]
    fields += [(name, torch.int64, (hits,)) for name in ("hit_row", "hit_target", "hit_weapons")]
    if laws is not None:
        fields += [("p_" + f, torch.float32, (sum(getattr(x, f).size for x in laws),)) for f in _FACTORS]
    layout = FlatLayout(fields)
    host = host_buffer(layout.nbytes, device, zeroed=True)
    v = layout.numpy_views(host.numpy())
    r = 0
    for b, c in enumerate(choices):
        a = len(c.actor_ok)
        v["actor_ok"][b, :a] = c.actor_ok
        v["type_ok"][b, :a] = c.type_ok
        v["row_bits"][r:r + len(c.row_bits), :c.row_bits.shape[1]] = c.row_bits
        r += len(c.row_bits)
    if rows:
        v["row_b"][:] = np.repeat(np.arange(n, dtype=np.int64), n_rows)
        np.concatenate([c.row_actor for c in choices], out=v["row_actor"])
        np.concatenate([c.row_kind for c in choices], out=v["row_kind"])
    if hits:
        base = np.zeros(n, dtype=np.int64)
        np.cumsum(n_rows[:-1], out=base[1:])
        v["hit_row"][:] = np.concatenate([c.hit_row for c in choices]) + np.repeat(base, n_hits)
        np.concatenate([c.hit_target for c in choices], out=v["hit_target"])
        np.concatenate([c.hit_weapons for c in choices], out=v["hit_weapons"])
    if laws is not None:
        for f in _FACTORS:
            v["p_" + f][:] = np.concatenate([getattr(x, f).reshape(-1) for x in laws])
    t = layout.torch_views(to_device(host, device))
    return ChoiceBatch(
        actor_ok=t["actor_ok"] != 0, type_ok=t["type_ok"] != 0, row_b=t["row_b"], row_actor=t["row_actor"],
        row_kind=t["row_kind"], row_ok=_row_mask(t["row_bits"], H_max), hit_row=t["hit_row"],
        hit_target=t["hit_target"], hit_weapons=t["hit_weapons"],
        values=None if laws is None else {f: t["p_" + f] for f in _FACTORS})


@dataclass
class _Factors:
    """A law's factors: log probabilities, minus infinity at an entry that is
    not legal."""
    actor: torch.Tensor                 # [n, A_max]
    type: torch.Tensor                  # [n, A_max, 2]
    target: torch.Tensor                # [rows, H_max]
    weapon: torch.Tensor                # [hits, W]
    weapon_ok: torch.Tensor


def _factors(out, batch: ChoiceBatch) -> _Factors:
    """The factors of a network's outputs under the batch's choices."""
    W = weapon_slots(out)
    b, a = batch.row_b, batch.row_actor
    target = target_logits_for(out, b, a)                                          # [rows, H]
    hb, ha = b[batch.hit_row], a[batch.hit_row]
    weapon_ok = torch.arange(W, device=b.device)[None] < batch.hit_weapons[:, None]
    return _Factors(
        actor=_log_softmax_masked(out.actor_logits.float(), batch.actor_ok),
        type=_log_softmax_masked(out.type_logits.float(), batch.type_ok),
        target=_log_softmax_masked(target, batch.row_ok),
        weapon=_log_softmax_masked(weapon_logits_for(out, hb, ha, batch.hit_target), weapon_ok), weapon_ok=weapon_ok)


def _laid(values: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """The entries `values` (row-major over the legal ones) in `ok`'s shape,
    minus infinity elsewhere."""
    return torch.full(ok.shape, float("-inf"), device=ok.device).masked_scatter(ok, values)


def _term(p: torch.Tensor, q: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """sum over the last dimension of P (log P - log Q) over the entries `ok`,
    from the log probabilities; an entry P gives 0 adds 0."""
    live = ok & (p > float("-inf"))
    zero = torch.zeros((), device=p.device)
    p_safe = torch.where(live, p, zero)
    return torch.where(live, p_safe.exp() * (p_safe - torch.where(live, q, zero)), zero).sum(dim=-1)


def law_kl(out, batch: ChoiceBatch) -> torch.Tensor:
    """float32 [n]: at each decision, KL(teacher's law || the network's
    legal law), differentiable in the network's outputs."""
    if batch.values is None:
        raise ValueError("the batch was staged without the teacher's laws")
    q = _factors(out, batch)
    p_actor = _laid(batch.values["actor"], batch.actor_ok)
    p_type = _laid(batch.values["type"], batch.type_ok)
    p_target = _laid(batch.values["target"], batch.row_ok)
    p_weapon = _laid(batch.values["weapon"], q.weapon_ok)
    row_kl = _term(p_target, q.target, batch.row_ok)                               # [rows]
    if batch.hit_row.numel():
        hit = p_target[batch.hit_row, batch.hit_target].exp() * _term(p_weapon, q.weapon, q.weapon_ok)
        row_kl = row_kl + add_rows(hit, batch.hit_row, len(row_kl))
    # A row counts with the probability that the law reaches it: its actor's, and a unit's type's.
    b, a = batch.row_b, batch.row_actor
    kind = batch.row_kind.clamp_max(KIND_MOVE)
    reach = p_actor[b, a] + torch.where(batch.row_kind <= KIND_MOVE, p_type[b, a, kind], torch.zeros_like(p_actor[b, a]))
    per_actor = p_actor.exp() * _term(p_type, q.type, batch.type_ok)
    total = _term(p_actor, q.actor, batch.actor_ok) + per_actor.sum(dim=1)
    return total + add_rows(reach.exp() * row_kl, b, len(total))


def value_kl(value_logits: torch.Tensor, batch: ChoiceBatch) -> torch.Tensor:
    """float32 [n]: KL(teacher's law of the value's atoms || the network's)."""
    p = batch.values["value"].view(value_logits.shape)
    return (p.exp() * (p - F.log_softmax(value_logits.float(), dim=-1))).sum(dim=-1)


def _agreed(readings: Sequence[_Factors], batch: ChoiceBatch) -> _Factors:
    """The factors of the normalized geometric mean of the readings' joint
    laws. What a factor's mean holds over its choices goes up to the entry that
    leads there: a weapon's to its target, a target's to its actor's type, a
    type's to its unit."""
    def split(name: str, ok: torch.Tensor, below) -> Tuple[torch.Tensor, torch.Tensor]:
        """(the mean with what lies below it, normalized over the entries `ok`; what it held)"""
        x = torch.stack([getattr(r, name) for r in readings]).mean(dim=0) + below
        held = x.logsumexp(dim=-1)
        return torch.where(ok, x - held[..., None], x), held
    weapon_ok = readings[0].weapon_ok
    weapon, hits = split("weapon", weapon_ok, 0.0)
    below = torch.zeros(batch.row_ok.shape, device=batch.row_ok.device)
    below[batch.hit_row, batch.hit_target] = hits                                  # an entry of its own for each
    target, rows = split("target", batch.row_ok, below)
    below = torch.zeros(*batch.actor_ok.shape, KIND_RECRUIT + 1, device=rows.device)
    below[batch.row_b, batch.row_actor, batch.row_kind] = rows
    type_, units = split("type", batch.type_ok, below[..., :KIND_RECRUIT])
    actor, _ = split("actor", batch.actor_ok, torch.where(batch.type_ok.any(dim=-1), units, below[..., KIND_RECRUIT]))
    return _Factors(actor=actor, type=type_, target=target, weapon=weapon, weapon_ok=weapon_ok)


def taught_by(out, batch: ChoiceBatch, *others) -> ChoiceBatch:
    """`batch` with the laws of the network whose outputs these are, for
    another one to learn (`law_kl`, `value_kl`). `others`: the outputs of more
    readings of the same decisions; then the laws on which all of them agree
    (`_agreed`), and the mean of their laws of the value."""
    readings = [_factors(o, batch) for o in (out, *others)]
    q = _agreed(readings, batch) if others else readings[0]
    value = [F.log_softmax(o.value_logits.float(), dim=-1) for o in (out, *others)]
    return replace(batch, values={
        "actor": q.actor[batch.actor_ok], "type": q.type[batch.type_ok], "target": q.target[batch.row_ok],
        "weapon": q.weapon[q.weapon_ok],
        "value": torch.stack(value).logsumexp(dim=0) - math.log(len(value)) if others else value[0]})


def laws_of(out, choices: Sequence[Choices], batch: ChoiceBatch) -> List[Law]:
    """The network's laws at the batch's decisions, one `Law` each (float16)."""
    flat = taught_by(out, batch).values
    n_rows = [len(c.row_actor) for c in choices]
    counts = {"actor": [int(c.actor_ok.sum()) for c in choices], "type": [int(c.type_ok.sum()) for c in choices],
              "weapon": [int(c.hit_weapons.sum()) for c in choices]}
    per_row = to_host(batch.row_ok.sum(dim=1)).numpy()
    ends = np.cumsum([0] + n_rows)
    counts["target"] = [int(per_row[lo:hi].sum()) for lo, hi in zip(ends[:-1], ends[1:])]
    value = to_host(flat["value"].detach()).numpy().astype(np.float16)
    flat = {k: np.split(to_host(flat[k].detach()).numpy().astype(np.float16), np.cumsum(n)[:-1]) for k, n in counts.items()}
    return [Law(actor=flat["actor"][i], type=flat["type"][i], target=flat["target"][i], weapon=flat["weapon"][i],
                value=value[i]) for i in range(len(choices))]
