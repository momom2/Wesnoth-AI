"""A side's turn as the rows of one sequence (host side; the attention's rule
is wesnoth_ai/turn_attention.py's, the forward wesnoth_ai/turn_form.py's).

The side decides again and again within its turn, and from one decision to
the next almost nothing on the board changes. So the board enters once, at the
turn's first decision, and each later decision adds what is new:

- every unit, recruit and sighting row, the global row and the end_turn row,
  as they stand now: they take the place of the last decision's;
- the hexes that are new to the observation, whose own row changed, or that
  lie within `NEAR` of a hex where a unit row changed, came or went. A hex row
  computed at the turn's start knows the units as they stood then, and the
  heads choose a target by it. Such a row takes the place of the hex's last
  one. A hex that leaves the observation stops counting.

At every decision, then, the rows in force are the observation the encoder
gives for it, row for row and value for value. What is older than the
decision is only the context a hex row took up when it entered.

The memory's rows enter with the first decision. The memory is written once a
turn: after the last decision the memory's rows are read again (the closing
block) with everything in force then, and their outputs feed the gated write.

`TurnBuilder` makes a turn's rows from its decisions as they come (the player's
side and the trainer's side use the same one); `turn_layout` orders the rows of
several turns into one packed sequence each, with the index arrays the heads
read.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from wesnoth_ai.packed_trunk import _exclusive_cumsum, _ragged_arange, _segment_sources
from wesnoth_ai.turn_attention import NEVER, life_codes

# How far from a unit row that changed the hexes are read again. A network that reads each decision alone, its weights put
# in this form untaught, stands 1.40 nats from its own law with 1, 0.86 with 3, 0.49 with 5 and 0.02 with every hex, for
# 72, 94, 124 and 435 rows a decision (docs/turn_sequence_prereg_20261228.md, "Third test").
NEAR = 5
# The three ages a row can enter at, each with its own learned vector
# (turn_form.py): the turn's first decision, a later one, the closing block.
AGE_FIRST, AGE_LATER, AGE_CLOSING = 0, 1, 2
N_AGES = 3
# A hex's or unit's key: y * _SPAN + x, coordinates below the encoder's
# MAX_MAP_SIZE (128).
_SPAN = 128
# The blocks a decision's rows come in, in order: the present packed layout's
# (packed_trunk._block_counts), then the closing block.
_HEX, _UNIT, _RECRUIT, _SIGHTING, _MEMORY, _GLOBAL, _END, _CLOSING = range(8)


@dataclass
class TurnStep:
    """What one decision adds to its turn."""
    raw: object                         # a RawEncoded whose hex fields hold the new hex rows alone
    hex_rows: np.ndarray                # int32 [H]: the turn's hex row in force for each hex of the observation, in its order
    dead: np.ndarray                    # int32: the turn's hex rows that stop counting with it


@dataclass
class TurnRows:
    """One turn: per decision the rows that enter with it, and for each hex
    row of the turn (numbered in order of entry) when it stops counting."""
    raws: List                          # per decision a RawEncoded whose hex fields hold the new hex rows alone
    hex_rows: List[np.ndarray]          # per decision int32 [H]: the turn's hex row in force for each hex, in its order
    hex_death: np.ndarray               # int64 [hex rows]: the decision at which the row stops counting, NEVER
    unit_death: Optional[np.ndarray] = None             # the same of its unit rows and of its recruit rows where they are kept
    recruit_death: Optional[np.ndarray] = None          # (`with_units_kept`); None: each counts at its own decision alone

    @property
    def decisions(self) -> int:
        return len(self.raws)

    @property
    def rows(self) -> int:
        """The rows of the sequence without the memory's."""
        return sum(r.hex_xs.shape[0] + r.unit_xs.shape[0] + r.recruit_type_ids.shape[0]
                   + (0 if r.sight_type_ids is None else r.sight_type_ids.shape[0]) + 2 for r in self.raws)


def rows_of(steps: Sequence[TurnStep]) -> TurnRows:
    """The turn whose decisions added `steps`, in order."""
    death = np.full(sum(s.raw.hex_xs.shape[0] for s in steps), NEVER, dtype=np.int64)
    for d, step in enumerate(steps):
        death[step.dead] = d
    return TurnRows(raws=[s.raw for s in steps], hex_rows=[s.hex_rows for s in steps], hex_death=death)


class TurnBuilder:
    """A turn's rows, built decision by decision (`add`). `near`: how far
    from a changed unit the hexes are read again."""

    def __init__(self, near: int):
        self.near = int(near)
        self.steps: List[TurnStep] = []
        self._n_rows = 0
        self._last = None                               # the last decision's own RawEncoded
        self._row_at = np.full(_SPAN * _SPAN, -1, dtype=np.int32)       # the hex row in force by the hex's key

    def __len__(self) -> int:
        return len(self.steps)

    def add(self, raw) -> TurnStep:
        """The next decision, whose whole observation is `raw`: what it adds."""
        d = len(self.steps)
        if d >= NEVER - 1:
            raise ValueError(f"a turn of more than {NEVER - 1} decisions")
        keys = _keys(raw.hex_xs, raw.hex_ys)
        dead = np.zeros(0, dtype=np.int32)
        if d == 0:
            new = np.ones(len(keys), dtype=bool)
        else:
            new = _new_hexes(self._last, raw, self.near)
            replaced = self._row_at[keys[new]]
            left = _keys(self._last.hex_xs, self._last.hex_ys)
            left = left[~np.isin(left, keys, assume_unique=True)]
            dead = np.concatenate([replaced[replaced >= 0], self._row_at[left]])
            self._row_at[left] = -1
        n_new = int(new.sum())
        self._row_at[keys[new]] = np.arange(self._n_rows, self._n_rows + n_new, dtype=np.int32)
        self._n_rows += n_new
        self._last = raw
        step = TurnStep(raw=_with_hexes(raw, new), hex_rows=self._row_at[keys], dead=dead)
        self.steps.append(step)
        return step

    def rows(self) -> TurnRows:
        """The turn so far."""
        return rows_of(self.steps)


def with_hexes_near(raw, radius: int):
    """`raw` with the hexes within `radius` of a unit, the villages, the keeps and the castles, and no others: what a reader of
    the board alone needs of the map (tools/critic.py). A player's target may be any hex."""
    near = _near(np.asarray(raw.hex_xs), np.asarray(raw.hex_ys), _keys(raw.unit_xs, raw.unit_ys), radius)
    return _with_hexes(raw, near | np.asarray(raw.hex_modifier_flags).any(axis=1))


_RECRUIT_FIELDS = ("recruit_type_ids", "recruit_side_ids", "recruit_xs", "recruit_ys", "recruit_feats")


def with_units_kept(raws: Sequence, rows: TurnRows, near: int) -> TurnRows:
    """`rows`, the turn of the whole observations `raws`, whose units and recruits are not read again at every decision: a
    unit's row counts until its hex holds another unit or none, or a unit within `near` hexes of it changed, came or went; the
    recruits' rows until one of them changed. For a reader of the global rows alone (tools/critic.py): a player's
    heads read the rows that entered with their decision."""
    unit_death = np.full(sum(len(r.unit_xs) for r in raws), NEVER, dtype=np.int64)
    recruit_death = np.full(sum(len(r.recruit_type_ids) for r in raws), NEVER, dtype=np.int64)
    row_at = np.full(_SPAN * _SPAN, -1, dtype=np.int64)               # the unit row in force by its hex's key
    units = recruits = recruits_from = 0
    out, last = [], None
    for d, (raw, step) in enumerate(zip(raws, rows.raws, strict=True)):
        keys = _keys(raw.unit_xs, raw.unit_ys)
        if last is None:
            new, same = np.ones(len(keys), dtype=bool), False
        else:
            changed = _changed_places(last, raw)
            new = _near(raw.unit_xs, raw.unit_ys, changed, near)
            same = all(np.array_equal(getattr(last, f), getattr(raw, f)) for f in _RECRUIT_FIELDS)
            before = _keys(last.unit_xs, last.unit_ys)
            over = np.concatenate([keys[new], before[~np.isin(before, keys)]])
            unit_death[row_at[over][row_at[over] >= 0]] = d
            row_at[over] = -1
        row_at[keys[new]] = np.arange(units, units + int(new.sum()))
        units += int(new.sum())
        if not same:
            recruit_death[recruits_from:recruits] = d
            recruits_from, recruits = recruits, recruits + len(raw.recruit_type_ids)
        out.append(dataclasses.replace(step, **{f: getattr(raw, f)[new] for f in _UNIT_ROW_FIELDS},
                                       **{f: getattr(raw, f)[:0 if same else None] for f in _RECRUIT_FIELDS}))
        last = raw
    return dataclasses.replace(rows, raws=out, unit_death=unit_death[:units], recruit_death=recruit_death[:recruits])


def _keys(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    return np.asarray(ys, dtype=np.int64) * _SPAN + np.asarray(xs, dtype=np.int64)


def _row_lookup(keys: np.ndarray) -> np.ndarray:
    """int32 [_SPAN^2]: the row of each key, -1 for a key that has none."""
    at = np.full(_SPAN * _SPAN, -1, dtype=np.int32)
    at[keys] = np.arange(len(keys), dtype=np.int32)
    return at


def _same_rows(before, after, fields: Sequence[str], i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """bool: whether rows i of `before` equal rows j of `after` in every field."""
    same = np.ones(len(i), dtype=bool)
    for f in fields:
        a, b = getattr(before, f)[i], getattr(after, f)[j]
        same &= (a == b) if a.ndim == 1 else (a == b).all(axis=1)
    return same


_HEX_FIELDS = ("hex_terrain_ids", "hex_modifier_flags", "hex_dynamic_flags")
_UNIT_FIELDS = ("unit_type_ids", "unit_side_ids", "unit_feats")
_UNIT_ROW_FIELDS = ("unit_xs", "unit_ys", *_UNIT_FIELDS)


def _changed_places(before, after) -> np.ndarray:
    """int64: the keys of the hexes where a unit row changed, came or went."""
    a, b = _keys(before.unit_xs, before.unit_ys), _keys(after.unit_xs, after.unit_ys)
    at = _row_lookup(a)
    i = at[b]
    both = i >= 0
    same = np.zeros(len(b), dtype=bool)
    same[both] = _same_rows(before, after, _UNIT_FIELDS, i[both], np.flatnonzero(both))
    return np.concatenate([b[~same], a[~np.isin(a, b)]])


def _near(xs: np.ndarray, ys: np.ndarray, places: np.ndarray, radius: int) -> np.ndarray:
    """bool: the hexes (xs, ys) within `radius` of one of `places` (keys)."""
    out = np.zeros(len(xs), dtype=bool)
    if radius < 0 or not len(places):
        return out
    q, r = xs, ys - (xs >> 1)                                  # axial, as attention_distance._codes
    px, py = places % _SPAN, places // _SPAN
    dq = q[:, None] - px[None, :]
    dr = r[:, None] - (py - (px >> 1))[None, :]
    distance = np.maximum(np.maximum(np.abs(dq), np.abs(dr)), np.abs(dq + dr))
    return (distance <= radius).any(axis=1)


def _new_hexes(before, after, radius: int) -> np.ndarray:
    """bool [H]: the hexes of `after` that enter with it (module docstring)."""
    at = _row_lookup(_keys(before.hex_xs, before.hex_ys))
    i = at[_keys(after.hex_xs, after.hex_ys)]
    held = i >= 0
    new = ~held
    new[held] = ~_same_rows(before, after, _HEX_FIELDS, i[held], np.flatnonzero(held))
    return new | _near(np.asarray(after.hex_xs), np.asarray(after.hex_ys), _changed_places(before, after), radius)


def _with_hexes(raw, keep: np.ndarray):
    """`raw` with the hexes of `keep` alone, and without what no tensor is
    made of (the lists of positions, ids and types, the observation, the
    masks): what the trunk reads of a decision, light enough to send."""
    fields = {f: getattr(raw, f)[keep] for f in ("hex_xs", "hex_ys") + _HEX_FIELDS}
    return dataclasses.replace(raw, hex_positions=[], unit_positions=[], unit_ids=[], recruit_types=[],
                               observation=None, core_masks=None, **fields)


# ---------------------------------------------------------------------------
# Several turns in one packed layout
# ---------------------------------------------------------------------------

@dataclass
class TurnLayout:
    """The index arrays of a batch of turns, one packed segment each (numpy,
    int64 but for `life`). Rows are addressed by their offset in the packed
    [total, d]; `src` gives each one's row among the tokens
    (turn_form.turn_tokens), each of which is read once: the staged batch's
    stream order, with the memory rows before the globals (one block of
    `slots` a turn and, with the closing blocks, the same again for them), and
    the end_turn row once a decision."""
    src: np.ndarray                     # [total]
    kind: np.ndarray                    # [total] TokenKind
    age: np.ndarray                     # [total] AGE_*
    life: np.ndarray                    # int32 [total] (turn_attention.life_codes)
    cu_seqlens: np.ndarray              # [turns + 1]
    max_len: int
    closing: Optional[np.ndarray]       # [turns * slots] the closing block's rows; None without one
    actor: np.ndarray                   # [n * A_max] per decision, padded with its end_turn row
    hex_at: np.ndarray                  # [hex rows] each one's offset, in the stream's order
    hex_row: np.ndarray                 # [n * H_max] per decision, each hex's row in force, by its number in hex_at; 0 beyond
    glob: np.ndarray                    # [n]
    actor_kind: np.ndarray              # [n, A_max]
    sizes: List[Tuple[int, int, int]]   # per decision (U, R, H), its whole observation's
    turn_of: np.ndarray                 # [n] the turn of each decision
    A_max: int
    H_max: int

    @property
    def decisions(self) -> int:
        return len(self.sizes)


def turn_layout(turns: Sequence[TurnRows], slots: int, token_kind, actor_kind,
                closing: bool = True, last_only: bool = False) -> TurnLayout:
    """The layout of `turns`, whose decisions' raws the caller stages in the
    same order, turn after turn. `slots`: the memory's rows, the same for
    every turn; `closing`: whether the turns' memories are written;
    `last_only`: the heads read each turn's last decision alone (a player
    that decides there), so the layout's decisions are the turns."""
    n_of = np.array([t.decisions for t in turns], dtype=np.int64)
    if not len(turns) or n_of.min() < 1:
        raise ValueError("a turn holds at least one decision")
    raws = [r for t in turns for r in t.raws]
    n = len(raws)
    first = np.zeros(n, dtype=bool)
    last = np.zeros(n, dtype=bool)
    starts = _exclusive_cumsum(n_of)
    first[starts[:-1]] = True
    last[starts[1:] - 1] = True
    turn_of = np.repeat(np.arange(len(turns), dtype=np.int64), n_of)
    birth = np.arange(n, dtype=np.int64) - starts[:-1][turn_of]
    k = int(slots)
    counts = np.zeros((n, 8), dtype=np.int64)
    counts[:, _HEX] = [r.hex_xs.shape[0] for r in raws]
    counts[:, _UNIT] = [r.unit_xs.shape[0] for r in raws]
    counts[:, _RECRUIT] = [r.recruit_type_ids.shape[0] for r in raws]
    counts[:, _SIGHTING] = [0 if r.sight_type_ids is None else r.sight_type_ids.shape[0] for r in raws]
    counts[:, _MEMORY] = np.where(first, k, 0)
    counts[:, _GLOBAL] = counts[:, _END] = 1
    counts[:, _CLOSING] = np.where(last, k if closing else 0, 0)

    # Where each block's rows lie among the tokens: every decision's hexes, then the units, the recruits, the
    # sightings, one block of memory rows a turn, one more a closing block, a global and an end_turn row a decision.
    source = np.empty_like(counts)
    base = 0
    for j in (_HEX, _UNIT, _RECRUIT, _SIGHTING):
        source[:, j] = base + _exclusive_cumsum(counts[:, j])[:-1]
        base += int(counts[:, j].sum())
    source[:, _MEMORY] = base + turn_of * k
    source[:, _CLOSING] = base + (len(turns) + turn_of) * k
    base += (2 if closing else 1) * len(turns) * k
    source[:, _GLOBAL] = base + np.arange(n, dtype=np.int64)
    source[:, _END] = base + n + np.arange(n, dtype=np.int64)
    flat = counts.reshape(-1)
    src = _segment_sources(counts, source)

    kinds = np.array([token_kind.HEX, token_kind.UNIT, token_kind.RECRUIT, token_kind.SIGHTING, token_kind.MEMORY,
                      token_kind.GLOBAL, token_kind.END_TURN, token_kind.MEMORY], dtype=np.int64)
    ages = np.repeat(np.where(first, AGE_FIRST, AGE_LATER)[:, None], 8, axis=1)
    ages[:, _CLOSING] = AGE_CLOSING
    births = np.repeat(birth[:, None], 8, axis=1)
    births[:, _CLOSING] = birth + 1
    # Each decision's rows give way to the next one's; the last decision's stay for the closing block, which
    # takes the memory rows' place.
    deaths = np.repeat(np.where(last, NEVER, birth + 1)[:, None], 8, axis=1)
    deaths[:, _MEMORY] = n_of[turn_of] if closing else NEVER
    deaths[:, _CLOSING] = NEVER
    death = np.repeat(deaths.reshape(-1), flat)

    at = _exclusive_cumsum(flat)[:-1].reshape(n, 8)              # the packed offset of each decision's blocks
    hex_at = np.repeat(at[:, _HEX], counts[:, _HEX]) + _ragged_arange(counts[:, _HEX])       # by hex row, stream order
    hex_death = np.concatenate([t.hex_death for t in turns])
    if len(hex_death) != len(hex_at):
        raise ValueError(f"{len(hex_death)} deaths for {len(hex_at)} hex rows")
    death[hex_at] = hex_death
    for j, what in ((_UNIT, "unit_death"), (_RECRUIT, "recruit_death")):
        if getattr(turns[0], what) is not None:
            death[np.repeat(at[:, j], counts[:, j]) + _ragged_arange(counts[:, j])] = np.concatenate([getattr(t, what) for t in turns])
    life = life_codes(np.repeat(births.reshape(-1), flat), death)

    lengths = np.bincount(turn_of, weights=counts.sum(axis=1), minlength=len(turns)).astype(np.int64)
    rows_kind = np.repeat(np.tile(kinds, n), flat)
    rows_age = np.repeat(ages.reshape(-1), flat)
    hex_rows = [h for t in turns for h in t.hex_rows]
    if last_only:                                                # the heads' decisions, from here on
        hex_rows, counts, at, turn_of = [hex_rows[i] for i in np.flatnonzero(last)], counts[last], at[last], turn_of[last]
        last = np.ones(len(turns), dtype=bool)
    n = len(hex_rows)
    U, R = counts[:, _UNIT], counts[:, _RECRUIT]
    H = np.array([len(h) for h in hex_rows], dtype=np.int64)
    A_max, H_max = int(U.max() + R.max() + 1), int(H.max())
    end = at[:, _END]
    a = np.arange(A_max, dtype=np.int64)[None, :]
    actor = np.where(a < (U + R)[:, None], at[:, _UNIT, None] + a, end[:, None])
    actor_kinds = np.full((n, A_max), actor_kind.END_TURN, dtype=np.int64)
    actor_kinds[a < (U + R)[:, None]] = actor_kind.RECRUIT
    actor_kinds[a < U[:, None]] = actor_kind.UNIT
    hex_row = np.zeros((n, H_max), dtype=np.int64)
    row_base = _exclusive_cumsum(np.array([len(t.hex_death) for t in turns], dtype=np.int64))[:-1]
    in_force = np.concatenate(hex_rows).astype(np.int64)
    if in_force.size and in_force.min() < 0:
        raise ValueError("a hex of a decision has no row in force")
    hex_row[np.arange(H_max) < H[:, None]] = in_force + np.repeat(row_base[turn_of], H)
    return TurnLayout(
        src=src, kind=rows_kind, age=rows_age, life=life,
        cu_seqlens=_exclusive_cumsum(lengths), max_len=int(lengths.max()),
        closing=((at[last, _CLOSING][:, None] + np.arange(k, dtype=np.int64)[None, :]).reshape(-1)
                 if closing else None),
        actor=actor.reshape(-1), hex_at=hex_at, hex_row=hex_row.reshape(-1), glob=at[:, _GLOBAL].copy(), actor_kind=actor_kinds,
        sizes=[(int(u), int(r), int(h)) for u, r, h in zip(U, R, H)], turn_of=turn_of, A_max=A_max, H_max=H_max)
