"""How far a network stands from its teacher's laws in the turn form, by how much is read again within a turn
(docs/turn_sequence_prereg_20261228.md, "Departure 1" and "Third test"). On the processor, over held-out game-sides.

    python read_forms.py rows  CHECKPOINT OUT SIDES                 whose rows are at fault
    python read_forms.py radii CHECKPOINT OUT SIDES RADIUS ...      the hexes read again within each radius
    python read_forms.py looks CHECKPOINT OUT SIDES RADIUS ...      and the chosen actor's targets once it is chosen

CHECKPOINT: a turn-form network, or one that reads each decision alone, whose weights are then put in the form. OUT: the
test's folder, which holds the teacher's `laws`.

`rows`: the heads read the actors' rows (with the global row) and the hexes'. Each kind is taken from the turn form, or
from the same network reading the decision alone with the turn's memory.

`radii`, `looks`: the KL of the choice of the actor, and of the kind and the hex for the actor that played, which stands
for a draw from the teacher's law. In `looks` the actor's legal target hexes are read again once it is chosen, before
its target is: a second look, not built for play (here the units are read again with them, which the form would not do)."""
from __future__ import annotations

import dataclasses
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tools"), str(REPO / "training" / "metrics" / "turn_sequence_20261228")]
import numpy as np  # noqa: E402
import torch  # noqa: E402

from run_test import GAMES  # noqa: E402
from tools.turn_data import TurnLoader, law_file  # noqa: E402
from tools.turn_teach import TeachConfig, game_records, network_of, turn_form_of  # noqa: E402
from wesnoth_ai.law_loss import KIND_MOVE, _factors, _laid, _term, stage_choices  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.packed_trunk import packed_trunk  # noqa: E402
from wesnoth_ai.turn_form import layout_of, turn_index, turn_tokens, whole_turn  # noqa: E402
from wesnoth_ai.turn_rows import TurnBuilder, TurnStep, _keys, _with_hexes  # noqa: E402

CPU = torch.device("cpu")
SLOTS = 64
HEX = ("hex_xs", "hex_ys", "hex_terrain_ids", "hex_modifier_flags", "hex_dynamic_flags")
BANDS = ((0, 1), (1, 4), (4, 9), (9, 19), (19, 999))         # a decision's place in its turn, as the teaching's probe has them


class SecondLook(TurnBuilder):
    def again(self, keep: np.ndarray) -> None:
        """The hexes `keep` of the last observation, read again."""
        raw = self._last
        keys = _keys(raw.hex_xs, raw.hex_ys)
        replaced, n = self._row_at[keys[keep]].copy(), int(keep.sum())
        self._row_at[keys[keep]] = np.arange(self._n_rows, self._n_rows + n, dtype=np.int32)
        self._n_rows += n
        self.steps.append(TurnStep(raw=_with_hexes(raw, keep), hex_rows=self._row_at[keys], dead=replaced))


def whole_raws(rows):
    """The decisions' whole observations: each hex's row in force, taken from the turn's hex rows."""
    held = {f: np.concatenate([getattr(r, f) for r in rows.raws]) for f in HEX}
    return [dataclasses.replace(r, **{f: held[f][at] for f in HEX}) for r, at in zip(rows.raws, rows.hex_rows)]


def looked_at_twice(turn, raws, near):
    builder = SecondLook(near)
    for raw, choices, action in zip(raws, turn.choices, turn.actions):
        before, H = builder._n_rows, len(raw.hex_xs)
        builder.add(raw)
        old = builder._row_at[_keys(raw.hex_xs, raw.hex_ys)] < before
        bits = np.unpackbits(choices.row_bits, axis=1)[choices.row_actor == int(action[0]), :H]
        builder.again(old & (bits.any(0) if len(bits) else np.zeros(H, bool)))
    return builder.rows()


def read(encoder, model, turns, memory, closing):
    """The trunk's outputs for `turns` as the heads read them, the layout, and the memories written."""
    layout = layout_of(turns, SLOTS, closing=closing)
    index = turn_index(layout, CPU)
    held = MemoryBatch(padded=memory, counts=[SLOTS] * len(turns))
    x, distance = turn_tokens(model, encoder.embed_staged(encoder.stage_raws([r for t in turns for r in t.raws], device=CPU)),
                              index, held)
    x = packed_trunk(model.encoder, x, index, distance)

    def rows(at, width):
        return x[torch.from_numpy(at)].view(layout.decisions, width, -1)
    written = model.slot_memory.write(x[torch.from_numpy(layout.closing)].view(len(turns), SLOTS, -1), held) if closing else None
    return rows(layout.actor, layout.A_max), rows(layout.hex_at[layout.hex_row], layout.H_max), rows(layout.glob, 1), layout, written


def alone(encoder, model, raws, memory, A, H):
    """The same rows with each decision read as a turn's first."""
    parts = [read(encoder, model, [whole_turn([r], 1) for r in raws[i:i + 8]], memory.expand(len(raws[i:i + 8]), -1, -1), False)
             for i in range(0, len(raws), 8)]

    def wide(x, w):
        return torch.cat([x, x[:, :1].expand(-1, w - x.shape[1], -1)], 1)
    return torch.cat([wide(p[0], A) for p in parts]), torch.cat([wide(p[1], H) for p in parts]), torch.cat([p[2] for p in parts])


def distances(out, turn, layout, played: bool):
    """[n, 3]: the KL of the actor's choice, of the kind's and of the hex's (`played`: the last two for the actor that
    played; else over the teacher's law)."""
    b = stage_choices(turn.choices, layout.A_max, layout.H_max, CPU, turn.laws)
    q, n = _factors(out, b), len(turn.choices)
    p = {f: _laid(b.values[f], ok) for f, ok in (("actor", b.actor_ok), ("type", b.type_ok), ("target", b.row_ok))}
    kinds, at = _term(p["type"], q.type, b.type_ok), torch.arange(n)
    who = torch.tensor([int(a[0]) for a in turn.actions])
    weight = torch.zeros_like(p["actor"]).index_put((at, who), torch.ones(n)) if played else p["actor"].exp()
    rb, ra, k = b.row_b, b.row_actor, b.row_kind.clamp_max(KIND_MOVE)
    reach = weight[rb, ra] * torch.where(b.row_kind <= KIND_MOVE, p["type"][rb, ra, k].exp(), torch.ones(len(rb)))
    return torch.stack([_term(p["actor"], q.actor, b.actor_ok), (weight * kinds).sum(1),
                        torch.zeros(n).index_add(0, rb, reach * _term(p["target"], q.target, b.row_ok))], 1)


def told(name: str, found: list, more: str) -> None:
    place, d = np.concatenate([np.arange(len(x)) for x in found]), torch.cat(found).numpy()
    bands = [f"{d[(place >= lo) & (place < hi)].sum(1).mean():.3f}" for lo, hi in BANDS if ((place >= lo) & (place < hi)).any()]
    unit, kind, target = d.mean(0)
    print(f"{name:32} {d.sum(1).mean():.4f} (unit {unit:.4f}, kind {kind:.4f}, hex {target:.4f})  by place {' '.join(bands)}"
          f"  [{len(d)} decisions{more}]", flush=True)


@torch.no_grad()
def main() -> None:
    what, checkpoint, out, count, *radii = sys.argv[1:]
    torch.set_num_threads(3)
    ck = turn_form_of(torch.load(checkpoint, map_location="cpu", weights_only=True))
    encoder, model = network_of(ck, CPU)
    records, laws = game_records(GAMES), Path(out) / "laws"
    keys = [(g, s) for g in sorted(records) for s in (1, 2) if law_file(laws, g, s).exists()]
    random.Random(TeachConfig.seed).shuffle(keys)                                 # the teaching's held-out sides come first
    loader = TurnLoader(records, ck, laws=laws)
    sides = [loader.take(k) for k in keys[:int(count)]]
    if what == "rows":
        found = {}
        for side in sides:
            memory = model.initial_memory(SLOTS)[None]
            for turn in side.turns:
                a, h, g, layout, written = read(encoder, model, [turn.rows], memory, True)
                a1, h1, g1 = alone(encoder, model, whole_raws(turn.rows), memory, layout.A_max, layout.H_max)
                for name, rows in (("the turn's actors, the turn's hexes", (a, h, g)), ("the turn's actors, hexes alone", (a, h1, g)),
                                   ("actors alone, the turn's hexes", (a1, h, g1)), ("both alone", (a1, h1, g1))):
                    out_ = model._heads(*rows, torch.from_numpy(layout.actor_kind), layout.sizes, None)
                    found.setdefault(name, []).append(distances(out_, turn, layout, played=False))
                memory = written
        for name, x in found.items():
            told(name, x, "")
        return
    for near in map(int, radii):
        t0, found, rows, step = time.time(), [], 0, 2 if what == "looks" else 1
        for side in sides:
            memory = model.initial_memory(SLOTS)[None]
            for turn in side.turns:
                raws = whole_raws(turn.rows)
                form = looked_at_twice(turn, raws, near) if what == "looks" else whole_turn(raws, near)
                rows += sum(len(r.hex_xs) for r in form.raws) + sum(
                    len(r.unit_xs) + len(r.recruit_type_ids) + (0 if r.sight_type_ids is None else len(r.sight_type_ids)) + 2
                    for r in form.raws[::step])
                a, h, g, layout, memory = read(encoder, model, [form], memory, True)
                out_ = model._heads(a[::step], h[step - 1::step], g[::step], torch.from_numpy(layout.actor_kind[::step].copy()),
                                    layout.sizes[::step], None)
                found.append(distances(out_, turn, layout, played=True))
        told(f"within {near}" + (", a second look" if step == 2 else ""), found,
             f", {rows / sum(map(len, found)):.0f} rows each, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
