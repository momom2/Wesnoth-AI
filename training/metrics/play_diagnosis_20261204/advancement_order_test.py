"""Whether a network's advancement choice follows an option's type or its
place in the list of options (reads only, on the CPU).

For each game-side named, the side's logged decisions are replayed in play
order through a network, its memory carried along the game-side as the
player carried it (tools/pg_positions.py, as the loop's pass replays them).
At every advancement the side chose it reads:

- `logged`: the law the player sampled from, from the decision log (the
  probability of the type taken; its entropy);
- `replay`: the network's law over the options at the replayed position;
- `reversed`: the same position with the options listed in the reverse
  order at the source. The waiting unit's pick-advance list is set to its
  options reversed (core_units.rs `advance_targets` offers them in that
  list's order), so the core builds the option rows, the masks and the
  choice's index in the new order (game_core.py `_encode`). The script
  stops unless that encoding and its masks are, field by field, the
  original's with the option rows reversed and nothing else changed
  (`options_reversed`). A law that follows the type gives each type the
  same probability in both orders;
- `types swapped`: the original rows with the options' type ids reversed,
  the rest of each row left in place: whether a preference rides on the
  type's embedding or on the rest of the row. (Reversing the rest of the
  rows instead makes the same tokens in the other order, so it would print
  this law mirrored and add nothing.)
- `no memory`: the position read from the network's initial memory.

At a near-certain choice (its replayed law's entropy under 0.35 nats) it
also reads what on the board carries the gap between the options' scores:
each unit's token taken out of the position in turn, and the tokens of the
units of each option's type taken out at once (`context_probe`). Only the
token goes: the other units' rows still carry what the unit does to them
(the lines of their attack windows that face it, for one). Each unit is
shown with its side code as the network reads it (ours, theirs, or
scenery: a petrified unit, or a unit with no attack of a side other than
1 and 2) and its side in the game.

Each game-side's line `replay identity` holds the mean and the largest
|logged log p - replayed log p| over all its decisions: about 0.002 nats
where the network is the one that played (served in float16, replayed here
in float32), larger as the network reading it is further from that one.

Usage:
    advancement_order_test.py <simple_loop dir> [--exact-sides N] [--only near|exact|history|lines]

`near`: the game-sides of the twelve near-certain choices of rounds
1026-1040. None of the networks that played them is saved; each is read
with the saved network nearest it (`NEAR`), and the option rows at two
choices of one unit line in one game, one near-uniform and one
near-certain, are compared (`ROWS_CASE`). `exact`: the first N game-sides
with an advancement of rounds 1028 and 1040's self games, each read with
the network that played it. `history`: the advancements of the `near`
game-sides read from the initial memory by networks saved across the
loop's rounds. `lines`: every choice of rounds 1026-1040 by unit line,
from the decision logs alone. With no `--only`, all four.
"""
import argparse
import dataclasses
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tools.game_record import read_records, walk_core  # noqa: E402
from tools.pg_pass import head_shapes, network_of  # noqa: E402
from tools.pg_positions import positions_of  # noqa: E402
from tools.pg_schedule import PGMemoryRouter  # noqa: E402
from tools.preencode_sequences import ENCODING  # noqa: E402
from tools.widen_unit_rows import widen_checkpoint  # noqa: E402
from wesnoth_ai.attention_distance import hex_distance  # noqa: E402
from wesnoth_ai.checkpoint_structure import saved_structure  # noqa: E402
from wesnoth_ai.encoder import (PARITY_ABILITY_AT, PARITY_LEADERSHIP_AT, PARITY_RESIST_AT,  # noqa: E402
                                PARITY_TRAIT_AT, ROWS2_DEFENCE_AT, ROWS2_FIGHT_AT, ROWS2_MOVE_AT,
                                ROWS3_ADVANCE_AT)
from wesnoth_ai.own_loss import legal_log_probs, stage_own_batch  # noqa: E402
from wesnoth_ai.pg_records import decisions_of  # noqa: E402
from wesnoth_ai.sequence_records import OwnTarget  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide, Step  # noqa: E402
from wesnoth_ai.server_priors import KIND_RECRUIT, core_packed_masks  # noqa: E402

CPU = torch.device("cpu")
SLOTS = 64                      # the memory the loop's players played at (config.json's "slots")
SURE = 0.35                     # a near-certain choice: its law's entropy under this, nats (the reading's cut)
# The saved networks nearest the players of rounds 1026-1040's games: (file
# under the run, widened). Round 1027's network is saved on unit rows 2
# (pi.rows2.pt); the loop widened it to rows 3 for the games of round 1028
# (pi.rows3.widen.json beside it; tools/widen_unit_rows.py: the new column at
# zero), which `load` does in memory.
NETWORKS = {
    "round 1027 (rows 2)": ("round_1027/pi.rows2.pt", False),
    "round 1027, widened": ("round_1027/pi.rows2.pt", True),
    "round 1039": ("round_1039/pi.pt", False),
}
# The near-certain choices (entropy under 0.35 nats) of rounds 1026-1040's
# self games: (round, game, side), read from the stored records (the review
# of fix/advancement-reading, 2026-12-18), with the saved network nearest
# the one that played it. A game of round N was played by the network after
# step N-1; rounds 1026 and 1027 were played on unit rows 2.
NEAR = [
    (1026, "game_s1025_s1025b_s1_101026028", 2, "round 1027 (rows 2)"),
    (1027, "game_s1026_s1026b_s1_101027086", 1, "round 1027 (rows 2)"),
    (1029, "game_s1028_s1028b_s1_101029000", 2, "round 1027, widened"),
    (1030, "game_s1029_s1029b_s1_101030050", 2, "round 1027, widened"),
    (1030, "game_s1029_s1029b_s2_101030061", 1, "round 1027, widened"),
    (1031, "game_s1030_s1030b_s1_101031004", 2, "round 1027, widened"),
    (1032, "game_s1031_s1031b_s1_101032052", 1, "round 1027, widened"),
    (1033, "game_s1032_s1032b_s1_101033046", 2, "round 1027, widened"),
    (1033, "game_s1032_s1032b_s2_101033051", 1, "round 1027, widened"),
    (1034, "game_s1033_s1033b_s1_101034100", 2, "round 1039"),
    (1036, "game_s1035_s1035b_s2_101036041", 1, "round 1039"),
    (1037, "game_s1036_s1036b_s2_101037093", 1, "round 1039"),
]
# One unit line in one game: side 2's Elvish Fighters, near-uniform at
# command 579 and near-certain at 633.
ROWS_CASE = (1029, "game_s1028_s1028b_s1_101029000", 2, (579, 633))
# The rounds whose games are read with the network that played them.
EXACT = ((1028, "round 1027, widened"), (1040, "round 1039"))
# The networks `history` reads the near-certain positions with: saved rounds
# (round_NNNN/pi.pt; round 0 is the loop's start), then the named ones. Unit
# rows 2 came in at round 545, the choice of the advancement at round 609
# (before it a unit took the first type listed), rows 3 at round 1028.
HISTORY = (0, 128, 256, 384, 528, 544, 560, 608, 624, 704, 800, 912, 1008, 1024,
           "round 1027 (rows 2)", "round 1027, widened", "round 1039")
# The encoding's fields that hold one row per option, and the masks' (each
# mask holds one row per actor: the units, the options, the end of the turn).
OPTION_FIELDS = ("recruit_types", "recruit_is_ours", "recruit_type_ids", "recruit_side_ids", "recruit_xs",
                 "recruit_ys", "recruit_feats")
MASK_FIELDS = ("actor_mask", "type_valid", "attack_valid", "move_valid", "union_valid", "n_attacks")
SIDE_CODES = ("ours", "theirs", "scenery")   # encoder.NUM_SIDE_CODES' meanings


def load(path: Path, widen: bool):
    """(encoder, model) of a checkpoint on the CPU, widened in memory to
    unit rows 3 with `widen`."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if widen:
        if int(saved_structure(ck)["unit_row_version"]) != 2:
            raise ValueError(f"{path} is not of unit rows 2")
        ck = widen_checkpoint(ck, "widened in memory")
    return network_of(ck, CPU)


def read(encoder, model, raw, mems):
    """The network's output at one position from the memories `mems`."""
    staged = encoder.stage_raws([raw], device=CPU)
    with torch.no_grad():
        out = model.forward_embedded(encoder.embed_staged(staged), memory=mems).float32()
    return out, staged


def log_probs(model, out, staged, masks, actions):
    """[len(actions)]: each action's log probability under the masked joint law."""
    (u, r, h), n = staged.sizes[0], len(actions)
    a = np.array(actions)
    target = OwnTarget(actor=a[:, 0].astype(np.int32), kind=a[:, 1].astype(np.int8),
                       target=a[:, 2].astype(np.int32), weapon=a[:, 3].astype(np.int8),
                       prior=np.ones(n), end_prior=0.0)
    batch = stage_own_batch([0], [masks], [target], u + r + 1, h, *head_shapes(model), CPU)
    return legal_log_probs(out, batch)[0, :n].double()


def bare(raw):
    """The encoding as the pass stages it: no observation, no true faction, no masks."""
    return dataclasses.replace(raw, observation=None, their_faction_id=0, core_masks=None)


def encoded(cs, encoder):
    raw = cs.encode_raw(type_to_id=dict(encoder.unit_type_to_id), faction_to_id=dict(encoder.faction_to_id),
                        masks=True, unit_row_version=encoder.unit_row_version, **ENCODING)
    return bare(raw), core_packed_masks(raw)


def equal(x, y) -> bool:
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return (isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and x.dtype == y.dtype
                and np.array_equal(x, y))
    return x == y


def same(a, b) -> bool:
    """Whether two encodings, or two sets of masks, are field for field the same."""
    return all(equal(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))


def options_reversed(raw, masks):
    """(raw, masks) with the option rows in the reverse order, nothing else changed."""
    u, r = masks.n_units, masks.n_recruits
    rows = list(range(u)) + list(range(u + r - 1, u - 1, -1)) + [u + r]
    return (dataclasses.replace(raw, **{f: getattr(raw, f)[::-1] for f in OPTION_FIELDS}),
            dataclasses.replace(masks, **{f: getattr(masks, f)[rows] for f in MASK_FIELDS}))


def reversed_at_source(cs, side, encoder):
    """(the options in their order, the encoding and masks with the options
    listed in the reverse order) at the core's position, on a fork."""
    fork = cs.fork()
    _uid, x, y, opts = fork.core.advance_options(side)
    fork.core.apply_pickadvance(x, y, ",".join(reversed(opts)), "", True, False)
    now = list(fork.core.advance_options(side)[3])
    if now != list(reversed(opts)):
        raise RuntimeError(f"the pick-advance list did not reverse the options: {opts} -> {now}")
    return list(opts), encoded(fork, encoder)


def law(model, out, staged, masks, j):
    u, r, _h = staged.sizes[0]
    return torch.exp(log_probs(model, out, staged, masks, [(u + k, KIND_RECRUIT, j, -1) for k in range(r)]))


def fmt(names, p) -> str:
    return "  ".join(f"{n} {float(x):.3f}" for n, x in zip(names, p))


def entropy(p) -> float:
    return -sum(float(x) * math.log(float(x)) for x in p if float(x) > 0)


def board(cs):
    """{unit id: (unit type, side)} of the core's position."""
    return {u.id: (u.name, u.side) for u in cs.to_state().map.units}


def option_logits(encoder, model, raw, mems):
    """The options' actor logits. While a unit waits, the options are the
    only legal actors and each has one legal hex, the unit's, so the law
    over the options is the softmax of these."""
    out, staged = read(encoder, model, raw, mems)
    u, r, _h = staged.sizes[0]
    return out.actor_logits[0, u:u + r].double()


def without_units(raw, drop):
    keep = [i for i in range(len(raw.unit_ids)) if i not in drop]
    return dataclasses.replace(
        raw, unit_positions=[raw.unit_positions[i] for i in keep], unit_ids=[raw.unit_ids[i] for i in keep],
        unit_is_ours=raw.unit_is_ours[keep], unit_type_ids=raw.unit_type_ids[keep],
        unit_side_ids=raw.unit_side_ids[keep], unit_xs=raw.unit_xs[keep], unit_ys=raw.unit_ys[keep],
        unit_feats=raw.unit_feats[keep])


def context_probe(encoder, model, raw, mems, units, opts):
    """What on the board carries the gap between the last option's logit
    and the first's: each unit's token taken out of the position in turn,
    then the tokens of the units of each option's type at once."""
    base = option_logits(encoder, model, raw, mems)
    gap = float(base[-1] - base[0])
    x0, y0 = int(raw.recruit_xs[0]), int(raw.recruit_ys[0])
    print(f"    the options' logits {[round(float(v), 3) for v in base]}; {opts[-1]} less {opts[0]}: {gap:+.3f}")
    moved = []
    for i, uid in enumerate(raw.unit_ids):
        lg = option_logits(encoder, model, without_units(raw, {i}), mems)
        moved.append((float(lg[-1] - lg[0]) - gap, i))
    print(f"    the {len(moved)} unit tokens taken out one at a time; the six that move the gap most:")
    for change, i in sorted(moved, key=lambda m: -abs(m[0]))[:6]:
        x, y, f = int(raw.unit_xs[i]), int(raw.unit_ys[i]), raw.unit_feats[i]
        name, side_no = units.get(raw.unit_ids[i], ("?", "?"))
        who = f"{SIDE_CODES[int(raw.unit_side_ids[i])]} (side {side_no})"
        print(f"      {change:+.3f}  {name:18s} {who:16s} at ({x}, {y}), {hex_distance(x, y, x0, y0)} hexes away,"
              f" moves left {f[3]:.2f}, has attacked {int(f[8])}")
    for name in dict.fromkeys(opts):
        drop = {i for i, uid in enumerate(raw.unit_ids) if units.get(uid, ("?",))[0] == name}
        if drop:
            lg = option_logits(encoder, model, without_units(raw, drop), mems)
            print(f"    the {len(drop)} {name} units taken out: gap {float(lg[-1] - lg[0]):+.3f}")
        else:
            print(f"    no {name} on the board")


def game_side(run: Path, rnd: int, game: str, side: int, encoder, model, rows_at=()):
    """Replay one game-side; print its advancements' readings. Returns
    (per advancement: the largest |p(type) replay - p(type) reversed|, the
    entropy replayed), and with `rows_at` the encodings at those commands."""
    rec = next(read_records(run / f"round_{rnd}" / "games_self" / f"{game}.game.jsonl.gz"))
    decisions, commands = decisions_of(rec), rec["commands"]
    vocab = dict(encoder.unit_type_to_id)
    gp = positions_of(rec, vocab, dict(encoder.faction_to_id), game=game,
                      unit_row_version=encoder.unit_row_version)
    adv = {decisions[p.index].cmd for p in gp.sides[side]
           if not p.shadow and commands[decisions[p.index].cmd][0] == "advance"}
    cores = {}
    for k, cs, _cmd in walk_core(rec, verify=False):
        if k in adv:
            cores[k] = (cs.fork(), board(cs))
        if k >= max(adv):
            break
    router, gs = PGMemoryRouter(model, CPU, {}), GameSide(game, side)
    diffs, found, kept = [], [], {}
    for t, p in enumerate(gp.sides[side]):
        steps = [Step(slot=0, game_side=gs, offset=t, k=SLOTS, starts=t == 0)]
        mems = router.batch(steps)
        out, staged = read(encoder, model, p.raw, mems)
        router.wrote(steps, out.memory_padded, [p.shadow])
        diffs.append(abs(p.logp - float(log_probs(model, out, staged, p.masks, [p.action])[0])))
        d = decisions[p.index]
        if not p.shadow and d.cmd in adv:
            cs, units = cores[d.cmd]
            name = units.get(cs.core.advance_options(side)[0], ("?",))[0]
            opts, (raw_r, masks_r) = reversed_at_source(cs, side, encoder)
            raw_o, masks_o = encoded(cs, encoder)
            if not (same(raw_o, p.raw) and same(masks_o, p.masks)) or list(p.raw.recruit_types) != opts:
                raise RuntimeError(f"{game} command {d.cmd}: the fork's encoding is not the replayed position's")
            raw_x, masks_x = options_reversed(raw_o, masks_o)
            if not (same(raw_x, raw_r) and same(masks_x, masks_r)):
                raise RuntimeError(f"{game} command {d.cmd}: the options reversed at the source are not the "
                                   "encoding with its option rows reversed")
            j, taken = p.action[2], int(commands[d.cmd][1])
            if p.action[0] - staged.sizes[0][0] != taken:
                raise RuntimeError(f"{game} command {d.cmd}: the logged actor is not the option taken")
            p_o = law(model, out, staged, p.masks, j)
            out_r, staged_r = read(encoder, model, raw_r, mems)
            p_r = law(model, out_r, staged_r, masks_r, j)
            by_type = dict(zip(raw_r.recruit_types, p_r))
            p_r_in_o = torch.stack([by_type[n] for n in opts])
            raw_s = dataclasses.replace(p.raw, recruit_type_ids=p.raw.recruit_type_ids[::-1].copy())
            out_s, staged_s = read(encoder, model, raw_s, mems)
            p_s = law(model, out_s, staged_s, p.masks, j)
            fresh = PGMemoryRouter(model, CPU, {}).batch([Step(slot=0, game_side=gs, offset=0, k=SLOTS,
                                                               starts=True)])
            out_f, staged_f = read(encoder, model, p.raw, fresh)
            p_f = law(model, out_f, staged_f, p.masks, j)
            print(f"  command {d.cmd}, a {name}, took {opts[taken]} (index {taken}):")
            print(f"    logged     p(taken) {math.exp(d.logp):.3f}, entropy {d.H:.3f}")
            print(f"    replay     {fmt(opts, p_o)}  (entropy {entropy(p_o):.3f})")
            print(f"    reversed   {fmt(raw_r.recruit_types, p_r)}  -> by type {fmt(opts, p_r_in_o)}")
            print(f"    types swapped  {fmt(opts, p_s)}  (row order as replayed)")
            print(f"    no memory  {fmt(opts, p_f)}")
            found.append((float((p_o - p_r_in_o).abs().max()), entropy(p_o), opts, [float(x) for x in p_o]))
            if d.cmd in rows_at or entropy(p_o) < SURE:
                context_probe(encoder, model, p.raw, mems, units, opts)
            if d.cmd in rows_at:
                kept[d.cmd] = (opts, p.raw, [float(x) for x in p_o])
    print(f"  replay identity over the side's {len(diffs)} decisions: mean |d| {np.mean(diffs):.4f}, "
          f"largest {np.max(diffs):.4f} nats")
    return found, kept


COLUMN_RANGES = [(0, 13, "obs8 numeric and alignment"), (13, PARITY_RESIST_AT, "weapons"),
                 (PARITY_RESIST_AT, PARITY_TRAIT_AT, "resistances"), (PARITY_TRAIT_AT, PARITY_ABILITY_AT, "traits"),
                 (PARITY_ABILITY_AT, PARITY_LEADERSHIP_AT + 1, "abilities, statuses, time of day, leadership"),
                 (PARITY_LEADERSHIP_AT + 1, ROWS2_DEFENCE_AT, "level, chance to be hit where it stands"),
                 (ROWS2_DEFENCE_AT, ROWS2_MOVE_AT, "chance to be hit by terrain"),
                 (ROWS2_MOVE_AT, ROWS2_FIGHT_AT, "movement costs"), (ROWS2_FIGHT_AT, ROWS3_ADVANCE_AT, "attack window"),
                 (ROWS3_ADVANCE_AT, ROWS3_ADVANCE_AT + 1, "advancement marker")]


def where(col: int) -> str:
    return next(f"{name} [{col - lo}]" for lo, hi, name in COLUMN_RANGES if lo <= col < hi)


def compare_rows(kept):
    """The option rows at two choices of one unit line: what differs between
    the options of each, and between the two choices."""
    (k1, (opts1, raw1, p1)), (k2, (opts2, raw2, p2)) = sorted(kept.items())
    for k, opts, raw, p in ((k1, opts1, raw1, p1), (k2, opts2, raw2, p2)):
        f = raw.recruit_feats
        cols = np.nonzero(np.any(f != f[0:1], axis=0))[0]
        print(f"  command {k}: options {opts}, type ids {list(raw.recruit_type_ids)}, replayed law "
              f"{[round(x, 3) for x in p]}; tokens placed at ({raw.recruit_xs[0]}, {raw.recruit_ys[0]}); "
              f"{len(cols)} columns differ between the options:")
        for c in cols:
            print(f"    {c:3d} {where(int(c)):50s} " + "  ".join(f"{x:+.4f}" for x in f[:, c]))
    if opts1 == opts2:
        for r, name in enumerate(opts1):
            a, b = raw1.recruit_feats[r], raw2.recruit_feats[r]
            cols = np.nonzero(a != b)[0]
            print(f"  {name}'s row, command {k1} against {k2}: {len(cols)} columns differ")
            for c in cols:
                print(f"    {c:3d} {where(int(c)):50s} {a[c]:+.4f} {b[c]:+.4f}")


def history(run: Path) -> None:
    """Every advancement of the near-certain choices' game-sides, read from
    the initial memory by saved networks across the loop's rounds: the
    probability of the last-listed type. Each network reads the position at
    its own unit rows (1 before round 545, 2 to round 1027, 3 after)."""
    forks = []
    for rnd, game, side, _name in NEAR:
        rec = next(read_records(run / f"round_{rnd}" / "games_self" / f"{game}.game.jsonl.gz"))
        commands = rec["commands"]
        adv = sorted({d.cmd for d in decisions_of(rec)
                      if d.side == side and not d.refused and commands[d.cmd][0] == "advance"})
        for k, cs, _cmd in walk_core(rec, verify=False):
            if k in adv:
                uid, _x, _y, opts = cs.core.advance_options(side)
                forks.append((f"{rnd} {game[-9:]} {k:4d} {board(cs)[uid][0]}", cs.fork(), list(opts)))
            if k >= adv[-1]:
                break
    columns = {}
    for name in HISTORY:
        path, widen = (f"round_{name:04d}/pi.pt", False) if isinstance(name, int) else NETWORKS[name]
        enc, mod = load(run / path, widen)
        fresh = PGMemoryRouter(mod, CPU, {}).batch([Step(slot=0, game_side=GameSide("", 0), offset=0, k=SLOTS,
                                                         starts=True)])
        label = f"r{name}" if isinstance(name, int) else name.replace("round ", "r").replace(" (rows 2)", "")
        label = label.replace(", widened", "w")
        columns[label] = [float(torch.softmax(option_logits(enc, mod, encoded(cs, enc)[0], fresh), 0)[-1])
                          for _label, cs, _opts in forks]
    print("  the position (round, game, command, unit)        last-listed type   " + " ".join(f"{c:>6s}" for c in columns))
    for i, (label, _cs, opts) in enumerate(forks):
        print(f"  {label:48s} {opts[-1]:18s} " + " ".join(f"{v[i]:6.2f}" for v in columns.values()))


def lines(run: Path) -> None:
    """Every advancement choice of rounds 1026-1040's self games by unit
    line, from the decision logs (no network is read): with two types, the
    mean probability the law gave the last-listed one; the near-certain
    choices and the type they favoured."""
    per = defaultdict(list)
    for rnd in range(1026, 1041):
        for path in sorted((run / f"round_{rnd}" / "games_self").glob("*.game.jsonl.gz")):
            rec = next(read_records(path))
            commands = rec["commands"]
            adv = {d.cmd: d for d in decisions_of(rec) if not d.refused and commands[d.cmd][0] == "advance"}
            if not adv:
                continue
            for k, cs, cmd in walk_core(rec, verify=False):
                if k in adv:
                    d = adv[k]
                    uid, _x, _y, opts = cs.core.advance_options(d.side)
                    per[(board(cs)[uid][0], tuple(opts))].append((int(cmd[1]), math.exp(d.logp), d.H))
                if k >= max(adv):
                    break
    print("  unit (options)                                              choices  mean p(last-listed)  near-certain")
    for (unit, opts), rows in sorted(per.items(), key=lambda kv: -len(kv[1])):
        sure = [opts[k] if p > 0.5 else "not " + opts[k] for k, p, h in rows if h < SURE]
        mean = ""
        if len(opts) == 2:
            last = np.array([p if k == 1 else 1 - p for k, p, _h in rows])
            se = last.std(ddof=1) / math.sqrt(len(last)) if len(last) > 1 else float("nan")
            mean = f"{last.mean():.3f} +- {se:.3f}"
        print(f"  {unit + ' (' + ', '.join(opts) + ')':60s} {len(rows):7d}  {mean:19s}  {', '.join(sure)}".rstrip())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--exact-sides", type=int, default=4)
    ap.add_argument("--only", choices=("near", "exact", "history", "lines"))
    args = ap.parse_args()
    torch.set_num_threads(4)
    loaded = {}

    def network(name):
        if name not in loaded:
            path, widen = NETWORKS[name]
            loaded[name] = load(args.run / path, widen)
        return loaded[name]

    summary = []
    if args.only in (None, "near"):
        print("== The near-certain choices' game-sides, each read by the saved network nearest its player")
        for rnd, game, side, name in NEAR:
            print(f" round {rnd}: {game} side {side} (played by the network after step {rnd - 1}; read by {name})")
            enc, mod = network(name)
            rows_at = ROWS_CASE[3] if (rnd, game, side) == ROWS_CASE[:3] else ()
            found, kept = game_side(args.run, rnd, game, side, enc, mod, rows_at=rows_at)
            summary += [("near",) + f for f in found]
            if kept:
                print(f" The option rows of commands {rows_at}:")
                compare_rows(kept)
    if args.only in (None, "exact"):
        for rnd, name in EXACT:
            enc, mod = network(name)
            print(f"\n== Round {rnd}'s self games, read by the network that played them ({name})")
            sides = []
            for path in sorted((args.run / f"round_{rnd}" / "games_self").glob("*.game.jsonl.gz")):
                rec = next(read_records(path))
                for d in decisions_of(rec):
                    if not d.refused and rec["commands"][d.cmd][0] == "advance":
                        key = (path.name[:-len(".game.jsonl.gz")], d.side)
                        if key not in sides:
                            sides.append(key)
                if len(sides) >= args.exact_sides:
                    break
            for game, side in sides[:args.exact_sides]:
                print(f" {game} side {side}")
                found, _ = game_side(args.run, rnd, game, side, enc, mod)
                summary += [(f"exact, round {rnd}",) + f for f in found]
    if args.only in (None, "history"):
        print("\n== The near-certain choices' positions read from the initial memory by networks across the loop: "
              "the probability of the last-listed type")
        history(args.run)
    if args.only in (None, "lines"):
        print("\n== Rounds 1026-1040's advancement choices by unit line, from the decision logs")
        lines(args.run)
    if not summary:
        return 0
    print("\n== Summary: the largest |p(type) as replayed - p(type) with the options reversed|, by set")
    print("  (at every choice the options reversed at the source gave the original encoding and masks with the "
          "option rows reversed, field by field, and nothing else changed)")
    for label in dict.fromkeys(s[0] for s in summary):
        rows = [s for s in summary if s[0] == label]
        sure = [s for s in rows if s[2] < SURE]
        last = sum(1 for s in sure if int(np.argmax(s[4])) == len(s[3]) - 1)
        print(f"  {label}: {len(rows)} choices, largest {max(s[1] for s in rows):.2e}; {len(sure)} with entropy "
              f"under {SURE} as replayed, {last} of them on the last-listed type")
    return 0


if __name__ == "__main__":
    sys.exit(main())
