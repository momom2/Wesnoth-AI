"""Audit A2: how often a teaching step's group holds both sides of one
game. Re-deals chunks of the teaching's sample in plain Python, by the
rules of tools/pg_teach.py (sorted names, random.Random(seed).shuffle, the
first 8 held out, 64 games a chunk) and tools/pg_game_pass.py
`deal_groups` (longest first, at most 4 game-sides and 2,600 decisions a
group). Reads the simple loop's round folders (names, grad.json and the
chunk's records) without writing there. The check against the run: the
decisions it counts for a chunk equal the run's teach.log line for it.

    python a2_groups.py 166 167
"""
import gzip
import json
import os
import random
import sys
from pathlib import Path

RUN = Path("C:/Users/momom2/wesnoth_runs/simple_loop")
SUFFIX = ".game.jsonl.gz"
SEED, PROBE, CHUNK, STREAMS, CAP = 20261204, 8, 64, 4, 2600

records, player = {}, {}
for n in range(609, 1028):
    d = RUN / f"round_{n:04d}"
    sha = json.loads((d / "grad.json").read_text(encoding="utf-8"))["checkpoint_sha256"]
    for sub in ("games_self", "games_past"):
        for name in os.listdir(d / sub):
            if name.endswith(SUFFIX):
                stem = name[:-len(SUFFIX)]
                records[stem] = d / sub / name
                player[stem] = sha
order = sorted(records)
random.Random(SEED).shuffle(order)
probe, order = order[:PROBE], order[PROBE:]
print(f"{len(records)} games; probe {sorted(probe)}")


def own_sides(stem):
    side_json = records[stem].with_name(stem + ".json")
    meta = json.loads(side_json.read_text(encoding="utf-8"))
    with gzip.open(records[stem], "rt", encoding="utf-8") as f:
        rec = json.loads(f.readline())
    counts = {1: 0, 2: 0}
    for dec in rec["decisions"]:
        counts[int(dec["side"])] += 1
    ALL[stem] = counts[1] + counts[2]
    out = {}
    for side, key in ((1, "checkpoint_sha256_a"), (2, "checkpoint_sha256_b")):
        if meta.get(key) == player[stem] and counts[side] > 0:
            out[(stem, side)] = counts[side]
    return out


def deal(lengths):
    groups, held = [], 0
    for g in sorted(lengths, key=lambda g: (-lengths[g], g[0], g[1])):
        if not groups or len(groups[-1]) >= STREAMS or held + lengths[g] > CAP:
            groups.append([])
            held = 0
        groups[-1].append(g)
        held += lengths[g]
    return groups


ALL = {}
for c in [int(a) for a in sys.argv[1:]]:
    games = order[c * CHUNK:(c + 1) * CHUNK]
    lengths = {}
    for stem in games:
        lengths.update(own_sides(stem))
    groups = deal(lengths)
    both = sum(1 for gr in groups if len({g[0] for g in gr}) < len(gr))
    distinct = [len({g[0] for g in gr}) for gr in groups]
    four = [len({g[0] for g in gr}) for gr in groups if len(gr) == 4]
    print(f"chunk {c}: {len(games)} games, {len(lengths)} game-sides, {sum(lengths.values())} decisions, "
          f"{len(groups)} groups; groups holding both sides of a game {both} ({both / len(groups) * 100:.0f}%); "
          f"distinct games a group {sum(distinct) / len(distinct):.2f} (groups of 4 sides: "
          f"{sum(four) / max(1, len(four)):.2f} over {len(four)}); both sides of every game: "
          f"{sum(ALL[g] for g in games)} decisions (the run's replay line counts every side)")
