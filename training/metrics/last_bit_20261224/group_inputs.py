"""One step's group of the larger network's teaching, found from its row in log.jsonl as the tool finds it, and
whether its inputs are the same in every process that builds them.

    python group_inputs.py --run TEACHING --games SIMPLE_LOOP --net PI.PT --step 8241 --out GROUP.json [--processes 4]

GROUP.json (read by last_bit.py) holds the group's game-sides and the network's vocabulary. The game-sides are then
replayed and encoded in fresh processes, each with a hash seed of its own as the tool's replay workers have, and every
array of every position goes into a hash by its bytes. The processor at Idle priority, one thread; nothing is written
in the run's folder.
"""
import argparse
import dataclasses
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(os.environ.get("WESNOTH_ROOT", Path(__file__).resolve().parents[3]))
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]


def group_of(row, start, games, vocabulary):
    """The game-sides of one step: the games' order, the chunk, its groups and their shuffle (tools/pg_teach.py)."""
    from tools.pg_game_pass import deal_groups, own_sides
    from tools.pg_positions import SELF_PLAY_PROCEDURE, record_facts
    from tools.pg_teach import round_games
    records, players = round_games(games, *start["rounds"])
    order = sorted(records)
    random.Random(start["seed"]).shuffle(order)
    order = order[start["probe_games"]:]
    n = start["chunk_games"]
    facts = record_facts({g: records[g] for g in order[row["chunk"] * n:(row["chunk"] + 1) * n]}, 0)
    sides = {}
    for sha in sorted({players[g] for g in facts}):
        sides.update(own_sides({g: f for g, f in facts.items() if players[g] == sha}, sha, start["slots"],
                               SELF_PLAY_PROCEDURE)[0])
    groups = deal_groups({g: int(f["decisions"]) for g, f in sides.items()}, start["streams"], start["group_decisions"])
    random.Random(f"{start['seed']}:{row['chunk']}").shuffle(groups)
    group = [(s.file, s.side, int(sides[s]["decisions"]), str(records[s.file]), float(sides[s]["z"]))
             for s in groups[row["group"]]]
    assert sum(s[2] for s in group) == row["decisions"], "not the step's group: its decisions are not the row's"
    return {"step": row["step"], "sides": group, "vocab": vocabulary}


def feed(value, h):
    if dataclasses.is_dataclass(value):
        for f in dataclasses.fields(value):
            feed(getattr(value, f.name), h)
    elif isinstance(value, (list, tuple)):
        for x in value:
            feed(x, h)
    elif isinstance(value, np.ndarray):
        h.update(f"{value.shape}{value.dtype}".encode() + value.tobytes())
    else:
        h.update(repr(value).encode())


def built(path):
    """The hash of every position of the group's game-sides, built in this process."""
    from tools.pg_positions import positions_of, read_record
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    h = hashlib.sha256()
    for game, side, n, record, _ in spec["sides"]:
        v = spec["vocab"]
        rows = positions_of(read_record(Path(record)), v["types"], v["factions"], game=game, unit_row_version=v["row"])
        assert len(rows.sides[side]) == n
        feed(rows.sides[side], h)
    return h.hexdigest()


def main():
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    if sys.argv[1] == "--build":
        print(built(sys.argv[2]))
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("--run", "--games", "--net", "--out"):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--rounds", type=int, nargs=2, default=[609, 1027])
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args()
    import torch
    net = torch.load(a.net, map_location="cpu", weights_only=True, mmap=True)
    vocabulary = {"types": dict(net["unit_type_to_id"]), "factions": dict(net["faction_to_id"]), "row": int(net["unit_row_version"])}
    row = next(r for r in map(json.loads, (a.run / "log.jsonl").read_text(encoding="utf-8").splitlines()) if r["step"] == a.step)
    start = {**json.loads((a.run / "config.json").read_text(encoding="utf-8")), "rounds": a.rounds}
    group = group_of(row, start, a.games, vocabulary)
    a.out.write_text(json.dumps(group), encoding="utf-8")
    print(f"step {a.step}: {len(group['sides'])} game-sides, {row['decisions']} decisions")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
    got = [subprocess.run([sys.executable, __file__, "--build", str(a.out)], env={**env, "OMP_NUM_THREADS": "1"},
                          capture_output=True, text=True, check=True).stdout.strip() for _ in range(a.processes)]
    print(f"its inputs in {len(got)} processes: " + ("the same to the byte" if len(set(got)) == 1 else f"NOT THE SAME {got}"))


if __name__ == "__main__":
    main()
