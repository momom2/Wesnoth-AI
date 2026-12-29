"""How wrong a critic's win estimate is (README.md).

    python read_critic.py twins CRITIC [CRITIC ...] --stored DIR --twins ../win_ceiling_20261228/result/twins.json [--out FILE]
        at the twin games' positions (../win_ceiling_20261228/README.md), beside the players' own estimates there
    python read_critic.py games CRITIC --games DIR [DIR ...] --out DIR
        its estimate at every decision of the games, one file a folder: v and both (the players'), critic, z, side, turn,
        kind, logp, p (the summed squares of the law are not logged), game (the record's place in the folder)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tools"), str(REPO / "training" / "metrics" / "win_ceiling_20261228")]

from read_twins import pairs, table  # noqa: E402
from tools.critic import CriticReader, OfSides, idle_processes, open_turns, turns_in_order  # noqa: E402
from tools.pg_positions import RECORD_SUFFIX, read_record  # noqa: E402
from tools.turn_data import copies_in_queue_option, hold_the_mode  # noqa: E402
from wesnoth_ai.pg_records import decisions_of  # noqa: E402

BANDS = (("all", 1, 999), ("turns 1 to 5", 1, 5), ("turns 6 to 10", 6, 10), ("turns 11 to 20", 11, 20), ("turns 21 on", 21, 999))


def both(r: dict) -> float:
    """The mean of the two sides' estimates at a position of twins.json."""
    return r["v"] if not np.isfinite(r["v_other"]) else (r["v"] + r["v_other"]) / 2


def difference(rows: list, a: list, b: list) -> tuple:
    """The own part of the estimates `a` less that of `b` over the same positions, each weighed by its game's length, and its error."""
    w = np.array([r["length"] for r in rows], float)
    d = np.array([pairs(np.array(r["z"], float), x) - pairs(np.array(r["z"], float), y) for r, x, y in zip(rows, a, b)])
    rng = np.random.default_rng(0)
    boot = [np.average(d[i], weights=w[i]) for i in (rng.integers(0, len(w), len(w)) for _ in range(2000))]
    return float(np.average(d, weights=w)), float(np.std(boot))


def at_twins(args, device) -> None:
    rows = json.loads(args.twins.read_text(encoding="utf-8"))["positions"]
    out = {"players, both sides": [both(r) for r in rows]}
    for path in args.critics:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        reader, turns = CriticReader(ck, device), []
        for r in rows:
            rec = read_record(args.stored / r["game"])
            [turn] = open_turns(rec, r["game"], lambda _, ts, __, at=r["fork"]: [next(k for k, t in enumerate(ts) if at in t)], ck)
            assert turn.side == r["side"]
            turns.append(turn)
        out[path.stem] = [float(v[r["fork"] - t.first]) for r, t, v in zip(rows, turns, reader.values(turns))]
    result = {}
    for name, v in out.items():
        of = dict(zip(((r["game"], r["fork"]) for r in rows), v))
        for band, lo, hi in BANDS:
            some = [r for r in rows if lo <= r["turn"] <= hi]
            t = result[f"{name}, {band}"] = table(some, lambda r: of[r["game"], r["fork"]])                    # noqa: B023
            t["against_the_players"] = difference(some, [of[r["game"], r["fork"]] for r in some], [both(r) for r in some])
            print(f"{name:22s} {band:15s} {t['positions']:4d} positions | squared error {t['squared_error'][0]:.3f} | its own part "
                  f"{t['its_own_part'][0]:.3f} ± {t['its_own_part'][1]:.3f}, against the players' {t['against_the_players'][0]:+.3f} ± "
                  f"{t['against_the_players'][1]:.3f} | explains {t['explains'][0]:.1%}, could {t['could_explain'][0]:.1%}")
    if args.out:
        args.out.write_text(json.dumps({"table": result, "values": out}, indent=0), encoding="utf-8")


def at_games(args, device) -> None:
    ck = torch.load(args.critics[0], map_location="cpu", weights_only=True)
    reader, pool = CriticReader(ck, device), idle_processes(args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    for folder in args.games:
        dst = args.out / f"{folder.parent.name}_{folder.name}.npz"
        if dst.exists():
            continue
        t0, paths = time.time(), sorted(folder.glob("*" + RECORD_SUFFIX))
        columns = {k: [] for k in ("critic", "v", "both", "z", "side", "turn", "kind", "logp", "game")}
        waiting = []

        def flush():
            for (g, path, turns), v in zip(waiting, _split(reader.values([t for _, _, ts in waiting for t in ts]), waiting)):
                ds = decisions_of(read_record(path))
                n = len(ds)
                assert sum(t.rows.decisions for t in turns) == n
                for name, x in (("critic", np.concatenate(v)), ("v", np.concatenate([t.own for t in turns])),
                                ("both", np.concatenate([t.both for t in turns])),
                                ("z", np.concatenate([np.full(t.rows.decisions, t.z) for t in turns])),
                                ("side", [d.side for d in ds]), ("turn", np.concatenate([np.full(t.rows.decisions, t.turn) for t in turns])),
                                ("kind", [d.kind for d in ds]), ("logp", [d.logp for d in ds]), ("game", np.full(n, g))):
                    columns[name].append(np.asarray(x, dtype=np.float32 if name in ("critic", "v", "both", "z", "logp") else np.int32))
            waiting.clear()

        for g, (path, turns) in enumerate(zip(paths, turns_in_order(paths, OfSides(), ck, pool))):
            waiting.append((g, path, turns))
            if len(waiting) == 16:
                flush()
        flush()
        out = {k: np.concatenate(v) for k, v in columns.items()}
        np.savez_compressed(dst.with_suffix(".part.npz"), **out)
        dst.with_suffix(".part.npz").replace(dst)
        n = len(out["z"])
        print(f"{folder.parent.name}: {len(paths)} games, {n} decisions, {time.time() - t0:.0f} s | squared error: critic "
              f"{((out['critic'] - out['z']) ** 2).mean():.4f}, own {((out['v'] - out['z']) ** 2).mean():.4f}, both sides' "
              f"{((out['both'] - out['z']) ** 2).mean():.4f}", flush=True)


def _split(values: list, waiting: list):
    """The turns' values, game by game."""
    at = 0
    for _, _, turns in waiting:
        yield values[at:at + len(turns)]
        at += len(turns)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("twins", "games"))
    ap.add_argument("critics", type=Path, nargs="+")
    ap.add_argument("--stored", type=Path, help="the folder of the games the twins were forked from")
    ap.add_argument("--twins", type=Path, default=REPO / "training" / "metrics" / "win_ceiling_20261228" / "result" / "twins.json")
    ap.add_argument("--games", type=Path, nargs="+", default=[])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    copies_in_queue_option(ap)
    args = ap.parse_args()
    hold_the_mode(args)
    if args.copies_in_queue:
        from wesnoth_ai.host_copy import let_copies_run
        let_copies_run()
    (at_twins if args.what == "twins" else at_games)(args, torch.device(args.device))


if __name__ == "__main__":
    main()
