"""The readings' table (no torch, no game read): for each network read on
the probe, its strength where a match holds one, teacher_kl with its
error clustered by game, policy_ce, value_ce, the spread of its 15
game-sides' KL, and the paired difference student - network; then the
pairs of k1_pair.py.

    python k1_table.py --runs <the runs' folder> [--student leg4000]

(--runs, or K1_RUNS: k1_paths.py. No torch is imported and no game read.)
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, Optional, Tuple

from k1_paths import Runs, runs
from k1_sum import clustered, jsonl, rows_of

HERE = Path(__file__).resolve().parent


def strength(net: str, where: Runs) -> Optional[Tuple[str, str]]:
    """(the match's Elo with its error and tag, its source) for a network
    with a match against the reference."""
    if net.startswith("s") and net[1:].isdigit():
        path = where.loop / "matches" / f"step_{int(net[1:]):04d}" / "result.json"
        if path.is_file():
            r = json.loads(path.read_text(encoding="utf-8"))
            tag = "raw:t1" if float(r.get("decode", ["", "", "", "1"])[3]) == 1 else "?"
            return (f"{r['elo']:+.1f} +- {r['se']:.1f} ({tag}, {r['decisive']} dec.)",
                    f"simple_loop/matches/step_{int(net[1:]):04d}/result.json")
    if net.startswith("leg") and net[3:].isdigit():
        for r in json.loads((where.run / "legs.json").read_text(encoding="utf-8")):
            if int(r["step"]) == int(net[3:]):
                return (f"{r['elo']:+.1f} +- {r['se']:.1f} (raw:t1, {r['decisive']} dec.)", "teaching/legs.json")
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--student", default="leg4000")
    ap.add_argument("--runs", default=None, help="the runs' folder (default: K1_RUNS)")
    args = ap.parse_args()
    where = runs(args.runs)
    readings: Dict[str, Dict] = {r["net"]: r for r in jsonl(HERE / "readings.jsonl") if r["mode"] == "probe"}
    student = rows_of("probe", args.student) if args.student in readings else None
    order = sorted(readings, key=lambda x: (x.startswith("leg"), -int(x[1:]) if x[1:].isdigit() else 0,
                                            int(x[3:]) if x.startswith("leg") else 0))
    print(f"{'net':>8} | {'strength vs reference':>28} | {'teacher_kl':>16} | {'policy_ce':>9} | {'value_ce':>8} | "
          f"{'sides: min / median / max (sd)':>32} | {'student - net':>15} | wall s")
    for net in order:
        r = readings[net]
        rows = rows_of("probe", net)
        kl, se, n = clustered(rows)
        sides = [s["teacher_kl"] for s in r["sides"]]
        st = strength(net, where)
        diff = ""
        if student is not None and net != args.student and set(rows) == set(student):
            dk, ds, _ = clustered({k: [x - y for x, y in zip(student[k], rows[k])] for k in rows})
            diff = f"{dk:.4f} +- {ds:.4f}"
        wall = r["seconds"].get("all", 0.0)
        print(f"{net:>8} | {(st[0] if st else '-'):>28} | {r['teacher_kl']:.4f} +- {se:.4f} | {r['policy_ce']:9.4f} | "
              f"{r['value_ce']:8.4f} | {min(sides):.3f} / {statistics.median(sides):.3f} / {max(sides):.3f} "
              f"({statistics.pstdev(sides):.3f}) | {diff:>15} | {wall:.0f}")
        if abs(kl - r["teacher_kl"]) > 1e-6 or n != r["decisions"]:
            print(f"   (rows and row disagree: {kl} vs {r['teacher_kl']}, {n} vs {r['decisions']})")
    pairs = HERE / "pairs.jsonl"
    if pairs.is_file():
        print("\npairs (exact KL of the joint legal laws, nats a decision; H the laws' entropies)")
        print(f"{'A':>6} {'B':>6} | {'KL(A||B)':>9} {'KL(B||A)':>9} | {'H_A':>6} {'H_B':>6} {'H_player':>8} | "
              f"{'sides KL(A||B) min/med/max':>27} | checks")
        for r in jsonl(pairs):
            s = [x["kl_ab"] for x in r["sides"]]
            c = r["checks"]
            worst = max(c["a"]["logp_max_abs"], c["b"]["logp_max_abs"])
            masses = (min(c["a"]["mass_min"], c["b"]["mass_min"]), max(c["a"]["mass_max"], c["b"]["mass_max"]))
            print(f"{r['a']:>6} {r['b']:>6} | {r['kl_ab']:9.5f} {r['kl_ba']:9.5f} | {r['H_a']:6.4f} {r['H_b']:6.4f} "
                  f"{r['H_player']:8.4f} | {min(s):.4f} / {statistics.median(s):.4f} / {max(s):.4f} | "
                  f"logp {worst:.1e}, mass {masses[0]:.6f}..{masses[1]:.6f}")
    # The lag curve: each (small network, taught game-side) KL by the reading round less the player's round,
    # binned; decision-weighted within a bin.
    cells = []
    for net, r in readings.items():
        if net.startswith("s") and net[1:].isdigit():
            for s in r["sides"]:
                if s["player_round"] is not None:
                    cells.append((int(net[1:]) - s["player_round"], s["teacher_kl"], s["decisions"]))
    if cells:
        print("\nlag curve: game-side KL by (reading round - player round), decision-weighted per bin")
        for lo, hi in ((-400, -201), (-200, -101), (-100, -1), (0, 100), (101, 200), (201, 300), (301, 400)):
            sel = [(k, n) for lag, k, n in cells if lo <= lag <= hi]
            if sel:
                m = sum(k * n for k, n in sel) / sum(n for _, n in sel)
                print(f"  lag {lo:+4d}..{hi:+4d}: {len(sel):3d} cells, KL {m:.4f} "
                      f"(cells min {min(k for k, _ in sel):.3f}, max {max(k for k, _ in sel):.3f})")
        print("  (the bins hold different game-sides: the far negative lags are early networks on the late,"
              " easier players' games, the far positive ones late networks on the early players'; k2_rows.py's"
              " matched test reads the same game-side before and after its player)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
