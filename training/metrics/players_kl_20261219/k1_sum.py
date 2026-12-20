"""The readings of k1_read.py, summed up (no torch, no game read).

For each network in readings.jsonl: its probe KL with a standard error
clustered by game (8 games), its own match where the simple loop's
matches.json or the teaching's legs.json holds one (all raw:t1 against the
reference's raw:t0+eo-1.5, fp16 serving), and, against the student's
reading (leg4000 by default) on the same 4,956 decisions, the paired
difference with its clustered error. Then:
- the teacher-level reading, K_teacher: the mean KL of the stored networks
  of rounds 736 to 1040, the span k1_prereg.md registered (the loop's
  level, +195.6, read flat to round 992 and carried over the input change
  at round 1028), and beside it the same mean over rounds 736 to 1024
  only (the epoch-14 networks, a secondary reading);
- the lag table: each game-side's KL by the reading network's round less
  its player's round;
- the probe-scale map: Elo against the student's probe KL at legs 1 to 4
  (probe.jsonl, legs.json), a straight line weighted by the matches'
  errors, and the KL it puts at the teachers' level.

    python k1_sum.py --runs <the runs' folder> [--student leg4000] [--file readings.jsonl]

(--runs, or K1_RUNS: k1_paths.py. No torch is imported and no game read.)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

from k1_paths import Runs, runs

HERE = Path(__file__).resolve().parent
# K_teacher's span as k1_prereg.md registered it, then the epoch-14 part of it (a secondary reading).
TEACHERS = (736, 1040)
TEACHERS_EPOCH14 = (736, 1024)
# The loop's level (docs/status.md, "To round 992 the twenty-four matches average +195.6 ± 2.9 and are
# flat"; docs/simple_loop_prereg_20261117.md, the result of 2026-12-08: "the level is +195.6").
LEVEL = 195.6


def jsonl(path: Path) -> List[Dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def rows_of(mode: str, net: str) -> Dict[str, List[float]]:
    data = json.loads((HERE / "k1_rows" / f"{mode}_{net}.json").read_text(encoding="utf-8"))
    return {k: v["d"] for k, v in data.items()}


def clustered(values: Dict[str, List[float]]) -> Tuple[float, float, int]:
    """(the decision-weighted mean, its standard error clustered by game,
    the decisions) of per-decision values keyed "game:side"."""
    games: Dict[str, List[float]] = {}
    for key, v in values.items():
        games.setdefault(key.rsplit(":", 1)[0], []).extend(v)
    n = sum(len(v) for v in games.values())
    mean = sum(sum(v) for v in games.values()) / n
    g = len(games)
    var = sum((sum(v) - mean * len(v)) ** 2 for v in games.values()) / n ** 2 * g / max(1, g - 1)
    return mean, math.sqrt(var), n


def matches(where: Runs) -> Dict[str, Tuple[float, float]]:
    out = {}
    if (where.loop / "matches.json").is_file():
        for r in json.loads((where.loop / "matches.json").read_text(encoding="utf-8")):
            out[f"s{int(r['step']):04d}"] = (float(r["elo"]), float(r["se"]))
    if (where.run / "legs.json").is_file():
        for r in json.loads((where.run / "legs.json").read_text(encoding="utf-8")):
            out[f"leg{int(r['step'])}"] = (float(r["elo"]), float(r["se"]))
    return out


def probe_map(run: Path) -> Tuple[float, float, float]:
    """(a, b, chi2): Elo = a + b x the student's probe KL, weighted by the
    leg matches' errors."""
    probes = {int(r["step"]): float(r["teacher_kl"]) for r in jsonl(run / "probe.jsonl")}
    pts = [(probes[int(r["step"])], float(r["elo"]), float(r["se"]))
           for r in json.loads((run / "legs.json").read_text(encoding="utf-8")) if int(r["step"]) in probes]
    w = sum(1 / s ** 2 for _, _, s in pts)
    mx = sum(x / s ** 2 for x, _, s in pts) / w
    my = sum(y / s ** 2 for _, y, s in pts) / w
    sxx = sum((x - mx) ** 2 / s ** 2 for x, _, s in pts)
    b = sum((x - mx) * (y - my) / s ** 2 for x, y, s in pts) / sxx
    a = my - b * mx
    return a, b, sum((y - a - b * x) ** 2 / s ** 2 for x, y, s in pts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--student", default="leg4000")
    ap.add_argument("--file", default="readings.jsonl")
    ap.add_argument("--mode", default="probe", help="the rows' mode (probe; game for a timing file)")
    ap.add_argument("--runs", default=None, help="the runs' folder (default: K1_RUNS)")
    args = ap.parse_args()
    where = runs(args.runs)
    readings = {r["net"]: r for r in jsonl(HERE / args.file) if r["mode"] == args.mode}
    elo = matches(where)
    student = rows_of(args.mode, args.student) if args.student in readings else None
    a, b, chi2 = probe_map(where.run)
    print(f"probe-scale map (legs 1-4): Elo = {a:.1f} {b:+.1f} x KL (chi2 {chi2:.2f}); "
          f"the teachers' +{LEVEL} sits at KL {(LEVEL - a) / b:.3f}")
    print(f"{'net':>8} {'KL':>7} {'se':>6} {'dec':>5} {'match':>15} {'map Elo':>8} {'student-net':>12} {'se':>6}")
    teacher: Dict[Tuple[int, int], List[float]] = {TEACHERS: [], TEACHERS_EPOCH14: []}
    for net in sorted(readings, key=lambda x: (not x.startswith("s"), x)):
        r = readings[net]
        rows = rows_of(args.mode, net)
        kl, se, n = clustered(rows)
        m = elo.get(net)
        line = f"{net:>8} {kl:7.4f} {se:6.4f} {n:5d} {('%+.1f +- %.1f' % m) if m else '-':>15} {a + b * kl:8.1f}"
        if student is not None and net != args.student and set(rows) == set(student):
            diff = {k: [x - y for x, y in zip(student[k], rows[k])] for k in rows}
            dk, ds, _ = clustered(diff)
            line += f" {dk:12.4f} {ds:6.4f}"
        print(line)
        for span, kls in teacher.items():
            if net.startswith("s") and net[1:].isdigit() and span[0] <= int(net[1:]) <= span[1]:
                kls.append(kl)
    for span, kls in teacher.items():
        if kls:
            mean = sum(kls) / len(kls)
            sd = math.sqrt(sum((x - mean) ** 2 for x in kls) / max(1, len(kls) - 1))
            what = "K_teacher, the registered span" if span == TEACHERS else "the epoch-14 part, secondary"
            print(f"teacher-level networks (rounds {span[0]}-{span[1]}, {len(kls)} read; {what}): mean KL "
                  f"{mean:.4f}, spread (sd) {sd:.4f}, min {min(kls):.4f}, max {max(kls):.4f}; "
                  f"the probe-scale map there: {a + b * mean:+.0f}")
    print("by action kind: KL (decisions)")
    for net in sorted(readings, key=lambda x: (not x.startswith("s"), x)):
        kinds = readings[net]["kinds"]
        print(f"  {net}: " + "; ".join(f"{k} {v['teacher_kl']:.3f} ({v['decisions']})" for k, v in sorted(kinds.items())))
    print("lag table: each game-side's KL by (reading round - player round)")
    for net in sorted(x for x in readings if x.startswith("s") and x[1:].isdigit()):
        r = readings[net]
        cells = [f"{s['game'][5:20]}:{s['side']} {int(net[1:]) - s['player_round']:+4d} {s['teacher_kl']:.3f}"
                 for s in r["sides"] if s["player_round"] is not None]
        print(f"  {net}: " + "; ".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
