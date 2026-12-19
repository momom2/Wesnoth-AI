"""The record's remaining numbers, from the files already written (no torch,
no game read): the sanity readings against probe.jsonl, the CPU readings'
repeats, K_teacher on the registered span and on its epoch-14 part with
the matches of the networks in each, the maps' values there, the action
kinds against the teachers' range, the pairs' checks and entropies, and
the probe's latest rows.

    python k3_record.py --runs <the runs' folder>      (or K1_RUNS: k1_paths.py)
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from k1_paths import Runs, runs
from k1_sum import TEACHERS, TEACHERS_EPOCH14, clustered, jsonl, probe_map, rows_of

HERE = Path(__file__).resolve().parent
LEVEL = 195.6
FORECAST = (560.5, -754.9)       # the forecast's map, Elo = 560.5 - 754.9 x KL (its entry of 2026-12-19, 11:10)
READ = ("teacher_kl", "policy_ce", "value_ce")


def loop_match(net: str, where: Runs) -> Optional[Tuple[float, float]]:
    """(Elo, se) of a simple-loop network's own match, raw:t1 against the
    reference's decode, or None."""
    path = where.loop / "matches" / f"step_{int(net[1:]):04d}" / "result.json"
    if not path.is_file():
        return None
    r = json.loads(path.read_text(encoding="utf-8"))
    return float(r["elo"]), float(r["se"])


def small(net: str) -> Optional[int]:
    return int(net[1:]) if net.startswith("s") and net[1:].isdigit() else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", default=None, help="the runs' folder (default: K1_RUNS)")
    where = runs(ap.parse_args().runs)
    readings: Dict[str, Dict] = {r["net"]: r for r in jsonl(HERE / "readings.jsonl") if r["mode"] == "probe"}
    pairs = jsonl(HERE / "pairs.jsonl")
    probe = {int(r["step"]): r for r in jsonl(where.run / "probe.jsonl")}

    print("1. sanity: the CPU's float32 reading against probe.jsonl's (the card, float16 autocast)")
    for net in ("leg3000", "leg4000"):
        r = readings[net]
        ref = probe[int(r["teaching_step"]) if r.get("teaching_step") is not None else int(net[3:])]
        deltas = ", ".join(f"{k} {r[k]:.5f} vs {ref[k]:.5f} ({r[k] - ref[k]:+.1e})" for k in READ)
        print(f"   {net}: {r['game_sides']} vs {ref['game_sides']} game-sides, {r['decisions']} vs {ref['decisions']} "
              f"decisions; {deltas}; CPU read {r['time']}, card read {ref['time']}")

    print("2. repeats: a network read again in another process (k1_pair's passes) against its readings.jsonl row")
    worst, repeats = 0.0, 0
    for p in pairs:
        cells = []
        for side, net in (("readings_a", p["a"]), ("readings_b", p["b"])):
            r = readings.get(net)
            if r is None or (r.get("read_by") == "k1_pair.py" and r["time"] == p["time"]):
                cells.append(f"{net}: its row is this reading")
                continue
            d = max(abs(p[side][k] - r[k]) for k in READ)
            worst, repeats = max(worst, d), repeats + 1
            cells.append(f"{net} against its row of {r['time'][11:16]}: {d:.1e}")
        print(f"   pair {p['a']}-{p['b']} ({p['time'][11:16]}): " + "; ".join(cells))
    print(f"   largest difference over the {repeats} repeats (teacher_kl, policy_ce, value_ce): {worst:.1e}")

    print("3. K_teacher (probe teacher_kl of the stored small networks), the maps there")
    a, b, chi2 = probe_map(where.run)
    for span, what in ((TEACHERS, "registered span (k1_prereg.md)"), (TEACHERS_EPOCH14, "epoch-14 part, secondary")):
        nets = sorted(n for n in readings if small(n) is not None and span[0] <= small(n) <= span[1])
        kls = [readings[n]["teacher_kl"] for n in nets]
        mean, sd = statistics.mean(kls), statistics.stdev(kls)
        m = {n: loop_match(n, where) for n in nets}
        elos = [v[0] for v in m.values() if v]
        print(f"   rounds {span[0]}-{span[1]} ({what}): {len(nets)} networks {', '.join(nets)}")
        print(f"     mean {mean:.4f}, sd {sd:.4f}, min {min(kls):.4f} ({nets[kls.index(min(kls))]}), "
              f"max {max(kls):.4f} ({nets[kls.index(max(kls))]})")
        print(f"     their matches: {len(elos)} of {len(nets)}, {min(elos):+.1f} to {max(elos):+.1f} "
              f"(mean {statistics.mean(elos):+.1f}); no match: {[n for n in nets if not m[n]]}")
        print(f"     the probe-scale map (Elo = {a:.1f} {b:+.1f} KL, chi2 {chi2:.2f}) at the mean: {a + b * mean:+.0f}; "
              f"the forecast's map: {FORECAST[0] + FORECAST[1] * mean:+.0f}")
        # The mean's error: the networks share the 8 games, so it is clustered by game on the decisions' mean
        # over the networks, not the networks' spread.
        per = [rows_of("probe", n) for n in nets]
        averaged = {k: [sum(v) / len(v) for v in zip(*(rows[k] for rows in per))] for k in per[0]}
        km, kse, _ = clustered(averaged)
        print(f"     the mean with its error clustered by game (the networks share the games): {km:.4f} +- {kse:.4f}")
    print(f"   the probe-scale map puts +{LEVEL} at KL {(LEVEL - a) / b:.3f}; the forecast's map at "
          f"{(LEVEL - FORECAST[0]) / FORECAST[1]:.3f} (its step-game windows)")
    legs = {int(r["step"]): (probe[int(r["step"])]["teacher_kl"], float(r["elo"]))
            for r in json.loads((where.run / "legs.json").read_text(encoding="utf-8")) if int(r["step"]) in probe}
    steps = sorted(legs)
    slopes = [f"{s0}-{s1}: {(legs[s1][1] - legs[s0][1]) / (legs[s0][0] - legs[s1][0]):.0f}"
              for s0, s1 in zip(steps, steps[1:])]
    print(f"   the legs' local slopes on the probe's scale, Elo a nat: {'; '.join(slopes)}")
    span = [readings[n]["teacher_kl"] for n in readings if small(n) is not None and TEACHERS[0] <= small(n) <= TEACHERS[1]]
    x0, y0 = legs[steps[-1]]
    x1 = statistics.mean(span)
    slope = (LEVEL - y0) / (x0 - x1)
    print(f"   the chord from step {steps[-1]} ({x0:.4f}, {y0:+.1f}) to the teachers' point ({x1:.4f}, +{LEVEL}): "
          f"{slope:.1f} Elo a nat; on it KL 0.483 reads {y0 + (x0 - 0.483) * slope:+.1f} and 0.51 reads "
          f"{y0 + (x0 - 0.51) * slope:+.1f}")
    alls = sorted(n for n in readings if small(n) is not None)
    kls = {n: readings[n]["teacher_kl"] for n in alls}
    print(f"   all {len(alls)} small networks read: {min(kls.values()):.4f} to {max(kls.values()):.4f}; "
          f"their matches {min(loop_match(n, where)[0] for n in alls if loop_match(n, where)):+.1f} to "
          f"{max(loop_match(n, where)[0] for n in alls if loop_match(n, where)):+.1f}")

    print("4. by action kind: the student's KL against the small networks' range (decisions)")
    student = readings["leg4000"]["kinds"]
    for kind in ("move", "recruit", "attack", "end_turn"):
        span = [readings[n]["kinds"][kind]["teacher_kl"] for n in alls
                if TEACHERS[0] <= small(n) <= TEACHERS[1]]
        every = [readings[n]["kinds"][kind]["teacher_kl"] for n in alls]
        print(f"   {kind} ({student[kind]['decisions']}): leg4000 {student[kind]['teacher_kl']:.3f}, leg3000 "
              f"{readings['leg3000']['kinds'][kind]['teacher_kl']:.3f}; rounds {TEACHERS[0]}-{TEACHERS[1]} "
              f"{min(span):.3f} to {max(span):.3f} (mean {statistics.mean(span):.3f}); all small networks "
              f"{min(every):.3f} to {max(every):.3f}")

    print("5. pairs (k1_pair.py): the checks over every row, the entropies")
    mass = max(abs(c[k] - 1) for p in pairs for c in p["checks"].values() for k in ("mass_min", "mass_max"))
    logp = max(c["logp_max_abs"] for p in pairs for c in p["checks"].values())
    mism = sum(int(c.get("mask_mismatch_steps", 0)) for p in pairs for c in p["checks"].values())
    print(f"   {len(pairs)} rows, {sum(p['decisions'] for p in pairs)} decisions in all: largest |mass - 1| {mass:.1e}, "
          f"largest logged-logp difference {logp:.1e}, steps whose masks differed {mism}")
    print(f"   H(s1040) {pairs[0]['H_a']:.4f}; the players' logged H {pairs[0]['H_player']:.4f}")
    for p in pairs:
        print(f"   {p['b']:>8}: H {p['H_b']:.4f}; KL(s1040||B) {p['kl_ab']:.5f}, KL(B||s1040) {p['kl_ba']:.5f}")

    print("6. the probe's latest rows (probe.jsonl, card float16): step, teacher_kl, time")
    latest: List[str] = [f"{s} {probe[s]['teacher_kl']:.4f} ({probe[s]['time'][5:16]})" for s in sorted(probe)
                         if s >= 4000]
    print("   " + "; ".join(latest))

    print("7. the student's paired difference to each small network (leg4000 - net, same decisions)")
    st = rows_of("probe", "leg4000")
    diffs = []
    for n in alls:
        rows = rows_of("probe", n)
        diffs.append(clustered({k: [x - y for x, y in zip(st[k], rows[k])] for k in rows})[0])
    print(f"   {min(diffs):.3f} to {max(diffs):.3f}")

    print("8. k2_redo.py's independent re-runs (the unmodified TeachPass.read) against k1's rows")
    for r in jsonl(HERE / "k2_redo.jsonl"):
        row = r["row"]
        identity = row["teacher_kl"] - row["policy_ce"] - r["mean_logged_logp"]
        print(f"   {r['net']} on {r['game']} ({r['time'][11:16]}): {row['game_sides']} sides, {row['decisions']} "
              f"decisions; teacher_kl {row['teacher_kl']:.6f} against k1's rows {r['k1_rows_kl']:.6f} "
              f"({r['delta_kl_redo_minus_k1']:+.1e}); logged logp within {r['k1_logp_max_abs_diff']:.1e}; "
              f"teacher_kl - policy_ce - mean logged logp {identity:+.1e}; the probe's games as k1's: "
              f"{r['probe_games_match_k1']}; {r['seconds']:.0f} s")

    print("9. the run's time a decision (log.jsonl: the steps' seconds over their decisions) around these readings")
    log = [r for r in jsonl(where.run / "log.jsonl") if int(r.get("step", 0)) >= SPEED[0][0]]
    for lo, hi in SPEED:
        sel = [r for r in log if lo <= int(r["step"]) <= hi]
        if sel:
            ms = 1000 * sum(float(r["seconds"]) for r in sel) / sum(int(r["decisions"]) for r in sel)
            print(f"   steps {lo}-{min(hi, int(sel[-1]['step']))} ({sel[0]['time'][11:16]} to {sel[-1]['time'][11:16]}, "
                  f"{len(sel)} steps, layers kept together {sorted({r.get('layers_together') for r in sel})}): "
                  f"{ms:.1f} ms a decision")
    return 0


# The windows of log.jsonl read in section 9: from departure 14's start (step 4,623) to the stop for pause F; from
# the relaunch to step 4,823 (the small networks' and leg3000's readings ran 16:18 to 18:55); steps 4,824 to 4,870
# (leg4000's pair reading, 19:05 to 20:16); and steps 4,871 to 4,880 (to 20:41, the checks after the paths moved),
# fixed so that the output reproduces as the run goes on.
SPEED = ((4623, 4726), (4728, 4823), (4824, 4870), (4871, 4880))


if __name__ == "__main__":
    raise SystemExit(main())
