"""The readings due when a leg of the larger network's teaching ends, from the run's own files (docs/large_network_prereg_
20261204.md: step 5, and the lines of departures 15 and 16). It opens no .pt file and writes nothing in the run's folder.

    python leg_end.py RUN FROM TO       the teaching's folder, the leg's first step and its last

Not in these files: the tool's host memory (line (f)), the display driver's log, and the averages' rule
(training/metrics/ema_reading_20261219/ema_rule.py).
"""

import datetime
import json
import re
import sys
from pathlib import Path

import numpy as np

APPLY_COST = 0.088        # s a step, the averages' part of apply_seconds (the entry of 2026-12-21, 17:45, line (e))
UNCOMPARED = ("time", "seconds", "apply_seconds", "own_mb", "others_mb", "retaken.")


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.is_file() else []


def flat(row, before=""):
    for k, v in row.items():
        if isinstance(v, dict):
            yield from flat(v, before + k + ".")
        else:
            yield before + k, v


def when(row):
    return datetime.datetime.strptime(row["time"], "%Y-%m-%d %H:%M:%S")


def ms(steps):
    """A decision's milliseconds, the optimizer's step included: the steps' mean with its standard error, and the ratio
    of the sums."""
    each = np.array([1000 * (s["seconds"] + s["apply_seconds"]) / s["decisions"] for s in steps])
    whole = 1000 * sum(s["seconds"] + s["apply_seconds"] for s in steps) / sum(s["decisions"] for s in steps)
    return f"{each.mean():.2f} +- {each.std(ddof=1) / len(each) ** 0.5:.2f} ms a decision ({whole:.2f} by the sums)"


def weighted(steps, key):
    w = np.array([s["decisions"] for s in steps], float)
    return float((np.array([s[key] for s in steps]) * w).sum() / w.sum())


def main():
    run, first, last = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    log = rows(run / "log.jsonl")
    leg = [s for s in log if first <= s["step"] <= last]
    assert [s["step"] for s in leg] == list(range(first, last + 1)), "the leg's steps are not all logged once"
    taught = sum(s["decisions"] for s in log if s["step"] <= last)
    seconds = sum(s["seconds"] + s["apply_seconds"] for s in leg)
    print(f"steps {first} to {last}: {sum(s['decisions'] for s in leg):,} decisions, {taught:,} since step 1; chunk {leg[-1]['chunk']}")
    print(f"time: {seconds / 3600:.1f} hours of steps, {leg[0]['time']} to {leg[-1]['time']} "
          f"({(when(leg[-1]) - when(leg[0])).total_seconds() / 3600:.1f} hours of clock)")
    print("  the leg: " + ms(leg))
    for a in range(first, last + 1, 200):
        part = [s for s in leg if a <= s["step"] < a + 200]
        print(f"  steps {a} to {part[-1]['step']}: {ms(part)}; {np.mean([s['decisions'] for s in part]):.0f} decisions and "
              f"{np.mean([s['time_steps'] for s in part]):.0f} time steps a step")
    print("the steps' own games, means weighted by decisions, by 200 steps:")
    for key in ("teacher_kl", "policy_ce", "value_se", "teacher_value_se"):
        print(f"  {key:17s}" + " ".join(f"{weighted([s for s in leg if a <= s['step'] < a + 200], key):.3f}" for a in range(first, last + 1, 200)))
    print("  teacher_kl by 100 steps: "
          + " ".join(f"{weighted([s for s in leg if a <= s['step'] < a + 100], 'teacher_kl'):.3f}" for a in range(first, last + 1, 100)))
    probes = [p for p in rows(run / "probe.jsonl") if first <= p["step"] <= last]
    print(f"the held-out games at steps {probes[0]['step']} to {probes[-1]['step']} (the players' value error {probes[-1]['teacher_value_se']:.3f}):")
    for key in ("teacher_kl", "policy_ce", "value_se"):
        print(f"  {key:17s}" + " ".join(f"{p[key]:.3f}" for p in probes))

    # Departure 15's cost lines, over two pairs of the averages' probes: windows of 400 steps from step 5,201, as
    # registered, and a leg from step 9,001, when they are read every 500 steps (item 15, change 12).
    teach = (run / "teach.log").read_text(encoding="utf-8", errors="replace").splitlines()
    saves = [(int(m[1]), float(m[2])) for m in (re.search(r"ema\.pt saved at step (\d+) in ([\d.]+) s", x) for x in teach) if m]
    averages = rows(run / "probe_ema.jsonl")
    print("the averages' cost lines (a: 2%, e: 2.5% of the steps' seconds; d: 5 s for a probe step's swaps):")
    windows = [(a, min(a + 399, 9000)) for a in range(5201, 9001, 400)] + [(a, a + 999) for a in range(9001, last + 1, 1000)]
    for a, b in ((a, min(b, last)) for a, b in windows if a <= last and b >= first):
        window = sum(s["seconds"] for s in log if a <= s["step"] <= b)
        reads = [r for r in averages if a <= r["step"] <= b]
        cost, saved = sum(r["seconds"] for r in reads), [s for step, s in saves if a <= step <= b]
        swaps = {}
        for r in reads:
            swaps[r["step"]] = swaps.get(r["step"], 0.0) + r["swap_seconds"]
        if not reads:
            print(f"  steps {a} to {b}: no probe of the averages")
            continue
        whole = cost + APPLY_COST * (b - a + 1) + sum(saved)
        print(f"  steps {a} to {b}: (a) {cost:.0f} s, {100 * cost / window:.2f}%; (e) {whole:.0f} s, {100 * whole / window:.2f}%; "
              f"(d) {max(swaps.values()):.2f} s at most; {len(saved)} saves, {max(saved):.1f} s at the slowest")

    # The tool's log has a line for each overflow, before its step's. The logged loss scale shows fewer: it stays where it
    # was after an overflow at a step where it was due to double (steps 1,322, 2,705, 3,798 and 6,831).
    overflows, waiting = {}, []
    for x in teach:
        if m := re.search(r"gradient overflowed: run again at loss scale (\d+)", x):
            waiting.append(m[1])
        elif waiting and (m := re.search(r" INFO step (\d+): ", x)):
            overflows[int(m[1])], waiting = waiting, []
    shown = ", ".join(f"{s} ({', '.join(at)})" for s, at in sorted(overflows.items()) if first <= s <= last)
    print(f"overflowed steps (the loss scale each was run again at): {shown or 'none'}; layers not kept together on "
          f"{sum(not s.get('layers_together') for s in leg)} steps; the card: the tool held {max(s['own_mb'] for s in leg):.0f} MB at most, "
          f"the other programs {min(s['others_mb'] for s in leg):.0f} to {max(s['others_mb'] for s in leg):.0f}")
    again = [r for r in rows(run / "log.retaken.jsonl") if first <= r["step"] <= last]
    print(f"steps taken again: {len(again)}")
    now = {s["step"]: dict(flat(s)) for s in leg}
    for r in again:
        old, new = dict(flat(r)), now[r["step"]]
        apart = {k: abs(v - new[k]) / abs(v) if v else abs(new[k]) for k, v in old.items() if not k.startswith(UNCOMPARED) and v != new[k]}
        print(f"  step {r['step']}, first {r['time']}: " + (", ".join(f"{k} apart by {d:.1e} of it" for k, d in apart.items()) or "the same to the bit"))
    start = f"{when(leg[0]):%Y-%m-%d %H:%M:%S}"
    bad = [x for x in teach if x[:19] >= start and re.match(r"\d{4}-", x) and re.search(r" (WARNING|ERROR|CRITICAL) |SET_ASIDE|PG_TEACH_STOPPED", x)]
    print(f"the tool's log since the leg's first step: {len(bad)} warnings, errors or stops" + "".join("\n  " + x[:200] for x in bad))


if __name__ == "__main__":
    main()
