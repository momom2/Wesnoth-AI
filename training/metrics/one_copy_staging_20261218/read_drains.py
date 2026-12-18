"""The figures of DESIGN.md from api_log_steps.py's output: each kind's
calls and host times a time step, the card's idle that the log shows, and
the part of it around the staging copies.

The card is surely idle over [a draining call's return, the next call
that puts work on the card] (every copy, fill and synchronization drains
in the run's mode: DESIGN.md, "What drains"), and over a host-to-card copy
made on an empty queue (no launch since the call before it). The union
of those intervals is "seen". Each card-to-card copy and fill also idles
the card for a part of the call itself, after the queue has run dry and
before the call returns: `o` microseconds each, which the log cannot
show; the totals are given for the `o` on the command line.

Usage: read_drains.py <steps.json> [o ...]"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from statistics import median
from typing import Dict, List, Tuple

WAITS = ("d2d", "memset", "h2d", "d2h", "sync")
STAGING = ("h2d", "h2d_dur", "sync")


def merged(intervals: List[Tuple[int, int]]) -> int:
    """The length of a union of intervals."""
    total, end = 0, None
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if end is None or a > end:
            total, end = total + b - a, b
        elif b > end:
            total, end = total + b - end, b
    return total


def idle_intervals(events: list) -> Dict[str, List[Tuple[int, int]]]:
    """A segment's seen idle intervals by the kind of call that opens them."""
    out: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for i, (kind, _, _, t_in, t_out, _, next_work, _, _, _) in enumerate(events):
        if t_out is None:
            continue
        out[kind].append((t_out, next_work if next_work is not None else t_out))
        if kind in ("h2d", "d2h") and (events[i - 1][7] if i else 0) == 0:
            out[kind + "_dur"].append((t_in, t_out))
    return out


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as f:
        data = json.load(f)
    o_values = [float(x) for x in sys.argv[2:]] or [0.0, 40.0, 80.0]
    segs = data["segments"]
    steps = {k: v for k, v in segs.items() if k.startswith("1:")}
    T = sum(1 for k in steps if ":f" in k)
    by_time = sorted(segs, key=lambda k: segs[k]["t0"])
    next_t0 = {a: segs[b]["t0"] for a, b in zip(by_time, by_time[1:])}

    print(f"{T} time steps; the log's {data['lines']:,} lines, {data['markers']} markers of {data['labels']}")
    print("\nEach kind, a time step: calls, host time inside them, the gap after them")
    per_kind = defaultdict(list)
    for label, s in steps.items():
        part = "f" if ":f" in label else "r"
        for kind, _, nbytes, t_in, t_out, _, next_work, _, _, _ in s["events"]:
            if t_out is not None:
                per_kind[(part, kind)].append((t_out - t_in, None if next_work is None else next_work - t_out))
    for (part, kind), v in sorted(per_kind.items()):
        durations = sorted(x[0] for x in v)
        gaps = [x[1] for x in v if x[1] is not None]
        print(f"  {part} {kind:6s} {len(v) / T:5.1f} calls; inside: min {durations[0]} us, median "
              f"{median(durations):.0f} us, {sum(durations) / T / 1e3:6.2f} ms; gap after: median "
              f"{median(gaps) if gaps else 0:.0f} us, {sum(gaps) / T / 1e3:.2f} ms")

    print("\nSegments: span, time inside the draining calls, the rest (mean, ms)")
    for part in ("f", "r"):
        rows = []
        for label in steps:
            if (":" + part) in label and label in next_t0:
                span = next_t0[label] - steps[label]["t0"]
                waits = sum(e[4] - e[3] for e in steps[label]["events"] if e[4] is not None and e[0] in WAITS)
                rows.append((span, waits, steps[label]["launches"]))
        n = len(rows)
        print(f"  {part}: span {sum(r[0] for r in rows) / n / 1e3:.1f}, inside {sum(r[1] for r in rows) / n / 1e3:.1f}, "
              f"rest {sum(r[0] - r[1] for r in rows) / n / 1e3:.1f}; launches {sum(r[2] for r in rows) / n:.0f}")

    print("\nSeen idle a segment (us): every interval, and those of the staging copies and their syncs")
    total_seen = 0.0
    for part in ("f", "r"):
        seen, staging = [], []
        for label in steps:
            if (":" + part) not in label:
                continue
            iv = idle_intervals(steps[label]["events"])
            seen.append(merged([x for v in iv.values() for x in v]))
            staging.append(merged([x for k in STAGING for x in iv.get(k, [])]))
        total_seen += sum(seen) / T
        print(f"  {part}: all median {median(seen):.0f} mean {sum(seen) / len(seen):.0f}; "
              f"staging median {median(staging):.0f} mean {sum(staging) / len(staging):.0f}")
    fills = sum(1 for s in steps.values() for e in s["events"] if e[0] in ("d2d", "memset")) / T
    print(f"\nSeen idle, a time step: {total_seen / 1e3:.2f} ms")
    for o in o_values:
        print(f"  with o = {o:.0f} us for each of {fills:.1f} card-to-card copies and fills: "
              f"{(total_seen + o * fills) / 1e3:.2f} ms")


if __name__ == "__main__":
    main()
