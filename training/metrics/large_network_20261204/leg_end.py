"""The readings due when a leg of the larger network's teaching ends, from the run's own files (docs/large_network_prereg_
20261204.md: step 5, and the lines of departures 15 and 16). It opens no .pt file and writes nothing in the run's folder.

    python leg_end.py RUN FROM TO                  the teaching's folder, the leg's first step and its last
    python leg_end.py RUN --against RESULT.json    the run's steps against the same ones computed apart (`against`)

Not in these files: the tool's host memory (line (f)), the display driver's log, and the averages' rule
(training/metrics/ema_reading_20261219/ema_rule.py).
"""

import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
APPLY_COST = 0.088        # s a step, the averages' part of apply_seconds (the entry of 2026-12-21, 17:45, line (e))
INPUTS = ("group", "decisions", "time_steps", "shadow", "teacher_value_se", "lr")       # what a step is given
LOSSES = ("policy_ce", "teacher_kl", "value_ce", "value_se")                            # what its forward gives
GRAD_LINE = 1e-12         # departure 16's line for a step taken again whose losses are the same (item 16)
FIX = "36321705"          # from this merge on, every row's gradient is added in a fixed order on the card (item 16, change 6)
# Under the code before the fix, the first step of a stretch whose losses part, in nats over the root of its decisions: over
# six times what one changed last bit gives, 0.0016 and 0.0003 (training/metrics/last_bit_20261224/README.md; item 16, change
# 6). The policy's cross-entropy and the KL move by the same nats.
PART_LINES = {"policy_ce": 0.01, "teacher_kl": 0.01, "value_ce": 0.002}


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.is_file() else []


def when(row):
    return datetime.datetime.strptime(row["time"], "%Y-%m-%d %H:%M:%S")


def ms(steps):
    """A decision's milliseconds, the optimizer's step included: the steps' mean with its standard error, and the ratio
    of the sums."""
    each = np.array([1000 * (s["seconds"] + s["apply_seconds"]) / s["decisions"] for s in steps])
    whole = 1000 * sum(s["seconds"] + s["apply_seconds"] for s in steps) / sum(s["decisions"] for s in steps)
    return f"{each.mean():.2f} +- {each.std(ddof=1) / len(each) ** 0.5:.2f} ms a decision ({whole:.2f} by the sums)"


def apart(old, new, keys):
    """How far two rows are apart over `keys`, as a share of the larger: 0 where every one is the same to the bit."""
    return max((abs(old[k] - new[k]) / max(abs(old[k]), abs(new[k])) for k in keys if old[k] != new[k]), default=0.0)


def in_turn(log, first, last):
    """Item 19's readings: the steps from `first` to `last` whose layers were not all kept together, and the most that the
    tool held there up to a process's first step kept together, after which it holds more."""
    steps, most, kept, before = [], 0.0, False, 0.0
    for s in log:
        own = s.get("own_mb")                                  # what the process held over the steps before this one
        if own is None:
            continue
        kept = kept and own > before - 200                     # a new process holds less than the one before it
        if first <= s["step"] <= last:
            if not kept:
                most = max(most, own)
            if not s["layers_together"]:
                steps.append(s)
        kept, before = kept or s["layers_together"], own
    return steps, most


def start_of(run, row):
    """(the commit, the line) of the tool's start that took a row of the run's logs, from the runner's log."""
    text = (run / "runner.log").read_text(encoding="utf-8", errors="replace")
    starts = re.findall(r"^((\S+ \S+) leg to step \d+: scripts/teach_local\.py .*; code (\w+).*)$", text, re.M)
    line, _, code = [s for s in starts if s[1] <= row["time"]][-1]
    return code, line


def repeats(run):
    """For a row of the run's logs, whether the code that took the step is FIX or comes after it."""
    held = {}

    def of(row):
        code, _ = start_of(run, row)
        if code not in held:
            held[code] = subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor", FIX, code],
                                        capture_output=True).returncode
            assert held[code] in (0, 1), f"git does not know the commit that took step {row['step']}: {code}"
        return held[code] == 0
    return of


def taken_again(again, log, repeats):
    """The steps computed twice, a stretch for each start that went back to a save, by departure 16's criterion (item 16,
    change 6). Where `repeats(row)` holds for both takings, every one must be the same to the bit. Under the code before,
    the update of the encoder's group may differ from the first step on, because the row that does not repeat is in it. So
    the later steps start from weights that may be a last bit apart, and sooner or later their losses part: at first by a
    rounding's size (PART_LINES), then by more as the weights differ more, which has no line."""
    print(f"steps taken again: {len(again)}")
    stretches = {}
    for r in sorted(again, key=lambda r: r["step"]):
        stretches.setdefault(r["retaken"]["time"], []).append((r, log[r["step"]]))
    for pairs in stretches.values():
        first, strict = pairs[0][0], all(repeats(r) for pair in pairs for r in pair)
        over = [f"other inputs at step {o['step']}" for o, n in pairs if any(o[k] != n[k] for k in INPUTS)]
        # The losses are read before the loss scale is applied, so they are still compared at the step where the scales part.
        scaled = next((i for i, (o, n) in enumerate(pairs) if o["loss_scale"] != n["loss_scale"]), len(pairs))
        same = next((i for i, (o, n) in enumerate(pairs[:scaled + 1]) if apart(o, n, LOSSES)), min(scaled + 1, len(pairs)))
        alike = pairs[:min(same, scaled)]
        grad = max((apart(o, n, ["grad_norm"]) for o, n in alike), key=lambda x: (x != x, x), default=0.0)     # a NaN first
        moved = {}
        for o, n in alike:
            for k in o["update_norms"]:
                if o["update_norms"][k] != n["update_norms"][k]:
                    moved.setdefault(k, []).append(o["step"])
        print(f"  steps {first['step']} to {pairs[-1][0]['step']}, first {first['time']}, again {pairs[0][1]['time']}: the losses the "
              f"same to the bit on {same} of {len(pairs)}; on {len(alike)} of those grad_norm within {grad:.1e}, updates apart: "
              + (", ".join(f"{k} on {len(v)}, first at step {v[0]}" for k, v in moved.items()) or "none"))
        layers = [o["step"] for o, n in pairs if o["layers_together"] != n["layers_together"]]
        if layers:
            print(f"    the layers kept together in one taking only on {len(layers)} of them, first at step {layers[0]}")
        if not grad <= (0.0 if strict else GRAD_LINE):
            over.append(f"grad_norm {grad:.1e} apart at the same losses")
        others = [k for k in moved if strict or k != "encoder"]
        if others:
            over.append(f"the update of {', '.join(others)} apart at the same losses"
                        + ("" if strict or others != ["trunk"] else " (harmless where a time step holds over 3,072 tokens)"))
        if same < min(scaled + 1, len(pairs)):
            o, n = pairs[same]
            print(f"    from step {o['step']} on the losses are apart: by {apart(o, n, LOSSES):.1e} there ("
                  + ", ".join(f"{k} {abs(o[k] - n[k]) * o['decisions']:.3f} nats" for k in PART_LINES)
                  + f" over {o['decisions']} decisions), at most "
                  + ", ".join(f"{k} {max(apart(o, n, [k]) for o, n in pairs[same:]):.1e}" for k in (*LOSSES, "grad_norm")))
            if strict or o["step"] == o["retaken"]["from_step"] + 1:
                over.append(f"the losses differ at step {o['step']}")
            elif not all(abs(o[k] - n[k]) * o["decisions"] ** 0.5 <= line for k, line in PART_LINES.items()):
                over.append(f"the losses part at step {o['step']} by more than a rounding gives")
        if scaled <= same and scaled < len(pairs):
            # A save holds the loss scale, not for how many steps it has stood: the scale may then double later the second
            # time. Not at the first step after the save, which takes the scale that the save holds.
            o, n = pairs[scaled]
            print(f"    the loss scales part at step {o['step']} ({o['loss_scale']:.0f}, then {n['loss_scale']:.0f}): not compared after it")
            if scaled == 0 or o["loss_scale"] != 2 * n["loss_scale"] or n["loss_scale"] != log[o["step"] - 1]["loss_scale"]:
                over.append(f"the loss scales part at step {o['step']}, and not by a doubling that came later")
        print("    by the criterion" + (", every step to the bit: " if strict else ", the first step to the bit: ")
              + ("OVER THE LINE: " + "; ".join(over) if over else "within it"))


def against(run, other):
    """The run's steps against the same ones computed from a copy of its state, waiting at each launch (`--ways launches` of
    training/metrics/wait_cause_20261216/two_steps_both_ways.py), by the criterion for a step taken again: as many as the run
    has taken so far. The line of the start that took them says what the run waited for."""
    log = {s["step"]: s for s in rows(run / "log.jsonl")}
    both = [s for s in other["steps"] if s["step"] in log]
    print(f"{len(both)} of the {len(other['steps'])} steps computed apart from step {other['step']} on are in the run's log")
    if both:
        print("they were taken by: " + start_of(run, log[both[0]["step"]])[1])
        mark = {"from_step": other["step"], "time": both[0]["time"]}
        taken_again([s | {"retaken": mark} for s in both], log, repeats(run))


def weighted(steps, key):
    w = np.array([s["decisions"] for s in steps], float)
    return float((np.array([s[key] for s in steps]) * w).sum() / w.sum())


def main():
    if sys.argv[2] == "--against":
        return against(Path(sys.argv[1]), json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")))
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
    if probes:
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
    print(f"overflowed steps (the loss scale each was run again at): {shown or 'none'}; the card: the tool held "
          f"{max(s['own_mb'] for s in leg):.0f} MB at most, the other programs {min(s['others_mb'] for s in leg):.0f} to "
          f"{max(s['others_mb'] for s in leg):.0f}")
    turned, most = in_turn(log, first, last)
    print(f"layers not all kept together on {len(turned)} steps" + (f": {ms(turned)}; the tool then held {most:.0f} MB at most, up to a "
          "process's first step kept together" if len(turned) > 1 else ""))
    taken_again([r for r in rows(run / "log.retaken.jsonl") if first <= r["step"] <= last], {s["step"]: s for s in log}, repeats(run))
    start = f"{when(leg[0]):%Y-%m-%d %H:%M:%S}"
    bad = [x for x in teach if x[:19] >= start and re.match(r"\d{4}-", x) and re.search(r" (WARNING|ERROR|CRITICAL) |SET_ASIDE|PG_TEACH_STOPPED", x)]
    print(f"the tool's log since the leg's first step: {len(bad)} warnings, errors or stops" + "".join("\n  " + x[:200] for x in bad))


if __name__ == "__main__":
    main()
