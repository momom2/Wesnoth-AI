"""Line (f) of departure 15 (docs/large_network_prereg_20261204.md, item 15, change 11): the host memory of the
teaching's process, from its private bytes sampled every 5 s.

    python host_memory.py RUN SAMPLES.csv [SAMPLES.csv ...] STEP [STEP ...]

RUN is the teaching's folder. A line of a SAMPLES.csv is a time, a process id, private MB and working-set MB. A STEP's
level is the median of the samples through its averages' probes, from the row of the step's own probe to theirs, and
LINE is what it is read against. No step is taken then, and the process's bytes are near their lowest: between steps
they hold copies the tool has already freed (the log's entry of 2026-12-21, 01:58), so what the tool holds is at most
the level. A STEP whose averages were not probed is read through its own probe, against nothing. A process's hours
count from its first sample. It opens no .pt file and writes nothing.
"""

import datetime
import json
import statistics
import sys
from pathlib import Path

LINE = 10800            # MB: the highest level read by 2026-12-24 (10,160) and one copy of the weights (640)


def when(text):
    return datetime.datetime.strptime(text, "%Y-%m-%d %H:%M:%S")


def times(path):
    """{step: the time of its last row in one of the teaching's logs}."""
    rows = (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip())
    return {r["step"]: when(r["time"]) for r in rows}


def main():
    run, files = Path(sys.argv[1]), [a for a in sys.argv[2:] if a.endswith(".csv")]
    steps = sorted(int(a) for a in sys.argv[2:] if not a.endswith(".csv"))
    read = [x.split(",") for f in files for x in Path(f).read_text(encoding="ascii").splitlines()]
    read = sorted({(when(t), int(p), int(m)) for t, p, m, _ in (x for x in read if len(x) == 4)})
    began = {}
    for t, p, _ in read:
        began.setdefault(p, t)
    log, probe, averages = (times(run / f"{n}.jsonl") for n in ("log", "probe", "probe_ema"))
    print(f"samples from {read[0][0]} to {read[-1][0]}; the line is {LINE:,} MB")
    since = read[0][0]
    for step in steps:
        both = step in averages
        begin, end = (probe[step], averages[step]) if both else (log[step], probe[step])
        through = [(m, t, p) for t, p, m in read if begin <= t <= end]
        before = [(m, t) for t, _, m in read if since <= t <= log[step]]
        since = log[step]
        if not through or not before:
            print(f"step {step:,}: not read, no sample through its probes")
            continue
        level, (lowest, at, p), (top, then) = statistics.median(m for m, _, _ in through), min(through), max(before)
        whose = "the averages' probes" if both else "its own probe"
        verdict = f" ({'OVER' if level > LINE else 'under'} the line)" if both else ""
        print(f"step {step:,}: {level:,.0f} MB{verdict} through {whose}, {len(through)} samples, the lowest {lowest:,}, "
              f"{(at - began[p]).total_seconds() / 3600:.1f} h into process {p}; {before[-1][0]:,} MB at the step's row, "
              f"at most {top:,} before it ({then})")


main()
