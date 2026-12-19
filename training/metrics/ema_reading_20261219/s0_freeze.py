"""Freeze the teaching's logs for departure 15's reading (read only).

The one script of this record that reads the run's folder, passed as
argv[1]. It writes, beside itself:

- probe_rows.csv: every row of probe.jsonl (step, teacher_kl, policy_ce,
  value_ce, seconds, time);
- step_rows.csv: every row of log.jsonl (step, decisions, time_steps,
  teacher_kl, update_norm, seconds, apply_seconds, time), with grad_norm
  and chunk after them (the grad_norm check and the games' span);
- save_rows.csv: every "saved at step N" line of teach.log, with the time
  and kind of the line before it (the save's time from the step's line);
- match_rows.csv: runner.log's "match at step" and "STOP found" lines
  (time and text), and each leg's start (time and "leg to step N" only);
- run_facts.csv: config.json's settings, legs.json's matches, and the
  sizes of pi.pt and state.pt.

Floats are written with repr, so the copies are exact. Every other script
reads these files, so the record reproduces whatever the run logs later.
"""
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEACH = Path(sys.argv[1])


def jsonl(name):
    with open(TEACH / name, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write(name, header, rows):
    with open(HERE / name, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([repr(v) if isinstance(v, float) else v for v in r])


probe = jsonl("probe.jsonl")
write("probe_rows.csv", ["step", "teacher_kl", "policy_ce", "value_ce", "seconds", "time"],
      [(r["step"], r["teacher_kl"], r["policy_ce"], r["value_ce"], r["seconds"], r["time"]) for r in probe])
print(f"probe.jsonl: {len(probe)} rows, steps {probe[0]['step']} to {probe[-1]['step']}, last at {probe[-1]['time']}")

log = jsonl("log.jsonl")
cols = ["step", "decisions", "time_steps", "teacher_kl", "update_norm", "seconds", "apply_seconds", "time",
        "grad_norm", "chunk"]
write("step_rows.csv", cols, [[r[c] for c in cols] for r in log])
steps = [r["step"] for r in log]
print(f"log.jsonl: {len(log)} rows, steps {steps[0]} to {steps[-1]}, last at {log[-1]['time']}; "
      f"duplicate steps {len(steps) - len(set(steps))}; "
      f"non-consecutive {[b for a, b in zip(steps, steps[1:]) if b != a + 1][:10]}; keys in the last row {len(log[-1])}")

stamp = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) ")
saved = re.compile(r"saved at step (\d+)")
lines = [x.rstrip("\n") for x in open(TEACH / "teach.log", encoding="utf-8", errors="replace")]
saves, before = [], None
for line in lines:
    m = stamp.match(line)
    if not m:
        continue
    s = saved.search(line)
    if s and " ema.pt " not in line and before is not None:
        kind = "probe" if " probe at step " in before[1] else ("step" if re.search(r" step \d+: ", before[1]) else "other")
        saves.append((int(s.group(1)), m.group(1), before[0], kind))
    before = (m.group(1), line)
write("save_rows.csv", ["step", "save_time", "line_before_time", "line_before_kind"], saves)
print(f"teach.log: {len(lines)} lines, {len(saves)} 'saved at step' lines, "
      f"'ema.pt saved' lines {sum(' ema.pt saved ' in x for x in lines)}")

runner = [x.rstrip("\n") for x in open(TEACH / "runner.log", encoding="utf-8", errors="replace")]
leg = re.compile(r" (leg to step \d+): scripts/")
keep = []
for x in runner:
    if " match at step " in x or " STOP found" in x:
        keep.append((x[:19], x[20:]))
    elif leg.search(x):
        keep.append((x[:19], leg.search(x).group(1) + " (a leg's start)"))
write("match_rows.csv", ["time", "text"], keep)
print(f"runner.log: {len(runner)} lines, {len(keep)} kept (match, STOP and legs' start lines only)")

config = json.load(open(TEACH / "config.json", encoding="utf-8"))
legs = json.load(open(TEACH / "legs.json", encoding="utf-8"))
facts = [("config", k, config[k]) for k in ("games", "chunk_games", "probe_games", "probe_every", "lr", "warmup",
                                            "group_decisions")]
for one in legs:
    for k in ("elo", "se", "decisive", "decisions"):
        facts.append((f"leg_{one['step']}", k, one[k]))
for name in ("pi.pt", "state.pt"):
    facts.append(("file", f"{name} bytes", (TEACH / name).stat().st_size))
write("run_facts.csv", ["what", "key", "value"], facts)
print(f"config.json, legs.json and two files' sizes: {len(facts)} facts, legs at {[one['step'] for one in legs]}")
