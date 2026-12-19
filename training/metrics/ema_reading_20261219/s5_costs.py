"""The cost lines' figures (the draft's "What the host does", "Its costs, how
each is read, and the lines" (a) to (f), the match's cost, the schedule of
the counted rows, and the Facts' "run's folder" and "Arithmetic of my own").
Reads step_rows.csv, probe_rows.csv, save_rows.csv, match_rows.csv and
run_facts.csv. Machine readings (private bytes, free memory, free disk) are
not in the logs and are not reproduced here."""
import csv
import math
import statistics as st
from datetime import datetime

import numpy as np

from ema_common import HERE, PROBE_END_DRAFT, phi, probes, steps


def rows(name):
    with open(HERE / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


S = steps()
sec, app = S["seconds"], S["apply_seconds"]
times = [datetime.strptime(t, "%Y-%m-%d %H:%M:%S") for t in S["time"]]

print("== The window of steps 4,381-4,580")
w = slice(4380, 4580)
gaps = [(b - a).total_seconds() for a, b in zip(times[4380:4580], times[4381:4580])]
short = [g for g in gaps if g < 600]
print(f"  seconds: mean {sec[w].mean():.1f}, sum {sec[w].sum():.0f}; apply_seconds: mean {app[w].mean():.3f}, "
      f"sd {app[w].std(ddof=1):.3f}; wall a step {st.mean(short):.2f} s over {len(short)} gaps under 600 s "
      f"(sum of 200 steps at that rate {200 * st.mean(short):.0f} s)")
se_diff = math.sqrt(2) * app[w].std(ddof=1) / 10
print(f"  the standard error of a difference of two 100-step means of apply_seconds: {se_diff:.4f} s")
print("  100-step means of apply_seconds, steps 4,101-4,200 to 4,501-4,600: "
      + ", ".join(f"{app[a - 1:a + 99].mean():.3f}" for a in range(4101, 4601, 100)))
print("  the same, steps 4,100-4,199 to 4,500-4,599: " + ", ".join(f"{app[a - 1:a + 99].mean():.3f}" for a in range(4100, 4600, 100)))

print("\n== (a) The averages' card time against the line")
med = st.median([r["seconds"] for r in probes(PROBE_END_DRAFT) if r["step"] >= 3000])
for m in (130.4, med):
    two = 2 * m
    print(f"  two rows at {m:.1f} s = {two:.1f} s every 200 steps: {100 * two / sec[w].sum():.2f}% of the steps' seconds, "
          f"{100 * two / (200 * st.mean(short)):.2f}% of wall time; at a cadence of 400: {100 * two / (2 * sec[w].sum()):.2f}%; "
          f"at a leg's end {two / 60:.2f} minutes more")
line = 0.02 * 2 * sec[w].sum()
print(f"  2% of 400 steps' seconds (2 x {sec[w].sum():.0f}) = {line:.0f} s, {line / 4:.0f} s a row")

print("\n== (e) The whole added time per 200 steps")
saves_per_200 = 200 * st.mean(short) / 1800
lo = 2 * 130.4 + 200 * 0.15 + 12 * 1 + 1
hi = 2 * 130.4 + 200 * 0.30 + 12 * 3 + 1
print(f"  saves every 30 minutes: {saves_per_200:.1f} per 200 steps")
print(f"  260.8 + 200 x (0.15 to 0.3) + 12 x (1 to 3) + 1 = {lo:.0f} to {hi:.0f} s: "
      f"{100 * lo / sec[w].sum():.2f} to {100 * hi / sec[w].sum():.2f}%; 2.5% is {0.025 * sec[w].sum():.0f} s")
slow = max(r["seconds"] for r in probes(PROBE_END_DRAFT) if r["step"] >= 3000)
print(f"  the slowest probe since 3,000, {slow:.1f} s, is {slow - 130.4:.1f} s over 130.4: "
      f"{100 * (slow - 130.4) / (2 * sec[w].sum()):.2f}% of 400 steps, {100 * (slow - 130.4) / sec[w].sum():.2f}% of 200")

print("\n== (c) state.pt's saves: from the step's line (or the probe's) to the save's line")
for r in rows("save_rows.csv"):
    if 4440 <= int(r["step"]) <= 4600:
        a = datetime.strptime(r["line_before_time"], "%Y-%m-%d %H:%M:%S,%f")
        b = datetime.strptime(r["save_time"], "%Y-%m-%d %H:%M:%S,%f")
        print(f"  step {r['step']} at {r['save_time'][11:16]}: {(b - a).total_seconds():.3f} s after the {r['line_before_kind']} line")

print("\n== Bytes")
facts = {(r["what"], r["key"]): r["value"] for r in rows("run_facts.csv")}
params = 159_959_355   # trained parameters (the design, ema_design.md line 42)
pi_b, state_b = int(facts[("file", "pi.pt bytes")]), int(facts[("file", "state.pt bytes")])
print(f"  ema.pt's averages: {params:,} x 4 bytes x 2 = {params * 8:,} bytes ({params * 8 / 1e9:.2f} GB)")
print(f"  pi.pt {pi_b:,} bytes = 4 x the parameters + {pi_b - 4 * params:,}; state.pt {state_b:,} = "
      f"12 x the parameters + {state_b - 12 * params:,} (the weights and Adam's two moments)")
print(f"  ema.pt every 30 minutes: {48 * params * 8 / 1e9:.1f} GB written a day")
games, per_chunk = int(facts[("config", "games")]), int(facts[("config", "chunk_games")])
chunks = math.ceil(games / per_chunk)
ch = S["chunk"]
done = [c for c in range(ch.max()) if (ch == c).any()]
spc = np.mean([(ch == c).sum() for c in done[-50:]])
total = chunks * spc
legs_left = (total - 5000) / 1000
print(f"  the stored games: {games} in chunks of {per_chunk} = {chunks} chunks; {spc:.1f} steps a chunk over the last 50 "
      f"complete chunks: about {total:,.0f} steps, {legs_left:.1f} legs after step 5,000, x 1.28 GB = {legs_left * 1.28:.0f} GB of kept copies")

print("\n== The match's cost and power")
m = {r["text"][:40]: r["time"] for r in rows("match_rows.csv")}
start = datetime.strptime(next(t for k, t in m.items() if k.startswith("match at step 4000: scripts")), "%Y-%m-%d %H:%M:%S")
end = datetime.strptime(next(t for k, t in m.items() if k.startswith("match at step 4000: -31.3")), "%Y-%m-%d %H:%M:%S")
minutes = (end - start).total_seconds() / 60
nxt = [datetime.strptime(r["time"], "%Y-%m-%d %H:%M:%S") for r in rows("match_rows.csv")
       if r["text"].startswith("leg to step 5000") and r["time"] > str(end)][0]
print(f"  the match at step 4,000: {start:%H:%M:%S} to {end:%H:%M:%S}, {minutes:.1f} minutes for 800 decisive games; "
      f"the next leg at {nxt:%H:%M:%S}, {(nxt - end).total_seconds() / 60:.1f} minutes after")
se800 = 400 / math.log(10) * 4 * 0.5 / math.sqrt(800)
need = 23 / (1.96 + 0.8416)
games_needed = 800 * (se800 / need) ** 2
print(f"  head-to-head se at 800 games: {se800:.2f} Elo; 80% power at 23 Elo needs se {need:.2f}: {games_needed:.0f} games "
      f"(with the rounded 12.3 and 8.2: {800 * (12.3 / 8.2) ** 2:.0f}), {1800 * minutes / 800:.0f} minutes at 1,800")
print(f"  two 800-game matches: se of the difference sqrt(2) x 12.5 = {math.sqrt(2) * 12.5:.1f}; power at 15 Elo "
      f"{phi(15 / 17.7 - 1.96):.2f}, at 23 Elo {phi(23 / 17.7 - 1.96):.2f}")
print(f"  the map at 755 Elo a nat: 0.02 nats = {755 * 0.02:.1f} Elo (the rule's line in Elo is s4's last section)")
print(f"  the forecast's map 560.54 - 754.89 x KL at +195.6: KL {(560.54 - 195.6) / 754.89:.3f} (forecast_20261219/s5_final.txt)")

print("\n== When the counted rows come (S = 5,000), at the wall rate above")
rate = st.mean(short)
for label, steps_ in (("the 16th row at 0.99 (8,200)", 3200), ("N = 10 at 0.99 (7,000)", 2000),
                      ("one probe interval", 200), ("N = 16 against N = 10", 1200)):
    print(f"  {label}: {steps_} steps x {rate:.1f} s = {steps_ * rate / 3600:.1f} h = {steps_ * rate / 86400:.2f} days")
print(f"  with the three leg ends' matches before 8,200 (6,000, 7,000, 8,000) at {minutes:.0f} + 4.4 minutes each: "
      f"{(3200 * rate + 3 * (minutes + 4.4) * 60) / 86400:.2f} days")
