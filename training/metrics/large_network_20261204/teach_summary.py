"""Read a teaching's logs (tools/pg_teach.py): the held-out readings, and
what its steps cost.

usage: teach_summary.py <teaching dir>   (log.jsonl and probe.jsonl)
"""
import json
import sys
from pathlib import Path


def rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    out = Path(sys.argv[1])
    steps, probes = rows(out / "log.jsonl"), rows(out / "probe.jsonl")
    print("held-out games (the same each time):")
    print("  step  policy CE  KL from the players  value CE  value SE  the players' SE  seconds")
    for p in probes:
        print(f"  {p['step']:4d}  {p['policy_ce']:9.4f}  {p['teacher_kl']:19.4f}  {p['value_ce']:8.4f}  "
              f"{p['value_se']:8.4f}  {p['teacher_value_se']:15.4f}  {p['seconds']:7.0f}")
    first, last = probes[0], probes[-1]
    print(f"  from step {first['step']} to step {last['step']}: policy CE {last['policy_ce'] - first['policy_ce']:+.4f} "
          f"nats, KL {last['teacher_kl'] - first['teacher_kl']:+.4f}, value CE "
          f"{last['value_ce'] - first['value_ce']:+.4f}; {first['game_sides']} game-sides, {first['decisions']} decisions")
    decisions = sum(s["decisions"] for s in steps)
    seconds = sum(s["seconds"] for s in steps)
    apply = sum(s["apply_seconds"] for s in steps)
    probe_s = sum(p["seconds"] for p in probes)
    print(f"steps: {len(steps)}, {decisions} decisions, {sum(s['game_sides'] for s in steps)} game-sides, "
          f"{sum(s['time_steps'] for s in steps)} time steps")
    print(f"  the passes: {seconds:.0f} s, {decisions / seconds:.2f} decisions a second, "
          f"{seconds / len(steps):.0f} s a step ({min(s['seconds'] for s in steps):.0f} to "
          f"{max(s['seconds'] for s in steps):.0f}), {seconds / sum(s['time_steps'] for s in steps):.3f} s a time step")
    print(f"  the optimizer's steps: {apply:.0f} s ({apply / len(steps):.1f} s each); the probes: {probe_s:.0f} s")
    whole = seconds + apply + probe_s
    print(f"  in all {whole:.0f} s accounted: {86400 * decisions / whole:,.0f} decisions and "
          f"{86400 * len(steps) / whole:,.0f} steps a day at this pace, probes included")
    scales = sorted({s["loss_scale"] for s in steps if s["loss_scale"] is not None})
    print(f"  loss scales: {scales}; learning rate {steps[0]['lr']:.3g} to {steps[-1]['lr']:.3g}; "
          f"update norm {steps[0]['update_norm']:.3g} to {steps[-1]['update_norm']:.3g}")
    k = min(10, len(steps) // 2)
    for key, name in (("policy_ce", "policy CE"), ("teacher_kl", "KL from the players"), ("value_ce", "value CE")):
        a = sum(s[key] for s in steps[:k]) / k
        b = sum(s[key] for s in steps[-k:]) / k
        print(f"  the steps' own games, {name}: first {k} steps {a:.4f}, last {k} steps {b:.4f}")
    print("  step  sides  decisions  policy CE  KL  value CE  lr  seconds")
    for s in steps:
        print(f"  {s['step']:4d}  {s['game_sides']:5d}  {s['decisions']:9d}  {s['policy_ce']:9.4f}  "
              f"{s['teacher_kl']:7.4f}  {s['value_ce']:7.4f}  {s['lr']:.2e}  {s['seconds']:6.0f}")


if __name__ == "__main__":
    main()
