"""Checks of d24_guard.py, d24_math.py and d24_read.py: a fake run folder
for the guard, a small torch Adam for D4's counts and the logged-step bar,
and dry runs of d24_read.main() on a fake run folder whose checkpoints are
a tiny network's, in the run's layout. A plain script (no pytest): run
through d24_checks.cmd, which sets D24_REPO."""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = os.environ.get("D24_REPO")
if not REPO:
    raise SystemExit("D24_REPO is not set: run through d24_checks.cmd")
sys.path.insert(0, REPO)

import d24_guard  # noqa: E402

FAILS = []
STAMP = "2026-12-21 17:00:00"
LEG_START = f"{STAMP} leg to step 6000: python.exe tools/pg_te.py ... (cut at 600 min, teach.log; ...)"
MATCH_START = f"{STAMP} match at step 6000: python.exe scripts/match_local.py ... (cut at 120 min, matches.log; ...)"
MATCH_WAIT = f"{STAMP} match at step 6000: a STOP file: stopped while waiting for the GPU"
MATCH_LINE = (f"{STAMP} match at step 6000: -4.3 +- 12.3 Elo against the reference "
              f"(395 of 800 decisive games), 6300000 decisions taught")
MATCH_WARN = f"{STAMP} WARNING: the match at step 6000 ended rc=1 without all its games (x): recorded as it is"
STOP_FOUND = f"{STAMP} STOP found: not starting the next part; delete it to resume"
NEXT_LEG = f"{STAMP} leg to step 7000: python.exe tools/pg_te.py ... (cut at 600 min, teach.log; ...)"


def check(cond: bool, what: str) -> None:
    print(("ok   " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def touch(path: Path, t: float, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, (t, t))


def runner_log(run: Path, *lines: str) -> None:
    (run / "runner.log").write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def legs_json(run: Path, *steps: int) -> None:
    (run / "legs.json").write_text(json.dumps([{"step": s} for s in steps]), encoding="utf-8")


def guard_tests() -> None:
    with tempfile.TemporaryDirectory() as d:
        run = Path(d)
        now = [datetime(2026, 12, 21, 17, 0)]
        g = d24_guard.Guard(run, now=lambda: now[0])
        t = time.time() - 3600
        # Mid-leg: LEG_OPEN, the run's files, no match folder.
        touch(run / "LEG_OPEN", t)
        for name in ("log.jsonl", "state.pt", "pi.pt"):
            touch(run / name, t + 10)
        runner_log(run, LEG_START)
        legs_json(run, 5000)
        r = g.read()
        check(r.outcome == "WAIT" and "match folder" in r.why, f"mid-leg: WAIT ({r.why})")
        # The leg ends: the tool wrote its files, LEG_OPEN goes, the runner copies pi.pt and starts the match.
        for name in ("log.jsonl", "state.pt", "pi.pt"):
            touch(run / name, t + 100)
        for dec in ("0.99", "0.998"):
            touch(run / "ema" / "step_006000" / f"pi_ema_{dec}.pt", t + 100)
        (run / "LEG_OPEN").unlink()
        touch(run / "legs" / "step_006000" / "pi.pt", t + 110)
        r = g.read()
        check(r.outcome == "WAIT" and "match folder" in r.why, f"copy, no match: WAIT ({r.why})")
        (run / "matches" / "step_006000").mkdir(parents=True)
        runner_log(run, LEG_START, MATCH_START)
        r = g.read()
        check(r.outcome == "WAIT" and "no step-6000 match line" in r.why,
              f"the match's start line is not its result: WAIT ({r.why})")
        touch(run / "STOP", t + 120)                      # pause G's STOP, written once the match has started
        r = g.read()
        check(r.outcome == "WAIT" and "no step-6000 match line" in r.why, f"STOP during the match: WAIT ({r.why})")
        legs_json(run, 5000, 6000)
        runner_log(run, LEG_START, MATCH_START, MATCH_LINE)
        r = g.read()
        check(r.outcome == "WAIT" and "not ended" in r.why, f"the match's line, the runner not ended: WAIT ({r.why})")
        runner_log(run, LEG_START, MATCH_START, MATCH_LINE, STOP_FOUND)
        r = g.read()
        check(r.outcome == "GO", f"the runner ended after the match: GO ({r.why})")
        # legs.json's last line not the step-6,000 match's.
        legs_json(run, 5000)
        r = g.read()
        check(r.outcome == "WAIT" and "legs.json" in r.why, f"legs.json without the match: WAIT ({r.why})")
        legs_json(run, 5000, 6000)
        # The averages' copies are not needed for GO (D2 says it is not read).
        (run / "ema" / "step_006000" / "pi_ema_0.99.pt").rename(run / "ema" / "aside.pt")
        r = g.read()
        check(r.outcome == "GO", f"no average's copy: still GO ({r.why})")
        (run / "ema" / "aside.pt").rename(run / "ema" / "step_006000" / "pi_ema_0.99.pt")
        # state.pt written after the copy: WAIT.
        os.utime(run / "state.pt", (t + 200, t + 200))
        r = g.read()
        check(r.outcome == "WAIT" and "state.pt" in r.why, f"state.pt after the copy: WAIT ({r.why})")
        os.utime(run / "state.pt", (t + 100, t + 100))
        check(g.read().outcome == "GO", "back to GO")
        # No STOP: WAIT.
        (run / "STOP").unlink()
        r = g.read()
        check(r.outcome == "WAIT" and "STOP" in r.why, f"no STOP: WAIT ({r.why})")
        touch(run / "STOP", t + 120)
        # A later leg: LEG_OPEN with the match folder, log.jsonl after the copy, a leg's line after the match's.
        touch(run / "LEG_OPEN", t + 300)
        r = g.read()
        check(r.outcome == "END" and "LEG_OPEN" in r.why, f"LEG_OPEN again: END ({r.why})")
        (run / "LEG_OPEN").unlink()
        os.utime(run / "log.jsonl", (t + 300, t + 300))
        r = g.read()
        check(r.outcome == "END" and "log.jsonl" in r.why, f"log.jsonl after the copy: END ({r.why})")
        os.utime(run / "log.jsonl", (t + 100, t + 100))
        runner_log(run, LEG_START, MATCH_START, MATCH_LINE, STOP_FOUND, NEXT_LEG)
        r = g.read()
        check(r.outcome == "END" and "leg started" in r.why, f"a leg after the match's line: END ({r.why})")
        # The match without all its games: its WARNING line serves.
        runner_log(run, LEG_START, MATCH_START, MATCH_WARN, STOP_FOUND)
        r = g.read()
        check(r.outcome == "GO", f"the match's WARNING line, then STOP found: GO ({r.why})")
        # A STOP found only before the match's line (an earlier start) is not the runner's end.
        runner_log(run, STOP_FOUND, LEG_START, MATCH_START, MATCH_LINE)
        r = g.read()
        check(r.outcome == "WAIT" and "not ended" in r.why, f"STOP found before the match's line: WAIT ({r.why})")
        # The match stopped while waiting for the card: run_match's line has the prefix, not the result.
        runner_log(run, LEG_START, MATCH_START, MATCH_WAIT, STOP_FOUND)
        r = g.read()
        check(r.outcome == "WAIT" and "no step-6000 match line" in r.why,
              f"stopped while waiting for the GPU, then STOP found: WAIT ({r.why})")
        # A relaunch with STOP standing logs STOP found again: still ended.
        runner_log(run, LEG_START, MATCH_START, MATCH_LINE, STOP_FOUND, STOP_FOUND)
        check(g.read().outcome == "GO", "STOP found twice: GO")
        # The deadline.
        now[0] = datetime(2026, 12, 22, 12, 0)
        r = g.read()
        check(r.outcome == "END" and "deadline" in r.why, f"the deadline: END ({r.why})")
        now[0] = datetime(2026, 12, 21, 17, 0)
        # wait_go: WAIT twice, then GO.
        (run / "STOP").unlink()
        calls, said = [0], []

        def fake_sleep(_s: float) -> None:
            calls[0] += 1
            if calls[0] == 2:
                touch(run / "STOP", t + 120)

        r = g.wait_go(say=said.append, sleep=fake_sleep, poll_s=0)
        check(r.outcome == "GO" and calls[0] == 2 and len(said) == 2, f"wait_go: GO after 2 sleeps, said {said}")
        mark = g.mark(run / "state.pt")
        check(mark is not None and mark[0] == 1, f"mark {mark}")
        # The legs' copy and the run's files must stand.
        (run / "legs" / "step_006000" / "pi.pt").rename(run / "legs" / "aside.pt")
        r = g.read()
        check(r.outcome == "WAIT" and "legs' copy does not stand" in r.why, f"no legs' copy: WAIT ({r.why})")
        (run / "legs" / "aside.pt").rename(run / "legs" / "step_006000" / "pi.pt")
        (run / "pi.pt").rename(run / "aside.pt")
        r = g.read()
        check(r.outcome == "WAIT" and "pi.pt does not stand" in r.why, f"no pi.pt: WAIT ({r.why})")
        (run / "aside.pt").rename(run / "pi.pt")
        check(g.read().outcome == "GO", "back to GO after the files stand again")
        # wait_go reads again after a reading that raises an OSError.
        real, raised = g.read, [0]

        def flaky():
            if not raised[0]:
                raised[0] = 1
                raise PermissionError(13, "in use")
            return real()

        g.read, said = flaky, []
        r = g.wait_go(say=said.append, sleep=lambda _s: None, poll_s=0)
        check(r.outcome == "GO" and raised[0] == 1 and any("failed" in s for s in said),
              f"wait_go: an OSError is a WAIT, then GO ({said})")
        g.read = real


def math_tests() -> None:
    import torch
    import d24_math
    from tools.pg_adam_step import group_norms, norm, squares

    torch.manual_seed(1)
    names = ["model.trunk.a", "model.trunk.b", "model.belief_head.w", "model.slot_memory.slot_embed.weight",
             "model.value_head.w", "model.actor_head.w"]
    shapes = {"model.trunk.a": (50, 40), "model.trunk.b": (30,), "model.belief_head.w": (10,),
              "model.slot_memory.slot_embed.weight": (20, 8), "model.value_head.w": (12,),
              "model.actor_head.w": (7,)}
    master = [torch.nn.Parameter(torch.randn(shapes[n]) * 0.1) for n in names]
    lr, T = 1e-3, 200
    opt = torch.optim.Adam(master, lr=lr, betas=(0.9, 0.999), eps=1e-8, maximize=True)
    last_update = None
    for step in range(1, T + 1):
        for n, p in zip(names, master):
            if n == "model.belief_head.w":
                p.grad = None                                   # never a gradient: no state
            elif n == "model.slot_memory.slot_embed.weight":
                g = torch.zeros(shapes[n])
                g[:10] = torch.randn(10, 8) * 1e-3              # rows 10-19: always zero, so v = 0
                p.grad = g
            elif n == "model.value_head.w" and step == T:
                p.grad = None                                   # skips the last step: t = T - 1
            elif n == "model.actor_head.w" and step == 5:
                p.grad = None                                   # skips step 5, a gradient at T: t = T - 1
            else:
                p.grad = torch.randn(shapes[n]) * 1e-3
        before = [p.detach().clone() for p in master]
        opt.step()
        if step == T:
            last_update = {n: p.detach() - b for n, p, b in zip(names, master, before)}
    sums = squares(last_update)
    row = {"update_norm": norm(sums), "update_norms": group_norms(sums), "lr": lr}
    sizes = {n: int(torch.Size(shapes[n]).numel()) for n in names}
    counts = d24_math.adam_counts(opt.state_dict(), names, sizes, T)
    g = counts["groups"]
    check(g["belief_head"]["no_state"] == 10 and g["belief_head"]["idle"] == 10, f"no state: {g['belief_head']}")
    check(g["belief_head"]["skipped_share"] == 1.0, "no state: every step not taken")
    check(g["memory_slots"]["v_zero"] == 80, f"v = 0 rows: {g['memory_slots']['v_zero']}")
    check(g["memory_slots"]["idle"] >= 80, f"idle includes v = 0: {g['memory_slots']['idle']}")
    check(counts["t_max"] == T, f"t_max {counts['t_max']}")
    check(sorted(counts["tensors_below_step"]) == [("model.actor_head.w", T - 1), ("model.value_head.w", T - 1)],
          f"below: {counts['tensors_below_step']}")
    check(math.isclose(g["value_head"]["skipped_share"], 1 / T) and math.isclose(g["actor_head"]["skipped_share"],
                                                                                   1 / T),
          f"one step not taken: {g['value_head']['skipped_share']}, {g['actor_head']['skipped_share']}")
    check(g["value_head"]["u_norm_full"] is None and counts["whole"]["u_norm_all"] is None,
          "a tensor below the step leaves its group and the whole out of the bar")
    bar = d24_math.logged_bar(counts, row, lr)
    rel = {k: c["relative"] for k, c in bar["checks"].items()}
    check(bar["ok"] and set(bar["checks"]) == {"trunk", "belief_head", "memory_slots"}
          and all(v < 1e-5 for v in rel.values()), f"the logged bar: {rel}, beside {list(bar['beside'])}")
    vb = bar["beside"].get("value_head", {})
    check(vb.get("state") is not None and vb.get("logged") == 0.0 and "not compared" in vb.get("why", ""),
          f"value_head beside with the state's number: {vb}")
    ab = bar["beside"].get("actor_head", {})
    check(ab.get("state") is not None and ab.get("logged") and abs(ab["state"] - ab["logged"]) / ab["logged"] < 1e-5
          and "may hold an earlier step's" in ab.get("why", ""),
          f"actor_head, a gradient at T after a skipped step: beside, its label says may: {ab}")
    ra = g["trunk"]["r_active"]
    check(0.18 < ra < 0.28, f"trunk r_active {ra:.4f} near 0.229")
    check(abs(g["trunk"]["floor"] - 2e-3 * d24_math.PHI0 / ra) < 1e-12, "the floor's formula")
    bad = dict(row, update_norms=dict(row["update_norms"], trunk=row["update_norms"]["trunk"] * 1.01))
    check(not d24_math.logged_bar(counts, bad, lr)["ok"], "a row 1% off fails the bar")
    # The whole, when every tensor is at the step: drop the two below it.
    keep = [i for i, n in enumerate(names) if n not in ("model.value_head.w", "model.actor_head.w")]
    sd = opt.state_dict()
    sub = {"state": {j: sd["state"][i] for j, i in enumerate(keep) if i in sd["state"]},
           "param_groups": [dict(sd["param_groups"][0], params=list(range(len(keep))))]}
    sub_names = [names[i] for i in keep]
    sub_counts = d24_math.adam_counts(sub, sub_names, {n: sizes[n] for n in sub_names}, T)
    sub_sums = {n: sums[n] for n in sub_names}
    sub_row = {"update_norm": norm(sub_sums), "update_norms": group_norms(sub_sums), "lr": lr}
    sub_bar = d24_math.logged_bar(sub_counts, sub_row, lr)
    check(sub_bar["ok"] and "whole" in sub_bar["checks"] and sub_bar["checks"]["whole"]["relative"] < 1e-5,
          f"the whole's bar: {sub_bar['checks'].get('whole')}")
    # The state through torch.save and a weights_only load gives the same counts.
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "state.pt"
        torch.save({"optimizer": opt.state_dict(), "names": names, "step": T}, path)
        back = torch.load(path, map_location="cpu", weights_only=True)
    again = d24_math.adam_counts(back["optimizer"], list(back["names"]), sizes, T)
    check(again["whole"] == counts["whole"] and again["groups"] == counts["groups"],
          "a saved and reloaded state (weights_only) gives the same counts")
    # ε counts: a coordinate with a tiny v.
    tiny = {"state": {0: {"step": torch.tensor(float(T)), "exp_avg": torch.tensor([1e-12, 1e-9, 0.0, 1e-3]),
                          "exp_avg_sq": torch.tensor([1e-17, 1e-17, 0.0, 1e-6])}},
            "param_groups": [{"params": [0], "lr": lr}]}
    tc = d24_math.adam_counts(tiny, ["model.trunk.z"], {"model.trunk.z": 4}, T)["groups"]["trunk"]
    check(tc["eps10"] == 2 and tc["eps10_active"] == 1 and tc["v_zero"] == 1 and tc["active"] == 2
          and math.isclose(tc["eps10_share_of_moving"], 0.5),
          f"eps10 in all and among the moving, v = 0: {tc['eps10']}, {tc['eps10_active']}, {tc['v_zero']}")
    # Distance and scaling.
    a = {n: torch.randn(shapes[n]) for n in names}
    b = {n: a[n] + 0.01 * torch.randn(shapes[n]) for n in names}
    e = d24_math.distance(a, b, names)
    flat = torch.cat([(b[n] - a[n]).double().flatten() for n in names])
    check(abs(e["distance"] - float(flat.norm())) < 1e-9, f"distance {e['distance']:.6f}")
    check(abs(d24_math.scaled(2.0, 0.2) - 2.29) < 1e-12, "scaled: 2.0 / 0.2 × 0.229")
    # D2's words at the registered edges, and the lines' margin.
    for x, start in ((5.99, "under 6.0"), (6.0, "6.0 to 6.6"), (6.59, "6.0 to 6.6"), (6.6, "6.6 to 7.0"),
                     (6.99, "6.6 to 7.0"), (7.0, "7.0 to 11"), (10.99, "7.0 to 11"), (11.0, "11 or more")):
        check(d24_math.d2_words(x).startswith(start), f"D2 words at {x}")
    check("up to about 0.01" in d24_math.d2_words(7.1) and "0.001 and 0.01" not in d24_math.d2_words(7.1),
          "D2: 7.0 to 11 claims no floor of 0.001")
    check("no curvature" not in d24_math.d2_words(6.3) and "cancellation" in d24_math.d2_words(6.3),
          "D2: 6.0 to 6.6 does not claim no curvature")
    for x in (6.15, 6.2, 5.8, 6.8, 7.2, 10.8, 11.2):
        check("read at the line" in d24_math.d2_words(x), f"D2: {x} is within 0.2 of a line")
    for x in (6.5, 6.7, 7.3, 10.7):
        check("read at the line" not in d24_math.d2_words(x), f"D2: {x} is not within 0.2 of a line")
    # The 0.99 average's bar, on pg_ema's own mean ages: 487 updates fail, 488 pass.
    from tools.pg_ema import schedule_facts
    a487, a488, a800 = (schedule_facts(0.99, n)[0] for n in (487, 488, 800))
    check(len(d24_math.ema_bar({"step": 6000, "ema": {"mean_age": a487, "start_step": 5513}}, 6000)) == 1,
          f"the average's bar: 487 updates (mean age {a487:.3f}) fail")
    check(d24_math.ema_bar({"step": 6000, "ema": {"mean_age": a488}}, 6000) == [],
          f"the average's bar: 488 updates (mean age {a488:.3f}) pass")
    check(d24_math.ema_bar({"step": 6000, "ema": {"mean_age": a800}}, 6000) == [],
          f"the average's bar: 800 updates (mean age {a800:.3f}) pass")
    check(len(d24_math.ema_bar({"step": 5999, "ema": {"mean_age": 99.0}}, 6000)) == 1, "the average's bar: the step")
    check(len(d24_math.ema_bar({"step": 6000}, 6000)) == 1, "the average's bar: no ema facts")
    # The shortfall's split on r̄ and the floor-corrected f, and D4's words on it.
    p = d24_math.shortfall_parts(0.18, 0.05)
    r_m = 0.18 / math.sqrt(0.95)
    check(math.isclose(p["r_moving"], r_m) and math.isclose(p["idle_part"], (r_m - 0.18) / 0.049)
          and math.isclose(p["active_part"], (0.229 - r_m) / 0.049)
          and math.isclose(p["idle_part"] + p["active_part"], 1.0), f"the shortfall's split {p}")
    check(d24_math.shortfall_parts(0.18, -0.01)["idle_part"] == 0.0, "a negative f is taken as 0")
    check(d24_math.shortfall_parts(0.225, 0.05)["idle_part"] is None, "a shortfall under 0.01: no split")
    check(d24_math.shortfall_parts(0.23, 0.05)["idle_part"] is None, "no shortfall: no split")
    check(d24_math.shortfall_parts(0.2, 0.3)["active_part"] < 0, "r_M above 0.229: the moving part is negative")
    check(math.isclose(d24_math.window_r(0.25, 1e-4, 10_000), 0.25 / (1e-4 * 100)), "r̄ = rms / (lr √N)")
    whole = {"f": 0.03, "r_all": 0.25, "skipped_share": 0.0}
    for part, word in ((0.04, "not a part"), (0.05, "minor"), (0.19, "minor"), (0.2, "material"),
                       (0.49, "material"), (0.5, "most of it")):
        split = {"r_bar": 0.18, "r_moving": 0.19, "idle_part": part, "active_part": 1 - part}
        words = d24_math.d4_words({"groups": {}, "whole": whole}, split)["idle"]
        check(word in words and "r_all 0.2500, no words" in words, f"D4 idle words at idle part {part}: {words}")
    check("lapsed" in d24_math.d4_words({"groups": {}, "whole": whole},
                                        {"r_bar": 0.18, "r_moving": 0.181, "idle_part": 0.02,
                                         "active_part": 0.98})["idle"], "D4: the moving part's other causes named")
    for split, word in (({"r_bar": 0.23, "r_moving": 0.24, "idle_part": None, "active_part": None}, "no shortfall"),
                        ({"r_bar": 0.225, "r_moving": 0.23, "idle_part": None, "active_part": None}, "too small"),
                        (d24_math.shortfall_parts(0.2, 0.3), "carry all")):
        words = d24_math.d4_words({"groups": {}, "whole": dict(whole, skipped_share=0.02)}, split)["idle"]
        check(word in words and "never stepped" in words, f"D4 idle words, {word}, steps skipped: {words}")
    groups = {"trunk": {"eps10_share_of_moving": 0.02}, "value_head": {"eps10_share_of_moving": 0.001}}
    eps = d24_math.d4_words({"groups": groups, "whole": whole}, p)["eps"]
    check("trunk 2.00%" in eps and "value_head" not in eps, f"D4 ε words on the moving coordinates: {eps}")
    check(math.isclose(d24_math.NOISE_R, 0.229) and math.isclose(d24_math.STEP_NORM, 0.229), "NOISE_R, STEP_NORM")


# ---- dry runs of d24_read.main() on a fake run folder ----------------------
R_TARGET = 0.21          # the dry run's r̄, under 0.229 by more than MIN_GAP, so that D4 splits


IDLE_SHARE = 0.05        # the dry run's coordinates that never get a gradient, so that f is clearly positive


def tiny_run(run: Path, ema_updates: int = 800, bad_leg: bool = False, bad_998: bool = False,
             bad_lr_row: bool = False):
    """A fake run folder at the step-6,000 stop, its checkpoints a tiny
    network's in the run's layout, its state an Adam whose last step was
    step 6,000, and its log's row 6,000 that step's update. Rows 5,801 to
    5,999 alternate between two update norms chosen so that the window's r̄
    is R_TARGET (its mean differs from its root mean square); rows before
    5,801 are ten times larger, so a shifted window reads otherwise. The
    largest tensor's first IDLE_SHARE of all coordinates never get a
    gradient (v = 0), so that f is about IDLE_SHARE; with bad_lr_row, row
    5,900 carries another learning rate. Returns the files' marks and the
    expected window."""
    import torch
    from tools.pg_adam_step import group_norms, norm, squares
    from tools.pg_ema import schedule_facts
    from tools.sequence_setup import build_modules
    from wesnoth_ai.checkpoint_structure import checkpoint_structure
    from wesnoth_ai.param_groups import named_model_parameters

    torch.manual_seed(7)
    arch = {"d_model": 32, "num_layers": 1, "num_heads": 2, "d_ff": 64}
    vocab = ({"Spearman": 1, "Cavalryman": 2}, {"Loyalists": 0})
    encoder, model = build_modules(*vocab, torch.device("cpu"), arch)
    named = named_model_parameters(model, encoder)
    names = [n for n, _ in named]
    master = [p.detach().clone().float().requires_grad_(True) for _, p in named]
    lr = 1e-4
    opt = torch.optim.Adam(master, lr=lr, betas=(0.9, 0.999), eps=1e-8, maximize=True)
    big = max(range(len(master)), key=lambda i: master[i].numel())
    n_idle = min(master[big].numel(), int(IDLE_SHARE * sum(q.numel() for q in master)))
    for step in range(3):
        if step == 2:                                   # the last step is step 6,000
            for st in opt.state.values():
                st["step"] = torch.tensor(5999.0)
        for i, p in enumerate(master):
            p.grad = torch.randn_like(p) * 1e-3
            if i == big:
                p.grad.view(-1)[:n_idle] = 0.0
        before = [p.detach().clone() for p in master]
        opt.step()
    sums = squares({n: p.detach() - b for n, p, b in zip(names, master, before)})
    ck = {"arch": arch, "unit_type_to_id": vocab[0], "faction_to_id": vocab[1],
          "model_state": model.state_dict(), "encoder_state": encoder.state_dict(),
          "teaching": {"step": 6000}, **checkpoint_structure(model, encoder)}
    for n, p in zip(names, master):
        owner, _, key = n.partition(".")
        ck[f"{owner}_state"][key] = p.detach().clone()
    t = time.time() - 3600
    run.mkdir(parents=True, exist_ok=True)
    coords = sum(p.numel() for p in master)
    unit = lr * math.sqrt(coords)                      # update_norm for r = 1
    u6000 = norm(sums)
    c = [1.3 if s % 2 else 0.7 for s in range(5801, 6000)]
    base = math.sqrt(max(0.0, 200 * (R_TARGET * unit) ** 2 - u6000 ** 2) / sum(x * x for x in c))
    norms = {s: (10 * base if s < 5801 else base * c[s - 5801]) for s in range(5700, 6000)}
    norms[6000] = u6000
    with open(run / "log.jsonl", "w", encoding="utf-8") as f:
        for s in range(5700, 6001):
            r = {"step": s, "lr": 2 * lr if (bad_lr_row and s == 5900) else lr, "update_norm": norms[s]}
            if s == 6000:
                r["update_norms"] = group_norms(sums)
            f.write(json.dumps(r) + "\n")
    window = [norms[s] for s in range(5801, 6001)]
    expect = {"update_rms": math.sqrt(sum(x * x for x in window) / 200),
              "update_mean": sum(window) / 200, "lr": lr, "coords": coords}
    state = {"checkpoint": ck, "names": names, "optimizer": opt.state_dict(), "step": 6000, "chunk": 0,
             "group": 0, "decisions": 0, "loss_scale": 1.0}
    torch.save(state, run / "state.pt")
    torch.save(ck, run / "pi.pt")
    leg = run / "legs" / "step_006000" / "pi.pt"
    leg.parent.mkdir(parents=True)
    if bad_leg:
        leg.write_text("not a checkpoint", encoding="utf-8")
    else:
        torch.save(ck, leg)
    (run / "ema" / "step_006000").mkdir(parents=True)
    for dec, age in (("0.99", schedule_facts(0.99, ema_updates)[0]), ("0.998", schedule_facts(0.998, 800)[0])):
        avg = {k: (dict(v) if k in ("model_state", "encoder_state") else v) for k, v in ck.items()}
        for n in names:
            owner, _, key = n.partition(".")
            w = avg[f"{owner}_state"][key]
            avg[f"{owner}_state"][key] = w + 0.01 * torch.randn_like(w)
        if bad_998 and dec == "0.998":
            owner, _, key = names[0].partition(".")
            avg[f"{owner}_state"][key] = torch.zeros(3)
        avg["teaching"] = {"step": 6000, "ema": {"decay": float(dec), "warmup": 2.0, "updates": ema_updates,
                                                 "start_step": 6000 - ema_updates, "mean_age": age}}
        torch.save(avg, run / "ema" / "step_006000" / f"pi_ema_{dec}.pt")
    for name in ("log.jsonl", "state.pt", "pi.pt"):
        os.utime(run / name, (t, t))
    os.utime(leg, (t + 10, t + 10))
    (run / "matches" / "step_006000").mkdir(parents=True)
    legs_json(run, 5000, 6000)
    runner_log(run, LEG_START, MATCH_START, MATCH_LINE, STOP_FOUND)
    touch(run / "STOP", t + 20)
    return {p: p.stat().st_mtime_ns for p in run.rglob("*") if p.is_file()}, expect


def dry_run(name: str, stale: bool = False, **kw) -> dict:
    import d24_read
    with tempfile.TemporaryDirectory() as d:
        base = Path(d)
        run, scratch, out = base / "run", base / "scratch", base / "out"
        out.mkdir()
        if stale:                                       # a killed reader's leftovers
            scratch.mkdir()
            (scratch / "d24_state.pt.tmp").write_bytes(b"x" * 100)
            (scratch / "d24_leg.pt").write_bytes(b"y" * 100)
        marks, expect = tiny_run(run, **kw)
        saved = {k: os.environ.get(k) for k in ("D24_RUN", "D24_SCRATCH", "D24_OUT", "D24_POLL_S")}
        os.environ.update(D24_RUN=str(run), D24_SCRATCH=str(scratch), D24_OUT=str(out), D24_POLL_S="0")
        try:
            status = d24_read.main()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        result = json.loads((out / "d24.json").read_text(encoding="utf-8"))
        text = (out / "d24.txt").read_text(encoding="utf-8")
        left = sorted(p.name for p in scratch.iterdir()) if scratch.exists() else []
        gone = not scratch.exists()
        after = {p: p.stat().st_mtime_ns for p in run.rglob("*") if p.is_file()}
    check(status == 0, f"{name}: main() returned {status}")
    check(left == [] and gone, f"{name}: the copies and their folder are deleted ({left})")
    check(after == marks, f"{name}: no file of the run's written")
    return {"result": result, "text": text, "expect": expect}


def dry_runs() -> None:
    import d24_math
    from tools.pg_ema import schedule_facts
    r = dry_run("dry run", stale=True)
    d2, d4, ex = r["result"].get("d2", {}), r["result"].get("d4", {}), r["expect"]
    print(r["text"], flush=True)
    check(not d2.get("bars_failed") and "0.99" in d2.get("averages", {}) and d2.get("words"),
          f"dry run: D2 read with its words ({d2.get('bars_failed')}, {d2.get('error')})")
    check(math.isclose(d2.get("averages", {}).get("0.99", {}).get("mean_age", 0), schedule_facts(0.99, 800)[0]),
          "dry run: the average's mean age reported")
    check(d2.get("update_rows") == 200 and math.isclose(d2.get("update_rms", 0), ex["update_rms"])
          and not math.isclose(ex["update_rms"], ex["update_mean"]),
          f"dry run: X's scale is the rms over 5,801-6,000 ({d2.get('update_rms')} against {ex['update_rms']})")
    e99 = d2.get("averages", {}).get("0.99", {})
    check(math.isclose(e99.get("x", 0), e99.get("distance", 0) / ex["update_rms"] * 0.229), "dry run: X")
    check(not d4.get("bars_failed") and d4.get("words") and d4.get("logged_bar", {}).get("ok")
          and "whole" in d4.get("logged_bar", {}).get("checks", {}),
          f"dry run: D4 read, the logged step given by the state ({d4.get('bars_failed')}, {d4.get('error')})")
    sp, w = d4.get("split") or {}, (d4.get("counts") or {}).get("whole", {})
    r_bar = ex["update_rms"] / (ex["lr"] * math.sqrt(ex["coords"]))
    want = d24_math.shortfall_parts(r_bar, w.get("f", 0.0))
    check(w.get("coords") == ex["coords"] and math.isclose(r_bar, R_TARGET, rel_tol=1e-6)
          and sp.get("idle_part") is not None and all(math.isclose(sp[k], want[k]) for k in want),
          f"dry run: D4's split on the window's r̄ {r_bar:.4f} ({sp}; r_all {w.get('r_all')})")
    check(w.get("f", 0) > 0.03 and (sp.get("idle_part") or 0) > 0.01
          and "idle coordinates are a material part" in (d4.get("words") or {}).get("idle", ""),
          f"dry run: f {w.get('f')} positive, the idle part {sp.get('idle_part')} and its band's words")
    r = dry_run("another lr in the window", bad_lr_row=True)
    d4 = r["result"].get("d4", {})
    check(any("another learning rate" in b for b in d4.get("bars_failed", [])) and not d4.get("words"),
          f"a window row with another lr: D4's bar fails, no words ({d4.get('bars_failed')})")
    r = dry_run("young average", ema_updates=300)
    d2 = r["result"].get("d2", {})
    check(any("mean age" in b for b in d2.get("bars_failed", [])) and not d2.get("words"),
          f"young average: D2's bar fails, no words ({d2.get('bars_failed')})")
    check(r["result"].get("d4", {}).get("words"), "young average: D4 read all the same")
    r = dry_run("0.998 shape", bad_998=True)
    d2 = r["result"].get("d2", {})
    check(any("0.998" in b and "shapes" in b for b in d2.get("bars_failed", [])) and "0.99" in d2.get("averages", {}),
          f"a shape that differs: a bar, not an error ({d2.get('bars_failed')})")
    r = dry_run("broken leg", bad_leg=True)
    d2, d4 = r["result"].get("d2", {}), r["result"].get("d4", {})
    check("error" in d2 and "counts" in d4 and any("not checked" in b for b in d4.get("bars_failed", [])),
          f"broken legs' copy: D2's error written, D4 read with the state's names ({d2.get('error')})")


def copy_tests() -> None:
    """The guarded copy drops the source at the first reading that is not
    GO, and the source is closed then (it can be replaced); the preflight
    refuses a copy outside D24_REPO, and a run folder without runner.log."""
    import d24_read

    class FlipGuard:
        def __init__(self, go: int, raise_after: bool = False) -> None:
            self.go, self.calls, self.raise_after = go, 0, raise_after

        def read(self):
            self.calls += 1
            if self.calls > self.go and self.raise_after:
                raise PermissionError(13, "in use")
            return d24_guard.Reading("GO" if self.calls <= self.go else "WAIT", "no STOP stands")

    saved = d24_read.CHUNK
    d24_read.CHUNK = 10
    try:
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "state.pt", Path(d) / "copy.tmp"
            src.write_bytes(bytes(range(50)))
            why = d24_read.guarded_copy(src, dst, FlipGuard(go=2))
            check(why is not None and "WAIT" in why and dst.stat().st_size == 20,
                  f"the copy stops at the first WAIT, after 2 chunks ({why}, {dst.stat().st_size} bytes)")
            os.replace(dst, src)                              # the source was closed: a rename onto it works
            check(src.stat().st_size == 20, "the source is closed once the copy stops")
            src.write_bytes(bytes(range(50)))
            why = d24_read.guarded_copy(src, dst, FlipGuard(go=1, raise_after=True))
            check(why is not None and "guard's reading failed" in why,
                  f"a guard reading that raises stops the copy as the guard's, not the copy's ({why})")
            g = FlipGuard(go=100)
            check(d24_read.guarded_copy(src, dst, g) is None and dst.read_bytes() == bytes(range(50))
                  and g.calls == 6, f"a whole copy reads the guard before each chunk and at the end ({g.calls})")
    finally:
        d24_read.CHUNK = saved
    with tempfile.TemporaryDirectory() as d:
        why = d24_read.preflight(Path(d), Path(d))
        check(why is not None and "not inside D24_REPO" in why, f"preflight: a copy outside D24_REPO ({why})")
        why = d24_read.preflight(Path(REPO), Path(d))
        check(why is not None and "runner.log" in why, f"preflight: no runner.log ({why})")
        (Path(d) / "runner.log").write_text("", encoding="utf-8")
        check(d24_read.preflight(Path(REPO), Path(d)) is None, "preflight: passes in the repository")


def summary_test() -> None:
    import d24_read
    check("not read" in d24_read.summary({"written": "now", "ended": "the deadline"}), "the summary of an END")
    text = d24_read.summary({"written": "now", "d2": {"error": "ValueError('x')"}, "d4": {"not_read": "y"}})
    check("not read: ValueError" in text and "not read: y" in text, "the summary of failed readings")
    check(d24_read._pct(0.4996) == "49.9%" and d24_read._pct(0.49999) == "49.9%" and d24_read._pct(0.5) == "50.0%",
          "the summary's shares are truncated")
    import d24_math
    w = {"f": 0.03, "r_all": 0.25, "skipped_share": 0.0}
    for part, want in ((0.4996, "carry 49% and the moving ones 51%"), (0.0499, "carry 4% "), (0.05, "carry 5% ")):
        words = d24_math.d4_words({"groups": {}, "whole": w}, {"r_bar": 0.18, "r_moving": 0.19, "idle_part": part,
                                                               "active_part": 1 - part})["idle"]
        check(want in words, f"D4's printed share truncated at {part}: {words}")


if __name__ == "__main__":
    guard_tests()
    math_tests()
    copy_tests()
    summary_test()
    dry_runs()
    print(f"{len(FAILS)} failed" + (": " + "; ".join(FAILS) if FAILS else ""), flush=True)
    raise SystemExit(1 if FAILS else 0)
