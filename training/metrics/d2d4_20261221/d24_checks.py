"""Tests of d24_guard.py and d24_math.py: a fake run folder for the guard,
and a small torch Adam for D4's counts and the logged-step bar. A plain
script (no pytest): run through d24_checks.cmd, which sets D24_REPO."""
from __future__ import annotations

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


def check(cond: bool, what: str) -> None:
    print(("ok   " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def touch(path: Path, t: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")
    os.utime(path, (t, t))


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
        r = g.read()
        check(r.outcome == "WAIT" and "match folder" in r.why, f"mid-leg: WAIT ({r.why})")
        # The leg ends: the tool wrote its files, LEG_OPEN goes, the runner copies pi.pt.
        for name in ("log.jsonl", "state.pt", "pi.pt"):
            touch(run / name, t + 100)
        touch(run / "ema" / "step_006000" / "pi_ema_0.99.pt", t + 100)
        (run / "LEG_OPEN").unlink()
        touch(run / "legs" / "step_006000" / "pi.pt", t + 110)
        r = g.read()
        check(r.outcome == "WAIT" and "match folder" in r.why, f"copy, no match: WAIT ({r.why})")
        (run / "matches" / "step_006000").mkdir(parents=True)
        r = g.read()
        check(r.outcome == "WAIT" and "STOP" in r.why, f"match, no STOP: WAIT ({r.why})")
        touch(run / "STOP", t + 120)
        r = g.read()
        check(r.outcome == "GO", f"match and STOP: GO ({r.why})")
        # The average's copy missing.
        (run / "ema" / "step_006000" / "pi_ema_0.99.pt").rename(run / "ema" / "aside.pt")
        r = g.read()
        check(r.outcome == "WAIT" and "average" in r.why, f"no average's copy: WAIT ({r.why})")
        (run / "ema" / "aside.pt").rename(run / "ema" / "step_006000" / "pi_ema_0.99.pt")
        # state.pt written after the copy: WAIT; pi.pt likewise.
        os.utime(run / "state.pt", (t + 200, t + 200))
        r = g.read()
        check(r.outcome == "WAIT" and "state.pt" in r.why, f"state.pt after the copy: WAIT ({r.why})")
        os.utime(run / "state.pt", (t + 100, t + 100))
        check(g.read().outcome == "GO", "back to GO")
        # A later leg: LEG_OPEN with the match folder, or log.jsonl after the copy: END.
        touch(run / "LEG_OPEN", t + 300)
        r = g.read()
        check(r.outcome == "END" and "LEG_OPEN" in r.why, f"LEG_OPEN again: END ({r.why})")
        (run / "LEG_OPEN").unlink()
        os.utime(run / "log.jsonl", (t + 300, t + 300))
        r = g.read()
        check(r.outcome == "END" and "log.jsonl" in r.why, f"log.jsonl after the copy: END ({r.why})")
        os.utime(run / "log.jsonl", (t + 100, t + 100))
        check(g.read().outcome == "GO", "back to GO again")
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
        # state_mark reads size and time.
        mark = g.state_mark()
        check(mark is not None and mark[0] == 1, f"state_mark {mark}")


def math_tests() -> None:
    import torch
    import d24_math
    from tools.pg_adam_step import group_norms, norm, squares

    torch.manual_seed(1)
    names = ["model.trunk.a", "model.trunk.b", "model.belief_head.w", "model.slot_memory.slot_embed.weight",
             "model.value_head.w"]
    shapes = {"model.trunk.a": (50, 40), "model.trunk.b": (30,), "model.belief_head.w": (10,),
              "model.slot_memory.slot_embed.weight": (20, 8), "model.value_head.w": (12,)}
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
    check(g["memory_slots"]["v_zero"] == 80, f"v = 0 rows: {g['memory_slots']['v_zero']}")
    check(g["memory_slots"]["idle"] >= 80, f"idle includes v = 0: {g['memory_slots']['idle']}")
    check(counts["t_max"] == T, f"t_max {counts['t_max']}")
    check(counts["tensors_below_step"] == [("model.value_head.w", T - 1)], f"below: {counts['tensors_below_step']}")
    check(g["value_head"]["u_norm_full"] is None and counts["whole"]["u_norm_all"] is None,
          "a tensor below the step leaves its group and the whole out of the bar")
    bar = d24_math.logged_bar(counts, row, lr)
    rel = {k: c["relative"] for k, c in bar["checks"].items()}
    check(bar["ok"] and set(bar["checks"]) == {"trunk", "belief_head", "memory_slots"}
          and all(v < 1e-5 for v in rel.values()), f"the logged bar: {rel}, beside {list(bar['beside'])}")
    check("value_head" in bar["beside"], "value_head beside the bar")
    # û's root mean square on the trunk: pure noise with a constant scale reads near 0.229.
    ra = g["trunk"]["r_active"]
    check(0.18 < ra < 0.28, f"trunk r_active {ra:.4f} near 0.229")
    # The floor: 2e-3 × 0.3989 / s.
    check(abs(g["trunk"]["floor"] - 2e-3 * d24_math.PHI0 / ra) < 1e-12, "the floor's formula")
    # A tampered row fails the bar.
    bad = dict(row, update_norms=dict(row["update_norms"], trunk=row["update_norms"]["trunk"] * 1.01))
    check(not d24_math.logged_bar(counts, bad, lr)["ok"], "a row 1% off fails the bar")
    # The whole, when every tensor is at the step: drop value_head.
    keep = [i for i, n in enumerate(names) if n != "model.value_head.w"]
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
    # ε counts: a coordinate with a tiny v.
    tiny = {"state": {0: {"step": torch.tensor(float(T)), "exp_avg": torch.tensor([1e-12, 0.0, 1e-3]),
                          "exp_avg_sq": torch.tensor([1e-17, 0.0, 1e-6])}},
            "param_groups": [{"params": [0], "lr": lr}]}
    tc = d24_math.adam_counts(tiny, ["model.trunk.z"], {"model.trunk.z": 3}, T)["groups"]["trunk"]
    check(tc["eps10"] == 1 and tc["v_zero"] == 1, f"eps10 and v = 0 counted: {tc['eps10']}, {tc['v_zero']}")
    # Distance and scaling.
    a = {n: torch.randn(shapes[n]) for n in names}
    b = {n: a[n] + 0.01 * torch.randn(shapes[n]) for n in names}
    e = d24_math.distance(a, b, names)
    flat = torch.cat([(b[n] - a[n]).double().flatten() for n in names])
    check(abs(e["distance"] - float(flat.norm())) < 1e-9, f"distance {e['distance']:.6f}")
    check(abs(d24_math.scaled(2.0, 0.2) - 2.29) < 1e-12, "scaled: 2.0 / 0.2 × 0.229")
    # Words at the registered edges.
    for x, start in ((5.99, "under 6.0"), (6.0, "6.0 to 7.0"), (6.99, "6.0 to 7.0"), (7.0, "7.0 to 11"),
                     (10.99, "7.0 to 11"), (11.0, "11 or more")):
        check(d24_math.d2_words(x).startswith(start), f"D2 words at {x}")
    for f, part in ((0.0499, "2% to 5%"), (0.05, "5% or more"), (0.0199, "under 2%"), (0.02, "2% to 5%")):
        words = d24_math.d4_words({"groups": {}, "whole": {"f": f}})["idle"]
        check(part in words, f"D4 idle words at {f}: {words}")
    check(math.isclose(d24_math.NOISE_R, 0.229), "NOISE_R")


def summary_test() -> None:
    import d24_read
    fake = {"written": "now", "d2": {"update_rms": 0.21, "averages": {"0.99": {
        "distance": 6.1, "x": 6.65, "trunk_share_of_square": 0.95, "groups": {"trunk": 6.0}}},
        "bars_failed": [], "words": "6.0 to 7.0: ..."},
        "d4": {"counts": {"whole": {"coords": 10, "no_state": 1, "v_zero": 1, "eps10": 0, "idle": 3,
                                    "idle_share": 0.3, "floor_count": 0.1, "f": 0.29, "r_all": 0.1, "r_active": 0.2},
                          "t_max": 6000, "tensors_below_step": [],
                          "groups": {"trunk": {"coords": 10, "idle_share": 0.3, "idle_less_floor_share": 0.29,
                                               "eps10_share_of_with_gradient": None, "r_all": 0.1,
                                               "r_active": None}}},
               "logged_bar": {"ok": True, "checks": {"trunk": {"state": 0.2, "logged": 0.2, "relative": 0.0}},
                              "beside": {}},
               "bars_failed": [], "words": {"eps": "e", "idle": "i"}}}
    text = d24_read.summary(fake)
    check("D2" in text and "D4" in text and "PASS" in text, "the summary formats")
    check("not read" in d24_read.summary({"written": "now", "ended": "the deadline"}), "the summary of an END")


if __name__ == "__main__":
    guard_tests()
    math_tests()
    summary_test()
    print(f"{len(FAILS)} failed" + (": " + "; ".join(FAILS) if FAILS else ""), flush=True)
    raise SystemExit(1 if FAILS else 0)
