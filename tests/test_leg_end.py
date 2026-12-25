"""The guard on the steps the larger network's teaching computes twice
(training/metrics/large_network_20261204/leg_end.py, `taken_again`): the
run keeps its copies-in-queue mode by what it says
(docs/large_network_prereg_20261204.md, item 16, change 6). Made-up
stretches, each with one difference put in by hand, read under the code
whose gradients did not all repeat and under the code whose gradients do;
and which of the two took a step, from the runner's log. No torch, no
card, no file of the live run."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.metrics.large_network_20261204 import leg_end as L  # noqa: E402

NAN = float("nan")


def row(step):
    return {"step": step, "time": f"2026-12-25 04:{step - 100:02d}:00", "group": step, "decisions": 900, "time_steps": 200,
            "shadow": 0, "teacher_value_se": 0.3, "lr": 1e-4, "policy_ce": 1.2, "teacher_kl": 0.5, "value_ce": 0.4,
            "value_se": 0.6, "loss_scale": 65536.0, "grad_norm": 2.5, "layers_together": True,
            "update_norms": {"encoder": 0.016, "trunk": 0.2, "actor_head": 0.05, "value_head": 0.0}}


def times(at, key, factor):
    """The second taking's `key` at the stretch's step `at`, times `factor`."""
    return lambda old, new: new[at].__setitem__(key, new[at][key] * factor)


def update(at, group):
    return lambda old, new: new[at]["update_norms"].__setitem__(group, new[at]["update_norms"][group] * (1 + 1e-14))


def nats(at, key, per_root_decision):
    """The second taking's mean `key` moved by so many nats over the root of the step's decisions."""
    return lambda old, new: new[at].__setitem__(key, new[at][key] + per_root_decision / new[at]["decisions"] ** 0.5)


def scale(taking, at, factor):
    """One taking's loss scale from step `at` on, times `factor` (0: the first taking, 1: the second)."""
    return lambda *both: [r.__setitem__("loss_scale", r["loss_scale"] * factor) for r in both[taking][at:]]


def all_of(*changes):
    return lambda old, new: [change(old, new) for change in changes]


# What differs, how, and whether it is over the line: under the code before the fix, and under the fixed code.
CASES = [
    ("nothing", lambda old, new: None, False, False),
    ("a loss of the first step", times(0, "teacher_kl", 1 + 1e-9), True, True),
    ("the encoder's update alone, where the row that does not repeat is", update(0, "encoder"), False, True),
    ("another group's update", update(2, "trunk"), True, True),
    ("grad_norm in its last digit", times(2, "grad_norm", 1 + 1e-15), False, True),
    ("grad_norm by more than a sum's rounding", times(2, "grad_norm", 1 + 1e-11), True, True),
    ("grad_norm not a number", times(2, "grad_norm", NAN), True, True),
    ("a loss not a number", times(2, "value_ce", NAN), True, True),
    ("the inputs", times(2, "decisions", 2), True, True),
    ("a later step's policy, by a rounding's size", nats(2, "policy_ce", 0.008), False, True),
    ("a later step's policy, by more", nats(2, "policy_ce", 0.012), True, True),
    ("a later step's KL alone, by more", nats(2, "teacher_kl", 0.012), True, True),
    ("a later step's win estimate, by a rounding's size", nats(2, "value_ce", -0.0015), False, True),
    ("a later step's win estimate, by more", nats(2, "value_ce", -0.0025), True, True),
    ("a parting of a rounding's size, a large one after it", all_of(nats(2, "policy_ce", 0.001), nats(4, "value_ce", 0.05)), False, True),
    ("the scale, doubled later the second time", scale(0, 2, 2), False, False),
    ("the same, and that step's loss by much", all_of(scale(0, 2, 2), nats(2, "value_ce", 0.05)), True, True),
    ("the same, and a loss after it", all_of(scale(0, 2, 2), nats(3, "value_ce", 0.05)), False, False),
    ("the scale at the first step, which takes the save's", scale(0, 0, 2), True, True),
    ("the scale halved by an overflow the second time only", scale(1, 2, 0.5), True, True),
    ("an overflow the second time only, and a loss by a rounding's size", all_of(scale(1, 2, 0.5), nats(2, "policy_ce", 0.001)), True, True),
]


@pytest.mark.parametrize("fixed", [False, True], ids=["before the fix", "fixed"])
@pytest.mark.parametrize("change,before,after", [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_a_difference_is_over_the_line_or_not(change, before, after, fixed, capsys):
    log = {step: row(step) for step in range(100, 106)}            # 100: the step the save holds
    first = [copy.deepcopy(log[step]) | {"retaken": {"from_step": 100, "time": "2026-12-25 05:00:00"}} for step in range(101, 106)]
    change(first, [log[step] for step in range(101, 106)])
    L.taken_again(first, log, lambda _: fixed)
    verdict = capsys.readouterr().out.splitlines()[-1]
    assert "by the criterion" in verdict
    assert ("OVER THE LINE" in verdict) == (after if fixed else before), verdict


def test_a_step_taken_once_by_each_code_goes_by_the_lines_of_the_code_before(capsys):
    log = {step: row(step) for step in range(100, 106)}
    first = [copy.deepcopy(log[step]) | {"retaken": {"from_step": 100, "time": "2026-12-25 05:00:00"}} for step in range(101, 106)]
    update(0, "encoder")(first, [log[step] for step in range(101, 106)])
    L.taken_again(first, log, lambda r: "retaken" not in r)
    assert capsys.readouterr().out.splitlines()[-1].endswith("the first step to the bit: within it")


def test_steps_computed_apart_are_read_against_as_many_as_the_run_has_taken(tmp_path, monkeypatch, capsys):
    line = "2026-12-25 04:00:00 leg to step 1000: scripts/teach_local.py ... (cut at 9 min, teach.log; code 0123abcd, a mode)"
    (tmp_path / "runner.log").write_text(line + "\n", encoding="utf-8")
    monkeypatch.setattr(L, "repeats", lambda run: lambda r: True)
    other = {"step": 100, "way": "launches", "steps": [row(step) for step in range(101, 106)]}

    def read(taken):
        (tmp_path / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in taken), encoding="utf-8")
        L.against(tmp_path, other)
        return capsys.readouterr().out
    assert read([row(100)]).splitlines() == ["0 of the 5 steps computed apart from step 100 on are in the run's log"]
    some = read([row(step) for step in range(100, 104)])
    assert "3 of the 5" in some and f"they were taken by: {line}" in some and some.endswith("every step to the bit: within it\n")
    assert "OVER THE LINE" in read([row(100), row(101) | {"policy_ce": 1.2 * (1 + 1e-15)}])


def test_what_the_tool_holds_in_turn_is_read_up_to_a_processs_first_step_kept_together():
    def at(step, own, together):
        return {"step": step, "own_mb": own, "layers_together": together}
    log = [{"step": 1}, at(2, 1300, False), at(3, 2700, False), at(4, 2750, True), at(5, 3900, False),       # one process
           at(6, 1300, True), at(7, 4000, True),                                                              # another
           at(8, 1300, False), at(9, 2800, False), at(10, 2800, False)]                                       # a third
    steps, most = L.in_turn(log, 1, 9)
    assert [s["step"] for s in steps] == [2, 3, 5, 8, 9] and most == 2800
    assert L.in_turn(log, 5, 7) == ([log[4]], 1300)


def test_the_code_that_took_a_step_comes_from_the_runners_log(tmp_path, monkeypatch):
    repo, run = tmp_path / "repo", tmp_path / "run"
    repo.mkdir()
    run.mkdir()

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@localhost", "-c",
                               "commit.gpgsign=false", *args], check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    codes = []
    for state in ("before", "the fix", "after"):
        git("commit", "-q", "--allow-empty", "-m", state)
        codes.append(git("rev-parse", "--short", "HEAD"))
    start = "{} leg to step 9000: scripts/teach_local.py --copies-in-queue ... (cut at 6000 min, teach.log; code {}, a mode)\n"
    (run / "runner.log").write_text(
        start.format("2026-12-24 10:00:00", codes[0])
        + "2026-12-25 11:00:00 leg to step 9000: the GPU yielded to the user (its code name (pid 1)): stopped\n"
        + start.format("2026-12-26 10:00:00", codes[1]) + start.format("2026-12-27 10:00:00", codes[2])
        + start.format("2026-12-28 10:00:00", "unknown"), encoding="utf-8")
    monkeypatch.setattr(L, "REPO", repo)
    monkeypatch.setattr(L, "FIX", codes[1])
    repeats = L.repeats(run)
    assert [repeats({"step": 1, "time": f"2026-12-{day} 12:00:00"}) for day in (24, 25, 26, 27)] == [False, False, True, True]
    with pytest.raises(AssertionError, match="unknown"):
        repeats({"step": 2, "time": "2026-12-28 12:00:00"})
