"""scripts/teach_local.py, the teaching's runner on the desktop: its guard
of the display resets, the runtime's settings it makes before the tool
loads (the launches' wait, the copies' wait, the copies in the kernels'
queue) and the starts it refuses, and the mode the chain's teaching
command gives the tool through both runners. No GPU: the tool is a
stand-in."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_the_desktops_guard_names_a_display_reset_and_the_runner_needs_the_gpu_picked(monkeypatch):
    from scripts.teach_local import ResetGuard, main
    assert ResetGuard(resets=lambda since: 0)() is None
    why = ResetGuard(resets=lambda since: 2)()
    assert "2 display-driver reset(s)" in why and "the teaching" in why
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(SystemExit, match="HIP_VISIBLE_DEVICES"):
        main(["--keep-awake", "--", "--start", "x"])


def test_the_guard_reads_the_resets_in_this_process_with_the_runners_answers(monkeypatch):
    """`display_resets`, the guard's reading unless it is given another,
    asks the System log for event 4101 since the guard began, to the second
    in UTC. Its answers are display_resets_since's when not strict: the
    count; none for a query that gives no count; a query that hangs asked
    again once, and RESET_CHECK_TIMED_OUT after two."""
    import scripts.teach_local as tl
    from scripts.local_machine import RESET_CHECK_TIMED_OUT
    asked, answers = [], []

    def count(channel, query, timeout_s):
        asked.append((channel, query, timeout_s))
        answer = answers.pop(0)
        if answer == "hang":
            raise TimeoutError("no answer")
        return answer
    monkeypatch.setattr(tl, "event_count", count)
    t0 = 1_800_000_000.7
    answers[:] = [3]
    assert tl.display_resets(t0) == 3
    assert asked == [("System", "*[System[(EventID=4101) and TimeCreated[@SystemTime>='2027-01-15T08:00:00.000Z']]]",
                      120.0)]
    for given, read in (([None], 0), (["hang", 2], 2), (["hang", "hang"], RESET_CHECK_TIMED_OUT)):
        answers[:] = given
        assert tl.display_resets(t0) == read and not answers
    assert tl.ResetGuard()._resets is tl.display_resets


def test_a_reset_query_refused_while_two_hang_reads_as_hung_and_stops_the_teaching(monkeypatch):
    """Through windows_api's bound on hung calls: a query that hangs once
    is asked again and counts. A later check whose query hangs too, the
    first not having ended, has its second asking refused without being
    made: RESET_CHECK_TIMED_OUT, a reason for the guard, after two hangs
    in the process's life where display_resets_since needs two in one
    check. Once the hung queries end, the check counts again."""
    import threading

    import scripts.teach_local as tl
    from scripts import windows_api
    from scripts.local_machine import RESET_CHECK_TIMED_OUT
    kind, release, answers, made = "test-reset-query", threading.Event(), [], []

    def query():
        made.append(answer := answers.pop(0))
        return release.wait(30.0) if answer == "hang" else answer
    monkeypatch.setattr(tl, "event_count", lambda channel, xpath, timeout_s: windows_api.answer_within(query, 0.1, kind))
    try:
        answers[:] = ["hang", 0]
        assert tl.display_resets(0.0) == 0 and made == ["hang", 0]
        answers[:], made[:] = ["hang", 1], []
        assert tl.display_resets(0.0) == RESET_CHECK_TIMED_OUT and made == ["hang"] and answers == [1]
        assert tl.ResetGuard()() == "the display-reset check gave no count twice after the teaching"
        assert made == ["hang"]                     # refused twice, neither made
    finally:
        release.set()
        for t in [t for t in threading.enumerate() if t.name == kind]:
            t.join(5.0)
    answers[:] = [1]
    assert windows_api.stuck_calls(kind) == 0 and tl.display_resets(0.0) == 1


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' System log")
def test_the_guards_reading_counts_what_get_winevent_counts():
    """On the desktop: the display resets of the last year, read in this
    process and through PowerShell, are the same count."""
    import time

    from scripts.local_machine import display_resets_since
    from scripts.teach_local import display_resets
    t0 = time.time() - 365 * 86400
    assert display_resets(t0) == display_resets_since(t0)


def test_the_desktops_runner_sets_the_waits_before_the_tool_loads(monkeypatch):
    """Each launch waits for the card (SERIALIZE_ENV), or under
    --wait-copies-only each copy does and a launch does not; a setting of
    the caller's does not stand beside either."""
    import os

    import scripts.teach_local as runner
    import tools.pg_teach as tool
    from scripts.local_machine import WAIT_COPIES_ONLY
    seen = []
    monkeypatch.setattr(runner, "require_visible_gpu", lambda: None)
    monkeypatch.setattr(tool, "main", lambda argv, guard=None: seen.append(
        (argv, os.environ.get("AMD_SERIALIZE_KERNEL"), os.environ.get("AMD_SERIALIZE_COPY"))) or 0)
    monkeypatch.delenv("AMD_SERIALIZE_KERNEL", raising=False)
    monkeypatch.setenv("AMD_SERIALIZE_COPY", "3")
    assert runner.main(["--", "--start", "x"]) == 0
    monkeypatch.setenv("AMD_SERIALIZE_KERNEL", "3")
    monkeypatch.delenv("AMD_SERIALIZE_COPY", raising=False)
    assert runner.main([WAIT_COPIES_ONLY, "--", "--start", "x"]) == 0
    assert seen == [(["--start", "x"], "3", None), (["--start", "x"], None, "3")]
    with pytest.raises(SystemExit):                       # the flag cut short is refused, not read as no flag
        runner.main([WAIT_COPIES_ONLY[:-5], "--", "--start", "x"])
    assert len(seen) == 2


def test_the_copies_in_queue_mode_is_set_whole_before_the_tool_loads_or_refused(monkeypatch, capsys):
    """Under --copies-in-queue the tool runs with PAL_DISABLE_SDMA=1 and
    neither the copies' wait nor the launches', whatever the caller set of
    those. A setting the runtime would read beside it, of those the speed
    check holds a take to (RUNTIME_MODE_SETTINGS: HIP_LAUNCH_BLOCKING,
    direct dispatch, the runtime's log), refuses the start before the tool
    loads (EXIT_REFUSED, which the legs' runner reads as a failed leg); so
    does a device runtime started already. One way of waiting at a time."""
    import os

    import scripts.teach_local as runner
    import tools.pg_teach as tool
    from scripts.local_machine import COPIES_IN_QUEUE, RUNTIME_MODE_SETTINGS, WAIT_COPIES_ONLY
    from wesnoth_ai import host_copy
    names = RUNTIME_MODE_SETTINGS
    seen, free = [], []
    monkeypatch.setattr(runner, "require_visible_gpu", lambda: None)
    monkeypatch.setattr(tool, "main", lambda argv, guard=None: seen.append(
        (argv, {k: os.environ.get(k) for k in names if os.environ.get(k)})) or free.append(host_copy._copies_run) or 0)
    for k in names:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AMD_SERIALIZE_KERNEL", "3")
    monkeypatch.setenv("AMD_SERIALIZE_COPY", "3")
    assert runner.main([COPIES_IN_QUEUE, "--", "--start", "x"]) == 0
    assert seen == [(["--start", "x"], {"PAL_DISABLE_SDMA": "1"})]
    assert runner.main(["--", "--start", "x"]) == 0                     # the flag gone, the mode with it
    assert seen[-1] == (["--start", "x"], {"AMD_SERIALIZE_KERNEL": "3"})
    assert free == [True, False]                                       # the tool's own copies wait only without the mode
    monkeypatch.setenv("HIP_LAUNCH_BLOCKING", "1")
    assert runner.main([COPIES_IN_QUEUE, "--", "--start", "x"]) == runner.EXIT_REFUSED
    assert len(seen) == 2 and "HIP_LAUNCH_BLOCKING" in capsys.readouterr().out
    monkeypatch.delenv("HIP_LAUNCH_BLOCKING")
    for k, v in (("AMD_DIRECT_DISPATCH", "1"), ("AMD_DIRECT_DISPATCH", "0"), ("AMD_LOG_LEVEL", "3")):
        monkeypatch.setenv(k, v)
        assert runner.main([COPIES_IN_QUEUE, "--", "--start", "x"]) == runner.EXIT_REFUSED, (k, v)
        assert len(seen) == 2 and k in capsys.readouterr().out
        monkeypatch.delenv(k)
    with pytest.raises(SystemExit):
        runner.main([COPIES_IN_QUEUE, WAIT_COPIES_ONLY, "--", "--start", "x"])
    assert len(seen) == 2

    class _Started:
        class cuda:
            @staticmethod
            def is_initialized():
                return True
    assert runner.copies_in_queue_refusal({"PAL_DISABLE_SDMA": "1"}) is None
    assert "started" in runner.copies_in_queue_refusal({"PAL_DISABLE_SDMA": "1"}, _Started)
    assert runner.copies_in_queue_refusal({"PAL_DISABLE_SDMA": "1", "AMD_SERIALIZE_COPY": "3"})
    assert runner.copies_in_queue_refusal({"PAL_DISABLE_SDMA": "1", "AMD_LOG_MASK": "1"})
    assert runner.copies_in_queue_refusal({})


def test_the_chains_teaching_runs_its_tool_with_the_copies_in_the_kernels_queue(tmp_path, monkeypatch):
    """The chain's teaching command (training/metrics/large_network_20261204/
    chain_20261207.py, `teaching`) gives the legs runner --copies-in-queue.
    Through the legs runner's own `run_tool` (scripts/local_machine.py,
    `tool_env`) and this runner, the tool's process holds PAL_DISABLE_SDMA=1
    and no other of the runtime's settings, whatever the chain's process
    held, and the leg's line says so; LEG_OPEN stands while it runs. While
    LAUNCH_WAIT stands the same command runs the tool with each launch
    waited for and no LEG_OPEN, and the file stays. An end that is not an
    ordinary one writes it. Only the tool's process is stood in for:
    subprocess.Popen in run_tool runs this runner here, in the environment
    run_tool gives it; the tool is a stand-in that records its own."""
    import os
    import subprocess
    import types

    import scripts.local_machine as machine
    import scripts.teach_legs_local as legs_runner
    import scripts.teach_local as runner
    import tools.pg_teach as tool
    from scripts.local_machine import (COPIES_IN_QUEUE, COPIES_IN_QUEUE_ENV, RUNTIME_MODE_SETTINGS, SERIALIZE_ENV,
                                       WAIT_COPIES_ONLY)
    from scripts.unwaited import LAUNCH_WAIT, LEG_OPEN
    from training.metrics.large_network_20261204 import chain_20261207 as chain
    teach = tmp_path / "teach"
    chained, started, at_tool, ends = [], [], [], []

    def held(env):
        return {k: env[k] for k in RUNTIME_MODE_SETTINGS if env.get(k)}

    class Process:
        """run_tool's Popen for the tool's process: its environment is the
        one run_tool gives it, and this runner runs in it."""

        def __init__(self, full, cwd=None, stdout=None, stderr=None, env=None):
            started.append((list(full), held(env), (teach / LEG_OPEN).is_file()))
            for k in RUNTIME_MODE_SETTINGS:
                if env.get(k):
                    os.environ[k] = env[k]
                else:
                    os.environ.pop(k, None)
            self.rc = runner.main(list(full[3:]))

        def wait(self, timeout=None):
            return self.rc

        def poll(self):
            return self.rc

    class OneLeg(legs_runner.Legs):
        settle_s = 0.0

        def __init__(self, args, tool_args):
            super().__init__(args, tool_args, resets=lambda t0: 0)     # its runner: run_tool itself

        def run(self):
            return self.teach(1000)

    def part(self, name, python, cmd, env=None):
        chained.append((name, python, cmd))
        return legs_runner.main(cmd[1:])

    def taught(argv, guard=None):
        at_tool.append((list(argv), held(os.environ), type(guard).__name__))
        return ends.pop(0) if ends else 0

    process_module = types.ModuleType("subprocess")
    process_module.__dict__.update(subprocess.__dict__)
    process_module.Popen = Process
    monkeypatch.setattr(machine, "subprocess", process_module)
    monkeypatch.setattr(machine, "code_version", lambda cwd=None: "0123abcd")
    monkeypatch.setattr(chain, "TEACH", teach)
    monkeypatch.setattr(chain, "BEFORE", tmp_path)
    (tmp_path / "pi_ema_0.998.pt").write_bytes(b"what the teaching before left")
    monkeypatch.setattr(chain.Chain, "run", part)
    for module in (legs_runner, runner):
        monkeypatch.setattr(module, "require_visible_gpu", lambda: None)
    monkeypatch.setattr(legs_runner, "below_normal_priority", lambda: None)
    monkeypatch.setattr(legs_runner, "keep_awake", lambda: None)
    monkeypatch.setattr(legs_runner, "Legs", OneLeg)
    monkeypatch.setattr(legs_runner, "run_match", lambda out, name, cmd, log_name, cut, python, runner, **kw:
                        runner(out, name, cmd, log_name, cut, python))
    monkeypatch.setattr(tool, "main", taught)
    for k in RUNTIME_MODE_SETTINGS:              # recorded, so that what the runners set here is put back
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)
    monkeypatch.setenv("AMD_SERIALIZE_KERNEL", "3")     # the chain's process holds the other ways' settings
    monkeypatch.setenv("AMD_SERIALIZE_COPY", "3")

    assert chain.Chain(tmp_path).teaching() == 0
    [(name, python, cmd)] = chained
    assert name == "6_teaching" and python == chain.TOOLS and cmd[0] == "scripts/teach_legs_local.py"
    assert COPIES_IN_QUEUE in cmd[:cmd.index("--")] and WAIT_COPIES_ONLY not in cmd
    # Only on the driver of pause E's order test, its verdict.json as the chain's own checkout tracks it
    # (scripts/unwaited.py, LaunchWaits.refused; tests/test_mode_driver.py reads it through the runner).
    assert cmd[cmd.index("--order-test") + 1] == str(chain.MODE_ORDER_TEST)
    assert chain.MODE_ORDER_TEST == chain.REPO / "training" / "metrics" / "pause_e_20261219" / "result" / "order"
    tool_args = cmd[cmd.index("--") + 1:]
    leg_args = tool_args + ["--out", str(teach), "--until-step", "1000", "--save-minutes", "30.0"]
    [(full, env, open_)] = started
    assert full[:5] == [chain.ROCM, "-u", legs_runner.TOOL, COPIES_IN_QUEUE, "--"] and full[5:] == leg_args
    assert env == COPIES_IN_QUEUE_ENV and open_
    assert at_tool == [(leg_args, COPIES_IN_QUEUE_ENV, "ResetGuard")]
    lines = (teach / "runner.log").read_text(encoding="utf-8").splitlines()
    assert [line for line in lines if "leg to step 1000: scripts/teach_local.py" in line][-1].endswith(
        "code 0123abcd, copies in the kernels' queue)")
    assert not (teach / LEG_OPEN).exists() and not (teach / LAUNCH_WAIT).exists()

    (teach / LAUNCH_WAIT).write_text("a cause not yet found\n", encoding="utf-8")
    for seen in (chained, started, at_tool):
        seen.clear()
    assert chain.Chain(tmp_path).teaching() == 0
    [(name, python, cmd)] = chained
    assert COPIES_IN_QUEUE in cmd[:cmd.index("--")]            # the chain's command is the same
    [(full, env, open_)] = started
    assert full[:4] == [chain.ROCM, "-u", legs_runner.TOOL, "--"] and full[4:] == leg_args
    assert env == SERIALIZE_ENV and not open_
    assert at_tool == [(leg_args, SERIALIZE_ENV, "ResetGuard")]
    lines = (teach / "runner.log").read_text(encoding="utf-8").splitlines()
    assert [line for line in lines if "leg to step 1000: scripts/teach_local.py" in line][-1].endswith(
        "code 0123abcd, serialized)")
    assert (teach / LAUNCH_WAIT).read_text(encoding="utf-8") == "a cause not yet found\n"

    (teach / LAUNCH_WAIT).unlink()                 # its cause found and recorded
    for seen in (chained, started, at_tool):
        seen.clear()
    ends.append(1)                                             # the tool fails in the mode
    assert chain.Chain(tmp_path).teaching() == 1
    [(full, env, open_)] = started
    assert full[3] == COPIES_IN_QUEUE and env == COPIES_IN_QUEUE_ENV and open_
    assert "rc=1 while its launches did not wait" in (teach / LAUNCH_WAIT).read_text(encoding="utf-8")
    assert not (teach / LEG_OPEN).exists()
