"""scripts/teach_local.py, the teaching's runner on the desktop: its guard
of the display resets, the runtime's settings it makes before the tool
loads (the launches' wait, the copies' wait, the copies in the kernels'
queue) and the starts it refuses. No GPU: the tool is a stand-in."""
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
    names = RUNTIME_MODE_SETTINGS
    seen = []
    monkeypatch.setattr(runner, "require_visible_gpu", lambda: None)
    monkeypatch.setattr(tool, "main", lambda argv, guard=None: seen.append(
        (argv, {k: os.environ.get(k) for k in names if os.environ.get(k)})) or 0)
    for k in names:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AMD_SERIALIZE_KERNEL", "3")
    monkeypatch.setenv("AMD_SERIALIZE_COPY", "3")
    assert runner.main([COPIES_IN_QUEUE, "--", "--start", "x"]) == 0
    assert seen == [(["--start", "x"], {"PAL_DISABLE_SDMA": "1"})]
    assert runner.main(["--", "--start", "x"]) == 0                     # the flag gone, the mode with it
    assert seen[-1] == (["--start", "x"], {"AMD_SERIALIZE_KERNEL": "3"})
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
