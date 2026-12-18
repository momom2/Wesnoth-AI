"""scripts/gpu_yield.py: the counter parsing and the step-aside policy on
synthetic samples, and on Windows the machine's own memory counters, read
in process and through Get-Counter (no GPU job)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import gpu_yield  # noqa: E402
from gpu_yield import (GpuYield, busiest_other, card_adapter, gpu_use_by_pid, largest_others,  # noqa: E402
                       others_memory_mb, parse_memory, parse_samples, process_name)

CARD, CHIP = "0x00000000_0x0000cb34", "0x00000000_0x0000aa11"      # two adapters


def test_parse_keeps_each_process_busiest_engine():
    text = ("pid_2796_luid_0x00000000_0x0000cb34_phys_0_eng_3_engtype_compute 1=88.4\n"
            "pid_2796_luid_0x00000000_0x0000cb34_phys_0_eng_0_engtype_3d=2.0\n"
            "pid_9000_luid_0x00000000_0x0000cb34_phys_0_eng_0_engtype_3d=41.5\n"
            "garbage line\n"
            "pid_9000_luid_0x00000000_0x0000cb34_phys_0_eng_5_engtype_copy=notanumber\n")
    assert parse_samples(text) == {2796: 88.4, 9000: 41.5}


# One sample of the engines' time and the adapters' memory, as Windows names
# them: a game (pid 9000) busy on the integrated adapter, the run (2796) and
# a browser (9100) on the card.
GAME_OFF_THE_CARD = (f"pid_2796_luid_{CARD}_phys_0_eng_3_engtype_Compute 1=88.4\n"
                     f"pid_9000_luid_{CHIP.upper().replace('X', 'x')}_phys_0_eng_0_engtype_3D=93.0\n"
                     f"pid_9000_luid_{CARD}_phys_0_eng_5_engtype_Copy=4.0\n"
                     f"pid_9100_luid_{CARD}_phys_0_eng_0_engtype_3D=6.5\n"
                     f"luid_{CARD}_phys_0=3882876928\n"            # 3,703 MB
                     f"luid_{CHIP}_phys_0=419430400\n")            # 400 MB


def test_only_the_engines_of_the_named_adapter_count():
    """A game that Windows runs on the integrated adapter is busy there
    and not on the card (user's word 2026-12-09)."""
    assert parse_samples(GAME_OFF_THE_CARD) == {2796: 88.4, 9000: 93.0, 9100: 6.5}
    assert parse_samples(GAME_OFF_THE_CARD, CARD) == {2796: 88.4, 9000: 4.0, 9100: 6.5}
    assert parse_samples(GAME_OFF_THE_CARD, CHIP) == {9000: 93.0}


def test_the_card_is_the_adapter_that_holds_the_most_memory():
    assert card_adapter({CARD: 3703.0, CHIP: 400.0}) == CARD
    assert card_adapter({CARD: 0.0, CHIP: 0.0}) is None
    assert card_adapter({}) is None


def test_a_game_on_the_integrated_adapter_does_not_take_the_card(monkeypatch):
    """The sample the policy reads: the card's engines only, so the run
    does not step aside for the game. With no adapter's memory read, every
    adapter's engines count, as before."""
    asked = []

    def lines(counters, timeout_s):
        asked.append(list(counters))
        return GAME_OFF_THE_CARD
    monkeypatch.setattr(gpu_yield, "_counter_lines", lines)
    assert gpu_use_by_pid() == {2796: 88.4, 9000: 4.0, 9100: 6.5}
    assert asked == [[r"\GPU Engine(*)\Utilization Percentage", r"\GPU Adapter Memory(*)\Dedicated Usage"]]
    y = GpuYield(threshold=25, busy_samples=1, memory_mb=3300,
                 memory_sample=lambda: ({CARD: 7600.0, CHIP: 400.0}, {(CARD, 2796): 4800.0}))
    assert y.step_aside({2796}) is None

    engines_only = "\n".join(line for line in GAME_OFF_THE_CARD.splitlines() if "_eng_" in line)
    monkeypatch.setattr(gpu_yield, "_counter_lines", lambda counters, timeout_s: engines_only)
    assert gpu_use_by_pid() == {2796: 88.4, 9000: 93.0, 9100: 6.5}
    assert "pid 9000 at 93%" in GpuYield(threshold=25, busy_samples=1).step_aside({2796})
    monkeypatch.setattr(gpu_yield, "_counter_lines", lambda counters, timeout_s: None)
    assert gpu_use_by_pid() == {}


def test_busiest_other_skips_the_run():
    use = {2796: 88.0, 9000: 41.0, 9100: 3.0}
    assert busiest_other(use, {2796}) == (9000, 41.0)
    assert busiest_other(use, {2796, 9000, 9100}) == (None, 0.0)


def test_steps_aside_after_consecutive_busy_samples_only():
    samples = iter([{9000: 50.0}, {9000: 2.0}, {9000: 50.0}, {9000: 60.0}])
    y = GpuYield(threshold=15, busy_samples=2, sample=lambda: next(samples))
    assert y.step_aside({1}) is None          # one busy sample
    assert y.step_aside({1}) is None          # quiet again: the run resets
    assert y.step_aside({1}) is None
    assert "pid 9000" in y.step_aside({1})    # two in a row


def test_the_run_own_use_never_triggers():
    y = GpuYield(threshold=15, busy_samples=1, sample=lambda: {2796: 99.0})
    assert y.step_aside({2796}) is None


def test_waits_for_a_quiet_spell_of_the_full_length():
    """Busy at the second sample: the quiet clock restarts there, so the
    wait ends quiet_minutes after it."""
    now = [0.0]
    samples = iter([{9000: 1.0}, {9000: 80.0}] + [{9000: 1.0}] * 100)
    y = GpuYield(threshold=15, quiet_minutes=2, sample=lambda: next(samples))

    def sleep(s):
        now[0] += s
    logs = []
    y.wait_until_quiet(lambda: {1}, every_s=30, log=logs.append, clock=lambda: now[0], sleep=sleep)
    assert now[0] == 60 + 120                 # busy at 60 s, then 120 s of quiet
    assert logs and "pid 9000" in logs[0]


def test_a_long_wait_logs_the_busy_card_once_for_each_time_it_is_taken():
    """A card busy at every sample is one wait, already logged by the
    caller: nothing more is logged until it has been quiet and is taken
    again (2026-12-07: a line a minute for hours)."""
    now = [0.0]
    samples = iter([{9000: 80.0}] * 50 + [{9000: 1.0}] * 2 + [{9000: 80.0}] * 3 + [{9000: 1.0}] * 100)
    y = GpuYield(threshold=15, quiet_minutes=2, sample=lambda: next(samples))

    def sleep(s):
        now[0] += s + 3.0                         # a reading takes time too
    logs = []
    assert y.wait_until_quiet(lambda: {1}, every_s=30, log=logs.append, clock=lambda: now[0], sleep=sleep) is None
    assert len(logs) == 1 and "in use again" in logs[0]


def test_run_match_steps_aside_and_runs_the_match_again(tmp_path):
    """A tool that runs until stopped: two busy samples stop it, a quiet
    spell lets it run again, and the second run ends on its own."""
    from scripts.local_machine import run_match
    starts = tmp_path / "starts.txt"
    code = ("import pathlib, sys, time; p = pathlib.Path(sys.argv[1]); "
            "n = len(p.read_text().split()) if p.exists() else 0; "
            "p.write_text('start ' * (n + 1)); time.sleep(30 if n == 0 else 0)")
    busy = iter([{99999: 80.0}, {99999: 80.0}])

    def sample():
        """Quiet until the first run has written its start (a loaded machine
        can take seconds to start Python), then busy twice, then quiet."""
        if starts.exists():
            return next(busy, {99999: 0.0})
        return {99999: 0.0}
    y = GpuYield(threshold=15, busy_samples=2, quiet_minutes=0.01, sample=sample)
    rc = run_match(tmp_path, "toy", ["-c", code, str(starts)], "toy.log", 5, sys.executable,
                   gpu_yield=y, poll_s=0.3)
    assert rc == 0
    assert starts.read_text().split() == ["start", "start"]
    assert "yielded to the user" in (tmp_path / "runner.log").read_text(encoding="utf-8")


# ---- the card's memory ------------------------------------------------------------

def test_the_memory_counters_parse_by_adapter_and_process():
    """What the others hold on an adapter is its total less the run's own
    share, whatever the processes' figures add up to; the reading is the
    adapter where they hold the most."""
    text = (f"luid_{CARD}_phys_0=4294967296\n"
            f"luid_{CHIP}_phys_0=419430400\n"
            f"pid_2796_luid_{CARD}_phys_0=3221225472\n"
            f"pid_9000_luid_{CARD}_phys_0=2147483648\n"
            "garbage line\n"
            f"pid_9000_luid_{CHIP}_phys_0=notanumber\n")
    adapters, processes = parse_memory(text)
    assert adapters == {CARD: 4096.0, CHIP: 400.0}
    assert processes == {(CARD, 2796): 3072.0, (CARD, 9000): 2048.0}
    assert others_memory_mb((adapters, processes), {2796}) == 1024.0
    assert others_memory_mb((adapters, processes), set()) == 4096.0
    assert others_memory_mb(({CARD: 300.0, CHIP: 400.0}, {}), {2796}) == 400.0
    assert others_memory_mb(({}, {}), {2796}) == 0.0


def test_the_memory_is_read_in_this_process_and_parsed_as_get_counters_was(monkeypatch):
    """gpu_memory asks the in-process reader (scripts/windows_api.py) for
    the two memory counters with its timeout, and parses its lines as it
    parsed Get-Counter's; no reading is no memory held."""
    from scripts import windows_api
    asked = []
    text = (f"luid_{CARD.upper().replace('X', 'x')}_phys_0=4294967296.0\n"     # PDH gives the adapter in capitals
            f"pid_2796_luid_{CARD}_phys_0=3221225472.0\n")
    monkeypatch.setattr(windows_api, "counter_lines", lambda counters, timeout_s: asked.append(
        (list(counters), timeout_s)) or text)
    assert gpu_yield.gpu_memory(timeout_s=30.0) == ({CARD: 4096.0}, {(CARD, 2796): 3072.0})
    assert asked == [([r"\GPU Adapter Memory(*)\Dedicated Usage", r"\GPU Process Memory(*)\Dedicated Usage"], 30.0)]
    monkeypatch.setattr(windows_api, "counter_lines", lambda counters, timeout_s: None)
    assert gpu_yield.gpu_memory() == ({}, {})


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' GPU counters")
def test_the_cards_memory_reads_on_this_machine_in_milliseconds():
    """On the desktop: adapters and the processes that hold memory on them,
    read in well under the second that Get-Counter waited."""
    import time
    gpu_yield.gpu_memory()                                  # the counters' library loaded
    t0 = time.perf_counter()
    adapters, processes = gpu_yield.gpu_memory()
    assert time.perf_counter() - t0 < 0.5
    assert card_adapter(adapters) is not None and processes


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' GPU counters")
def test_the_in_process_reading_names_what_get_counter_names():
    """On the desktop: the memory counters read in this process, then
    through Get-Counter, then in this process again, name the same
    adapters; a process that holds memory in both of this process's
    readings is listed in Get-Counter's, and one that holds memory in
    Get-Counter's is listed in one of them. Only processes that hold
    memory are asked for: a listing at 0 MB that comes or goes in the
    1.3 s the readings take (mostly Get-Counter's PowerShell) says
    nothing of the names. The values move between readings and are not
    compared."""
    from scripts.windows_api import counter_lines
    texts = [counter_lines(gpu_yield._MEMORY_COUNTERS, 30.0),
             gpu_yield._counter_lines(gpu_yield._MEMORY_COUNTERS, 60.0),
             counter_lines(gpu_yield._MEMORY_COUNTERS, 30.0)]
    assert all(t is not None for t in texts)
    first, between, last = (parse_memory(t) for t in texts)

    def holding(memory):
        return {key for key, mb in memory[1].items() if mb > 0}
    assert first[0] and set(first[0]) == set(between[0]) == set(last[0])
    assert holding(first) & holding(last) and holding(first) & holding(last) <= set(between[1])
    assert holding(between) <= set(first[1]) | set(last[1])


def test_memory_the_others_hold_makes_the_gpu_theirs_without_any_time_used():
    """A game left open uses almost no time and holds its memory: the run
    does not start, and one in flight steps aside after two such samples.
    The run's own memory is not the others'."""
    readings = iter([({CARD: 4400.0}, {}),
                     ({CARD: 6500.0}, {(CARD, 1): 5000.0}),
                     ({CARD: 7700.0}, {(CARD, 1): 5000.0}),
                     ({CARD: 7700.0}, {(CARD, 1): 5000.0})])
    y = GpuYield(threshold=15, busy_samples=2, memory_mb=2600, sample=lambda: {9000: 3.0},
                 memory_sample=lambda: next(readings))
    assert "other programs hold 4,400 MB" in y.busy_now({1})
    assert y.step_aside({1}) is None          # 1,500 MB held by the others
    assert y.step_aside({1}) is None          # 2,700 MB: one busy sample
    assert "2,700 MB" in y.step_aside({1})    # two in a row


def test_a_reason_names_the_program_that_takes_the_engine():
    y = GpuYield(threshold=15, sample=lambda: {9000: 93.0, 9100: 6.5}, name={9000: "game.exe"}.get)
    assert y.busy_now({1}) == "game.exe (pid 9000) at 93% of a GPU engine"
    # A process that is gone, or that may not be asked, is named by its number.
    y = GpuYield(threshold=15, sample=lambda: {9000: 93.0}, name=lambda pid: None)
    assert y.busy_now({1}) == "pid 9000 at 93% of a GPU engine"


def test_a_memory_reason_names_the_two_that_hold_the_most_on_the_card():
    reading = ({CARD: 6000.0, CHIP: 400.0},
               {(CARD, 1): 1000.0, (CARD, 9000): 2500.0, (CARD, 9100): 1200.0, (CARD, 9200): 300.0,
                (CHIP, 9300): 390.0})
    assert largest_others(reading, {1}) == [(9000, 2500.0), (9100, 1200.0)]
    assert largest_others(reading, {1, 9000}, count=3) == [(9100, 1200.0), (9200, 300.0)]
    assert largest_others(({}, {}), {1}) == []
    y = GpuYield(threshold=0, memory_mb=4000, memory_sample=lambda: reading, name={9000: "game.exe"}.get)
    assert y.busy_now({1}) == ("other programs hold 5,000 MB of the card's memory "
                               "(the most: game.exe (pid 9000) 2,500 MB, pid 9100 1,200 MB)")
    # With no figure by process, the reason is the total alone.
    y = GpuYield(threshold=0, memory_mb=4000, memory_sample=lambda: ({CARD: 4400.0}, {}), name=lambda pid: "x")
    assert y.busy_now({1}) == "other programs hold 4,400 MB of the card's memory"


def test_a_process_is_named_by_its_program_or_not_at_all():
    assert process_name(os.getpid())                 # this test's own interpreter
    assert process_name(2 ** 31 - 1) is None         # no such process


def test_the_policy_of_a_runners_arguments_reads_what_they_ask():
    assert GpuYield.from_args(SimpleNamespace()) is None
    assert GpuYield.from_args(SimpleNamespace(yield_gpu=0.0, yield_gpu_mb=0.0, yield_quiet_min=10.0)) is None
    y = GpuYield.from_args(SimpleNamespace(yield_gpu=0.0, yield_gpu_mb=2600.0, yield_quiet_min=5.0))
    assert (y.threshold, y.memory_mb, y.quiet_s) == (0.0, 2600.0, 300.0)
    y = GpuYield.from_args(SimpleNamespace(yield_gpu=20.0, yield_quiet_min=10.0))
    assert (y.threshold, y.memory_mb, y.quiet_s) == (20.0, 0.0, 600.0)
    # At threshold 0 the time is not read, and at 0 MB the memory is not.
    none = GpuYield(threshold=0, memory_mb=2600, sample=lambda: {9000: 99.0},
                    memory_sample=lambda: ({CARD: 100.0}, {}))
    assert none.busy_now({1}) is None
    assert GpuYield(threshold=15, sample=lambda: {9000: 1.0},
                    memory_sample=lambda: ({CARD: 8000.0}, {})).busy_now({1}) is None


def test_a_wait_ends_on_its_stop():
    now = [0.0]
    asked = iter([None, None, "a STOP file"])
    y = GpuYield(threshold=15, quiet_minutes=60, sample=lambda: {9000: 80.0})

    def sleep(s):
        now[0] += s
    why = y.wait_until_quiet(lambda: {1}, every_s=30, log=lambda m: None, clock=lambda: now[0], sleep=sleep,
                             stop=lambda: next(asked))
    assert why == "a STOP file" and now[0] == 90


def test_run_match_does_not_start_on_a_card_in_use(tmp_path):
    """Other programs hold the card's memory: the tool starts only once
    they have left it for the quiet spell. A stop asked during such a wait
    ends it, the tool never started."""
    from scripts.local_machine import ToolStopped, run_match
    readings, starts = [], []

    def memory():
        readings.append(1)
        return ({CARD: 4400.0 if len(readings) <= 3 else 900.0}, {})

    def runner(out, name, cmd, log_name, timeout_min, python, **kw):
        starts.append(len(readings))
        return 0
    y = GpuYield(threshold=0, memory_mb=2600, quiet_minutes=0.005, memory_sample=memory)
    assert run_match(tmp_path, "toy", ["toy.py"], "toy.log", 5, sys.executable, gpu_yield=y, poll_s=0.05,
                     runner=runner) == 0
    assert len(starts) == 1 and starts[0] > 3
    text = (tmp_path / "runner.log").read_text(encoding="utf-8")
    assert "toy: not started, the GPU is the user's (other programs hold 4,400 MB" in text
    assert "the tool runs" in text

    held = GpuYield(threshold=0, memory_mb=2600, quiet_minutes=60, memory_sample=lambda: ({CARD: 4400.0}, {}))
    with pytest.raises(ToolStopped, match="a STOP file"):
        run_match(tmp_path, "toy", ["toy.py"], "toy.log", 5, sys.executable, gpu_yield=held, poll_s=0.05,
                  runner=runner, while_waiting=lambda: "a STOP file")
    assert len(starts) == 1
