"""scripts/windows_api.py: the in-process readings of Windows' performance
counters and event logs. Off Windows (CI) they answer as the cmdlets'
callers did there; on the desktop they read the machine's own counters and
logs, which every Windows has."""
from __future__ import annotations

import sys
import threading
import time

import pytest

from scripts import windows_api
from scripts.windows_api import answer_within, counter_lines, event_count

windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows' own APIs")


def test_a_call_that_does_not_answer_in_time_is_given_up_and_an_error_is_passed_on():
    """The caller has its answer, its error, or a TimeoutError once the
    time is up; the call left behind does not hold the caller."""
    assert answer_within(lambda: 7, 5.0) == 7
    with pytest.raises(ValueError, match="its own"):
        answer_within(lambda: (_ for _ in ()).throw(ValueError("its own")), 5.0)
    release = threading.Event()
    t0 = time.perf_counter()
    with pytest.raises(TimeoutError):
        answer_within(lambda: release.wait(30.0), 0.2)
    assert time.perf_counter() - t0 < 5.0
    release.set()


@pytest.mark.skipif(sys.platform == "win32", reason="the answers off Windows")
def test_off_windows_no_counter_is_read_and_no_event_counted():
    assert counter_lines([r"\Memory\Available Bytes"], 5.0) is None
    assert event_count("System", "*", 5.0) == 0


@windows
def test_counters_of_an_amount_read_as_get_counter_printed_them(monkeypatch):
    """One `instance=value` line per instance, a wildcard's instances all
    read; a counter that is not there, one of a rate (no value from a
    single collection) and a reading that does not answer in time give
    none."""
    one = counter_lines([r"\Memory\Available Bytes"], 30.0)
    assert one is not None and len(one.splitlines()) == 1
    name, sep, value = one.strip().rpartition("=")
    assert sep and float(value) > 0
    both = counter_lines([r"\Memory\Available Bytes", r"\Process(*)\Working Set"], 30.0)
    lines = both.splitlines()
    assert len(lines) > 3 and all(float(line.rpartition("=")[2]) >= 0 for line in lines)
    assert any(line.startswith("_Total=") for line in lines)
    assert counter_lines([r"\No Such Object(*)\No Such Counter"], 30.0) is None
    assert counter_lines([r"\Processor(_Total)\% Processor Time"], 30.0) is None
    calls = []
    monkeypatch.setattr(windows_api, "_sample", lambda counters: calls.append(counters) or time.sleep(5.0))
    t0 = time.perf_counter()
    assert counter_lines([r"\Memory\Available Bytes"], 0.2) is None
    assert time.perf_counter() - t0 < 2.0 and calls == [[r"\Memory\Available Bytes"]]


@windows
def test_events_are_counted_and_a_log_that_cannot_be_read_gives_no_count():
    """The System log has events since a year ago and none from an hour
    ahead; a log that is not there is no count, not none."""
    def since(t0: float) -> str:
        start = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(t0))
        return f"*[System[TimeCreated[@SystemTime>='{start}']]]"
    assert event_count("System", since(time.time() - 365 * 86400), 120.0) > 0
    assert event_count("System", since(time.time() + 3600), 120.0) == 0
    assert event_count("No-Such-Log/Operational", since(0.0), 120.0) is None
