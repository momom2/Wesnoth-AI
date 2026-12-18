"""scripts/windows_api.py: the in-process readings of Windows' performance
counters and event logs. Off Windows (CI) they answer as the cmdlets'
callers did there; on the desktop they read the machine's own counters and
logs, which every Windows has."""
from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time

import pytest

from scripts import windows_api
from scripts.windows_api import STUCK_CALLS, answer_within, counter_lines, event_count, stuck_calls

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


def test_while_calls_given_up_still_hang_no_other_of_their_kind_is_made(caplog):
    """Each call given up is a warning. Once STUCK_CALLS of a kind hang,
    the next of that kind is refused without being made, and another
    kind's is made; once one has ended, a warning says so and calls of
    the kind are made again."""
    kind, release, made = "test-hang", threading.Event(), []

    def hang():
        made.append("hang")
        return release.wait(30.0)
    with caplog.at_level(logging.WARNING, logger="windows_api"):
        for _ in range(STUCK_CALLS):
            with pytest.raises(TimeoutError, match="no answer within 0.1 s"):
                answer_within(hang, 0.1, kind=kind)
        t0 = time.perf_counter()
        with pytest.raises(TimeoutError, match="no other is made"):
            answer_within(hang, 30.0, kind=kind)
        assert time.perf_counter() - t0 < 1.0 and made == ["hang"] * STUCK_CALLS
        assert answer_within(lambda: 7, 5.0, kind="test-other") == 7
        given_up = [r.getMessage() for r in caplog.records]
        assert len(given_up) == STUCK_CALLS and given_up[-1].endswith("no other is made until one ends")
        release.set()
        for t in [t for t in threading.enumerate() if t.name == kind]:
            t.join(5.0)
        assert answer_within(lambda: 8, 5.0, kind=kind) == 8 and stuck_calls(kind) == 0
    assert caplog.records[-1].getMessage() == f"{kind}: {STUCK_CALLS} of the calls given up ended since, 0 still running"


class _Pdh:
    """PdhGetFormattedCounterArrayW over `instances` ({name: value}): the
    size when no buffer is given, the array when the buffer holds it. Each
    of `late` comes before a filling, one a filling, as if it had appeared
    between the sizing and the filling."""

    def __init__(self, instances, late=()):
        self.instances, self.late, self.calls = dict(instances), list(late), 0

    def PdhGetFormattedCounterArrayW(self, counter, fmt, size, count, buffer):
        self.calls += 1
        if buffer is not None and self.late:
            name, value = self.late.pop(0)
            self.instances[name] = value
        items = self.held = (windows_api._FmtCounterValueItem * len(self.instances))()   # kept: names point in it
        for item, (name, value) in zip(items, self.instances.items()):
            item.szName, item.FmtValue.value.doubleValue = name, value
        need = ctypes.sizeof(items)
        if buffer is None or size._obj.value < need:
            size._obj.value = need
            return windows_api._PDH_MORE_DATA
        ctypes.memmove(buffer, items, need)
        count._obj.value = len(self.instances)
        return 0


def test_a_counters_array_is_sized_again_when_instances_come_and_given_up_after_a_bound():
    """Sized with no buffer, then filled; an instance that came between
    has the array sized again with no buffer. A counter whose array never
    fits is given up after _SIZINGS sizings: no reading, not a loop."""
    assert windows_api._formatted(_Pdh({"a": 1.5, "b": 2.0}), None) == ["a=1.5", "b=2.0"]
    pdh = _Pdh({"a": 1.5}, late=[("c", 3.0)])
    assert windows_api._formatted(pdh, None) == ["a=1.5", "c=3.0"] and pdh.calls == 4
    endless = _Pdh({"a": 1.5}, late=[(f"i{k}", 0.0) for k in range(100)])
    assert windows_api._formatted(endless, None) is None and endless.calls == 2 * windows_api._SIZINGS


class _Events:
    """The event log's API over `batches` of events, then `error`."""

    def __init__(self, batches, error):
        self.batches, self.error, self.closed = list(batches), error, 0

    def EvtQuery(self, session, channel, xpath, flags):
        return 1

    def EvtNext(self, results, asked, events, timeout, flags, returned):
        if not self.batches:
            ctypes.set_last_error(self.error)
            return False
        returned._obj.value = self.batches.pop(0)
        return True

    def EvtClose(self, handle):
        self.closed += 1
        return True


@windows                     # ctypes keeps a call's last error on Windows alone
def test_a_query_that_fails_part_way_counts_the_events_read_before(monkeypatch, caplog):
    """As Get-WinEvent under -ErrorAction SilentlyContinue: the events read
    before an error are the count, with a warning; an error before any
    event is no count; the end of the events is the count."""
    done = windows_api._ERROR_NO_MORE_ITEMS
    for batches, error, n in (([64, 10], done, 74), ([], done, 0), ([64, 10], 1734, 74), ([], 1734, None)):
        api = _Events(batches, error)
        monkeypatch.setattr(windows_api, "_wevtapi", lambda: api)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="windows_api"):
            assert windows_api._count("System", "*") == n
        assert api.closed == (74 if batches else 0) + 1             # each event, then the query
        failed = [r.getMessage() for r in caplog.records]
        assert failed == ([] if error == done else
                          [f"System: the query failed with error 1734 after {74 if batches else 0} events: "
                           f"{'those are the count' if batches else 'no count'}"])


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
