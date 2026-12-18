"""Two of Windows' readings made in this process, through the APIs that
PowerShell's cmdlets call, where a cmdlet took a process of its own each
time: the teaching reads both before every step (tools/pg_teach.py,
scripts/teach_local.py).

- `counter_lines`: one sample of performance counters of an amount, such
  as the GPU's memory, through PDH (Get-Counter's API). Get-Counter took
  1.2 s a reading: the start of PowerShell, and the one-second interval
  it waits between two collections whatever the counter. A counter of an
  amount needs one collection; a counter of a rate (an engine's time)
  needs two, and is not read here.
- `event_count`: how many events of a log a query matches, through the
  event log's API (Get-WinEvent's). Get-WinEvent took 0.15 s a reading.

Each runs on a thread of its own and is given up after `timeout_s`, as the
cmdlet's process was: a call into Windows that does not return cannot be
interrupted, so the thread is left to end by itself and does not hold the
process at its end.
"""
from __future__ import annotations

import ctypes
import sys
import threading
from ctypes import wintypes
from typing import Callable, Iterable, List, Optional, TypeVar

T = TypeVar("T")

# pdh.h
_PDH_FMT_DOUBLE, _PDH_FMT_NOCAP100 = 0x00000200, 0x00008000   # Get-Counter's format: its CookedValue, uncapped
_PDH_MORE_DATA = 0x800007D2
_PDH_CSTATUS_VALID_DATA = 0
# winevt.h and winerror.h
_EVT_QUERY_CHANNEL_PATH, _EVT_QUERY_FORWARD_DIRECTION = 0x1, 0x100
_ERROR_NO_MORE_ITEMS = 259
_INFINITE = 0xFFFFFFFF
_BATCH = 64                                       # events asked for at a time


class _Value(ctypes.Union):
    _fields_ = [("longValue", ctypes.c_long), ("doubleValue", ctypes.c_double),
                ("largeValue", ctypes.c_longlong), ("AnsiStringValue", ctypes.c_char_p),
                ("WideStringValue", ctypes.c_wchar_p)]


class _FmtCounterValue(ctypes.Structure):          # PDH_FMT_COUNTERVALUE
    _fields_ = [("CStatus", wintypes.DWORD), ("value", _Value)]


class _FmtCounterValueItem(ctypes.Structure):      # PDH_FMT_COUNTERVALUE_ITEM_W
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _FmtCounterValue)]


_DLLS: dict = {}


def _pdh():
    if "pdh" not in _DLLS:
        pdh = ctypes.WinDLL("pdh")
        handle_out = ctypes.POINTER(wintypes.HANDLE)
        for name, args in (("PdhOpenQueryW", [wintypes.LPCWSTR, ctypes.c_size_t, handle_out]),
                           ("PdhAddEnglishCounterW", [wintypes.HANDLE, wintypes.LPCWSTR, ctypes.c_size_t, handle_out]),
                           ("PdhCollectQueryData", [wintypes.HANDLE]),
                           ("PdhGetFormattedCounterArrayW", [wintypes.HANDLE, wintypes.DWORD,
                                                             ctypes.POINTER(wintypes.DWORD),
                                                             ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]),
                           ("PdhCloseQuery", [wintypes.HANDLE])):
            f = getattr(pdh, name)
            f.argtypes, f.restype = args, wintypes.DWORD          # PDH_STATUS, read unsigned
        _DLLS["pdh"] = pdh
    return _DLLS["pdh"]


def _wevtapi():
    if "wevtapi" not in _DLLS:
        api = ctypes.WinDLL("wevtapi", use_last_error=True)
        api.EvtQuery.argtypes = [wintypes.HANDLE, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD]
        api.EvtQuery.restype = wintypes.HANDLE
        api.EvtNext.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE), wintypes.DWORD,
                                wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
        api.EvtNext.restype = wintypes.BOOL
        api.EvtClose.argtypes = [wintypes.HANDLE]
        api.EvtClose.restype = wintypes.BOOL
        _DLLS["wevtapi"] = api
    return _DLLS["wevtapi"]


def answer_within(fn: Callable[[], T], timeout_s: float) -> T:
    """fn() on a thread of its own: what it returns or raises, or
    TimeoutError when it has not ended within timeout_s (the thread, a
    daemon, is left to end by itself)."""
    box: dict = {}

    def run() -> None:
        try:
            box["value"] = fn()
        except BaseException as e:                # noqa: BLE001 - raised again in the caller's thread
            box["error"] = e
    thread = threading.Thread(target=run, name="windows-api", daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        raise TimeoutError(f"no answer within {timeout_s:g} s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _sample(counters: List[str]) -> Optional[str]:
    pdh = _pdh()
    query = wintypes.HANDLE()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
        return None
    try:
        handles = []
        for path in counters:
            h = wintypes.HANDLE()
            if pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(h)) != 0:
                return None
            handles.append(h)
        if pdh.PdhCollectQueryData(query) != 0:
            return None
        lines = []
        for h in handles:
            items = _formatted(pdh, h)
            if items is None:
                return None
            lines += items
        return "".join(line + "\n" for line in lines)
    finally:
        pdh.PdhCloseQuery(query)


def _formatted(pdh, counter) -> Optional[List[str]]:
    """A counter's instances as `instance=value` lines; None when PDH gives
    no array or an instance's value is not valid (Get-Counter under
    -ErrorAction Stop failed then too)."""
    size, count = wintypes.DWORD(0), wintypes.DWORD(0)
    fmt = _PDH_FMT_DOUBLE | _PDH_FMT_NOCAP100
    status = pdh.PdhGetFormattedCounterArrayW(counter, fmt, ctypes.byref(size), ctypes.byref(count), None)
    while status == _PDH_MORE_DATA:                # sized, then filled; instances that came between: sized again
        buffer = ctypes.create_string_buffer(size.value)
        status = pdh.PdhGetFormattedCounterArrayW(counter, fmt, ctypes.byref(size), ctypes.byref(count), buffer)
        if status == 0:
            items = ctypes.cast(buffer, ctypes.POINTER(_FmtCounterValueItem * count.value)).contents
            if any(item.FmtValue.CStatus != _PDH_CSTATUS_VALID_DATA for item in items):
                return None
            return [f"{item.szName}={item.FmtValue.value.doubleValue!r}" for item in items]
    return [] if status == 0 else None


def counter_lines(counters: Iterable[str], timeout_s: float) -> Optional[str]:
    """One sample of `counters` (English paths, wildcards allowed; counters
    of an amount, read from one collection) as `instance=value` lines, as
    Get-Counter printed them; None off Windows or when they cannot be read
    (a counter that is not there, a value that is not valid, no answer
    within timeout_s)."""
    if sys.platform != "win32":
        return None
    try:
        return answer_within(lambda: _sample(list(counters)), timeout_s)
    except (OSError, TimeoutError):
        return None


def _count(channel: str, xpath: str) -> Optional[int]:
    api = _wevtapi()
    results = api.EvtQuery(None, channel, xpath, _EVT_QUERY_CHANNEL_PATH | _EVT_QUERY_FORWARD_DIRECTION)
    if not results:
        return None
    try:
        n = 0
        events = (wintypes.HANDLE * _BATCH)()
        returned = wintypes.DWORD(0)
        while api.EvtNext(results, _BATCH, events, _INFINITE, 0, ctypes.byref(returned)):
            for i in range(returned.value):
                api.EvtClose(events[i])
            n += returned.value
        return n if ctypes.get_last_error() == _ERROR_NO_MORE_ITEMS else None
    finally:
        api.EvtClose(results)


def event_count(channel: str, xpath: str, timeout_s: float) -> Optional[int]:
    """How many events of the log `channel` the XPath query `xpath`
    matches; None when the query cannot be made (no such log, no right to
    read it) or fails while it is read. TimeoutError when it has not
    answered within timeout_s. 0 off Windows."""
    if sys.platform != "win32":
        return 0
    return answer_within(lambda: _count(channel, xpath), timeout_s)
