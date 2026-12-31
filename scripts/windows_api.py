"""Two of Windows' readings, and a file opened, in this process, through the APIs that
PowerShell's cmdlets call, where a cmdlet took a process of its own each
time: the card's memory, which every runner's yield check reads
(scripts/gpu_yield.py, `gpu_memory`) and the teaching reads before every
step (tools/pg_teach.py, `card_memory`), and the display resets that the
teaching's guard counts after every step's gradient (scripts/teach_local.py).

- `counter_lines`: one sample of performance counters of an amount, such
  as the GPU's memory, through PDH (Get-Counter's API). Get-Counter took
  1.2 s a reading: the start of PowerShell, and the one-second interval
  it waits between two collections whatever the counter. A counter of an
  amount needs one collection; a counter of a rate (an engine's time)
  needs two, and is not read here.
- `event_count`: how many events of a log a query matches, through the
  event log's API (Get-WinEvent's). Get-WinEvent took 0.15 s a reading.

`open_appending` opens a file that several processes write to its end.

Each reading runs on a thread of its own and is given up after `timeout_s`, as the
cmdlet's process was (`answer_within`). A call into Windows that does not
return cannot be interrupted, so its thread is left to end by itself and
does not hold the process at its end. Where a killed cmdlet took its hung
call with it, the thread stays, and a hung call may hold what the next
calls wait for: so while STUCK_CALLS calls of one kind are left so, the
next of that kind is refused at once, and each call given up is logged.
A refusal itself is not: the warning of the call that made STUCK_CALLS
says that no other is made, and a warning says when one has ended. The
lines go to the logger "windows_api", which reaches standard error alone
in a process that configures no logging (the runners).
"""
from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
from ctypes import wintypes
from pathlib import Path
from typing import IO, Callable, Dict, Iterable, List, Optional, TypeVar

T = TypeVar("T")

log = logging.getLogger("windows_api")

# pdh.h
_PDH_FMT_DOUBLE, _PDH_FMT_NOCAP100 = 0x00000200, 0x00008000   # Get-Counter's format: its CookedValue, uncapped
_PDH_MORE_DATA = 0x800007D2
_PDH_CSTATUS_VALID_DATA = 0
_SIZINGS = 8                                      # times a counter's array is sized before it is given up
# winevt.h and winerror.h
_EVT_QUERY_CHANNEL_PATH, _EVT_QUERY_FORWARD_DIRECTION = 0x1, 0x100
_ERROR_NO_MORE_ITEMS = 259
_INFINITE = 0xFFFFFFFF
# winnt.h and fileapi.h
_FILE_APPEND_DATA, _FILE_SHARE_ALL, _OPEN_ALWAYS, _FILE_ATTRIBUTE_NORMAL = 0x4, 0x7, 4, 0x80
_BATCH = 64                                       # events asked for at a time

# Calls of one kind left running past their time before the next is refused: a second hang of a reading,
# the first not having ended, is no accident. The count is the process's, not one check's: the teaching's
# reset guard reads a refusal as a hang and stops the run (scripts/teach_local.py, `display_resets`), and
# a refused memory reading is no reading (scripts/gpu_yield.py, `gpu_memory`).
STUCK_CALLS = 2
_stuck: Dict[str, List[threading.Thread]] = {}
_stuck_lock = threading.Lock()


class _Value(ctypes.Union):
    _fields_ = [("longValue", ctypes.c_long), ("doubleValue", ctypes.c_double),
                ("largeValue", ctypes.c_longlong), ("AnsiStringValue", ctypes.c_char_p),
                ("WideStringValue", ctypes.c_wchar_p)]


class _FmtCounterValue(ctypes.Structure):          # PDH_FMT_COUNTERVALUE
    _fields_ = [("CStatus", wintypes.DWORD), ("value", _Value)]


class _FmtCounterValueItem(ctypes.Structure):      # PDH_FMT_COUNTERVALUE_ITEM_W
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _FmtCounterValue)]


_DLLS: dict = {}


def open_appending(path: Path) -> IO[str]:
    """`path`, opened for text that always goes to its end, also what a
    child process writes that was handed this file, whoever else writes it.
    Elsewhere the mode "a" does it; Windows keeps that mode to the process
    that opened the file, so its handle here may do nothing but append."""
    if sys.platform != "win32":
        return open(path, "a", encoding="utf-8")
    import msvcrt
    create = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
                       wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    handle = create(str(path), _FILE_APPEND_DATA, _FILE_SHARE_ALL, None, _OPEN_ALWAYS, _FILE_ATTRIBUTE_NORMAL, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    return os.fdopen(msvcrt.open_osfhandle(handle, os.O_APPEND), "a", encoding="utf-8")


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


def stuck_calls(kind: str) -> int:
    """How many calls of `kind` were given up and have not ended yet; a
    warning when some have ended since the last asking."""
    with _stuck_lock:
        given_up = _stuck.get(kind, [])
        left = _stuck[kind] = [t for t in given_up if t.is_alive()]
    if len(left) < len(given_up):
        log.warning("%s: %d of the calls given up ended since, %d still running", kind, len(given_up) - len(left),
                    len(left))
    return len(left)


def answer_within(fn: Callable[[], T], timeout_s: float, kind: str = "windows-api") -> T:
    """fn() on a thread of its own: what it returns or raises, or
    TimeoutError when it has not ended within timeout_s. The thread, a
    daemon, is then left to end by itself, and a warning says so. While
    STUCK_CALLS calls of `kind` are left so, fn is not called: TimeoutError
    at once, since a call that hangs may hold what the next would wait for
    (module docstring)."""
    if stuck_calls(kind) >= STUCK_CALLS:
        raise TimeoutError(f"{kind}: {STUCK_CALLS} calls given up have not ended, so no other is made")
    box: dict = {}

    def run() -> None:
        try:
            box["value"] = fn()
        except BaseException as e:                # noqa: BLE001 - raised again in the caller's thread
            box["error"] = e
    thread = threading.Thread(target=run, name=kind, daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        with _stuck_lock:
            _stuck.setdefault(kind, []).append(thread)
            left = len(_stuck[kind])
        log.warning("%s: no answer within %g s, the call left running (%d so)%s", kind, timeout_s, left,
                    "; no other is made until one ends" if left >= STUCK_CALLS else "")
        raise TimeoutError(f"{kind}: no answer within {timeout_s:g} s")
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
    -ErrorAction Stop failed then too). The array's size is asked with
    none given, the one answer PDH's documentation says to rely on, and
    asked again if instances came between; _SIZINGS times at most."""
    fmt = _PDH_FMT_DOUBLE | _PDH_FMT_NOCAP100
    for _ in range(_SIZINGS):
        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        status = pdh.PdhGetFormattedCounterArrayW(counter, fmt, ctypes.byref(size), ctypes.byref(count), None)
        if status != _PDH_MORE_DATA:
            return [] if status == 0 else None
        buffer = ctypes.create_string_buffer(size.value)
        status = pdh.PdhGetFormattedCounterArrayW(counter, fmt, ctypes.byref(size), ctypes.byref(count), buffer)
        if status == 0:
            items = ctypes.cast(buffer, ctypes.POINTER(_FmtCounterValueItem * count.value)).contents
            if any(item.FmtValue.CStatus != _PDH_CSTATUS_VALID_DATA for item in items):
                return None
            return [f"{item.szName}={item.FmtValue.value.doubleValue!r}" for item in items]
        if status != _PDH_MORE_DATA:
            return None
    return None


def counter_lines(counters: Iterable[str], timeout_s: float) -> Optional[str]:
    """One sample of `counters` (English paths, wildcards allowed; counters
    of an amount, read from one collection) as `instance=value` lines, as
    Get-Counter printed them; None off Windows or when they cannot be read
    (a counter that is not there, a value that is not valid, no answer
    within timeout_s, earlier readings still hung: `answer_within`)."""
    if sys.platform != "win32":
        return None
    try:
        return answer_within(lambda: _sample(list(counters)), timeout_s, kind="pdh")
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
        error = ctypes.get_last_error()
        if error == _ERROR_NO_MORE_ITEMS:
            return n
        # Get-WinEvent under -ErrorAction SilentlyContinue counted the events it had given before an error.
        log.warning("%s: the query failed with error %d after %d events: %s", channel, error, n,
                    "those are the count" if n else "no count")
        return n or None
    finally:
        api.EvtClose(results)


def event_count(channel: str, xpath: str, timeout_s: float) -> Optional[int]:
    """How many events of the log `channel` the XPath query `xpath`
    matches; the events read before an error, when the query fails while it
    is read; None when the query cannot be made (no such log, no right to
    read it) or fails before an event is read. TimeoutError when it has not
    answered within timeout_s or earlier queries still hang
    (`answer_within`). 0 off Windows."""
    if sys.platform != "win32":
        return 0
    return answer_within(lambda: _count(channel, xpath), timeout_s, kind="event log")
