"""amd_api_log.py: the HIP runtime's API log of part (a)'s counting take,
cut into the group's time steps and counted. Torch-free.

The log is the runtime's own (`AMD_LOG_LEVEL=3`, `AMD_LOG_MASK=1`: LOG_API
alone, as clr's rocclr/utils/debug.hpp numbers it): a line on entry to
every HIP call, `<name> ( <arguments> )`, and one on its return,
`<name>: Returned <status> : ...`. Every line begins with the runtime's
stamp and the calling thread. The format strings were read in the runtime
that runs (amdhip64_7.dll of the ROCm venv, 2026-12-18):
":%d:%-25s:%-4d: %010llu us: %s %s", the first %s being
"[pid:%u tid: 0x%05x]"; "%s %s ( %s ) %s" and "%s: Returned %s : %s".
Nothing else of the line is relied on. A call's host time is its
return's stamp less its entry's, the two paired on their thread (a stack
a thread, since a call may make another inside it); LOG_TS, which would
print the same duration, is not asked for.

The take calls a marker (`hipRuntimeGetVersion` through ctypes, with a
pointer of its own as the argument, so that another caller's call of it
is not taken for one; torch's `hipMemGetInfo` where the runtime could not
be reached) once at each point the worker names, in order. The worker
writes each point's label to `markers.txt` before it calls the marker
(profile_group.py), so a take cut short keeps the labels of the markers
it made: "init", the group's "start", each time step's forward ("1:f<t>",
the attempt's number first), each recomputation in the backward ("1:r<i>":
the i-th recomputed is time step T-1-i, since the backward takes the steps
from the last), its "end". The calls between two markers are a segment's.
A forward segment holds the step's forward and what the loop stages for
the next step before its forward (the step's weights, its results, the
logged probabilities, the memories it reads copied to the host); a
backward one the recomputed forward and that step's backward.

Counted per segment, by kind of call:
- h2d, d2h, d2d, h2h, memcpy_default (`hipMemcpyDefault`: the runtime
  picks), memcpy_unknown (no kind read): the hipMemcpy* calls, by the
  direction their kind argument or their name gives; with their bytes,
  by size (`small` under 1 KiB, which the runtime copies in the kernels'
  queue; `mid` 1 KiB to 64 KiB; `large`; README of
  training/metrics/wait_cause_20261216, "The runtime's source");
- memset: every hipMemset* call;
- launch: every kernel launch call;
- sync: hipDeviceSynchronize, hipStreamSynchronize, hipEventSynchronize;
- event: hipEventRecord, hipStreamWaitEvent, hipEventQuery, hipStreamQuery;
- other: the rest, named in `names`.
`not_staged` sums the copy and fill commands that staging the host's data
in one copy (audit R9) does not take in by itself: d2d, h2h, memset, and,
counted as such since their direction is not read, memcpy_default and
memcpy_unknown. Under AMD_SERIALIZE_COPY each is a drain (that README:
the setting reaches every read, write, copy and fill command); their host
times, read apart by kind, show it.
"""
from __future__ import annotations

import re
import time
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Dict, List, Optional, Tuple

LINE = re.compile(r"(\d+) us:\s*\[pid:\s*\d+\s+tid:\s*0x([0-9a-fA-F]+)\]\s*(.*)$")
ENTRY = re.compile(r"\b(hip[A-Za-z0-9_]+) \((.*)\)")
RETURN = re.compile(r"\b(hip[A-Za-z0-9_]+): Returned (\w+)")
KINDS = {"hipMemcpyHostToHost": "h2h", "hipMemcpyHostToDevice": "h2d", "hipMemcpyDeviceToHost": "d2h",
         "hipMemcpyDeviceToDevice": "d2d", "hipMemcpyDefault": "memcpy_default"}
KIND_NUMBERS = {"0": "h2h", "1": "h2d", "2": "d2h", "3": "d2d", "4": "memcpy_default"}
NAME_KINDS = (("HtoD", "h2d"), ("DtoH", "d2h"), ("DtoD", "d2d"), ("HtoH", "h2h"), ("HtoA", "h2d"),
              ("AtoH", "d2h"), ("DtoA", "d2d"), ("AtoD", "d2d"))
COPIES = ("h2d", "d2h", "d2d", "h2h", "memcpy_default", "memcpy_unknown")
NOT_STAGED = ("d2d", "h2h", "memset", "memcpy_default", "memcpy_unknown")
SYNCS = {"hipDeviceSynchronize", "hipStreamSynchronize", "hipEventSynchronize"}
EVENTS = {"hipEventRecord", "hipStreamWaitEvent", "hipEventQuery", "hipStreamQuery", "hipEventRecordWithFlags"}
CATEGORIES = COPIES + ("memset", "launch", "sync", "event", "other")
TIMED = COPIES + ("memset", "sync")      # kinds whose host times are kept one by one (the rest are summed)
SMALL, MID = 1024, 65536            # bytes: under 1 KiB the kernels' queue; 1 KiB to 64 KiB; more
CHECK_EVERY = 100_000               # lines between two looks at the clock


def _args(text: str) -> List[str]:
    return [a.strip() for a in text.split(",")]


def copy_kind(name: str, args: List[str]) -> str:
    """The direction of a hipMemcpy* call: from its name's HtoD-like part,
    else from a kind among its arguments (by name or number: the plain
    calls take it fourth)."""
    for part, kind in NAME_KINDS:
        if part in name:
            return kind
    for a in args:
        if a in KINDS:
            return KINDS[a]
    if name in ("hipMemcpy", "hipMemcpyAsync", "hipMemcpyWithStream") and len(args) > 3:
        return KIND_NUMBERS.get(args[3], "memcpy_unknown")
    return "memcpy_unknown"


def copy_bytes(name: str, args: List[str]) -> Optional[int]:
    """The bytes of a 1-D copy (the third argument of hipMemcpy,
    hipMemcpyAsync, hipMemcpyWithStream and the HtoD-like calls); None for
    the others."""
    if name.startswith("hipMemcpy") and "2D" not in name and "3D" not in name and len(args) > 2:
        try:
            return int(args[2], 0)
        except ValueError:
            return None
    return None


def category(name: str, args: List[str]) -> str:
    if name.startswith("hipMemcpy"):
        return copy_kind(name, args)
    if name.startswith("hipMemset"):
        return "memset"
    if "Launch" in name and name != "hipGraphLaunch":
        return "launch"
    if name in SYNCS:
        return "sync"
    if name in EVENTS:
        return "event"
    return "other"


def _size_class(n: Optional[int]) -> str:
    if n is None:
        return "unknown"
    return "small" if n < SMALL else "mid" if n < MID else "large"


def pointer(text: str) -> Optional[int]:
    """A pointer argument as the log prints it (with or without 0x)."""
    t = text.strip().lower()
    try:
        return int(t[2:] if t.startswith("0x") else t, 16)
    except ValueError:
        return None


def read_labels(path: Path) -> List[str]:
    """markers.txt's labels, one a line, in the order the take made them."""
    if not path.is_file():
        return []
    return [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def parse_log(path: Path, labels: List[str], marker: str, marker_arg: Optional[int] = None,
              deadline: Optional[float] = None) -> Dict:
    """The log at `path` cut at the calls of `marker` whose first argument
    is `marker_arg` (the worker's own pointer; any call of that name when
    None): the i-th one opens the segment labels[i] (the lines before the
    first are `before`). A call of that name with another argument is
    another caller's (rocBLAS asks the runtime's version too), counted as
    `other`. Each return is paired with its thread's entry of the same
    name: its host time goes to the segment the entry was in.
    `deadline` (time.monotonic()): the reading stops there, `cut_at_line`
    saying where.
    Returns {"segments": {label: {"counts", "bytes", "sizes", "micros"}},
    "timed": {label: {kind: [microseconds, ...]}} for TIMED kinds,
    "names": calls by name from the first marker on, "markers": markers
    found, "expected": len(labels), "lines": lines read, "unpaired":
    returns no entry was found for, "cut_at_line"}. Fewer markers than
    labels: the log was cut short (a size limit of the runtime's, or the
    file not flushed when the take was cut)."""
    segments: Dict[str, Dict] = {}
    timed: Dict[str, Dict[str, List[int]]] = {}

    def seg(label: str) -> Dict:
        return segments.setdefault(label, {"counts": Counter(), "bytes": Counter(), "sizes": Counter(),
                                           "micros": Counter()})

    stacks: Dict[str, List[Tuple[str, Optional[int], str, str]]] = {}    # tid -> [(name, us, kind, label)]
    current, found, lines, unpaired, cut = "before", 0, 0, 0, None
    names: Counter = Counter()
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            lines += 1
            if deadline is not None and lines % CHECK_EVERY == 0 and time.monotonic() > deadline:
                cut = lines
                break
            m = LINE.search(line)
            stamp, tid, message = (int(m.group(1)), m.group(2), m.group(3)) if m else (None, "?", line)
            if "Returned" in message:
                r = RETURN.search(message)
                if r is None:
                    continue
                stack = stacks.get(tid, [])
                at = next((i for i in range(len(stack) - 1, -1, -1) if stack[i][0] == r.group(1)), None)
                if at is None:
                    unpaired += 1
                    continue
                name, began, kind, label = stack[at]
                del stack[at:]                    # a nested call whose return was lost goes with it
                if kind != "marker" and began is not None and stamp is not None:
                    seg(label)["micros"][kind] += stamp - began
                    if kind in TIMED:
                        timed.setdefault(label, {}).setdefault(kind, []).append(stamp - began)
                continue
            e = ENTRY.search(message)
            if e is None:
                continue
            name = e.group(1)
            args = _args(e.group(2))
            if name == marker and (marker_arg is None or (args and pointer(args[0]) == marker_arg)):
                current = labels[found] if found < len(labels) else f"extra{found - len(labels)}"
                found += 1
                seg(current)
                stacks.setdefault(tid, []).append((name, stamp, "marker", current))
                continue
            kind = category(name, args)
            stacks.setdefault(tid, []).append((name, stamp, kind, current))
            s = seg(current)
            s["counts"][kind] += 1
            if kind in COPIES:
                n = copy_bytes(name, args)
                s["bytes"][kind] += n or 0
                s["sizes"][f"{kind}_{_size_class(n)}"] += 1
            if found:
                names[name] += 1
    return {"segments": segments, "timed": timed, "names": names, "markers": found, "expected": len(labels),
            "lines": lines, "unpaired": unpaired, "cut_at_line": cut}


def _attempt(segments: Dict[str, Dict]) -> Optional[str]:
    """The last attempt of the group's gradient in the log (a gradient
    that overflows its loss scale is taken again: "2:f0" ...)."""
    tried = {k.split(":")[0] for k in segments if ":" in k}
    return max(tried, key=int) if tried else None


def by_step(segments: Dict[str, Dict], attempt: str) -> Dict[int, Tuple[str, Optional[str]]]:
    """{time step t: (its forward segment, its backward segment or None)}.
    The i-th recomputation is time step T-1-i, T the forwards found; a log
    cut short in the backward leaves the first time steps without one."""
    fwd = {int(k.split(":f")[1]): k for k in segments if k.startswith(f"{attempt}:f")}
    rec = {int(k.split(":r")[1]): k for k in segments if k.startswith(f"{attempt}:r")}
    last = len(fwd) - 1
    return {t: (fwd[t], rec.get(last - t)) for t in sorted(fwd)}


def _stats(values: List[float]) -> Dict:
    if not values:
        return {}
    ordered = sorted(values)
    return {"mean": sum(values) / len(values), "median": median(values), "least": ordered[0],
            "p90": ordered[int(0.9 * (len(ordered) - 1))], "most": ordered[-1], "n": len(values)}


def _count(c: Counter, kind: str) -> int:
    if kind == "copy_and_fill":
        return sum(c[k] for k in COPIES) + c["memset"]
    if kind == "not_staged":
        return sum(c[k] for k in NOT_STAGED)
    return c[kind]


def summarize(parsed: Dict) -> Dict:
    """Per time step, each kind's calls (`copy_and_fill`: every copy and
    fill command, each one a drain under AMD_SERIALIZE_COPY; `not_staged`:
    module docstring), over the step's forward and backward segments
    together (`per_step`: the steps that have both), and apart (`forward`,
    `backward`); the group's totals from its start marker to its end
    marker, also divided by the time steps (`window_per_step`); the
    copies' bytes and sizes over that window; the host times of the calls
    by kind over the window (`window_host_us`: each TIMED kind's calls one
    by one, the others summed)."""
    segments = parsed["segments"]
    attempt = _attempt(segments)
    steps = by_step(segments, attempt) if attempt else {}
    kinds = CATEGORIES + ("copy_and_fill", "not_staged")
    both = {t: (f, r) for t, (f, r) in steps.items() if r is not None}
    per_step = {k: _stats([_count(segments[f]["counts"], k) + _count(segments[r]["counts"], k)
                           for f, r in both.values()]) for k in kinds}
    forward = {k: _stats([_count(segments[f]["counts"], k) for f, _ in steps.values()]) for k in kinds}
    backward = {k: _stats([_count(segments[r]["counts"], k) for _, r in both.values()]) for k in kinds}
    window = [k for k in segments if k == "start" or ":" in k]
    totals, sizes, nbytes, micros = Counter(), Counter(), Counter(), Counter()
    host: Dict[str, List[int]] = {}
    for label in window:
        totals.update(segments[label]["counts"])
        sizes.update(segments[label]["sizes"])
        nbytes.update(segments[label]["bytes"])
        micros.update(segments[label]["micros"])
        for kind, values in parsed.get("timed", {}).get(label, {}).items():
            host.setdefault(kind, []).extend(values)
    n = max(1, len(steps))
    host_us = {k: {**_stats(v), "total": sum(v)} for k, v in host.items()}
    for k, v in micros.items():
        host_us.setdefault(k, {"total": v})
    return {"attempt": attempt, "time_steps": len(steps), "time_steps_with_backward": len(both),
            "complete": parsed["markers"] >= parsed["expected"] and parsed.get("cut_at_line") is None
            and "end" in segments, "markers": parsed["markers"], "expected_markers": parsed["expected"],
            "lines": parsed["lines"], "cut_at_line": parsed.get("cut_at_line"),
            "unpaired_returns": parsed.get("unpaired", 0),
            "per_step": per_step, "forward": forward, "backward": backward,
            "window_totals": dict(totals), "window_per_step": {k: v / n for k, v in totals.items()},
            "window_copy_and_fill_per_step": (sum(totals[k] for k in COPIES) + totals["memset"]) / n,
            "window_not_staged_per_step": sum(totals[k] for k in NOT_STAGED) / n,
            "window_copy_sizes": dict(sizes), "window_copy_bytes": dict(nbytes),
            "window_host_us": host_us, "top_names": parsed["names"].most_common(40)}
