"""amd_api_log.py: the HIP runtime's API log of part (a)'s counting take,
cut into the group's time steps and counted. Torch-free.

The log is the runtime's own (`AMD_LOG_LEVEL=3`, `AMD_LOG_MASK` with
LOG_API, 0x1, and LOG_TS, 0x80000, as clr's rocclr/utils/debug.hpp numbers
them): a line on entry to every HIP call, `<name> ( <arguments> )`, and
one on its return, `<name>: Returned <status> ...`, which LOG_TS ends
with `duration: <n> us`. The format strings were read in the runtime that
runs (amdhip64_7.dll of the ROCm venv, 2026-12-18): ":%d:%-25s:%-4d:
%010llu us: %s %s", "%s ( %s ) %s", "Returned %s : %s" and
"duration: %llu us". Nothing else of the line is relied on.

The take calls a marker (`hipRuntimeGetVersion` through ctypes, with a
pointer of its own as the argument, so that another caller's call of it
is not taken for one; torch's `hipMemGetInfo` where the runtime could not
be reached) once at each point the worker names, in order
(profile_group.py, `markers.json`): "init", the group's "start", each time
step's forward ("1:f<t>", the attempt's number first), each recomputation
in the backward ("1:r<i>": the i-th recomputed is time step T-1-i, since
the backward takes the steps from the last), its "end". The calls between
two markers are a segment's. A forward segment holds the
step's forward and what the loop stages for the next step before its
forward (the step's weights, its results, the logged probabilities, the
memories it reads copied to the host); a backward one the recomputed
forward and that step's backward.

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
With LOG_TS, the summed durations (microseconds, on the host) of the
returns of each kind.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Dict, List, Optional, Tuple

ENTRY = re.compile(r"\b(hip[A-Za-z0-9_]+) \((.*)\)")
RETURN = re.compile(r"\b(hip[A-Za-z0-9_]+): Returned (\w+)")
DURATION = re.compile(r"duration: (\d+) us")
KINDS = {"hipMemcpyHostToHost": "h2h", "hipMemcpyHostToDevice": "h2d", "hipMemcpyDeviceToHost": "d2h",
         "hipMemcpyDeviceToDevice": "d2d", "hipMemcpyDefault": "memcpy_default"}
KIND_NUMBERS = {"0": "h2h", "1": "h2d", "2": "d2h", "3": "d2d", "4": "memcpy_default"}
NAME_KINDS = (("HtoD", "h2d"), ("DtoH", "d2h"), ("DtoD", "d2d"), ("HtoH", "h2h"), ("HtoA", "h2d"),
              ("AtoH", "d2h"), ("DtoA", "d2d"), ("AtoD", "d2d"))
COPIES = ("h2d", "d2h", "d2d", "h2h", "memcpy_default", "memcpy_unknown")
SYNCS = {"hipDeviceSynchronize", "hipStreamSynchronize", "hipEventSynchronize"}
EVENTS = {"hipEventRecord", "hipStreamWaitEvent", "hipEventQuery", "hipStreamQuery", "hipEventRecordWithFlags"}
CATEGORIES = COPIES + ("memset", "launch", "sync", "event", "other")
SMALL, MID = 1024, 65536            # bytes: under 1 KiB the kernels' queue; 1 KiB to 64 KiB; more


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


def parse_log(path: Path, labels: List[str], marker: str, marker_arg: Optional[int] = None) -> Dict:
    """The log at `path` cut at the calls of `marker` whose first argument
    is `marker_arg` (the worker's own pointer; any call of that name when
    None): the i-th one opens the segment labels[i] (the lines before the
    first are `before`). A call of that name with another argument is
    another caller's (rocBLAS asks the runtime's version too), counted as
    `other`.
    Returns {"segments": {label: {"counts", "bytes", "sizes", "micros"}},
    "names": calls by name from the first marker on, "markers": markers
    found, "expected": len(labels), "lines": lines read}. Fewer markers
    than labels: the log was cut short (a take past its cut, or a size
    limit of the runtime's)."""
    segments: Dict[str, Dict] = {}

    def seg(label: str) -> Dict:
        return segments.setdefault(label, {"counts": Counter(), "bytes": Counter(), "sizes": Counter(),
                                           "micros": Counter()})

    current, found, lines = "before", 0, 0
    names: Counter = Counter()
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            lines += 1
            if "Returned" in line:
                m = RETURN.search(line)
                d = DURATION.search(line) if m else None
                if m and d and m.group(1) != marker:
                    name = m.group(1)
                    # A return names no arguments, so a copy's direction is not known here.
                    kind = "copies" if name.startswith("hipMemcpy") else category(name, [])
                    seg(current)["micros"][kind] += int(d.group(1))
                continue
            m = ENTRY.search(line)
            if m is None:
                continue
            name = m.group(1)
            args = _args(m.group(2))
            if name == marker and (marker_arg is None or (args and pointer(args[0]) == marker_arg)):
                current = labels[found] if found < len(labels) else f"extra{found - len(labels)}"
                found += 1
                seg(current)
                continue
            kind = category(name, args)
            s = seg(current)
            s["counts"][kind] += 1
            if kind in COPIES:
                n = copy_bytes(name, args)
                s["bytes"][kind] += n or 0
                s["sizes"][f"{kind}_{_size_class(n)}"] += 1
            if found:
                names[name] += 1
    return {"segments": segments, "names": names, "markers": found, "expected": len(labels), "lines": lines}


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
    return {"mean": sum(values) / len(values), "median": median(values), "least": min(values),
            "most": max(values), "n": len(values)}


def _count(c: Counter, kind: str) -> int:
    return sum(c[k] for k in COPIES) + c["memset"] if kind == "copy_and_fill" else c[kind]


def summarize(parsed: Dict) -> Dict:
    """Per time step, each kind's calls (and `copy_and_fill`, every copy
    and fill command: each one a drain under AMD_SERIALIZE_COPY), over
    the step's forward and backward segments together (`per_step`: the
    steps that have both), and apart (`forward`, `backward`); the group's
    totals from its start marker to its end marker, also divided by the
    time steps (`window_per_step`); the copies' bytes and sizes over that
    window; the summed durations of the returns (LOG_TS)."""
    segments = parsed["segments"]
    attempt = _attempt(segments)
    steps = by_step(segments, attempt) if attempt else {}
    kinds = CATEGORIES + ("copy_and_fill",)
    both = {t: (f, r) for t, (f, r) in steps.items() if r is not None}
    per_step = {k: _stats([_count(segments[f]["counts"], k) + _count(segments[r]["counts"], k)
                           for f, r in both.values()]) for k in kinds}
    forward = {k: _stats([_count(segments[f]["counts"], k) for f, _ in steps.values()]) for k in kinds}
    backward = {k: _stats([_count(segments[r]["counts"], k) for _, r in both.values()]) for k in kinds}
    window = [k for k in segments if k == "start" or ":" in k]
    totals, sizes, nbytes, micros = Counter(), Counter(), Counter(), Counter()
    for label in window:
        totals.update(segments[label]["counts"])
        sizes.update(segments[label]["sizes"])
        nbytes.update(segments[label]["bytes"])
        micros.update(segments[label]["micros"])
    n = max(1, len(steps))
    return {"attempt": attempt, "time_steps": len(steps), "time_steps_with_backward": len(both),
            "complete": parsed["markers"] >= parsed["expected"], "markers": parsed["markers"],
            "expected_markers": parsed["expected"], "lines": parsed["lines"],
            "per_step": per_step, "forward": forward, "backward": backward,
            "window_totals": dict(totals), "window_per_step": {k: v / n for k, v in totals.items()},
            "window_copy_and_fill_per_step": (sum(totals[k] for k in COPIES) + totals["memset"]) / n,
            "window_copy_sizes": dict(sizes), "window_copy_bytes": dict(nbytes),
            "window_return_micros": dict(micros), "top_names": parsed["names"].most_common(40)}
