"""Pause A's HIP API log cut into time steps, each copy, fill and
synchronization with its host times (DESIGN.md, "How the log was read").

The log (`AMD_LOG_LEVEL=3`, `AMD_LOG_MASK=1`) has two lines a call, its
entry and its return, each with the runtime's stamp in microseconds:

    :3:   :0   : 200943229125 us:  hipGetDeviceCount ( 000000A983ADE8A4 )
    :3:   :0   : 200943229129 us:  hipGetDeviceCount: Returned hipSuccess :

On this build the lines carry no process or thread, so a return is paired
with the last open entry of the same name. That holds for calls made from
one thread, as the pass's are: every one of the 359 markers was found.

Per segment (a time step's forward `1:f<t>`, its recomputation and
backward `1:r<t>`), each event is

    [kind, name, bytes, t_in, t_out, previous call, next work entry,
     launches after it, {launch name: count}, destination]

kind: h2d, d2h, d2d (hipMemcpy* by its direction), memset, sync
(hipDeviceSynchronize, hipStreamSynchronize, hipEventSynchronize).
"next work entry" is the stamp of the next call that puts work on the
card (a launch, a copy or a fill).

Usage: api_log_steps.py <amd_api.log_PID> <markers.txt> <out.json> <marker argument>
(the marker argument as markers.json gives it, a decimal integer). It
reads the log once, line by line; run it at Idle priority beside a run."""
from __future__ import annotations

import json
import sys
from collections import Counter
from typing import Dict, List, Optional

QUIET = {"hipGetDevice", "hipGetLastError", "hipGetDevicePropertiesR0600", "hipDevicePrimaryCtxGetState",
         "hipStreamIsCapturing", "hipStreamGetCaptureInfo_v2", "hipDeviceGetAttribute", "hipStreamGetDevice",
         "hipGetDeviceCount"}
SYNCS = ("hipDeviceSynchronize", "hipStreamSynchronize", "hipEventSynchronize")
DIRECTIONS = {"hipMemcpyHostToDevice": "h2d", "hipMemcpyDeviceToHost": "d2h", "hipMemcpyDeviceToDevice": "d2d"}
MARKER = "hipRuntimeGetVersion"


def kind_of(name: str, args: List[str]) -> Optional[str]:
    """The event kind of a call, None for a call that is not counted."""
    if name.startswith("hipMemcpy"):
        return next((DIRECTIONS[a] for a in args if a in DIRECTIONS), "copy?")
    if name.startswith("hipMemset"):
        return "memset"
    if name in SYNCS:
        return "sync"
    if "Launch" in name:
        return "launch"
    return None


def size_of(kind: str, args: List[str]) -> Optional[int]:
    """The bytes of a copy or fill: its third argument."""
    if kind == "sync" or len(args) < 3:
        return None
    try:
        return int(args[2], 0)
    except ValueError:
        return None


def read(log_path: str, labels: List[str], marker_arg: int) -> Dict:
    segments: Dict[str, Dict] = {}
    current, found, lines = "before", 0, 0
    open_calls: Dict[str, list] = {}         # name -> stack of (t_in, (segment, event index) or None)
    previous: Optional[str] = None
    waiting: list = []                       # events waiting for the next work call's entry
    launch_names: Counter = Counter()
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            lines += 1
            i = line.find(" us:")
            if i < 0:
                continue
            try:
                t = int(line[line.rfind(":", 0, i) + 1:i].strip())
            except ValueError:
                continue
            msg = line[i + 4:].replace("\x1b[32m", "").replace("\x1b[0m", "").strip()
            r = msg.find(": Returned ")
            if r >= 0 and "(" not in msg[:r]:
                stack = open_calls.get(msg[:r].strip())
                if stack:
                    _, where = stack.pop()
                    if where is not None:
                        segments[where[0]]["events"][where[1]][4] = t
                continue
            p = msg.find(" (")
            if p < 0:
                continue
            name = msg[:p].strip()
            args = [a.strip() for a in msg[p + 2:msg.rfind(")") if ")" in msg else None].split(",")]
            if name == MARKER and args:
                try:
                    is_marker = int(args[0], 16) == marker_arg
                except ValueError:
                    is_marker = False
                if is_marker:
                    current = labels[found] if found < len(labels) else f"extra{found}"
                    found += 1
                    segments.setdefault(current, {"events": [], "launches": 0, "t0": t})
                    open_calls.setdefault(name, []).append((t, None))
                    continue
            seg = segments.setdefault(current, {"events": [], "launches": 0, "t0": t})
            kind = kind_of(name, args)
            where = None
            if kind == "launch":
                seg["launches"] += 1
                launch_names[name] += 1
                for ev in waiting:
                    ev[6] = t
                waiting = []
                if seg["events"]:
                    last = seg["events"][-1]
                    last[7] += 1
                    last[8][name] = last[8].get(name, 0) + 1
            elif kind is not None:
                if kind != "sync":
                    for ev in waiting:
                        ev[6] = t
                    waiting = []
                ev = [kind, name, size_of(kind, args), t, None, previous, None, 0, {}, args[0] if args else None]
                seg["events"].append(ev)
                waiting.append(ev)
                where = (current, len(seg["events"]) - 1)
            if name not in QUIET:
                previous = name
            open_calls.setdefault(name, []).append((t, where))
    return {"lines": lines, "markers": found, "labels": len(labels), "launch_names": launch_names,
            "segments": segments}


def main() -> None:
    log_path, labels_path, out_path, marker_arg = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    with open(labels_path, encoding="utf-8") as f:
        labels = [x.strip() for x in f if x.strip()]
    out = read(log_path, labels, marker_arg)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print("lines", out["lines"], "markers", out["markers"], "of", out["labels"])


if __name__ == "__main__":
    main()
