"""The calibration reading's files, in this folder only (no torch here).

- `c1_readings.jsonl`: one row per network of the probe (status "read" with
  its readings, or "not read" with why), appended as each network ends.
- `c1_checks.jsonl`: the same for the one-game checks (`--game`).
- `c1_rows/<mode>_<net>.json`: each decision's readings, by game-side.
- `c1_rows/<mode>_<net>.npz`: the laws the summary's temperature search
  reads (c1_calc.py).
- `c1_read.lock`: stands while a c1_read.py process lives (its pid, start
  and arguments). Only one reading runs at a time, and the summary waits
  for it (prereg.md, "Changes before any reading", change 1).
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
ROWS = HERE / "c1_rows"
LOCK = HERE / "c1_read.lock"

log = logging.getLogger("c1_record")


def table(mode: str) -> Path:
    return HERE / ("c1_readings.jsonl" if mode == "probe" else "c1_checks.jsonl")


def jsonl(path: Path) -> List[Dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def done_nets(mode: str) -> set:
    """The networks a whole reading of `mode` holds already."""
    return {r["net"] for r in jsonl(table(mode)) if r.get("status") == "read"}


def game_checks(nets: Iterable[str]) -> Tuple[Optional[str], Dict[str, Dict]]:
    """(why the probe may not run, or None; each net's last "read" row of
    c1_checks.jsonl). The probe runs only once each of `nets` has a one-game
    check read with sanity PASS; whether it ran on the same code is asked
    once the code is read (c1_code.same)."""
    last: Dict[str, Dict] = {}
    for r in jsonl(table("game")):
        if r.get("status") == "read":
            last[r["net"]] = r
    missing = [n for n in nets if n not in last]
    failed = [n for n in nets if n in last and last[n].get("sanity", {}).get("verdict") != "PASS"]
    if missing or failed:
        return (f"the one-game check has not passed: {'no reading of ' + ', '.join(missing) if missing else ''}"
                f"{'; ' if missing and failed else ''}{'not PASS: ' + ', '.join(failed) if failed else ''}"), last
    return None, last


def clean(x):
    """JSON without NaN or infinity: such values become None."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def append(mode: str, row: Dict) -> None:
    with open(table(mode), "a", encoding="utf-8") as f:
        f.write(json.dumps(clean(row), allow_nan=False) + "\n")


def write_atomic(path: Path, data: bytes) -> None:
    """Writes `path` whole or not at all (a temporary file, then a rename)."""
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def not_read(mode: str, nets: Iterable[str], why: str, step: Optional[int]) -> None:
    """A row for each network the reading ends without, with why."""
    for net in nets:
        append(mode, {"net": net, "mode": mode, "status": "not read", "why": why, "run_step": step,
                      "time": time.strftime("%Y-%m-%d %H:%M:%S")})


def _alive(pid: Optional[int]) -> bool:
    """Whether a python process with this pid lives. When it cannot be
    told (no psutil, no pid, no access), it is taken as alive: a lock is
    never taken over on a guess."""
    if not isinstance(pid, int):
        return True
    try:
        import psutil
    except ImportError:
        return True
    try:
        return "python" in psutil.Process(pid).name().lower()
    except (psutil.NoSuchProcess, ValueError, OverflowError):    # no such process, or no such pid
        return False
    except psutil.Error:
        return True


def lock_state() -> Optional[Dict]:
    """The lock's content with "alive" added; None when no lock stands. A
    lock that cannot be read (being written, or broken) reads as alive."""
    try:
        text = LOCK.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as e:
        return {"pid": None, "alive": True, "why": f"unreadable: {e}"}
    try:
        st = json.loads(text)
    except ValueError:
        return {"pid": None, "alive": True, "why": f"not whole: {text[:80]!r}"}
    st["alive"] = _alive(st.get("pid"))
    return st


def take_lock(args: List[str]) -> Optional[str]:
    """Takes the lock for this process; None when taken, else why not. A
    lock whose process no longer lives is removed, once, and taken."""
    for attempt in (1, 2):
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            st = lock_state()
            if attempt == 1 and st is not None and st.get("alive") is False:
                log.warning("a lock of a process no longer alive is removed: %s", st)
                try:
                    LOCK.unlink()
                except FileNotFoundError:
                    pass
                continue
            return f"{LOCK.name} stands: {st}"
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"pid": os.getpid(), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "args": list(args)}, f)
        return None
    return f"{LOCK.name} could not be taken"


def release_lock() -> None:
    """Removes the lock if this process holds it. A reader holding the file
    for a moment makes the removal fail on Windows, so it is tried again."""
    st = lock_state()
    if st is None or st.get("pid") != os.getpid():
        return
    for _ in range(20):
        try:
            LOCK.unlink()
            return
        except FileNotFoundError:
            return
        except PermissionError:
            time.sleep(0.25)
    log.error("%s could not be removed: remove it by hand once no c1_read.py process lives", LOCK)
