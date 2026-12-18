"""watch.py: what pause C's runner reads of a part on the card while it
runs and once it has ended (README.md, "Before and after each part"): the
processes under the runner (a pytest of the check's tests, and every
process a part started, recorded so that one left alive after its end is
found), the processes that name the pause's folder, what a part's logs
gained (in which the runner looks for a HIP error's text, and in dq's for
its tests skipped for want of the card: readings.dq_sight), and whether
the card probe's end may be the card's. Torch-free; it reads processes
and files.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from scripts.gpu_yield import tree_pids

# A HIP error's text: torch's, the runtime's names of its statuses, the project's own kernels' (check_hip in
# wesnoth_ai/hip_kernels.py: "<call> returned hipError <n>"). Not a bare "hipError <n>": dq_bins.py writes that
# in card.log for an occupancy that could not be read, which is no fault.
FAULT_TEXT = re.compile(r"HIP error|returned hipError|hipError(?!NotReady|Success)\w+|Memory access fault|"
                        r"HSA_STATUS_ERROR|launch failure|illegal (memory )?address", re.IGNORECASE)


def fault_line(text: str) -> Optional[str]:
    """The first line of `text` that names a HIP error (FAULT_TEXT), cut to
    300 characters. The runtime's own log lines (":3:...") are passed
    over: they name statuses like hipErrorNotReady as answers."""
    for line in text.splitlines():
        if not line.startswith(":") and FAULT_TEXT.search(line):
            return line.strip()[:300]
    return None


def gained(paths: Iterable[Path], offsets: Optional[Dict[Path, int]] = None) -> List[Tuple[Path, str]]:
    """Each of `paths` that can be read, with its text. With `offsets` (a
    file's bytes already read), only what each file gained since, up to its
    last whole line, and the offsets are moved on: the runner's poll reads
    a part's logs so while the part writes them."""
    out = []
    for p in paths:
        start = offsets.get(p, 0) if offsets is not None else 0
        try:
            with open(p, "rb") as f:
                f.seek(start)
                data = f.read()
        except OSError:
            continue
        if offsets is not None:
            data = data[:data.rfind(b"\n") + 1]
            offsets[p] = start + len(data)
        out.append((p, data.decode("utf-8", errors="replace")))
    return out


def hip_in(texts: Iterable[Tuple[Path, str]]) -> Optional[str]:
    """"<file> names a HIP error: <line>" for the first of `texts` (a file
    and its text, as `gained` gives them) that holds one, or None."""
    for p, text in texts:
        line = fault_line(text)
        if line:
            return f"{p.name} names a HIP error: {line}"
    return None


def hip_error(paths: Iterable[Path], offsets: Optional[Dict[Path, int]] = None) -> Optional[str]:
    """`hip_in` over `paths`' text, or with `offsets` over what each gained
    since (`gained`)."""
    return hip_in(gained(paths, offsets))


def pytest_running() -> bool:
    """Whether a pytest runs under this process: pytest_locked.py starts its
    `python -m pytest` once it holds the machine's lock."""
    import psutil
    me = os.getpid()
    for pid in tree_pids(me) - {me}:
        try:
            line = psutil.Process(pid).cmdline()
        except (psutil.Error, OSError):
            continue
        if any(a == "-m" and b == "pytest" for a, b in zip(line, line[1:])):
            return True
    return False


def start_times(pids: Iterable[int]) -> Dict[int, float]:
    """Each of `pids` that lives, with its start time (which tells it from a
    later process given the same id)."""
    import psutil
    out = {}
    for q in pids:
        try:
            out[q] = psutil.Process(q).create_time()
        except (psutil.Error, OSError):
            continue
    return out


def processes_under(pid: int) -> Dict[int, float]:
    """Each process under `pid` (not itself) with its start time: during a
    part, the part's processes, which the runner records at each poll."""
    return start_times(tree_pids(pid) - {pid})


def survivors(seen: Dict[int, float], folder: Sequence[str], spare: str) -> List[str]:
    """The processes of the pause's parts still alive, as "pid <n>:
    <command line>" lines:
    - those in `seen` (recorded under the runner during a part) that live
      with the same start time;
    - any python process, wherever it is, whose command line names one of
      `folder` (the pause's output folder: every process of a part carries
      it). It finds a part's process whose parent has died: a venv's
      python.exe is a launcher, and when the launcher is killed the
      interpreter under it, stuck in the driver, may live on outside the
      runner's tree.
    This process, and a python process whose command line names `spare`
    (the runner's script: a --check-relaunch beside it), are not counted."""
    import psutil
    me = os.getpid()
    alive: Dict[int, str] = {}
    for pid, created in seen.items():
        try:
            q = psutil.Process(pid)
            if q.create_time() == created and q.status() != psutil.STATUS_ZOMBIE:
                alive[pid] = " ".join(q.cmdline())
        except (psutil.Error, OSError):
            continue
    for q in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if q.info["pid"] == me or q.info["pid"] in alive or not (q.info["name"] or "").lower().startswith("python"):
                continue
            line = " ".join(q.info["cmdline"] or [])
        except (psutil.Error, OSError):
            continue
        if spare not in line and any(f in line for f in folder):
            alive[q.info["pid"]] = line
    return [f"pid {pid}: {line[:300]}" for pid, line in sorted(alive.items())]


def probe_fault(probe: Dict, log_path: Path) -> Optional[str]:
    """Why the card probe's end (checks.run_probe, its log `log_path`) may
    be the card's, or None (run_pause_c.py, `Pause.probe_before`): its
    processes not ended, a HIP error's text in its run's part of its log,
    no end within its timeout (it may have hung), or a status none of its
    own (0, 1, 2: a crash's)."""
    if probe.get("survivors"):
        return probe["why"]
    try:
        logged = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        logged = ""
    hip = fault_line(logged.rsplit("\n==== ", 1)[-1])
    if hip:
        return f"{log_path.name} names a HIP error: {hip}"
    if probe["rc"] is None:
        return f"{probe['why']}: it may have hung"
    if probe["rc"] not in (0, 1, 2):
        return f"it ended with status {probe['rc']}, none of its own (0, 1 or 2): a crash's"
    return None
