"""spill_watch.py: the copies-in-queue mode's spill reading beside the run
(README.md, "The mode's departure", its kill criteria). Torch-free and on
the CPU alone: it reads Windows' counters and the run's log.jsonl, and
writes only in its own folder.

    <.venv>\\python training\\metrics\\no_drain_20261219\\spill_watch.py --run <the teaching's folder> --out <a folder of its own> --until-step 6000

Every --every-min minutes (10), at Idle priority (set on itself; the
PowerShell it starts inherits the class), one reading: one call of pause
A's card_sampler.counter_text (Get-Counter over the card's engines and
memory, about a second), read for the teaching tool's process tree by
card_sampler.reading and engine_share.engine_kinds. The tool is the
process whose command line runs TOOL_SCRIPT, with its children; a venv's
python.exe is a launcher whose child is the interpreter with the same
command line, so the root is the one whose parent does not run it too.

Each row of readings.jsonl: t0 and t1 around the call, the run's last step
in log.jsonl, the tool's root pid and start (None when no tool runs), its
baseline, and the reading's figures (own_shared_mb, own_mb, others_mb,
card_mb, own_busy_pct, `engines`: the tree's busiest engine of each kind);
or `error` when the counters gave no reading.

The baseline is per process: the tool's own_shared_mb at its first reading
once the process has logged a step (a row of log.jsonl whose time is at or
after the process's start), so that its first pass has filled the card. A
spill: own_shared_mb above the process's baseline by more than --margin-mb
(64 MB, the largest part of a copy in the mode: README.md, "The mode") at
two readings of that process in a row. It writes a line in SPILL in --out
(the baseline and both readings) each time that holds, prints it and goes
on: the run's session reads it. Nothing here touches the run.

It refuses to start (exit 2) unless --out lies outside --run and is new or
empty, and --run holds a log.jsonl. It ends (exit 0) once log.jsonl's last
step reaches --until-step, or when a STOP file stands in --out (read before
each reading).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (REPO, REPO / "training" / "metrics" / "pause_a_20261218", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from card_sampler import counter_text, reading  # noqa: E402
from engine_share import engine_kinds  # noqa: E402
from scripts.gpu_yield import tree_pids  # noqa: E402

TOOL_SCRIPT = "scripts/teach_local.py"   # the teaching tool's process (scripts/teach_legs_local.py, TOOL)
EVERY_MIN = 10.0
MARGIN_MB = 64.0
READINGS, SPILL, STOP = "readings.jsonl", "SPILL", "STOP"


def idle_priority() -> None:
    """This process at Idle priority; the processes it starts inherit the
    class (CreateProcess, as scripts/local_machine.py's
    below_normal_priority)."""
    if sys.platform != "win32":
        os.nice(19)
        return
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.SetPriorityClass.restype = wintypes.BOOL
    if not k32.SetPriorityClass(k32.GetCurrentProcess(), 0x40):     # IDLE_PRIORITY_CLASS
        raise ctypes.WinError(ctypes.get_last_error())


def tool_roots() -> List[Tuple[int, float]]:
    """(pid, start in epoch seconds) of each process whose command line runs
    TOOL_SCRIPT and whose parent's does not, oldest first."""
    import psutil
    runs: Dict[int, Tuple[Optional[int], float]] = {}
    for p in psutil.process_iter(["pid", "ppid", "cmdline", "create_time"]):
        args = p.info.get("cmdline") or []
        if any(str(a).replace("\\", "/").endswith(TOOL_SCRIPT) for a in args):
            runs[p.info["pid"]] = (p.info.get("ppid"), float(p.info.get("create_time") or 0.0))
    return sorted(((pid, t) for pid, (ppid, t) in runs.items() if ppid not in runs), key=lambda r: r[1])


def last_row(log: Path) -> Optional[Dict]:
    """log.jsonl's last whole row, read from its end; None without one."""
    try:
        with open(log, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 65536))
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and "step" in row:
            return row
    return None


def row_time(row: Dict) -> Optional[float]:
    """A log row's `time` (local, to the second) in epoch seconds."""
    try:
        return time.mktime(time.strptime(str(row["time"]), "%Y-%m-%d %H:%M:%S"))
    except (KeyError, ValueError, OverflowError):
        return None


class Watch:
    """The readings of the run in `run`, written in `out` (module
    docstring). `read` stands in for counter_text, `roots` for tool_roots
    and `tree` for gpu_yield.tree_pids (the tests replace them)."""

    def __init__(self, run: Path, out: Path, margin_mb: float = MARGIN_MB,
                 read: Callable[[], Optional[str]] = counter_text,
                 roots: Callable[[], List[Tuple[int, float]]] = tool_roots,
                 tree: Callable[[int], Set[int]] = tree_pids):
        self.run, self.out, self.margin_mb = Path(run), Path(out), float(margin_mb)
        self.read, self.roots, self.tree = read, roots, tree
        self.baselines: Dict[int, float] = {}          # a process's own_shared_mb once it had logged a step
        self.above: Dict[int, Optional[Dict]] = {}     # its last reading past the line, while the next is read

    def once(self) -> Dict:
        """One reading, written to readings.jsonl, and the spill line read."""
        t0 = time.time()
        last = last_row(self.run / "log.jsonl")
        roots = self.roots()
        root = roots[-1] if roots else None              # one tool at a time; the latest if not
        own = self.tree(root[0]) if root else set()
        text = self.read()
        row: Dict = {"t0": t0, "t1": time.time(), "step": last.get("step") if last else None,
                     "tool_pid": root[0] if root else None, "tool_started": root[1] if root else None}
        if len(roots) > 1:
            row["tools"] = [pid for pid, _ in roots]
        figures = reading(text, own) if text else None
        kinds = engine_kinds(text, own) if text else None
        if figures is None or kinds is None:
            row["error"] = "no reading of the card's counters"
            return self._keep(row)
        row.update(figures)
        row["engines"] = kinds
        if root is not None:
            pid, started = root
            logged = last is not None and (row_time(last) or 0.0) >= started
            if pid not in self.baselines and logged:
                self.baselines[pid] = float(row["own_shared_mb"])
            base = self.baselines.get(pid)
            row["baseline_shared_mb"] = base
            if base is not None and row["own_shared_mb"] > base + self.margin_mb:
                if self.above.get(pid) is not None:
                    self._spill(pid, base, self.above[pid], row)
                self.above[pid] = row
            else:
                self.above[pid] = None
        return self._keep(row)

    def _keep(self, row: Dict) -> Dict:
        with open(self.out / READINGS, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def _spill(self, pid: int, base: float, first: Dict, second: Dict) -> None:
        line = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tool_pid": pid, "baseline_shared_mb": base,
                "margin_mb": self.margin_mb, "readings": [first, second]}
        with open(self.out / SPILL, "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        print(f"SPILL: the tool (pid {pid}) holds {second['own_shared_mb']:.1f} MB of shared memory at step "
              f"{second.get('step')}, over its baseline of {base:.1f} MB by more than {self.margin_mb:.0f} MB "
              f"at two readings in a row ({self.out / SPILL})", flush=True)


def parse_args(argv: List[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="the teaching's folder (read only)")
    ap.add_argument("--out", type=Path, required=True, help="a folder of its own, outside --run")
    ap.add_argument("--every-min", type=float, default=EVERY_MIN, help="minutes between two readings")
    ap.add_argument("--margin-mb", type=float, default=MARGIN_MB,
                    help="the rise over a process's baseline that two readings in a row must pass")
    ap.add_argument("--until-step", type=int, default=0,
                    help="end once log.jsonl's last step reaches this (0: only a STOP file ends it)")
    a = ap.parse_args(argv)
    if not a.every_min > 0 or a.margin_mb < 0 or a.until_step < 0:
        ap.error("--every-min must be positive, --margin-mb and --until-step not negative")
    return a


def refusal(a: argparse.Namespace) -> Optional[str]:
    """Why the reading must not start, or None (module docstring)."""
    run, out = a.run.resolve(), a.out.resolve()
    if out == run or run in out.parents:
        return f"{a.out} lies in the run's folder {a.run}: a folder of its own"
    if a.out.exists() and any(a.out.iterdir()):
        return f"{a.out} is not empty"
    if not (a.run / "log.jsonl").is_file():
        return f"{a.run} holds no log.jsonl"
    return None


def main(argv: Optional[List[str]] = None, watch: Optional[Watch] = None,
         sleep: Callable[[float], None] = time.sleep, priority: Callable[[], None] = idle_priority) -> int:
    a = parse_args(list(sys.argv[1:] if argv is None else argv))
    why = refusal(a)
    if why:
        print(f"REFUSED: {why}", flush=True)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    priority()
    w = watch or Watch(a.run, a.out, a.margin_mb)
    while True:
        if (a.out / STOP).exists():
            print(f"a STOP file stands in {a.out}: ended", flush=True)
            return 0
        row = w.once()
        if a.until_step and row.get("step") is not None and int(row["step"]) >= a.until_step:
            print(f"log.jsonl reached step {row['step']}: ended", flush=True)
            return 0
        sleep(a.every_min * 60.0)


if __name__ == "__main__":
    raise SystemExit(main())
