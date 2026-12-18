"""card_sampler.py: Windows' counters of the RX 6600, read in a side
thread of pause A's runner (README.md). Torch-free.

One reading is one call of PowerShell's Get-Counter over four counters:
- `\\GPU Engine(*)\\Utilization Percentage`: each process's share of each
  engine's time over the second the call measures; a process's use is its
  busiest engine's (scripts/gpu_yield.py, "Time");
- `\\GPU Adapter Memory(*)\\Dedicated Usage` and
  `\\GPU Process Memory(*)\\Dedicated Usage`: what the card holds, and each
  process's share (gpu_yield.py, "Memory");
- `\\GPU Process Memory(*)\\Shared Usage`: what each process holds in the
  main memory the card reads through, where a process spills when the card
  is full.

The card is the adapter that holds the most dedicated memory
(`gpu_yield.card_adapter`). "Own" is the runner's process tree: the
runner holds nothing on the card, so what the tree holds is the tool's.
A process's figures are summed over the tree (a venv's python.exe is a
launcher whose child is the interpreter).

Each row of the samples file: t0, t1 (epoch seconds around the call), the
part it was taken in, own_busy_pct (the tree's busiest engine),
others_busy_pct and others_busy_pid, own_mb, own_shared_mb, others_mb
(the card's total less own_mb), card_mb; or `error` when no reading came.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Set

from scripts.gpu_yield import card_adapter, parse_memory, parse_samples, tree_pids

COUNTERS = (r"\GPU Engine(*)\Utilization Percentage", r"\GPU Adapter Memory(*)\Dedicated Usage",
            r"\GPU Process Memory(*)\Dedicated Usage", r"\GPU Process Memory(*)\Shared Usage")


def counter_text(timeout_s: float = 30.0) -> Optional[str]:
    """One sample of COUNTERS as `path|instance=value` lines; None off
    Windows or when nothing could be read. A process that ends during the
    call drops its own lines only (-ErrorAction SilentlyContinue)."""
    if sys.platform != "win32":
        return None
    paths = ", ".join(f"'{c}'" for c in COUNTERS)
    cmd = (f"(Get-Counter {paths} -ErrorAction SilentlyContinue).CounterSamples | "
           f"ForEach-Object {{ $_.Path + '|' + $_.InstanceName + '=' + $_.CookedValue }}")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                           timeout=timeout_s)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.stdout.strip() else None


def reading(text: str, own: Set[int]) -> Optional[Dict]:
    """One sample's figures for the process tree `own` (module docstring);
    None when the card's memory was not in it."""
    engine, memory, shared = [], [], []
    for line in text.splitlines():
        path, sep, rest = line.strip().partition("|")
        if not sep:
            continue
        p = path.lower()
        if "utilization percentage" in p:
            engine.append(rest)
        elif "shared usage" in p:
            shared.append(rest)
        elif "dedicated usage" in p:
            memory.append(rest)
    adapters, processes = parse_memory("\n".join(memory))
    card = card_adapter(adapters)
    if card is None:
        return None
    use = parse_samples("\n".join(engine), card)
    _, spilled = parse_memory("\n".join(shared))
    others = [(pct, pid) for pid, pct in use.items() if pid not in own]
    others_pct, others_pid = max(others) if others else (0.0, None)
    own_mb = sum(mb for (a, pid), mb in processes.items() if a == card and pid in own)
    return {"own_busy_pct": max((use.get(pid, 0.0) for pid in own), default=0.0),
            "others_busy_pct": others_pct, "others_busy_pid": others_pid,
            "own_mb": own_mb,
            "own_shared_mb": sum(mb for (a, pid), mb in spilled.items() if a == card and pid in own),
            "others_mb": adapters[card] - own_mb, "card_mb": adapters[card]}


class CardSampler(threading.Thread):
    """Readings appended to `path` (one JSON row each) every `every_s`
    seconds at most, tagged with the part the runner names (`set_part`),
    until `stop`. `own` gives the tree whose figures are its own."""

    def __init__(self, path: Path, own: Callable[[], Set[int]] = lambda: tree_pids(os.getpid()),
                 read: Callable[[], Optional[str]] = counter_text):
        super().__init__(name="card-sampler", daemon=True)
        self.path, self.own, self.read = Path(path), own, read
        self.part, self.every_s = "idle", 10.0
        self._halt = threading.Event()

    def set_part(self, part: str, every_s: float) -> None:
        self.part, self.every_s = part, float(every_s)

    def stop(self) -> None:
        self._halt.set()

    def run(self) -> None:
        while not self._halt.is_set():
            t0 = time.time()
            part = self.part
            text = self.read()
            row: Dict = {"t0": t0, "t1": time.time(), "part": part}
            got = reading(text, self.own()) if text else None
            row.update(got if got is not None else {"error": "no reading of the card's counters"})
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            self._halt.wait(max(0.0, self.every_s - (time.time() - t0)))


def load(path: Path) -> List[Dict]:
    if not Path(path).is_file():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def in_window(rows: Iterable[Dict], start: float, end: float) -> List[Dict]:
    """The readings whose middle lies in [start, end] (epoch seconds)."""
    return [r for r in rows if "error" not in r and start <= (r["t0"] + r["t1"]) / 2.0 <= end]


def summary(rows: List[Dict]) -> Dict:
    """Over some readings: their count, the tree's mean busy share (0..1),
    the most the tree held on the card and in main memory (and how much
    that rose from the first reading), the most the other programs held
    and used, and the most the card held in all."""
    good = [r for r in rows if "error" not in r]
    if not good:
        return {"readings": 0, "errors": len(rows)}
    first_shared = good[0]["own_shared_mb"]
    return {"readings": len(good), "errors": len(rows) - len(good),
            "busy_share": sum(r["own_busy_pct"] for r in good) / len(good) / 100.0,
            "own_mb_peak": max(r["own_mb"] for r in good),
            "own_shared_mb_peak": max(r["own_shared_mb"] for r in good),
            "own_shared_rise_mb": max(r["own_shared_mb"] for r in good) - first_shared,
            "others_mb_max": max(r["others_mb"] for r in good),
            "card_mb_max": max(r["card_mb"] for r in good),
            "others_busy_pct_max": max(r["others_busy_pct"] for r in good)}
