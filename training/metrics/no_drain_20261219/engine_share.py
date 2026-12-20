"""engine_share.py: how busy the check's processes keep each kind of the
card's engines, from Windows' counters. Torch-free.

Each reading is one call of training/metrics/pause_a_20261218/
card_sampler.py's `counter_text` (PowerShell's Get-Counter), parsed twice:
- by `card_sampler.reading`, for the memory the process tree holds on the
  card and in main memory, and the other programs' use;
- here, by the engine's kind: the instance names of `\\GPU Engine(*)\\
  Utilization Percentage` end in `_engtype_<kind>` (`3D`, `Compute`,
  `Copy`, ...). For each kind, the tree's busiest engine of it on the
  card.

What it is for: the copies-in-queue mode creates no queue on the copy
engine (README.md, "The mode"), so a take in it should keep the `Copy`
engines at 0 while the run's mode, whose copies run there, does not; and
neither should spill out of the card's memory over a take's timed part
(`own_shared_rise_mb`, speed_rule.py's `acts`).
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Set

REPO = Path(__file__).resolve().parents[3]
for _p in (REPO, REPO / "training" / "metrics" / "pause_a_20261218"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from card_sampler import counter_text, reading  # noqa: E402
from scripts.gpu_yield import card_adapter, parse_memory, tree_pids  # noqa: E402

# An engine's counter instance: pid_<pid>_luid_<adapter>_phys_0_eng_<n>_engtype_<kind>, the kind as Windows names
# it (`3d`, `copy`, `compute 0`, `high priority compute`, ... on this card).
_KIND = re.compile(r"pid_(\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+_eng_\d+_engtype_(.*)$", re.IGNORECASE)
COPY = "copy"


def engine_kinds(text: str, own: Set[int]) -> Optional[Dict[str, float]]:
    """{the engine's kind, lower-cased: the busiest percentage of the tree
    `own` on an engine of that kind} on the card; None when the card's
    memory was not in the reading. A kind the tree has no engine of reads
    0 when the card has one."""
    engine, memory = [], []
    for line in text.splitlines():
        path, sep, rest = line.strip().partition("|")
        if not sep:
            continue
        p = path.lower()
        if "utilization percentage" in p:
            engine.append(rest)
        elif "dedicated usage" in p:
            memory.append(rest)
    adapters, _ = parse_memory("\n".join(memory))
    card = card_adapter(adapters)
    if card is None:
        return None
    kinds: Dict[str, float] = {}
    for line in engine:
        name, sep, value = line.strip().rpartition("=")
        m = _KIND.search(name)
        if not sep or m is None or m.group(2).lower() != card.lower():
            continue
        try:
            pct = float(value)
        except ValueError:
            continue
        kind = m.group(3).strip().lower()
        mine = pct if int(m.group(1)) in own else 0.0
        kinds[kind] = max(kinds.get(kind, 0.0), mine)
    return kinds


class EngineSampler(threading.Thread):
    """Readings appended to `path` (one JSON row each) every `every_s`
    seconds at most until `stop`: t0, t1, the engines' kinds
    (`engine_kinds`) and card_sampler's figures; `error` when none came."""

    def __init__(self, path: Path, every_s: float = 2.0,
                 own: Callable[[], Set[int]] = lambda: tree_pids(os.getpid()),
                 read: Callable[[], Optional[str]] = counter_text):
        super().__init__(name="engine-sampler", daemon=True)
        self.path, self.every_s, self.own, self.read = Path(path), float(every_s), own, read
        self._halt = threading.Event()

    def stop(self) -> None:
        self._halt.set()

    def run(self) -> None:
        while not self._halt.is_set():
            t0 = time.time()
            text = self.read()
            own = self.own()
            row: Dict = {"t0": t0, "t1": time.time()}
            kinds = engine_kinds(text, own) if text else None
            figures = reading(text, own) if text else None
            if kinds is None or figures is None:
                row["error"] = "no reading of the card's counters"
            else:
                row.update(figures)
                row["engines"] = kinds
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            self._halt.wait(max(0.0, self.every_s - (time.time() - t0)))


def load(path: Path) -> List[Dict]:
    if not Path(path).is_file():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def window(rows: Iterable[Dict], start: float, end: float) -> Dict:
    """Over the readings whose middle lies in [start, end] (epoch
    seconds): their count, the busiest percentage of each kind, and the
    rise of the tree's main memory the card reads through (MB)."""
    good = [r for r in rows if "error" not in r and start <= (r["t0"] + r["t1"]) / 2.0 <= end]
    if not good:
        return {"readings": 0}
    kinds: Dict[str, float] = {}
    for r in good:
        for k, v in r["engines"].items():
            kinds[k] = max(kinds.get(k, 0.0), v)
    shared = [r["own_shared_mb"] for r in good]
    return {"readings": len(good), "engines_max": kinds, "own_shared_rise_mb": max(shared) - shared[0],
            "others_mb_max": max(r["others_mb"] for r in good)}
