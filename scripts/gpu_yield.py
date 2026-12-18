"""Yield the GPU to the machine's user (docs/local_machine_use_20261029.md,
option 3): watch the GPU use of every process outside a run's own tree and
say when the run should step aside and when it may come back.

Two readings, each from Windows' performance counters.

**Time.** `\\GPU Engine(*)\\Utilization Percentage` is each process's share
of each GPU engine's time, one instance per process and engine
(`pid_<pid>_luid_..._engtype_3D`, `..._Compute 1`, ...). A process's use
here is its busiest engine's percentage. Typing, browsing and the
compositor stay in single digits; a game or a 3D program takes most of an
engine.

Only the card's engines count. The card is the adapter that holds the
most dedicated memory: the display is on it, so the compositor's memory
always is (read on 2026-12-09: 3,703 MB on the RX 6600 and 0 MB on the
processor's integrated adapter, whose dedicated memory is 512 MB). A
program that Windows runs on the integrated adapter takes none of the
card's time, and a run does not step aside for it (user's word
2026-12-09: "Wesnoth does not need GPU; the iGPU is largely enough").
When no adapter's memory can be read, every adapter's engines count.

**Memory.** `\\GPU Adapter Memory(*)\\Dedicated Usage` is the memory held on
each adapter (`luid_<adapter>_phys_0`), and the same counter of
`\\GPU Process Memory(*)` what each process holds on each
(`pid_<pid>_luid_<adapter>_phys_0`). What the others hold on an adapter is
its total less the run's own processes' share, and the reading is the
largest over the adapters. The processes' own figures are not summed: they
count shared surfaces more than once and add up to more than the adapter
holds. A game left open holds its memory while it takes almost no time, and
a run that needs most of the card then spills out of it, so time alone does
not say that the card is free. The memory counters are read in this
process (scripts/windows_api.py, `gpu_memory`). The time is read through
PowerShell's Get-Counter, and with it the adapters' memory counter, which
tells the card (`gpu_use_by_pid`).

The policy:
- the GPU is the user's when some process outside the run uses at least
  `threshold` percent of an engine (0: time is not read), or when the
  others hold at least `memory_mb` MB (0: memory is not read);
- step aside when it has been theirs for `busy_samples` samples in a row;
- come back, or start, when it has not been theirs for `quiet_minutes`.

The caller stops its work when told to step aside: a match resumes,
losing only its games in flight.

A reason names the program where Windows gives its name: the process that
takes an engine's time, and the two that hold the most of the card's
memory. The names are for the machine's own logs, where they tell which
programs are worth moving to the integrated adapter. They stay out of the
repository's records.
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

_COUNTER = r"\GPU Engine(*)\Utilization Percentage"
_MEMORY_COUNTERS = (r"\GPU Adapter Memory(*)\Dedicated Usage", r"\GPU Process Memory(*)\Dedicated Usage")
_ENGINE = re.compile(r"pid_(\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+_eng_", re.IGNORECASE)
_ADAPTER = re.compile(r"^luid_(0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+$", re.IGNORECASE)
_PROCESS = re.compile(r"^pid_(\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+$", re.IGNORECASE)
_MB = 1024.0 * 1024.0

# One memory reading: ({adapter: MB held on it}, {(adapter, pid): MB the process holds on it}).
Memory = Tuple[Dict[str, float], Dict[Tuple[str, int], float]]


def _counter_lines(counters: Iterable[str], timeout_s: float) -> Optional[str]:
    """One sample of `counters` as `instance=value` lines, from
    Get-Counter, which collects twice a second apart: what a counter of a
    rate (an engine's time) needs. None off Windows or when they cannot be
    read (no GPU counters, a timeout)."""
    if sys.platform != "win32":
        return None
    paths = ", ".join(f"'{c}'" for c in counters)
    cmd = (f"(Get-Counter {paths} -ErrorAction Stop).CounterSamples | "
           f"ForEach-Object {{ $_.InstanceName + '=' + $_.CookedValue }}")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True,
                           text=True, timeout=timeout_s)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def parse_samples(text: str, adapter: Optional[str] = None) -> Dict[int, float]:
    """`instance=value` lines (one counter sample) as the busiest engine's
    percentage per process id: over the engines of `adapter`, or of every
    adapter when it is None. Lines of other counters are passed over."""
    adapter = adapter.lower() if adapter is not None else None
    use: Dict[int, float] = {}
    for line in text.splitlines():
        name, sep, value = line.strip().rpartition("=")
        m = _ENGINE.search(name)
        if not sep or m is None:
            continue
        if adapter is not None and m.group(2).lower() != adapter:
            continue
        try:
            pct = float(value)
        except ValueError:
            continue
        pid = int(m.group(1))
        use[pid] = max(use.get(pid, 0.0), pct)
    return use


def card_adapter(adapters: Dict[str, float]) -> Optional[str]:
    """The card among the adapters of a memory reading: the one that holds
    the most dedicated memory (module docstring). None when no adapter
    holds any, or none was read."""
    held = {adapter: mb for adapter, mb in adapters.items() if mb > 0}
    return max(held, key=held.get) if held else None


def gpu_use_by_pid(timeout_s: float = 60.0) -> Dict[int, float]:
    """One counter sample: each process's busiest engine on the card, in
    percent (every adapter's engines when the card cannot be told). {} off
    Windows or when the counters cannot be read (no GPU counters, a
    timeout): the caller then sees no use."""
    text = _counter_lines([_COUNTER, _MEMORY_COUNTERS[0]], timeout_s)
    if text is None:
        return {}
    return parse_samples(text, card_adapter(parse_memory(text)[0]))


def parse_memory(text: str) -> Memory:
    """`instance=bytes` lines of the two memory counters as one reading."""
    adapters: Dict[str, float] = {}
    processes: Dict[Tuple[str, int], float] = {}
    for line in text.splitlines():
        name, sep, value = line.strip().rpartition("=")
        if not sep:
            continue
        try:
            mb = float(value) / _MB
        except ValueError:
            continue
        m = _PROCESS.match(name)
        if m is not None:
            key = (m.group(2).lower(), int(m.group(1)))
            processes[key] = processes.get(key, 0.0) + mb
            continue
        m = _ADAPTER.match(name)
        if m is not None:
            adapters[m.group(1).lower()] = adapters.get(m.group(1).lower(), 0.0) + mb
    return adapters, processes


def gpu_memory(timeout_s: float = 60.0) -> Memory:
    """One reading of the memory counters, made in this process
    (scripts/windows_api.py: they are amounts, read from one collection,
    where Get-Counter took 1.2 s); ({}, {}) off Windows or when they
    cannot be read: the caller then sees no memory held. Once two
    readings have hung and neither has ended, every later one in the
    process is refused at once and reads so, with no line of its own
    (windows_api's STUCK_CALLS): a runner's yield check then goes by the
    engines' time alone, where it reads it (`threshold`), which
    Get-Counter reads in a process of its own."""
    from scripts.windows_api import counter_lines
    text = counter_lines(_MEMORY_COUNTERS, timeout_s)
    return parse_memory(text) if text is not None else ({}, {})


def _others_by_adapter(memory: Memory, own: Set[int]) -> Dict[str, float]:
    """The MB that processes outside `own` hold on each adapter: its total
    less what `own` holds on it."""
    adapters, processes = memory
    mine: Dict[str, float] = {}
    for (adapter, pid), mb in processes.items():
        if pid in own:
            mine[adapter] = mine.get(adapter, 0.0) + mb
    return {adapter: total - mine.get(adapter, 0.0) for adapter, total in adapters.items()}


def others_memory_mb(memory: Memory, own: Iterable[int]) -> float:
    """The MB that processes outside `own` hold on the adapter where they
    hold the most."""
    return max(_others_by_adapter(memory, set(own)).values(), default=0.0)


def largest_others(memory: Memory, own: Iterable[int], count: int = 2) -> List[Tuple[int, float]]:
    """The `count` processes outside `own` that hold the most on the adapter
    where the others hold the most, largest first: (process id, MB).
    Windows counts a shared surface for each process that maps it, so the
    figures say who holds the memory and do not add up to
    `others_memory_mb`."""
    own = set(own)
    others = _others_by_adapter(memory, own)
    if not others:
        return []
    adapter = max(others, key=others.get)
    held = sorted(((mb, pid) for (a, pid), mb in memory[1].items() if a == adapter and pid not in own), reverse=True)
    return [(pid, mb) for mb, pid in held[:count]]


def process_name(pid: int) -> Optional[str]:
    """The file name of a process's program; None when the process is gone
    or may not be asked."""
    import psutil
    try:
        return psutil.Process(pid).name() or None
    except (psutil.Error, OSError):
        return None


def tree_pids(root: int) -> Set[int]:
    """`root` and every live descendant."""
    import psutil
    try:
        p = psutil.Process(root)
        return {root} | {c.pid for c in p.children(recursive=True)}
    except psutil.NoSuchProcess:
        return {root}


def busiest_other(use: Dict[int, float], own: Iterable[int]) -> Tuple[Optional[int], float]:
    """The process outside `own` with the most GPU use, and that use (None,
    0.0 when there is none)."""
    own = set(own)
    others = [(pct, pid) for pid, pct in use.items() if pid not in own]
    if not others:
        return None, 0.0
    pct, pid = max(others)
    return pid, pct


class GpuYield:
    """The policy over successive samples (module docstring)."""

    def __init__(self, threshold: float = 15.0, busy_samples: int = 2, quiet_minutes: float = 10.0,
                 sample: Callable[[], Dict[int, float]] = gpu_use_by_pid, memory_mb: float = 0.0,
                 memory_sample: Callable[[], Memory] = gpu_memory,
                 name: Callable[[int], Optional[str]] = process_name):
        self.threshold = float(threshold)
        self.memory_mb = float(memory_mb)
        self.busy_samples = int(busy_samples)
        self.quiet_s = 60.0 * float(quiet_minutes)
        self._sample = sample
        self._memory_sample = memory_sample
        self._name = name
        self._busy_run = 0

    @classmethod
    def from_args(cls, args) -> Optional["GpuYield"]:
        """The policy a runner's --yield-gpu, --yield-gpu-mb and
        --yield-quiet-min ask for; None when neither reading is asked."""
        pct = float(getattr(args, "yield_gpu", 0.0) or 0.0)
        mb = float(getattr(args, "yield_gpu_mb", 0.0) or 0.0)
        if pct <= 0 and mb <= 0:
            return None
        return cls(threshold=pct, memory_mb=mb, quiet_minutes=float(getattr(args, "yield_quiet_min", 10.0)))

    def _who(self, pid: int) -> str:
        name = self._name(pid)
        return f"{name} (pid {pid})" if name else f"pid {pid}"

    def busy_now(self, own: Iterable[int]) -> Optional[str]:
        """Takes one sample. Why the GPU is the user's now (a process and
        its use, or the memory the others hold and who holds the most of
        it), or None."""
        own = set(own)
        if self.threshold > 0:
            pid, pct = busiest_other(self._sample(), own)
            if pid is not None and pct >= self.threshold:
                return f"{self._who(pid)} at {pct:.0f}% of a GPU engine"
        if self.memory_mb > 0:
            reading = self._memory_sample()
            held = others_memory_mb(reading, own)
            if held >= self.memory_mb:
                most = ", ".join(f"{self._who(pid)} {mb:,.0f} MB" for pid, mb in largest_others(reading, own))
                return f"other programs hold {held:,.0f} MB of the card's memory" + (f" (the most: {most})" if most else "")
        return None

    def step_aside(self, own: Iterable[int]) -> Optional[str]:
        """Takes one sample. Returns why the run should step aside now, or
        None."""
        why = self.busy_now(own)
        if why is None:
            self._busy_run = 0
            return None
        self._busy_run += 1
        if self._busy_run < self.busy_samples:
            return None
        self._busy_run = 0
        return why

    def wait_until_quiet(self, own: Callable[[], Iterable[int]], every_s: float = 30.0,
                         log: Callable[[str], None] = print, clock=time.monotonic, sleep=time.sleep,
                         stop: Optional[Callable[[], Optional[str]]] = None) -> Optional[str]:
        """Returns None once the GPU has not been the user's for
        quiet_minutes. `stop` is asked at each sample: a reason it gives
        ends the wait and is returned."""
        quiet_since = clock()
        was_quiet = False                    # a wait begins on a busy reading, which its caller has logged
        while clock() - quiet_since < self.quiet_s:
            sleep(every_s)
            why = stop() if stop is not None else None
            if why:
                return why
            busy = self.busy_now(own())
            if busy:
                if was_quiet:                # once for each time the GPU is taken again, not at every sample
                    log(f"the GPU is in use again ({busy}): waiting")
                quiet_since = clock()
            was_quiet = not busy
        return None
