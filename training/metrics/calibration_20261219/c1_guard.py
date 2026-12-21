"""The guard every unit of the calibration reading's work waits on: the
players' KL folder's guard (k1_guard.py) with the run's step window, each
teaching process's first 100 counting steps, the averages' probe steps and
departure 15's averages added (prereg.md, "Changes before any reading", and
"Change of 2026-12-20: the window after departure 15's stop at 5,200").

The window is the run's steps during whose taking the reading may work:
FIRST_STEP to LAST_STEP, 5,301 to 5,580. A step is being taken while the
step before it is the last one log.jsonl holds, so the guard reads GO only
while the last logged step is 5,300 to 5,579. The run session set it on
2026-12-20 at about 01:40: departure 15 did not move at step 5,000, its stop
is at step 5,200, and no CPU job but short ones runs from step 5,001 to
step 5,300 (its speed line's windows 5,001 to 5,200 before and 5,201 to
5,300 after).

Three outcomes, asked before each checkpoint, replay and group and at every
time step of a group (the places k1_pair.py and k1_read.py ask theirs):

- END, when log.jsonl's last step is LAST_STEP (5,580) or later: step
  5,581 is being taken. The reading ends at once and does not wait. END is
  read first, so it holds whatever else stands, but only from a step read
  while the log was safe to open (below): a guard that never read the log
  cannot END.
- WAIT, the caller sleeps 60 s, logs it, and asks again, when:
  - a STOP file stands in the run's folder;
  - LEG_OPEN does not stand. The runner writes it when the teaching tool
    starts with its launches unwaited (`scripts/teach_legs_local.py:315-320`)
    and removes it at the tool's end (`:371`);
  - LAUNCH_WAIT stands: the tool then runs serialized, and its steps do not
    count;
  - pause F's folder stands without ENDED (as k1_guard.py);
  - probe_ema.jsonl does not stand in the run's folder: departure 15's
    averages have not been probed in this run. They are first probed at
    the first multiple of 200 that departure 15's process reaches: at its
    start, before any step, when it starts at one (the stop at 5,200), and
    the tool writes nothing to that file before (`Teaching._trim` writes no
    missing file, `tools/pg_teach.py:383-405` at 94794db3, departure 15's
    pin; `tools/pg_ema.py:292`). If the stop at 5,200 is missed again, the
    guard waits until the averages run, and then for that process's first
    100 counting steps. Only the file's standing is read, never the file:
    the tool may write it again by a rename at a start that takes steps
    again (`:360`);
  - the teaching process LEG_OPEN marks has not yet written log.jsonl:
    log.jsonl's file time is not later than LEG_OPEN's ("Safe reads");
  - log.jsonl holds no step;
  - the last logged step is before FIRST_STEP - 1;
  - the last logged step is a multiple of QUIET_EVERY (200), or one less.
    The averages' probe of a multiple of 200 runs before the next step is
    taken (`tools/pg_teach.py:641-643`, `tools/pg_ema.py:292`), and
    departure 15's line (a) reads its time. The step before it is kept
    clear too (change of 2026-12-20, item 6), so that a unit started
    between two of the guard's checks (D1's pair, the summary) ends before
    the probe: a step takes 75 to 150 s;
  - the teaching process LEG_OPEN marks holds fewer than PROCESS_STEPS
    (100) counting steps. Its counting steps are the log.jsonl rows whose
    "time" is at or after LEG_OPEN's and whose "layers_together" is true.
    Every process's first 100 counting steps can be a deciding window:
    departure 15's (h) window after (5,201 to 5,300), and the
    copies-in-queue mode's draft window before ("the first 100 counting steps of the latest process ...
    that holds 100 counting steps", `wt/audit_20261218/mode_departure_draft.md`, "The window before").
- GO otherwise.

Safe reads. On Windows a file another process holds open cannot be
replaced by a rename or removed. The runner renames LEG_OPEN into place and
removes it. The teaching tool, at its start, may write log.jsonl again by a
rename (`Teaching._trim`, `tools/pg_teach.py:383-405`).
- So the guard never opens LEG_OPEN. The runner writes it as a temporary
  file renamed into place, so its file time is the tool's start, as its
  first line says (`scripts/teach_legs_local.py:316-320`).
- It opens log.jsonl only while LEG_OPEN stands and log.jsonl's file time is
  later than LEG_OPEN's. The tool has then written the file again or logged
  a row, and its start no longer renames it. A tool that runs without
  LEG_OPEN (LAUNCH_WAIT standing) is never read.

`state(end=False)` leaves END out, and WAITs instead while the last logged
step is LAST_STEP to HOLD_TO (5,580 to 5,600): the 20 steps before the
copies-in-queue mode's draft stop, at 5,600 since the run session's note of
2026-12-20 (no earlier than step 5,600; `mode_departure_draft.md`), stay clear of every job of this folder's. The summary (c1_sum.py) uses it,
so it runs inside the window, or once a later process holds its own first
100 counting steps, never in one of them.

Read only: nothing here writes, and nothing here imports torch, so the
guard is tested on stand-in folders by plain Python (c1_guardtest.py).
Run as a script (c1_state.cmd), it prints the guard's reading of the real
run once and exits.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

GO, WAIT, END = "go", "wait", "end"
# The window: the run's steps during whose taking the reading may work (prereg.md, "Changes before any
# reading", change 2).
# Moved on 2026-12-20 from (5,101, 5,380) to (5,301, 5,580) (prereg.md, change of 2026-12-20).
FIRST_STEP, LAST_STEP = 5301, 5580
# The last step logged before the mode's draft stop: the summary waits from LAST_STEP to it.
HOLD_TO = 5600
# A teaching process's first counting steps, a deciding window of the run's (the module docstring).
PROCESS_STEPS = 100
# The averages' probe runs after every 200th step's row (departure 15's `--ema-probe-every`, 200): the guard
# waits while that step, or the one before it, is the last logged.
QUIET_EVERY = 200
WAIT_S = 60.0
# log.jsonl is read from its end. A step's row is about 1.5 KB, so 64 KiB holds about forty rows;
# a tail that does not reach far enough is read again twice as long.
TAIL_BYTES = 1 << 16
# The step and the count are read again at most this often (a step takes 75 to 150 s), so
# the per-time-step checks do not each read the log.
STEP_CACHE_S = 10.0
LOG, LEG_OPEN, LAUNCH_WAIT, STOP, ENDED = "log.jsonl", "LEG_OPEN", "LAUNCH_WAIT", "STOP", "ENDED"
# The averages' probe rows (tools/pg_ema.py:92, ROWS): standing once departure 15's averages have been probed.
AVERAGES = "probe_ema.jsonl"

log = logging.getLogger("c1_guard")


class WindowOver(RuntimeError):
    """The run is past the window's last step: the reading ends. Not an
    `Interrupted` (k1_guard.py), so k1_pair's `run_pass` does not catch it
    and read the group again: it leaves the pass."""


def stamp(t: float) -> str:
    """A file time as log.jsonl's rows write their "time" (local, to the second)."""
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


def _rows_from_end(path: Path, tail: int) -> Optional[Tuple[List[dict], bool]]:
    """log.jsonl's whole rows that hold a step, last first, from a tail of
    `tail` bytes, and whether the tail reached the file's start; None when
    the file cannot be read. A row being written (not yet a whole line of
    JSON) is passed over, and so is a row with no "step"."""
    try:
        size = path.stat().st_size
    except OSError:
        return None
    start = max(0, size - tail)
    try:
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read(size - start)
    except OSError:
        return None
    lines = data.split(b"\n")
    if start > 0:
        lines = lines[1:]               # the first line may be cut at its start
    rows = []
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue                    # a row being written, or cut
        if isinstance(row, dict) and isinstance(row.get("step"), int):
            rows.append(row)
    return rows, start == 0


def last_step(path: Path, tail: int = TAIL_BYTES) -> Optional[int]:
    """The "step" of log.jsonl's last row that has one; None when the file
    is missing or holds none."""
    while True:
        got = _rows_from_end(path, tail)
        if got is None:
            return None
        rows, whole = got
        if rows:
            return int(rows[0]["step"])
        if whole:
            return None
        tail *= 2


def process_rows(path: Path, since: str, need: int, tail: int = TAIL_BYTES) -> int:
    """How many rows of the process begun at `since` count (their "time" at
    or after `since`, "layers_together" true), up to `need`. log.jsonl is
    read from its end back to the first older row; a row with no "time" is
    read as older. 0 when the file cannot be read."""
    while True:
        got = _rows_from_end(path, tail)
        if got is None:
            return 0
        rows, whole = got
        n, older = 0, False
        for row in rows:
            when = row.get("time")
            if not isinstance(when, str) or when < since:
                older = True
                break
            if row.get("layers_together") is True:
                n += 1
                if n >= need:
                    return n
        if older or whole:
            return n
        tail *= 2


class Guard:
    """The window's guard over the run's folder `run` (LEG_OPEN, STOP,
    LAUNCH_WAIT, log.jsonl) and pause F's folder `pause` (None: not read)."""

    def __init__(self, run: Path, pause: Optional[Path] = None, first: int = FIRST_STEP,
                 last: int = LAST_STEP, wait_s: float = WAIT_S,
                 sleep: Callable[[float], None] = time.sleep, step_cache_s: float = STEP_CACHE_S,
                 clock: Callable[[], float] = time.monotonic, need: int = PROCESS_STEPS,
                 quiet_every: int = QUIET_EVERY, hold_to: int = HOLD_TO):
        self.run, self.pause = Path(run), (Path(pause) if pause is not None else None)
        self.first, self.last, self.hold_to = int(first), int(last), int(hold_to)
        self.wait_s, self.sleep, self.clock = float(wait_s), sleep, clock
        self.step_cache_s = float(step_cache_s)
        self.need, self.quiet_every = int(need), int(quiet_every)
        self._step: Optional[int] = None
        self._step_read_at: Optional[float] = None
        # (LEG_OPEN's file time, its process's counting rows, when they were counted)
        self._count: Tuple[Optional[float], int, Optional[float]] = (None, 0, None)
        self.last_reading: Tuple[str, str] = (WAIT, "not read yet")

    def _mtime(self, name: str) -> Optional[float]:
        try:
            return (self.run / name).stat().st_mtime
        except OSError:
            return None

    def _safe(self, leg: Optional[float]) -> bool:
        """log.jsonl may be opened: LEG_OPEN stands, and the process it
        marks has written log.jsonl since it began ("Safe reads")."""
        written = self._mtime(LOG)
        return leg is not None and written is not None and written > leg

    def _refresh(self, safe: bool) -> Optional[int]:
        now = self.clock()
        if safe and (self._step_read_at is None or now - self._step_read_at >= self.step_cache_s):
            self._step = last_step(self.run / LOG)
            self._step_read_at = now
        return self._step

    def step(self) -> Optional[int]:
        """log.jsonl's last step as last read. It is read again once
        `step_cache_s` has passed, and only while the file is safe to open."""
        return self._refresh(self._safe(self._mtime(LEG_OPEN)))

    def counted(self, leg: float) -> int:
        """The counting rows of the process LEG_OPEN marks, up to `need`.
        Read again at most every `step_cache_s` until `need` is reached, and
        not again for that process after. Asked only while the log is safe."""
        key, n, at = self._count
        now = self.clock()
        if key == leg and (n >= self.need or (at is not None and now - at < self.step_cache_s)):
            return n
        n = process_rows(self.run / LOG, stamp(leg), self.need)
        self._count = (leg, n, now)
        return n

    def state(self, end: bool = True) -> Tuple[str, str]:
        """(GO, WAIT or END; why). With `end=False` it never reads END."""
        leg = self._mtime(LEG_OPEN)
        safe = self._safe(leg)
        step = self._refresh(safe)
        if end and step is not None and step >= self.last:
            out = (END, f"the run's step {step} is logged: its step {step + 1} is past the window's last step "
                        f"{self.last}")
        elif (self.run / STOP).exists():
            out = (WAIT, f"a STOP file stands in {self.run}")
        elif leg is None:
            out = (WAIT, f"no LEG_OPEN in {self.run}")
        elif (self.run / LAUNCH_WAIT).exists():
            out = (WAIT, f"LAUNCH_WAIT stands in {self.run}: the steps taken do not count")
        elif self.pause is not None and self.pause.exists() and not (self.pause / ENDED).exists():
            out = (WAIT, f"{self.pause} exists without ENDED")
        elif not (self.run / AVERAGES).exists():
            out = (WAIT, f"no {AVERAGES} in {self.run}: departure 15's averages have not been probed")
        elif not safe:
            out = (WAIT, f"the teaching process begun at {stamp(leg)} has not yet written {LOG}: its start may "
                         f"still write the file again")
        elif step is None:
            out = (WAIT, f"no step in {self.run / LOG}")
        elif step < self.first - 1:
            out = (WAIT, f"the run's step {step} is logged: its step {step + 1} is before the window's first step "
                         f"{self.first}")
        elif not end and self.last <= step <= self.hold_to:
            out = (WAIT, f"the run's step {step} is logged: steps {self.last + 1} to {self.hold_to} and the stop after "
                         f"step {self.hold_to} are kept clear")
        elif self.quiet_every and step % self.quiet_every in (0, self.quiet_every - 1):
            probe = step if step % self.quiet_every == 0 else step + 1
            out = (WAIT, f"the run's step {step} is logged: the averages' probe of step {probe} runs before step "
                         f"{probe + 1}")
        else:
            n = self.counted(leg)
            if n < self.need:
                out = (WAIT, f"the teaching process begun at {stamp(leg)} holds {n} of its first {self.need} "
                             f"counting steps")
            else:
                out = (GO, f"the run's step {step} is logged; its process holds its first {self.need} counting "
                           f"steps")
        self.last_reading = out
        return out

    def blocked(self) -> Optional[str]:
        """k1_read's per-time-step check (`ReadPass._step`): None to go on,
        why to drop the group and wait; END raises WindowOver."""
        what, why = self.state()
        if what == END:
            raise WindowOver(why)
        return None if what == GO else why

    def wait_clear(self, what: str) -> float:
        """k1_pair's check before a checkpoint, a replay and a group: blocks
        while the guard reads WAIT, sleeping `wait_s` and logging each wait;
        the seconds waited. END raises WindowOver at once."""
        waited = 0.0
        while True:
            state, why = self.state()
            if state == END:
                raise WindowOver(why)
            if state == GO:
                if waited:
                    log.info("guard clear after %.0f s; going on with %s", waited, what)
                return waited
            log.info("guard: waiting before %s: %s (sleep %.0f s)", what, why, self.wait_s)
            self.sleep(self.wait_s)
            waited += self.wait_s


def from_runs() -> Guard:
    """The guard over the real run, from K1_RUNS (k1_paths.py, which must
    be on sys.path: c1_paths.k1_folder)."""
    from k1_paths import runs
    where = runs()
    return Guard(where.run, where.pause)


def main() -> int:
    """The guard's reading of the real run, once (c1_state.cmd)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from c1_paths import k1_folder
    k1_folder()
    g = from_runs()
    what, why = g.state()
    summary, why_summary = g.state(end=False)
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} reading: {what} ({why}); summary: {summary}"
          + ("" if summary == what else f" ({why_summary})") + f"; the run's last logged step {g.step()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
