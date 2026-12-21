"""The guard D2 and D4 wait on at the step-6,000 stop (prereg.md, "When,
and what is opened"). Standard library only.

It reads files' standing and times only: it never opens a file of the
run's. On Windows a file another process holds open cannot be replaced by
a rename or removed, and the runner and the tool replace or remove
LEG_OPEN, STOP, log.jsonl, state.pt and pi.pt.

Three outcomes:
- GO: the tool has ended at the leg's end and the run stands:
  matches/step_006000/ is a folder, legs/step_006000/pi.pt and
  ema/step_006000/pi_ema_0.99.pt stand, LEG_OPEN does not, STOP does, and
  log.jsonl, state.pt and pi.pt were last written no later than the legs'
  copy.
- END: the stop is over or was missed: LEG_OPEN stands while
  matches/step_006000/ does (a later leg has started), log.jsonl was
  written after the legs' copy, or the deadline has passed.
- WAIT otherwise.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

STEP = 6000
DEADLINE = datetime(2026, 12, 22, 12, 0)
POLL_S = 60


@dataclass
class Reading:
    outcome: str            # "GO", "WAIT" or "END"
    why: str


class Guard:
    def __init__(self, run: Path, step: int = STEP, deadline: datetime = DEADLINE,
                 now: Callable[[], datetime] = datetime.now) -> None:
        self.run, self.step, self.deadline, self.now = Path(run), step, deadline, now
        tag = f"step_{step:06d}"
        self.match_dir = self.run / "matches" / tag
        self.leg_copy = self.run / "legs" / tag / "pi.pt"
        self.ema_copy = self.run / "ema" / tag / "pi_ema_0.99.pt"

    @staticmethod
    def _mtime(path: Path) -> Optional[float]:
        try:
            return path.stat().st_mtime
        except OSError:
            return None

    def read(self) -> Reading:
        if self.now() >= self.deadline:
            return Reading("END", f"the deadline {self.deadline:%Y-%m-%d %H:%M} has passed")
        leg_open = (self.run / "LEG_OPEN").exists()
        match = self.match_dir.is_dir()
        if leg_open and match:
            return Reading("END", "LEG_OPEN stands with the leg's match folder: a later leg has started")
        copy_t = self._mtime(self.leg_copy)
        log_t = self._mtime(self.run / "log.jsonl")
        if copy_t is not None and log_t is not None and log_t > copy_t:
            return Reading("END", "log.jsonl was written after the legs' copy: a later leg has started")
        if not match:
            return Reading("WAIT", f"no {self.match_dir.name} match folder yet")
        if copy_t is None:
            return Reading("WAIT", "the legs' copy does not stand")
        if not self.ema_copy.is_file():
            return Reading("WAIT", "the average's kept copy does not stand")
        if leg_open:
            return Reading("WAIT", "LEG_OPEN stands")
        if not (self.run / "STOP").exists():
            return Reading("WAIT", "no STOP stands")
        for name in ("log.jsonl", "state.pt", "pi.pt"):
            t = self._mtime(self.run / name)
            if t is None:
                return Reading("WAIT", f"{name} does not stand")
            if t > copy_t:
                return Reading("WAIT", f"{name} was written after the legs' copy")
        return Reading("GO", "the tool ended at the leg's end and the run stands")

    def wait_go(self, say: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep,
                poll_s: float = POLL_S) -> Reading:
        """Read until GO or END; say each change of reason."""
        last = None
        while True:
            r = self.read()
            if r.why != last:
                say(f"{self.now():%H:%M:%S} {r.outcome}: {r.why}")
                last = r.why
            if r.outcome != "WAIT":
                return r
            sleep(poll_s)

    def state_mark(self) -> Optional[tuple]:
        """state.pt's (size, time), read before and after the copy."""
        try:
            st = (self.run / "state.pt").stat()
        except OSError:
            return None
        return st.st_size, st.st_mtime_ns
