"""The guard D2 and D4 wait on at the step-6,000 stop (prereg.md, "When,
and what is opened"). Standard library only.

It reads files' standing and times, and two files of the runner's:
runner.log, which the runner only appends to (scripts/local_machine.py,
`log`), read at every poll; and legs.json, which the runner replaces by a
rename at a match's end (scripts/teach_legs_local.py:532, :201-204), read
only once runner.log shows the runner ended after the step-6,000 match:
its next write needs a later match, which comes after a leg's line, and a
leg's line ENDs the guard first. On Windows a file another process holds
open cannot be replaced by a rename or removed; the runner and the tool
replace or remove LEG_OPEN, log.jsonl, state.pt, pi.pt and the averages'
files, and write STOP. Those are never opened here.

Three outcomes:
- GO: the runner has ended after the leg's match, and the run stands:
  runner.log holds the step-6,000 match's line
  (scripts/teach_legs_local.py:534, or its WARNING at :539), then the
  runner's "STOP found" at its next start of a part (:554), with no leg
  started between or after; matches/step_006000/ is a folder,
  legs/step_006000/pi.pt stands, STOP does; log.jsonl,
  state.pt and pi.pt were last written no later than the legs' copy; and
  legs.json's last line is the step-6,000 match's.
- END: the stop is over or was missed: a leg was started after the
  step-6,000 match's line, LEG_OPEN stands while matches/step_006000/
  does (a tool started after the leg's end), log.jsonl was written after
  the legs' copy, or the deadline has passed.
- WAIT otherwise. LEG_OPEN never gives WAIT: with the match folder it is
  END, and without it the guard waits for the folder first.
A reading that raises an OSError is a WAIT with the error as its reason
(wait_go), so the next poll reads again.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional

STEP = 6000
DEADLINE = datetime(2026, 12, 22, 12, 0)
POLL_S = 60
STOP_FOUND = "STOP found: not starting the next part"      # teach_legs_local.py:554
LEG_START = re.compile(r" leg to step \d+: ")              # gpu_tool's lines for a leg (:456)


def match_line(step: int) -> "re.Pattern[str]":
    """The match's own result line, never run_match's lines, which share
    the prefix "match at step N:" (local_machine.py's start, wait and cut
    lines): :534's "+x.x +- y.y Elo against the reference", or :539's
    WARNING for a match without all its games."""
    return re.compile(rf" (match at step {step}: [+-]\S+ \+- \S+ Elo against the reference"
                      rf"|WARNING: the match at step {step} ended rc=)")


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
        self._match = match_line(step)

    @staticmethod
    def _mtime(path: Path) -> Optional[float]:
        try:
            return path.stat().st_mtime
        except OSError:
            return None

    def runner_lines(self) -> List[str]:
        try:
            return (self.run / "runner.log").read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []

    def runner_state(self) -> str:
        """From runner.log: "none" (no step-6,000 match line yet), "later
        leg" (a leg started after the last such line), "running" (no
        "STOP found" after it yet) or "ended"."""
        lines = self.runner_lines()
        last = max((i for i, line in enumerate(lines) if self._match.search(line)), default=None)
        if last is None:
            return "none"
        after = lines[last + 1:]
        if any(LEG_START.search(line) for line in after):
            return "later leg"
        return "ended" if any(STOP_FOUND in line for line in after) else "running"

    def legs_last_step(self) -> Optional[int]:
        try:
            legs = json.loads((self.run / "legs.json").read_text(encoding="utf-8"))
            return int(legs[-1]["step"])
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            return None

    def read(self) -> Reading:
        if self.now() >= self.deadline:
            return Reading("END", f"the deadline {self.deadline:%Y-%m-%d %H:%M} has passed")
        leg_open = (self.run / "LEG_OPEN").exists()
        match = self.match_dir.is_dir()
        if leg_open and match:
            return Reading("END", "LEG_OPEN stands with the leg's match folder: a tool started after the leg's end")
        copy_t = self._mtime(self.leg_copy)
        log_t = self._mtime(self.run / "log.jsonl")
        if copy_t is not None and log_t is not None and log_t > copy_t:
            return Reading("END", "log.jsonl was written after the legs' copy: a later leg has started")
        runner = self.runner_state()
        if runner == "later leg":
            return Reading("END", f"runner.log shows a leg started after the step-{self.step} match's line")
        if not match:
            return Reading("WAIT", f"no {self.match_dir.name} match folder yet")
        if copy_t is None:
            return Reading("WAIT", "the legs' copy does not stand")
        if runner == "none":
            return Reading("WAIT", f"runner.log has no step-{self.step} match line yet")
        if runner == "running":
            return Reading("WAIT", "the runner has not ended after the match")
        if not (self.run / "STOP").exists():
            return Reading("WAIT", "no STOP stands")
        for name in ("log.jsonl", "state.pt", "pi.pt"):
            t = self._mtime(self.run / name)
            if t is None:
                return Reading("WAIT", f"{name} does not stand")
            if t > copy_t:
                return Reading("WAIT", f"{name} was written after the legs' copy")
        last = self.legs_last_step()
        if last != self.step:
            return Reading("WAIT", f"legs.json's last line is not the step-{self.step} match's ({last})")
        return Reading("GO", "the runner ended after the leg's match, and the run stands")

    def wait_go(self, say: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep,
                poll_s: float = POLL_S) -> Reading:
        """Read until GO or END; say each change of reason."""
        last = None
        while True:
            try:
                r = self.read()
            except OSError as e:                  # a file in use or a share error: read again at the next poll
                r = Reading("WAIT", f"the guard's reading failed: {e!r}")
            if r.why != last:
                say(f"{self.now():%H:%M:%S} {r.outcome}: {r.why}")
                last = r.why
            if r.outcome != "WAIT":
                return r
            sleep(poll_s)

    def mark(self, path: Path) -> Optional[tuple]:
        """A file's (size, time), read before and after its copy."""
        try:
            st = path.stat()
        except OSError:
            return None
        return st.st_size, st.st_mtime_ns
