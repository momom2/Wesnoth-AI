"""A run's serialized tool with its launches not waited for, until
something goes wrong. The teaching's legs (scripts/teach_legs_local.py)
and the simple loop's pass (scripts/simple_loop_local.py) share it.
Torch-free.

**The wait for the card.** The pg tools' kernels run serialized: each
launch waits for the card (scripts/local_machine.py, SERIALIZE_ENV). Under
--wait-copies-only the card is waited for at each copy between the host
and the card and not at each launch, under --copies-in-queue at neither,
until the tool ends in a way that is not one of its ordinary ends. That
writes the file LAUNCH_WAIT in the run's folder, and while it stands the
tool runs serialized, in this part of the run and in every later one; no
runner removes it.
- The ordinary ends: the statuses its runner names, read by that runner
  with no display-driver reset logged while the tool ran; and its stop by
  the runner, for the user's programs, while it was at work. A STOP file
  stops no running tool from here: the teaching's tool reads it itself
  between steps, and the loop's pass runs to its end.
- Every other end writes the file: another status; an error or an
  interruption of the runner's; a display-driver reset while the tool
  ran, whatever its status, or a reset count that could not be read; no
  progress for the stall's minutes of the tool's running, or a stop after
  half that long without any.
- So does an end no runner saw: it was killed, or the machine went down
  or was restarted, for whatever reason. The file LEG_OPEN stands in the
  run's folder while a tool runs with its launches not waiting, and a
  start that finds it writes LAUNCH_WAIT. A run is stopped with a STOP
  file.
- So does a display-driver reset while another of the run's tools has the
  card (its runner calls `LaunchWaits.put_back`).

**The driver the copies-in-queue mode runs on.** The mode's order test
read PASS on one driver: --order-test names its folder, whose verdict.json
(written at the test's end) holds the verdict, the end and the driver read
before its first program and after its last. The chain names the copy
tracked in its own checkout, so the verdict the mode runs on is the one at
the run's pin. A driver installed while no tool runs (while the user's
programs hold the card, at a stop, across a restart of the machine) ends
no tool, so under --copies-in-queue each start of the tool first reads the
driver from Windows' registry and the starts of the display driver logged
since the anchor: the order test's driver, since the later of its end and
the runner's last clean reading (mode_driver.json in the run's folder;
scripts/mode_driver.py).
- Another driver than the anchor's, or a start logged since it, writes
  LAUNCH_WAIT naming the order test owed (or adds that line to the file
  when it stands without it), and the start runs serialized. Such a
  reading writes nothing else: the anchor stays the order test's driver
  and its time, so every later start is refused the same way, LAUNCH_WAIT
  removed or not, until --order-test names a verdict.json that reads PASS
  on the driver then installed and that ended after the last start of the
  display driver logged (for the chain: a fresh order test, tracked at a
  new pin). This holds for the same driver installed again too: the
  verdict the chain names read PASS on it, but ended before the start.
  LAUNCH_WAIT's line says so (scripts/mode_driver.py, AGAIN).
- Only a clean reading (the anchor's driver, no start since) is written to
  mode_driver.json, and never when LAUNCH_WAIT is owed: a runner that dies
  between a refused reading and LAUNCH_WAIT leaves the anchor as it was,
  and the next start refuses again. A clean reading while LAUNCH_WAIT
  stands for another cause is written all the same, which is harmless: it
  names the order test's driver.
- An order test that does not read PASS on one driver writes LAUNCH_WAIT.
- A reading that gives no answer runs that start serialized, with no
  LAUNCH_WAIT and the anchor where it was: the next start reads again.
- A reading that fails with an error (mode_driver.json that cannot be
  written, LAUNCH_WAIT that cannot be written, anything unforeseen) runs
  that start serialized with a warning in warnings.log and runner.log,
  writes no LAUNCH_WAIT of its own, and the run goes on.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from scripts.local_machine import (
    COPIES_IN_QUEUE, UNWAITED_LAUNCHES, WAIT_COPIES_ONLY, DriverRideout, ToolStopped, log, reset_reason,
)
from scripts.mode_driver import ModeDriver

LAUNCH_WAIT = "LAUNCH_WAIT"       # a file in the run's folder: the tool runs serialized while it stands
LEG_OPEN = "LEG_OPEN"             # a file there while a tool's launches do not wait: when it began, and its name
EXIT_HALTED = 5                   # a guarded tool's status when this module ended it (`GuardedTool.halt`)
# A tool stopped for the user's programs after this share of its stall's
# minutes without progress is not taken for one that was at work: 30 min at
# the runners' 60, twice the longest gap between two steps of the
# teaching's first 2,393 (15 min).
SUSPECT_SHARE = 0.5
# The order test owed on a new driver, by the option.
ORDER_TEST = {WAIT_COPIES_ONLY: "training/metrics/wait_cause_20261216/run_copy_tests.ps1",
              COPIES_IN_QUEUE: "training/metrics/no_drain_20261219/run_order_tests.py"}


class LaunchWaits:
    """The waits of the run in `out` under `flag` (one of
    UNWAITED_LAUNCHES, or None: its tool runs serialized) and their files
    (module docstring). `part` is what the runner calls one run of the
    tool ("leg", "pass"); `mode_driver` reads the driver before each start
    under --copies-in-queue (None: it is not read)."""

    def __init__(self, out: Path, flag: Optional[str], part: str, mode_driver: Optional[ModeDriver] = None):
        self.out, self.flag, self.part, self.mode_driver = Path(out), flag, part, mode_driver
        self.owed = f"the order test is owed on this driver ({ORDER_TEST[flag or WAIT_COPIES_ONLY]})"

    def options(self) -> List[str]:
        """What the tool's command carries for them. `GuardedTool` takes it
        out again while LAUNCH_WAIT stands, at each start of the tool."""
        return [self.flag] if self.flag else []

    def put_back(self, why: str, whatever_the_option: bool = False) -> None:
        """Under either option, put the wait at each launch back for good:
        LAUNCH_WAIT stands until it is removed by hand. `whatever_the_option`:
        also on a start without one, for a tool that ran under one."""
        if (self.flag or whatever_the_option) and not (self.out / LAUNCH_WAIT).exists():
            (self.out / LAUNCH_WAIT).write_text(why + "\n", encoding="utf-8")
            log(self.out, f"{LAUNCH_WAIT} written ({why}): every {self.part} runs serialized from here")

    def close_open(self) -> None:
        """At a runner's start: a tool whose launches did not wait and whose
        end no runner read (LEG_OPEN stands: the runner was killed, or the
        machine went down or was restarted). The wait at each launch comes
        back, whatever ended it and with or without the option on this
        start. Nothing tells such an end from the card's fault, so none is
        taken for an ordinary one."""
        path = self.out / LEG_OPEN
        if not path.is_file():
            return
        lines = path.read_text(encoding="utf-8").splitlines()
        what = f"{lines[1]}, begun {lines[0]}" if len(lines) > 1 else f"a {self.part}"
        why = f"no runner saw the end of the tool whose launches did not wait ({what})"
        self.put_back(why, whatever_the_option=True)
        log(self.out, why, name="warnings.log")
        path.unlink()

    def refused(self) -> Optional[str]:
        """Before a start of the tool under --copies-in-queue: why this
        start does not run in the mode, or None (module docstring, "The
        driver the copies-in-queue mode runs on";
        scripts/mode_driver.py, ModeDriver.before_start, which raises no
        Exception: any error of the reading refuses the start with a
        warning)."""
        if self.mode_driver is None:
            return None
        return self.mode_driver.before_start(self.owed, self.out / LAUNCH_WAIT,
                                             lambda why: self.put_back(why, whatever_the_option=True))


class GuardedTool:
    """run_match's `runner` for the one tool of a run that may go with its
    launches not waited for: `runner` (run_tool, or a stand-in) under
    `waits`, with run_tool's arguments and status.
    - A display reset while the tool ran, or no progress for `stall_min`
      minutes of its running, ends it here with EXIT_HALTED, and `halt`
      says why. `progress()` gives a value that changes with each `unit`
      of its work (`did`: what the tool does with one, for the reason's
      words). A reset ends it so also when the tool ended well or was
      stopped for the user's programs, so that it is not run again as it
      was.
    - Under a flag of UNWAITED_LAUNCHES in its command the tool's launches
      do not wait, unless LAUNCH_WAIT stands, or under --copies-in-queue
      the reading of the driver (`LaunchWaits.refused`, which raises
      nothing) refuses this start: the flag is taken out of the command
      then. Any end that this method has not read as an ordinary one (a
      status in `ordinary`, a stop while the tool was at work) writes
      LAUNCH_WAIT. LEG_OPEN stands while the launches do not wait, and is
      removed once the end has been read.
    - A failed end at a start of the display driver, with no reset and no
      stall, is the driver's, and `driver_end` says how: its runner has
      the part run again. It is still not an ordinary end, so it writes
      LAUNCH_WAIT when the launches did not wait. The starts are counted
      from when this was made, just before the runner's wait for the card:
      one logged during that wait may be why the tool failed. The tool's
      own stops (`own_stops`) stand whatever the driver did, and without a
      `driver` no start is asked for.
    `resets` counts the display resets after a tool whose launches waited,
    and `sure_resets` after one whose did not, `settle_s` seconds after its
    end: a reset is logged once the card has not answered for 2 s, so one
    that the tool's last launch caused is in the log by then."""

    def __init__(self, waits: LaunchWaits, runner: Callable[..., int], resets: Callable[[float], int],
                 sure_resets: Callable[[float], int], *, progress: Callable[[], object], unit: str, did: str,
                 stall_min: float, ordinary: Sequence[int], own_stops: Sequence[int] = (),
                 driver: Optional[DriverRideout] = None, settle_s: float = 5.0):
        self.waits, self.runner, self.resets, self.sure_resets = waits, runner, resets, sure_resets
        self.progress, self.unit, self.did, self.stall_min = progress, unit, did, stall_min
        self.ordinary, self.own_stops, self.driver, self.settle_s = ordinary, own_stops, driver, settle_s
        self.made = time.time()
        self.halt: Optional[str] = None            # why this ended the tool (a display reset, a stall)
        self.driver_end: Optional[str] = None      # the tool failed at a start of the display driver: how

    def __call__(self, out: Path, name: str, cmd: List[str], log_name: str, timeout_min: float, python: str,
                 **kw) -> int:
        run = self.waits.out
        own = cmd[:cmd.index("--")] if "--" in cmd else cmd
        refused = self.waits.refused() if COPIES_IN_QUEUE in own else None
        if refused or (run / LAUNCH_WAIT).exists():
            own, rest = [c for c in own if c not in UNWAITED_LAUNCHES], cmd[len(own):]
            cmd = own + rest
        unwaited = any(c in UNWAITED_LAUNCHES for c in own)
        t0 = time.time()
        if unwaited:
            tmp = run / (LEG_OPEN + ".tmp")
            tmp.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0))}\n{name}\n", encoding="utf-8")
            os.replace(tmp, run / LEG_OPEN)
        asked, poll_s = kw.get("poll"), kw.get("poll_s", 60.0)
        # The stall is counted in polls, each poll_s of the tool's running or more, and not on the clock:
        # a machine put to sleep for the night has made no progress and has not stalled.
        last, quiet, stalled = [self.progress()], [0], []

        def poll() -> Optional[str]:
            now = self.progress()
            last[0], quiet[0] = now, 0 if now != last[0] else quiet[0] + 1
            if quiet[0] * poll_s >= self.stall_min * 60:
                stalled.append(f"the {name} {self.did} no {self.unit} for {self.stall_min:.0f} min of the tool's "
                               f"running")
                return stalled[0]
            return asked() if asked is not None else None
        # `bad`: why this end is not an ordinary one. It stays set until the end has been read as one.
        rc, stopped, bad = None, None, f"the {name} ended in a way this runner did not read"
        try:
            try:
                rc = self.runner(out, name, cmd, log_name, timeout_min, python, **{**kw, "poll": poll})
            except ToolStopped as e:
                stopped = e
            if unwaited:
                time.sleep(self.settle_s)
            n = (self.sure_resets if unwaited else self.resets)(t0)
            idle_min = quiet[0] * poll_s / 60
            if n:
                bad = reset_reason(n, f"the {name}")
            elif stalled:
                bad = stalled[0]
            elif stopped is not None and idle_min >= SUSPECT_SHARE * self.stall_min:
                bad = (f"the {name} was stopped ({stopped}) after {idle_min:.0f} min of its running without a "
                       f"{self.unit}")
            elif stopped is None and rc not in self.ordinary:
                # The tool's own stops stand; any other failure may be the driver's.
                started = (self.driver.started(self.made)
                           if self.driver is not None and rc not in self.own_stops else 0)
                if started > 0:
                    self.driver_end = (f"the {name} ended rc={rc} as Windows configured or started the display "
                                       f"driver ({started} such event(s))")
                    bad = f"{self.driver_end}: {self.waits.owed}"
                else:
                    bad = f"the {name} ended rc={rc} while its launches did not wait"
            else:
                bad = None
            if n or stalled:
                self.halt = bad
        except BaseException as e:
            bad = (f"the {name} ended with an error of the runner's ({type(e).__name__}: {e}) while its launches "
                   f"did not wait")
            raise
        finally:
            if unwaited:
                if bad:
                    self.waits.put_back(bad)
                (run / LEG_OPEN).unlink(missing_ok=True)
        if self.halt:
            return EXIT_HALTED
        if stopped is not None:
            raise stopped
        return rc
