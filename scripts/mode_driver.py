"""The display driver the copies-in-queue mode runs on: the legs' runner
reads it before each start of the tool under --copies-in-queue
(scripts/teach_legs_local.py, "The driver the copies-in-queue mode runs
on"; `ModeDriver.before_start`). Torch-free.

The mode's order test read PASS on one driver. Its folder's verdict.json,
which training/metrics/no_drain_20261219/run_order_tests.py writes at the
test's end, holds the verdict, the end (`ended`, epoch seconds) and the
driver read before its first program and after its last
(`display_drivers_began`, `display_drivers`).

**The anchor** of a reading is that driver, and a time since which no
start of the display driver may be logged: the order test's end, or this
runner's last clean reading (MODE_DRIVER in the run's folder) when that
reading is later and read the same driver.

**Only a clean reading moves it**: the anchor's driver, and no start
logged since. A reading that refuses the start (another driver, or a
start logged since) writes nothing, so the anchor never becomes a driver
the order test did not read and never moves past a start of the display
driver: every later reading refuses the same way, LAUNCH_WAIT removed by
hand or not. The mode runs again only once --order-test names a
verdict.json that reads PASS on the driver then installed and that ended
after the last start of the display driver logged (AGAIN), which for the
chain is a fresh order test tracked at a new pin. This holds for a new
driver and for the same driver installed again alike: the tracked
verdict of an earlier test, though it read PASS on that driver, ended
before the start and does not lift the refusal.

**The order with LAUNCH_WAIT.** No path here writes MODE_DRIVER when the
reading owes LAUNCH_WAIT: `before_start` writes that file after a refused
reading, and a runner that dies between the two leaves the anchor as it
was, so the next start refuses again and writes it then. A clean reading
that finds LAUNCH_WAIT standing for another cause writes MODE_DRIVER all
the same, which is harmless: the driver it names is the order test's.

Every value read from a JSON file is checked for its type (a bool is not
a number here, nor a number no float holds; a driver list is a non-empty
list of objects); a file that does not hold what is needed is read as
absent, which for MODE_DRIVER is the stricter anchor (the order test's
end: more starts are counted).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from scripts.local_machine import display_driver_starts_since, display_drivers, log

MODE_DRIVER = "mode_driver.json"   # in the run's folder: the last clean reading's driver, and when
# What lifts a refusal, written in LAUNCH_WAIT after the order test owed.
AGAIN = ("the mode runs again once --copies-in-queue's --order-test names a verdict.json that reads PASS on the "
         "display driver then installed and that ended after the last start of the display driver logged (for the "
         "chain: a fresh order test, its verdict tracked at a new pin), and LAUNCH_WAIT is removed")


def stamp(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(t)))


def names(drivers: List[Dict]) -> str:
    """A reading's display drivers (scripts/local_machine.py,
    display_drivers), each as its description and version."""
    return ", ".join(f"{d.get('DriverDesc')} {d.get('DriverVersion')}" for d in drivers)


def number(value) -> Optional[float]:
    """`value` as a finite float when JSON gave a number (not a bool) that
    a float holds, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        as_float = float(value)
    except OverflowError:                             # an integer past the largest float
        return None
    return as_float if math.isfinite(as_float) else None


def driver_list(value) -> Optional[List[Dict]]:
    """`value` when it is a reading of the drivers (a non-empty list of objects), else None."""
    if isinstance(value, list) and value and all(isinstance(d, dict) for d in value):
        return value
    return None


def _read_object(path: Path) -> Dict:
    """The JSON object in `path`; {} when there is none, it is unreadable or it is not an object."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):                     # ValueError covers a bad encoding too
        return {}
    return value if isinstance(value, dict) else {}


def _warn(out: Path, why: str) -> None:
    """`why` in out/runner.log (as a WARNING) and out/warnings.log, raising
    nothing: written straight to the files (not through `log`, whose print
    can fail on a character the console's encoding lacks), then printed to
    stderr with any such character escaped."""
    when = time.strftime("%Y-%m-%d %H:%M:%S")
    for name, line in (("runner.log", f"WARNING: {why}"), ("warnings.log", why)):
        try:
            with open(out / name, "a", encoding="utf-8") as f:
                f.write(f"{when} {line}\n")
        except Exception:                             # noqa: BLE001 - a log that cannot be written: stderr alone
            pass
    try:
        print(f"{when} WARNING: {why}".encode("ascii", "backslashreplace").decode("ascii"), file=sys.stderr,
              flush=True)
    except Exception:                                 # noqa: BLE001 - no stderr: the files hold it, or nothing can
        pass


class ModeDriver:
    """The readings of the run in `out` against the order test in
    `order_test`. `drivers` and `starts` stand in for display_drivers and
    display_driver_starts_since (the tests replace them)."""

    def __init__(self, out: Path, order_test: Path,
                 drivers: Callable[[], Optional[List[Dict]]] = display_drivers,
                 starts: Callable[[float], int] = display_driver_starts_since):
        self.out, self.order_test = Path(out), Path(order_test)
        self.drivers, self.starts = drivers, starts

    def anchor(self, at: Optional[float] = None) -> Tuple[Optional[Dict], Optional[str]]:
        """(the anchor, None), or (None, why the order test does not stand
        for the mode): a verdict.json that reads PASS, with its end and one
        driver before its first program and after its last. This runner's
        own reading counts only when it holds that driver and a time after
        the test's end and not after `at` (the reading's own time); any
        other is ignored."""
        record = _read_object(self.order_test / "verdict.json")
        ended, held = number(record.get("ended")), driver_list(record.get("display_drivers"))
        if (record.get("verdict") != "PASS" or ended is None or held is None
                or record.get("display_drivers_began") != held):
            return None, (f"the order test in {self.order_test} does not stand for the copies-in-queue mode (its "
                          f"verdict.json: verdict {record.get('verdict')!r}, its end and one driver before its first "
                          f"program and after its last are needed)")
        anchor = {"drivers": held, "since": ended,
                  "what": f"the order test's end ({stamp(ended)}, {self.order_test})"}
        mine = _read_object(self.out / MODE_DRIVER)
        since, latest = number(mine.get("since")), time.time() if at is None else at
        if mine.get("drivers") == held and since is not None and ended < since <= latest:
            anchor = {"drivers": held, "since": since, "what": f"this runner's reading at {stamp(since)}"}
        return anchor, None

    def read(self) -> Tuple[Optional[str], bool]:
        """One reading before a start: (why the start does not run in the
        mode, or None; whether LAUNCH_WAIT is owed for it).
        - Another driver than the anchor's, a start logged since it, or an
          order test that does not stand owe LAUNCH_WAIT, and write
          nothing: the anchor stays.
        - A reading that gives no answer owes nothing and writes nothing.
        - A clean reading becomes the anchor (MODE_DRIVER), and is the only
          one written. An error writing it is raised to the caller, which
          runs that start serialized."""
        at = time.time()
        anchor, why = self.anchor(at)
        if anchor is None:
            return why, True
        now = driver_list(self.drivers())
        n = self.starts(anchor["since"]) if now is not None else None
        if now is None or isinstance(n, bool) or not isinstance(n, int) or n < 0:
            why = ("the display driver could not be read from Windows' registry" if now is None
                   else f"the starts of the display driver since {anchor['what']} could not be counted")
            return why + ": this start runs serialized, and the next reads again", False
        if now != anchor["drivers"] or n > 0:
            return (f"the display driver is {'not' if now != anchor['drivers'] else 'still'} the one of "
                    f"{anchor['what']} ({names(anchor['drivers'])}; now {names(now)}), with {n} start(s) of the "
                    f"display driver logged since"), True
        tmp = self.out / (MODE_DRIVER + ".tmp")
        tmp.write_text(json.dumps({"drivers": now, "since": at, "read": stamp(at)}, indent=1) + "\n",
                       encoding="utf-8")
        os.replace(tmp, self.out / MODE_DRIVER)
        return None, False

    def before_start(self, owed: str, wait_file: Path, write_wait: Callable[[str], None]) -> Optional[str]:
        """The reading before a start of the tool, acted on: why this start
        does not run in the mode, or None. Raises nothing but what is not an
        Exception (KeyboardInterrupt, SystemExit).
        - Owed: LAUNCH_WAIT (`wait_file`) gets the reason, `owed` (the order
          test owed) and AGAIN: written by `write_wait` when it is absent,
          or added as a line of its own when it stands without it. The
          reading wrote nothing, so the order of the two files needs no
          care.
        - No answer: said in runner.log and warnings.log.
        - Any error of the reading or of LAUNCH_WAIT: this start runs
          serialized with a warning naming the error in runner.log and
          warnings.log (`_warn`), and no LAUNCH_WAIT of its own. The anchor
          has not moved, so the next start reads again and refuses again
          if it should."""
        refusal: Optional[str] = None                 # the reading's refusal, named if LAUNCH_WAIT then fails
        try:
            why, due = self.read()
            if due:
                refusal = why
                self._owe(f"{why}: {owed}; {AGAIN}", wait_file, write_wait)
            elif why:
                log(self.out, why)
                log(self.out, why, name="warnings.log")
            return why
        except Exception as e:                        # noqa: BLE001 - any error refuses the start, the leg goes on
            why = (f"the reading of the driver the copies-in-queue mode runs on failed ({type(e).__name__}: {e})"
                   + (f" while owing {wait_file.name} for: {refusal}" if refusal else "")
                   + ": this start runs serialized, and the next reads again")
            _warn(self.out, why)
            return why

    def _owe(self, why: str, wait_file: Path, write_wait: Callable[[str], None]) -> None:
        """LAUNCH_WAIT for a start the order test does not stand for:
        written, or `why` added to it when the file stands without it, so
        that the order test owed is named in it whatever stood before.
        The file comes first and the logs after, whose print can fail."""
        if not wait_file.exists():
            write_wait(why)
        elif why not in wait_file.read_text(encoding="utf-8", errors="replace"):
            with open(wait_file, "a", encoding="utf-8") as f:
                f.write(why + "\n")
            log(self.out, f"{wait_file.name} stands; added to it: {why}")
        log(self.out, why, name="warnings.log")
