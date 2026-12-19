"""The display driver the copies-in-queue mode runs on: the legs' runner
reads it before each start of the tool under --copies-in-queue
(scripts/teach_legs_local.py, "The driver the copies-in-queue mode runs
on"). Torch-free.

The mode's order test read PASS on one driver. Its folder's verdict.json,
which training/metrics/no_drain_20261219/run_order_tests.py writes at the
test's end, holds the verdict, the end (`ended`, epoch seconds) and the
driver read before its first program and after its last
(`display_drivers_began`, `display_drivers`). The anchor of a reading is
the later of that end and the runner's own last reading (MODE_DRIVER in
the run's folder): the driver then, and the time since which no start of
the display driver may be logged.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from scripts.local_machine import display_driver_starts_since, display_drivers

MODE_DRIVER = "mode_driver.json"   # in the run's folder: the driver the last reading read, and when


def stamp(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(t)))


def names(drivers) -> str:
    """A reading's display drivers (scripts/local_machine.py,
    display_drivers), each as its description and version."""
    return ", ".join(f"{d.get('DriverDesc')} {d.get('DriverVersion')}" if isinstance(d, dict) else str(d)
                     for d in drivers)


class ModeDriver:
    """The readings of the run in `out` against the order test in
    `order_test`. `drivers` and `starts` stand in for display_drivers and
    display_driver_starts_since (the tests replace them)."""

    def __init__(self, out: Path, order_test: Path,
                 drivers: Callable[[], Optional[List[Dict]]] = display_drivers,
                 starts: Callable[[float], int] = display_driver_starts_since):
        self.out, self.order_test = Path(out), Path(order_test)
        self.drivers, self.starts = drivers, starts

    def anchor(self) -> Tuple[Optional[Dict], Optional[str]]:
        """(the anchor, None), or (None, why the order test does not stand
        for the mode): a verdict.json that reads PASS, with its end and one
        driver before its first program and after its last."""
        try:
            record = json.loads((self.order_test / "verdict.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = None
        record = record if isinstance(record, dict) else {}
        ended, held, began = record.get("ended"), record.get("display_drivers"), record.get("display_drivers_began")
        if record.get("verdict") != "PASS" or not isinstance(ended, (int, float)) or not held or began != held:
            return None, (f"the order test in {self.order_test} does not stand for the copies-in-queue mode (its "
                          f"verdict.json: verdict {record.get('verdict')!r}, its end and one driver before its first "
                          f"program and after its last are needed)")
        anchor = {"drivers": held, "since": float(ended),
                  "what": f"the order test's end ({stamp(ended)}, {self.order_test})"}
        try:
            mine = json.loads((self.out / MODE_DRIVER).read_text(encoding="utf-8"))
        except (OSError, ValueError):                # none, or unreadable: the order test's anchor, the stricter
            mine = None
        if (isinstance(mine, dict) and mine.get("drivers") and isinstance(mine.get("since"), (int, float))
                and mine["since"] > anchor["since"]):
            anchor = {"drivers": mine["drivers"], "since": float(mine["since"]),
                      "what": f"this runner's reading at {stamp(mine['since'])}"}
        return anchor, None

    def read(self) -> Tuple[Optional[str], bool]:
        """One reading before a start: (why the start does not run in the
        mode, or None; whether LAUNCH_WAIT is owed for it). A new driver, or
        a start logged since the anchor, owes it, and so does an order test
        that does not stand; a reading that gives no answer does not, and
        leaves the anchor where it was. Every reading that gives an answer
        becomes the anchor."""
        at = time.time()
        anchor, why = self.anchor()
        if anchor is None:
            return why, True
        now = self.drivers()
        n = self.starts(anchor["since"]) if now else None
        if not now or n is None or n < 0:
            why = ("the display driver could not be read from Windows' registry" if not now
                   else f"the starts of the display driver since {anchor['what']} could not be counted")
            return why + ": this start runs serialized, and the next reads again", False
        why = None
        if now != anchor["drivers"] or n > 0:
            why = (f"the display driver is {'not' if now != anchor['drivers'] else 'still'} the one of "
                   f"{anchor['what']} ({names(anchor['drivers'])}; now {names(now)}), with {n} start(s) of the "
                   f"display driver logged since")
        tmp = self.out / (MODE_DRIVER + ".tmp")
        tmp.write_text(json.dumps({"drivers": now, "since": at, "read": stamp(at)}, indent=1) + "\n",
                       encoding="utf-8")
        os.replace(tmp, self.out / MODE_DRIVER)
        return why, why is not None
