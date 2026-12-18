"""check_marks.py: what the copies-in-queue mode's two card checks
(run_order_tests.py, speed_check.py) share around their processes on the
card: the processes that must not be alive, and the files they leave in
their out folder and in the run's. Torch-free.

While the check's processes run on the card, two files stand:
- OPEN in the check's out folder;
- LEG_OPEN in the run's folder, the legs' own marker of a tool whose
  launches do not wait (scripts/teach_legs_local.py), its text the time the
  check began and its name. A start of the legs' runner that finds it
  writes LAUNCH_WAIT (`Legs.close_open_leg`), with or without a STOP file.
So a check that was killed, or a machine that went down under it, brings
the wait at each launch back by itself, whether or not anyone reads the
check's out folder.

An ordinary end, or a stop for the user's programs read as one, removes
both (`close_marks`). A fault (`fault_marks`) replaces OPEN with FAULT,
writes FAULT's text in the run's LAUNCH_WAIT (a line of its own when the
file stands already: after a start of the display driver the order test
runs while it stands) and then removes LEG_OPEN. These are the only files
a check writes in the run's folder.

A stop for the user's programs is read as an ordinary end only when no
display reset and no start of the display driver was logged while the
process ran, and when it came before SUSPECT_SHARE of the process's cut: a
process that ran that long had stopped making the progress it makes, as
the legs read a tool stopped long after its last step
(teach_legs_local.py, SUSPECT_SHARE). Before the resets are read after a
process whose launches did not wait, the check waits SETTLE_S: a reset is
logged once the card has not answered for 2 s (pause A's runner,
SETTLE_S).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parents[3]
for _p in (REPO, REPO / "training" / "metrics" / "pause_a_20261218"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import checks as _pause_a  # noqa: E402
from scripts.teach_legs_local import LAUNCH_WAIT, LEG_OPEN  # noqa: E402

OPEN, FAULT = "OPEN", "FAULT"
# The run's programs (pause A's list: the teaching, its legs and chain, a match and its children, the simple loop,
# the earlier card measurements) and the card checks of this folder: none may be alive outside the asking
# process's tree when a check starts, so that one job is on the card at a time.
RUN_TOOLS = _pause_a.RUN_TOOLS + ("run_pause_a", "run_order_tests", "order_test_more", "speed_check")
SETTLE_S = 10.0                   # after a process whose launches did not wait, before its resets are read
SUSPECT_SHARE = 0.5               # a stop past this share of a process's cut is not read as an ordinary one


def tools_alive() -> List[str]:
    """The command lines of the python processes of RUN_TOOLS that are
    alive outside this process's tree and its ancestors (pause A's
    `checks.tools_alive`)."""
    return _pause_a.tools_alive(RUN_TOOLS)


def marks_refusal(run: Path) -> Optional[str]:
    """Why a check must not start on the run's folder, or None: LEG_OPEN
    stands there, an end of a tool (or of a check) that no runner read."""
    if (Path(run) / LEG_OPEN).exists():
        return (f"{LEG_OPEN} stands in {run}: an end no runner read, of a tool whose launches did not wait. Its "
                f"cause is to be found first, and LAUNCH_WAIT written there (a start of the legs' runner writes it)")
    return None


def open_marks(out: Path, run: Path, what: str, open_text: str) -> None:
    """OPEN in `out` (`open_text`) and LEG_OPEN in `run` (when, and `what`)."""
    began = time.strftime("%Y-%m-%d %H:%M:%S")
    (Path(out) / OPEN).write_text(f"{began} {open_text}\n", encoding="utf-8")
    tmp = Path(run) / (LEG_OPEN + ".tmp")
    tmp.write_text(f"{began}\n{what}\n", encoding="utf-8")
    os.replace(tmp, Path(run) / LEG_OPEN)


def close_marks(out: Path, run: Path) -> None:
    """An ordinary end: both markers gone."""
    (Path(out) / OPEN).unlink(missing_ok=True)
    (Path(run) / LEG_OPEN).unlink(missing_ok=True)


def fault_marks(out: Path, run: Path, text: str) -> None:
    """A fault: FAULT in `out` and its text in the run's LAUNCH_WAIT, then
    both markers gone."""
    (Path(out) / FAULT).write_text(text + "\n", encoding="utf-8")
    with open(Path(run) / LAUNCH_WAIT, "a", encoding="utf-8") as f:
        f.write(text + "\n")
    close_marks(out, run)


def suspect_stop(seconds: float, cut_min: float) -> bool:
    """Whether a process stopped after `seconds` of its running, of a cut of
    `cut_min` minutes, ran too long for its stop to be read as ordinary."""
    return seconds >= SUSPECT_SHARE * cut_min * 60.0
