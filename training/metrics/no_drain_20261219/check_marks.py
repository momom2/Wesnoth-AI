"""check_marks.py: what the copies-in-queue mode's two card checks
(run_order_tests.py, speed_check.py) share around their processes on the
card: the processes that must not be alive, the run's STOP file they run
under, the files they leave in their out folder and in the run's, and the
display driver they ran on. Torch-free.

While the check's processes run on the card, two files stand:
- OPEN in the check's out folder;
- LEG_OPEN in the run's folder, the legs' own marker of a tool whose
  launches do not wait (scripts/teach_legs_local.py), its text the time the
  check began and its name. A start of the legs' runner that finds it
  writes LAUNCH_WAIT (`Legs.close_open_leg`), with or without a STOP file.
So a check that was killed, or a machine that went down under it, brings
the wait at each launch back by itself, whether or not anyone reads the
check's out folder.

The run session's rulings of 2026-12-19, 03:10 (README.md, "The run
session's rulings for pauses E and F"), (b), bound the writes in the run's
folder:
- LEG_OPEN and LAUNCH_WAIT are the only files a check writes there;
- LEG_OPEN is written only while the run's STOP file stands and its text
  begins with the pause's prefix (`--stop-prefix`: "pause E" for the order
  test, "pause F" for the speed check; no letter or digit right after it),
  and no LEG_OPEN stands already: it is created, never written over
  (`open_marks`). Otherwise the check is not started (exit 2): a refusal,
  not a fault;
- a check removes LEG_OPEN only when its text is the text it wrote
  (`close_marks`), and nothing here removes LAUNCH_WAIT or the STOP file.
Before each of its processes a check reads both again (`marks_hold`): with
the STOP gone or not the pause's, or LEG_OPEN not its own, it starts no
more of them.

An ordinary end, or a stop for the user's programs read as one, removes
OPEN and the check's own LEG_OPEN (`close_marks`). A fault (`fault_marks`)
replaces OPEN with FAULT, writes FAULT's text in the run's LAUNCH_WAIT (a
line of its own when the file stands already: after a start of the display
driver the order test runs while it stands) and then removes the check's
own LEG_OPEN.

A stop for the user's programs is read as an ordinary end only when no
display reset and no start of the display driver was logged while the
process ran, and when it came before SUSPECT_SHARE of the process's cut: a
process that ran that long had stopped making the progress it makes, as
the legs read a tool stopped long after its last step
(teach_legs_local.py, SUSPECT_SHARE). Before the resets are read after a
process whose launches did not wait, the check waits SETTLE_S: a reset is
logged once the card has not answered for 2 s (pause A's runner,
SETTLE_S).

The display driver a check ran on (`display_drivers`) is read from
Windows' registry in process: the order test records it in its
verdict.json, and the speed check starts only on the same.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[3]
for _p in (REPO, REPO / "training" / "metrics" / "pause_a_20261218"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import checks as _pause_a  # noqa: E402
from scripts.local_machine import DISPLAY_CLASS  # noqa: E402
from scripts.teach_legs_local import LAUNCH_WAIT, LEG_OPEN  # noqa: E402

OPEN, FAULT, STOP = "OPEN", "FAULT", "STOP"
# The run's programs (pause A's list: the teaching, its legs and chain, a match and its children, the simple loop,
# the earlier card measurements), the pauses' runners and their card probe, note 1's check, and the card checks of
# this folder: none may be alive outside the asking process's tree and its ancestors when a check starts, so that one
# job is on the card at a time. A pause's runner that starts a check is its ancestor.
RUN_TOOLS = _pause_a.RUN_TOOLS + ("run_pause_", "card_probe", "one_group_old_new", "run_order_tests",
                                  "order_test_more", "speed_check")
SETTLE_S = 10.0                   # after a process whose launches did not wait, before its resets are read
SUSPECT_SHARE = 0.5               # a stop past this share of a process's cut is not read as an ordinary one
DRIVERS_KEY = rf"SYSTEM\CurrentControlSet\Control\Class\{DISPLAY_CLASS}"
DRIVER_VALUES = ("DriverDesc", "DriverVersion", "DriverDate")


class NotStarted(Exception):
    """A check may not write LEG_OPEN: it is not started (exit 2)."""


def tools_alive() -> List[str]:
    """The command lines of the python processes of RUN_TOOLS that are
    alive outside this process's tree and its ancestors (pause A's
    `checks.tools_alive`)."""
    return _pause_a.tools_alive(RUN_TOOLS)


def stop_text(run: Path) -> Optional[str]:
    """The run's STOP file's text (a byte-order mark taken off), or None
    (pause C's `checks.stop_text`)."""
    path = Path(run) / STOP
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8-sig", errors="replace").strip()


def stop_refusal(run: Path, prefix: str) -> Optional[str]:
    """Why the run's STOP file is not the pause's, or None: it must stand,
    and its text begin with `prefix` followed by no letter or digit ("pause
    E, 2026-12-19: ...", not "pause E2": a STOP the run wrote for a fault is
    not a pause, and another pause's is not this one's)."""
    if not (prefix or "").strip():
        return "no pause named (--stop-prefix, as \"pause E\")"
    text = stop_text(run)
    if text is None:
        return f"no STOP file in {run}: the run is not stopped"
    if not text.startswith(prefix) or text[len(prefix):len(prefix) + 1].isalnum():
        return (f"the STOP file in {run} is not the pause's (it does not begin with {prefix!r}): {text[:200]!r}. A "
                f"STOP the run wrote for a fault is not a pause")
    return None


def marks_refusal(run: Path, prefix: str) -> Optional[str]:
    """Why a check must not start on the run's folder, or None: the STOP
    file is not the pause's (`stop_refusal`), or LEG_OPEN stands there, an
    end of a tool (or of a check) that no runner read."""
    why = stop_refusal(run, prefix)
    if why:
        return why
    if (Path(run) / LEG_OPEN).exists():
        return (f"{LEG_OPEN} stands in {run}: an end no runner read, of a tool whose launches did not wait. Its "
                f"cause is to be found first, and LAUNCH_WAIT written there (a start of the legs' runner writes it)")
    return None


def open_marks(out: Path, run: Path, prefix: str, what: str, open_text: str) -> str:
    """LEG_OPEN in `run` (when, and `what`), then OPEN in `out`
    (`open_text`): the text LEG_OPEN holds. NotStarted, with nothing
    written, unless the STOP file stands as the pause's and no LEG_OPEN
    stands: LEG_OPEN is created, and one that appeared since the check's
    refusals were read is not written over."""
    why = marks_refusal(run, prefix)
    if why:
        raise NotStarted(why)
    text = f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n{what}\n"
    try:
        with open(Path(run) / LEG_OPEN, "xb") as f:
            f.write(text.encode("utf-8"))
    except FileExistsError:
        raise NotStarted(f"{LEG_OPEN} appeared in {run} before the check wrote its own: not written over") from None
    (Path(out) / OPEN).write_text(f"{text.splitlines()[0]} {open_text}\n", encoding="utf-8")
    return text


def leg_open_is(run: Path, text: str) -> bool:
    """Whether the run's LEG_OPEN stands and holds `text`, to the byte."""
    path = Path(run) / LEG_OPEN
    try:
        return path.read_bytes() == text.encode("utf-8")
    except OSError:
        return False


def marks_hold(run: Path, prefix: str, text: str) -> Optional[str]:
    """Why the check must start no more processes, or None: the STOP file
    no longer the pause's, or LEG_OPEN not the check's own (`text`)."""
    why = stop_refusal(run, prefix)
    if why:
        return why
    if not leg_open_is(run, text):
        return f"{LEG_OPEN} in {run} is not the one this check wrote (gone, or another's)"
    return None


def close_marks(out: Path, run: Path, text: str) -> Optional[str]:
    """An ordinary end: OPEN gone, and LEG_OPEN when it holds `text` (the
    check's own). None, or a line saying that a LEG_OPEN that is not the
    check's stands and was left for the legs' next start to read."""
    (Path(out) / OPEN).unlink(missing_ok=True)
    path = Path(run) / LEG_OPEN
    if leg_open_is(run, text):
        path.unlink()
        return None
    if path.exists():
        return f"{LEG_OPEN} in {run} is not the one this check wrote: left standing"
    return None


def fault_marks(out: Path, run: Path, text: str, leg_text: str) -> Optional[str]:
    """A fault: FAULT in `out` and its text in the run's LAUNCH_WAIT, then
    OPEN and the check's own LEG_OPEN (`leg_text`) gone (`close_marks`)."""
    (Path(out) / FAULT).write_text(text + "\n", encoding="utf-8")
    with open(Path(run) / LAUNCH_WAIT, "a", encoding="utf-8") as f:
        f.write(text + "\n")
    return close_marks(out, run, leg_text)


def safe_stdout() -> None:
    """This process's lines print whatever characters they quote (a STOP
    file's text, a process's name): redirected to a file, Python writes
    them in the console's code page (cp1252 here) with strict errors, and a
    character outside it would make the print raise, ending a check whose
    end was ordinary as a crash. Those characters print escaped instead."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="backslashreplace")


def suspect_stop(seconds: float, cut_min: float) -> bool:
    """Whether a process stopped after `seconds` of its running, of a cut of
    `cut_min` minutes, ran too long for its stop to be read as ordinary."""
    return seconds >= SUSPECT_SHARE * cut_min * 60.0


def display_drivers() -> Optional[List[Dict[str, Optional[str]]]]:
    """The display adapters' drivers as Windows' registry holds them: for
    each numbered key of the display class (DRIVERS_KEY, under
    HKEY_LOCAL_MACHINE), its name and DRIVER_VALUES (None for a value it
    lacks, or a key that could not be opened). A driver update rewrites
    them. Read in process: nothing waits on another program. None off
    Windows, or when no key could be read."""
    if sys.platform != "win32":
        return None
    import winreg
    rows: List[Dict[str, Optional[str]]] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, DRIVERS_KEY) as cls:
            names = [winreg.EnumKey(cls, i) for i in range(winreg.QueryInfoKey(cls)[0])]
            for name in sorted(n for n in names if n.isdigit()):
                row: Dict[str, Optional[str]] = {"key": name}
                try:
                    with winreg.OpenKey(cls, name) as k:
                        for v in DRIVER_VALUES:
                            try:
                                row[v] = str(winreg.QueryValueEx(k, v)[0])
                            except OSError:
                                row[v] = None
                except OSError:
                    row.update({v: None for v in DRIVER_VALUES})
                rows.append(row)
    except OSError:
        return None
    return rows or None
