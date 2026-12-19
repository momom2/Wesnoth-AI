"""The guard every unit of work of this folder's scripts waits on.

Work goes on only while the teaching's leg is open (LEG_OPEN stands in its
folder), no STOP file stands there, and pause F's folder either does not
exist or holds ENDED. Otherwise the caller sleeps 60 s and asks again,
logging each wait. Read only: nothing here writes outside this folder.
The folders come from K1_RUNS (k1_paths.py), which the .cmd wrappers set.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

from k1_paths import runs

RUN: Path = runs().run
PAUSE: Path = runs().pause
WAIT_S = 60.0

log = logging.getLogger("k1_guard")


def blocked() -> Optional[str]:
    """Why work must wait now, or None when it may go on."""
    if not (RUN / "LEG_OPEN").is_file():
        return f"no LEG_OPEN in {RUN}"
    if (RUN / "STOP").exists():
        return f"a STOP file stands in {RUN}"
    if PAUSE.exists() and not (PAUSE / "ENDED").exists():
        return f"{PAUSE} exists without ENDED"
    return None


def wait_clear(what: str) -> float:
    """Blocks until `blocked` reads None; the seconds waited."""
    waited = 0.0
    while True:
        why = blocked()
        if why is None:
            if waited:
                log.info("guard clear after %.0f s; going on with %s", waited, what)
            return waited
        log.info("guard: waiting before %s: %s (sleep %.0f s)", what, why, WAIT_S)
        time.sleep(WAIT_S)
        waited += WAIT_S


class Interrupted(RuntimeError):
    """The guard closed while a unit of work ran: the unit is ended at its
    next check and done again once the guard is clear."""
