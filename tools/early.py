"""A tool that its runner starts before its turn.

The parts of a self-play round run one after the other on the card, and each
takes seconds, now and then most of a minute, to get going: its process, its
imports, its worker processes. So the runner starts the next part while the
one before it still runs (`start_early`, scripts/local_machine.py). Such a
tool makes ready what needs neither the card nor what the part before it is
going to write, and waits here for the runner's word, a line on its standard
input. When the runner ends without giving it, the input closes and the tool
ends too.
"""
from __future__ import annotations

import os
import sys

EARLY = "WESNOTH_AI_EARLY"          # set in the environment of a tool that was started before its turn


def started_early() -> bool:
    return EARLY in os.environ


def wait_for_turn() -> None:
    """Where a tool started early waits for its turn; any other goes on at
    once. The processes it starts afterwards have not been started early."""
    if os.environ.pop(EARLY, None) is not None and not sys.stdin.readline():
        raise SystemExit("started before its turn, which never came: the runner has ended")
