"""A tool that its runner starts before its turn.

The parts of a self-play round run one after the other on the card, and each
takes seconds, now and then most of a minute, to get going: its process, its
imports, its worker processes. So the runner starts the next part while the
one before it still runs (`start_early`, scripts/local_machine.py). Such a
tool makes ready what needs neither the card nor what the part before it is
going to write, and waits here for the runner's word, a line on its standard
input. When the runner ends without giving it, the input closes and the tool
ends too.

The part that has the card gets going at that same moment. So a tool started
early leaves it the processor for a while before it starts processes of its own
(`give_way`): their imports filled every core for eight seconds, in which the
judge waited for its first games.
"""
from __future__ import annotations

import os
import sys
import time

EARLY = "WESNOTH_AI_EARLY"          # set in the environment of a tool that was started before its turn: the seconds it gives way


def started_early() -> bool:
    return EARLY in os.environ


def give_way() -> None:
    """Called before a tool starts processes: one that was started early waits the seconds its runner gave it."""
    time.sleep(float(os.environ.get(EARLY, 0)))


def wait_for_turn() -> None:
    """Where a tool started early waits for its turn; any other goes on at
    once. The processes it starts afterwards have not been started early."""
    if os.environ.pop(EARLY, None) is not None and not sys.stdin.readline():
        raise SystemExit("started before its turn, which never came: the runner has ended")
