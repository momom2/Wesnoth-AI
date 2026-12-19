"""dq_guard_plugin.py: the kernels' tests of pause C with every dq launch
checked before it is made (dq_bounds.Guard; README, "The bounds check").

dq_bins.py card's second part loads it into the tests' pytest:

    -p training.metrics.dq_bins_20261218.dq_guard_plugin --dq-bounds-out <folder>

- It refuses to start (a usage error, with <folder>/refused.json) unless
  AMD_SERIALIZE_KERNEL is 3, so that no test of pause C runs with launches
  that do not wait.
- It routes the library's dq launches through a Guard (dq_bounds.install)
  and undoes that when pytest ends.
- A refused launch is not made: its test fails, <folder>/refused.json
  names the index, and the session stops after that test.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable, List, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dq_bounds  # noqa: E402 -- by the name dq_bins.py imports it, from this folder (put on the path above)

GUARD: Optional[dq_bounds.Guard] = None     # the session's guard (a CPU test registers a function of its own)
_undo: List[Callable[[], None]] = []


def pytest_addoption(parser) -> None:
    parser.addoption("--dq-bounds-out", default=None, help="the folder of the guard's refused.json")


def pytest_configure(config) -> None:
    global GUARD
    out = config.getoption("--dq-bounds-out")
    if not out:
        raise pytest.UsageError("dq_guard_plugin: --dq-bounds-out <folder> is required")
    guard = dq_bounds.Guard(Path(out), "the kernels' tests")
    mode = os.environ.get("AMD_SERIALIZE_KERNEL")
    if mode != "3":
        why = f"not run: AMD_SERIALIZE_KERNEL is {mode!r}, not '3': pause C's tests wait for every launch"
        guard.record(why)
        raise pytest.UsageError(why)
    _undo.append(dq_bounds.install(guard))
    GUARD = guard


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    # A refusal in a test's own thread does not reach the test: its file does.
    if GUARD is not None and (GUARD.out / "refused.json").exists():
        item.session.shouldstop = "dq_bounds refused a launch (refused.json)"
    return report


def pytest_unconfigure(config) -> None:
    global GUARD
    while _undo:
        _undo.pop()()
    GUARD = None
