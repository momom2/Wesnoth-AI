"""The teaching on the local RX 6600 (tools/pg_teach.py;
docs/large_network_prereg_20261204.md).

    set HIP_VISIBLE_DEVICES=1
    <rocm venv>/python scripts/teach_local.py --keep-awake -- --start fresh.pt --run <simple_loop> ^
        --rounds 609 1027 --out <dir> --lr 1e-4 --warmup 100 --seed 20261204 --device cuda --fp16 --packed-trunk

Everything after `--` is the tool's. What the desktop adds:

- the GPU is picked (HIP_VISIBLE_DEVICES), and the pass's kernels run
  serialized (AMD_SERIALIZE_KERNEL=3, set here before torch loads:
  unserialized, the pg tools' fp16 kernels faulted the card);
- under --wait-copies-only the card is waited for at each copy between
  the host and the card and not at each launch (AMD_SERIALIZE_COPY=3 in
  the other's place: the fault needs unwaited copies,
  training/metrics/wait_cause_20261216);
- under --copies-in-queue nothing waits at a copy or a launch, and the
  runtime has no copy engine: every copy is made in the kernels' own
  queue (PAL_DISABLE_SDMA=1 in the other's place). A start whose
  environment is not exactly that before torch loads is refused (exit 3,
  which scripts/teach_legs_local.py reads as a failed leg: LAUNCH_WAIT
  and a STOP file). It is not in effect before a departure adopts it
  (training/metrics/no_drain_20261219/README.md);
- --keep-awake holds the machine awake while the run lives;
- a display-driver reset (Windows System event 4101) since the run began
  stops it before the next step is taken: the tool saves the state of the
  step before and writes a STOP file (exit 5). The resets are read after
  each step's gradient, in this process, and a reading that hangs twice
  stops the run the same way (`display_resets`).

The run stops between steps on a STOP file in the tool's --out (exit 2),
and the same command goes on from its state.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.local_machine import (  # noqa: E402
    COPIES_IN_QUEUE, COPIES_IN_QUEUE_ENV, COPIES_WAIT_ENV, RESET_CHECK_TIMED_OUT, RUNTIME_MODE_SETTINGS,
    SERIALIZE_ENV, WAIT_COPIES_ONLY, keep_awake, require_visible_gpu, reset_reason, tool_env,
)
from scripts.windows_api import event_count  # noqa: E402

TOOL = "scripts/teach_local.py"
EXIT_REFUSED = 3                   # --copies-in-queue's settings are not the mode's (`copies_in_queue_refusal`)
RESET_QUERY_S = 120.0              # display_resets_since's wait for its query, asked twice


def display_resets(t0: float) -> int:
    """scripts/local_machine.py's display_resets_since(t0), not strict,
    read in this process through the event log's API
    (scripts/windows_api.py) where that one starts PowerShell: 10 ms a
    reading where Get-WinEvent took 0.15, before every step. The same
    query (System event 4101 since t0, to the second). Its answers:
    - the count. A query that fails part way counts the events read
      before its error, with a warning (`event_count`); one that fails
      before any reads as none, as a query that gives no count did;
    - a query that does not answer within RESET_QUERY_S is asked again,
      and hung twice it is RESET_CHECK_TIMED_OUT, which stops the run as
      a reset does (exit 5);
    - a query given up is left running, and while two of them still hang
      the next is refused at once (windows_api's STUCK_CALLS,
      `answer_within`). A refusal counts as a hang. So a second hang
      anywhere in this process's life, the first not having ended, is
      RESET_CHECK_TIMED_OUT, where display_resets_since, whose hung
      PowerShell was killed, took two in one check;
    - one that cannot be started raises."""
    start = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(t0))
    query = f"*[System[(EventID=4101) and TimeCreated[@SystemTime>='{start}']]]"
    for _ in range(2):
        try:
            n = event_count("System", query, RESET_QUERY_S)
        except TimeoutError:
            continue
        return 0 if n is None else n
    return RESET_CHECK_TIMED_OUT


class ResetGuard:
    """The tool's guard: why the run stops (a display reset since it began),
    or None."""

    def __init__(self, resets=display_resets):
        self.since = time.time()
        self._resets = resets

    def __call__(self) -> Optional[str]:
        n = self._resets(self.since)
        return reset_reason(n, "the teaching") if n else None


def copies_in_queue_refusal(env, torch_module=None) -> Optional[str]:
    """Why a start under --copies-in-queue must not go on, or None: the
    runtime reads its settings once, so `env` must hold the mode's exactly
    of RUNTIME_MODE_SETTINGS, the settings the speed check refuses a take
    beside (PAL_DISABLE_SDMA=1; neither the copies' wait nor the launches',
    nor direct dispatch nor the runtime's log), and the device's runtime
    must not have started under another (`torch_module`: torch, when it is
    loaded already)."""
    held = {k: env.get(k) for k in RUNTIME_MODE_SETTINGS if env.get(k)}
    if held != COPIES_IN_QUEUE_ENV:
        return f"{COPIES_IN_QUEUE}: the runtime's settings are {held}, not {COPIES_IN_QUEUE_ENV} alone"
    if torch_module is not None and torch_module.cuda.is_initialized():
        return f"{COPIES_IN_QUEUE}: the device's runtime started before its settings were made"
    return None


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)
    # No abbreviation: the tool's waits are read from the flag as written (`tool_env`).
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--keep-awake", action="store_true")
    waits = ap.add_mutually_exclusive_group()          # one way of waiting at a time
    waits.add_argument(WAIT_COPIES_ONLY, action="store_true",
                       help="wait for the card at each copy between the host and the card, not at each launch")
    waits.add_argument(COPIES_IN_QUEUE, action="store_true",
                       help="no copy engine, and no wait at a copy or a launch (module docstring)")
    args = ap.parse_args(argv[:cut])
    require_visible_gpu()
    env = tool_env([TOOL] + argv)                    # before torch loads the device's runtime
    for k in (*SERIALIZE_ENV, *COPIES_WAIT_ENV, *COPIES_IN_QUEUE_ENV):
        os.environ.pop(k, None)
        if k in env:
            os.environ[k] = env[k]
    if args.copies_in_queue:
        why = copies_in_queue_refusal(os.environ, sys.modules.get("torch"))
        if why:
            print(f"refused: {why}", flush=True)
            return EXIT_REFUSED
    if args.keep_awake:
        keep_awake()
    from tools.pg_teach import main as teach
    return teach(argv[cut + 1:], guard=ResetGuard())


if __name__ == "__main__":
    raise SystemExit(main())
