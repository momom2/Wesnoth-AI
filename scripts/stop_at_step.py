"""stop_at_step.py: a run's STOP, written while the step after --step is
taken, for a departure's stop inside a leg (departure 16's draft;
training/metrics/no_drain_20261219/README.md, "The departure's pin after
review"). Torch-free and on the CPU alone, at Idle priority (set on
itself). It names no program of the run, and is not one.

    <.venv>\\python scripts\\stop_at_step.py --run <the teaching's folder> --step 5399 --text "departure 16, 2026-12-19: ..."

The tool reads a STOP file after each step and ends through its last probe
and save (tools/pg_teach.py, the loop's STOP after a step). A STOP written
after step N's row of log.jsonl and before step N + 1's row therefore ends
the tool at step N + 1. Every --every-s seconds (5; a step takes a minute
or more) this reads log.jsonl's last row. Once its step is --step or later
it creates STOP in --run (the text and a newline; created only if no STOP
stands, so none is ever overwritten) and ends: exit 0 when the row seen was
--step's, exit 4 when it was a later one (the stop then falls after the
step asked: the caller records which). It ends at once, writing nothing
(exit 0), when a STOP stands in --run already (written by another).
Nothing else is written, and nothing is removed.

It refuses to start (exit 2) when --run holds no log.jsonl, a STOP stands
there, log.jsonl's last step is --step or later, or the text is empty.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

STOP = "STOP"
EVERY_S = 5.0
EXIT_LATE = 4
TAIL_BYTES = 65536     # log.jsonl's last rows: a row is under 2 KB


def idle_priority() -> None:
    """This process at Idle priority; the processes it starts inherit the
    class on Windows."""
    if sys.platform == "win32":
        import psutil
        psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    else:
        os.nice(19)


def last_row(log: Path) -> Optional[Dict]:
    """A log's last whole row with a step, read from its end; None without
    one (no file, or no whole row in its last TAIL_BYTES)."""
    try:
        with open(log, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - TAIL_BYTES))
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and "step" in row:
            return row
    return None


def last_step(run: Path) -> Optional[int]:
    row = last_row(run / "log.jsonl")
    return int(row["step"]) if row is not None else None


def parse_args(argv: List[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="the teaching's folder")
    ap.add_argument("--step", type=int, required=True, help="the step whose row comes before the STOP")
    ap.add_argument("--text", required=True, help="the STOP's text, e.g. \"departure 16, <date>: ...\"")
    ap.add_argument("--every-s", type=float, default=EVERY_S, help="seconds between two readings of log.jsonl")
    a = ap.parse_args(argv)
    if a.step < 0 or not a.every_s > 0:
        ap.error("--step must not be negative, --every-s must be positive")
    return a


def refusal(a: argparse.Namespace) -> Optional[str]:
    if not a.text.strip():
        return "the STOP's text is empty"
    if not (a.run / "log.jsonl").is_file():
        return f"{a.run} holds no log.jsonl"
    if (a.run / STOP).exists():
        return f"a STOP stands in {a.run} already"
    step = last_step(a.run)
    if step is not None and step >= a.step:
        return f"log.jsonl's last step is {step}, at or past {a.step}: too late for this stop"
    return None


def main(argv: Optional[List[str]] = None, sleep: Callable[[float], None] = time.sleep,
         priority: Callable[[], None] = idle_priority) -> int:
    a = parse_args(list(sys.argv[1:] if argv is None else argv))
    why = refusal(a)
    if why:
        print(f"REFUSED: {why}", flush=True)
        return 2
    priority()
    other = f"a STOP stands in {a.run}, written by another: nothing written"
    while True:
        if (a.run / STOP).exists():
            print(other, flush=True)
            return 0
        step = last_step(a.run)
        if step is not None and step >= a.step:
            try:
                with open(a.run / STOP, "x", encoding="utf-8") as f:     # never over a STOP that stands
                    f.write(a.text.rstrip("\n") + "\n")
            except FileExistsError:
                print(other, flush=True)
                return 0
            when = time.strftime("%Y-%m-%d %H:%M:%S")
            if step == a.step:
                print(f"{when}: STOP written after step {step}'s row: the tool ends at step {step + 1}", flush=True)
                return 0
            print(f"{when}: STOP written late, after step {step}'s row (asked {a.step}): the tool ends at step "
                  f"{step + 1}", flush=True)
            return EXIT_LATE
        sleep(a.every_s)


if __name__ == "__main__":
    raise SystemExit(main())
