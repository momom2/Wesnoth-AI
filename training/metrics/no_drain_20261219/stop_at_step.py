"""stop_at_step.py: a departure's STOP, written while the step after
--step is taken (README.md, "The departure's pin after review"). Torch-free
and on the CPU alone, at Idle priority (set on itself).

    <.venv>\\python training\\metrics\\no_drain_20261219\\stop_at_step.py --run <the teaching's folder> --step 5399 --text "departure 16, 2026-12-19: ..."

The tool reads a STOP file after each step and ends through its last probe
and save (tools/pg_teach.py, the loop's STOP after a step). A STOP written
after step N's row of log.jsonl and before step N + 1's row therefore ends
the tool at step N + 1. Every --every-s seconds (5; a step takes a minute
or more) this reads log.jsonl's last row. Once its step is --step or later
it writes STOP in --run (the text and a newline, through a file of its
own and a rename) and ends: exit 0 when the row seen was --step's, exit 4
when it was a later one (the stop then falls after the step asked: the
caller records which). It ends at once, writing nothing (exit 0), when a
STOP stands in --run already (written by another).

It refuses to start (exit 2) when --run holds no log.jsonl, a STOP stands
there, or log.jsonl's last step is --step or later, or the text is empty.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from spill_watch import idle_priority, last_row  # noqa: E402

STOP = "STOP"
EVERY_S = 5.0
EXIT_LATE = 4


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
    stop = a.run / STOP
    while True:
        if stop.exists():
            print(f"a STOP stands in {a.run}, written by another: nothing written", flush=True)
            return 0
        step = last_step(a.run)
        if step is not None and step >= a.step:
            tmp = a.run / (STOP + ".stop_at_step.tmp")
            tmp.write_text(a.text.rstrip("\n") + "\n", encoding="utf-8")
            os.replace(tmp, stop)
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
