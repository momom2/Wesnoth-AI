"""Write a STOP in the teaching's folder once the leg's match at a step has
started, so that the legs' runner ends after that match and before the next
leg. A STOP written before the match's tool runs would end the leg early or
the wait for the card (scripts/teach_legs_local.py: the tool reads a STOP
between steps, the runner while it waits for the card), so this program
writes it only after the runner's line of the match's start.

Usage: stop_at_match.py <teaching folder> <step> <hours at most> <the STOP's text> [--dry]
The start's line in runner.log reads "match at step <step>: scripts/..."
(scripts/local_machine.py run_tool's line, written as the tool starts); a
line "match at step <step>: not started, ..." is the wait for the card and
is not it. Exit 0: the STOP is written (or, with --dry, would be). Exit 2:
refused at the start (a STOP stands, the match's line is already there with
its result logged, or the text is empty). Exit 3: the hours ran out. It
ends without writing (exit 4) when another STOP appears first.
Idle priority; one look every 10 s.
"""
import sys
import time
from pathlib import Path

import psutil


def say(*words) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *words, flush=True)


def lines(path: Path):
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def main() -> int:
    run, step, hours, text = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    dry = "--dry" in sys.argv[5:]
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    started = f"match at step {step}: scripts/"
    result = f"match at step {step}: "
    stop = run / "STOP"
    if not text.strip():
        say("refused: the STOP's text is empty")
        return 2
    if stop.exists() and not dry:
        say("refused: a STOP stands")
        return 2
    log = lines(run / "runner.log")
    if any(" Elo against the reference" in ln and result in ln for ln in log):
        say(f"refused: the match at step {step} has its result logged")
        return 2
    say(f"waiting for the start of the match at step {step} in {run / 'runner.log'}" + (" (dry)" if dry else ""))
    end = time.time() + hours * 3600
    while time.time() < end:
        if stop.exists() and not dry:
            say("another STOP stands: nothing written")
            return 4
        hit = [ln for ln in lines(run / "runner.log") if started in ln]
        if hit:
            if dry:
                say(f"dry: would write the STOP after: {hit[-1][:120]}")
                return 0
            try:
                with open(stop, "x", encoding="utf-8", newline="\n") as f:
                    f.write(text.rstrip("\n") + "\n")
            except FileExistsError:
                say("another STOP stands: nothing written")
                return 4
            say(f"STOP written after: {hit[-1][:120]}")
            return 0
        time.sleep(10.0 if not dry else 1.0)
    say("the hours ran out with no start of the match")
    return 3


if __name__ == "__main__":
    sys.exit(main())
