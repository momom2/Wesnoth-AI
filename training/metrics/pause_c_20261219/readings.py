"""readings.py: how pause C's runner reads each check's end (README.md,
"What decides" and "Stops"): its verdict by its own rule and exits, from
its exit status and what it wrote in its --out. Torch-free; it reads files.

A verdict is one of the check's decisions (DECISIONS), or:
- NO VERDICT or NOT RUN: an end of the check's own that gives no decision;
- STOPPED: the check stopped itself, or did not start, because the user's
  programs held the card (the pause stops there, as an ordinary end);
- NOT READ: an end that is none of the check's own (the pause stops there);
- FAULT: an end that may be the card's (the pause stops there, with FAULT).

The runner reads the ends every check shares before these (a display reset
or a start of the driver, a HIP error in a log, a status over 255, a cut at
its bound, the check's own exit 5); these read what is particular to each.
dq's are read from dq_bins.py as it stands at 79c2da0e (fix/dq-serialized).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Optional

DECISIONS = ("ADOPT", "OPEN", "DO NOT ADOPT")
ABORT_STATUS = 3          # abort()'s exit status on Windows; pytest's internal error shares it
# dq_bins.py card_worker's line when its launch bound ends the timing; its exit 3 is read as that bound only
# beside this line, since a worker that aborted ends 3 too.
BOUND_LINE = "stopped at the launch bound"
LOCK_WAIT = "another pytest holds the lock"     # pytest_locked.py's line when it waits for the machine's lock
# dq_bins.py card's words for its exit 2 when the user's programs hold the card: "not started, the card is the
# user's (...)" on its console before its parts, and result.json's "stopped during the kernels' tests: the card
# is the user's" or "stopped during the timing: the card is the user's" during them.
THEIRS = "the card is the user's"
GUARD_DIRS = ("guard_tests", "guard_timing")    # dq_bins.py's GUARD_DIRS: where a part's guard writes refused.json
# The reasons the card's own tests skip for (tests/test_hip_kernels.py and tests/test_hip_distance.py, the same
# at 79c2da0e as at bf8a1577): a test skipped for one of them did not run on the card, so dq's first condition
# was not read there.
CARD_SKIPS = ("needs a ROCm GPU the HIP kernel serves", "the digests are of gfx1032's code")


def load_json(path: Path) -> Dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def last_lines(path: Path, n: int = 3) -> str:
    return " | ".join(line.strip() for line in text(path).splitlines()[-n:] if line.strip())


def crashed(rc: Optional[int]) -> bool:
    """A status no program of the checks gives by itself: Windows' for a
    process that died (over 255; negative elsewhere), or abort()'s."""
    return rc is not None and (rc > 255 or rc < 0 or rc == ABORT_STATUS)


def read_dq(d: Path, rc: int, part: Dict) -> Dict:
    """dq_bins.py card's reading in its --out `d`, and its verdict by its own
    rule and exits (its README, "The card check", at 79c2da0e). `part` is
    the runner's record of the part: "pytest_seen", when its poll first saw
    the tests' pytest run (pytest_locked.py starts it once it holds the
    machine's lock).
    - 0: its decision, `adopt_new`; an adoption whose tests skipped for want
      of the card (CARD_SKIPS) gives no verdict.
    - 2: STOPPED when the user's programs held the card (THEIRS: in
      result.json's "ended", or, with no result.json, its console's line
      "not started, the card is the user's"); else NOT RUN, an ordinary end
      with no verdict: a refusal before the card (the run not stopped, a
      file missing, its folder not empty, the layouts, a part that would
      not wait for every launch, an index out of bounds on the host:
      result.json's `bounds`), a refusal on the card before the launch in
      question (a part's refused.json: a launch out of bounds, a process in
      another mode, a compiled kernel's shared memory short, a checkout
      changed under it), or same_code.py with no reading.
    - 3: no verdict, beside its line of the launch bound in card.log; else a
      fault (abort()'s status).
    - 4 takes every status of its tests' but 0 (result.json's tests.rc): 1
      with a failure in their summary is its rejection; 124, their cut at
      --cut-min, gives no verdict only when it fell while they waited for
      the lock, no pytest of theirs having run, and is a fault otherwise
      (they take about 20 s, so they may have hung on the card); a crash's
      status is a fault; any other status is none of its ends."""
    r = load_json(d / "result.json")
    tests = text(d / "tests.log")
    summary = [line.strip("= ") for line in tests.splitlines() if re.search(r"\d+ (passed|failed|error)", line)]
    skipped = [line.strip() for line in tests.splitlines()
               if line.startswith("SKIPPED") and any(why in line for why in CARD_SKIPS)]
    tests_rc = (r.get("tests") or {}).get("rc")
    waited = LOCK_WAIT in tests
    bounds = r.get("bounds") or {}
    out = {"ended": r.get("ended"), "same_code": r.get("same_code"), "tests": r.get("tests"),
           "timing": r.get("timing"), "conditions": r.get("conditions"), "adopt_new": r.get("adopt_new"),
           "rows_of_67_better_still": r.get("pad3_better_than_new"), "waits": r.get("waits"),
           "bounds": {k: bounds.get(k) for k in ("launches", "checks", "violations", "refused")} if bounds else None,
           "bounds_on_the_card": r.get("bounds_on_the_card"),
           "refused": {g: load_json(d / g / "refused.json").get("why") for g in GUARD_DIRS
                       if (d / g / "refused.json").is_file()},
           "new_over_old_by_repeat": {shape: (s.get("new") or {}).get("over_old_by_repeat")
                                      for shape, s in (r.get("shapes") or {}).items()},
           "tests_summary": summary[-1] if summary else None, "tests_skipped_without_the_card": skipped,
           "tests_waited_for_the_pytest_lock": waited, "tests_pytest_seen": part.get("pytest_seen")}

    def verdict(v: str, why: str) -> Dict:
        out.update(verdict=v, why=why)
        return out

    if rc == 0 and isinstance(r.get("adopt_new"), bool):
        if r["adopt_new"] and skipped:
            return verdict("NO VERDICT", f"every condition holds, but the kernels' tests skipped without the card "
                                         f"({'; '.join(skipped)[:300]}, dq/tests.log): its first condition was "
                                         f"not read on the card")
        failed = [c for c, holds in (r.get("conditions") or {}).items() if not holds]
        return verdict("ADOPT", "every condition of its rule holds") if r["adopt_new"] else \
            verdict("DO NOT ADOPT", f"conditions not met: {failed}")
    if rc == 2:
        console = d.parent / "dq.log"
        if THEIRS in (r.get("ended") or "") or (not r and any(
                line.startswith(f"not started, {THEIRS}") for line in text(console).splitlines())):
            return verdict("STOPPED", f"it stopped, or did not start, because {THEIRS}: "
                                      f"{r.get('ended') or last_lines(console)}")
        return verdict("NOT RUN", r.get("ended") or last_lines(console))
    if rc == 3:
        if BOUND_LINE in text(d / "card.log"):
            return verdict("NO VERDICT", "the launch bound stopped the timing (dq/card.log)")
        return verdict("FAULT", f"it ended 3 with no line of its launch bound in dq/card.log: its timing's worker "
                                f"ended with abort()'s status ({r.get('ended')})")
    if rc == 4:
        if tests_rc == 1 and summary and re.search(r"\d+ (failed|error)", summary[-1]):
            return verdict("DO NOT ADOPT", f"the kernels' tests failed ({summary[-1]}, dq/tests.log); the timing "
                                           f"was not run")
        if tests_rc == 124:
            if part.get("pytest_seen"):
                return verdict("FAULT", f"the kernels' tests ran from {part['pytest_seen']} and were cut at "
                                        f"--cut-min (dq/tests.log): they take about 20 s, so they may have hung "
                                        f"on the card")
            if waited:
                return verdict("NO VERDICT", "the kernels' tests were cut at --cut-min while they waited for the "
                                             "machine's pytest lock, no pytest of theirs having run (dq/tests.log)")
            return verdict("FAULT", "the kernels' tests were cut at --cut-min with no wait for the machine's pytest "
                                    "lock (dq/tests.log): they may have hung on the card")
        if crashed(tests_rc):
            return verdict("FAULT", f"the kernels' tests ended with status {tests_rc}, a crash's (dq/tests.log)")
        return verdict("NOT READ", f"the kernels' tests ended rc={tests_rc}, which is not their failure "
                                   f"(dq/tests.log: {summary[-1] if summary else last_lines(d / 'tests.log')})")
    return verdict("NOT READ", f"it ended rc={rc}: {r.get('ended') or last_lines(d.parent / 'dq.log')}")


def read_fp16(d: Path, rc: int, part: Dict) -> Dict:
    """one_group_both_ways.py's reading in its --out `d` (its README, "The
    decision rule"), and its decision. Its exits are 0 (measured) and 2 (not
    run: STOPPED when its console says the user's programs held the card,
    "not started, the card is the user's" or "stopped (<why>)"); 3 is
    abort()'s status, a fault."""
    r = load_json(d / "result.json")
    dec, takes = r.get("decision") or {}, r.get("takes") or []
    out = {k: dec.get(k) for k in ("exact", "speed", "time_saved", "seconds_old", "seconds_new",
                                   "seconds_within_a_way", "loss_and_sums_the_same",
                                   "differ_where_the_old_way_repeats", "differ_wider_than_the_old_way",
                                   "token_row_wider_than_its_bar", "own_mb", "peak_allocated_mb",
                                   "peak_reserved_mb")}
    out["group"] = {k: takes[0].get(k) for k in ("chunk", "group", "game_sides", "decisions", "time_steps")} \
        if takes else None
    if rc == 0 and dec.get("decision") in DECISIONS:
        out.update(verdict=dec["decision"], why=f"exact: {dec.get('exact')}; speed: {dec.get('speed')}")
    elif rc == 2:
        theirs = any(line.startswith((f"not started, {THEIRS}", "stopped ("))
                     for line in text(d.parent / "fp16.log").splitlines())
        out.update(verdict="STOPPED" if theirs else "NOT RUN", why=last_lines(d.parent / "fp16.log"))
    elif crashed(rc):
        out.update(verdict="FAULT", why=f"it ended with status {rc}, a crash's: {last_lines(d.parent / 'fp16.log')}")
    else:
        out.update(verdict="NOT READ", why=f"it ended rc={rc}: {last_lines(d.parent / 'fp16.log')}")
    return out
