"""run_pause_c.py: pause C of 2026-12-19 (README.md in this folder, its
registration's detail): two card checks, one after the other, each from
its own branch's worktree, run once the teaching has stopped at a step's
edge for departure 12's move, on a STOP file of the pause's own, and
before it is started again on its new pin. It never writes in the run's
folder, nor in either check's worktree. Start it detached
(launch_pause_c.ps1) and wait for ENDED in --out: a runner killed
mid-part leaves its check running unwatched.

    set HIP_VISIBLE_DEVICES=1
    <.venv>/python training/metrics/pause_c_20261219/run_pause_c.py --out C:/Users/<you>/wesnoth_runs/pause_c_20261219
    <.venv>/python training/metrics/pause_c_20261219/run_pause_c.py --check-relaunch --out <the same>

In order, each part only if the one before it neither faulted nor ended
in a way none of its own (readings.py, NOT READ):
1. the checks (checks.py, preflight): the pause's own STOP file in the
   run's folder, no LAUNCH_WAIT nor LEG_OPEN there, no tool of the run
   alive, no display reset nor start of the display driver in the last
   hour, each check's worktree at its commit and clean, the wheel. Once
   they pass, runner.log says that the pause's --pause-min start, and by
   when CARD_DONE must stand;
2. dq: the dq kernel's padded bins (dq_bins.py card, fix/dq-bins-padding
   at bf8a1577), whose timing waits at copies only;
3. fp16: the trunk's float16 copy (one_group_both_ways.py,
   feature/fp16-trunk-weights at 1b213ef2), every launch waited for;
4. CARD_DONE in --out once the last check's processes are gone: nothing
   of the pause is on the card from here on. Then the reads of Windows
   after it, results.json, summary.txt and ENDED.

Each check runs as it would by hand, in its own worktree with the ROCm
venv, with its own guards, cuts and decision rule. This runner waits for
the card before each (the checks' own level), bounds each (its tools'
cuts, and its own reads of Windows and git at their timeouts:
`Part.overhead_min`), reads Windows for display resets and starts of the
display driver before, after and between them, reads each check's end
(readings.py), and records. The machine is kept awake while it lives (the
chain's request ends with the chain).

A fault ends the pause at once: a check's exit 5; a display reset or a
start of the display driver since the part began, or since the pause
began when read between parts or after the last; a HIP error in a part's
logs; a check ended by a crash (a status over 255), cut at the runner's
bound (its own cuts should have ended it first), or whose end readings.py
reads as a fault (its tests', or its worker's, crash or hang). FAULT in
--out says what happened. A part whose launches are not all waited for
(dq) leaves OPEN in --out while it runs; an end of it that is not
ordinary is recorded in NOT_ORDINARY. Either means LAUNCH_WAIT in the
run's folder before the teaching goes on: `--check-relaunch` says so. A
file ABORT in --out stops the pause.

Exit status: 0 each part asked gave its decision (ADOPT, OPEN or DO NOT
ADOPT); 2 not started, or stopped by ABORT, the user's programs, the
pause's length or a change in the run's folder; 3 a part gave no decision
(summary.txt says why); 5 a fault. --check-relaunch: 0 the teaching may
start again, 4 not yet (it prints why and what to do).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import checks  # noqa: E402
from readings import DECISIONS, last_lines, read_dq, read_fp16, text  # noqa: E402
from scripts.gpu_yield import GpuYield, tree_pids  # noqa: E402
from scripts.local_machine import (  # noqa: E402
    ToolStopped, display_driver_starts_since, display_resets_since, keep_awake, log, run_tool,
)

HOME = Path.home()
RUN = HOME / "wesnoth_runs" / "large_network" / "teaching"
GAMES_RUN = HOME / "wesnoth_runs" / "simple_loop"
ROCM = HOME / "venvs" / "wesnoth_rocm" / "Scripts" / "python.exe"
ROUNDS = ("609", "1027")                 # the teaching's games (its command: --rounds 609 1027)
# The card is the user's while another program uses 25% of an engine or holds 3,600 MB: the checks' own
# level (training/metrics/wait_cause_20261216/two_steps_both_ways.py, OTHERS_MB), which each reads again.
ENGINE_PCT, LEVEL_MB = 25.0, 3600.0
DQ_CUT_MIN = 20.0                        # dq_bins.py card's --cut-min (its default), for each of its 3 parts
FP16_CUTS_MIN = (15.0, 6.0, 6.0)         # one_group_both_ways.py's CUT_MIN: paired, old, new
# A check's time beyond its tools' cuts, at most: every query of Windows and of git it makes runs to its
# timeout (scripts/local_machine.py and scripts/gpu_yield.py, as both checks' worktrees hold them). Before its
# first part: its loading and torch's (2 min), its process list (a query of 120 s) and the card's counters (two
# of 60 s).
START_MIN = 6.0
# Each of its parts: run_tool's two git calls (30 s each) and, at a cut, the kill's two graces of 10 s.
PART_MIN = 1.5
# A part on the card besides: the last poll of the card's counters, which may pass the cut (two queries of
# 60 s), and the reads of the display resets after it (two queries of 120 s).
CARD_PART_MIN = PART_MIN + 2.0 + 4.0
DRIVER_READ_MIN = 2.0                    # the read of the driver's starts after a part (one query of 120 s)
# dq: same_code.py (no card), then the tests and the timing; fp16: three parts on the card, each read for both.
DQ_OVERHEAD_MIN = START_MIN + PART_MIN + 2 * CARD_PART_MIN                    # 22.5
FP16_OVERHEAD_MIN = START_MIN + 3 * (CARD_PART_MIN + DRIVER_READ_MIN)         # 34.5
PAUSE_MIN = 150.0                        # the whole pause from the checks' end: both checks' bounds (144 min)
# CARD_DONE stands by --pause-min and this after the checks' end: a check starts only with its bound left and is
# killed at it (the kill's graces: 20 s), and the last one's end writes CARD_DONE at once; an earlier one's end
# is read in at most 6.5 min (SETTLE_S, a strict read of the resets, two queries of 120 s, and one of the
# driver's starts) before the pause stops on a fault and writes it.
LATE_MIN = 10.0
SETTLE_S = 10.0                          # after a part, before the resets are read
POLL_S = 15.0                            # how often a part's run is asked about ABORT
# A HIP error's text: torch's, the runtime's names of its statuses, the project's own kernels' (check_hip in
# wesnoth_ai/hip_kernels.py: "<call> returned hipError <n>"). Not a bare "hipError <n>": dq_bins.py writes that
# in card.log for an occupancy that could not be read, which is no fault.
FAULT_TEXT = re.compile(r"HIP error|returned hipError|hipError(?!NotReady|Success)\w+|Memory access fault|"
                        r"HSA_STATUS_ERROR|launch failure|illegal (memory )?address", re.IGNORECASE)
# What the session does with each part's verdict (README.md, "What the session does").
NEXT = {"ADOPT": "may go into departure 13's pin move",
        "OPEN": "run once more, in a pause of its own; open twice, it stays out of departure 13",
        "DO NOT ADOPT": "stays out of departure 13; the reading is recorded with its cause",
        "NO VERDICT": "stays out of departure 13 until a check gives one; its log is read before a new run",
        "NOT RUN": "run in a later pause", "NOT STARTED": "run in a later pause",
        "STOPPED": "run in a later pause", "NOT READ": "stays out of departure 13; its end is read first",
        "FAULT": "LAUNCH_WAIT in the run's folder, then the card checked and the cause found"}


class Fault(Exception):
    """The card faulted, or may have: the pause ends here."""


class Halted(Exception):
    """The pause stops without a fault: ABORT, the user's programs, the
    pause's length, or the run's folder changed."""


@dataclass(frozen=True)
class Part:
    """One check: its branch's worktree at its commit, its program, its
    arguments before --run and after --out, its tools' cuts, its time
    beyond them at most, and how its end is read (readings.py)."""
    name: str                            # its folder in --out (the check's own --out) and its log, <name>.log
    branch: str
    commit: str
    worktree: Path
    script: str                          # in the worktree
    head: Tuple[str, ...]
    tail: Tuple[str, ...]
    cuts_min: Tuple[float, ...]
    overhead_min: float
    copies_only: bool                    # some of its launches wait at copies only: OPEN while it runs
    read: Callable[[Path, int, Dict], Dict]

    @property
    def bound_min(self) -> float:
        return sum(self.cuts_min) + self.overhead_min

    def argv(self, run: Path, out: Path) -> List[str]:
        return [self.script, *self.head, "--run", str(run), "--out", str(out / self.name), *self.tail]


def registered_parts(dq: Path, fp16: Path, games_run: Path) -> Dict[str, Part]:
    """The two checks as registered, in their order (README.md, "What
    runs")."""
    group = dq / "training" / "metrics" / "dq_bins_20261218" / "step3880"      # its build's output, committed
    return {
        "dq": Part(name="dq", branch="fix/dq-bins-padding", commit="bf8a1577", worktree=dq,
                   script="training/metrics/dq_bins_20261218/dq_bins.py", head=("card",),
                   tail=("--group-dir", str(group), "--cut-min", f"{DQ_CUT_MIN:g}"), cuts_min=(DQ_CUT_MIN,) * 3,
                   overhead_min=DQ_OVERHEAD_MIN, copies_only=True, read=read_dq),
        "fp16": Part(name="fp16", branch="feature/fp16-trunk-weights", commit="1b213ef2", worktree=fp16,
                     script="training/metrics/fp16_weights_20261218/one_group_both_ways.py", head=(),
                     tail=("--games-run", str(games_run), "--rounds", *ROUNDS), cuts_min=FP16_CUTS_MIN,
                     overhead_min=FP16_OVERHEAD_MIN, copies_only=False, read=read_fp16)}


def pytest_running() -> bool:
    """Whether a pytest runs under this process: pytest_locked.py starts its
    `python -m pytest` once it holds the machine's lock."""
    import psutil
    me = os.getpid()
    for pid in tree_pids(me) - {me}:
        try:
            line = psutil.Process(pid).cmdline()
        except (psutil.Error, OSError):
            continue
        if any(a == "-m" and b == "pytest" for a, b in zip(line, line[1:])):
            return True
    return False


class Pause:
    def __init__(self, a: argparse.Namespace, parts: List[Part]):
        self.a, self.out, self.parts = a, a.out, parts
        self.results: Dict = {"registration": "training/metrics/pause_c_20261219/README.md",
                              "started": time.strftime("%Y-%m-%d %H:%M:%S"), "pause_min": a.pause_min,
                              "parts": {p.name: {"branch": p.branch, "commit": p.commit, "worktree": str(p.worktree),
                                                 "bound_min": p.bound_min, "verdict": "NOT STARTED", "why": None}
                                        for p in parts},
                              "not_ordinary": []}
        self.begun, self.begun_epoch = time.monotonic(), time.time()
        self.running: Optional[Dict] = None       # the record of the part whose check runs

    def note(self, msg: str) -> None:
        log(self.out, msg)

    # ---- the card ------------------------------------------------------------
    def theirs(self) -> Optional[str]:
        policy = GpuYield(threshold=ENGINE_PCT, memory_mb=LEVEL_MB)
        why = policy.busy_now(tree_pids(os.getpid()))
        if why:                                   # a tool that has just ended may not have left the counters yet
            time.sleep(10)
            why = policy.busy_now(tree_pids(os.getpid()))
        return why

    def left_min(self) -> float:
        """Minutes left of the pause (--pause-min from the checks' end)."""
        return self.a.pause_min - (time.monotonic() - self.begun) / 60.0

    def recheck(self, what: str) -> None:
        """The run's folder as the checks found it, no tool of the run or of
        another job alive, and no display reset nor start of the driver
        since the pause began."""
        problems = checks.run_problems(self.a.run) + [f"alive: {x}" for x in checks.tools_alive()]
        if problems:
            raise Halted(f"{what}: {'; '.join(problems)}")
        history = checks.card_history(self.begun_epoch)
        if history["display_resets"] > 0 or history["driver_starts"] > 0:
            raise Fault(f"{what}: {history['why']} since the pause began")
        if history["why"]:                        # a count that could not be read: nothing more is started
            raise Halted(f"{what}: {history['why']}")

    def wait_for_card(self, part: Part) -> None:
        """Returns once the run's folder and processes are as the checks
        found them, the card is free of the user's programs and the pause
        has the part's bound left after that reading; else Halted."""
        self.recheck(f"{part.name}: not started")
        begun = time.monotonic()
        while True:
            why = self.theirs()
            if (self.out / "ABORT").exists():
                raise Halted(f"{part.name}: not started, an ABORT file")
            if self.left_min() < part.bound_min:
                raise Halted(f"{part.name}: not started, {self.left_min():.0f} min left of the pause where its "
                             f"bound needs {part.bound_min:g}")
            if not why:
                return
            if time.monotonic() - begun >= 60 * self.a.card_wait_min:
                raise Halted(f"{part.name}: not started, the card is the user's after {self.a.card_wait_min:g} "
                             f"min ({why})")
            self.note(f"{part.name}: waiting, the card is the user's ({why})")
            time.sleep(30)

    def poll(self) -> Optional[str]:
        """During a part: ABORT, and the first sight of a pytest under the
        runner (a check's tests running, past the machine's lock:
        readings.read_dq). The user's programs are the check's own to read
        (each stops itself, exit 2)."""
        if self.running is not None and "pytest_seen" not in self.running and pytest_running():
            self.running["pytest_seen"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self.note(f"a pytest of the check's runs (from {self.running['pytest_seen']})")
        return "an ABORT file" if (self.out / "ABORT").exists() else None

    def not_ordinary(self, why: str) -> None:
        self.results["not_ordinary"].append(why)
        with open(self.out / checks.NOT_ORDINARY, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {why}\n")
        self.note(f"NOT ORDINARY: {why}")

    def tool(self, part: Part, last: bool) -> Dict:
        """One check (run_tool, in its worktree, with the ROCm venv), then
        CARD_DONE if it is the `last`, then the fault checks over its console
        and its own logs once it has ended, whatever ended it, then its
        reading (`Part.read`). A check whose launches are not all waited for
        has OPEN in --out while it runs; it is removed once its end is read,
        and an end not read as ordinary is recorded (`not_ordinary`):
        ordinary is one of the check's own ends (a verdict but FAULT or NOT
        READ), or a stop of this runner's (ABORT), with no display reset, no
        start of the driver and no HIP error."""
        t0 = time.time()
        res = self.results["parts"][part.name]
        res["started"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0))
        if part.copies_only:
            tmp = self.out / (checks.OPEN + ".tmp")
            tmp.write_text(f"{res['started']}\n{part.name}: {part.branch} at {part.commit}, its timing waiting at "
                           f"copies only\n", encoding="utf-8")
            os.replace(tmp, self.out / checks.OPEN)
        bad: Optional[str] = f"{part.name} ended in a way the runner did not read"
        try:
            rc, stopped = None, None
            self.running = res
            try:
                rc = run_tool(self.out, part.name, part.argv(self.a.run, self.out), f"{part.name}.log",
                              part.bound_min, str(self.a.python), poll=self.poll, poll_s=POLL_S, cwd=part.worktree,
                              serialize=True)
            except ToolStopped as e:
                stopped = e
            finally:
                self.running = None
            res["rc"], res["seconds"] = rc, time.time() - t0
            if last:
                self.card_done()                  # its processes are gone: the reads below are of Windows and files
            time.sleep(SETTLE_S)
            resets = display_resets_since(t0, strict=True)
            if resets:
                bad = f"{part.name}: {resets} display reset(s) since it began (-1: the count could not be read)"
                raise Fault(bad)
            starts = display_driver_starts_since(t0)
            if starts > 0:
                bad = f"{part.name}: the display driver was started {starts} time(s) since it began"
                raise Fault(bad)
            for p in [self.out / f"{part.name}.log"] + sorted((self.out / part.name).glob("*.log")):
                for line in text(p).splitlines():
                    # The runtime's own log lines (":3:...") name statuses like hipErrorNotReady as answers.
                    if not line.startswith(":") and FAULT_TEXT.search(line):
                        bad = f"{part.name}: {p.name} names a HIP error: {line.strip()[:300]}"
                        raise Fault(bad)
            if stopped is not None:
                bad = None                        # read: the runner stopped it, nothing faulted
                raise Halted(f"{part.name}: stopped, {stopped}")
            if rc > 255 or rc < 0:
                bad = f"{part.name}: the check ended with status {rc} (a crash)"
                raise Fault(bad)
            if rc == 124:
                bad = (f"{part.name}: past the runner's bound of {part.bound_min:g} min, which the check's own cuts "
                       f"should have ended first: it may have hung")
                raise Fault(bad)
            if rc == 5:
                bad = f"{part.name}: the check's own fault (exit 5): {last_lines(self.out / f'{part.name}.log')}"
                raise Fault(bad)
            reading = part.read(self.out / part.name, rc, res)
            if reading["verdict"] == "FAULT":
                res.update(reading)
                bad = f"{part.name}: {reading['why']}"
                raise Fault(bad)
            bad = f"{part.name}: {reading['why']}" if reading["verdict"] == "NOT READ" else None
            self.note(f"{part.name}: ended rc={rc} in {time.time() - t0:.0f} s, no display reset, no driver start")
            return reading
        except (Fault, Halted):
            raise
        except BaseException as e:
            bad = f"{part.name}: the runner's own error while the check ran ({type(e).__name__}: {e})"
            raise
        finally:
            if part.copies_only:
                if bad:
                    self.not_ordinary(bad)
                (self.out / checks.OPEN).unlink(missing_ok=True)

    def run_part(self, part: Part, last: bool) -> None:
        res = self.results["parts"][part.name]
        try:
            self.wait_for_card(part)
        except (Fault, Halted) as e:
            res["why"] = str(e)
            raise
        try:
            reading = self.tool(part, last)
        except Fault as e:
            res.update(verdict="FAULT", why=str(e))
            raise
        except Halted as e:
            res.update(verdict="STOPPED", why=str(e))
            raise
        res.update(reading)
        self.note(f"{part.name}: {res['verdict']} ({res['why']})")

    def after_parts(self) -> None:
        """The whole pause read once more after the last part, its waits and
        the gaps between parts included. A count that cannot be read is
        recorded: each part's own reading was strict."""
        history = checks.card_history(self.begun_epoch)
        self.results["card_since_the_pause_began"] = history
        if history["display_resets"] > 0 or history["driver_starts"] > 0:
            raise Fault(f"after the last part: {history['why']} since the pause began")
        if history["why"]:
            self.note(f"after the last part: {history['why']}")

    # ---- the whole -----------------------------------------------------------
    def card_done(self) -> None:
        """CARD_DONE: nothing of the pause holds the card from here on.
        Written once."""
        if (self.out / checks.CARD_DONE).exists():
            return
        left = sorted(tree_pids(os.getpid()) - {os.getpid()})
        text_ = (f"{time.strftime('%Y-%m-%d %H:%M:%S')} the pause has let the card go"
                 + (f"; processes still in the runner's tree: {left}" if left else ""))
        (self.out / checks.CARD_DONE).write_text(text_ + "\n", encoding="utf-8")
        self.note(text_)

    def summary_lines(self) -> List[str]:
        r = self.results
        lines = [f"pause C, {r['started']} to {r['ended']}: exit {r['exit']} ({r['why']})"]
        for name, p in r["parts"].items():
            took = f", rc={p.get('rc')} in {p['seconds']:.0f} s" if p.get("seconds") is not None else ""
            lines.append(f"{name} ({p['branch']} at {p['commit']}{took}): {p['verdict']}: {p['why']}. "
                         f"Next: {NEXT[p['verdict']]}")
            if name == "dq" and p.get("new_over_old_by_repeat"):
                lines.append(f"  dq: rows of 65 over rows of 64, by repeat: {p['new_over_old_by_repeat']}; "
                             f"rows of 67 better still: {p.get('rows_of_67_better_still')}; "
                             f"tests: {p.get('tests_summary')}")
            if name == "fp16" and p.get("seconds_old") is not None:
                lines.append(f"  fp16: seconds a take old {p['seconds_old']:.2f}, new {p['seconds_new']:.2f} "
                             f"({100 * p['time_saved']:+.1f}% saved; takes of one way within "
                             f"{p['seconds_within_a_way']:.2f} s); own_mb {p.get('own_mb')}; torch's peak "
                             f"allocated {p.get('peak_allocated_mb')}; group {p.get('group')}")
        marks = [m for m in (checks.FAULT, checks.NOT_ORDINARY, checks.OPEN) if (self.out / m).is_file()]
        lines.append(f"LAUNCH_WAIT before the teaching goes on: {', '.join(marks)} in {self.out} "
                     f"(--check-relaunch prints its text)" if marks else
                     "Nothing of this pause asks for LAUNCH_WAIT (--check-relaunch before the STOP file goes)")
        return lines

    def finish(self, code: int, why: str) -> int:
        self.results.update({"ended": time.strftime("%Y-%m-%d %H:%M:%S"), "exit": code, "why": why})
        for p in self.results["parts"].values():
            if p["why"] is None:
                p["why"] = "the pause ended before it"
        (self.out / "results.json").write_text(json.dumps(self.results, indent=1, default=str) + "\n",
                                               encoding="utf-8")
        lines = self.summary_lines()
        (self.out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for line in lines:
            self.note(line)
        (self.out / checks.ENDED).write_text(f"{code} {why}\n", encoding="utf-8")
        return code

    def run(self) -> int:
        try:
            pre = checks.preflight(self.a.run, self.a.python, self.a.games_run,
                                   [(p.name, p.worktree, p.commit) for p in self.parts])
        except Exception as e:                    # a git or a Windows query that did not answer: nothing started
            pre = {"refused": f"the checks before the pause failed ({type(e).__name__}: {e})"}
        self.results["preflight"] = pre
        (self.out / "preflight.json").write_text(json.dumps(pre, indent=1) + "\n", encoding="utf-8")
        if pre["refused"]:
            return self.finish(2, f"not started: {pre['refused']}")
        self.begun, self.begun_epoch = time.monotonic(), time.time()
        late = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.begun_epoch + 60 * (self.a.pause_min + LATE_MIN)))
        self.note(f"the checks passed: the pause's {self.a.pause_min:g} minutes start now. No CARD_DONE by {late}: "
                  f"treat the pause as faulted (README.md, 'The bound')")
        code, why = None, "read"
        try:
            for i, part in enumerate(self.parts):
                self.run_part(part, last=i == len(self.parts) - 1)
                if self.results["parts"][part.name]["verdict"] == "NOT READ":
                    # An end none of the check's own: nothing more runs on the card (README.md, "Stops").
                    for later in self.parts[i + 1:]:
                        self.results["parts"][later.name]["why"] = f"not started: {part.name}'s end was not read"
                    self.card_done()
                    break
            time.sleep(SETTLE_S)
            self.after_parts()
        except Fault as e:
            (self.out / checks.FAULT).write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {e}\n", encoding="utf-8")
            code, why = 5, f"FAULT: {e}"
            self.note(why)
        except Halted as e:
            code, why = 2, f"stopped: {e}"
        except Exception as e:                    # the runner's own error: its readings so far are kept
            import traceback
            self.note(traceback.format_exc())
            code, why = 3, f"the runner failed: {e!r}"
        finally:
            self.card_done()
        if code is None:
            unread = [n for n, p in self.results["parts"].items() if p["verdict"] not in DECISIONS]
            code, why = (3, f"parts with no decision: {', '.join(unread)}") if unread else (0, "read")
            if self.results["not_ordinary"]:
                why += ", with an end not read as ordinary (NOT_ORDINARY: LAUNCH_WAIT before the teaching)"
        return self.finish(code, why)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=HOME / "wesnoth_runs" / "pause_c_20261219")
    ap.add_argument("--run", type=Path, default=RUN, help="the teaching's folder (read only)")
    ap.add_argument("--games-run", type=Path, default=GAMES_RUN, help="the simple loop's folder (read only)")
    ap.add_argument("--python", type=Path, default=ROCM, help="the ROCm venv's interpreter, which runs the checks")
    ap.add_argument("--dq-worktree", type=Path, default=HOME / "wt" / "dq")
    ap.add_argument("--fp16-worktree", type=Path, default=HOME / "wt" / "fp16")
    ap.add_argument("--parts", nargs="+", choices=("dq", "fp16"), default=["dq", "fp16"],
                    help="which checks (always run in the registered order: dq, then fp16)")
    ap.add_argument("--card-wait-min", type=float, default=10.0,
                    help="how long a part waits for the user's programs to leave the card")
    ap.add_argument("--pause-min", type=float, default=PAUSE_MIN,
                    help="the pause's length from the checks' end: a part whose bound does not fit in what is "
                         "left does not start")
    ap.add_argument("--check-relaunch", action="store_true",
                    help="say whether the teaching may start again after the pause in --out (exit 0), or what "
                         "stands first (exit 4); runs nothing")
    a = ap.parse_args(argv)
    if a.check_relaunch:
        blockers = checks.relaunch_check(a.out, a.run)
        for line in blockers or ["clear: nothing of pause C stands before the teaching starts again (its "
                                 "relaunch on departure 12's pin is the run's session's)"]:
            print(line, flush=True)
        return 4 if blockers else 0
    parts = registered_parts(a.dq_worktree, a.fp16_worktree, a.games_run)
    for where in (a.run, a.dq_worktree, a.fp16_worktree):
        if a.out.resolve().is_relative_to(where.resolve()):
            ap.error(f"--out lies in {where}, which the pause reads only")
    why = checks.prepare_out(a.out)
    if why:
        ap.error(why)
    # The checks' waits are their own (run_tool's tool_env, in each); nothing of the runtime's log from outside.
    for k in [k for k in os.environ if k.startswith("AMD_LOG")]:
        log(a.out, f"{k}={os.environ.pop(k)} was set in the runner's environment: removed")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"   # the checks write no bytecode in their worktrees
    checks.set_priority()                         # below normal, as the run's runner: the checks inherit the class
    keep_awake()                                  # the chain's request ended with the chain
    return Pause(a, [parts[n] for n in parts if n in a.parts]).run()


if __name__ == "__main__":
    raise SystemExit(main())
