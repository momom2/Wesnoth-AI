"""run_pause_c.py: pause C of 2026-12-19 (README.md in this folder, its
registration's detail): two card checks, one after the other, each from its
own branch's worktree, in the stop the teaching makes for departure 12's
move. Every part on the card waits for every launch
(AMD_SERIALIZE_KERNEL=3). It never writes in the run's folder nor in either
check's worktree, and reads nothing of the run's pinned worktree. Start it
detached (launch_pause_c.ps1) and wait for CARD_DONE, then ENDED, in --out:
a runner killed mid-part leaves its check running unwatched.

    set HIP_VISIBLE_DEVICES=1
    <.venv>/python training/metrics/pause_c_20261219/run_pause_c.py --out C:/Users/<you>/wesnoth_runs/pause_c_20261219
    <.venv>/python training/metrics/pause_c_20261219/run_pause_c.py --check-relaunch --out <the same>

In order (README.md, "What runs, in order"), each step only if the one
before it neither faulted nor ended in a way none of its own (NOT READ):
1. the checks before the pause (checks.preflight);
2. the card free of the user's programs (checks.card_theirs, which takes
   counters it cannot read for theirs), else the pause ends at once (exit
   2, nothing ran);
3. the card probe (card_probe.py), else the pause ends before any check;
4. dq (dq_bins.py card, fix/dq-serialized at 79c2da0e), cut at 14 minutes,
   ended at once if its kernels' tests skip for want of the card;
5. fp16 (one_group_both_ways.py, feature/fp16-trunk-weights at 1b213ef2),
   started only with 20 minutes of the pause left, cut at what is left;
6. CARD_DONE once no process of the pause is alive, within --pause-min
   (36) minutes of the runner's start; then one reading of Windows since
   the pause began, results.json, summary.txt and ENDED, within AFTER_MIN
   (2) more.

It reads the card's counters and Windows' display resets and starts of
the display driver before each part, watches a running part's processes
and logs (watch.py), cuts it, reads its end (readings.py) and records
(records.py). OPEN stands while a part runs on
the card; an end not read as ordinary goes to NOT_ORDINARY; a fault ends
the pause at once (FAULT, exit 5). Any of the three means LAUNCH_WAIT
before the teaching goes on (README.md, "Stops"). A file ABORT in --out
stops the pause.

Exit status: 0 each part asked gave its decision (ADOPT, OPEN or DO NOT
ADOPT); 2 not started, the probe did not read right, or stopped; 3 a part
gave no decision; 5 a fault. --check-relaunch: 0 the teaching may start
again, 4 not yet (it prints why and what to do), 6 the card is not shown
to compute: relaunch nothing.
"""
from __future__ import annotations

import argparse
import json
import os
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
import records  # noqa: E402
import watch  # noqa: E402
from readings import DECISIONS, dq_sight, last_lines, read_dq, read_fp16  # noqa: E402
from scripts.local_machine import (  # noqa: E402
    ToolStopped, display_driver_starts_since, display_resets_since, keep_awake, log, run_tool,
)
from scripts.windows_api import answer_within  # noqa: E402
from watch import pytest_running  # noqa: E402  -- a name of this module's, which the tests stand in for

HOME = Path.home()
RUN = HOME / "wesnoth_runs" / "large_network" / "teaching"
GAMES_RUN = HOME / "wesnoth_runs" / "simple_loop"
ROCM = HOME / "venvs" / "wesnoth_rocm" / "Scripts" / "python.exe"
ROUNDS = ("609", "1027")                 # the teaching's games (its command: --rounds 609 1027)
# The bound (README.md, "The bound"). The run's session relaunches at most 45 minutes after its "stopped"
# (condition 5): the pause launched within 4 of it, CARD_DONE within PAUSE_MIN of the launch, ENDED within AFTER_MIN
# more, then the relaunch check, its counters and its probe included, within RELAUNCH_MIN: 4 + 36 + 2 + 3.
PAUSE_MIN = 36.0
AFTER_MIN = checks.AFTER_CARD_DONE_S / 60.0
RELAUNCH_MIN = 3.0                       # 2 x checks.COUNTERS_TIMEOUT_S, PROBE_TIMEOUT_S, its kill's graces, the lists
SETTLE_S = 10.0                          # after a part, before the resets are read
# The one reading of Windows after CARD_DONE is given up past this: with SETTLE_S before it and 10 s for the
# records after it, ENDED stands within AFTER_MIN of CARD_DONE. Windows answered it in 0.3 s on 2026-12-18.
AFTER_READ_S = checks.AFTER_CARD_DONE_S - SETTLE_S - 10.0
# A part is cut this much before what is left of the pause: run_tool's two git calls of at most 30 s each, made
# before its cut's clock starts (code_version, scripts/local_machine.py; subprocess.run's timeout, which holds
# while the real git under Git's cmd\git.exe launcher does not hang), kill_tree's two graces of 10 s, and
# SURVIVOR_WAIT_S, with 2 s for the process lists.
KILL_RESERVE_MIN = 1.5
SURVIVOR_WAIT_S = 8.0                    # a part's processes are given this long to be gone after its end
PROBE_MIN = (checks.PROBE_TIMEOUT_S + 2 * checks.PROBE_GRACE_S + SETTLE_S) / 60.0    # the probe, cut, ended, settled
DQ_CUT_MIN = 8.0                         # dq_bins.py card's --cut-min, for each of its 3 parts (1 min, 20 s, 2 to 3)
DQ_BOUND_MIN = 14.0                      # dq in all: about 5 minutes expected (its README, "Time on the card")
FP16_NEEDS_MIN = 20.0                    # fp16 starts with this much left: about 12 to 13 minutes expected
THEIRS_AGAIN_S = 10.0                    # the card's counters read again this much later when they say "the user's"
POLL_S = 2.0                             # how often a running part's processes, logs and ABORT are read


class Fault(Exception):
    """The card faulted, or may have: the pause ends here."""


class Halted(Exception):
    """The pause stops without a fault: ABORT, the user's programs, the
    pause's length, the run's folder or processes changed, or the probe
    before the checks did not read right."""


@dataclass(frozen=True)
class Part:
    """One check: its branch's worktree at its commit, its program, its
    arguments before --run and after --out, its bound, the least of the
    pause left for it to start, and how its end is read (readings.py)."""
    name: str                            # its folder in --out (the check's own --out) and its log, <name>.log
    branch: str
    commit: str
    worktree: Path
    script: str                          # in the worktree
    head: Tuple[str, ...]
    tail: Tuple[str, ...]
    bound_min: Optional[float]           # its cut; None: what is left of the pause (less KILL_RESERVE_MIN)
    needs_min: float
    read: Callable[[Path, Optional[int], Dict], Dict]      # rc None: ended by the runner on sight (`sight`)
    # What the poll reads in what the part's logs gained: a reason to end the part at once, its end NOT READ.
    sight: Optional[Callable[[str], Optional[str]]] = None

    def argv(self, run: Path, out: Path) -> List[str]:
        return [self.script, *self.head, "--run", str(run), "--out", str(out / self.name), *self.tail]


def registered_parts(dq: Path, fp16: Path, games_run: Path) -> Dict[str, Part]:
    """The two checks as registered, in their order (README.md, "What
    runs")."""
    group = dq / "training" / "metrics" / "dq_bins_20261218" / "step3880"      # its build's output, committed
    return {
        "dq": Part(name="dq", branch="fix/dq-serialized", commit="79c2da0e", worktree=dq,
                   script="training/metrics/dq_bins_20261218/dq_bins.py", head=("card",),
                   tail=("--group-dir", str(group), "--cut-min", f"{DQ_CUT_MIN:g}"), bound_min=DQ_BOUND_MIN,
                   needs_min=DQ_BOUND_MIN + KILL_RESERVE_MIN, read=read_dq, sight=dq_sight),
        "fp16": Part(name="fp16", branch="feature/fp16-trunk-weights", commit="1b213ef2", worktree=fp16,
                     script="training/metrics/fp16_weights_20261218/one_group_both_ways.py", head=(),
                     tail=("--games-run", str(games_run), "--rounds", *ROUNDS), bound_min=None,
                     needs_min=FP16_NEEDS_MIN, read=read_fp16)}


def clock(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


class Pause:
    def __init__(self, a: argparse.Namespace, parts: List[Part], begun: Optional[Tuple[float, float]] = None):
        """`begun`: the runner's start (monotonic, epoch seconds), from
        which the pause's bound counts; now when not given."""
        self.a, self.out, self.parts = a, a.out, parts
        self.begun, self.begun_epoch = begun or (time.monotonic(), time.time())
        done_by = self.begun_epoch + 60 * a.pause_min
        ended_by = done_by + 60 * AFTER_MIN
        self.results: Dict = {"registration": "training/metrics/pause_c_20261219/README.md",
                              "started": clock(self.begun_epoch), "pause_min": a.pause_min,
                              "card_done_by": clock(done_by), "ended_by": clock(ended_by),
                              "relaunch_checked_by": clock(ended_by + 60 * RELAUNCH_MIN), "probe_before": None,
                              "parts": {p.name: {"branch": p.branch, "commit": p.commit, "worktree": str(p.worktree),
                                                 "bound_min": p.bound_min, "needs_min": p.needs_min,
                                                 "verdict": "NOT STARTED", "why": None} for p in parts},
                              "not_ordinary": []}
        self.running: Optional[Dict] = None       # the record of the part whose check runs
        self.running_part: Optional[Part] = None
        self.seen: Dict[int, float] = {}          # each process a part started, seen under the runner: its start time
        self.before: Dict[int, float] = {}        # the processes under the runner as the part began: not the part's
        self.scanned: Dict[Path, int] = {}        # how far the poll has read each part's log
        self.folder = (str(self.out), self.out.as_posix())    # every process of a part names it
        self.windows_read = False

    def note(self, msg: str) -> None:
        log(self.out, msg)

    # ---- the card ------------------------------------------------------------
    def theirs(self) -> Optional[str]:
        """Why the card is the user's (checks.card_theirs, which takes
        counters it cannot read for theirs), read once more THEIRS_AGAIN_S
        later when the first reading says so (a tool that has just ended may
        not have left the counters yet); None when it is free."""
        why = checks.card_theirs()
        if why:
            time.sleep(THEIRS_AGAIN_S)
            why = checks.card_theirs()
        return why

    def left_min(self) -> float:
        """Minutes left of the pause (--pause-min from the runner's start)."""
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

    def minutes(self, part: Part) -> None:
        """Halted unless the part's minutes are left."""
        if self.left_min() < part.needs_min:
            raise Halted(f"{part.name}: not started, {self.left_min():.1f} min left of the pause's "
                         f"{self.a.pause_min:g} where it needs {part.needs_min:g}")

    def may_start(self, part: Part) -> None:
        """Returns when the part may start: its minutes left, read first with
        no query of Windows, then the run's folder and processes as the
        checks found them, no ABORT, the card free of the user's programs
        (`theirs`), and its minutes left again; else Halted (or Fault, for a
        reset since the pause began)."""
        self.minutes(part)
        self.recheck(f"{part.name}: not started")
        if (self.out / "ABORT").exists():
            raise Halted(f"{part.name}: not started, an ABORT file")
        why = self.theirs()
        if why:
            raise Halted(f"{part.name}: not started, the card is the user's ({why})")
        self.minutes(part)

    def more_after(self, i: int) -> bool:
        """Whether a part may still follow part i: one is asked, and its
        minutes are left. When none may, CARD_DONE is written as soon as
        part i's processes are gone."""
        return i + 1 < len(self.parts) and self.left_min() >= self.parts[i + 1].needs_min

    def part_logs(self, part: Part) -> List[Path]:
        return [self.out / f"{part.name}.log"] + sorted((self.out / part.name).glob("*.log"))

    def poll(self) -> Optional[str]:
        """During a part, every POLL_S: the processes under the runner that
        were not there as it began, recorded (`survivors`); the first sight
        of a pytest under the runner
        (a check's tests running, past the machine's lock: readings.read_dq);
        what the part's logs gained: a HIP error's text there ends the part
        at once (tool() reads it as a fault), and so does what the part's
        `sight` names (its end is NOT READ); and ABORT. The user's programs
        are the check's own to read (each stops itself, exit 2)."""
        part = self.running_part
        if self.running is not None and part is not None:
            now = watch.processes_under(os.getpid())
            self.seen.update({q: t for q, t in now.items() if self.before.get(q) != t})
            if "pytest_seen" not in self.running and pytest_running():
                self.running["pytest_seen"] = time.strftime("%Y-%m-%d %H:%M:%S")
                self.note(f"a pytest of the check's runs (from {self.running['pytest_seen']})")
            new = watch.gained(self.part_logs(part), self.scanned)
            hip = watch.hip_in(new)
            if hip:
                self.running["hip_seen"] = hip
                return f"{hip}: ended at once, a fault"
            sight = next(filter(None, (part.sight(text) for _, text in new)), None) if part.sight else None
            if sight:
                self.running["ended_on_sight"] = sight
                return f"{sight}: ended at once, its end not read as ordinary"
        return "an ABORT file" if (self.out / "ABORT").exists() else None

    def survivors(self) -> List[str]:
        """The processes of the pause's parts still alive (watch.survivors),
        given SURVIVOR_WAIT_S to be gone."""
        deadline = time.monotonic() + SURVIVOR_WAIT_S
        while True:
            alive = watch.survivors(self.seen, self.folder, checks.RUNNER)
            if not alive or time.monotonic() >= deadline:
                return alive
            time.sleep(1.0)

    def hold_open(self, what: str) -> None:
        tmp = self.out / (checks.OPEN + ".tmp")
        tmp.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n{what}, on the card\n", encoding="utf-8")
        os.replace(tmp, self.out / checks.OPEN)

    def not_ordinary(self, why: str) -> None:
        self.results["not_ordinary"].append(why)
        with open(self.out / checks.NOT_ORDINARY, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {why}\n")
        self.note(f"NOT ORDINARY: {why}")

    def fault(self, why: str) -> None:
        with open(self.out / checks.FAULT, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {why}\n")
        self.note(f"FAULT: {why}")

    def probe_before(self) -> None:
        """The card probe, once, before the first check (README.md, "The card
        probe"): a fresh process, OPEN standing while it runs. An end that
        may be the card's is a fault (`probe_fault`). Any other end but its
        reading right (a value that differs, or an error it named) goes to
        NOT_ORDINARY and stops the pause (Halted): the card did not compute,
        or the probe is broken. Windows' resets and starts of the driver
        since the pause began, which cover the probe, are read next: before
        dq when it read right (SETTLE_S after it), after CARD_DONE when not."""
        first = self.parts[0]
        if self.left_min() < PROBE_MIN + first.needs_min:
            why = (f"not started: {self.left_min():.1f} min left of the pause's {self.a.pause_min:g} where the probe "
                   f"and {first.name} need {PROBE_MIN + first.needs_min:.1f}")
            self.results["parts"][first.name]["why"] = why
            raise Halted(why)
        what = "the card probe before the checks"
        self.hold_open(what)
        bad: Optional[str] = f"{what} ended in a way the runner did not read"
        try:
            path = self.out / checks.BASELINE_PROBE_LOG
            probe = checks.run_probe(self.a.python, path)
            self.results["probe_before"] = probe
            self.seen.update(watch.start_times(probe.get("survivors") or []))     # CARD_DONE waits for them
            fault = watch.probe_fault(probe, path)
            if fault:
                bad = f"{what}: {fault}"
                raise Fault(bad)
            if probe["ok"]:
                bad = None
                self.note(f"the card probe read right in {probe['seconds']} s ({checks.BASELINE_PROBE_LOG})")
                time.sleep(SETTLE_S)              # a reset it caused is logged before the reads before dq
                return
            bad = f"{what}: {probe['why']}"
            raise Halted(f"{what} did not read right ({probe['why']}): the card did not compute, or the probe is "
                         f"broken. No check ran")
        except (Fault, Halted):
            raise
        except BaseException as e:
            bad = f"{what}: the runner's own error ({type(e).__name__}: {e})"
            raise
        finally:
            if bad:
                self.not_ordinary(bad)
            (self.out / checks.OPEN).unlink(missing_ok=True)

    def tool(self, part: Part, i: int) -> Dict:
        """One check (run_tool, in its worktree, with the ROCm venv, its
        processes and logs read at each poll), cut at its bound or at what is
        left of the pause less KILL_RESERVE_MIN, whichever is first. Once it
        has ended, whatever ended it: a fault if a process of it is still
        alive; then, if no part may follow it, CARD_DONE and Windows since
        the pause began (`windows_after`), else Windows since it began; a HIP
        error in its console and its own logs; then its reading (`Part.read`).
        OPEN stands in --out while it runs; it is removed once its end is
        read, and an end not read as ordinary is recorded (`not_ordinary`):
        ordinary is one of the check's own ends (a verdict but FAULT or NOT
        READ), or a stop of this runner's (ABORT), with no display reset, no
        start of the driver and no HIP error."""
        t0 = time.time()
        res = self.results["parts"][part.name]
        res["started"] = clock(t0)
        left = self.left_min() - KILL_RESERVE_MIN
        cut = left if part.bound_min is None else min(part.bound_min, left)
        res["cut_min"] = round(cut, 2)
        self.hold_open(f"{part.name}: {part.branch} at {part.commit}")
        bad: Optional[str] = f"{part.name} ended in a way the runner did not read"
        try:
            rc, stopped = None, None
            self.before = watch.processes_under(os.getpid())
            self.running, self.running_part = res, part
            try:
                rc = run_tool(self.out, part.name, part.argv(self.a.run, self.out), f"{part.name}.log", cut,
                              str(self.a.python), poll=self.poll, poll_s=POLL_S, cwd=part.worktree, serialize=True)
            except ToolStopped as e:
                stopped = e
            finally:
                self.running, self.running_part = None, None
            res["rc"], res["seconds"] = rc, time.time() - t0
            alive = self.survivors()
            if alive:
                res["alive_after_its_end"] = alive
                bad = f"{part.name}: processes of it still alive after its end ({'; '.join(alive)[:400]})"
                raise Fault(bad)
            if self.more_after(i):
                time.sleep(SETTLE_S)
                resets = display_resets_since(t0, strict=True)
                if resets:
                    bad = f"{part.name}: {resets} display reset(s) since it began (-1: the count could not be read)"
                    raise Fault(bad)
                starts = display_driver_starts_since(t0)
                if starts > 0:
                    bad = f"{part.name}: the display driver was started {starts} time(s) since it began"
                    raise Fault(bad)
            else:
                if not self.card_done():          # none was alive just above
                    bad = f"{part.name}: processes of the pause alive after its end: {self.results['alive_at_the_end']}"
                    raise Fault(bad)
                after = self.windows_after()
                if after:
                    bad = f"{part.name}: {after}"
                    raise Fault(bad)
            hip = watch.hip_error(self.part_logs(part))
            if hip:
                bad = f"{part.name}: {hip}"
                raise Fault(bad)
            if stopped is not None and "ended_on_sight" not in res:
                bad = None                        # read: the runner stopped it, nothing faulted
                raise Halted(f"{part.name}: stopped, {stopped}")
            if rc is not None and (rc > 255 or rc < 0):
                bad = f"{part.name}: the check ended with status {rc} (a crash)"
                raise Fault(bad)
            if rc == 124:
                bound = f"its bound of {part.bound_min:g} min" if cut == part.bound_min else \
                    f"what was left of the pause's {self.a.pause_min:g} min"
                bad = f"{part.name}: still alive at its cut of {cut:.1f} min ({bound}): killed, it may have hung"
                raise Fault(bad)
            if rc == 5:
                bad = f"{part.name}: the check's own fault (exit 5): {last_lines(self.out / f'{part.name}.log')}"
                raise Fault(bad)
            reading = part.read(self.out / part.name, rc, res)      # rc None: ended on sight (`poll`)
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
            if bad:
                self.not_ordinary(bad)
            (self.out / checks.OPEN).unlink(missing_ok=True)

    def run_part(self, i: int) -> None:
        part = self.parts[i]
        res = self.results["parts"][part.name]
        try:
            self.may_start(part)
        except (Fault, Halted) as e:
            res["why"] = str(e)
            raise
        try:
            reading = self.tool(part, i)
        except Fault as e:
            res.update(verdict="FAULT", why=str(e))
            raise
        except Halted as e:
            res.update(verdict="STOPPED", why=str(e))
            raise
        res.update(reading)
        self.note(f"{part.name}: {res['verdict']} ({res['why']})")
        if res["verdict"] == "STOPPED":           # the check's own stop for the user's programs: the pause ends
            raise Halted(f"{part.name}: {res['why']}")

    def windows_after(self) -> Optional[str]:
        """Windows since the pause began, read once after the last part
        (after CARD_DONE, or after the pause's end when CARD_DONE could not
        be written), covering it and every gap: SETTLE_S, then
        checks.card_history given up past AFTER_READ_S, so that ENDED stands
        within AFTER_MIN of CARD_DONE. A display reset, a count of them that
        could not be read or was not read in time (counted as one, as each
        part's own reading counts it), or a start of the driver: the fault's
        text. A count of the driver's starts that could not be read goes to
        NOT_ORDINARY. None otherwise, and when called again."""
        if self.windows_read:
            return None
        self.windows_read = True
        time.sleep(SETTLE_S)
        try:
            history = answer_within(lambda: checks.card_history(self.begun_epoch), AFTER_READ_S,
                                    kind="pause C's reading after CARD_DONE")
        except Exception as e:                    # no answer in time (TimeoutError), or a query that failed
            history = {"display_resets": -1, "driver_starts": -1,
                       "why": f"not read within {AFTER_READ_S:g} s ({type(e).__name__}: {e})"}
        self.results["card_since_the_pause_began"] = history
        if history["display_resets"] != 0 or history["driver_starts"] > 0:
            unread = " (a count of the resets that was not read counts as one)" if history["display_resets"] < 0 else ""
            return f"Windows since the pause began: {history['why']}{unread}"
        if history["why"]:
            self.not_ordinary(f"Windows since the pause began: {history['why']}")
        return None

    # ---- the whole -----------------------------------------------------------
    def card_done(self) -> bool:
        """CARD_DONE once no process of the pause's parts is alive
        (`survivors`): nothing of the pause holds the card from here on.
        Written once. Not written, and False, while one is alive: a process
        stuck in the driver may not end when it is killed."""
        if (self.out / checks.CARD_DONE).exists():
            return True
        alive = self.survivors()
        if alive:
            self.results["alive_at_the_end"] = alive
            self.note(f"CARD_DONE is not written: processes of the pause are alive ({'; '.join(alive)[:600]})")
            return False
        text_ = f"{time.strftime('%Y-%m-%d %H:%M:%S')} the pause has let the card go: no process of its parts lives"
        (self.out / checks.CARD_DONE).write_text(text_ + "\n", encoding="utf-8")
        self.note(text_)
        return True

    def finish(self, code: int, why: str) -> int:
        self.results.update({"ended": time.strftime("%Y-%m-%d %H:%M:%S"), "exit": code, "why": why})
        for p in self.results["parts"].values():
            if p["why"] is None:
                p["why"] = "the pause ended before it"
        for line in records.write(self.out, self.results):
            self.note(line)
        (self.out / checks.ENDED).write_text(f"{code} {why}\n", encoding="utf-8")
        return code

    def run(self) -> int:
        r = self.results
        self.note(f"pause C started at {r['started']}: CARD_DONE must stand by {r['card_done_by']} "
                  f"({self.a.pause_min:g} min from the start, its checks included), once no process of the pause "
                  f"is alive, ENDED by {r['ended_by']}, and --check-relaunch end by {r['relaunch_checked_by']}. No "
                  f"CARD_DONE by its time: treat the pause as faulted (README.md, 'The bound')")
        try:
            pre = checks.preflight(self.a.run, self.a.python, self.a.games_run,
                                   [(p.name, p.worktree, p.commit) for p in self.parts])
        except Exception as e:                    # a git or a Windows query that did not answer: nothing started
            pre = {"refused": f"the checks before the pause failed ({type(e).__name__}: {e})"}
        r["preflight"] = pre
        (self.out / "preflight.json").write_text(json.dumps(pre, indent=1) + "\n", encoding="utf-8")
        if pre["refused"]:
            return self.finish(2, f"not started: {pre['refused']}")
        try:
            theirs = self.theirs()
        except Exception as e:                    # an error of the reading's own: nothing is started on an unread card
            theirs = f"its counters could not be read ({type(e).__name__}: {e})"
        if theirs:
            return self.finish(2, f"not started: the card is the user's ({theirs}). Nothing ran: departure 12's "
                                  f"move goes alone, and pause C waits for a later stop")
        self.note(f"the checks passed and the card is free: {self.left_min():.1f} min of the pause left")
        code, why = None, "read"
        try:
            self.probe_before()
            for i, part in enumerate(self.parts):
                self.run_part(i)
                if self.results["parts"][part.name]["verdict"] == "NOT READ":
                    # An end none of the check's own: nothing more runs on the card (README.md, "Stops").
                    for later in self.parts[i + 1:]:
                        self.results["parts"][later.name]["why"] = f"not started: {part.name}'s end was not read"
                    break
        except Fault as e:
            code, why = 5, f"FAULT: {e}"
            self.fault(str(e))
        except Halted as e:
            code, why = 2, f"stopped: {e}"
        except Exception as e:                    # the runner's own error: its readings so far are kept
            import traceback
            self.note(traceback.format_exc())
            code, why = 3, f"the runner failed: {e!r}"
        finally:
            done = self.card_done()
        # Once the pause has let the card go: Windows since it began, read once, unless the last part's end read it.
        faults = [] if done else [f"processes of the pause alive at its end, so no CARD_DONE: "
                                  f"{'; '.join(self.results['alive_at_the_end'])[:400]}"]
        after = self.windows_after()
        faults += [after] if after else []
        for fault in faults:
            self.fault(fault)
            if code != 5:
                code, why = 5, f"FAULT: {fault}"
        if code is None:
            unread = [n for n, p in self.results["parts"].items() if p["verdict"] not in DECISIONS]
            code, why = (3, f"parts with no decision: {', '.join(unread)}") if unread else (0, "read")
            if self.results["not_ordinary"]:
                why += ", with an end not read as ordinary (NOT_ORDINARY: LAUNCH_WAIT before the teaching)"
        return self.finish(code, why)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=HOME / "wesnoth_runs" / "pause_c_20261219")
    ap.add_argument("--run", type=Path, default=RUN, help="the teaching's folder (read only)")
    ap.add_argument("--games-run", type=Path, default=GAMES_RUN, help="the simple loop's folder (read only)")
    ap.add_argument("--python", type=Path, default=ROCM,
                    help="the ROCm venv's interpreter, which runs the checks and the card probe")
    ap.add_argument("--dq-worktree", type=Path, default=HOME / "wt" / "dq2")
    ap.add_argument("--fp16-worktree", type=Path, default=HOME / "wt" / "fp16")
    ap.add_argument("--parts", nargs="+", choices=("dq", "fp16"), default=["dq", "fp16"],
                    help="which checks (always run in the registered order: dq, then fp16)")
    ap.add_argument("--pause-min", type=float, default=PAUSE_MIN,
                    help="the pause's bound from the runner's start to CARD_DONE: a part whose minutes are not left "
                         "does not start, and a part still alive at it is killed")
    ap.add_argument("--check-relaunch", action="store_true",
                    help="say whether the teaching may start again after the pause in --out (exit 0), what stands "
                         "first (exit 4), or that the card is not shown to compute (exit 6); runs the card probe only")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    begun = (time.monotonic(), time.time())       # the pause's bound counts from here
    ap = parser()
    a = ap.parse_args(argv)
    if a.check_relaunch:
        code, lines = checks.relaunch_status(a.out, a.run, a.python)
        for line in lines:
            print(line, flush=True)
        return code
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
    return Pause(a, [parts[n] for n in parts if n in a.parts], begun).run()


if __name__ == "__main__":
    raise SystemExit(main())
