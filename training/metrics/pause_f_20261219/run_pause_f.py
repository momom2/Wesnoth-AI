"""run_pause_f.py: pause F of 2026-12-19 (README.md in this folder, its
registration's detail): note 3's speed check (exp/no-drain-mode at
73269ce1, training/metrics/no_drain_20261219/speed_check.py), from its own
worktree, in a stop of its own; its six takes run under their ways'
settings, their launches not waited for (the run session's rulings of
2026-12-19, 03:10, (a): README.md, "Every launch, and the one departure").
It never writes in the run's folder nor in the speed check's worktree (the
speed check writes LEG_OPEN and LAUNCH_WAIT there under ruling (b)), and
reads nothing of the run's pinned worktree. Start it detached
(launch_pause_f.ps1) and wait for CARD_DONE, then ENDED, in --out: a runner
killed mid-part leaves the speed check running unwatched.

    set HIP_VISIBLE_DEVICES=1
    <.venv>/python training/metrics/pause_f_20261219/run_pause_f.py --out C:/Users/<you>/wesnoth_runs/pause_f_20261219
    <.venv>/python training/metrics/pause_f_20261219/run_pause_f.py --check-relaunch --out <the same>

Pause E's runner (training/metrics/pause_e_20261219/run_pause_e.py as at
62822536) with the speed check in place of the order test (f_checks.py says
what is imported from pauses C, D and E). In order (README.md, "What runs,
in order"), each step only if the one before it neither faulted nor
stopped: the GPU runtimes' variables taken out of its environment and the
checks before the pause (f_checks.clean_environ, preflight); the card free
of the user's programs, read failing closed, else it ends at once (exit 2,
nothing ran); the card probe, every launch waited for; the speed check,
started only with SPEED_NEEDS_MIN (31) minutes of the pause left and cut
at SPEED_BOUND_MIN (34) or at what is left less KILL_RESERVE_MIN (2),
whichever comes first (its own cuts do not bound it: SPEED_LATEST_S), its
processes, logs and Windows' resets watched while it runs; CARD_DONE once
no process of the pause is alive, within --pause-min (36) minutes of the
runner's start; then one reading of Windows since the pause began, the
takes it recorded whatever ended it (f_readings.read_takes, where the old
takes, the run's own mode, not repeating their loss and sums is not
ordinary), results.json, summary.txt and ENDED, within AFTER_MIN (2) more.
OPEN stands while a part runs on the card; an end not read as ordinary goes
to NOT_ORDINARY; a fault ends the pause at once (FAULT, exit 5). Any of the
three, or the speed check's own OPEN, FAULT or LEG_OPEN left standing,
means LAUNCH_WAIT before the teaching goes on (README.md, "Stops"). A file
ABORT in --out stops it.

Exit status: 0 the speed check gave its decision (ADOPT, OPEN or DO NOT
ADOPT); 2 not started, the probe did not read right, or stopped; 3 no
decision (NOT RUN), or the runner's own error (ENDED says "the runner
failed"); 5 a fault. --check-relaunch: 0 the teaching may start again, 4
not yet (it prints why and what to do), 6 the card is not shown to compute:
relaunch nothing. Its lines say when LEG_OPEN or LAUNCH_WAIT stands in the
run's folder.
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

from scripts.local_machine import ToolStopped, keep_awake, log, run_tool  # noqa: E402
from scripts.windows_api import answer_within  # noqa: E402
from training.metrics.pause_c_20261219 import watch  # noqa: E402
from training.metrics.pause_f_20261219 import f_checks as checks  # noqa: E402
from training.metrics.pause_f_20261219 import f_readings  # noqa: E402

HOME = Path.home()
RUN = HOME / "wesnoth_runs" / "large_network" / "teaching"
ROCM = HOME / "venvs" / "wesnoth_rocm" / "Scripts" / "python.exe"
SIMPLE_LOOP = HOME / "wesnoth_runs" / "simple_loop"
ORDER_TEST = HOME / "wesnoth_runs" / "pause_e_20261219" / "order"     # pause E's order test, PASS at 10:18:17
ROUNDS = ("609", "1027")                 # the stored games the teaching reads (its config.json's 53,632)
# The bound (README.md, "The bound"), pause E's: the run's session relaunches at most 45 minutes after its
# "stopped" (condition 5): the pause launched within 3 of it, with 1 more for the runner's start after the launch and
# the session's noticing ENDED; CARD_DONE within PAUSE_MIN of the runner's start, ENDED within AFTER_MIN more, then
# the relaunch check, its counters and its probe included, within RELAUNCH_MIN: 3 + 1 + 36 + 2 + 3.
PAUSE_MIN = 36.0
AFTER_MIN = checks.AFTER_CARD_DONE_S / 60.0
RELAUNCH_MIN = 3.0                       # 2 x checks.COUNTERS_TIMEOUT_S, PROBE_TIMEOUT_S, its kill's graces, the lists
SETTLE_S = 10.0                          # after the probe, before the resets are read
# The one reading of Windows after CARD_DONE is given up past this: with SETTLE_S before it and 10 s for the
# records after it, ENDED stands within AFTER_MIN of CARD_DONE.
AFTER_READ_S = checks.AFTER_CARD_DONE_S - SETTLE_S - 10.0
# The speed check is cut this much before what is left of the pause: run_tool's two git calls of at most 30 s each,
# made before its cut's clock starts (code_version, scripts/local_machine.py), kill_tree's two graces of 10 s and
# SURVIVOR_WAIT_S, 88 s; the rest (32 s) for what the runner does around them, none of it bounded by a timeout of its
# own: the run's folder, OPEN and the process list read between the cut's reckoning and run_tool's start (Pause.tool),
# and the process lists' passes after the kill (survivors' last, card_done's), each about 1 to 2 s.
KILL_RESERVE_MIN = 2.0
SURVIVOR_WAIT_S = 8.0                    # the speed check's processes are given this long to be gone after its end
PROBE_MIN = (checks.PROBE_TIMEOUT_S + 2 * checks.PROBE_GRACE_S + SETTLE_S) / 60.0    # the probe, cut, ended, settled
THEIRS_AGAIN_S = 10.0                    # the card's counters read again this much later when they say "the user's"
POLL_S = 2.0                             # how often the running speed check's processes, logs and ABORT are read
UNREAD_KEPT = 10                         # reasons a count was not read while it ran kept in results.json
# How often the poll reads Windows' resets and starts of the driver while the speed check runs (10 ms when Windows
# answers). No reading starts within its two queries' time of the cut, so that one given up past its time cannot
# hold the cut back (Pause.tool).
EVENTS_EVERY_S = 10.0
# The speed check (speed_check.py at 73269ce1), every query of its own at its timeout: what its own cuts allow, from
# its start (README.md, "The bound"). Its six takes (speed_rule.ORDER), each a process of its own, each:
SPEED_TAKES = len(f_readings.ORDER)
SPEED_EACH_S = {
    "run_tool's two git calls of 30 s (code_version), before its cut's clock starts": 60.0,
    "its cut (CUT_MIN, 15 min)": 900.0,
    "a poll of the user's programs begun just short of it: GpuYield's two samplers of 60 s (gpu_yield's defaults)": 120.0,
    "kill_tree's two graces of 10 s": 20.0,
    "a settle after it (check_marks.SETTLE_S): neither way's launches wait": 10.0,
    "the display resets after it: display_resets_since's two queries of 120 s (strict)": 240.0,
    "the display driver's starts after it: one query of 120 s": 120.0,
}
# Before its first take: the display driver's starts since the order test's end (one query of 120 s, its gate), the
# user's programs (GpuYield's two samplers again), and 40 s for its interpreter's start, its imports (no torch:
# torch loads in each take), its process list (in process) and its records. After its last take: its sampler of
# the card's engines joined (60 s at most), the decision and result.json.
SPEED_START_S = 120.0 + 120.0 + 40.0
SPEED_END_S = 60.0
SPEED_LATEST_S = SPEED_START_S + SPEED_TAKES * sum(SPEED_EACH_S.values()) + SPEED_END_S
# 9,160 s, 153 minutes: past the pause. So the runner's cut bounds it, and a cut is a fault. Expected, a take is two
# gradients of the group (an untimed warm-up and the timed one) and about 40 s more (EXPECTED_TAKE_S): at the run's
# own rate in the old way (SECONDS_PER_TIME_STEP's low end) on a group of the run's median size, 13.8 minutes for the
# six; at note 3's 0.44 s a time step on a group of the most the check takes (MAX_TIME_STEPS), 21.6. The low end is
# a step of the run's code for steps 4,415 to 4,622 (9bb85614, departure 13), whose model and kernels the takes run,
# with note 1's pass (departure 14, the run's code since step 4,623) and note 3's host_copy.py and to_host reads
# (README.md, "No call near 2 s"); the run's slowest such step, 0.388 s a time step (step 4,439), gives 19.5 minutes
# on 200, under the top. Pause D's take, every launch waited for, took 64.06 s on 167 time steps (PAUSE_D_TAKE):
# scaled to 200, six takes in 19.3 minutes, inside the range.
MAX_TIME_STEPS = 200                     # speed_check.py's: the next group of at most this many time steps
# The run's median on 9bb85614 (log.jsonl, steps 4,415 to 4,606: its 64 steps of at most 200 time steps, every one
# with the copies waited for and the layers together), and note 3's figure (every launch waited for).
SECONDS_PER_TIME_STEP = (0.306, 0.44)
TYPICAL_TIME_STEPS = 160                 # the median group of those 64 steps
EXPECTED_TAKE_S = 40.0                   # its process's start and load, replay, reads, writes, comparisons, Windows
SPEED_EXPECTED_MIN = tuple(round(SPEED_TAKES * (2 * r * t + EXPECTED_TAKE_S) / 60.0, 1)
                           for r, t in zip(SECONDS_PER_TIME_STEP, (TYPICAL_TIME_STEPS, MAX_TIME_STEPS)))
PAUSE_D_TAKE = (64.06, 167)              # pause D's README, "Result": its old way's mean timed take, its group
# It starts only with SPEED_NEEDS_MIN left, so that its cut is at least 29 minutes (SPEED_NEEDS_MIN less
# KILL_RESERVE_MIN), the expected top's 1.3 times; and it is cut at SPEED_BOUND_MIN at most, the pause's whole length
# less the reserve. When Windows answers it starts about 20 s in, cut at what is left less the reserve, about 33.7
# minutes: room for note 3's own estimate ("about 30 minutes", 5 minutes a take).
SPEED_NEEDS_MIN = 31.0
SPEED_BOUND_MIN = 34.0


class Fault(Exception):
    """The card faulted, or may have: the pause ends here."""


class Halted(Exception):
    """The pause stops without a fault: ABORT, the user's programs, the
    pause's length, the run's folder or processes changed, or the probe
    before the speed check did not read right."""


@dataclass(frozen=True)
class Part:
    """The speed check: its branch's worktree at its commit, its program,
    its arguments after --run and --out, its bound, the least of the pause
    left for it to start, and how its end is read (f_readings.read_speed)."""
    name: str                            # its folder in --out (the check's own --out) and its log, <name>.log
    branch: str
    commit: str
    worktree: Path
    script: str                          # in the worktree
    tail: Tuple[str, ...]
    bound_min: float
    needs_min: float
    read: Callable[[Path, Optional[int], Dict, Dict], Dict]

    def argv(self, run: Path, out: Path) -> List[str]:
        return [self.script, "--run", str(run), "--out", str(out / self.name), *self.tail]


def registered_part(note3: Path, games_run: Path = SIMPLE_LOOP, order: Path = ORDER_TEST) -> Part:
    """The speed check as registered (README.md, "The speed check")."""
    return Part(name=f_readings.SPEED, branch="exp/no-drain-mode", commit="73269ce1", worktree=note3,
                script=f_readings.TOOL,
                tail=("--stop-prefix", f_readings.PAUSE_STOP_PREFIX, "--games-run", str(games_run), "--rounds",
                      *ROUNDS, "--order-test", str(order)),
                bound_min=SPEED_BOUND_MIN, needs_min=SPEED_NEEDS_MIN, read=f_readings.read_speed)


def clock(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


class Pause:
    def __init__(self, a: argparse.Namespace, part: Part, begun: Optional[Tuple[float, float]] = None):
        """`begun`: the runner's start (monotonic, epoch seconds), from
        which the pause's bound counts; now when not given."""
        self.a, self.out, self.part = a, a.out, part
        self.begun, self.begun_epoch = begun or (time.monotonic(), time.time())
        done_by = self.begun_epoch + 60 * a.pause_min
        ended_by = done_by + 60 * AFTER_MIN
        self.results: Dict = {"registration": "training/metrics/pause_f_20261219/README.md", "run": str(a.run),
                              "started": clock(self.begun_epoch), "pause_min": a.pause_min,
                              "card_done_by": clock(done_by), "ended_by": clock(ended_by),
                              "relaunch_checked_by": clock(ended_by + 60 * RELAUNCH_MIN), "probe_before": None,
                              "parts": {part.name: {"branch": part.branch, "commit": part.commit,
                                                    "worktree": str(part.worktree), "bound_min": part.bound_min,
                                                    "needs_min": part.needs_min, "verdict": "NOT STARTED",
                                                    "why": None}},
                              "not_ordinary": []}
        self.running: Optional[Dict] = None       # the speed check's record while it runs
        self.seen: Dict[int, float] = {}          # each process it started, seen under the runner: its start
        self.before: Dict[int, float] = {}        # the processes under the runner as it began: not its own
        self.scanned: Dict[Path, int] = {}        # how far the poll has read each of its logs
        self.events_next = self.events_until = 0.0    # when the poll reads Windows next, and none from when (monotonic)
        self.folder = (str(self.out), self.out.as_posix())    # the check and each of its takes name it
        self.windows_read = False

    def note(self, msg: str) -> None:
        log(self.out, msg)

    # ---- the card ------------------------------------------------------------
    def theirs(self) -> Optional[str]:
        """Why the card is the user's (checks.card_theirs, which takes
        counters it cannot read for theirs), read once more THEIRS_AGAIN_S
        later when the first reading says so; None when it is free."""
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

    def minutes(self) -> None:
        """Halted unless the speed check's minutes are left."""
        if self.left_min() < self.part.needs_min:
            raise Halted(f"{self.part.name}: not started, {self.left_min():.1f} min left of the pause's "
                         f"{self.a.pause_min:g} where it needs {self.part.needs_min:g}")

    def may_start(self) -> None:
        """Returns when the speed check may start: its minutes left, read
        first with no query of Windows, then the run's folder and processes
        as the checks found them, no ABORT, the card free of the user's
        programs (`theirs`), and its minutes left again; else Halted (or
        Fault, for a reset since the pause began)."""
        name = self.part.name
        self.minutes()
        self.recheck(f"{name}: not started")
        if (self.out / "ABORT").exists():
            raise Halted(f"{name}: not started, an ABORT file")
        why = self.theirs()
        if why:
            raise Halted(f"{name}: not started, the card is the user's ({why})")
        self.minutes()

    def part_logs(self) -> List[Path]:
        """The speed check's console and the .log files in its folder (its
        takes' takes.log and its run_tool's runner.log)."""
        d = self.out / self.part.name
        return [self.out / f"{self.part.name}.log"] + sorted(d.glob("*.log"))

    def poll(self) -> Optional[str]:
        """While the speed check runs, every POLL_S: the processes under the
        runner that were not there as it began, recorded (`survivors`); what
        its logs gained, where a HIP error's text ends it at once (tool()
        reads it as a fault); every EVENTS_EVERY_S until `events_until`,
        Windows' display resets and starts of the driver since the pause
        began (f_checks.card_events_now), where one ends it at once too;
        and ABORT. The user's programs are the speed check's own to read (it
        stops itself, exit 2)."""
        if self.running is not None:
            now = watch.processes_under(os.getpid())
            self.seen.update({q: t for q, t in now.items() if self.before.get(q) != t})
            hip = watch.hip_in(watch.gained(self.part_logs(), self.scanned))
            if hip:
                self.running["hip_seen"] = hip
                return f"{hip}: ended at once, a fault"
            t = time.monotonic()
            if self.events_next <= t < self.events_until:
                self.events_next = t + EVENTS_EVERY_S
                unread: List[str] = []
                events = checks.card_events_now(self.begun_epoch, unread=unread)
                self.running["windows_reads"] = self.running.get("windows_reads", 0) + 1
                if unread:              # the reading after CARD_DONE (strict) covers these: a record, not a fault
                    self.running["windows_unread"] = self.running.get("windows_unread", 0) + len(unread)
                    whys = self.running.setdefault("windows_unread_why", [])
                    whys.extend(unread[:max(0, UNREAD_KEPT - len(whys))])
                if events:
                    self.running["reset_seen"] = events
                    return f"{events}: ended at once, a fault"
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
        """The card probe, once, before the speed check (README.md, "The
        card probe"): a fresh process with every launch waited for, OPEN
        standing while it runs. An end that may be the card's is a fault
        (watch.probe_fault). Any other end but its reading right goes to
        NOT_ORDINARY and stops the pause (Halted). Windows' resets and
        starts of the driver since the pause began, which cover the probe,
        are read next: before the speed check when it read right (SETTLE_S
        after it), after CARD_DONE when not."""
        if self.left_min() < PROBE_MIN + self.part.needs_min:
            why = (f"not started: {self.left_min():.1f} min left of the pause's {self.a.pause_min:g} where the probe "
                   f"and {self.part.name} need {PROBE_MIN + self.part.needs_min:.1f}")
            self.results["parts"][self.part.name]["why"] = why
            raise Halted(why)
        what = "the card probe before the speed check"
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
                time.sleep(SETTLE_S)              # a reset it caused is logged before the reads before the speed check
                return
            bad = f"{what}: {probe['why']}"
            raise Halted(f"{what} did not read right ({probe['why']}): the card did not compute, or the probe is "
                         f"broken. The speed check did not run")
        except (Fault, Halted):
            raise
        except BaseException as e:
            bad = f"{what}: the runner's own error ({type(e).__name__}: {e})"
            raise
        finally:
            if bad:
                self.not_ordinary(bad)
            (self.out / checks.OPEN).unlink(missing_ok=True)

    def tool(self) -> Dict:
        """The speed check (run_tool, in its worktree, with the ROCm venv and
        no wait of the runner's: it gives each take its way's settings
        itself; its processes and logs read at each poll), cut at its bound
        or at what is left of the pause less KILL_RESERVE_MIN, whichever is
        first. The run's folder is read as it begins and once it has ended
        (f_readings.run_folder_after). Once it has ended, whatever ended it:
        a fault if a process of it is still alive; then CARD_DONE and Windows
        since the pause began (`windows_after`); a HIP error in its console
        and its logs, or one or a reset the poll saw; for a stop by ABORT,
        its own FAULT (a fault), then its own OPEN; a crash's status; its
        cut; then its reading (f_readings.read_speed). OPEN stands in --out
        while it runs; it is removed once its end is read, and an end not
        read as ordinary is recorded (`not_ordinary`), as is every change to
        the run's folder by another hand than the speed check's."""
        part = self.part
        t0 = time.time()
        res = self.results["parts"][part.name]
        res["started"] = clock(t0)
        cut = min(part.bound_min, self.left_min() - KILL_RESERVE_MIN)
        res["cut_min"] = round(cut, 2)
        before = f_readings.run_folder(self.a.run)
        res["run_folder_before"] = before
        self.hold_open(f"{part.name}: {part.branch} at {part.commit}")
        bad: Optional[str] = f"{part.name} ended in a way the runner did not read"
        after: Optional[Dict] = None
        try:
            rc, stopped = None, None
            self.before = watch.processes_under(os.getpid())
            # run_tool's cut comes at least 60 * cut seconds from here (its clock starts after its git calls): the
            # poll's last reading of Windows starts its two queries' time before that, and ends by the cut.
            t = time.monotonic()
            self.events_next, self.events_until = t, t + 60 * cut - 2 * checks.EVENTS_QUERY_S
            self.running = res
            try:
                rc = run_tool(self.out, part.name, part.argv(self.a.run, self.out), f"{part.name}.log", cut,
                              str(self.a.python), poll=self.poll, poll_s=POLL_S, cwd=part.worktree, serialize=False)
            except ToolStopped as e:
                stopped = e
            finally:
                self.running = None
            res["rc"], res["seconds"] = rc, time.time() - t0
            alive = self.survivors()
            after = res["run_folder_after"] = f_readings.run_folder_after(self.a.run, self.out / part.name, before)
            if alive:
                res["alive_after_its_end"] = alive
                bad = f"{part.name}: processes of it still alive after its end ({'; '.join(alive)[:400]})"
                raise Fault(bad)
            if not self.card_done():              # none was alive just above
                bad = f"{part.name}: processes of the pause alive after its end: {self.results['alive_at_the_end']}"
                raise Fault(bad)
            windows = self.windows_after()
            if windows:
                bad = f"{part.name}: {windows}"
                raise Fault(bad)
            seen_fault = watch.hip_error(self.part_logs()) or res.get("hip_seen") or res.get("reset_seen")
            if seen_fault:
                bad = f"{part.name}: {seen_fault}"
                raise Fault(bad)
            d = self.out / part.name
            if stopped is not None:
                # Stopped after it wrote its own FAULT and before it exited: its fault.
                its_fault = f_readings.marker(d, checks.FAULT)
                if its_fault is not None:
                    bad = f"{part.name}: stopped by the runner ({stopped}) after its own FAULT: {its_fault[:300]}"
                    raise Fault(bad)
                opened = f_readings.marker(d, checks.OPEN)
                # Killed while its takes ran: the check did not read their end, and its LEG_OPEN stays. Its own
                # LEG_OPEN may stand with its OPEN gone: killed between creating the one and writing the other
                # (check_marks.open_marks), or between removing the one and the other (close_marks).
                leg = bool(after.get("leg_open_own"))
                bad = None if opened is None and not leg else (
                    f"{part.name}: stopped by the runner ({stopped}) while its takes ran: "
                    + (f"its OPEN stands ({opened[:200]})" if opened is not None else "its OPEN is gone")
                    + (" and its LEG_OPEN in the run's folder" if leg else
                       ", its LEG_OPEN not in the run's folder")
                    + ", an end the speed check did not read")
                raise Halted(f"{part.name}: stopped, {stopped}")
            if rc is not None and (rc > 255 or rc < 0):
                bad = f"{part.name}: the speed check ended with status {rc} (a crash)"
                raise Fault(bad)
            if rc == 124:
                bound = f"its bound of {part.bound_min:g} min" if cut == part.bound_min else \
                    f"what was left of the pause's {self.a.pause_min:g} min"
                bad = (f"{part.name}: still alive at its cut of {cut:.1f} min ({bound}): killed, it may have hung; "
                       f"its LEG_OPEN stays in the run's folder")
                raise Fault(bad)
            reading = part.read(d, rc, res, after)
            if reading["verdict"] == "FAULT":
                res.update(reading)
                bad = f"{part.name}: {reading['why']}"
                raise Fault(bad)
            bad = reading.get("not_ordinary")
            unread_n = res.get("windows_unread", 0)
            self.note(f"{part.name}: ended rc={rc} in {time.time() - t0:.0f} s, no display reset, no driver start; "
                      f"Windows read {res.get('windows_reads', 0)} time(s) while it ran"
                      + (f", {unread_n} count(s) not read (results.json, windows_unread_why)" if unread_n else ""))
            return reading
        except (Fault, Halted):
            raise
        except BaseException as e:
            bad = f"{part.name}: the runner's own error while the speed check ran ({type(e).__name__}: {e})"
            raise
        finally:
            if bad:
                self.not_ordinary(bad)
            for why in (after or {}).get("not_ordinary", []):
                self.not_ordinary(why)
            (self.out / checks.OPEN).unlink(missing_ok=True)

    def run_part(self) -> None:
        res = self.results["parts"][self.part.name]
        try:
            self.may_start()
        except (Fault, Halted) as e:
            res["why"] = str(e)
            raise
        try:
            reading = self.tool()
        except Fault as e:
            res.update(verdict="FAULT", why=str(e))
            raise
        except Halted as e:
            res.update(verdict="STOPPED", why=str(e))
            raise
        res.update(reading)
        self.note(f"{self.part.name}: {res['verdict']} ({res['why']})")
        if res["verdict"] == "STOPPED":           # the speed check's own stop: the pause ends
            raise Halted(f"{self.part.name}: {res['why']}")

    def windows_after(self) -> Optional[str]:
        """Windows since the pause began, read once after the speed check
        (after CARD_DONE, or after the pause's end when CARD_DONE could not
        be written), covering it and every gap: SETTLE_S, then
        checks.card_history given up past AFTER_READ_S. A display reset, a
        count of them that could not be read or was not read in time
        (counted as one), or a start of the driver: the fault's text. A count
        of the driver's starts that could not be read goes to NOT_ORDINARY.
        None otherwise, and when called again."""
        if self.windows_read:
            return None
        self.windows_read = True
        time.sleep(SETTLE_S)
        try:
            history = answer_within(lambda: checks.card_history(self.begun_epoch), AFTER_READ_S,
                                    kind="pause F's reading after CARD_DONE")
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
        (`survivors`). Written once. Not written, and False, while one is
        alive: a process stuck in the driver may not end when it is killed."""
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
        for line in f_readings.write(self.out, self.results):
            self.note(line)
        (self.out / checks.ENDED).write_text(f"{code} {why}\n", encoding="utf-8")
        return code

    def run(self) -> int:
        r = self.results
        r["environment_removed"] = checks.clean_environ()
        self.note(f"pause F started at {r['started']}: CARD_DONE must stand by {r['card_done_by']} "
                  f"({self.a.pause_min:g} min from the start, its checks included), once no process of the pause "
                  f"is alive, ENDED by {r['ended_by']}, and --check-relaunch end by {r['relaunch_checked_by']}. No "
                  f"CARD_DONE by its time: treat the pause as faulted (README.md, 'The bound')")
        if r["environment_removed"]:
            self.note(f"taken out of the runner's environment, so that none reaches the speed check's takes: "
                      f"{', '.join(r['environment_removed'])}")
        part = self.part
        try:
            pre = checks.preflight(self.a.run, self.a.python, self.a.games_run, self.a.order_test,
                                   [(part.name, part.worktree, part.commit)])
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
            return self.finish(2, f"not started: the card is the user's ({theirs}). Nothing ran: pause F waits for "
                                  f"a later stop")
        self.note(f"the checks passed and the card is free: {self.left_min():.1f} min of the pause left")
        code, why = None, "read"
        try:
            self.probe_before()
            self.run_part()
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
        # Once the pause has let the card go: Windows since it began, read once, unless the speed check's end read it.
        faults = [] if done else [f"processes of the pause alive at its end, so no CARD_DONE: "
                                  f"{'; '.join(self.results['alive_at_the_end'])[:400]}"]
        after = self.windows_after()
        faults += [after] if after else []
        for fault in faults:
            self.fault(fault)
            if code != 5:
                code, why = 5, f"FAULT: {fault}"
        res = self.results["parts"][part.name]
        # Whatever ended it: they decide nothing, but the old takes, the run's own mode, not repeating their loss and
        # sums is a reading of that mode, not ordinary (README.md, "The takes, on every end").
        own_mode = f_readings.read_takes(res, self.out / part.name)
        if own_mode:
            self.not_ordinary(own_mode)
        if code is None:
            code, why = (0, "read") if res["verdict"] in f_readings.DECISIONS else \
                (3, f"{part.name} gave no decision ({res['verdict']})")
            if self.results["not_ordinary"]:
                why += ", with an end not read as ordinary (NOT_ORDINARY: LAUNCH_WAIT before the teaching)"
        return self.finish(code, why)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=HOME / "wesnoth_runs" / "pause_f_20261219")
    ap.add_argument("--run", type=Path, default=RUN,
                    help="the teaching's folder (read; the speed check writes LEG_OPEN and LAUNCH_WAIT there)")
    ap.add_argument("--python", type=Path, default=ROCM,
                    help="the ROCm venv's interpreter, which runs the speed check and the card probe")
    ap.add_argument("--note3-worktree", type=Path, default=HOME / "wt" / "note3")
    ap.add_argument("--games-run", type=Path, default=SIMPLE_LOOP,
                    help="the simple loop's folder, whose rounds 609 to 1027 hold the games the takes replay (read)")
    ap.add_argument("--order-test", type=Path, default=ORDER_TEST,
                    help="pause E's order test's folder, whose PASS the speed check stands on (read)")
    ap.add_argument("--pause-min", type=float, default=PAUSE_MIN,
                    help="the pause's bound from the runner's start to CARD_DONE: the speed check does not start "
                         "without its minutes left, and is killed if still alive at it")
    ap.add_argument("--check-relaunch", action="store_true",
                    help="say whether the teaching may start again after the pause in --out (exit 0), what stands "
                         "first (exit 4), or that the card is not shown to compute (exit 6); runs the card probe only")
    return ap


def safe_stdout() -> None:
    """The runner's lines print whatever characters they quote (a STOP
    file's text, the speed check's console, LEG_OPEN's or LAUNCH_WAIT's
    text): redirected to a file, Python writes them in the console's code
    page (cp1252 here) with strict errors, and a character outside it would
    make the print raise, before runner.log is written (log()), ENDED is
    written or --check-relaunch's exit is given. They print escaped instead,
    as note 3's check_marks.safe_stdout makes the speed check's."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")


def main(argv: Optional[List[str]] = None) -> int:
    begun = (time.monotonic(), time.time())       # the pause's bound counts from here
    safe_stdout()
    ap = parser()
    a = ap.parse_args(argv)
    if a.check_relaunch:
        checks.clean_environ()                    # the probe after, as the one before: no runtime variable of the caller's
        code, lines = checks.relaunch_status(a.out, a.run, a.python)
        for line in lines:
            print(line, flush=True)
        return code
    part = registered_part(a.note3_worktree, a.games_run, a.order_test)
    for where in (a.run, a.note3_worktree, a.games_run, a.order_test):
        if a.out.resolve().is_relative_to(where.resolve()):
            ap.error(f"--out lies in {where}, which the pause does not write in")
    why = checks.prepare_out(a.out)
    if why:
        ap.error(why)
    checks.set_priority()                         # below normal, as the run's runner: the speed check inherits the class
    keep_awake()                                  # the teaching's chain, which held the machine awake, is stopped
    return Pause(a, part, begun).run()


if __name__ == "__main__":
    raise SystemExit(main())
