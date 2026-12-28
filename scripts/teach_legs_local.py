"""The teaching in legs on the local RX 6600
(docs/large_network_prereg_20261204.md, step 5): the teaching tool for a
leg of steps, then a match of the network it left, again and again until
the stored games are used up, or the leg that --last-step names is played.
The matches are readings: none ends the teaching, unless --threshold asks
for it.

    set HIP_VISIBLE_DEVICES=1
    <.venv>/python scripts/teach_legs_local.py --out <dir> --leg-steps 1000 ^
        --python <rocm venv>/python --yield-gpu 25 --yield-gpu-mb 3000 --keep-awake -- ^
        --start fresh.pt --run <simple_loop> --rounds 609 1027 --lr 1e-4 --warmup 100 --seed 20261204 ^
        --group-decisions 2600 --probe-every 100 --device cuda --fp16 --packed-trunk

Everything after `--` is the teaching tool's (tools/pg_teach.py), without
--out, --until-step and --save-minutes, which this runner sets, and
without --steps and --minutes.

**A leg** runs scripts/teach_local.py until the teaching has taken the
next multiple of --leg-steps steps. The tool leaves the network in
<out>/pi.pt; it is copied to <out>/legs/step_000000/pi.pt before anything
else.

**The match** of that network is the loop's (scripts/match_local.py
--sampled-candidate: it samples at temperature 1 against the reference at
its pinned decode, --match-games decisive games), with a forward capped at
--match-max-batch positions and a game killed past MATCH_GAME_TIMEOUT_MIN
minutes. It plays in <out>/matches/step_000000/, and
its reading joins <out>/legs.json. A match that ends without all its games
is recorded as it is, with a warning, and decides nothing.

Under --match-average DECAY the average of the weights that the tool left
beside pi.pt (<out>/pi_ema_DECAY.pt, tools/pg_ema.py) is copied to the leg's
folder too and plays in the last weights' place, in
<out>/matches/ema_000000/. A match of it that was cut goes on from the
leg's copy, whatever the tool leaves at the next start. The last weights
play where the tool left no average with this pi.pt, or where their match
has begun at that step; the log says why.

**The end** (exit 0):
- the tool has no game left to teach: the last network is matched if no
  match has read it, and the file ENDED says so;
- or, only under --last-step, the match at that leg's end has been played,
  or a later one: the file ENDED says so. With the file deleted the next start
  ends the same way: to go on, give a later --last-step, or none;
- or, only under --threshold, a match with all its games reads that Elo
  or more: the file REACHED says so.
A start with either file runs nothing.

**The card.** Under --yield-gpu and --yield-gpu-mb (scripts/gpu_yield.py)
neither part starts while the machine's user's programs have the GPU, and
a part in flight is ended when they take it and run again once they have
been quiet. A leg goes on from the tool's state, saved every
--save-minutes, so what it loses is at most that; a match loses its games
in flight. One job is on the card at a time. A match keeps two networks
on the card, and may need more of it than the teaching's pass: under
--match-yield-gpu-mb it has a memory level of its own. The tool may end
by itself for a fresh process to hold less of the card (exit 7,
tools/pg_teach.py, "The card's room"): the leg is started again at once.

**The wait for the card.** The tool's kernels run serialized: each launch
waits for the card (scripts/local_machine.py, SERIALIZE_ENV). Under
--wait-copies-only or --copies-in-queue its launches do not wait, until
the tool ends in a way that is not one of its ordinary ends, or a start
finds a display driver the mode's order test did not read. That writes the
file LAUNCH_WAIT in --out, and while it stands the tool runs serialized,
in this leg and in every later one; no runner removes it.
scripts/unwaited.py says what writes the file and how the driver is read.
- The tool's ordinary ends: its status 0, 2 or 7, and its stop by this
  runner while it was taking steps (none for --step-stall-min minutes of
  its running is a stall).
- A display-driver reset while a match's tool runs writes the file too.

**A start of the display driver.** When Windows configures or starts a
display adapter's driver again (a driver update), every job on the card
loses its context and fails. A leg or a match that fails with such a
start logged in its last DRIVER_WINDOW_MIN minutes
(scripts/local_machine.py, DriverRideout) and no display reset does not
stop the run: no STOP file is written, and the part runs again once no
start has been logged for DRIVER_QUIET_MIN minutes.
- Under either option it writes LAUNCH_WAIT like every end that is not
  ordinary, with the driver named in it. The failure is not the
  launches' doing, but what lets them not wait was read on the driver
  before: the option's order test is run on the new one before the file
  is removed (scripts/unwaited.py, ORDER_TEST: under --copies-in-queue
  the extended one).
- The match plays an attempt again by itself after such a start
  (scripts/match_local.py), and lists it in its warnings.log
  (`driver_ends`): one listed writes LAUNCH_WAIT as well, however the
  match ended; the reason of a stop at the match goes in the file first.
  This runner does not play a match again after its own stops
  (OWN_STOPS: 2, a STOP file in its directory, after which it is
  recorded as it is; 5, a display reset or its own DRIVER_ENDS_MAX-th
  end at a start, which stops the run, and the run's STOP names the
  match's), nor after an end that followed a start the match rode out
  itself: no start is ridden out twice.
- DRIVER_ENDS_MAX such ends in a row with no step between them stop the
  run: the card does not come back by itself.
- The tool's own stops (5, 6) stand whatever the driver did.

**Stops.**
- A STOP file in --out is read by the tool between steps (exit 2), by this
  runner before each part and at each sample of a wait for the card.
- The tool's own stops write one and their status is passed on: 5 (a
  display-driver reset, a gradient that is not finite), 6 (the barrier: a
  probe above the first).
- Anything else that ends a part writes one (exit 5): the tool ending with
  another status, a leg past its cut (--step-cut-min minutes for each step
  it had to take), a tool that takes no step for --step-stall-min minutes
  of its running, a display-driver reset while the tool or a match runs.

The same command goes on where the run stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.gpu_yield import GpuYield  # noqa: E402
from scripts.local_machine import (  # noqa: E402
    COPIES_IN_QUEUE, DRIVER_QUIET_MIN, WAIT_COPIES_ONLY, DriverRideout, ToolStopped, WatchedRunner,
    below_normal_priority, default_tools_python, display_driver_starts_since, display_drivers,
    display_resets_since, keep_awake, log, require_visible_gpu, reset_reason, run_match, run_tool, write_stop,
)
from scripts.match_local import EXIT_HALTED, OWN_STOPS, driver_ends  # noqa: E402
from scripts.mode_driver import ModeDriver  # noqa: E402
from scripts.unwaited import GuardedTool, LaunchWaits  # noqa: E402

# tools/pg_teach.py's exit statuses (tests/test_teach_legs_local.py holds them equal).
EXIT_STOP, EXIT_FAILED, EXIT_BARRIER, EXIT_ROOM = 2, 5, 6, 7
TOOL = "scripts/teach_local.py"
MATCH = "scripts/match_local.py"
# A match's game is killed past this many minutes: run_elo_batch's own
# limit, under which legs 1 to 4 were played, so the legs' series stays one
# estimand. It killed 15 games in each of the matches at steps 2,000 and
# 3,000, starved by the server's service order (fixed apart, in
# tools/serve_loop.py); their finished games took 9.1 and 10.3 min at the
# 99th percentile (the longest 19.4 and 17.7). Raising it is a numbered
# departure, and only for games that still reach it on their own length.
MATCH_GAME_TIMEOUT_MIN = 20
# The tool's flags this runner sets, or that would end a leg early.
RESERVED = ("--out", "--until-step", "--save-minutes", "--steps", "--minutes")


def _read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def _write_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def taught(out: Path) -> tuple:
    """(steps, decisions) of the tool's log.jsonl: its last whole line's
    step, and the decisions of every step up to it. (0, 0) without one."""
    path = out / "log.jsonl"
    if not path.is_file():
        return 0, 0
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:               # a last line cut short
            continue
    if not rows:
        return 0, 0
    step = int(rows[-1]["step"])
    return step, sum(int(r["decisions"]) for r in rows if int(r["step"]) <= step)


class Legs:
    """The run in `args.out` (module docstring). `runner` stands in for
    run_tool, `resets` for display_resets_since, `driver_starts` for
    display_driver_starts_since and `gpu_yield` for the policy the
    arguments ask for (the tests replace them). `drivers` and
    `mode_starts` stand in for display_drivers and
    display_driver_starts_since in the reading of the driver the
    copies-in-queue mode runs on; with a stand-in for the resets and none
    for them, nothing is read."""

    # Seconds between two readings of the GPU's use and of the tool's steps,
    # or of the display driver's starts while it settles.
    poll_s = 60.0
    driver_quiet_s = DRIVER_QUIET_MIN * 60
    # Before the resets of a tool whose launches did not wait are read: a
    # reset is logged once the card has not answered for 2 s, so one that
    # the tool's last launch caused is in the log by then.
    settle_s = 5.0

    def __init__(self, args, tool_args: List[str], runner=None, resets=None, gpu_yield=None, match_yield=None,
                 driver_starts=None, drivers=None, mode_starts=None):
        self.a, self.tool_args = args, list(tool_args)
        self.out: Path = args.out
        self.runner = runner or run_tool
        self.resets = resets or display_resets_since
        # The reading for a tool whose launches did not wait: no count is not "none".
        self.sure_resets = resets or (lambda t0: display_resets_since(t0, strict=True))
        self.leg_halt: Optional[str] = None        # why this runner ended the last leg (a display reset, a stall)
        # A stand-in for the resets (the tests) reads no start of the driver unless one is given too.
        self.driver = DriverRideout(self.out, driver_starts or (
            display_driver_starts_since if resets is None else (lambda t0: 0)))
        self.leg_driver: Optional[str] = None      # the last leg failed at a start of the display driver: how
        # The driver the copies-in-queue mode runs on, read before each start of the tool under the flag.
        mode_driver = None
        if args.copies_in_queue and ((drivers and mode_starts) or resets is None):
            mode_driver = ModeDriver(self.out, args.order_test, drivers or display_drivers,
                                     mode_starts or display_driver_starts_since)
        flag = WAIT_COPIES_ONLY if args.wait_copies_only else COPIES_IN_QUEUE if args.copies_in_queue else None
        self.waits = LaunchWaits(self.out, flag, "leg", mode_driver)
        self.gpu_yield = gpu_yield if gpu_yield is not None else GpuYield.from_args(args)
        # The match's policy: the teaching's, at the match's own memory level when one is given.
        if match_yield is not None:
            self.match_yield = match_yield
        elif gpu_yield is None and args.match_yield_gpu_mb > 0:
            self.match_yield = GpuYield.from_args(
                argparse.Namespace(**{**vars(args), "yield_gpu_mb": args.match_yield_gpu_mb}))
        else:
            self.match_yield = self.gpu_yield

    # ---- the run's records ------------------------------------------------
    def legs(self) -> List[dict]:
        return _read_json(self.out / "legs.json", [])

    def stop_asked(self) -> Optional[str]:
        return "a STOP file" if (self.out / "STOP").exists() else None

    def halt(self, why: str) -> int:
        """Stop for a reason a plain restart must not ignore."""
        log(self.out, f"STOPPED: {why}")
        write_stop(self.out, why)
        return EXIT_FAILED

    def end(self, name: str, line: str) -> int:
        log(self.out, line)
        (self.out / name).write_text(line + "\n", encoding="utf-8")
        return 0

    def after_driver(self, why: str) -> Optional[int]:
        """After a part that failed at a start of the display driver
        (`why`): None once the part can run again, or the exit status when
        the run stops instead (module docstring, "A start of the display
        driver"). A reading of the starts that gives no count is not
        waited on."""
        step, _ = taught(self.out)
        halt = self.driver.ended(why, step, "step")
        if halt:
            return self.halt(halt)
        if self.driver.settle(self.driver_quiet_s, self.poll_s, self.stop_asked):
            log(self.out, "STOP found while the display driver settles: not running the part again")
            return EXIT_STOP
        return None

    # ---- a part on the card -------------------------------------------------
    def gpu_tool(self, name: str, cmd: List[str], log_name: str, cut_min: float, policy=None,
                 runner=None) -> Optional[int]:
        """A part to its end or its cut, waiting and stepping aside for the
        user's programs under `policy` (default: the teaching's); None when
        a STOP file ended a wait. `runner` runs the tool once (default:
        the run's)."""
        try:
            return run_match(self.out, name, cmd, log_name, cut_min, self.a.python,
                             gpu_yield=policy if policy is not None else self.gpu_yield,
                             runner=runner or self.runner, poll_s=self.poll_s, while_waiting=self.stop_asked)
        except ToolStopped:
            return None

    def teach(self, target: int) -> Optional[int]:
        """The tool until `target` steps in all: its exit status, EXIT_FAILED
        with a STOP file written when the leg was ended for a display reset
        or a stall (`self.leg_halt`; scripts/unwaited.py, GuardedTool)."""
        step, _ = taught(self.out)
        cut = max(60.0, (target - step) * self.a.step_cut_min)
        cmd = ([TOOL] + self.waits.options() + ["--"] + self.tool_args
               + ["--out", str(self.out), "--until-step", str(target), "--save-minutes", str(self.a.save_minutes)])
        steps_log = self.out / "log.jsonl"
        tool = GuardedTool(self.waits, self.runner, self.resets, self.sure_resets,
                           progress=lambda: steps_log.stat().st_mtime if steps_log.exists() else None, unit="step",
                           did="took", stall_min=self.a.step_stall_min, ordinary=(0, EXIT_STOP, EXIT_ROOM),
                           own_stops=(EXIT_FAILED, EXIT_BARRIER), driver=self.driver, settle_s=self.settle_s)
        rc = self.gpu_tool(f"leg to step {target}", cmd, "teach.log", cut, runner=tool)
        self.leg_halt, self.leg_driver = tool.halt, tool.driver_end
        return self.halt(self.leg_halt) if self.leg_halt else rc

    def keep(self, step: int, name: str = "pi.pt") -> Path:
        """The network the tool left as `name`, kept as the leg's."""
        d = self.out / "legs" / f"step_{step:06d}"
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"{name}.tmp"
        shutil.copyfile(self.out / name, tmp)
        os.replace(tmp, d / name)
        return d / name

    def note_driver_ends(self, step: int, d: Path) -> None:
        """The attempts the match in `d` played again by itself after a
        start of the display driver (scripts/match_local.py), however it
        ended: in warnings.log, and the next leg runs serialized all the
        same."""
        ends = driver_ends(d)
        if ends:
            why = (f"the match at step {step} had {len(ends)} attempt(s) end at a start of the display driver "
                   f"(the last: {ends[-1]})")
            log(self.out, why, name="warnings.log")
            self.waits.put_back(f"{why}: {self.waits.owed}")

    def network(self, step: int) -> tuple:
        """What plays the match after `step` steps (module docstring): its
        checkpoint, label and folder, and its name in the records."""
        last = (self.keep(step), f"t{step:06d}", self.out / "matches" / f"step_{step:06d}", "the last weights")
        decay = self.a.match_average
        if decay is None:
            return last
        left = self.out / f"pi_ema_{decay}.pt"
        kept, d = last[0].with_name(left.name), self.out / "matches" / f"ema_{step:06d}"
        average = (kept, f"e{step:06d}", d, f"the {decay} average")
        if d.exists() and kept.is_file():                  # its match has begun, on this file
            return average
        # The tool writes the averages after pi.pt at each of its ends, or leaves them out (tools/pg_ema.py,
        # `export`): one older than pi.pt is an earlier end's.
        if last[2].exists():
            why = f"their match has begun ({last[2]})"
        elif not left.is_file():
            why = f"there is no {left}"
        elif left.stat().st_mtime_ns < (self.out / "pi.pt").stat().st_mtime_ns:
            why = f"{left} is older than pi.pt"
        else:
            self.keep(step, left.name)
            return average
        log(self.out, f"the last weights play the match at step {step}, not the {decay} average: {why}")
        return last

    def match(self, step: int, decisions: int) -> Optional[dict]:
        """The match after `step` steps: its line in legs.json, or None
        when the run stops (a STOP file while waiting, a display reset while
        its tool ran, the match stopping itself: `self.status`)."""
        spec, label, d, weights = self.network(step)
        cmd = [MATCH, "--label", label, "--checkpoint", str(spec), "--out", str(d),
               "--games", str(self.a.match_games), "--sampled-candidate", "--python", self.a.python,
               "--tools-python", self.a.tools_python, "--jobs", str(self.a.match_jobs),
               "--worker-games", str(self.a.match_worker_games), "--max-batch", str(self.a.match_max_batch),
               "--games-per-h", str(self.a.match_games_per_h), "--normal-priority",
               "--per-game-timeout-min", str(MATCH_GAME_TIMEOUT_MIN)]
        # The resets are the match's while its tool runs, not while it waits for the card.
        watched = WatchedRunner(self.runner, self.resets)
        while True:
            t0, logged = time.time(), len(driver_ends(d))
            rc = self.gpu_tool(f"match at step {step}", cmd, "matches.log", self.a.match_cut_min, self.match_yield,
                               runner=watched)
            n = watched.n                   # read before a stop is passed on: a reset is not lost behind one
            # The match's own stops, and an end after it rode out a start itself, are not the driver's.
            if (n or rc in (None, 0, *OWN_STOPS) or len(driver_ends(d)) > logged
                    or self.driver.started(t0) <= 0):
                break
            # The match failed at a start of the display driver: it is played on from its games on disk.
            why = f"the match at step {step} ended rc={rc} as Windows configured or started the display driver"
            self.waits.put_back(f"{why}: {self.waits.owed}")
            status = self.after_driver(why)
            if status is not None:
                self.status = status
                return None
        if n or rc == EXIT_HALTED:
            own = d / "STOP"
            said = own.read_text(encoding="utf-8").strip() if own.is_file() else ""
            why = (reset_reason(n, f"the match at step {step}") if n
                   else f"the match at step {step} stopped itself (rc {EXIT_HALTED})" + (f": {said}" if said else ""))
            self.waits.put_back(why)            # first: LAUNCH_WAIT names what stopped the run
            self.note_driver_ends(step, d)
            if own.is_file():
                # Left there, the match's own STOP ends it at the next start (exit 2): its reading recorded short.
                why += (f"; the match's own STOP file {own} stands too" + (f" ({said})" if n and said else "")
                        + ": delete both to resume")
            self.status = self.halt(why)
            return None
        self.note_driver_ends(step, d)
        if rc is None:
            self.status = EXIT_STOP
            return None
        result = _read_json(d / "result.json", None) or {}
        complete = rc == 0 and result.get("elo") is not None and bool(result.get("complete"))
        line = {"step": step, "decisions": decisions, "checkpoint": str(spec), "weights": weights,
                "elo": result.get("elo"), "se": result.get("se"), "decisive": result.get("decisive"),
                "wins": result.get("wins"), "complete": complete, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        _write_json(self.out / "legs.json", self.legs() + [line])
        if complete:
            log(self.out, f"match at step {step}: {line['elo']:+.1f} +- {line['se']:.1f} Elo against the reference "
                          f"({line['wins']} of {line['decisive']} decisive games), {decisions} decisions taught, "
                          f"{weights}")
        else:
            warning = (f"the match at step {step} ended rc={rc} without all its games ({d}): recorded as it is, "
                       f"it decides nothing")
            log(self.out, f"WARNING: {warning}")
            log(self.out, warning, name="warnings.log")
        return line

    # ---- the run ------------------------------------------------------------
    def run(self) -> int:
        self.status = 0
        for name in ("REACHED", "ENDED"):
            if (self.out / name).exists():
                log(self.out, f"{name} stands ({(self.out / name).read_text(encoding='utf-8').strip()}): "
                              f"nothing is run")
                return 0
        self.waits.close_open()
        while True:
            if self.stop_asked():
                log(self.out, "STOP found: not starting the next part; delete it to resume")
                return EXIT_STOP
            legs = self.legs()
            read = int(legs[-1]["step"]) if legs else 0          # the last step a match has read
            if self.a.last_step is not None and read >= self.a.last_step:
                return self.end("ENDED", f"the teaching ends at step {read}, whose match has been played: "
                                         f"--last-step {self.a.last_step}")
            target = (read // self.a.leg_steps + 1) * self.a.leg_steps
            rc = self.teach(target)
            if rc is None:
                return EXIT_STOP
            if self.leg_halt:                                      # this runner stopped the leg, and wrote why
                return rc
            if self.leg_driver:                                    # the driver's start ended it: it runs again
                status = self.after_driver(self.leg_driver)
                if status is not None:
                    return status
                continue
            if rc == EXIT_ROOM:                                    # its state is saved: a fresh process goes on
                log(self.out, f"the tool ended for the card's room on the way to step {target}: starting it again")
                continue
            if rc in (EXIT_STOP, EXIT_FAILED, EXIT_BARRIER):       # the tool's own stops: 5 and 6 wrote STOP
                log(self.out, f"the tool stopped (exit {rc}) on the way to step {target}")
                return rc
            if rc != 0:
                return self.halt(f"the leg to step {target} ended rc={rc}"
                                 + (": past its cut" if rc == 124 else ""))
            step, decisions = taught(self.out)
            if step <= read:
                return self.end("ENDED", f"the stored games are used up at step {step}, which a match has read")
            line = self.match(step, decisions)
            if line is None:
                return self.status
            if (self.a.threshold is not None and line["complete"]
                    and float(line["elo"]) >= self.a.threshold):
                return self.end("REACHED", f"the match at step {step} reads {line['elo']:+.1f} +- "
                                           f"{line['se']:.1f} Elo, at or above the threshold {self.a.threshold:+.1f}")
            if step < target:
                return self.end("ENDED", f"the stored games are used up at step {step}: its match is the last")


def parse_args(argv: List[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="the run's directory, and the tool's")
    ap.add_argument("--leg-steps", type=int, required=True, help="steps between two matches")
    ap.add_argument("--threshold", type=float, default=None,
                    help="end the teaching at a match of this Elo or more against the reference (default: "
                         "no reading ends it)")
    ap.add_argument("--last-step", type=int, default=None, metavar="STEP",
                    help="end the teaching after the match at this leg's end, whatever it reads (default: when the "
                         "stored games are used up)")
    ap.add_argument("--save-minutes", type=float, default=30.0,
                    help="the tool saves its state this often: what a leg loses when it is ended")
    ap.add_argument("--step-cut-min", type=float, default=6.0,
                    help="a leg is cut past this many minutes for each step it had to take (the small run "
                         "of 2026-12-04 took 2.4 a step)")
    ap.add_argument("--step-stall-min", type=float, default=60.0,
                    help="a leg is cut when its tool takes no step for this many minutes of its running (the "
                         "longest of the first 2,393 steps took 15); under either option of the waits a tool "
                         "stopped after half of it without a step puts the launches' wait back")
    ap.add_argument("--match-games", type=int, default=800)
    ap.add_argument("--match-average", type=float, default=None, metavar="DECAY",
                    help="the average of the weights at this decay plays the matches, in the last weights' place "
                         "(one of the tool's --ema-decays; module docstring)")
    ap.add_argument("--match-jobs", type=int, default=64, help="games in flight in a match")
    ap.add_argument("--match-worker-games", type=int, default=8)
    ap.add_argument("--match-max-batch", type=int, default=32,
                    help="positions a forward of the match holds at most (the larger shape's cap)")
    ap.add_argument("--match-games-per-h", type=float, default=600.0,
                    help="the match's rate, for its time budget and its own cut. By proportion it is about "
                         "1,150 (today's 3,450 over 3: half its positions cost 5 times today's); the "
                         "default is half that, so that a match slower than the estimate is not cut short")
    ap.add_argument("--match-cut-min", type=float, default=480.0,
                    help="this runner's cut of a match, above the match's own two attempts; one that plays "
                         "attempts again after starts of the display driver may reach it")
    ap.add_argument("--python", default=sys.executable, help="the interpreter of the GPU tools (the ROCm venv)")
    ap.add_argument("--tools-python", default=None, help="the interpreter of the CPU tools (default: .venv)")
    ap.add_argument("--normal-priority", action="store_true")
    ap.add_argument("--yield-gpu", type=float, default=0.0, metavar="PCT",
                    help="step aside while another process uses at least PCT%% of a GPU engine")
    ap.add_argument("--yield-gpu-mb", type=float, default=0.0, metavar="MB",
                    help="step aside, and do not start, while other programs hold at least MB of the "
                         "card's memory")
    ap.add_argument("--match-yield-gpu-mb", type=float, default=0.0, metavar="MB",
                    help="--yield-gpu-mb for a match, when it needs more of the card than the teaching "
                         "(default: the same level)")
    ap.add_argument("--yield-quiet-min", type=float, default=10.0)
    ap.add_argument("--keep-awake", action="store_true")
    waits = ap.add_mutually_exclusive_group()          # one way of waiting at a time
    waits.add_argument(WAIT_COPIES_ONLY, action="store_true",
                       help="the tool waits for the card at each copy between the host and the card, not at each "
                            "launch, until LAUNCH_WAIT stands in --out (module docstring)")
    waits.add_argument(COPIES_IN_QUEUE, action="store_true",
                       help="the tool's copies go in the kernels' queue, and it waits at no copy and no launch, "
                            "until LAUNCH_WAIT stands (the run's legs since departure 16: "
                            "training/metrics/no_drain_20261219)")
    ap.add_argument("--order-test", type=Path, default=None, metavar="DIR",
                    help=f"with {COPIES_IN_QUEUE}: the folder of the order test the mode runs on, whose "
                         "verdict.json names its driver (scripts/unwaited.py, \"The driver the copies-in-queue "
                         "mode runs on\")")
    args = ap.parse_args(argv)
    if args.copies_in_queue != (args.order_test is not None):
        ap.error(f"{COPIES_IN_QUEUE} and --order-test go together: the mode runs only on the driver its order "
                 f"test read PASS on")
    if args.leg_steps < 1 or args.match_games < 1 or args.match_jobs < 1 or args.match_max_batch < 1:
        ap.error("--leg-steps, --match-games, --match-jobs and --match-max-batch must be positive")
    if args.last_step is not None and (args.last_step < 1 or args.last_step % args.leg_steps):
        ap.error("--last-step must be a leg's end: a multiple of --leg-steps")
    if not args.save_minutes > 0 or not args.step_cut_min > 0 or not args.step_stall_min > 0:
        ap.error("--save-minutes, --step-cut-min and --step-stall-min must be positive")
    return args


def kept_decays(tool_args: List[str]) -> List[float]:
    """The decays --ema-decays names among the tool's arguments."""
    decays: List[float] = []
    for a in tool_args[tool_args.index("--ema-decays") + 1:] if "--ema-decays" in tool_args else []:
        if a.startswith("--"):
            break
        decays.append(float(a))
    return decays


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit("the teaching tool's arguments go after `--`")
    cut = argv.index("--")
    args, tool_args = parse_args(argv[:cut]), argv[cut + 1:]
    reserved = [f for f in RESERVED if any(a == f or a.startswith(f + "=") for a in tool_args)]
    if reserved:
        raise SystemExit(f"{', '.join(reserved)}: set by this runner, not after `--`")
    if args.match_average is not None and args.match_average not in kept_decays(tool_args):
        raise SystemExit(f"--match-average {args.match_average}: the tool keeps no such average (its --ema-decays)")
    if args.tools_python is None:
        args.tools_python = default_tools_python(REPO)
    require_visible_gpu()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.normal_priority:
        below_normal_priority()
    if args.keep_awake:
        keep_awake()
    return Legs(args, tool_args).run()


if __name__ == "__main__":
    raise SystemExit(main())
