"""The simple training loop on the local RX 6600
(docs/simple_loop_prereg_20261117.md; the rulings it follows are in
docs/training_dynamics_theory_20261111.md, "The user's decisions").

    set HIP_VISIBLE_DEVICES=1
    <rocm venv>/python scripts/simple_loop_local.py --out C:/Users/<you>/wesnoth_runs/simple_loop ^
        --start path/to/pi.pt --lr 1e-5 --lam 0.99 --keep-awake

One round is one optimizer step:

1. **Play.** The current network plays --games games at temperature 1 with
   no end_turn offset, its decisions logged (tools/run_elo_batch.py, the
   local pool of scripts/match_local.py): --past-games of them against one
   past self, drawn uniformly from the pool, the rest against itself. The
   pool is the start network, those that --past-from names, and every
   checkpoint a match has read. A
   game killed past its time limit (`play_limits`: GAME_TIMEOUT_MIN
   minutes, or the play's time budget when that is shorter) leaves no
   record and is missing: a set short of more than LOST_MAX games is
   played again once, its killed games too, and then ends the run. Under
   --sets-at-once the two sets are played at the same time, on three
   servers. The play's seeds, command line and limits are in
   scripts/simple_loop_play.py.
   Under --stop-decided a game ends once both sides' estimates call it
   decided, but for a share of them (tools/decided_games.py); a warning
   in warnings.log says when the games played on show those estimates to be
   surer than they are right.
   Under --critic, tools/critic.py then goes over the round's games with a
   critic: a network that training alone uses, which sees the whole board,
   says before and after every decision who is winning, and then learns from
   the same games. It goes on from round to round, from the one that --critic
   names. Under --beside the play draws that many more moves at each of the
   network's decisions that walks a unit or recruits, for the same unit or of
   the other recruits, without playing them, and the critic says what each of
   them leads to as well.
2. **Pass.** tools/pg_game_pass.py: the whole-game gradient over the
   current network's game-sides, with the value head trained on the
   result. At --lam 1 each decision is weighted by its side's result less
   the logged value estimate; under 1 the estimates logged later in the
   game stand in for part of the result, each later change of the estimate
   counting for --lam times the one before it (generalised advantage
   estimation, the pass's `lambda_weights`). Under --both-estimates the
   estimate of a decision is the mean of its side's own and the other
   side's latest one, sign turned; under --critic the changes are those that
   the critic says each decision made, both sides' in the order played, and
   under --beside every move that was drawn is weighed by its word right after
   it, against the mean of those of its decision, and nothing else is: a fight
   and the end of a turn teach nothing, and --lam has no part in it.
   Under --opponent-edge the estimates of
   the games against a past self know how much better than it the network
   is, by those games' results. Under --played-memories the
   play keeps the memory each decision read (tools/memory_log.py), and the
   pass walks back over those a round's play kept: one forward a decision
   and not two. A pass starts at the loss scale at which the round before's
   ended (tools/pg_loss_scale.py). The pass's exact checks (every logged decision trained, the
   replay identity, the memories kept) stop the run.
3. **Step.** tools/pg_adam_step.py: one Adam step at --lr, the optimizer's
   state carried from round to round. Under --natural-kl the policy's part
   is a natural step of that KL a decision instead, which the pass makes at
   its end: from the metric that its own groups' gradients tell
   (wesnoth_ai/natural_step.py), corrected by --natural-products products
   with the policy's Fisher matrix, each over as many game-sides as
   --natural-games games have, its length read on as many more, the past
   selves' sides first, from which the gradient has nothing
   (tools/pg_game_pass.py). The value head keeps Adam, or under
   --value-sweeps the pass teaches it at its end, that many times over the
   decisions of the games against itself, on their lambda-returns at
   --value-lam (wesnoth_ai/value_teaching.py). A gradient that is
   not finite stops the run.

Before the first round and after every --match-every rounds,
scripts/match_local.py reads the network as it trains (--sampled-candidate:
it samples at temperature 1, the reference plays its own decode) over
--match-games decisive games, always from the same seeds, and the matched
checkpoint joins the pool. --early-match adds one match after that round:
an early reading of a new learning rate. **The kill criterion:** the run stops when two
matches in a row read more than KILL_SE standard errors below the first
(the difference's standard error: the two matches' in quadrature).

**The blow-up warning** stops nothing: a line in warnings.log when a
round's gradient norm is more than BLOWUP_FACTOR times the median of the
rounds before it (from BLOWUP_MIN_ROUNDS on).

The run resumes from its own markers (`r0007_play.done`, `r0007_pass.done`,
`r0007_step.done`, `m0024_match.done`): the same command again goes on
where it stopped, a match from the games on disk, a pass from its partial
save (round_0007/grad.partial.pt, tools/pg_game_pass.py). A start with
another --lam or --both-estimates, or on other code (a pin moved by hand:
scripts/move_pin.py deletes the save), refuses that save and the
run stops: remove the save to run the pass from its start, and under
--copies-in-queue the LAUNCH_WAIT that this stop wrote. A STOP file in
--out ends it before the next tool; a display-driver reset during a GPU tool
writes one. --yield-gpu and --yield-gpu-mb step aside while the machine's
user's programs use the GPU or hold its memory (scripts/gpu_yield.py): a
tool does not start then, a running one is stopped, and it runs again
once they have been quiet. A STOP file ends such a wait.

**A start of the display driver.** A driver update ends every job on the
card (scripts/local_machine.py, DriverRideout). A GPU tool that fails with
such a start logged in its last DRIVER_WINDOW_MIN minutes and no display
reset runs again as it was once no start has been logged for
DRIVER_QUIET_MIN minutes: a pass from its partial save, a play or a
match from its games on disk. A tool's ordinary ends and its own stops
(the pass's refusal; the match's OWN_STOPS: a STOP file, a display
reset, its own DRIVER_ENDS_MAX-th end at a start) are never the
driver's, and neither is the end of a match that rode out a start
itself (scripts/match_local.py): no start is ridden out twice.
DRIVER_ENDS_MAX such ends of one part in a row (a set of games, played
again or not; a pass; a match) stop the run.

**The wait for the card.** The pass's kernels run serialized: each launch
waits for the card (scripts/local_machine.py, SERIALIZE_ENV; the play's
and the match's do not, UNSERIALIZED_TOOLS). Under --copies-in-queue the
pass's launches do not wait, until a pass ends in a way that is not one
of its ordinary ends, or a start of it finds a display driver that the
mode's order test (--order-test) did not read. That writes the file
LAUNCH_WAIT in --out, and while it stands the pass runs serialized, in
this round and in every later one; no runner removes it.
scripts/unwaited.py says what writes the file and how the driver is read.
- The pass's ordinary ends: its status 0, and its stop by this runner
  while it was at work. No group finished for PASS_STALL_MIN minutes of
  its running is a stall, which ends the run.
- A failed exact check is not one: in that mode the numbers it refuses
  may be the mode's doing.
- A display-driver reset while a play or a match has the card writes the
  file too.
- A pass that failed in that mode goes on from its partial save like any
  other, serialized. The replay check at its end covers the forward of the
  saved groups and not their backward: remove the save as well to have
  every group summed again.

**The parts start early.** While one part of a round has the card, the next
is started already: its processes, its imports, and what it can make ready
without the card and the files still being written. It then waits, and goes
on at its turn (tools/early.py; `Loop.ready`). The play of a round waits so
through the pass before it, unless a match comes between, which adds to the
pool that its past self is drawn from.

In --out: config.json (a later start with another --match-every,
--early-match, --match-games, --seed, --streams, --group-decisions or
start network is refused, and one on code that pins
another reference player: the kill criterion compares the matches. The
other options may change, --games and --past-games among them for the rounds
not yet played, and --lam, --both-estimates, --opponent-edge, --critic, --beside, --value-sweeps, --value-lam,
--recompute-layers-from, --turn-rows, --rows-under and --pass-workers not under a pass's partial save), round_0007/ (games_self/,
games_past/, critic/, grad.json, pi.pt, pi.step.json), matches/step_0024/ (the
match's own records), pool.json, matches.json, progress.jsonl (one line a
round), warnings.log, runner.log. Kept: every pool member's checkpoint and
the latest KEEP_LATEST rounds'; a round's grad.pt and the memories its
play kept go when its step is done, the optimizer's state and the critic
when the next round's is. Of a critic its estimates stay.

Exit 0 at --max-rounds, 2 on a STOP file, 5 on a display-driver reset or a
failed tool, 6 on the kill criterion.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.gpu_yield import GpuYield  # noqa: E402
from scripts.local_machine import (  # noqa: E402
    COPIES_IN_QUEUE, DRIVER_QUIET_MIN, MATCH_SHORT, DriverRideout, Steps, Stopped, ToolStopped, WatchedRunner,
    below_normal_priority, default_tools_python, display_driver_starts_since, display_drivers,
    display_resets_since, end_early, keep_awake, log, put_in_place, require_visible_gpu, reset_reason, run_match,
    run_tool, start_early, write_stop,
)
from scripts.match_local import EXIT_HALTED, OWN_STOPS, driver_ends  # noqa: E402
from scripts.mode_driver import ModeDriver  # noqa: E402
from scripts.simple_loop_play import (  # noqa: E402
    GAME_TIMEOUT_MIN, LOST_MAX, PAST_SEED_OFFSET, PLAY_DRAIN_MIN, PLAY_ENDS, ROUND_SEEDS, SEED_BASE, SLOTS,
    at_once, count_results, draw_past, forget_killed, play_argv, play_limits, round_seeds,
)
from scripts.unwaited import GuardedTool, LaunchWaits  # noqa: E402
from tools import reference_player  # noqa: E402
from tools.decided_games import tally, too_sure  # noqa: E402
from tools.eval_provenance import file_sha256  # noqa: E402

GAMES = 128                 # a round's games (user ruling 2026-11-17, a number to revise)
PAST_GAMES = 26             # 20% of them against a past self (user ruling 2026-11-17)
MATCH_EVERY = 16            # rounds between matches: about four a day at the measured 23 min a round
MATCH_GAMES = 800           # decisive games a match (CLAUDE.md, "Strength claims")
KILL_SE = 3.0               # the kill criterion's standard errors
BLOWUP_FACTOR = 10.0        # the blow-up warning's factor over the median norm
BLOWUP_MIN_ROUNDS = 5       # rounds of norms before the warning reads
KEEP_LATEST = 2             # rounds whose checkpoints are kept beside the pool's
EARLIER = 10_000            # the pool numbers the networks of --past-from from here on, past every round of this run
PLAYED_MEMORIES = "games_*/*.memory.npy*"   # in a round's directory (tools/memory_log.py), a half-written one too
JOBS = 96                   # games in flight (scripts/match_local.py's pool)
WORKER_GAMES = 8
EXIT_STOP, EXIT_FAILED, EXIT_KILL = 2, 5, 6
PASS_REFUSED = 3            # tools/pg_game_pass.py's and tools/pg_adam_step.py's exit on a refusal
# Under --copies-in-queue, a pass that finishes no group for this long has
# stalled. The longest groups read: at the larger network's size 15 min with
# each launch waited for and 8 in this mode (the teaching's steps); at the
# small one 9 min (a pass's first group, its longest games), and 22 and 21
# in two passes slowed by other work on the machine.
PASS_STALL_MIN = 60.0


class RunFailed(Exception):
    """A tool failed or refused: the run ends, its reason in STOP."""


def round_dir(out: Path, k: int) -> Path:
    return out / f"round_{k:04d}"


def checkpoint_of(out: Path, k: int) -> Path:
    """The network after round k (round 0: the start network's copy)."""
    return round_dir(out, k) / "pi.pt"


def blowup(norm: float, previous: List[float]) -> Optional[str]:
    """The blow-up warning's text for a round's gradient norm against the
    norms of the rounds before it, or None."""
    if len(previous) < BLOWUP_MIN_ROUNDS:
        return None
    median = statistics.median(previous)
    if median > 0 and norm > BLOWUP_FACTOR * median:
        return (f"the gradient's norm {norm:.4g} is {norm / median:.1f} times the median {median:.4g} of the "
                f"{len(previous)} rounds before it")
    return None


def below_first(match: dict, first: dict) -> bool:
    """Whether a match reads more than KILL_SE standard errors below the
    run's first."""
    se = math.sqrt(match["se"] ** 2 + first["se"] ** 2)
    return match["elo"] - first["elo"] < -KILL_SE * se


def kill_reason(matches: List[dict]) -> Optional[str]:
    """The kill criterion on the run's matches in order (each {step, elo,
    se}): the reason when the last two both read below the first."""
    if len(matches) < 3:
        return None
    first, a, b = matches[0], matches[-2], matches[-1]
    if below_first(a, first) and below_first(b, first):
        return (f"the matches at steps {a['step']} and {b['step']} read {a['elo']:+.1f} +- {a['se']:.1f} and "
                f"{b['elo']:+.1f} +- {b['se']:.1f} Elo, both more than {KILL_SE:g} standard errors below the "
                f"first ({first['elo']:+.1f} +- {first['se']:.1f} at step {first['step']})")
    return None


def prunable(done: int, pool_steps: List[int]) -> List[int]:
    """The rounds whose checkpoints may go once round `done` is done: all
    but the pool's and the latest KEEP_LATEST."""
    keep = set(pool_steps) | set(range(done - KEEP_LATEST + 1, done + 1))
    return [k for k in range(done + 1) if k not in keep]


def _read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _write_whole(path: Path, text: str) -> None:
    """Whole or not at all, also through a power cut: half a file, or half a line, would fail every later start."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    put_in_place(tmp, path)


def _write_json(path: Path, obj) -> None:
    _write_whole(path, json.dumps(obj, indent=1) + "\n")


class Loop:
    """The run in `args.out` (module docstring). `runner` stands in for
    run_tool, `resets` for display_resets_since, `driver_starts` for
    display_driver_starts_since and `gpu_yield` for the policy the
    arguments ask for (the tests replace them). `drivers` and
    `mode_starts` stand in for display_drivers and
    display_driver_starts_since in the reading of the driver the
    copies-in-queue mode runs on; with a stand-in for the resets and none
    for them, nothing is read. `early` stands in for start_early; with a
    stand-in for the runner and none for it, no tool starts early."""

    # Seconds between two readings of the GPU's use, or of the display
    # driver's starts while it settles.
    poll_s = 60.0
    driver_quiet_s = DRIVER_QUIET_MIN * 60
    settle_s = 5.0                    # before the resets of an unwaited pass are read (scripts/unwaited.py)
    pass_stall_min = PASS_STALL_MIN

    def __init__(self, args, runner=None, resets=None, gpu_yield=None, driver_starts=None, drivers=None,
                 mode_starts=None, early=None):
        self.a = args
        self.out: Path = args.out
        self.runner = runner or run_tool
        self.early = early or (start_early if runner is None else None)
        self.resets = resets or display_resets_since
        self.steps = Steps(self.out, args.python, args.tools_python, runner=self.runner, resets=self.resets)
        self.gpu_yield = gpu_yield if gpu_yield is not None else GpuYield.from_args(args)
        # A stand-in for the resets (the tests) reads no start of the driver unless one is given too.
        self.driver = DriverRideout(self.out, driver_starts or (
            display_driver_starts_since if resets is None else (lambda t0: 0)))
        # The pass whose launches do not wait: its resets are read strictly (no count is not "none"), and the
        # driver its mode runs on before each start of it.
        self.sure_resets = resets or (lambda t0: display_resets_since(t0, strict=True))
        mode_driver = None
        if args.copies_in_queue and ((drivers and mode_starts) or resets is None):
            mode_driver = ModeDriver(self.out, args.order_test, drivers or display_drivers,
                                     mode_starts or display_driver_starts_since)
        self.waits = LaunchWaits(self.out, COPIES_IN_QUEUE if args.copies_in_queue else None, "pass", mode_driver)

    # ---- the run's records --------------------------------------------------
    def pool(self) -> List[dict]:
        return _read_json(self.out / "pool.json", [])

    def matches(self) -> List[dict]:
        return _read_json(self.out / "matches.json", [])

    def progress(self) -> List[dict]:
        path = self.out / "progress.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def last_done(self) -> int:
        k = 0
        while self.steps.done(f"r{k + 1:04d}_step"):
            k += 1
        return k

    def warn(self, text: str) -> None:
        log(self.out, f"WARNING: {text}")
        log(self.out, text, name="warnings.log")

    # ---- tools ----------------------------------------------------------------
    def stop_asked(self) -> Optional[str]:
        return "a STOP file" if (self.out / "STOP").exists() else None

    def gpu_tool(self, name: str, cmd: List[str], log_name: str, cut_min: float, own: Tuple[int, ...] = (0,),
                 part: Optional[str] = None, rode_out: Optional[Callable[[], int]] = None,
                 guard: Optional[Callable[[], GuardedTool]] = None) -> int:
        """A GPU tool to its end or its cut, waiting and stepping aside for
        the user's programs under --yield-gpu and --yield-gpu-mb (it is then
        run again); a STOP file ends such a wait, and a display reset while
        the tool runs writes STOP and ends the run. A reset while the tool
        waits for the card is not the tool's. A status outside `own` (the
        tool's ordinary ends and its own stops) with a start of the display
        driver logged as it ended is the driver's, unless the tool rode a
        start out itself in that run (`rode_out`: how many it has logged):
        the tool runs again as it was, once the driver has settled (module
        docstring). Such ends in a row are counted at `part` (default: the
        tool's name). `guard` makes the runner of a tool whose launches may
        not wait, one for each attempt: the resets, a stall and the
        driver's starts are its to read, and LAUNCH_WAIT its to write."""
        while True:
            self.steps.check_stop(name)
            tool = guard() if guard is not None else WatchedRunner(self.runner, self.resets)
            stopped, t0 = None, time.time()
            logged = rode_out() if rode_out is not None else 0
            try:
                rc = run_match(self.out, name, cmd, log_name, cut_min, self.a.python, gpu_yield=self.gpu_yield,
                               runner=tool, poll_s=self.poll_s, while_waiting=self.stop_asked)
            except ToolStopped as e:
                stopped = e
            # Read before a stop is passed on: a reset is not lost behind one.
            why = tool.halt if guard is not None else reset_reason(tool.n, name) if tool.n else None
            if why:
                if guard is None:
                    self.waits.put_back(why)
                write_stop(self.out, why)
                raise Stopped(why)
            if stopped is not None:
                raise Stopped(f"STOP found while {name} waited for the GPU") from stopped
            if rc in own or (rode_out is not None and rode_out() > logged):
                return rc
            if guard is not None:
                why = tool.driver_end
            else:
                started = self.driver.started(t0)
                why = (f"{name} ended rc={rc} as Windows configured or started the display driver ({started} such "
                       f"event(s))") if started > 0 else None
            if why is None:
                return rc
            halt = self.driver.ended(why, part or name, "other part")
            if halt:
                self.fail(halt)
            if self.driver.settle(self.driver_quiet_s, self.poll_s, self.stop_asked):
                raise Stopped(f"STOP found while the display driver settled after {name}")

    def guard(self, k: int, unit: str) -> Optional[Callable[[], GuardedTool]]:
        """What makes the runner of round k's pass, or of its critic, under
        --copies-in-queue (scripts/unwaited.py; module docstring, "The wait
        for the card"); None without. The tool logs a line for each `unit`
        of its work, so the round's log grows with it."""
        path = self.out / f"round_{k:04d}.log"
        return None if not self.waits.flag else lambda: GuardedTool(
            self.waits, self.runner, self.resets, self.sure_resets,
            progress=lambda: path.stat().st_size if path.exists() else None, unit=unit,
            did="finished", stall_min=self.pass_stall_min, ordinary=(0,), own_stops=(PASS_REFUSED,),
            driver=self.driver, settle_s=self.settle_s)

    def fail(self, why: str) -> None:
        write_stop(self.out, why)
        raise RunFailed(why)

    # ---- a round's commands -------------------------------------------------------
    def sets(self, k: int) -> List[Tuple[str, str, Path, int, int]]:
        """Round k's sets of games, each (its name, side B's label and
        checkpoint, its games, its first seed)."""
        seeds, past_games = round_seeds(k), self.a.past_games
        sets = [("self", f"s{k - 1:04d}b", checkpoint_of(self.out, k - 1), self.a.games - past_games, seeds["self"])]
        if past_games:
            past = draw_past(self.pool(), self.a.seed, k)
            sets.append(("past", f"p{past['step']:04d}", Path(past["checkpoint"]), past_games, seeds["past"]))
        return sets

    def play_cmds(self, k: int) -> List[List[str]]:
        """Each of round k's sets played by itself."""
        budget, limit = play_limits(self.a.play_cut_min)
        return [play_argv(f"s{k - 1:04d}", checkpoint_of(self.out, k - 1), label_b, spec_b,
                          round_dir(self.out, k) / f"games_{name}", games, seed_base, self.a.jobs, self.a.worker_games,
                          limit, self.a.max_batch, self.a.played_memories, self.a.stop_decided, self.a.play_out,
                          self.a.beside, checkpoint_of(self.out, max(0, k - 2)), self.a.stop_after)
                + ["--time-budget-min", str(budget)] for name, label_b, spec_b, games, seed_base in self.sets(k)]

    def play_dirs(self, k: int) -> List[str]:
        return [str(round_dir(self.out, k) / f"games_{name}") for name, *_ in self.sets(k)]

    def critic_cmd(self, k: int) -> List[str]:
        before = round_dir(self.out, k - 1) / "critic"
        return (["tools/critic.py", "--start", str(before if (before / "critic.pt").exists() else self.a.critic),
                 "--out", str(round_dir(self.out, k) / "critic"), "--lam", str(self.a.critic_lam),
                 "--lr", str(self.a.critic_lr), "--rows-under", str(self.a.critic_rows_under),
                 "--readings", str(self.a.critic_readings), "--sweeps", str(self.a.critic_sweeps),
                 "--throws", str(self.a.critic_throws), "--sure", str(self.a.critic_sure),
                 "--workers", str(self.a.pass_workers)]
                + (["--both-ends"] if self.a.critic_both_ends else [])
                + self.waits.options() + [f"{name}=" + ",".join(self.play_dirs(k)) for name in ("read:games", "taught")])

    def pass_cmd(self, k: int) -> List[str]:
        """Asked for once round k's games are played."""
        d, before = round_dir(self.out, k), round_dir(self.out, k - 1) / "grad.json"
        return (["tools/pg_game_pass.py", "--checkpoint", str(checkpoint_of(self.out, k - 1)),
                 "--games", *self.play_dirs(k), "--out", str(d / "grad.pt"),
                 "--device", "cuda", "--fp16", "--packed-trunk", "--workers", str(self.a.pass_workers),
                 "--streams", str(self.a.streams), "--group-decisions", str(self.a.group_decisions),
                 "--lam", str(self.a.lam)]
                + (["--both-estimates"] if self.a.both_estimates else [])
                + (["--opponent-edge"] if self.a.opponent_edge else [])
                + (["--critic-estimates", str(d / "critic" / "games.npz")] if self.a.critic is not None else [])
                + (["--came-after", str(self.a.came_after)] if self.a.came_after else [])
                + (["--near-hexes", str(self.a.near_hexes), "--near-share", str(self.a.near_share)] if self.a.near_hexes else [])
                + (["--dear-share", str(self.a.dear_share)] if self.a.dear_share != 1 else [])
                + (["--value-sweeps", str(self.a.value_sweeps), "--value-lam", str(self.a.value_lam)]
                   if self.a.value_sweeps else [])
                + (["--recompute-layers-from", str(self.a.recompute_layers_from)]
                   if self.a.recompute_layers_from is not None else [])
                + (["--turn-rows", str(self.a.turn_rows)] if self.a.turn_rows else [])
                + (["--rows-under", str(self.a.rows_under)] if self.a.rows_under else [])
                + (["--played-memories"] if any(d.glob(PLAYED_MEMORIES)) else [])
                + (["--loss-scale-from", str(before)] if before.exists() else [])
                + (["--natural-kl", str(self.a.natural_kl), "--natural-products", str(self.a.natural_products),
                    "--natural-games", str(self.a.natural_games)] if self.a.natural_kl else [])
                + (["--settled", *map(str, self.a.settled)] if self.a.settled else [])
                + self.waits.options())

    def step_cmd(self, k: int) -> List[str]:
        d = round_dir(self.out, k)
        return (["tools/pg_adam_step.py", "--checkpoint", str(checkpoint_of(self.out, k - 1)), "--grad", str(d / "grad.pt"),
                 "--lr", str(self.a.lr), "--out", str(d / "pi.pt"), "--state-out", str(d / "adam.pt")]
                + (["--state", str(round_dir(self.out, k - 1) / "adam.pt")] if k > 1 else []))

    def ready(self, k: int, part: str) -> None:
        """Starts a part of round k before its turn (module docstring). It is
        run_tool's to take over, and what goes wrong with it here is no
        reason to stop the part that has the card."""
        if self.early is None:
            return
        if part == "games":
            sets, cmds = self.sets(k), self.play_cmds(k)
            together = self.a.sets_at_once and len(sets) > 1
            part, cmd = ("games", at_once(cmds)) if together else (f"games ({sets[0][0]})", cmds[0])
        else:
            cmd = {"critic": self.critic_cmd, "pass": self.pass_cmd, "step": self.step_cmd}[part](k)
        python = self.a.tools_python if part == "step" else self.a.python
        try:
            self.early(self.out, f"round {k} {part}", cmd, f"round_{k:04d}.log", python)
        except OSError as e:
            log(self.out, f"round {k} {part}: not started early ({e})")

    # ---- a round ----------------------------------------------------------------
    def play(self, k: int) -> None:
        """Round k's sets of games: one after the other, or at the same time
        under --sets-at-once."""
        sets, cmds = self.sets(k), self.play_cmds(k)
        rc = None
        if self.a.sets_at_once and len(sets) > 1:
            rc = self.gpu_tool(f"round {k} games", at_once(cmds), f"round_{k:04d}.log", self.a.play_cut_min,
                               own=PLAY_ENDS)
        for (name, _, _, games, _), cmd in zip(sets, cmds):
            self.play_set(k, name, games, cmd, rc)

    def play_set(self, k: int, name: str, games: int, cmd: List[str], rc: Optional[int]) -> None:
        """One of round k's sets of games, unless it was played already and
        ended `rc`; played again once when short: also when every slot was
        played and more than LOST_MAX games were killed past their time (a
        server that hung, the machine asleep). Those play again."""
        d = round_dir(self.out, k) / f"games_{name}"
        tag = f"round {k} games ({name})"
        if rc is None:
            # The set is one part for the driver's ends in a row, played again or not.
            rc = self.gpu_tool(tag, cmd, f"round_{k:04d}.log", self.a.play_cut_min, own=PLAY_ENDS, part=tag)
        missing = games - count_results(d)
        if missing > LOST_MAX or (missing > 0 and rc in MATCH_SHORT):
            killed, held = forget_killed(d)
            log(self.out, f"{tag}: ended rc={rc}, short of {missing} games ({killed} killed past their time"
                          + (f", {held} of them held open by another program and left out" if held else "")
                          + "): played again once from the games on disk")
            rc = self.gpu_tool(f"{tag} again", cmd, f"round_{k:04d}.log", self.a.play_cut_min, own=PLAY_ENDS,
                               part=tag)
            missing = games - count_results(d)
        if missing > LOST_MAX:
            self.fail(f"{tag}: rc={rc} with {missing} of {games} games missing, past {LOST_MAX}")
        if missing > 0:
            log(self.out, f"{tag}: accepted with {missing} of {games} games missing (at most {LOST_MAX})")

    def round(self, k: int) -> None:
        d = round_dir(self.out, k)
        d.mkdir(parents=True, exist_ok=True)
        part = f"r{k:04d}_play"
        t_play = time.time()
        if not self.steps.done(part):
            if self.a.past_games:
                _write_json(d / "past.json", draw_past(self.pool(), self.a.seed, k))
            if self.a.critic is not None:
                self.ready(k, "critic")
            self.play(k)
            self.steps.mark(part)
        play_s = time.time() - t_play

        part = f"r{k:04d}_critic"
        t_critic, critic = time.time(), d / "critic"
        if self.a.critic is not None and not self.steps.done(part):
            for left in critic.glob("*"):       # by one cut short, which may have learned from these very games: it begins again
                left.unlink()
            self.ready(k, "pass")
            rc = self.gpu_tool(f"round {k} critic", self.critic_cmd(k), f"round_{k:04d}.log", self.a.pass_cut_min,
                               guard=self.guard(k, "ten steps"))
            if rc != 0:
                self.fail(f"round {k}'s critic ended rc={rc}")
            self.steps.mark(part)
        critic_s = time.time() - t_critic

        part = f"r{k:04d}_pass"
        grad = d / "grad.pt"
        t_pass = time.time()
        if not self.steps.done(part):
            self.ready(k, "step")
            if not self.match_after(k) and (self.a.max_rounds <= 0 or k < self.a.max_rounds):
                self.ready(k + 1, "games")
            rc = self.gpu_tool(f"round {k} pass", self.pass_cmd(k), f"round_{k:04d}.log", self.a.pass_cut_min,
                               own=(0, PASS_REFUSED), guard=self.guard(k, "group"))
            if rc != 0:
                self.fail(f"round {k}'s pass ended rc={rc}"
                          + (": an exact check failed (round log)" if rc == PASS_REFUSED else ""))
            self.steps.mark(part)
        pass_s = time.time() - t_pass
        reading = json.loads(grad.with_suffix(".json").read_text(encoding="utf-8"))

        part = f"r{k:04d}_step"
        if not self.steps.done(part):
            why = blowup(float(reading["norm"]), [float(p["grad_norm"]) for p in self.progress()])
            if why:
                self.warn(f"round {k}: {why}")
            if any(g["scale"] is not None and g["scale"] < 1.0 for g in reading["groups"]):
                self.warn(f"round {k}: a group's gradient ran at a loss scale under 1 "
                          f"({min(g['scale'] for g in reading['groups']):g}): fp16's range is short")
            self.steps.check_stop(f"round {k} step")
            rc = self.runner(self.out, f"round {k} step", self.step_cmd(k), f"round_{k:04d}.log", 30, self.a.tools_python)
            if rc != 0:
                self.fail(f"round {k}'s step ended rc={rc}"
                          + (": the step was refused (round log)" if rc == PASS_REFUSED else ""))
            step = json.loads((d / "pi.step.json").read_text(encoding="utf-8"))
            # The weight is the pass's own record of it: a pass run before a stop keeps the one it used.
            weight = reading.get("weight") or {}
            line = {"round": k, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "lr": self.a.lr,
                    "lam": weight.get("lam", 1.0), "both_estimates": weight.get("both_estimates", False),
                    **({"opponents": weight["opponents"]} if weight.get("opponents") else {}),
                    **({"critic": {r["name"]: r for r in map(json.loads, (critic / "log.jsonl").read_text(
                        encoding="utf-8").splitlines())}} if weight.get("critic") else {}),
                    "weight_mean_square": weight.get("mean_square"),
                    "weight_mean_square_at_1": weight.get("mean_square_at_1"),
                    "game_sides": reading["game_sides"], "skipped_sides": reading["skipped_sides"],
                    "decisions": reading["decisions"], "grad_norm": reading["norm"],
                    "grad_norm_by_group": reading.get("norm_by_group"),
                    "update_norm": step["update_norm"], "replay_kl": reading["replay"]["kl"],
                    **({"natural": step["natural"]} if step.get("natural") else {}),
                    "value_cross_entropy": reading["value"]["cross_entropy"],
                    "value_squared_error": reading["value"]["squared_error"],
                    **({"value_taught": reading["value"]["taught"]} if reading["value"].get("taught") else {}),
                    "pass_decisions_per_second": reading["rate"]["decisions_per_second"],
                    "peak_memory_mb": reading["peak_memory_mb"],
                    "overflows": (reading["loss_scale"] or {}).get("overflows"),
                    **({"decided": tally(d.glob("games_*/game_*.json"))} if self.a.stop_decided else {}),
                    "play_seconds": round(play_s), "pass_seconds": round(pass_s), "warning": why,
                    **({"critic_seconds": round(critic_s)} if self.a.critic is not None else {})}
            rounds = self.progress()
            if not any(p["round"] == k for p in rounds):     # a step run again writes no second line
                _write_whole(self.out / "progress.jsonl", "".join(json.dumps(p) + "\n" for p in [*rounds, line]))
            self.steps.mark(part)
            why = self.a.stop_decided and too_sure([p["decided"] for p in self.progress() if p.get("decided")],
                                                   self.a.stop_decided)
            if why:
                self.warn(f"round {k}: {why}")
            log(self.out, f"round {k} done: {reading['game_sides']} game-sides, {reading['decisions']} decisions, "
                          f"gradient norm {reading['norm']:.4g}, update norm {step['update_norm']:.4g}, value CE "
                          f"{reading['value']['cross_entropy']:.4f}, play {play_s:.0f} s, pass {pass_s:.0f} s")
        self.prune(k)

    def prune(self, done: int) -> None:
        """What a finished round no longer needs: its gradient and the
        memories its play kept, the optimizer's state and the critic of the
        round before, and the checkpoints `prunable` names. Windows refuses to delete a
        file another program has open (a virus scanner, for one): it is
        left for the prune of the next rounds, which go over the same."""
        old = [round_dir(self.out, k) / "pi.pt" for k in prunable(done, [m["step"] for m in self.pool()])]
        for k in range(max(0, done - KEEP_LATEST - 1), done + 1):
            d = round_dir(self.out, k)
            old += [d / "grad.pt", *d.glob(PLAYED_MEMORIES)]
            old += [d / "adam.pt", *(d / "critic").glob("*.pt")] if k < done else []
        refused = []
        for path in old:
            try:
                path.unlink(missing_ok=True)
            except OSError as e:
                refused.append(e)
        if refused:
            log(self.out, f"round {done}: {len(refused)} old file(s) not deleted, left for the next round's prune "
                          f"({refused[0]})")

    # ---- a match ------------------------------------------------------------------
    def match(self, k: int) -> None:
        """The network after round k against the reference; it joins the
        pool, and the kill criterion is read."""
        part = f"m{k:04d}_match"
        if self.steps.done(part):
            return
        d = self.out / "matches" / f"step_{k:04d}"
        spec = checkpoint_of(self.out, k)
        cmd = (["scripts/match_local.py", "--label", f"s{k:04d}", "--checkpoint", str(spec), "--out", str(d),
                "--games", str(self.a.match_games), "--sampled-candidate", "--python", self.a.python,
                "--tools-python", self.a.tools_python, "--jobs", str(self.a.jobs),
                "--worker-games", str(self.a.worker_games), "--normal-priority"]
               + (["--max-batch", str(self.a.max_batch)] if self.a.max_batch > 0 else [])
               + (["--games-per-h", str(self.a.match_games_per_h)] if self.a.match_games_per_h > 0 else []))
        # The loop waits and steps aside for the match as for its other
        # tools, so the match's cut counts only the time it runs. Its own
        # stops (OWN_STOPS) and an end after a start it rode out itself are
        # not ridden out again. Its games keep run_elo_batch's own limit, the
        # 20 min the legs' matches pass by name (MATCH_GAME_TIMEOUT_MIN).
        rc = self.gpu_tool(f"match at step {k}", cmd, "matches.log", self.a.match_cut_min, own=(0, *OWN_STOPS),
                           rode_out=lambda: len(driver_ends(d)))
        if rc == EXIT_HALTED:
            why = f"the match at step {k} stopped itself (rc {EXIT_HALTED})"
            write_stop(self.out, why)
            raise Stopped(why)
        result = _read_json(d / "result.json", None)
        if rc != 0 or result is None or result.get("elo") is None or not result.get("complete"):
            self.fail(f"the match at step {k} ended rc={rc} without a complete fit ({d})")
        matches = self.matches() + [{"step": k, "elo": float(result["elo"]), "se": float(result["se"]),
                                     "decisive": int(result["decisive"]), "wins": int(result["wins"]),
                                     "time": time.strftime("%Y-%m-%d %H:%M:%S")}]
        _write_json(self.out / "matches.json", matches)
        pool = self.pool()
        if k not in [m["step"] for m in pool]:
            pool.append({"step": k, "checkpoint": str(spec), "sha256": file_sha256(spec)})
            _write_json(self.out / "pool.json", pool)
        self.steps.mark(part)
        log(self.out, f"match at step {k}: {result['elo']:+.1f} +- {result['se']:.1f} Elo against the reference "
                      f"({result['wins']} of {result['decisive']} decisive games)")
        why = kill_reason(matches)
        if why:
            write_stop(self.out, f"kill criterion: {why}")
            log(self.out, f"KILL CRITERION: {why}")
            raise SystemExit(EXIT_KILL)

    # ---- the run -------------------------------------------------------------------
    def start(self) -> None:
        """Round 0: the start network's copy, the first pool member."""
        d = round_dir(self.out, 0)
        if not self.steps.done("r0000_step"):
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / "pi.pt.tmp"
            shutil.copyfile(self.a.start, tmp)
            os.replace(tmp, d / "pi.pt")
            earlier = _read_json(self.a.past_from, []) if self.a.past_from else []
            _write_json(self.out / "pool.json",
                        [{"step": 0, "checkpoint": str(d / "pi.pt"), "sha256": file_sha256(d / "pi.pt")}]
                        + [{**m, "step": EARLIER + i} for i, m in enumerate(earlier)])
            self.steps.mark("r0000_step")

    def match_after(self, k: int) -> bool:
        return k % self.a.match_every == 0 or k == self.a.early_match

    def run(self) -> int:
        try:
            return self.rounds()
        finally:
            end_early(self.out)

    def rounds(self) -> int:
        self.waits.close_open()
        self.start()
        self.match(0)
        k = self.last_done()
        if k and self.match_after(k):
            self.match(k)                         # a run stopped between a round and its match
        while self.a.max_rounds <= 0 or k < self.a.max_rounds:
            self.steps.check_stop(f"round {k + 1}")
            k += 1
            self.round(k)
            if self.match_after(k):
                self.match(k)
        log(self.out, f"the run reached its {self.a.max_rounds} rounds")
        return 0


def check_config(out: Path, config: dict) -> None:
    """The run's configuration in out/config.json: written at the first
    start, and a later start with another one is refused. An entry that
    only this code names is added to the file, and one that only the file
    has stays there: the run can go to newer code and come back."""
    path = out / "config.json"
    saved = _read_json(path, {})
    diff = {k: (saved[k], config[k]) for k in sorted(saved) if k in config and saved[k] != config[k]}
    if diff:
        raise SystemExit(f"CONFIG_DIFFERS: {out} was started with another configuration: {diff}")
    added = {k: v for k, v in config.items() if k not in saved}
    if added:
        _write_json(path, {**saved, **added})
    if saved and added:
        log(out, f"config.json has a new entry from this start on: {added}")
    unread = {k: v for k, v in saved.items() if k not in config}
    if unread:
        log(out, f"config.json has entries that this code does not compare: {unread}")


def reference() -> str:
    """The player the matches are against: its checkpoint and its decode."""
    ref = reference_player.load()
    return (f"{ref['label']} {ref['checkpoint_sha256']}, memory {ref.get('memory_slots')}, "
            f"{json.dumps(ref['decode'], sort_keys=True)}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="the run's directory (resumed when it exists)")
    ap.add_argument("--start", type=Path, required=True, help="the network the run starts from")
    ap.add_argument("--lr", type=float, required=True, help="the learning rate (a change is a numbered departure)")
    ap.add_argument("--natural-kl", type=float, default=0.0, metavar="KL",
                    help="the policy takes a natural step of this KL a decision each round, and --lr moves the value head "
                         "alone (0: Adam's step for all; a change is a numbered departure)")
    ap.add_argument("--natural-products", type=int, default=4, metavar="N",
                    help="with --natural-kl: products with the policy's Fisher matrix that a step is solved with")
    ap.add_argument("--natural-games", type=int, default=8, metavar="N",
                    help="with --natural-kl: games each product is taken over, and as many more that read the step's KL")
    ap.add_argument("--settled", type=Path, nargs="+", default=[], metavar="WAY.pt",
                    help="with --natural-kl: directions that the step leaves out, along which matches have told how far to go")
    ap.add_argument("--lam", type=float, default=1.0,
                    help="the pass's weight: each later change of the value estimate counts for this much of the "
                         "one before it (1: the result less the estimate; a change is a numbered departure)")
    ap.add_argument("--both-estimates", action="store_true",
                    help="the pass's value estimate of a decision is the mean of its side's own and the other side's "
                         "latest one, sign turned (a change is a numbered departure)")
    ap.add_argument("--opponent-edge", action="store_true",
                    help="in a round's games against a past self the pass's value estimates know how much better than it "
                         "the network is, by those games' results (a change is a numbered departure)")
    ap.add_argument("--critic", type=Path, default=None, metavar="DIR",
                    help="a critic's estimates weigh the pass's decisions in the players' place, and it learns from each round's "
                         "games: the one that tools/critic.py left in DIR, in the first round that has a critic, and after it "
                         "always the round before's (a numbered departure)")
    ap.add_argument("--beside", type=int, default=0, metavar="M",
                    help="M more moves are drawn at each walk of a unit (its other walks) and each recruit (the others) and not "
                         "played; the critic says what each leads to, and the pass weighs them, --lam aside (a numbered departure)")
    ap.add_argument("--came-after", type=float, default=0.0, metavar="SHARE",
                    help="with --beside: the move played weighs SHARE of what came after it besides, by the critic and --lam, and "
                         "so do fights and the ends of turns, beside which nothing is drawn (a numbered departure)")
    ap.add_argument("--near-hexes", type=int, default=0, metavar="HEXES",
                    help="with --critic: where a walk goes is credited with what its own unit does and meets afterwards and with "
                         "what happens this near the hex it set out from, by --lam, not with all that came after (0: with all)")
    ap.add_argument("--near-share", type=float, default=1.0, metavar="SHARE",
                    help="how much that weighs, where --came-after weighs the rest and where nothing was drawn beside")
    ap.add_argument("--dear-share", type=float, default=1.0, metavar="SHARE",
                    help="with --critic: what came after a move weighs SHARE of itself on whether a unit, a recruit or the end is "
                         "next, on attack or walk, and on what is recruited and where (1: as on the rest)")
    ap.add_argument("--critic-lam", type=float, default=0.95, help="the lambda of the returns that the critic is taught")
    ap.add_argument("--critic-lr", type=float, default=3e-5, help="the critic's learning rate")
    ap.add_argument("--critic-rows-under", type=float, default=0.0, metavar="LENGTH",
                    help="the critic's way back goes over drawn rows, as the pass's with --rows-under (0: over every row)")
    ap.add_argument("--critic-readings", type=float, default=1.0, metavar="SHARE",
                    help="of a game that it learns from the critic makes this share of the readings, drawn at random; of one whose "
                         "decisions the pass weighs by its word it makes all")
    ap.add_argument("--critic-throws", type=int, default=0, metavar="N",
                    help="each fight's dice are thrown so many times more, and the critic's returns, and its word right after a fight, "
                         "leave their luck out (0: as they fell)")
    ap.add_argument("--critic-sure", type=float, default=1.0, metavar="WORD",
                    help="the critic learns nothing from a round's turns before which it was surer than this of who wins (0: even, 1: "
                         "certain), by what it said when it read the round's games")
    ap.add_argument("--critic-both-ends", action="store_true",
                    help="the critic reads the round's games from both ends of their boards, and a word is the mean of the two; of its "
                         "sweeps over them every second one is from the other ends")
    ap.add_argument("--critic-sweeps", type=int, default=1, metavar="N",
                    help="how many times the critic goes over a round's games to learn from them")
    ap.add_argument("--value-sweeps", type=int, default=0, metavar="N",
                    help="each round teaches the value head by many steps, N times over the decisions of its games against "
                         "itself, and --lr does not move it (0: one step at --lr; a change is a numbered departure)")
    ap.add_argument("--value-lam", type=float, default=0.95,
                    help="with --value-sweeps: the lambda of the returns it is taught (1: the bare results; a change is a "
                         "numbered departure)")
    ap.add_argument("--games", type=int, default=GAMES)
    ap.add_argument("--past-games", type=int, default=PAST_GAMES)
    ap.add_argument("--past-from", type=Path, default=None, metavar="POOL",
                    help="read at the first start: a file like a run's pool.json, whose networks are past selves from the "
                         "first round on (earlier lines of this network, or others that play as well)")
    ap.add_argument("--match-every", type=int, default=MATCH_EVERY)
    ap.add_argument("--match-games", type=int, default=MATCH_GAMES)
    ap.add_argument("--early-match", type=int, default=0, help="one more match after this round (0: none)")
    ap.add_argument("--max-rounds", type=int, default=0, help="stop after this round (0: run until stopped)")
    ap.add_argument("--seed", type=int, default=20261117, help="the past selves' draws")
    ap.add_argument("--streams", type=int, default=32, help="the pass's game-sides a group")
    ap.add_argument("--group-decisions", type=int, default=8192, help="the pass's decisions a group")
    ap.add_argument("--recompute-layers-from", type=int, default=None, metavar="TOKENS",
                    help="the pass recomputes each trunk layer in turn in the steps of at least this many tokens, "
                         "for less of the card's memory (tools/pg_game_pass.py; default: in none)")
    ap.add_argument("--turn-rows", type=int, default=0,
                    help="rows a forward of the pass holds at most, of a network that reads a side's turn as one "
                         "sequence (tools/pg_game_pass.py; 0: the tool's default)")
    ap.add_argument("--rows-under", type=float, default=0.0, metavar="LENGTH",
                    help="the pass goes back over drawn rows: one whose gradient is shorter than this with the chance of "
                         "its length over it (tools/pg_game_pass.py; 0: over every row; a change is a numbered departure)")
    ap.add_argument("--played-memories", action="store_true",
                    help="the play keeps the memory each decision read, about 8 GB a round at the larger shape, "
                         "and the pass walks back over them with one forward a decision, not two")
    ap.add_argument("--stop-decided", type=float, default=0.0, metavar="T",
                    help="a round's game ends once the mean of both sides' win estimates passes T, which then stands "
                         "for its result (tools/decided_games.py; 0: none does; a change is a numbered departure)")
    ap.add_argument("--play-out", type=float, default=0.2, metavar="SHARE",
                    help="with --stop-decided: the share of a round's games that is played to the end all the same")
    ap.add_argument("--stop-after", type=int, default=0, metavar="N",
                    help="with --stop-decided: a round's game that has N commands ends whatever the estimates say, and "
                         "their mean stands for its result (0: none does; a change is a numbered departure)")
    ap.add_argument("--sets-at-once", action="store_true",
                    help="a round's games against itself and those against its past self are played at the same time")
    ap.add_argument("--pass-workers", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=JOBS)
    ap.add_argument("--worker-games", type=int, default=WORKER_GAMES)
    ap.add_argument("--max-batch", type=int, default=0,
                    help="positions a forward of the play and of the match holds at most (0: the games in "
                         "flight). The shape ten times larger needs one: by proportion a forward of 96 "
                         "positions would take about 1.5 s on the RX 6600")
    ap.add_argument("--match-games-per-h", type=float, default=0.0,
                    help="the match's rate, for its own time limits (0: scripts/match_local.py's, which is "
                         "today's shape's)")
    ap.add_argument("--play-cut-min", type=float, default=45.0,
                    help=f"a set of games' cut; its time budget is this less {PLAY_DRAIN_MIN}, and a game's time "
                         f"limit {GAME_TIMEOUT_MIN} min or that budget when it is shorter")
    ap.add_argument("--pass-cut-min", type=float, default=90.0)
    ap.add_argument("--match-cut-min", type=float, default=120.0)
    ap.add_argument("--python", default=sys.executable, help="the interpreter of the GPU tools (the ROCm venv)")
    ap.add_argument("--tools-python", default=None, help="the interpreter of the CPU tools (default: .venv)")
    ap.add_argument("--normal-priority", action="store_true")
    ap.add_argument("--yield-gpu", type=float, default=0.0, metavar="PCT",
                    help="step aside while another process uses at least PCT%% of a GPU engine")
    ap.add_argument("--yield-gpu-mb", type=float, default=0.0, metavar="MB",
                    help="step aside, and do not start, while other programs hold at least MB of the "
                         "card's memory (a game left open holds it without using the card's time); 0 "
                         "(the default) does not read it")
    ap.add_argument("--yield-quiet-min", type=float, default=10.0)
    ap.add_argument("--keep-awake", action="store_true")
    ap.add_argument(COPIES_IN_QUEUE, action="store_true",
                    help="the pass's copies go in the kernels' queue, and it waits at no copy and no launch, until "
                         "LAUNCH_WAIT stands in --out (module docstring; training/metrics/no_drain_20261219)")
    ap.add_argument("--order-test", type=Path, default=None, metavar="DIR",
                    help=f"with {COPIES_IN_QUEUE}: the folder of the order test the mode runs on, whose "
                         "verdict.json names its driver (scripts/unwaited.py)")
    args = ap.parse_args(argv)
    if args.copies_in_queue != (args.order_test is not None):
        ap.error(f"{COPIES_IN_QUEUE} and --order-test go together: the mode runs only on the driver its order "
                 f"test read PASS on")
    if not 0 <= args.past_games < args.games or args.match_every < 1 or args.match_games < 1:
        ap.error("--past-games must lie in 0..games-1, --match-every and --match-games be positive")
    if args.games - args.past_games > PAST_SEED_OFFSET or args.past_games > ROUND_SEEDS - PAST_SEED_OFFSET:
        ap.error(f"a round's games must fit its seeds ({PAST_SEED_OFFSET} of self-play and {ROUND_SEEDS - PAST_SEED_OFFSET} against its past)")
    if not args.lr > 0:
        ap.error("--lr must be positive")
    if not (0.0 <= args.lam <= 1.0 and 0.0 <= args.value_lam <= 1.0) or args.value_sweeps < 0:
        ap.error("--lam and --value-lam must lie in 0..1, and --value-sweeps is 0 at least")
    if args.value_sweeps and not args.both_estimates:
        ap.error("--value-sweeps goes with --both-estimates: the returns are over the mean that the lesson reads")
    if args.critic is not None and not (args.critic / "critic.pt").is_file():
        ap.error("--critic names a folder that tools/critic.py wrote")
    if args.beside < 0 or (args.beside and args.critic is None):
        ap.error("--beside is 0 at least, and goes with --critic: it says what the moves not played lead to")
    if args.came_after < 0 or (args.came_after and not args.beside):
        ap.error("--came-after is 0 at least, and goes with --beside: without drawn moves --lam alone weighs what came after")
    if args.near_hexes < 0 or args.near_share < 0 or (args.near_hexes and args.critic is None):
        ap.error("--near-hexes and --near-share are 0 at least, and go with --critic, whose word they read")
    if args.dear_share <= 0 or (args.dear_share != 1 and args.critic is None):
        ap.error("--dear-share is above 0, and goes with --critic")
    if not (0.0 <= args.critic_lam <= 1.0 and args.critic_lr > 0 and args.critic_rows_under >= 0 and args.critic_sweeps >= 1
            and args.critic_throws >= 0 and 0.0 < args.critic_readings <= 1.0 and 0.0 < args.critic_sure <= 1.0):
        ap.error("--critic-lam must lie in 0..1, --critic-lr be positive, --critic-rows-under and --critic-throws 0 at least, "
                 "--critic-sweeps 1, and --critic-readings and --critic-sure lie over 0, 1 at most")
    if args.past_from is not None and not all(Path(m["checkpoint"]).is_file() for m in _read_json(args.past_from, [{"checkpoint": ""}])):
        ap.error("--past-from names a file like pool.json, whose networks are all there")
    if args.natural_kl < 0 or args.rows_under < 0 or args.natural_products < 1 or args.natural_games < 1:
        ap.error("--natural-kl and --rows-under are 0 at least, --natural-products and --natural-games 1")
    if args.settled and not (args.natural_kl and all(p.is_file() for p in args.settled)):
        ap.error("--settled names files that are there, and goes with --natural-kl")
    if not (0 <= args.stop_decided < 1 and 0 < args.play_out <= 1):
        ap.error("--stop-decided is an estimate under 1, and --play-out a share over 0")
    if args.stop_after < 0 or (args.stop_after and not args.stop_decided):
        ap.error("--stop-after is a number of commands and goes with --stop-decided")
    if args.max_batch < 0 or args.match_games_per_h < 0:
        ap.error("--max-batch and --match-games-per-h cannot be negative")
    if not args.play_cut_min > PLAY_DRAIN_MIN:
        ap.error(f"--play-cut-min must exceed {PLAY_DRAIN_MIN}: the play's time budget is the cut less that")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.tools_python is None:
        args.tools_python = default_tools_python(REPO)
    args.out.mkdir(parents=True, exist_ok=True)
    LaunchWaits(args.out, None, "pass").close_open()       # also at a start that the STOP file ends
    if (args.out / "STOP").exists():
        why = (args.out / "STOP").read_text(encoding="utf-8", errors="replace").strip()
        log(args.out, f"STOP found ({why}): not starting; delete it to resume")
        return EXIT_STOP
    if not (args.out / "r0000_step.done").exists() and not args.start.is_file():
        raise SystemExit(f"--start {args.start}: no such file")
    require_visible_gpu()
    check_config(args.out, {"start_sha256": file_sha256(args.start) if args.start.is_file() else None,
                            "match_every": args.match_every,
                            "early_match": args.early_match,
                            "match_games": args.match_games, "seed": args.seed, "slots": SLOTS,
                            "seed_base": SEED_BASE, "round_seeds": ROUND_SEEDS, "streams": args.streams,
                            "group_decisions": args.group_decisions, "reference": reference()})
    if not args.normal_priority:
        below_normal_priority()
    if args.keep_awake:
        keep_awake()
    log(args.out, f"simple loop: out {args.out}, start {args.start}, lr {args.lr:g}"
                  f"{f' and a natural step of KL {args.natural_kl:g} for the policy' if args.natural_kl else ''}"
                  f", lambda {args.lam:g}"
                  f"{' over both sides estimates' if args.both_estimates else ''}"
                  f"{' that know the opponent' if args.opponent_edge else ''}"
                  f"{f', the lesson by the critic of {args.critic}' if args.critic is not None else ''}"
                  f"{', who reads from both ends of a board' if args.critic_both_ends else ''}"
                  f"{f' with {args.beside} more moves drawn at each decision' if args.beside else ''}"
                  f"{f' and {args.came_after:g} of what came after the one played' if args.came_after else ''}"
                  f"{f', where a walk goes by {args.near_share:g} of what came within {args.near_hexes} hexes' if args.near_hexes else ''}"
                  f"{f', the dear parts of a decision by {args.dear_share:g} of it' if args.dear_share != 1 else ''}"
                  f"{f' and are taught {args.value_sweeps} times a round at lambda {args.value_lam:g}' if args.value_sweeps else ''}, "
                  f"{args.games} games a round "
                  f"({args.past_games} against a past self), "
                  + (f"ended at an estimate of {args.stop_decided:g} but for {args.play_out:g} of them, "
                     if args.stop_decided else "")
                  + (f"or after {args.stop_after} commands, " if args.stop_after else "")
                  + f"a match every {args.match_every} rounds, python "
                  f"{args.python}, tools {args.tools_python}"
                  + (f", the pass's copies in the kernels' queue on {args.order_test}" if args.copies_in_queue else ""))
    loop = Loop(args)
    try:
        return loop.run()
    except Stopped as e:
        log(args.out, f"STOPPED: {e}; delete the STOP file to resume")
        return EXIT_STOP if "STOP found" in str(e) else EXIT_FAILED
    except RunFailed as e:
        log(args.out, f"FAILED: {e}; the STOP file is written")
        return EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
