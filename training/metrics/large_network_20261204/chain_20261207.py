"""The desktop's runs of 2026-12-07, one after the other, each when the card
is free (docs/simple_loop_prereg_20261117.md, departure 13;
docs/large_network_prereg_20261204.md, step 5):

1. the RX 6600's kernel tests of the distance term, which the merge of
   feature/option-places could not run (the card was in use);
2. round 1027's network and optimizer state widened to unit rows 3, the
   originals kept beside them as pi.rows2.pt and adam.rows2.pt, and the
   games round 1028 had played before the stop set aside;
3. the switch match of the widened network, and its gate;
4. the simple loop's rounds 1028 to 1040, then a STOP file in its
   directory again;
5. the level the two matches read under the new inputs, against the
   series (a reading: it decides nothing since 2026-12-08);
6. the teaching in legs (scripts/teach_legs_local.py), which no match's
   reading ends (the user, 2026-12-08: "I said no limit!"); the 0.998
   average of the weights plays the matches (item 17, change 2). It ends
   after the match at step LAST_STEP, with stored games left (item 26);
6b. the same network, from the last average that teaching left, made to
   read a side's turn as one sequence and taught the small network's whole
   laws at every decision of the stored games, in legs as before, up to the
   match at step TURNS_LAST_STEP (item 26);
7. the simple loop from the last average of the weights that played a
   leg's match, with the larger shape's settings and no last round (the
   same registration, step 7). Once it has begun (its r0000_step.done), a
   start goes straight on with it, from its own folder: it asks nothing of
   the parts before. Items 25 and 26 say how to go back to the teaching:
   with these last steps, its ENDED deleted and that folder moved away, a
   start would begin the loop anew.

    set HIP_VISIBLE_DEVICES=1
    <.venv>/python training/metrics/large_network_20261204/chain_20261207.py

It runs from the checkout that holds it (a worktree pinned at the launch's
commit), with the main checkout's .venv for the CPU tools and the ROCm
venv for the GPU's. Each part leaves a marker in --out and a line in its
runner.log, and the same command goes on after the last marker. A STOP
file in --out ends it before the next part, and a part that fails writes
one. One in the teaching's folder keeps the loop from starting after it.
No part starts while the machine's user's programs have the card
(scripts/gpu_yield.py): 25% of an engine, or as much of its memory as
would leave the part too little. That is 4,000 MB for the loop's parts
(the registrations' departures of 2026-12-08: at 2,600 MB for every part,
the desktop's ordinary programs held the rounds back), 4,200 MB for the
teaching's pass, 4,650 MB for a leg's match, and 4,300 MB for the
larger network's own games (departures 6, 19 and 20 of the larger network's
registration, and OWN_MB below). A step of the teaching starts keeping
its layers together under 3,400 MB, which takes more of the card, and
the steps after it go on under 3,700 MB (departures 9 and 10,
2026-12-14). Over that, the largest time steps alone recompute theirs in
turn (departure 19). The copies of the teaching, and of
the loop's pass in step 7, go in the kernels' queue, and the runtime
waits at no copy and no launch, until anything goes wrong
(scripts/unwaited.py, "The wait for the card";
training/metrics/no_drain_20261219/README.md, the copies-in-queue mode), and
only on the display driver of the order test whose verdict.json this
checkout tracks: pause E's, PASS on 2026-12-19
(training/metrics/pause_e_20261219/result/order). On another driver, or
after a start of the display driver logged since the anchor, they run
serialized until an order test's verdict on the driver then installed,
ended after that start, is tracked at a new pin (scripts/mode_driver.py,
AGAIN; scripts/unwaited.py, "The driver the copies-in-queue mode runs
on").
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.gpu_yield import GpuYield, tree_pids  # noqa: E402
from scripts.local_machine import (  # noqa: E402
    COPIES_IN_QUEUE, SERIALIZE_ENV, display_resets_since, keep_awake, log, require_visible_gpu, write_stop,
)
from scripts.unwaited import LAUNCH_WAIT  # noqa: E402

HOME = Path.home()
RUNS = HOME / "wesnoth_runs"
LOOP = RUNS / "simple_loop"
TEACH = RUNS / "large_network" / "teaching"
TURNS = RUNS / "large_network" / "turns"          # the teaching in the turn form (item 26)
LAWS = RUNS / "large_network" / "laws"            # its teacher's laws at the stored games' decisions, a file a game-side
BIG_LOOP = RUNS / "large_network" / "loop"
FRESH = RUNS / "large_network" / "fresh_d1024_l12_seed20261204.pt"
LOOP_START = RUNS / "rounds_local" / "round_22" / "pi.pt"
ROCM = str(HOME / "venvs" / "wesnoth_rocm" / "Scripts" / "python.exe")
TOOLS = str(HOME / "Desktop" / "perso" / "projects" / "wesnoth_ai" / ".venv" / "Scripts" / "python.exe")
PYTEST_LOCKED = str(RUNS / "tools" / "pytest_locked.py")           # the machine's one pytest lock
# The order test the copies-in-queue mode runs on, for the teaching and the loop's pass: pause E's, PASS on
# 2026-12-19, its verdict.json as tracked in this checkout (the same content as the one in the runs' folder),
# so that the verdict the mode runs on is the run's pin's. Another driver, or a start of the display driver
# logged since the anchor, runs them serialized until an order test's verdict on the driver then installed,
# ended after that start, is tracked here at a new pin (scripts/mode_driver.py, AGAIN).
MODE_ORDER_TEST = REPO / "training" / "metrics" / "pause_e_20261219" / "result" / "order"

LAST_ROUND, END_ROUND = 1027, 1040
STOPPED_BY_THE_USER = "Stopped on the user's word, 2026-12-04"       # how the loop's STOP file begins
# The card holds 8,176 MB. The loop's pass was read at 1,796 MB (2026-12-08): its level leaves it at least
# that much. The teaching's pass held up to 3,440 MB as long as it had met no time step of IN_TURN_FROM tokens (by
# its log, 2026-12-14 to 12-24), and up to 2,740 with every time step's layers in turn. With the larger ones in turn
# it should hold a little more than the 3,440 (item 19). A leg's match held 2,988 MB with a forward capped at 8
# positions, 2,172 of them the larger network's server. Their levels leave each that much and 500 MB, the teaching's
# at its largest time steps less. The larger network's own games hold the most in their pass, 3,375 MB with its
# largest time steps in turn; the two servers of those against a past self hold 2,904 together (2026-12-26,
# training/metrics/serve_memory_20261225). OWN_MB leaves the pass that and 500.
LOOP_MB, TEACH_MB, MATCH_MB, OWN_MB = 4000, 4200, 4650, 4300
# A step of the teaching with its layers kept together was read at 3,702 MB on the largest group of a chunk, and
# is 3,975 MB by the same formula for the heaviest step of 14 chunks (2026-12-14, departure 9): 8,176 less
# that, less 500 MB. With more held by the other programs, a fresh process recomputes in turn the layers of the
# time steps from IN_TURN_FROM tokens up. A step starts keeping them together 300 MB lower, the margin departure 6
# took over what the other programs were seen to hold, so that a reading near the level does not turn the choice at
# every step.
KEEP_LAYERS_MB, KEEP_LAYERS_UNTIL_MB = 3400, 3700
# Time steps this large hold 1.9% of the tokens (steps 8,001 to 8,470): one more forward of their layers should cost
# half a percent of the time. With every time step's layers in turn, as until departure 19 (2026-12-25), a decision
# took 20 to 25% longer.
IN_TURN_FROM = 2750
LAST_STEP = 10000      # the last leg of the teaching of decisions one by one (item 26), a multiple of the legs' 1,000
FORWARD_CAP = 8        # positions a forward of the larger network's play holds at most, in every game it plays
TURNS_LAST_STEP = 3000 # the leg of the turn form's teaching after which the network plays its own games (item 26)
TURN_ROWS = 4000       # rows a forward of whole turns holds at most, in the teaching and in the loop's pass
TURN_JOBS = 32         # games in flight where the larger network plays in the turn form: a game's open turn is about 40 MB
MATCH_AVERAGE = "0.998"           # the average of the weights that plays the legs' matches (item 17, change 2)
YIELD_LOOP = ["--yield-gpu", "25", "--yield-gpu-mb", str(LOOP_MB)]
YIELD_TEACH = ["--yield-gpu", "25", "--yield-gpu-mb", str(TEACH_MB), "--match-yield-gpu-mb", str(MATCH_MB)]
YIELD_OWN = ["--yield-gpu", "25", "--yield-gpu-mb", str(OWN_MB)]
# Departure 13's numbers: the series of 26 matches, one match's standard error.
SERIES, SERIES_SE, MATCH_SE = 195.6, 2.8, 14.4
GATE = SERIES - 3 * MATCH_SE                                          # +152.4: the switch match's gate


def own_games_begun() -> bool:
    """Whether the network's own games have started: the loop's marker of its start network's copy."""
    return (BIG_LOOP / "r0000_step.done").is_file()


class Chain:
    def __init__(self, out: Path):
        self.out = out
        self.gpu_yield = GpuYield(threshold=25.0, memory_mb=float(LOOP_MB))

    # ---- markers, stops ---------------------------------------------------
    def done(self, part: str) -> bool:
        return (self.out / f"{part}.done").exists()

    def mark(self, part: str, note: str = "") -> None:
        (self.out / f"{part}.done").write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {note}\n", encoding="utf-8")
        log(self.out, f"{part}: done. {note}")

    def stop_asked(self) -> Optional[str]:
        return "a STOP file" if (self.out / "STOP").exists() else None

    def fail(self, why: str) -> None:
        log(self.out, f"STOPPED: {why}")
        write_stop(self.out, why)
        raise SystemExit(5)

    def run(self, part: str, python: str, cmd: List[str], env: Optional[dict] = None) -> int:
        """One command from the checkout, its output in <part>.log."""
        log(self.out, f"{part}: {' '.join(cmd[:2])} ...")
        with open(self.out / f"{part}.log", "a", encoding="utf-8") as f:
            f.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {python} {' '.join(cmd)}\n")
            f.flush()
            return subprocess.run([python, "-u"] + cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
                                  env={**os.environ, **(env or {})}).returncode

    def wait_for_the_card(self, part: str) -> None:
        def own():
            return tree_pids(os.getpid())
        busy = self.gpu_yield.busy_now(own())
        if not busy:
            return
        log(self.out, f"{part}: not started, the GPU is the user's ({busy}): waiting")
        why = self.gpu_yield.wait_until_quiet(own, every_s=60.0, log=lambda m: log(self.out, f"{part}: {m}"),
                                              stop=self.stop_asked)
        if why:
            log(self.out, f"{part}: {why}: stopped while waiting for the GPU")
            raise SystemExit(2)

    # ---- the parts ----------------------------------------------------------
    def kernel_tests(self) -> None:
        part = "1_kernel_tests"
        if self.done(part):
            return
        self.wait_for_the_card(part)
        t0 = time.time()
        rc = self.run(part, ROCM, [PYTEST_LOCKED, "tests/test_hip_distance.py", "tests/test_hip_kernels.py",
                                   "-rfEs", "-q", "-p", "no:cacheprovider"], env=SERIALIZE_ENV)
        if display_resets_since(t0):
            self.fail("a display-driver reset during the kernel tests")
        if rc != 0:
            self.fail(f"the RX 6600's kernel tests ended rc={rc} ({self.out / (part + '.log')})")
        self.mark(part)

    def widen(self) -> None:
        part = "2_widen"
        if self.done(part):
            return
        d = LOOP / f"round_{LAST_ROUND:04d}"
        pool = json.loads((LOOP / "pool.json").read_text(encoding="utf-8"))
        if LAST_ROUND in [int(m["step"]) for m in pool]:
            self.fail(f"round {LAST_ROUND} is a pool member: its hash in pool.json would change")
        # The run was stopped inside round 1028: its games on disk were played by the network before the
        # widening, on the old code. They are kept aside (under a name no round_* reader meets), and the
        # round is played again from its seeds.
        left = LOOP / f"round_{LAST_ROUND + 1:04d}"
        aside = LOOP / "switch_rows3" / f"round_{LAST_ROUND + 1:04d}_played_on_rows2"
        if left.exists():
            if aside.exists() or (LOOP / f"r{LAST_ROUND + 1:04d}_play.done").exists():
                self.fail(f"{left} holds a round that is not the one stopped on 2026-12-04: it is left alone")
            aside.parent.mkdir(parents=True, exist_ok=True)
            os.replace(left, aside)
            log(self.out, f"{part}: round {LAST_ROUND + 1}'s games of 2026-12-04 are kept in {aside}")
        for name in ("pi", "adam"):                         # the originals, kept once
            if not (d / f"{name}.rows2.pt").exists():
                tmp = d / f"{name}.rows2.pt.tmp"
                shutil.copyfile(d / f"{name}.pt", tmp)
                os.replace(tmp, d / f"{name}.rows2.pt")
        rc = self.run(part, TOOLS, ["tools/widen_unit_rows.py", "--checkpoint", str(d / "pi.rows2.pt"),
                                    "--out", str(d / "pi.rows3.pt"), "--state", str(d / "adam.rows2.pt"),
                                    "--state-out", str(d / "adam.rows3.pt")])
        if rc != 0:
            self.fail(f"the widening ended rc={rc} ({self.out / (part + '.log')})")
        record = json.loads((d / "pi.rows3.widen.json").read_text(encoding="utf-8"))
        if (record["from_version"], record["to_version"]) != (2, 3) or record["state"]["step"] != LAST_ROUND:
            self.fail(f"the widening's record is not round {LAST_ROUND}'s from version 2 to 3: {record}")
        os.replace(d / "pi.rows3.pt", d / "pi.pt")
        os.replace(d / "adam.rows3.pt", d / "adam.pt")
        self.mark(part, f"checkpoint {record['checkpoint_sha256'][:12]}, optimizer state at step {LAST_ROUND}")

    def match_result(self, d: Path) -> Optional[dict]:
        path = d / "result.json"
        result = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        return result if result.get("elo") is not None and result.get("complete") else None

    def switch_match(self) -> dict:
        part = "3_switch_match"
        d = LOOP / "switch_rows3" / "match"
        if not self.done(part):
            t0 = time.time()
            rc = self.run(part, ROCM, [
                "scripts/match_local.py", "--label", f"s{LAST_ROUND}r3",
                "--checkpoint", str(LOOP / f"round_{LAST_ROUND:04d}" / "pi.pt"), "--out", str(d), "--games", "800",
                "--sampled-candidate", "--python", ROCM, "--tools-python", TOOLS, "--jobs", "96",
                "--worker-games", "8", "--keep-awake"] + YIELD_LOOP)
            if display_resets_since(t0):
                self.fail("a display-driver reset during the switch match")
            result = self.match_result(d)
            if rc != 0 or result is None:
                self.fail(f"the switch match ended rc={rc} without a complete fit ({d})")
            self.mark(part, f"{result['elo']:+.1f} +- {result['se']:.1f} Elo ({result['wins']} of "
                            f"{result['decisive']} decisive games)")
        result = self.match_result(d)
        if result["elo"] < GATE:
            self.fail(f"the switch match reads {result['elo']:+.1f}, below the gate {GATE:+.1f}: no round starts")
        return result

    def rounds(self) -> None:
        part = "4_rounds"
        if self.done(part):
            return
        stop = LOOP / "STOP"
        if stop.exists():
            why = stop.read_text(encoding="utf-8").strip()
            if not why.startswith(STOPPED_BY_THE_USER):
                self.fail(f"the loop's STOP file is not the one of 2026-12-04 ({why}): it is left alone")
            stop.unlink()
            log(self.out, f"{part}: the loop's STOP file of 2026-12-04 is deleted for rounds "
                          f"{LAST_ROUND + 1} to {END_ROUND}")
        rc = self.run(part, TOOLS, [
            "scripts/simple_loop_local.py", "--out", str(LOOP), "--start", str(LOOP_START), "--lr", "1e-5",
            "--lam", "0.99", "--early-match", "6", "--python", ROCM, "--tools-python", TOOLS, "--keep-awake",
            "--max-rounds", str(END_ROUND)] + YIELD_LOOP)
        if rc != 0 or not (LOOP / f"m{END_ROUND:04d}_match.done").exists():
            self.fail(f"the loop ended rc={rc} before round {END_ROUND}'s match (its runner.log says why)")
        stop.write_text(f"Stopped after round {END_ROUND}: the rounds of departure 13 are played "
                        f"({time.strftime('%Y-%m-%d')}). No relaunch without the user's word.\n", encoding="utf-8")
        self.mark(part)
        # Departure 13's fourth reading: the new column's weights beside the projection's other columns.
        code = ("import sys, torch; w = torch.load(sys.argv[1], map_location='cpu', weights_only=True)"
                "['encoder_state']['unit_feat_proj2.weight'].double(); new, old = w[:, -1], w[:, :-1]; "
                "print('unit_feat_proj2', tuple(w.shape), 'new column: rms %.3e, largest %.3e; other columns: "
                "rms %.3e, largest %.3e' % (new.pow(2).mean().sqrt(), new.abs().max(), old.pow(2).mean().sqrt(), "
                "old.abs().max()))")
        self.run("4_column", TOOLS, ["-c", code, str(LOOP / f"round_{END_ROUND:04d}" / "pi.pt")])

    def level(self, switch: dict) -> None:
        """Departure 13's reading: the level under the new inputs is the
        mean of the switch match and round 1040's, against the series with
        the standard error of the difference. It is recorded; it restated
        the teaching's threshold until 2026-12-08, and the teaching has
        none since."""
        path = self.out / "level.json"
        if path.is_file():
            return
        matches = json.loads((LOOP / "matches.json").read_text(encoding="utf-8"))
        last = [m for m in matches if int(m["step"]) == END_ROUND]
        if not last:
            self.fail(f"matches.json holds no match at round {END_ROUND}")
        mean = (float(switch["elo"]) + float(last[-1]["elo"])) / 2.0
        se = (MATCH_SE ** 2 / 2.0 + SERIES_SE ** 2) ** 0.5
        stands = abs(mean - SERIES) <= 2.0 * se
        path.write_text(json.dumps({"switch": switch["elo"], f"round_{END_ROUND}": last[-1]["elo"], "mean": mean,
                                    "series": SERIES, "se_of_the_difference": se, "stands": stands},
                                   indent=1) + "\n", encoding="utf-8")
        log(self.out, f"5_level: the two matches' mean is {mean:+.1f} against the series' {SERIES:+.1f} "
                      f"(+- {se:.1f}): the level {'stands' if stands else 'moved'} under the new inputs")

    def teaching(self) -> int:
        part = "6_teaching"
        rc = self.run(part, TOOLS, [
            "scripts/teach_legs_local.py", "--out", str(TEACH), "--leg-steps", "1000",
            "--last-step", str(LAST_STEP), "--python", ROCM,
            "--tools-python", TOOLS, "--match-max-batch", str(FORWARD_CAP), "--keep-awake", COPIES_IN_QUEUE,
            "--order-test", str(MODE_ORDER_TEST),
            "--match-average", MATCH_AVERAGE] + YIELD_TEACH + [
            "--", "--start", str(FRESH), "--run", str(LOOP), "--rounds", "609", str(LAST_ROUND), "--lr", "1e-4",
            "--warmup", "100", "--seed", "20261204", "--streams", "4", "--chunk-games", "64",
            "--group-decisions", "2600", "--probe-games", "8", "--probe-every", "100",
            # Averages of the weights (tools/pg_ema.py), read on the probe's games every 500 steps: a leg's end, where
            # one of them plays the match, always has its reading.
            "--ema-decays", "0.99", "0.998", "--ema-probe-every", "500", "--device", "cuda",
            "--fp16", "--packed-trunk", "--workers", "3", "--recompute-layers-from", str(IN_TURN_FROM),
            "--keep-layers-under-mb", str(KEEP_LAYERS_MB), "--keep-layers-until-mb", str(KEEP_LAYERS_UNTIL_MB)])
        log(self.out, f"{part}: the runner ended rc={rc} ({TEACH / 'runner.log'})")
        return rc

    def carry_wait(self, part: str, source: Path, to: Path) -> None:
        """A LAUNCH_WAIT that stands in the folder of the part before goes
        with the run: its cause is not found, and the next part runs on the
        same card. It is copied into that part's folder as it begins, where
        it holds until it is removed, as one of its own does."""
        if (source / LAUNCH_WAIT).is_file():
            to.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / LAUNCH_WAIT, to / LAUNCH_WAIT)
            log(self.out, f"{part}: the {LAUNCH_WAIT} of {source} stands, and is copied: the card's part runs serialized")

    def turn_teaching(self) -> int:
        """Item 26: the last average the teaching left (its tool writes one
        at every stop) learns to read a side's turn as one sequence, from
        the whole laws of round END_ROUND's network of the small loop."""
        part = "6b_turns"
        start = TURNS / "start.pt"
        if not start.is_file():
            if not (TEACH / "ENDED").is_file():
                self.fail(f"the teaching ended without its ENDED file ({TEACH}): the turn form's does not start")
            self.carry_wait(part, TEACH, TURNS)
            TURNS.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(TEACH / f"pi_ema_{MATCH_AVERAGE}.pt", TURNS / "start.pt.tmp")
            os.replace(TURNS / "start.pt.tmp", start)
        rc = self.run(part, TOOLS, [
            "scripts/teach_legs_local.py", "--out", str(TURNS), "--leg-steps", "1000",
            "--last-step", str(TURNS_LAST_STEP), "--python", ROCM, "--tools-python", TOOLS,
            "--match-jobs", str(TURN_JOBS), "--match-max-batch", str(TURN_JOBS), "--keep-awake", COPIES_IN_QUEUE,
            "--order-test", str(MODE_ORDER_TEST), "--match-average", MATCH_AVERAGE] + YIELD_TEACH + [
            "--", "--start", str(start), "--turn-form", "--laws", str(LAWS),
            "--teacher", str(LOOP / f"round_{END_ROUND:04d}" / "pi.pt"),
            "--run", str(LOOP), "--rounds", "609", str(END_ROUND), "--lr", "1e-4",
            "--warmup", "100", "--seed", "20261228", "--streams", "4", "--chunk-games", "64",
            "--group-decisions", "2600", "--probe-games", "8", "--probe-every", "100",
            "--ema-decays", "0.99", "0.998", "--ema-probe-every", "500", "--device", "cuda",
            "--fp16", "--packed-trunk", "--workers", "3", "--recompute-layers-from", str(IN_TURN_FROM),
            "--turn-rows", str(TURN_ROWS)])
        log(self.out, f"{part}: the runner ended rc={rc} ({TURNS / 'runner.log'})")
        return rc

    def start_network(self) -> str:
        """What the loop starts from: the last average of the weights that
        played a leg's match of the turn form's teaching (legs.json). That is
        its last match, unless its average could not be written and the last
        weights played it, which play worse (item 17). Once the loop has
        begun, its own copy of that network: the same file, by its hash."""
        part = "7_own_games"
        if own_games_begun():
            return str(BIG_LOOP / "round_0000" / "pi.pt")
        if not (TURNS / "ENDED").is_file():
            self.fail(f"the teaching ended without its ENDED file ({TURNS}): the loop does not start")
        legs = json.loads((TURNS / "legs.json").read_text(encoding="utf-8"))
        averages = [line for line in legs if line.get("weights") == f"the {MATCH_AVERAGE} average"]
        if not averages:
            self.fail(f"no leg's match was played by the {MATCH_AVERAGE} average ({TURNS / 'legs.json'}): the loop "
                      f"does not start")
        start = averages[-1]
        if start is not legs[-1]:
            log(self.out, f"{part}: {legs[-1].get('weights')} played the match at step {legs[-1]['step']}: the loop "
                          f"starts from the average of step {start['step']}")
        return start["checkpoint"]

    def own_games(self) -> int:
        """Step 7: the simple loop from `start_network`, with TURN_JOBS games
        in flight, 4 game-sides and at most 2,600 decisions a group. The
        learning rate was read from two matches; it is halved when the loop's
        matches stop rising (docs/own_games_rate_prereg_20261225.md)."""
        part = "7_own_games"
        start = self.start_network()
        if not own_games_begun():
            self.carry_wait(part, TURNS, BIG_LOOP)
        rc = self.run(part, TOOLS, [
            "scripts/simple_loop_local.py", "--out", str(BIG_LOOP), "--start", start,
            "--lr", "5e-6", "--lam", "0.99", "--streams", "4", "--group-decisions", "2600", "--jobs", str(TURN_JOBS),
            "--recompute-layers-from", str(IN_TURN_FROM), "--turn-rows", str(TURN_ROWS),
            "--match-games-per-h", "600", "--play-cut-min", "120",
            "--pass-cut-min", "360", "--match-cut-min", "480", "--python", ROCM, "--tools-python", TOOLS,
            "--keep-awake", COPIES_IN_QUEUE, "--order-test", str(MODE_ORDER_TEST)] + YIELD_OWN)
        log(self.out, f"{part}: the loop ended rc={rc} ({BIG_LOOP / 'runner.log'})")
        return rc

    def go(self) -> int:
        if self.stop_asked():
            log(self.out, "STOP found: nothing is run; delete it to resume")
            return 2
        if own_games_begun():
            return self.own_games()
        self.kernel_tests()
        self.widen()
        switch = self.switch_match()
        if self.stop_asked():
            return 2
        self.rounds()
        self.level(switch)
        if self.stop_asked():
            return 2
        for part, folder in ((self.teaching, TEACH), (self.turn_teaching, TURNS)):
            rc = part()
            if rc != 0:
                return rc
            if self.stop_asked() or (folder / "STOP").exists():
                log(self.out, "STOP found: the next part is not started; delete it to resume")
                return 2
        return self.own_games()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RUNS / "chain_20261207")
    args = ap.parse_args(argv)
    require_visible_gpu()
    needed = [Path(ROCM), Path(TOOLS), REPO / "training" / "checkpoints" / "own2.pt"]
    for path in needed + ([] if own_games_begun() else [FRESH, LOOP_START]):
        if not path.exists():
            raise SystemExit(f"missing: {path}")
    args.out.mkdir(parents=True, exist_ok=True)
    keep_awake()
    return Chain(args.out).go()


if __name__ == "__main__":
    raise SystemExit(main())
