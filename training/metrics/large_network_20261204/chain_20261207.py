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
   average of the weights played the matches (item 17, change 2). Since item
   26 the network reads a side's turn as one sequence and learns the whole
   laws of a small network read beside it (TEACHER), since item 27 the mean
   of its two laws from a board's two ends, in a folder of its own, from the
   average that the teaching before it left (that one's folder stays as it
   was: the way back is the commit before). It is one stretch of LAST_STEP
   steps, over which the learning rate falls, and a match: on 2026-12-28 the
   user asked to plan an earlier switch, and when; the step is the session's
   answer;
7. the simple loop from the last average of the weights that played a
   leg's match, with the larger shape's settings, the lesson of the small
   network's line of 2027-01-01, whose judge (JUDGE) goes on learning from
   these games, the small lines' networks as past selves (PAST) and no last
   round (the same registration, step 7, and items 26 and 27). Once it has
   begun (its r0000_step.done), a start goes straight on with it, from its
   own folder: it asks nothing of the parts before. Item 26 says how to go
   back to the teaching: with this LAST_STEP, its ENDED deleted and that
   folder moved away, a start would begin the loop anew.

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
the desktop's ordinary programs held the rounds back), 4,100 MB for the
teaching's pass, 4,650 MB for a leg's match, and 4,300 MB for the
larger network's own games (departures 6, 19, 20 and 27 of the larger
network's registration, and OWN_MB below). The copies of the teaching, and of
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
    COPIES_IN_QUEUE, SERIALIZE_ENV, display_resets_since, keep_awake, log, put_in_place, require_visible_gpu, write_stop,
)
from scripts.unwaited import LAUNCH_WAIT  # noqa: E402

HOME = Path.home()
RUNS = HOME / "wesnoth_runs"
LOOP = RUNS / "simple_loop"
BEFORE = RUNS / "large_network" / "teaching"     # the teaching of decisions read one by one, until item 26
TEACH = RUNS / "large_network" / "turns"         # the teaching of whole turns
BIG_LOOP = RUNS / "large_network" / "loop"
LOOP_START = RUNS / "rounds_local" / "round_22" / "pi.pt"
# Put there before the pin moves here (items 26 and 27): the newest network of the small lines, which teaches, the
# earlier networks whose games against the larger one stand for its past, and the folder of the small line's judge
# (tools/critic.py).
TEACHER, PAST, JUDGE = (RUNS / "large_network" / name for name in ("teacher.pt", "past.json", "judge"))
GAMES, FIRST, LAST = RUNS / "small_judged", 5, 16     # the stored games it is taught on: 12,000 of the newest small networks (item 28)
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
# training/metrics/serve_memory_20261225). OWN_MB leaves the pass that and 500. In the turn form its pass held 3,216 MB
# at the most, and the teaching with its teacher beside it 3,996 (January 1, 2027,
# training/metrics/drawn_rows_20261230/README.md).
LOOP_MB, TEACH_MB, MATCH_MB, OWN_MB = 4000, 4100, 4650, 4300
# Forwards of this many rows and more recompute the trunk's layers in turn in the backward pass, for less of the
# card's memory, at the price of one more forward of them; and the rows a forward of whole turns holds at most, in the
# teaching and in the loop's pass (training/metrics/large_turns_20261228/README.md, reading 2b).
IN_TURN_FROM, TURN_ROWS = 3800, 3500
LAST_STEP = 2000       # the teaching's one leg, over which its rate falls (items 26 and 27)
RATE = 1e-4            # the teaching's, unless its folder was begun with another by the trial of two rates (item 26)
TURN_JOBS = 32         # games in flight where the larger network plays: a game's open turn is about 40 MB on the card
MATCH_AVERAGE = "0.99"            # the average of the weights that plays the leg's match: as the rate falls, a short one
BEFORE_AVERAGE = "0.998"          # and the one that the teaching before left, from which this one starts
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

    def carry_wait(self, part: str, source: Path, to: Path) -> None:
        """A LAUNCH_WAIT that stands in the folder of the part before goes
        with the run: its cause is not found, and the next part runs on the
        same card. It is copied into that part's folder as it begins, where
        it holds until it is removed, as one of its own does."""
        if (source / LAUNCH_WAIT).is_file():
            to.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / LAUNCH_WAIT, to / LAUNCH_WAIT)
            log(self.out, f"{part}: the {LAUNCH_WAIT} of {source} stands, and is copied: the card's part runs serialized")

    def start_of_the_teaching(self, part: str) -> Path:
        """The average that the teaching before this one left: its tool wrote
        it at its last stop. Copied once, so that a later start goes on with
        the same file whatever becomes of that folder."""
        start = TEACH / "start.pt"
        if not start.is_file():
            self.carry_wait(part, BEFORE, TEACH)
            TEACH.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BEFORE / f"pi_ema_{BEFORE_AVERAGE}.pt", TEACH / "start.pt.tmp")
            put_in_place(TEACH / "start.pt.tmp", start)
        return start

    def teaching(self) -> int:
        part = "6_teaching"
        start = self.start_of_the_teaching(part)
        begun = TEACH / "config.json"
        rate = json.loads(begun.read_text(encoding="utf-8"))["lr"] if begun.is_file() else RATE
        rc = self.run(part, TOOLS, [
            "scripts/teach_legs_local.py", "--out", str(TEACH), "--leg-steps", str(LAST_STEP),
            "--last-step", str(LAST_STEP), "--python", ROCM, "--tools-python", TOOLS,
            "--match-jobs", str(TURN_JOBS), "--match-max-batch", str(TURN_JOBS), "--keep-awake", COPIES_IN_QUEUE,
            "--order-test", str(MODE_ORDER_TEST),
            "--match-average", MATCH_AVERAGE] + YIELD_TEACH + [
            "--", "--start", str(start), "--turn-form", "5", "--turn-rows", str(TURN_ROWS),
            "--teacher", str(TEACHER), "--teachers-both-ends", "--rows-under", "0.02",
            "--run", str(GAMES), "--rounds", str(FIRST), str(LAST), "--lr", str(rate),
            "--warmup", "50", "--fall-until", str(LAST_STEP), "--seed", "20261228", "--streams", "4", "--chunk-games", "64",
            "--group-decisions", "2600", "--probe-games", "8", "--probe-every", "50",
            # An average of the weights (tools/pg_ema.py), read on the probe's games every 500 steps: a leg's end, where
            # it plays the match, always has its reading.
            "--ema-decays", MATCH_AVERAGE, "--ema-probe-every", "500", "--device", "cuda",
            "--fp16", "--packed-trunk", "--workers", "3", "--recompute-layers-from", str(IN_TURN_FROM)])
        log(self.out, f"{part}: the runner ended rc={rc} ({TEACH / 'runner.log'})")
        return rc

    def start_network(self) -> str:
        """What the loop starts from: the last average of the weights that
        played a leg's match (legs.json). That is the teaching's last
        match, unless its average could not be written and the last weights
        played it, which play worse (item 17). Once the loop has begun, its
        own copy of that network: the same file, by its hash."""
        part = "7_own_games"
        if own_games_begun():
            return str(BIG_LOOP / "round_0000" / "pi.pt")
        if not (TEACH / "ENDED").is_file():
            self.fail(f"the teaching ended without its ENDED file ({TEACH}): the loop does not start")
        legs = json.loads((TEACH / "legs.json").read_text(encoding="utf-8"))
        averages = [line for line in legs if line.get("weights") == f"the {MATCH_AVERAGE} average"]
        if not averages:
            self.fail(f"no leg's match was played by the {MATCH_AVERAGE} average ({TEACH / 'legs.json'}): the loop "
                      f"does not start")
        start = averages[-1]
        if start is not legs[-1]:
            log(self.out, f"{part}: {legs[-1].get('weights')} played the match at step {legs[-1]['step']}: the loop "
                          f"starts from the average of step {start['step']}")
        return start["checkpoint"]

    def own_games(self) -> int:
        """Step 7: the simple loop from `start_network`, with the teaching's
        settings of the card: TURN_JOBS games in flight, 4 game-sides and at
        most 2,600 decisions a group, and time cuts far above a round's
        length. The lesson is that of the small network's line (item 27):
        each round 500 games, a fifth of them against its past, ended once
        they are decided but for a tenth; the judge learns from them and says
        what the moves were worth, beside others that the policy drew; and
        the policy takes one natural step. --lr moves the value head alone."""
        part = "7_own_games"
        start = self.start_network()
        if not own_games_begun():
            self.carry_wait(part, TEACH, BIG_LOOP)
        rc = self.run(part, TOOLS, [
            "scripts/simple_loop_local.py", "--out", str(BIG_LOOP), "--start", start,
            "--games", "500", "--past-games", "100", "--past-from", str(PAST), "--stop-decided", "0.9", "--play-out", "0.1",
            "--critic", str(JUDGE), "--critic-lr", "3e-5", "--critic-rows-under", "0.01", "--critic-both-ends",
            "--critic-sweeps", "2", "--critic-readings", "0.3333", "--critic-throws", "2",
            "--beside", "8", "--came-after", "0.07", "--lam", "0.87", "--both-estimates", "--opponent-edge",
            "--natural-kl", "0.01", "--natural-products", "5", "--natural-games", "16",
            "--lr", "2e-5", "--value-sweeps", "8", "--value-lam", "0.95",
            "--streams", "4", "--group-decisions", "2600", "--jobs", str(TURN_JOBS), "--pass-workers", "6",
            "--recompute-layers-from", str(IN_TURN_FROM), "--turn-rows", str(TURN_ROWS), "--rows-under", "0.0002",
            "--played-memories", "--match-games-per-h", "600", "--play-cut-min", "120",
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
        if self.stop_asked() or (BEFORE / "STOP").exists():
            log(self.out, "STOP found: the teaching is not started; delete it to resume")
            return 2
        rc = self.teaching()
        if rc != 0:
            return rc
        if self.stop_asked() or (TEACH / "STOP").exists():
            log(self.out, "STOP found: the network's own games are not started; delete it to resume")
            return 2
        return self.own_games()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RUNS / "chain_20261207")
    args = ap.parse_args(argv)
    require_visible_gpu()
    needed = [Path(ROCM), Path(TOOLS), REPO / "training" / "checkpoints" / "own2.pt"]
    for path in needed + ([] if own_games_begun() else [LOOP_START, TEACHER, PAST, JUDGE / "critic.pt", JUDGE / "state.pt"]):
        if not path.exists():
            raise SystemExit(f"missing: {path}")
    args.out.mkdir(parents=True, exist_ok=True)
    keep_awake()
    return Chain(args.out).go()


if __name__ == "__main__":
    raise SystemExit(main())
