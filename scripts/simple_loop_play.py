"""The simple loop's play (scripts/simple_loop_local.py, step 1 of a
round): a round's seeds and its past self, run_elo_batch's command line
for a set of games and its time limits, and the games of a set the pass
can train on.

As a program it plays several sets at the same time, each with its own
servers and workers:

    python scripts/simple_loop_play.py <a set's arguments> --and <another's>

It ends once all have, with the first end that is not a play's own
(PLAY_ENDS), or the last of those."""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.local_machine import kill_tree  # noqa: E402
from scripts.match_local import POOL  # noqa: E402
from tools.early import started_early, wait_for_turn  # noqa: E402

PLAYER = "tools/run_elo_batch.py"
AT_ONCE = "scripts/simple_loop_play.py"     # this program, in a runner's command
AND = "--and"                               # between the sets it plays at the same time
SLOTS = 64                  # the memory both players play at (configs/reference_player.json's)
SEED_BASE = 100_000_000     # clear of the earlier rounds' seeds (10M + k * 1M, 39 rounds planned: under 50M)
ROUND_SEEDS = 4000          # round k's games take SEED_BASE + k * ROUND_SEEDS on, the past self's from +2000
PAST_SEED_OFFSET = 2000
LOST_MAX = 2                # games a round may lack (a failed slot, a game killed past its time)
# A game of the play is killed past this many minutes, which bounds a hung
# one. run_elo_batch's own limit, 20, would cut the larger shape's longest
# games for their length. At 64 games in flight on one server of that shape
# (63.9 positions a second in step 1, docs/large_network_prereg_20261204.md)
# a game takes about 1 s a decision; the 1,664 games of rounds 1028-1040
# took 1,415 decisions at the 99th percentile and 2,230 at most: about 24
# and 37 min there. A shorter play budget lowers it (`play_limits`).
GAME_TIMEOUT_MIN = 60
# The play's time budget is its cut less this: run_elo_batch starts no game
# past the budget and lets the games in flight run on, for this long before the cut.
PLAY_DRAIN_MIN = 10
TIMED_OUT = "timeout_kill"  # tools/run_elo_batch.py's outcome_a for a game it killed: it leaves no record to train on
PLAY_ENDS = (0, 4)          # tools/run_elo_batch.py's ends with every slot played: complete, replacements spent


def round_seeds(k: int) -> Dict[str, int]:
    """Round k's seed bases: its self-play games' and its past-self games'."""
    base = SEED_BASE + k * ROUND_SEEDS
    return {"self": base, "past": base + PAST_SEED_OFFSET}


def draw_past(pool: List[dict], seed: int, k: int) -> dict:
    """Round k's past self: a uniform draw from the pool, a pure function
    of the run's seed and the round, so a resumed round draws the same."""
    if not pool:
        raise ValueError("the pool is empty")
    return random.Random(f"{seed}|past|{k}").choice(sorted(pool, key=lambda m: m["step"]))


def play_limits(cut_min: float) -> Tuple[float, float]:
    """(the time budget, a game's time limit), in minutes, of a play cut at
    cut_min. The limit is GAME_TIMEOUT_MIN, or the budget when that is
    shorter: a game hung from the play's start is then killed before the
    cut, with PLAY_DRAIN_MIN to spare, and leaves its set short of one
    game rather than cut whole."""
    budget = cut_min - PLAY_DRAIN_MIN
    return budget, min(float(GAME_TIMEOUT_MIN), budget)


def play_argv(label_a: str, spec_a: Path, label_b: str, spec_b: Path, outdir: Path, games: int, seed_base: int,
              jobs: int, worker_games: int, game_timeout_min: float, max_batch: int = 0,
              log_memories: bool = False, stop_decided: float = 0.0, play_out: float = 1.0, beside: int = 0,
              like: Optional[Path] = None) -> List[str]:
    """run_elo_batch's command line for a round's games: both players
    sampling at temperature 1 with no offset at SLOTS memory slots, their
    decisions logged, every slot played once (no replacement: a game
    without a winner is kept, and trains at z = 0), a game killed past
    game_timeout_min minutes (`play_limits`). `max_batch` caps the
    positions of one forward (0: the games in flight, the tool's
    default). `log_memories`: the memory each decision read is kept too
    (tools/memory_log.py). `stop_decided`: the estimate past which a game
    ends as decided, but for the share `play_out` of them
    (tools/decided_games.py; 0: none does). `beside`: that many more moves
    are drawn at each decision and logged, not played (tools/decision_log.py).
    `like`: a network of the form of these two, which a play started before
    they are written reads in their place (tools/early.py)."""
    return ([PLAYER, "--label-a", label_a, "--spec-a", str(spec_a), "--memory-a", str(SLOTS),
             "--label-b", label_b, "--spec-b", str(spec_b), "--memory-b", str(SLOTS),
             "--mcts-sims", "0", "--raw-temperature-a", "1", "--raw-temperature-b", "1", "--log-decisions",
             "--outdir", str(outdir), "--games", str(games), "--max-extra-games", "0",
             "--per-game-timeout-min", f"{game_timeout_min:g}", "--seed-base", str(seed_base)] + POOL
            + ["--jobs", str(min(jobs, games)), "--worker-games", str(worker_games)]
            + (["--inference-max-batch", str(max_batch)] if max_batch > 0 else [])
            + (["--log-memories"] if log_memories else [])
            + (["--log-beside", str(beside)] if beside else [])
            + (["--spec-like", str(like)] if like is not None else [])
            + (["--stop-decided", str(stop_decided), "--play-out", str(play_out)] if stop_decided else []))


def at_once(sets: List[List[str]]) -> List[str]:
    """The command that plays the sets of `play_argv`'s command lines at the
    same time."""
    cmd = [AT_ONCE]
    for i, one in enumerate(sets):
        cmd += ([AND] if i else []) + one[1:]
    return cmd


def set_apart(games: Path, below: int, to: Path) -> None:
    """Move the games in `games` whose seeds lie under `below` to the folder
    `to`, without the memories of their decisions, which a pass alone reads.
    One cut short is finished by the next."""
    to.mkdir(exist_ok=True)
    for p in games.glob("game_*"):
        if int(p.name.split(".")[0].rsplit("_", 1)[1]) < below:
            p.unlink() if ".memory.npy" in p.name else p.replace(to / p.name)


def _outcomes(d: Path) -> Dict[Path, Optional[str]]:
    """The outcome of each result file in `d` that reads."""
    out = {}
    for p in d.glob("game_*.json"):
        try:
            out[p] = json.loads(p.read_text(encoding="utf-8")).get("outcome_a")
        except (OSError, ValueError):
            continue
    return out


def count_results(d: Path) -> int:
    """The games of a set the pass can train on: the result files in `d`
    whose outcome reads and is not TIMED_OUT. A game killed past its time
    is a missing game, and so is a result that does not read
    (run_elo_batch plays its slot again)."""
    return sum(outcome != TIMED_OUT for outcome in _outcomes(d).values())


def forget_killed(d: Path) -> Tuple[int, int]:
    """Deletes the results of the set's games killed past their time:
    run_elo_batch takes a slot with a result for played, and plays it again
    without one. How many were killed, and how many of their results stay,
    another program holding them open: those games stay missing."""
    killed = [p for p, outcome in _outcomes(d).items() if outcome == TIMED_OUT]
    held = 0
    for p in killed:
        try:
            p.unlink()
        except OSError:
            held += 1
    return len(killed), held


def main(argv: List[str]) -> int:
    ends = [i for i, a in enumerate(argv) if a == AND] + [len(argv)]
    sets = [argv[i:j] for i, j in zip([0] + [i + 1 for i in ends], ends)]
    early = started_early()             # then each set is too, and gets the word from here
    playing = [subprocess.Popen([sys.executable, "-u", PLAYER, *one], cwd=REPO, stdin=subprocess.PIPE if early else None)
               for one in sets]
    try:
        wait_for_turn()
        for p in playing if early else []:
            p.stdin.write(b"\n")
            p.stdin.close()
        got = [p.wait() for p in playing]
    finally:
        for p in playing:
            if p.poll() is None:
                kill_tree(p)
    return next((rc for rc in got if rc not in PLAY_ENDS), max(got))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
