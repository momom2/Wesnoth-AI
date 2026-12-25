"""Reading 2 of docs/own_games_rate_prereg_20261225.md: the matches of plus_N.pt and minus_N.pt (networks.py).

    python matches.py play N     at a stop of the run, after `--` in scripts/move_pin.py's command
    python matches.py read N     what the push cost against the network as it stands, and the rate that follows

Each plays 400 games as the legs' matches do, on the first and the second half of the seeds of step 9,000's match.
"""
import glob
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HOME, MAIN = Path.home(), Path(__file__).resolve().parents[3]
TEACHING, PINNED = HOME / "wesnoth_runs/large_network/teaching", HOME / "wesnoth_runs/worktrees/run-20261207"
OUT, START = HOME / "wesnoth_runs/own_games_rate_20261225", TEACHING / "matches/ema_009000"
PY, ROCM = MAIN / ".venv/Scripts/python.exe", HOME / "venvs/wesnoth_rocm/Scripts/python.exe"
GAMES, SEEDS, CUT_MIN = 400, {"plus": 900000, "minus": 900400}, 60
LEAST = 30.0                                # Elo: two errors of the loss


def play(n: int) -> int:
    sys.path.insert(0, str(MAIN))
    from scripts.local_machine import display_resets_since, kill_tree
    for way, seed in SEEDS.items():
        cmd = [ROCM, "-u", "scripts/match_local.py", "--label", f"rate_{way}_{n}", "--checkpoint", OUT / f"{way}_{n}.pt",
               "--out", OUT / f"match_{way}_{n}", "--games", GAMES, "--seed-base", seed, "--sampled-candidate",
               "--python", ROCM, "--tools-python", PY, "--jobs", 64, "--worker-games", 8, "--max-batch", 8,
               "--games-per-h", 600, "--normal-priority", "--per-game-timeout-min", 20,
               "--yield-gpu", 25, "--yield-gpu-mb", 4650]
        if "--dry-run" in sys.argv:
            print(*cmd, "| checkpoint there:", (OUT / f"{way}_{n}.pt").exists())
            continue
        t0 = time.time()
        p = subprocess.Popen([str(c) for c in cmd], cwd=PINNED,
                             env={**os.environ, "HIP_VISIBLE_DEVICES": "1", "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"})
        try:
            rc = p.wait(CUT_MIN * 60)
        except subprocess.TimeoutExpired:
            kill_tree(p)
            rc = "cut"
        time.sleep(5)
        resets = display_resets_since(t0)
        print(time.strftime("%Y-%m-%d %H:%M:%S"), way, f"ended rc={rc} after {(time.time() - t0) / 60:.1f} min, "
              f"display resets {resets}", flush=True)
        if resets:
            return 1
    return 0


def results(folder: Path) -> dict:
    """{(seed, side): whether the candidate won}, of the decisive games."""
    games = (json.load(open(f, encoding="utf-8")) for f in glob.glob(f"{folder}/games/game_*.json"))
    return {(g["seed"], g["side_a"]): g["outcome_a"] == "win" for g in games if g["outcome_a"] in ("win", "loss")}


def elo(p: float) -> float:
    return 400 * math.log10(p / (1 - p))


def read(n: int, start: Path, plus: Path, minus: Path) -> None:
    as_is, moved = results(start), {}
    for name, folder in (("plus", plus), ("minus", minus)):
        won = results(folder)
        moved.update(won)
        print(f"{name}_{n}: {sum(won.values())} of {len(won)} decisive games, {elo(sum(won.values()) / len(won)):+.1f} Elo")
    both = [k for k in moved if k in as_is]
    p0, p1 = (sum(m[k] for k in both) / len(both) for m in (as_is, moved))
    lost = elo(p0) - elo(p1)
    each = [as_is[k] - moved[k] for k in both]
    spread = math.sqrt(sum((d - (p0 - p1)) ** 2 for d in each) / (len(each) - 1) / len(each))
    middle = (p0 + p1) / 2
    error = spread * 400 / math.log(10) / (middle * (1 - middle))
    print(f"over the {len(both)} games they share with the network as it stands: {elo(p0):+.1f} Elo as it stands, "
          f"{elo(p1):+.1f} pushed; L = {lost:.1f} +- {error:.1f} Elo{', taken as 30' if lost < LEAST else ''}")
    rate = 3e-6 * n / math.sqrt(max(lost, LEAST))
    figure = 10.0 ** math.floor(math.log10(rate))
    print(f"3e-6 * n / sqrt(L) = {rate:.2e}, rounded down {math.floor(rate / figure + 1e-9) * figure:.0e}")


if __name__ == "__main__":
    what, times = sys.argv[1], int(sys.argv[2])
    if what == "play":
        sys.exit(play(times))
    folders = [Path(a) for a in sys.argv[3:6]] or [START, OUT / f"match_plus_{times}", OUT / f"match_minus_{times}"]
    read(times, *folders)
