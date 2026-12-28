"""Plays the twins of a folder of stored games (twin_game.py): each goes on TWINS times from one of its decisions, with
fresh dice and choices, the network that played it on both sides.

    <ROCm python> play_twins.py TREE STORED_GAMES NETWORK OUT [TWINS] [--games N]

TREE: the checkout whose code plays, the one that played the stored games or one that decides alike."""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED_BASE = 700_000_000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tree", type=Path)
    ap.add_argument("stored", type=Path)
    ap.add_argument("network", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("twins", type=int, nargs="?", default=8)
    ap.add_argument("--games", type=int, default=0, help="this many of the twins' games only")
    ap.add_argument("--cpu", action="store_true", help="on the processor, a few games as a check")
    a = ap.parse_args()
    sys.path[:0] = [str(a.tree), str(a.tree / "tools")]
    os.chdir(a.tree)
    from scripts.match_local import POOL
    from scripts.simple_loop_play import play_argv
    from tools import run_elo_batch
    n = len(list(a.stored.glob("*.game.jsonl.gz")))
    os.environ.update(TWIN_TREE=str(a.tree), TWIN_GAMES=str(a.stored), TWINS=str(a.twins), TWIN_SEED_BASE=str(SEED_BASE))
    run_elo_batch.GAME_SCRIPT = HERE / "twin_game.py"
    a.out.mkdir(parents=True, exist_ok=True)
    argv = play_argv("t", a.network, "tb", a.network, a.out, a.games or n * a.twins, SEED_BASE, jobs=4 if a.cpu else 96,
                     worker_games=4 if a.cpu else 8, game_timeout_min=60)
    if a.cpu:
        i = next(i for i in range(len(argv)) if argv[i:i + len(POOL)] == POOL)
        argv[i:i + len(POOL)] = ["--device", "cpu", "--persistent-workers", "--shared-inference"]
    return run_elo_batch.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
