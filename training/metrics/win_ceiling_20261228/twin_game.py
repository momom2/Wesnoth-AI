"""tools/elo_eval_game.py for games that go on from a stored one ("twins").

Game i of the set takes stored game i // TWINS, replays its record move by move up to one of its decisions (`fork_of`,
the same for all its twins), and plays on from there with dice and choices of its own. The players decide the replayed
part as well, so that the network's memory and the server's rows are those of the game; what they choose is replaced by
what was played. play_twins.py launches it, and names the stored games in the environment.
"""
import gzip
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TREE = os.environ["TWIN_TREE"]
sys.path[:0] = [TREE, str(Path(TREE) / "tools")]

from tools import elo_eval_game as game  # noqa: E402
from wesnoth_ai.server_priors import compact_action  # noqa: E402

TWINS, SEED_BASE = int(os.environ["TWINS"]), int(os.environ["TWIN_SEED_BASE"])
STORED = sorted(Path(os.environ["TWIN_GAMES"]).glob("*.game.jsonl.gz"))
_draw_setup, _play = game.random_setup, game._play_one_eval_game


def stored_seed(root: int) -> int:
    return int(STORED[root].name.split(".")[0].rsplit("_", 1)[1])


def fork_of(root: int, decisions: int) -> int:
    """The decision at which the twins of stored game `root` part from it: any of its decisions, alike."""
    return random.Random(f"twin|{stored_seed(root)}").randrange(decisions)


def setup_of(seed: int, forced_faction=None):
    """The stored game's map, factions and leaders."""
    return _draw_setup(random.Random(stored_seed((seed - SEED_BASE) // TWINS)), forced_faction=forced_faction)


def play(sim, pair_a, pair_b, *, game_label: str):
    seed = int(game_label.rsplit("_", 1)[1])
    root = (seed - SEED_BASE) // TWINS
    with gzip.open(STORED[root], "rt", encoding="utf-8") as f:
        rec = json.loads(f.readline())
    if sim.scenario_id != rec["scenario_id"]:
        raise RuntimeError(f"{game_label}: on {sim.scenario_id}, its stored game on {rec['scenario_id']}")
    played, fork, at = rec["decisions"], fork_of(root, len(rec["decisions"])), [0]
    sim._seed_salt = rec["seed_salt"]

    def twin_of(player, side: int):
        choose = player._select_compact

        def select(compact, encoded):
            i, at[0] = at[0], at[0] + 1
            if i < fork:
                was = played[i]
                hit = np.flatnonzero((compact.actor == was["action"][0]) & (compact.kind == was["action"][1])
                                     & (compact.target == was["action"][2]) & (compact.weapon == was["action"][3]))
                if was["side"] != side or len(hit) != 1 or len(compact.prior) != was["n"]:
                    raise RuntimeError(f"{game_label}: decision {i} is not the stored game's")
                return compact_action(compact, int(hit[0]), encoded), int(hit[0])
            if i == fork:
                sim._seed_salt = f"twin:{seed}"
                for p, s in ((pair_a.policy, pair_a.side), (pair_b.policy, pair_b.side)):
                    p._rng = np.random.default_rng([seed, s])
            return choose(compact, encoded)
        return select

    for pair in (pair_a, pair_b):
        pair.policy._select_compact = twin_of(pair.policy, pair.side)
    result = _play(sim, pair_a, pair_b, game_label=game_label)
    if at[0] <= fork:
        raise RuntimeError(f"{game_label}: over at decision {at[0]}, before its fork at {fork}")
    return result


game.random = SimpleNamespace(Random=int)               # the seed goes through to `setup_of`
game.random_setup = setup_of
game._play_one_eval_game = play

if __name__ == "__main__":
    if "--worker" in sys.argv[1:]:
        sys.exit(game.worker_loop(game._worker_games(sys.argv)))
    sys.exit(game.main(sys.argv))
