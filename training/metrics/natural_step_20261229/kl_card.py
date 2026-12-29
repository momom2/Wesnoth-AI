"""How far networks are from the one that played a round, on its games, on the card.

    python kl_card.py PLAYER.pt GAMES_DIR LIMIT NET.pt [NET.pt ...]

For the first LIMIT games of GAMES_DIR that PLAYER played (in the turn form), one learning pass with each network in the
player's place (tools/pg_game_pass.py). `kl`: the mean of log pi_player - log pi_net over the moves played, which is the KL
from the player's policy; `half_mean_square`: half the mean square of the same, equal to it for small steps. Then the win
estimate's cross-entropy and squared error on those games.
"""
import json
import logging
import os
import sys
import time
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(TREE), str(TREE / "tools")]
from tools.eval_provenance import file_sha256  # noqa: E402
from tools.pg_game_pass import GamePass, GamePassConfig, GamePassRefused, game_records, own_sides  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run  # noqa: E402


class OthersGames(GamePass):
    """A pass of one network over the games another one played."""

    player = ""                                           # the player's checkpoint, by its sha256

    def _sides(self, facts):
        return own_sides(facts, self.player, self.config.slots, self.config.procedure)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    os.chdir(TREE)
    if os.environ.get("PAL_DISABLE_SDMA") == "1":
        let_copies_run()
    OthersGames.player = file_sha256(Path(sys.argv[1]))
    records = dict(list(game_records([Path(sys.argv[2])]).items())[:int(sys.argv[3])])
    for net in sys.argv[4:]:
        begun = time.time()
        config = GamePassConfig(workers=6, fp16=True, packed=True, replay_kl_limit=1e9, lam=0.95, both_estimates=True)
        try:
            read = OthersGames(Path(net), records, torch.device("cuda"), config).run(None)
        except GamePassRefused as refused:
            read = refused.result
            print("refused:", refused)
        print(net, read["decisions"], "decisions", json.dumps(read["replay"]), json.dumps(read["value"]),
              f"{time.time() - begun:.0f} s", flush=True)
