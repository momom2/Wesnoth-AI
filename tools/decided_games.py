"""Self-play games ended once they are decided
(training/metrics/decided_games_20261229/README.md).

A third of a self-play game's decisions come after both players' win
estimates have agreed on the winner, and they hardly teach: almost all of the
lesson and of its noise lies before. Such a game ends with the first decision
at which the mean of the two sides' latest estimates passes a threshold
(`--stop-decided`), and that estimate stands for its result (`worth`), as the
value of the state it was cut at does for a truncated episode.

A share of the games, the first ones of a set, is played out all the same
(`--play-out`). They teach how a decided game is won and held; they correct an
estimate that is sure and wrong, which nothing else would (where every game
ended, the estimate would teach itself); and they show how often one is
(`tally`). No game of a match ends this way.

A game that neither side can win goes on to the simulator's own limit, some
4,000 commands: 2 games of 100 held 11% of a round's decisions, and the last of
them held up the round's end. So a game also ends, decided or not, once it has
a given number of commands (`--stop-after`), and the estimate stands for its
result in the same way. One that is played out ends there too.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

SURE_SE = 3.0                           # standard errors over its claim at which an estimate is `too_sure`
SURE_ROUNDS = 16                        # the rounds that are read for it


@dataclass
class DecidedGame:
    """The watch over one game's estimates."""
    threshold: float
    play_out: bool = False              # the game goes on past the threshold
    most: int = 0                       # the commands after which it ends whatever the estimates say (0: none)
    latest: Dict[int, float] = field(default_factory=dict)      # by side, in its own frame
    passed: Optional[Dict] = None       # where the threshold was passed first

    def winner(self, side: int, v: float, command: int) -> Optional[int]:
        """Takes in `v`, the estimate of a decision that `side` made when the
        game had `command` commands. The side both estimates call the winner
        if the game ends with this decision, None if it goes on."""
        self.latest[side] = float(v)
        if 3 - side not in self.latest:
            return None
        both = (self.latest[side] - self.latest[3 - side]) / 2
        if self.most and command >= self.most and math.isfinite(both):
            self.play_out = False
        elif self.passed is not None or not abs(both) > self.threshold:     # nor for an estimate that is no number
            return None
        self.passed = {"command": int(command), "estimate": both if side == 1 else -both,       # side 1's chances
                       "threshold": self.threshold, "played_out": self.play_out}
        return None if self.play_out else side if both > 0 else 3 - side


def worth(game: Dict) -> float:
    """What the game counts to its winner, from its record or its result
    file: 1, or the estimate that it was ended with."""
    passed = game.get("decided")
    return 1.0 if not passed or passed["played_out"] else abs(passed["estimate"])


def played_out(games: int, share: float) -> int:
    """How many of a set's games are played out: its first ones, so that the
    longest games start first and none of them holds up the set's end."""
    return math.ceil(games * share)


def tally(results: Iterable[Path]) -> Dict[str, int]:
    """Of a set's result files: the games ended as decided, those that passed
    the threshold and were played out, and how many of these the side they
    gave up on won."""
    out = {"ended": 0, "played_out": 0, "wrong": 0}
    for path in results:
        try:
            res = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        passed = res.get("decided")
        if not passed:
            continue
        if not passed["played_out"]:
            out["ended"] += 1
            continue
        out["played_out"] += 1
        side_1_won = (res.get("outcome_a") == "win") == (int(res["side_a"]) == 1)
        out["wrong"] += res.get("outcome_a") in ("win", "loss") and side_1_won != (passed["estimate"] > 0)
    return out


def too_sure(tallies: List[Dict[str, int]], threshold: float) -> Optional[str]:
    """What the games played out say against the estimates of the last
    SURE_ROUNDS rounds, None when nothing. An estimate past the threshold
    claims that at most (1 - threshold) / 2 of these games go the other way."""
    last = tallies[-SURE_ROUNDS:]
    games, wrong = (sum(t[k] for t in last) for k in ("played_out", "wrong"))
    claim = games * (1 - threshold) / 2
    if wrong <= claim + SURE_SE * math.sqrt(claim):
        return None
    return (f"{wrong} of the last {games} decided games that were played out went the other way, where an estimate "
            f"past {threshold:g} claims {claim:.0f} at most: the estimates are surer than they are right")
