"""The judge's word right after a move, completed by what the rest of the turn
adds to it (training/metrics/lesson_truth_20261230/README.md, "A word completed
by what the rest of the turn adds").

The critic (tools/critic.py) says how good the board is that each move drawn at
a decision leads to. That word does not count on the moves still to come in the
turn, and gives a move the whole credit for what the side would mostly have done
later in it anyway. The turns that were played show how much of it lasts: of the
1 + M moves that the law gave at a decision one is played, one of them at random,
so which one it was is an experiment, and what the critic's word still changes by
before that turn is over is its outcome. Nine numbers tell the change from the
draws (`told_by`), by least squares over all the moves played, and are applied to
every move drawn (`completed`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from wesnoth_ai.server_priors import KIND_ATTACK, KIND_END_TURN, KIND_MOVE, KIND_RECRUIT

TOLD = ("a fight's word", "a walk's word", "a recruit's word", "a fight's unit", "a walk's unit", "the recruits",
        "a fight", "a recruit", "an end")


@dataclass
class Draws:
    """The moves drawn at some decisions, those that were played first, one for each decision and in their order."""
    of: np.ndarray                      # int [moves]: the decision that each was drawn at
    times: np.ndarray                   # int [moves]: how often it was drawn
    actor: np.ndarray                   # int [moves]
    kind: np.ndarray                    # int [moves]
    word: np.ndarray                    # float [moves]: how good the board is that it leads to, for the side that decides


def told_by(d: Draws) -> np.ndarray:
    """What the rest of the turn is told from, [moves, 9]: for a fight, a
    walk and a recruit each how far its word lies above the mean of its
    decision's draws, and, the sign turned, the same summed over all draws of
    its unit (the recruits count as one) and divided by the decision's draws;
    then whether it is a fight, a recruit, an end of the turn. Each less its
    mean over the decision's draws: so they tell what choosing the move does,
    and nothing of the position it was chosen in."""
    times, decisions = d.times.astype(np.float64), int(d.of.max(initial=-1)) + 1
    draws = np.bincount(d.of, times, decisions)

    def from_the_mean(x: np.ndarray) -> np.ndarray:
        return x - (np.bincount(d.of, times * x, decisions) / draws)[d.of]
    above = from_the_mean(d.word.astype(np.float64))
    units = int(d.actor.max(initial=0)) + 1
    who = np.where((d.kind == KIND_ATTACK) | (d.kind == KIND_MOVE), d.actor, units + d.kind).astype(np.int64)
    _, group = np.unique(d.of.astype(np.int64) * (units + KIND_END_TURN + 1) + who, return_inverse=True)
    rest = -np.bincount(group, times * above)[group] / draws[d.of]
    kinds = [d.kind == k for k in (KIND_ATTACK, KIND_MOVE, KIND_RECRUIT)]
    return np.stack([from_the_mean(x) for x in (*(above * k for k in kinds), *(rest * k for k in kinds), *(
        (d.kind == k).astype(np.float64) for k in (KIND_ATTACK, KIND_RECRUIT, KIND_END_TURN)))], axis=1)


def completed(d: Draws, closing: np.ndarray, ended: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    """(the word on each move of `d` with what the rest of its turn adds to
    it, more or less than after the decision's other draws; the numbers that
    this was told by, and how large the words are). `closing` [decisions] is
    the critic's word on the board that the decision's turn ended on, or the
    result where the game ended with it, for the side that decides; `ended`
    is False where the game was stopped in that turn."""
    x, played = told_by(d), len(closing)
    draws = np.bincount(d.of, d.times, played)
    on = ended & (draws > 1)
    change = closing.astype(np.float64)[on] - d.word[:played][on]
    numbers = np.linalg.lstsq(x[:played][on], change, rcond=None)[0]
    said = d.word + x @ numbers
    several = (draws > 1)[d.of]

    def spread(word: np.ndarray) -> float:
        mean = np.bincount(d.of, d.times * word, played) / draws
        return float(np.sqrt(np.average((word - mean[d.of])[several] ** 2, weights=d.times[several]))) if several.any() else 0.0
    return np.clip(said, -1.0, 1.0).astype(np.float32), {
        **{k: float(v) for k, v in zip(TOLD, numbers)}, "moves": int(on.sum()), "word_rms": spread(d.word), "completed_rms": spread(said),
        "change_rms": float(np.sqrt(np.mean(change ** 2))) if len(change) else 0.0}
