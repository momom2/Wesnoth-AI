"""The judge's words right after moves, completed by what the rest of the turn
adds to them (tools/completed_words.py), on made-up decisions whose truth is
known. How the critic's own words go through it is in test_moves_beside.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.completed_words import Draws, completed, told_by  # noqa: E402
from wesnoth_ai.server_priors import KIND_ATTACK, KIND_END_TURN, KIND_MOVE, KIND_RECRUIT  # noqa: E402

MORE = 8


def _decisions(n: int, seed: int):
    """`n` decisions of 1 + MORE draws, each of one of five units' walks, a fight, a recruit or the end: (Draws, the played ones
    first and the others one row a draw; how good each decision's position is)."""
    rng = np.random.default_rng(seed)
    kind = rng.choice([KIND_MOVE, KIND_ATTACK, KIND_RECRUIT, KIND_END_TURN], p=[0.7, 0.1, 0.15, 0.05], size=(n, 1 + MORE))
    actor = np.where(kind == KIND_RECRUIT, 20 + rng.integers(4, size=kind.shape), np.where(kind == KIND_END_TURN, 30, rng.integers(5, size=kind.shape)))
    at = rng.normal(0, 0.3, size=(n, 1))
    unit = rng.normal(0, 0.01, size=(n, 40))
    word = at + np.where(kind == KIND_END_TURN, 0.0, np.take_along_axis(unit, actor, 1) + rng.normal(0, 0.01, size=kind.shape))
    of = np.tile(np.arange(n)[:, None], 1 + MORE)
    def laid(x):
        return np.concatenate([x[:, 0], x[:, 1:].reshape(-1)])
    return Draws(laid(of), np.ones(n * (1 + MORE), int), laid(actor), laid(kind), laid(word)), at[:, 0]


def test_what_follows_is_told_from_the_choice_and_not_from_the_position():
    """Half of a walk's word is taken back, a unit's other draws come on top, and a fight's word stays; besides, more follows in
    good positions than in bad ones, and there is luck. The numbers come out, and with them the words."""
    d, at = _decisions(40_000, 1)
    truth = np.array([0.0, -0.5, -0.4, 1.4, 1.0, 1.1, 0.0, 0.0, 0.01])
    lasting = told_by(d) @ truth
    closing = d.word[:len(at)] + lasting[:len(at)] + 0.05 * at + np.random.default_rng(2).normal(0, 0.01, len(at))
    said, figures = completed(d, closing, np.ones(len(at), bool))
    got = np.array(list(figures.values())[:9])
    np.testing.assert_allclose(got[[0, 1, 2, 4, 8]], truth[[0, 1, 2, 4, 8]], atol=0.2)
    miss = said - np.clip(d.word + lasting, -1, 1)
    assert np.sqrt(np.mean(miss ** 2)) < 0.15 * np.sqrt(np.mean(lasting ** 2))
    assert figures["completed_rms"] < figures["word_rms"] and figures["moves"] == len(at)


def test_a_draw_that_came_twice_counts_twice():
    """The same draws, those of a kind on one row with their number and one row each: the same numbers for every move."""
    d, at = _decisions(300, 3)
    n = len(at)
    apart = Draws(np.concatenate([d.of, d.of[n:]]), np.ones(len(d.of) * 2 - n, int), *(np.concatenate([x, x[n:]]) for x in (d.actor, d.kind, d.word)))
    together = Draws(d.of, np.where(np.arange(len(d.of)) < n, 1, 2), d.actor, d.kind, d.word)
    np.testing.assert_allclose(told_by(together), told_by(apart)[:len(d.of)], atol=1e-12)
    closing = d.word[:n] * 0.9
    a, b = (completed(x, closing, np.ones(n, bool)) for x in (together, apart))
    np.testing.assert_allclose(a[0], b[0][:len(d.of)], atol=1e-5)
    assert a[1]["word_rms"] == pytest.approx(b[1]["word_rms"])


def test_a_turn_the_game_was_stopped_in_tells_nothing():
    d, at = _decisions(2_000, 4)
    closing, ended = d.word[:len(at)] * 0.8, np.arange(len(at)) % 3 > 0
    a, _ = completed(d, closing, ended)
    b, figures = completed(d, np.where(ended, closing, 0.9), ended)
    np.testing.assert_array_equal(a, b)
    assert figures["moves"] == ended.sum()


def test_decisions_whose_draws_all_were_the_move_played_keep_their_word():
    word = np.array([0.3, -0.2])
    said, figures = completed(Draws(np.arange(2), np.ones(2, int), np.array([1, 2]), np.array([KIND_MOVE, KIND_END_TURN]), word), np.array([0.5, -0.2]), np.ones(2, bool))
    np.testing.assert_allclose(said, word, atol=1e-7)
    assert figures["moves"] == 0 and figures["word_rms"] == 0.0
