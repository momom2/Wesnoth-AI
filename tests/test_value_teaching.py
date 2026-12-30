"""The win estimate's head taught by many steps (wesnoth_ai/value_teaching.py):
its targets are the lesson's own readings and weights, and it comes back as the
function that learned, in the rows' own units."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import value_teaching  # noqa: E402
from wesnoth_ai.pg_loss import both_sides_estimates, lambda_weights  # noqa: E402

CPU, ATOMS = torch.device("cpu"), torch.linspace(-1, 1, 51)


def _places(rng, decisions):
    """A game's decisions dealt to its two sides, each side's by their places in the log: at least one each."""
    side = rng.permutation(np.concatenate([[0, 1], rng.integers(0, 2, decisions - 2)]))
    return tuple(np.flatnonzero(side == s) for s in (0, 1))


@pytest.mark.parametrize("lam", [0.0, 0.9, 0.95, 1.0])
def test_a_return_is_the_estimate_that_the_weight_counts_from_and_the_weight(lam):
    rng = np.random.default_rng(3)
    games = [_places(rng, n) for n in (2, 3, 17, 40)]
    z = [(1.0, -1.0), (0.0, 0.0), (-0.93, 0.93), (-1.0, 1.0)]
    v = rng.uniform(-1, 1, sum(len(p) for pair in games for p in pair))
    got, at = value_teaching.Returns(games, z)(v, lam), 0
    for (a, b), results in zip(games, z):
        va, vb = v[at:at + len(a)], v[at + len(a):at + len(a) + len(b)]
        for own, vo, other, vt, result in ((a, va, b, vb, results[0]), (b, vb, a, va, results[1])):
            read = both_sides_estimates(list(zip(own, vo)), list(zip(other, vt)))
            want = np.array(read) + lambda_weights(read, result, lam)
            assert np.allclose(got[at:at + len(own)], want, rtol=0, atol=1e-12)
            at += len(own)


def _games(rng, count, width):
    """Games whose winner the rows tell, on inputs of very different spreads."""
    true, spread = rng.normal(size=width), 10.0 ** rng.uniform(-2, 1, width)
    games = []
    for _ in range(count):
        places, won = _places(rng, 30), float(rng.choice([-1.0, 1.0]))
        games.append(tuple(value_teaching.ReadSide(
            p, torch.from_numpy(((rng.normal(size=(len(p), width)) + 0.7 * z * true / np.linalg.norm(true)) * spread + 3.0).astype(np.float16)), z)
            for p, z in zip(places, (won, -won))))
    return games


@pytest.mark.parametrize("lam", [0.95, 1.0])
def test_the_head_learns_what_the_games_tell_and_is_left_as_it_was(monkeypatch, lam):
    monkeypatch.setattr(value_teaching, "BATCH", 256)
    rng = np.random.default_rng(5)
    games, fresh = _games(rng, 200, 16), _games(np.random.default_rng(5), 200, 16)
    torch.manual_seed(1)
    head = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.GELU(), torch.nn.Linear(16, 51))
    before = copy.deepcopy(head)
    step, figures = value_teaching.taught(head, ATOMS, games, sweeps=8, lam=lam, lr=3e-3, device=CPU)
    assert all(torch.equal(p, q) for p, q in zip(head.parameters(), before.parameters()))
    assert set(step) == {n for n, _ in head.named_parameters()} and figures["decisions"] == 6000
    error = {}
    for name, h in (("before", head), ("after", copy.deepcopy(head))):
        with torch.no_grad():
            for n, p in h.named_parameters():
                p += step[n] if name == "after" else 0
            rows, z = (torch.cat([f(s) for pair in fresh for s in pair]) for f in (lambda s: s.rows.float(), lambda s: torch.full((len(s.rows),), s.z)))
            error[name] = float(((value_teaching._expectation(h(rows), ATOMS) - z) ** 2).mean())
    assert error["before"] == pytest.approx(figures["error"][0], abs=1e-3) and error["after"] == pytest.approx(figures["error"][1], abs=1e-3)
    assert error["after"] < 0.8 * error["before"] and figures["moved"] > 0.1


def test_untaught_the_head_is_the_same_function(monkeypatch):
    rng = np.random.default_rng(7)
    torch.manual_seed(2)
    head = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.GELU(), torch.nn.Linear(8, 51))
    step, figures = value_teaching.taught(head, ATOMS, _games(rng, 5, 8), sweeps=0, lam=0.95, lr=1e-3, device=CPU)
    assert all(float(d.abs().max()) < 1e-5 for d in step.values()) and figures["moved"] == 0
