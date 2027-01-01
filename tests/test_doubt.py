"""How far what comes later strays from an estimate, and what a reading weighs by it (wesnoth_ai/doubt.py)."""
import numpy as np
import pytest
import torch

from wesnoth_ai.doubt import HELD, Doubt

CPU, WIDTH = torch.device("cpu"), 128
KINDS = torch.from_numpy(np.random.default_rng(1).normal(size=(2, WIDTH))).float()          # the rows of wild readings and of quiet ones


def _taught(steps: int = 300):
    """A doubt that has seen readings of two kinds, which their rows tell apart: some stray by 0.2, the others by 0.05."""
    rng = np.random.default_rng(3)
    doubt = Doubt(WIDTH, CPU)
    for _ in range(steps):
        quiet = torch.from_numpy(rng.integers(0, 2, 200))
        words = torch.from_numpy(rng.uniform(-0.5, 0.5, 200)).float()
        later = words + (0.2 - 0.15 * quiet) * torch.from_numpy(rng.normal(size=200)).float()
        doubt.weigh(KINDS[quiet] + 0.1 * torch.from_numpy(rng.normal(size=(200, WIDTH))).float(), words, later, torch.ones(200))
        worth = doubt.step()
    return doubt, worth


def test_a_doubt_learns_how_far_each_kind_of_reading_strays():
    doubt, worth = _taught()
    told = doubt.layer(KINDS)[:, 0].detach().exp().sqrt()
    torch.testing.assert_close(told, torch.tensor([0.2, 0.05]), atol=0.0, rtol=0.2)
    assert worth > 1.5                                           # so many times the readings would tell as much without it


def test_a_quiet_readings_lesson_weighs_more_within_bounds_and_an_unread_one_nothing():
    doubt, _ = _taught()
    rows, learned = KINDS[torch.tensor([0, 1, 1, 1])], torch.tensor([1.0, 1.0, 1.0, 0.0])
    words, later = torch.tensor([0.0, 0.0, 0.8, 0.0]), torch.tensor([0.9, 0.1, 0.8, 0.7])
    with torch.no_grad():
        plain = (1 - words ** 2) * torch.exp(-doubt.layer(rows)[:, 0]) / doubt.usual
    got = doubt.weigh(rows, words, later, learned)
    torch.testing.assert_close(got, plain.clamp(1 / HELD, HELD) * learned)
    assert got[0] == pytest.approx(1 / HELD) and got[1] > 1.5 and got[2] < got[1]
    assert doubt.weighed() == pytest.approx(float(got.sum()))
    assert torch.equal(got, doubt.weigh(rows, words, -later, learned))              # what came later moves no weight of its step
