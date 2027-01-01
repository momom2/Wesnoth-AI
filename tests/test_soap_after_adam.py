"""The steps that the judge learns by (wesnoth_ai/soap_after_adam.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai.soap_after_adam import EVERY, WARM, SoapAfterAdam  # noqa: E402

N = 24
BETAS, EPS = (0.9, 0.999), 1e-8


def test_the_first_steps_are_adams_to_the_bit_and_a_vector_stays_adams():
    draw = torch.Generator().manual_seed(0)
    shapes = ((N, N), (2 * N, N), (N,), (5, 7))
    ours, plain = ([torch.nn.Parameter(torch.zeros(s)) for s in shapes] for _ in range(2))
    steps = SoapAfterAdam(ours, 1e-3, 1e-3, N, BETAS, EPS), torch.optim.Adam(plain, lr=1e-3, betas=BETAS, eps=EPS)
    for t in range(WARM + 3):
        for p, q in zip(ours, plain):
            p.grad = torch.randn(p.shape, generator=draw)
            q.grad = p.grad.clone()
        for opt in steps:
            opt.step()
        same = [torch.equal(p, q) for p, q in zip(ours, plain)]
        assert same == [t < WARM, t < WARM, True, True], t
        assert all(torch.equal(p.grad, q.grad) for p, q in zip(ours, plain))


def test_matrices_that_learn_together_learn_as_each_would_alone():
    """Their axes are looked for in one go, and each gets its own."""
    shapes = ((N, N), (2 * N, N), (N, 3), (7, N))

    def learned(which):
        params = [torch.nn.Parameter(torch.zeros(shapes[i])) for i in which]
        opt = SoapAfterAdam(params, 1e-3, 1e-3, N, BETAS, EPS)
        for t in range(WARM + 2 * EVERY + 1):
            for i, p in zip(which, params):
                p.grad = torch.randn(shapes[i], generator=torch.Generator().manual_seed(100 * t + i))
            opt.step()
        return params

    for i, together in enumerate(learned(range(len(shapes)))):
        assert torch.equal(together, learned([i])[0]), shapes[i]


@pytest.mark.parametrize("rows", (N, 2 * N))
def test_a_step_is_as_long_where_the_gradients_are_weak(rows):
    """One direction across all weights is ten times as strong as another. Adam moves little along the weak one, for the strong
    one sets the size of every weight. SOAP moves as far along both, once it has forgotten Adam's sizes."""
    draw = torch.Generator().manual_seed(1)
    left, right = (torch.linalg.qr(torch.randn(n, 2, generator=draw))[0] for n in (rows, N))
    strong, weak = (torch.outer(left[:, i], right[:, i]) for i in range(2))
    moved = {}
    for name in ("soap", "adam"):
        p = torch.nn.Parameter(torch.zeros(rows, N))
        opt = SoapAfterAdam([p], 1e-3, 1e-3, N, BETAS, EPS) if name == "soap" else torch.optim.Adam([p], lr=1e-3, betas=BETAS, eps=EPS)
        for t in range(WARM + 500):
            if t == WARM + 400:
                begun = p.detach().clone()
            p.grad = 10.0 * strong + weak + 0.01 * torch.randn(rows, N, generator=draw)
            opt.step()
        way = begun - p.detach()
        moved[name] = float((way * weak).sum() / (way * strong).sum())
    assert moved["soap"] == pytest.approx(1.0, abs=0.1) and abs(moved["adam"]) < 0.4, moved
