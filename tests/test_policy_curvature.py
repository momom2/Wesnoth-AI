"""Products with the policy's Fisher matrix (tools/policy_curvature.py) and the solution made of them
(wesnoth_ai/fisher_solve.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import game_core as gc  # noqa: E402
from wesnoth_ai.fisher_solve import solve  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def curvature():
    """Of the two games of a tiny network, each side a game-side, in two groups."""
    if gc.game_core_class() is None:
        pytest.skip("wesnoth_core.GameCore not available")
    from helpers.pg_games import played_turn_games
    from tools.pg_pass import load_network
    from tools.pg_positions import PositionLoader
    from tools.policy_curvature import PolicyCurvature, PolicyWalk
    from wesnoth_ai.param_groups import OWN_LOSS, group_of, named_model_parameters
    played = played_turn_games(2)
    encoder, model = load_network(played.checkpoint, CPU)
    loader = PositionLoader(played.records, dict(encoder.unit_type_to_id), dict(encoder.faction_to_id),
                            unit_row_version=encoder.unit_row_version, near=model.turn_form)
    groups = [[loader.side(game, 1), loader.side(game, 2)] for game in played.records]
    walk = PolicyWalk(encoder, model, CPU, autocast=None, slots=64, recompute=True, value_loss=False)
    policy = {n: p for n, p in named_model_parameters(model, encoder) if group_of(n) not in OWN_LOSS}
    return PolicyCurvature(walk, policy, groups)


def test_a_product_is_the_kls_own_curvature(curvature):
    """d'F d is twice the KL of a small change over the square of its length, F is symmetric, a product is the slope of
    the KL along any other direction, and the network is as it was."""
    before = {n: p.detach().clone() for n, p in curvature.params.items()}
    made = torch.Generator().manual_seed(1)
    # Directions of the size of the weights, so that every part tells.
    size = curvature.flat.vector({n: torch.full_like(p, 1e-3 + (float(p.detach().std()) if p.numel() > 1 else 0.1)) for n, p in curvature.params.items()})
    d, u = (size * torch.randn(curvature.flat.size, generator=made) for _ in range(2))
    Fd, Fu = curvature.product(d), curvature.product(u)
    for s in (0.01, 0.05):                          # KLs of 0.00003 and 0.0007
        assert float(d @ Fd) == pytest.approx(2 * curvature.kl(s * d) / s ** 2, rel=0.1)
    assert float(u @ Fd) == pytest.approx(float(d @ Fu), rel=0.1, abs=0.02 * float((d @ Fd) * (u @ Fu)) ** 0.5)
    assert float(d @ Fd) > 0 and curvature.kl(0 * d) == pytest.approx(0, abs=1e-9)
    assert all(torch.equal(p, before[n]) for n, p in curvature.params.items())
    assert all(p.grad is None for p in curvature.walk.model.parameters())


def _problem(size=60, seed=0):
    """A matrix with three eigenvalues far over the others, and a right side."""
    torch.manual_seed(seed)
    axes = torch.linalg.qr(torch.randn(size, size, dtype=torch.float64))[0]
    values = torch.cat([torch.tensor([400.0, 90.0, 30.0]), torch.rand(size - 3) + 0.5]).double()
    return (axes * values) @ axes.T, torch.randn(size)


def test_the_solution_comes_near_with_each_product():
    """From nothing the solution's error falls to nothing, and with every direction known it is there without a product."""
    F, b = _problem()
    exact, errors = torch.linalg.solve(F, b.double()), []
    for products in (1, 4, 8, 25):
        got = solve(b, lambda r: r.clone(), lambda d: (F @ d.double()).float(), products)
        off = got.x.double() - exact
        errors.append(float(off @ F @ off / (exact @ F @ exact)))
        assert len(got.pairs) == products and len(got.gains) == products + 1 and got.gains[0] == 0
        assert all(x < y * (1 + 1e-6) for x, y in zip(got.gains, got.gains[1:]))
    assert got.gains[-1] == pytest.approx(float(b.double() @ exact), rel=1e-4)
    assert errors[0] > 0.5 > 0.1 > errors[1] > errors[2] > errors[3] and errors[3] < 1e-6
    given = got.pairs
    again = solve(b, lambda r: r.clone(), lambda d: pytest.fail("no product was asked for"), 0, given)
    assert torch.allclose(again.x, got.x, rtol=1e-2, atol=1e-4) and again.pairs == []


def test_products_of_other_right_sides_spare_a_new_one_most_of_its_own():
    """The directions of three other right sides hold the three large eigenvalues: with them given, one product does what
    takes four from nothing."""
    F, b = _problem()
    exact = torch.linalg.solve(F, b.double())

    def error(x):
        off = x.double() - exact
        return float(off @ F @ off / (exact @ F @ exact))

    def product(d):
        return (F @ d.double()).float()

    given = []
    for seed in range(1, 6):
        given += solve(torch.randn(60, generator=torch.Generator().manual_seed(seed)), lambda r: r.clone(), product, 3).pairs
    alone, helped = (solve(b, lambda r: r.clone(), product, 1, kept).x for kept in ([], given))
    assert error(helped) < 0.15 < 0.5 < error(alone)
