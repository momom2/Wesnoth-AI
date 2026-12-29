"""The metric of the policy's natural step (wesnoth_ai/natural_step.py), the step that the pass makes with it
(tools/pg_game_pass.py), and its place in the loop's step tool (tools/pg_adam_step.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from test_pg_adam_step import LR, _grad, _network, _parameters  # noqa: E402

from wesnoth_ai import game_core as gc  # noqa: E402
from wesnoth_ai.natural_step import DAMPING, Flat, Metric, Preconditioner, blocks_of, matrix_of  # noqa: E402
from wesnoth_ai.param_groups import OWN_LOSS, group_of  # noqa: E402

SHAPES = {"a.weight": (18, 20), "a.bias": (18,), "bare.weight": (19, 23), "norm.weight": (24,), "norm.bias": (24,), "table.weight": (5, 30)}
KL = 1e-3


def _rounds(count: int, seed: int = 0):
    torch.manual_seed(seed)
    sides = {n: (torch.randn(s[0], s[0]), torch.randn(s[1], s[1])) for n, s in SHAPES.items() if len(s) == 2}
    return [{n: sides[n][0] @ torch.randn(s) @ sides[n][1] if n in sides else torch.randn(s) for n, s in SHAPES.items()}
            for _ in range(count)]


def _after(rounds, noises=None, decay=0.9):
    metric = Metric(SHAPES, decay)
    for g, noise in zip(rounds, noises or [1.0] * len(rounds)):
        metric.take(g, noise)
    return metric


def test_the_parameters_as_one_vector():
    flat = Flat({"a": (2, 3), "b": (4,), "c": ()})
    tensors = {"a": torch.arange(6.0).reshape(2, 3), "c": torch.tensor(7.0)}
    vector = flat.vector(tensors)
    assert vector.tolist() == [0, 1, 2, 3, 4, 5, 0, 0, 0, 0, 7]
    back = flat.tensors(vector)
    assert {n: tuple(t.shape) for n, t in back.items()} == flat.shapes and torch.equal(back["a"], tensors["a"])


def test_the_first_solution_is_by_the_two_sides_covariances():
    """P^-1 g by P as the docstring has it (written out with whole matrices), the rounds counting less by the decay; and a
    round twice as loud under four times the noise tells the same."""
    rounds, noises = _rounds(6), [1.0, 2.0, 0.5, 1.0, 3.0]
    told = rounds[:-1]
    metric = _after([{n: 2 * t for n, t in g.items()} for g in told], [4 * n for n in noises])
    assert blocks_of(SHAPES) == [["a.weight", "a.bias"], ["bare.weight"], ["table.weight"], ["norm.weight"], ["norm.bias"]]
    solve = Preconditioner(metric)
    direction = solve.flat.tensors(solve(solve.flat.vector(rounds[-1])))
    weights = torch.tensor([0.9 ** (4 - r) for r in range(5)], dtype=torch.float64)
    squares = torch.stack([sum((t.double() ** 2).sum() for t in g.values()) / noise for g, noise in zip(told, noises)])
    floor = DAMPING ** 2 * weights @ squares / weights.sum() / sum(t.numel() for t in rounds[0].values())
    for block in metric.blocks:
        gs = torch.stack([matrix_of(block, g) / noise ** 0.5 for g, noise in zip(told, noises)])
        g, d = matrix_of(block, rounds[-1]), matrix_of(block, direction)
        if min(g.shape) >= 17:
            L = torch.einsum("r,rij,rkj->ik", weights, gs, gs) / weights.sum()
            R = torch.einsum("r,rij,rik->jk", weights, gs, gs) / weights.sum()
            trace = L.trace()
            L, R = (m + DAMPING * m.diagonal().mean() * torch.eye(len(m), dtype=torch.float64) for m in (L, R))
            pd = torch.einsum("ij,jk,kl->il", L, d, R) / trace + floor * d
        else:
            squares = torch.einsum("r,rij->ij", weights, gs ** 2) / weights.sum()
            pd = (squares + DAMPING ** 2 * squares.mean() + floor) * d
        assert torch.allclose(pd, g, rtol=1e-3, atol=1e-4 * float(g.abs().max())), block


def test_the_metric_goes_on_from_its_saved_state(tmp_path):
    rounds, first = _rounds(4), _after(_rounds(3))
    torch.save(first.state_dict(), tmp_path / "metric.pt")
    again = Metric(SHAPES, 0.9)
    again.load_state_dict(torch.load(tmp_path / "metric.pt", weights_only=True))
    for m in (first, again):
        m.take(rounds[-1], 2.0)
    assert (again.rounds, again.weight) == (first.rounds, first.weight) == (4, pytest.approx(1 + 0.9 + 0.81 + 0.729))
    assert all(torch.equal(a, b) for n in first.sums for a, b in zip(first.sums[n], again.sums[n]))
    with pytest.raises(ValueError, match="other parameters"):
        Metric({"a.weight": (18, 20)}, 0.9).load_state_dict(again.state_dict())
    with pytest.raises(ValueError, match="no round's gradient"):
        Preconditioner(Metric(SHAPES))


def test_a_small_tensor_whose_state_holds_two_sides_goes_on_with_two():
    rounds, n = _rounds(5), "table.weight"
    metric = _after(rounds[:3])
    assert len(metric.sums[n]) == 1
    units = torch.stack([g[n].double() for g in rounds[:3]])
    metric.sums[n] = [torch.einsum("gij,gkj->ik", units, units).float(), torch.einsum("gij,gik->jk", units, units).float()]
    metric.take(rounds[3], 1.0)
    left = 0.9 * torch.einsum("gij,gkj->ik", units, units) + (rounds[3][n].double() @ rounds[3][n].double().T)
    assert [tuple(s.shape) for s in metric.sums[n]] == [(5, 5), (30, 30)] and torch.allclose(metric.sums[n][0].double(), left, rtol=1e-5)
    step = Preconditioner(metric)
    assert step.flat.tensors(step(step.flat.vector(rounds[4])))[n].any()


def test_a_tensor_the_rounds_never_moved_stays():
    rounds = _rounds(3)
    for g in rounds:
        g["bare.weight"] = torch.zeros(SHAPES["bare.weight"])
        g["norm.bias"] = torch.zeros(SHAPES["norm.bias"])
    solve = Preconditioner(_after(rounds))
    step = solve.flat.tensors(solve(solve.flat.vector(rounds[-1])))
    assert not step["bare.weight"].any() and not step["norm.bias"].any() and step["a.weight"].any()


def _told(path: Path) -> Path:
    path.with_suffix(".json").write_text(json.dumps({"decisions": 1000, "game_sides": 10, "weight": {"mean_square": 0.03}}),
                                         encoding="utf-8")
    return path


def test_the_tool_moves_the_policy_by_the_passs_step_and_the_value_head_by_adams(tmp_path):
    """From the state that --begin-metric makes and from its own afterwards, the metric taking each round's gradient in. It
    refuses a step without a metric, a metric without a step, and a step that is not finite."""
    from tools.pg_adam_step import EXIT_REFUSED, main
    pi0 = _network(tmp_path)
    bank = [_told(_grad(tmp_path, pi0, seed, f"bank{seed}.pt")[0]) for seed in (5, 6, 7)]
    state = tmp_path / "adam0.pt"
    assert main(["--checkpoint", str(pi0), "--lr", str(LR), "--state-out", str(state), "--begin-metric", *map(str, bank)]) == 0
    path, g = _grad(tmp_path, pi0, 1, "g1.pt")
    _told(path)
    base = ["--checkpoint", str(pi0), "--grad", str(path), "--lr", str(LR)]
    nowhere = ["--out", str(tmp_path / "no.pt"), "--state-out", str(tmp_path / "no_adam.pt")]
    assert main(base + ["--out", str(tmp_path / "adam.pt"), "--state-out", str(tmp_path / "adam_adam.pt")]) == 0
    assert main(base + ["--state", str(state), *nowhere]) == EXIT_REFUSED               # a metric, and no step
    policy = {n: t for n, t in g.items() if group_of(n) not in OWN_LOSS}
    step = {n: 1e-3 * torch.randn_like(t) for n, t in policy.items()}
    made = torch.load(path, weights_only=True)
    figures = {"kl": KL, "read": 1.05e-3}
    torch.save({**made, "step": {**step, next(iter(step)): next(iter(step.values())) / 0}, "natural": figures}, path)
    assert main(base + ["--state", str(state), *nowhere]) == EXIT_REFUSED               # a step that is not finite
    torch.save({**made, "step": step, "natural": figures}, path)
    assert main(base + nowhere) == EXIT_REFUSED and not (tmp_path / "no.pt").exists()   # a step, and no metric
    assert main(base + ["--state", str(state), "--out", str(tmp_path / "pi1.pt"), "--state-out", str(tmp_path / "adam1.pt")]) == 0
    before, adams, after = (_parameters(p) for p in (pi0, tmp_path / "adam.pt", tmp_path / "pi1.pt"))
    assert 0 < len(policy) < len(before)
    for n, p in before.items():
        assert torch.equal(after[n], p + step[n] if n in policy else adams[n]), n
    assert json.loads((tmp_path / "pi1.step.json").read_text(encoding="utf-8"))["natural"] == figures
    want = Metric({n: t.shape for n, t in policy.items()})
    for of in [torch.load(p, weights_only=True)["total"] for p in bank] + [policy]:
        want.take(of, 1000 * 0.03 / 100)
    kept = torch.load(tmp_path / "adam1.pt", weights_only=True)["metric"]
    assert kept["rounds"] == 4 and all(torch.equal(a, b) for n in want.sums for a, b in zip(want.sums[n], kept["sums"][n]))


@pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
def test_the_pass_makes_a_step_of_the_kl_it_is_asked_for_and_the_tool_takes_it(tmp_path):
    """On two games of a tiny network: the gradient is the plain pass's, the step's KL is read by a forward of its own on
    other game-sides, more products climb further for the same KL, and the two tools go from one round to the next."""
    from helpers.pg_games import played_turn_games
    from test_pg_game_pass import with_results
    from tools.pg_adam_step import main as adam_step
    from tools.pg_game_pass import main
    from tools.pg_positions import record_facts, result_path
    played = played_turn_games(2)
    records, _ = with_results(played.records, dict(zip(sorted(played.records), ("win", "loss"))), tmp_path / "games")
    common = ["--checkpoint", str(played.checkpoint), "--games", str(tmp_path / "games"), "--device", "cpu", "--lam", "0.95",
              "--both-estimates"]
    plain, state = tmp_path / "plain.pt", tmp_path / "adam0.pt"
    assert main([*common, "--out", str(plain)]) == 0
    for args in (["--natural-kl", "1e-3"], ["--natural-state", str(state)]):
        with pytest.raises(SystemExit):
            main([*common, "--out", str(plain), *args])
    assert adam_step(["--checkpoint", str(played.checkpoint), "--lr", "1e-3", "--state-out", str(state),
                      "--begin-metric", str(plain)]) == 0
    made = {}
    for products in (1, 6):
        out = tmp_path / f"grad{products}.pt"
        assert main([*common, "--out", str(out), "--natural-kl", "1e-3", "--natural-state", str(state), "--natural-products",
                     str(products), "--natural-games", "1"]) == 0
        made[products] = torch.load(out, weights_only=True)
    first = torch.load(plain, weights_only=True)
    assert first["step"] is None and first["natural"] is None
    for products, got in made.items():
        figures = got["natural"]
        assert all(torch.equal(t, first["total"][n]) for n, t in got["total"].items())
        assert figures["read"] == pytest.approx(1e-3, rel=0.35) and figures["kl"] == 1e-3 and len(figures["gains"]) == products + 1
        assert 0 < figures["decisions"] < got["decisions"]
        assert set(got["step"]) == {n for n in got["names"] if group_of(n) not in OWN_LOSS}
        assert figures["slope"] == pytest.approx(sum(float((d * got["total"][n]).sum()) for n, d in got["step"].items()), rel=1e-3)
    one, six = (made[k]["natural"] for k in (1, 6))
    assert six["gains"][1] == pytest.approx(one["gains"][1], rel=1e-3) and six["gains"][-1] > 1.2 * one["gains"][-1]
    assert adam_step(["--checkpoint", str(played.checkpoint), "--grad", str(tmp_path / "grad6.pt"), "--state", str(state),
                      "--out", str(tmp_path / "pi.pt"), "--state-out", str(tmp_path / "adam1.pt"), "--lr", "1e-3"]) == 0
    assert torch.load(tmp_path / "adam1.pt", weights_only=True)["metric"]["rounds"] == 2
    old, new = _parameters(played.checkpoint), _parameters(tmp_path / "pi.pt")
    assert all(torch.equal(new[n], old[n] + d) for n, d in made[6]["step"].items())
    # A game-side that another network played is not learnt from: it is the first that the step's length is read on.
    path = result_path(records[sorted(records)[0]])
    result = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**result, "checkpoint_sha256_b": "0" * 64}), encoding="utf-8")
    assert main([*common, "--out", str(tmp_path / "apart.pt"), "--natural-kl", "1e-3", "--natural-state", str(state),
                 "--natural-products", "1", "--natural-games", "1"]) == 0
    got = torch.load(tmp_path / "apart.pt", weights_only=True)
    lengths = [int(f["decisions"]) for of in record_facts(records).values() for f in of.values() if f["checkpoint_sha256"] != "0" * 64]
    left_out = sum(g["decisions"] for g in made[1]["groups"]) - sum(lengths)
    assert got["skipped_sides"] == 1 and got["natural"]["apart"] == 0.25 and made[1]["natural"]["apart"] == 0
    assert got["natural"]["decisions"] - left_out in lengths and left_out > 0
