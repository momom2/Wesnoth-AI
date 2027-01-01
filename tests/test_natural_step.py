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

from tools import pg_positions  # noqa: E402
from wesnoth_ai import game_core as gc  # noqa: E402
from wesnoth_ai.natural_step import DAMPING, LEAN_FLOOR, Flat, Lean, Metric, Preconditioner, blocks_of, matrix_of  # noqa: E402
from wesnoth_ai.param_groups import OWN_LOSS, group_of  # noqa: E402

SHAPES = {"a.weight": (18, 20), "a.bias": (18,), "bare.weight": (19, 23), "norm.weight": (24,), "norm.bias": (24,), "table.weight": (5, 30)}
KL = 1e-3


def _rounds(count: int, seed: int = 0):
    torch.manual_seed(seed)
    sides = {n: (torch.randn(s[0], s[0]), torch.randn(s[1], s[1])) for n, s in SHAPES.items() if len(s) == 2}
    return [{n: sides[n][0] @ torch.randn(s) @ sides[n][1] if n in sides else torch.randn(s) for n, s in SHAPES.items()}
            for _ in range(count)]


def _after(gradients, noises=None):
    metric = Metric(SHAPES)
    for g, noise in zip(gradients, noises or [1.0] * len(gradients)):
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
    """P^-1 g by P as the docstring has it, written out with whole matrices; and a gradient twice as loud under four times the
    noise tells the same."""
    rounds, noises = _rounds(6), [1.0, 2.0, 0.5, 1.0, 3.0]
    told, noise = rounds[:-1], sum(noises)
    assert blocks_of(SHAPES) == [["a.weight", "a.bias"], ["bare.weight"], ["table.weight"], ["norm.weight"], ["norm.bias"]]
    solve = Preconditioner(_after(told, noises))
    vector = solve.flat.vector(rounds[-1])
    louder = Preconditioner(_after([{n: 2 * t for n, t in g.items()} for g in told], [4 * n for n in noises]))
    assert torch.allclose(louder(vector), solve(vector), rtol=1e-4)
    direction = solve.flat.tensors(solve(vector))
    mean = sum((t.double() ** 2).sum() for g in told for t in g.values()) / noise / sum(t.numel() for t in rounds[0].values())
    for block in solve.blocks:
        gs = torch.stack([matrix_of(block, g).double() for g in told])
        g, d = matrix_of(block, rounds[-1]).double(), matrix_of(block, direction).double()
        if min(g.shape) >= 17:
            L, R = torch.einsum("rij,rkj->ik", gs, gs) / noise, torch.einsum("rij,rik->jk", gs, gs) / noise
            trace = L.trace()
            damping = DAMPING * (1 + mean * g.numel() / trace) ** 0.5
            L, R = (m + damping * trace / len(m) * torch.eye(len(m), dtype=torch.float64) for m in (L, R))
            pd = torch.einsum("ij,jk,kl->il", L, d, R) / trace
        else:
            squares = (gs ** 2).sum(0) / noise
            pd = (squares + DAMPING ** 2 * (squares.mean() + mean)) * d
        assert torch.allclose(pd, g, rtol=1e-3, atol=1e-4 * float(g.abs().max())), block


def test_the_metric_goes_on_from_its_saved_state(tmp_path):
    rounds, first, again = _rounds(4), _after(_rounds(3)), Metric(SHAPES)
    torch.save(first.state_dict(), tmp_path / "metric.pt")
    again.load_state_dict(torch.load(tmp_path / "metric.pt", weights_only=True))
    for m in (first, again):
        m.take(rounds[-1], 2.0)
    assert again.noise == first.noise == 5.0
    assert all(torch.equal(a, b) for n in first.sums for a, b in zip(first.sums[n], again.sums[n]))
    with pytest.raises(ValueError, match="no gradient"):
        Preconditioner(Metric(SHAPES))


def test_a_tensor_no_gradient_moved_stays():
    """One whose gradients were 0, and one that no gradient had."""
    rounds = _rounds(3)
    for g in rounds:
        g["bare.weight"] = torch.zeros(SHAPES["bare.weight"])
    solve = Preconditioner(_after([{n: t for n, t in g.items() if n != "norm.bias"} for g in rounds]))
    step = solve.flat.tensors(solve(solve.flat.vector(rounds[-1])))
    assert not step["bare.weight"].any() and not step["norm.bias"].any() and step["a.weight"].any()
    assert all(bool(torch.isfinite(d).all()) for d in step.values())


def test_a_gradient_leans_by_a_power_of_its_two_sides_covariances():
    """Half the power twice is the covariances themselves. What has no two sides stays, and a matrix that no gradient told of."""
    rounds = _rounds(6)
    told = [{n: t for n, t in g.items() if n != "bare.weight"} for g in rounds[:-1]]
    for known in (rounds[:-1], told):
        metric = _after(known)
        half, flat = Lean(metric, 0.5), Flat(SHAPES)
        twice = flat.tensors(half(half(flat.vector(rounds[-1]))))
        for block in metric.blocks:
            got, due = matrix_of(block, twice).double(), matrix_of(block, rounds[-1]).double()
            if min(due.shape) >= 17 and block[0] in known[0]:
                L, R = (s.double() / s.double().trace() * len(s) + LEAN_FLOOR * torch.eye(len(s), dtype=torch.float64)
                        for s in metric.sums[block[0]])
                assert not torch.allclose(L @ due @ R, due, rtol=0.1)
                due = L @ due @ R
            assert torch.allclose(got, due, rtol=1e-3, atol=1e-4 * float(due.abs().max())), block


def test_the_tool_moves_the_policy_by_the_passs_step_and_the_value_head_by_adams(tmp_path):
    from tools.pg_adam_step import EXIT_REFUSED, main
    pi0 = _network(tmp_path)
    path, g = _grad(tmp_path, pi0, 1, "g1.pt")
    base = ["--checkpoint", str(pi0), "--grad", str(path), "--lr", str(LR)]
    nowhere = ["--out", str(tmp_path / "no.pt"), "--state-out", str(tmp_path / "no_adam.pt")]
    assert main(base + ["--out", str(tmp_path / "adam.pt"), "--state-out", str(tmp_path / "adam_adam.pt")]) == 0
    policy = {n: t for n, t in g.items() if group_of(n) not in OWN_LOSS}
    step = {n: 1e-3 * torch.randn_like(t) for n, t in policy.items()}
    made, figures = torch.load(path, weights_only=True), {"kl": KL, "read": 1.05e-3}
    first = next(iter(step))
    for bad in ({**step, first: step[first] / 0}, {n: d for n, d in step.items() if n != first}):
        torch.save({**made, "step": bad, "natural": figures}, path)
        assert main(base + nowhere) == EXIT_REFUSED and not (tmp_path / "no.pt").exists()
    torch.save({**made, "step": step, "natural": figures}, path)
    assert main(base + ["--out", str(tmp_path / "pi1.pt"), "--state-out", str(tmp_path / "adam1.pt")]) == 0
    before, adams, after = (_parameters(p) for p in (pi0, tmp_path / "adam.pt", tmp_path / "pi1.pt"))
    assert 0 < len(policy) < len(before)
    for n, p in before.items():
        assert torch.equal(after[n], p + step[n] if n in policy else adams[n]), n
    assert json.loads((tmp_path / "pi1.step.json").read_text(encoding="utf-8"))["natural"] == figures


@pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
def test_the_pass_makes_a_step_of_the_kl_it_is_asked_for_and_the_tool_takes_it(tmp_path, monkeypatch):
    """On two games of a tiny network: the gradient is the plain pass's, the step's KL is read by a forward of its own on
    other game-sides, more products climb further for the same KL, and the two tools go from one round to the next."""
    from helpers.pg_games import played_turn_games
    from test_pg_game_pass import with_results
    from tools.pg_adam_step import main as adam_step
    from tools.pg_game_pass import GamePass, GamePassConfig, main
    from tools.pg_positions import record_facts, result_path
    played = played_turn_games(2)
    records, _ = with_results(played.records, dict(zip(sorted(played.records), ("win", "loss"))), tmp_path / "games")
    common = ["--checkpoint", str(played.checkpoint), "--games", str(tmp_path / "games"), "--device", "cpu", "--lam", "0.95",
              "--both-estimates"]
    plain = tmp_path / "plain.pt"
    assert main([*common, "--out", str(plain)]) == 0
    made = {}
    for products in (1, 6):
        out = tmp_path / f"grad{products}.pt"
        assert main([*common, "--out", str(out), "--natural-kl", "1e-3", "--natural-products", str(products),
                     "--natural-games", "1"]) == 0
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
    assert adam_step(["--checkpoint", str(played.checkpoint), "--grad", str(tmp_path / "grad6.pt"), "--out", str(tmp_path / "pi.pt"), "--state-out", str(tmp_path / "adam1.pt"), "--lr", "1e-3"]) == 0
    old, new = _parameters(played.checkpoint), _parameters(tmp_path / "pi.pt")
    assert all(torch.equal(new[n], old[n] + d) for n, d in made[6]["step"].items())
    # What games have settled is left out: the step is the same one less a multiple of the way, and as long as was asked.
    way = tmp_path / "way.pt"
    torch.save(made[1]["step"], way)
    assert main([*common, "--out", str(tmp_path / "less.pt"), "--natural-kl", "1e-3", "--natural-products", "6",
                 "--natural-games", "1", "--settled", str(way)]) == 0
    less = torch.load(tmp_path / "less.pt", weights_only=True)
    whole, along, left = (torch.cat([d[n].reshape(-1) for n in sorted(d)]).double() for d in (made[6]["step"], made[1]["step"], less["step"]))
    both, whole_step = torch.stack([whole, along], dim=1), whole
    fitted = torch.linalg.lstsq(both, left[:, None]).solution
    assert float((both @ fitted - left[:, None]).norm()) < 1e-3 * float(left.norm()) and float(fitted[0]) > 0 > float(fitted[1])
    assert 0 < less["natural"]["settled"] < 1 and less["natural"]["read"] == pytest.approx(1e-3, rel=0.35) and six["settled"] is None
    with pytest.raises(SystemExit):
        main([*common, "--out", str(tmp_path / "less.pt"), "--settled", str(way)])
    # A step that leans is another one of the KL asked for; its slope is what the gradient itself says, less than the plain step's.
    assert main([*common, "--out", str(tmp_path / "lean.pt"), "--natural-kl", "1e-3", "--natural-products", "6",
                 "--natural-games", "1", "--natural-lean", "0.3"]) == 0
    lean = torch.load(tmp_path / "lean.pt", weights_only=True)
    leant = torch.cat([lean["step"][n].reshape(-1) for n in sorted(lean["step"])]).double()
    told = torch.cat([lean["total"][n].reshape(-1) for n in sorted(lean["step"])]).double()
    assert lean["natural"]["read"] == pytest.approx(1e-3, rel=0.35)
    assert lean["natural"]["slope"] == pytest.approx(float(told @ leant), rel=1e-3)
    assert 0 < lean["natural"]["slope"] / lean["natural"]["read"] ** 0.5 < six["slope"] / six["read"] ** 0.5
    assert float((leant / leant.norm()) @ (whole_step / whole_step.norm())) < 0.999
    for refused in (["--natural-lean", "0.3"], ["--natural-kl", "1e-3", "--natural-lean", "1"]):
        with pytest.raises(SystemExit):
            main([*common, "--out", str(tmp_path / "lean.pt"), *refused])
    # Stopped after two groups and begun again, the pass makes the same step: the metric is saved with what it had summed.
    config = GamePassConfig(streams=1, lam=0.95, both_estimates=True, natural_kl=1e-3, natural_products=1, natural_games=1)
    pass_, built, build = GamePass(played.checkpoint, records, torch.device("cpu"), config), [], pg_positions.positions_of
    with monkeypatch.context() as m:
        m.setattr(pg_positions, "positions_of", lambda *a, **k: built.append(k["game"]) or build(*a, **k))
        whole = pass_.run()
    # A game that the gradient has brought by waits for the natural step: it is not replayed a second time.
    assert pass_.natural_games and all(built.count(g) == 1 for g in pass_.natural_games)
    stopped, partial = GamePass(played.checkpoint, records, torch.device("cpu"), config), tmp_path / "some.partial.pt"
    of_two = stopped.groups[:2]
    stopped._group_gradient = lambda group, compute=stopped._group_gradient: compute(group) if group in of_two else 1 / 0
    with pytest.raises(ZeroDivisionError):
        stopped.run(partial, save_every_s=0.0)
    stopped.loader.close()
    again = GamePass(played.checkpoint, records, torch.device("cpu"), config)
    again._group_gradient = lambda group, compute=again._group_gradient: compute(group) if group not in of_two else 1 / 0
    got = again.run(partial)
    assert len(whole["groups"]) > 2 and all(torch.equal(d, whole["step"][n]) for n, d in got["step"].items())
    # A game-side that another network played is not learnt from: it is the first that the step's length is read on.
    path = result_path(records[sorted(records)[0]])
    result = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**result, "checkpoint_sha256_b": "0" * 64}), encoding="utf-8")
    assert main([*common, "--out", str(tmp_path / "apart.pt"), "--natural-kl", "1e-3",
                 "--natural-products", "1", "--natural-games", "1"]) == 0
    got = torch.load(tmp_path / "apart.pt", weights_only=True)
    lengths = [int(f["decisions"]) for of in record_facts(records).values() for f in of.values() if f["checkpoint_sha256"] != "0" * 64]
    left_out = sum(g["decisions"] for g in made[1]["groups"]) - sum(lengths)
    assert got["skipped_sides"] == 1 and got["natural"]["apart"] == 0.25 and made[1]["natural"]["apart"] == 0
    assert got["natural"]["decisions"] - left_out in lengths and left_out > 0
