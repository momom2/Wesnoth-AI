"""The policy's natural step (wesnoth_ai/natural_step.py) and its place in the loop's step tool (tools/pg_adam_step.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from test_pg_adam_step import LR, _grad, _network, _parameters  # noqa: E402

from wesnoth_ai.natural_step import DAMPING, READ_DECAY, SURE, TOLD, NaturalStep, blocks_of, matrix_of, product  # noqa: E402

SHAPES = {"a.weight": (18, 20), "a.bias": (18,), "bare.weight": (19, 23), "norm.weight": (24,), "norm.bias": (24,), "table.weight": (5, 30)}
KL = 1e-3


def _rounds(count: int, seed: int = 0):
    torch.manual_seed(seed)
    sides = {n: (torch.randn(s[0], s[0]), torch.randn(s[1], s[1])) for n, s in SHAPES.items() if len(s) == 2}
    return [{n: sides[n][0] @ torch.randn(s) @ sides[n][1] if n in sides else torch.randn(s) for n, s in SHAPES.items()}
            for _ in range(count)]


def _after(rounds, noises=None, decay=0.9):
    natural = NaturalStep(SHAPES, decay)
    for g, noise in zip(rounds, noises or [1.0] * len(rounds)):
        natural.take(g, noise)
    return natural


def test_the_direction_solves_the_two_sides_covariances():
    """The direction is F^-1 g by F as the docstring has it (written out with whole matrices), from the rounds before, which
    count less by the decay; and a round twice as loud under four times the noise tells the same."""
    rounds, noises = _rounds(6), [1.0, 2.0, 0.5, 1.0, 3.0, 1.0]
    natural = _after([{n: 2 * t for n, t in g.items()} for g in rounds[:-1]] + rounds[-1:], [4 * n for n in noises[:-1]] + noises[-1:])
    assert blocks_of(SHAPES) == [["a.weight", "a.bias"], ["bare.weight"], ["table.weight"], ["norm.weight"], ["norm.bias"]]
    weights = torch.tensor([0.9 ** (4 - r) for r in range(5)], dtype=torch.float64)
    squares = torch.stack([product(g, g) / torch.tensor(noise, dtype=torch.float64) for g, noise in zip(rounds[:-1], noises)])
    floor = DAMPING ** 2 * weights @ squares / weights.sum() / sum(t.numel() for t in rounds[0].values())
    for block in natural.blocks:
        gs = torch.stack([matrix_of(block, g) / noise ** 0.5 for g, noise in zip(rounds[:-1], noises)])
        g, d = matrix_of(block, rounds[-1]), matrix_of(block, natural.direction)
        if min(g.shape) >= 17:
            L = torch.einsum("r,rij,rkj->ik", weights, gs, gs) / weights.sum()
            R = torch.einsum("r,rij,rik->jk", weights, gs, gs) / weights.sum()
            trace = L.trace()
            L, R = (m + DAMPING * m.diagonal().mean() * torch.eye(len(m), dtype=torch.float64) for m in (L, R))
            fd = torch.einsum("ij,jk,kl->il", L, d, R) / trace + floor * d
        else:
            squares = torch.einsum("r,rij->ij", weights, gs ** 2) / weights.sum()
            fd = (squares + DAMPING ** 2 * squares.mean() + floor) * d
        assert torch.allclose(fd, g, rtol=1e-3, atol=1e-5 * float(g.abs().max())), block
    assert natural.square == pytest.approx(product(natural.direction, rounds[-1]), rel=1e-5)


def test_the_length_is_read_on_the_rounds_that_follow():
    """Each round's gradient reads the direction before it, once enough rounds told that one: the step's KL is half its square
    there, on their average."""
    rounds, noises = _rounds(TOLD + 5), [1.0, 2.0, 0.5, 1.0, 3.0, 1.0, 2.0, 0.7, 1.5]
    told = [_after(rounds[:r], noises[:r]) for r in range(1, TOLD + 6)]
    reads = [product(told[r - 1].direction, rounds[r]) ** 2 / noises[r] / told[r - 1].square for r in range(TOLD + 1, TOLD + 5)]
    weights = [READ_DECAY ** (3 - i) for i in range(4)]
    stretch = sum(w * x for w, x in zip(weights, reads)) / sum(weights)
    step, figures = told[-1].step(KL)
    assert figures["stretch"] == pytest.approx(stretch, rel=1e-6) and figures["rounds"] == TOLD + 5
    assert 0.5 * stretch * product(step, rounds[-1]) * figures["rate"] == pytest.approx(KL, rel=1e-5)
    assert all(torch.allclose(step[n], figures["rate"] * d) for n, d in told[-1].direction.items())
    told[TOLD + 1].step(KL)
    for few in told[:TOLD + 1]:
        with pytest.raises(ValueError, match=f"round {TOLD + 2} is the first"):
            few.step(KL)


def test_the_length_goes_by_the_kl_that_the_last_step_had():
    """A step that moved the policy four times as far as it was meant to makes the next one half as long for its square, and
    the KLs read of steps outweigh what gradients told."""
    rounds = _rounds(TOLD + 4)
    natural, blind = (_after(rounds[:-2]) for _ in range(2))
    first = natural.step(KL)[1]
    natural.take(rounds[-2], 1.0, moved=4 * KL)
    blind.take(rounds[-2], 1.0)
    second, unread = natural.step(KL)[1], blind.step(KL)[1]
    assert second["stretch"] == pytest.approx(4 * first["stretch"], rel=0.05)
    assert second["rate"] ** 2 * second["square"] == pytest.approx(first["rate"] ** 2 * first["square"] / 4, rel=0.05)
    old = natural.readings
    natural.take(rounds[-1], 1.0, moved=KL)                    # as far as it was meant to: the length stays
    assert natural.step(KL)[1]["stretch"] == pytest.approx(second["stretch"], rel=1e-6)
    assert natural.readings == pytest.approx(SURE + READ_DECAY * old)
    before = blind.stretches, blind.readings
    blind.take(rounds[-1], 1.0)                                # no KL read: the gradient's own reading, of weight one
    assert blind.readings == pytest.approx(1 + READ_DECAY * before[1]) and unread["stretch"] != second["stretch"]


def test_it_goes_on_from_its_saved_state(tmp_path):
    rounds, first = _rounds(TOLD + 4), _after(_rounds(TOLD + 2))
    first.step(KL)
    torch.save(first.state_dict(), tmp_path / "metric.pt")
    again = NaturalStep(SHAPES, 0.9)
    again.load_state_dict(torch.load(tmp_path / "metric.pt", weights_only=True))
    for m in (first, again):
        for g, moved in zip(rounds[-2:], (2 * KL, None)):
            m.take(g, 1.0, moved)
    a, b = first.step(KL), again.step(KL)
    assert a[1] == b[1] and all(torch.equal(a[0][n], b[0][n]) for n in SHAPES)
    with pytest.raises(ValueError, match="other parameters"):
        NaturalStep({"a.weight": (18, 20)}, 0.9).load_state_dict(again.state_dict())


def test_a_tensor_the_rounds_never_moved_stays():
    rounds = _rounds(TOLD + 2)
    for g in rounds:
        g["bare.weight"] = torch.zeros(SHAPES["bare.weight"])
        g["norm.bias"] = torch.zeros(SHAPES["norm.bias"])
    step, _ = _after(rounds).step(KL)
    assert not step["bare.weight"].any() and not step["norm.bias"].any() and step["a.weight"].any()


def _told(path: Path, moved=None) -> Path:
    path.with_suffix(".json").write_text(json.dumps({"decisions": 1000, "game_sides": 10, "weight": {"mean_square": 0.03},
                                                     "moved": moved}), encoding="utf-8")
    return path


def test_the_tool_moves_the_policy_by_the_natural_step_and_the_value_head_by_adams(tmp_path):
    """From the banked rounds at the first step and from the state afterwards; without either it refuses, and so it does a
    KL read from another network than the one the last step started from, and a step after it that forgets --natural-kl."""
    from tools.pg_adam_step import EXIT_REFUSED, OWN_LOSS, main
    from wesnoth_ai.param_groups import group_of
    pi0 = _network(tmp_path)
    bank = [_told(_grad(tmp_path, pi0, seed, f"bank{seed}.pt")[0]) for seed in range(5, 6 + TOLD)]
    path, g = _grad(tmp_path, pi0, 1, "g1.pt")
    _told(path)
    base = ["--checkpoint", str(pi0), "--grad", str(path), "--lr", str(LR)]
    assert main(base + ["--natural-kl", "1e-3", "--out", str(tmp_path / "no.pt"), "--state-out", str(tmp_path / "no_adam.pt")]) == EXIT_REFUSED
    assert not (tmp_path / "no.pt").exists()
    assert main(base + ["--out", str(tmp_path / "adam.pt"), "--state-out", str(tmp_path / "adam_adam.pt")]) == 0
    assert main(base + ["--natural-kl", "1e-3", "--natural-from", *map(str, bank), "--out", str(tmp_path / "pi1.pt"),
                        "--state-out", str(tmp_path / "adam1.pt")]) == 0
    before, adams, after = (_parameters(p) for p in (pi0, tmp_path / "adam.pt", tmp_path / "pi1.pt"))
    policy = {n: t for n, t in g.items() if group_of(n) not in OWN_LOSS}
    natural, noise = NaturalStep({n: t.shape for n, t in policy.items()}), 1000 * 0.03 / 100
    for p in bank:
        natural.take(torch.load(p, weights_only=True)["total"], noise)
    natural.take(policy, noise)
    want, figures = natural.step(1e-3)
    assert 0 < len(policy) < len(before)
    for n, p in before.items():
        assert torch.equal(after[n], p + want[n] if n in policy else adams[n]), n
    record = json.loads((tmp_path / "pi1.step.json").read_text(encoding="utf-8"))
    assert record["natural"] == {"noise": pytest.approx(0.3), "last_kl": None, **figures} and figures["rounds"] == TOLD + 2

    path2, g2 = _grad(tmp_path, tmp_path / "pi1.pt", 2, "g2.pt")
    second = ["--checkpoint", str(tmp_path / "pi1.pt"), "--grad", str(path2), "--lr", str(LR), "--state", str(tmp_path / "adam1.pt"),
              "--natural-kl", "1e-3", "--natural-from", *map(str, bank), "--out", str(tmp_path / "pi2.pt"),
              "--state-out", str(tmp_path / "adam2.pt")]
    _told(path2, {"from": "another network", "kl": 2e-3, "decisions": 100})
    assert main(second) == EXIT_REFUSED and not (tmp_path / "pi2.pt").exists()
    _told(path2, {"from": record["base_sha256"], "kl": 2e-3, "decisions": 100})
    at = second.index("--natural-kl")
    assert main(second[:at] + second[at + 2:]) == EXIT_REFUSED and not (tmp_path / "pi2.pt").exists()
    assert main(second) == 0
    natural.take({n: g2[n] for n in policy}, noise, 2e-3)
    want, figures = natural.step(1e-3)
    final = _parameters(tmp_path / "pi2.pt")
    assert figures["rounds"] == TOLD + 3 and all(torch.equal(final[n], after[n] + want[n]) for n in policy)
    assert json.loads((tmp_path / "pi2.step.json").read_text(encoding="utf-8"))["natural"]["last_kl"] == 2e-3
