"""DESIGN.md, "What else is within reach", note 1, on the CPU: the forms
without a card-to-card copy give the same bits as the pass's.

- `F.log_softmax(torch.where(valid, x, -inf))` against
  `F.log_softmax(x.masked_fill(~valid, -inf))` (own_loss.py:197), forward
  and gradient, over the four laws' shapes at step 100 of pause A
  ([4, 25], [4, 1, 2], [4, 1, 367], [4, 1, 4]); the row taken with
  `.squeeze(1)` against `[:, 0]` (pg_loss.py:75);
- `torch.maximum(..., out=sums[1])` against `sums[1] = torch.maximum(...)`
  (pg_game_pass.py:353).

Usage: exact_forms_cpu.py. A few seconds."""
from __future__ import annotations

import torch
import torch.nn.functional as F

SHAPES = [(4, 25), (4, 1, 2), (4, 1, 367), (4, 1, 4)]


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def laws_match(draws: int = 200) -> bool:
    ok = True
    for i in range(draws):
        shape = SHAPES[i % len(SHAPES)]
        x = (torch.randn(shape) * 10).requires_grad_(True)
        valid = torch.rand(shape) > 0.3
        valid[..., 0] = True                       # every law has a legal entry
        g = torch.randn(shape[0])
        old = F.log_softmax(x.masked_fill(~valid, float("-inf")), dim=-1)
        new = F.log_softmax(torch.where(valid, x, float("-inf")), dim=-1)
        (old_grad,) = torch.autograd.grad((old.reshape(shape[0], -1)[:, :1][:, 0] * g).sum(), x)
        (new_grad,) = torch.autograd.grad((new.reshape(shape[0], -1)[:, :1].squeeze(1) * g).sum(), x)
        ok &= same_bits(old.detach(), new.detach()) and same_bits(old_grad, new_grad)
    return ok


def maximum_matches(draws: int = 50) -> bool:
    old = torch.zeros(6, dtype=torch.float64)
    new = old.clone()
    for _ in range(draws):
        d = torch.randn(7, dtype=torch.float64)
        old[1] = torch.maximum(old[1], d.abs().max())
        torch.maximum(new[1], d.abs().max(), out=new[1])
    return same_bits(old, new)


def main() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(4)
    print("where and squeeze: same bits:", laws_match())
    print("maximum with out=: same bits:", maximum_matches())


if __name__ == "__main__":
    main()
