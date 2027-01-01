"""The solution of F x = b by a few products with F, the policy's Fisher matrix (tools/policy_curvature.py multiplies by it).

F is far too large to be written down, but its product with a direction costs one pass over some games. `solve` takes x from
the span of a few directions whose products are known, such that what is left of b has no part along any of them (Galerkin's
condition; for a symmetric F that x is the nearest to the solution in F's own norm). Each new direction is an approximate
solution for what is left, `precondition(left)`, without its parts that the known products already cover: preconditioned
conjugate gradients (Hestenes and Stiefel 1952).

A vector is one flat float32 tensor in main memory.
"""
from __future__ import annotations

from typing import Callable, List, NamedTuple, Sequence, Tuple

import torch

FLOOR = 1e-3                        # of the known directions, scaled to d'Fd = 1, a combination under this is left out


class Solution(NamedTuple):
    x: torch.Tensor
    gains: List[float]              # b'x with none, one, ... all of the products: it can only grow, towards b'F^-1 b
    image: torch.Tensor             # F x, by the same products


def _coefficients(A: torch.Tensor, right: Sequence[float]) -> List[float]:
    """c with A c = right, A the known d_i' F d_j: made symmetric, scaled to a diagonal of 1, small eigenvalues left out."""
    size = A.diagonal().clamp_min(1e-300).sqrt()
    values, axes = torch.linalg.eigh((A + A.T) / 2 / size[:, None] / size)
    held = values > FLOOR
    right = torch.tensor(right, dtype=torch.float64) / size
    return ((axes[:, held] @ ((axes[:, held].T @ right) / values[held])) / size).tolist()


def solve(b: torch.Tensor, precondition: Callable[[torch.Tensor], torch.Tensor], product: Callable[[torch.Tensor], torch.Tensor],
          products: int) -> Solution:
    """x with F x = b, as near as `products` products bring it."""
    S, Y, told, gains, c = [], [], [], [], []                   # the directions, their products, d'b of each
    A = torch.zeros((0, 0), dtype=torch.float64)
    for _ in range(products):
        gains.append(sum(x * y for x, y in zip(c, told)))
        left = b.clone()
        for x, w in zip(c, Y):
            left.sub_(w, alpha=x)
        d = precondition(left)
        for x, s in zip(_coefficients(A, [_dot(w, d) for w in Y]) if S else [], S):
            d.sub_(s, alpha=x)
        w = product(d)
        S, Y, told = S + [d], Y + [w], told + [_dot(d, b)]
        row, column = [_dot(d, y) for y in Y], [_dot(s, w) for s in S[:-1]]
        A = torch.cat([torch.cat([A, torch.tensor(column, dtype=torch.float64)[:, None]], 1), torch.tensor([row], dtype=torch.float64)])
        c = _coefficients(A, told)
    gains.append(sum(x * y for x, y in zip(c, told)))
    x, image = torch.zeros_like(b), torch.zeros_like(b)
    for y, s, w in zip(c, S, Y):
        x.add_(s, alpha=y)
        image.add_(w, alpha=y)
    return Solution(x, gains, image)


def conjugate_to(x: torch.Tensor, image: torch.Tensor, ways: Sequence[torch.Tensor],
                 product: Callable[[torch.Tensor], torch.Tensor]) -> Tuple[torch.Tensor, float]:
    """(`x` less what of it lies along `ways` in the metric F, so that a step along what is left changes nothing of what is known of
    them: w'F x = 0 for each; the squared length x'F x that this took out). `image` is F x, as `solve` leaves it, so that only the
    ways' own lengths and angles take a product each. Those may be rough ones: what an error leaves of a way in the step, or
    takes too much, lies where a step neither gains nor loses to first order."""
    across = [product(w) for w in ways]
    gram = torch.tensor([[_dot(w, y) for y in across] for w in ways], dtype=torch.float64)
    lies = torch.tensor([_dot(w, image) for w in ways], dtype=torch.float64)
    along = torch.linalg.solve((gram + gram.T) / 2, lies)
    left = x.clone()
    for w, a in zip(ways, along.tolist()):
        left.sub_(w, alpha=a)
    return left, float(lies @ along)


def _dot(a: torch.Tensor, b: torch.Tensor) -> float:
    """In float64 sums of pieces: a float32 sum over 15 million terms can lose the small ones."""
    return float(sum(torch.dot(x, y).double() for x, y in zip(a.split(1 << 16), b.split(1 << 16))))
