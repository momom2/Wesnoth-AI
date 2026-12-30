"""A network with its hidden neurons in another order, those that are on together side by side. It plays as before, up to rounding.

    python training/metrics/products_on_20261230/pair_neurons.py --checkpoint PI.pt --games ROUND/games_self --out PAIRED.pt

A product that leaves out what is off (wesnoth_ai/hip_trunk.py, `product_on`) goes by pairs of neighbouring neurons, and has to take a
pair when either of the two is on in one of its few rows. So the order tells how much it computes. The tool reads game-sides as the
learning pass does, notes which neurons are on in which row, and joins the neurons into pairs whose members are on in the same tiles of
rows, as far as that can be had by a greedy matching and exchanges between two pairs. The pairs are then joined to fours, eights and
sixteens in the same way. What it brings is read on game-sides that told nothing, as is the KL from the network in its old order.
"""
import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import psutil
import torch

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "tools")]

from tools.narrow_network import drawn_sides, narrowed, walked  # noqa: E402
from tools.pg_game_pass import game_records  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402

TILE = 8                    # the rows that share a pair here; the product's own number may differ a little


class Patterns:
    """Which hidden neurons are on, row by row in the rows' own order, in every forward made inside the block."""

    def __init__(self, model):
        self.layers = list(model.encoder.layers)
        self.bits: List[List[np.ndarray]] = [[] for _ in self.layers]
        self.hooks = []

    def __enter__(self) -> "Patterns":
        self.hooks = [layer.linear1.register_forward_hook(lambda _m, _x, out, to=to: to.append(np.packbits((out > 0).numpy(), axis=1)))
                      for layer, to in zip(self.layers, self.bits)]
        return self

    def __exit__(self, *_) -> None:
        for hook in self.hooks:
            hook.remove()

    def layer(self, i: int) -> np.ndarray:
        """[rows, hidden] bool."""
        return np.unpackbits(np.concatenate(self.bits[i]), axis=1)[:, :self.layers[i].linear1.out_features].astype(bool)


def matched(together: np.ndarray) -> np.ndarray:
    """[n / 2, 2]: partners with a large sum of `together` [n, n], symmetric, over the pairs."""
    n, together = len(together), together.astype(np.float64)
    np.fill_diagonal(together, -np.inf)
    mate = np.full(n, -1)
    for at in np.argsort(-together, axis=None)[:60 * n]:                    # the best pair that is left, again and again
        i, j = divmod(int(at), n)
        if mate[i] < 0 and mate[j] < 0 and i != j:
            mate[i], mate[j] = j, i
    left = [i for i in range(n) if mate[i] < 0]
    while left:
        i = left.pop(0)
        j = max(left, key=lambda t: together[i, t])
        left.remove(j)
        mate[i], mate[j] = j, i
    np.fill_diagonal(together, 0.0)
    a = np.flatnonzero(np.arange(n) < mate)
    b = mate[a]
    for _ in range(4000):                                                   # two pairs change partners while any two gain by it
        own = together[a, b]
        both = own[:, None] + own[None]
        straight = together[np.ix_(a, a)] + together[np.ix_(b, b)] - both
        crossed = together[np.ix_(a, b)] + together[np.ix_(b, a)] - both
        gain = np.maximum(straight, crossed)
        np.fill_diagonal(gain, 0.0)
        used = np.zeros(len(a), dtype=bool)
        for at in np.argsort(-gain, axis=None)[:4 * len(a)]:
            i, j = divmod(int(at), len(a))
            if gain[i, j] <= 1e-9:
                break
            if used[i] or used[j]:
                continue
            used[i] = used[j] = True
            if straight[i, j] >= crossed[i, j]:
                b[i], a[j] = a[j], b[i]
            else:
                b[i], b[j] = b[j], b[i]
        if not used.any():
            break
    return np.stack([a, b], axis=1)


def order_of(on: np.ndarray) -> np.ndarray:
    """An order of the neurons of `on` [rows, hidden], their number a multiple of 16: the most used sixteen first."""
    tiles = on[:len(on) // TILE * TILE].reshape(-1, TILE, on.shape[1]).any(1)
    groups, some = np.arange(on.shape[1])[:, None], on[::4]
    for _ in range(4):                                                      # pairs by the tiles that need them, then by the rows
        x = tiles.astype(np.float32)
        groups = groups[matched(x.T @ x)].reshape(len(groups) // 2, -1)
        tiles = np.stack([some[:, group].any(1) for group in groups], axis=1)
    return groups[np.argsort(-tiles.mean(0), kind="stable")].reshape(-1)


def pairs_needed(on: np.ndarray, order: np.ndarray) -> float:
    """The share of the pairs that a tile of rows has to take."""
    tiles = on[:len(on) // TILE * TILE, order].reshape(-1, TILE, on.shape[1]).any(1)
    return float(tiles.reshape(len(tiles), -1, 2).any(2).mean())


def paired(ck: Dict, orders: Sequence[np.ndarray]) -> Dict:
    return narrowed(ck, [torch.from_numpy(o) for o in orders], [torch.zeros(len(o), dtype=torch.float64) for o in orders])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sides", type=int, default=16, help="the game-sides that tell the order")
    ap.add_argument("--check-sides", type=int, default=4, help="those that read what it brings")
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    if a.out.exists():
        ap.error(f"{a.out} exists")
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    torch.set_num_threads(a.threads)
    ck, cpu = torch.load(a.checkpoint, map_location="cpu", weights_only=True), torch.device("cpu")
    source = network_of(ck, cpu)
    sides = drawn_sides(game_records([a.games]), *source, a.sides + a.check_sides, 48)
    seen = []
    for part in (sides[:a.sides], sides[a.sides:]):
        with Patterns(source[1]) as patterns:
            walked(source, part)
        seen.append(patterns)
    told, check = seen
    orders = []
    for i in range(len(told.layers)):
        on, other = told.layer(i), check.layer(i)
        orders.append(order_of(on))
        print(f"layer {i}: {on.shape[1]} hidden, {other.sum(1).mean():.1f} on in a row; the pairs that {TILE} rows need: "
              f"{pairs_needed(other, np.arange(on.shape[1])):.3f} before, {pairs_needed(other, orders[-1]):.3f} now", flush=True)
    out = paired(ck, orders)
    read, kls = walked(network_of(out, cpu), sides[a.sides:], teacher=source)
    print(f"KL from the old order's laws {float(kls[0]) / read:.1e} nats a decision, over {read}")
    tmp = a.out.with_suffix(".tmp")
    torch.save(out, tmp)
    os.replace(tmp, a.out)
    print("written", a.out)


if __name__ == "__main__":
    main()
