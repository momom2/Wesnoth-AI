"""What small parts that the network does not have would bring: their gradients over a round's games, at no change of its play
(docs/new_parts_prereg_20261229.md).

    python new_parts.py read NET.pt CRITIC.npz OUT.npz GAMES_DIR ... [--share 0.7]              (the card)
    python new_parts.py show OUT.npz ...                                                        (processor)

A part that starts at 0 leaves the network as it is, and has a gradient all the same. What that gradient holds beside noise is what
learning the part would gain at first, for the KL it takes: the slope that the rounds' own steps are read by (step_slopes.py). It is
told by the products of the gradients of different groups of games, which share no noise. So one pass over games that are there reads
any number of candidates (growing a network by its gradients: GradMax, Evci et al. 2022, https://arxiv.org/abs/2201.05125).

At each layer `pairs`: a number a head for each kind of pair of rows, added to the attention's score (pair_sums.py): by the way from
one hex to the other, by the kinds of the two rows, by whether the one's unit can move to the other's hex or strike at it. At the
network's input `marks`: how many units of each side can move to a hex or strike at it, and at a unit.

The network's own weights get no gradient here, which takes a third off the pass. Large parts (more hidden units, more heads) are not
read: by their numbers the rounds there are could not tell them from noise.
"""
import argparse
import hashlib
import inspect
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
sys.path[:0] = [str(TREE), str(TREE / "tools"), str(HERE)]
import pair_sums  # noqa: E402
import tools.pg_positions as pg_positions  # noqa: E402
from tools.pg_game_pass import GamePass, GamePassConfig, game_records  # noqa: E402
from wesnoth_ai import turn_trunk  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run, to_host  # noqa: E402

ELO = 347.0                                         # of a unit of the expected result
COPIED_FROM = "d4fcaf9605"                          # turn_trunk._Layer.backward as `backward_with` was written from it


class Parts:
    """The candidates' gradients, added up from inside the layers' backward."""

    def __init__(self, model, device: torch.device):
        self.model, self.sums, self.kernel = model, {}, pair_sums.PairSums(device)

    def add(self, name: str, x: torch.Tensor) -> None:
        self.sums[name] = x if name not in self.sums else self.sums[name] + x

    @torch.no_grad()
    def take(self, layer, dx, qkv, lse, dctx, delta) -> None:
        at = next(i for i, w in enumerate(self.model._trunk_weights.layers) if w is layer.weights)
        facts, rows, (heads, d) = layer.lives.kept["facts"], len(dx), layer.shape
        self.add(f"pairs {at}", self.kernel.of(*qkv.view(rows, 3, heads, d).unbind(1), dctx.view(rows, heads, d), lse, delta,
                                               turn_trunk.tables_of(layer.lives, d).dq, facts.rows, facts.maps))
        if at == 0:
            with torch.autocast(dx.device.type, enabled=False):
                self.add("marks", dx.float().T @ facts.marks)


def backward_with(parts: Parts):
    """turn_trunk._Layer.backward as far as the rows' gradients go, with the parts' in the place of the weights'."""
    def backward(self, do, x, tab, kept):
        k, w, rows, (heads, d) = self.kernels, self.weights.back, len(x), self.shape
        (gain1, _), (gain2, _) = self.weights.norms
        qkv, ctx, lse, y1, h, f, y2 = kept
        du2, _ = k.norm_back(do, h, y2, gain2, self.eps)
        dh = k.back(2, k.back(3, du2, w[3], f), w[2], du2)
        du1, _ = k.norm_back(dh, x, y1, gain1, self.eps)
        dctx = k.back(1, du1, w[1])
        dqkv, delta = torch.empty((rows, 3, heads, d), dtype=torch.float16, device=x.device), torch.empty_like(lse)
        dtable = self.attend_back.launch(
            *qkv.view(rows, 3, heads, d).unbind(1), ctx.view(rows, heads, d), dctx.view(rows, heads, d), lse,
            delta, *dqkv.unbind(1), turn_trunk.tables_of(self.lives, d), self.lives.codes, self.places, tab)
        dx = k.back(0, dqkv.view(rows, -1), w[0], du1)
        parts.take(self, dx, qkv, lse, dctx, delta)
        return dx, dtable, [None] * 12                      # the weights, the biases and the norms
    return backward


class Reading(GamePass):
    """The pass over the games that the checkpoint played; the candidates' gradients kept by its groups."""

    def __init__(self, *args, **more):
        text = inspect.getsource(turn_trunk._Layer.backward)
        if hashlib.sha256(text.encode()).hexdigest()[:10] != COPIED_FROM:
            raise SystemExit("turn_trunk._Layer.backward is not what this program copied")
        pg_positions._build = pair_sums.build_with_reach     # what the loader asks of its processes
        super().__init__(*args, **more)
        self.parts, self.read = Parts(self.model, self.device), []
        staged = self.turns._staged

        def with_facts(turns, results, closing):
            out = staged(turns, results, closing=closing)
            out[1].life.kept["facts"] = pair_sums.facts_of([r for x in turns for r in x.rows.raws],
                                                          [p.reach for x in turns for p in x.positions], out[1].src)
            return out
        self.turns._staged = with_facts

    def _walk_back(self, group, scale):
        self.parts.sums = {}
        return super()._walk_back(group, scale)

    def _forward_group(self, group):
        self.parts.sums = {}
        return super()._forward_group(group)

    def _group_gradient(self, group):
        out, r = super()._group_gradient(group)
        square, (_, weights, _) = 0.0, self._rows_of(group)
        for g, ws in zip(group, weights):
            turns = np.array([p.turn for p in self.loader.side(g.file, g.side)])
            of = np.concatenate([[0], np.cumsum(np.diff(turns) != 0)]) if len(turns) else turns
            square += float(((np.asarray(ws) * (self.times[g][of] if self.times else 1.0)) ** 2).sum())
        sums = {n: to_host(-x / (r["scale"] or 1.0)).numpy() for n, x in self.parts.sums.items()}
        if not all(np.isfinite(x).all() for x in sums.values()):
            raise SystemExit("a part's gradient is not finite")
        self.read.append((sums, square, len(group)))
        return out, r


def read(args) -> None:
    device = torch.device(args.device)
    if os.environ.get("PAL_DISABLE_SDMA") == "1" and device.type == "cuda":
        let_copies_run()
    config = GamePassConfig(streams=args.streams, group_decisions=args.group_decisions, workers=args.workers, fp16=True, packed=True,
                            lam=args.lam, both_estimates=True, critic_estimates=args.critic, played_memories=args.share < 1, turn_rows=12000,
                            turn_share=args.share,
                            loss_scale={"scale": 64.0, "growth_interval": 200, "min_scale": 2 ** -8, "finite_run": 0, "overflows": 0,
                                        "growths": 0, "smallest": 64.0})
    run = Reading(args.net, game_records([Path(d) for d in args.games]), device, config)
    whole, turn_trunk._Layer.backward = turn_trunk._Layer.backward, backward_with(run.parts)
    try:
        result = run.run()
    finally:
        turn_trunk._Layer.backward = whole
    kept = {n: np.stack([sums[n] for sums, *_ in run.read]) for n in run.read[0][0]}
    np.savez(args.out, **kept, square=np.array([s for _, s, _ in run.read]), sides=np.array([k for *_, k in run.read]))
    # A query's gradients in its scores add up to 0 over what it reads.
    whole = max(float(np.abs(x[..., some].sum(-1)).max() / np.abs(x[..., some]).max()) for n, x in kept.items() if n.startswith("pairs")
                for some in (slice(0, pair_sums.FINE), slice(pair_sums.FINE, None)))
    print(f"the sums over all of a head's pairs are at most {whole:.1e} of the largest entry")
    print(json.dumps({k: result[k] for k in ("decisions", "replay", "draw", "loss_scale", "seconds", "peak_memory_mb")}))


# ---- what they tell ------------------------------------------------------------------------------------------------
def told(G: np.ndarray, square: np.ndarray, sides: np.ndarray, columns=slice(None), damping: float = 0.1, folds: int = 5):
    """(numbers, slope squared, its error) of a part: the slope at first order for a KL of 1, in Elo, by the part's own metric.
    G [groups, m, n]: the groups' gradients (sums over decisions), whose noise's covariance is `square` times the policy's Fisher
    matrix, taken as a product of two factors. A product of two groups is weighed by the metric of the folds that neither is in: its own
    groups' metric would hide what they share. Of a made-up signal of 20,000 it reads 13,000 to 22,000, by the part's shape: the
    damping leaves some out."""
    unit = torch.from_numpy(G).double() / torch.from_numpy(square).double().sqrt()[:, None, None]
    w = torch.from_numpy(sides).double() ** 2 / torch.from_numpy(square).double()
    of = torch.arange(len(G)) % folds
    made = [(torch.einsum("gij,gkj->ik", u, u), torch.einsum("gij,gik->jk", u, u), len(u)) for u in (unit[of == f] for f in range(folds))]
    products, weights = [], []
    for i in range(folds):
        for j in range(i, folds):
            left, right, n = (sum(x) for x in zip(*(m for f, m in enumerate(made) if f not in (i, j))))
            right = right[columns][:, columns]
            (a, U), (b, V) = torch.linalg.eigh(left / n), torch.linalg.eigh(right / n)
            a, b = (x.clamp_min(0) + damping * x.mean() for x in (a, b))
            size = (a[:, None] * b * n / left.trace()).sqrt()
            y, z = ((U.T @ unit[of == f][:, :, columns] @ V / size).flatten(1) for f in (i, j))      # sqrt(w) x the signal, and noise of about 1
            some = torch.ones(len(y), len(z), dtype=torch.bool).triu(1 if i == j else -len(y))
            products.append((y @ z.T)[some])
            weights.append(torch.outer(w[of == i], w[of == j])[some])
    C, W = torch.cat(products), torch.cat(weights)
    unit_of = 2 * ELO ** 2 / float(W.sum())
    return y.shape[1], unit_of * float((C * W.sqrt()).sum()), unit_of * float((C ** 2 * W).sum()) ** 0.5


def rings() -> np.ndarray:
    """[64, 19]: a class's 64 fine entries as the distances 0 to 16, more, and none."""
    out = np.zeros((64, 19))
    for i in range(49):
        dq, dr = i // 7 - 3, i % 7 - 3
        d = max(abs(dq), abs(dr), abs(dq + dr))
        out[i, d] = d <= 3                                              # the corners of the square are not in use
    for i in range(49, 62):
        out[i, i - 45] = 1
    out[62, 17] = out[63, 18] = 1
    return out


def tables() -> dict:
    """The tables that the pairs' entries make: [ENTRIES, numbers a head] each."""
    same, ring = np.tile(np.eye(64), (6, 1)), rings()
    fine = {"distance": same @ ring, "distance, by the rows' kinds": np.kron(np.eye(6), ring), "offset": same,
            "offset, by the rows' kinds": np.eye(pair_sums.FINE), "the rows' kinds": np.kron(np.eye(6), np.ones((64, 1)))}
    can = np.eye(pair_sums.PAIRS)[:, 1:21]
    able = {"what a unit can do": can, "a unit reads the hexes it can move to": can[:, :6],
            "a hex reads the units that can come": can[:, 6:12], "units read whom they can strike at": can[:, 12:]}
    return {**{n: np.vstack([t, np.zeros((pair_sums.PAIRS, t.shape[1]))]) for n, t in fine.items()},
            **{n: np.vstack([np.zeros((pair_sums.FINE, t.shape[1])), t]) for n, t in able.items()}}


def show(paths) -> None:
    files = [np.load(p) for p in paths]

    def of(name):
        return np.concatenate([z[name] for z in files]).astype(np.float64)
    data, layers = (of("square"), of("sides")), sum(n.startswith("pairs ") for n in files[0].files)
    print(f"{len(data[0])} groups, {int(data[1].sum())} game-sides, their weight {sum(data[1] ** 2 / data[0]):.0f}\n"
          "the square of the slope, Elo^2 a nat, by the part's own metric: a table a layer; one for all layers; by layer")
    pairs = [of(f"pairs {i}") for i in range(layers)]
    for name, table in tables().items():
        rows = [told(p @ table, *data) for p in pairs]
        n, s, e = told(sum(pairs) @ table, *data)
        print(f"  {name:38s} {sum(r[1] for r in rows):8.0f} ± {sum(r[2] ** 2 for r in rows) ** 0.5:5.0f} ({sum(r[0] for r in rows)} numbers); "
              f"{s:7.0f} ± {e:5.0f} ({n}); " + " ".join(f"{r[1]:.0f}" for r in rows) + f", each ± {rows[0][2]:.0f}")
    marks, names = of("marks"), (*pair_sums.HEX_MARKS, *pair_sums.UNIT_MARKS)
    for name, some in (("marks on hexes", slice(0, 8)), ("marks on units", slice(8, None)), ("both", slice(None)),
                       *((f"    {x}", slice(j, j + 1)) for j, x in enumerate(names))):
        n, s, e = told(marks, *data, columns=some)
        print(f"  {name:38s} {s:8.0f} ± {e:5.0f} ({n})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    a = sub.add_parser("read")
    a.add_argument("net", type=Path)
    a.add_argument("critic")
    a.add_argument("out", type=Path)
    a.add_argument("games", nargs="+")
    a.add_argument("--share", type=float, default=0.7, help="of the turns' work (tools/turn_draw.py); 1: every turn, and no played memories")
    a.add_argument("--lam", type=float, default=0.9)
    a.add_argument("--streams", type=int, default=32)
    a.add_argument("--group-decisions", type=int, default=8192)
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--device", default="cuda")
    b = sub.add_parser("show")
    b.add_argument("out", nargs="+")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    t0 = time.time()
    read(args) if args.what == "read" else show(args.out)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
