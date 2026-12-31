"""Whose decisions the natural step's metric is taken over: those of the past selves the network played against, as in the pass,
or its own in games that the gradient has nothing from (README.md, "Whose decisions the step is measured on").

    <ROCm python> own_states.py run CHECKPOINT CRITIC.npz OUT GAMES_SELF GAMES_PAST [--parts 4] [--part K ...] [--copies-in-queue]
    python own_states.py read OUT

The folders hold a round's games, which CHECKPOINT played and the critic's file weighs. They are dealt into PARTS, and part K
goes through the loop's pass by itself. There the step is solved twice from the same gradient: with the products over the past
selves' decisions first, then own ones (`others`), and over the network's own decisions in part K + 2 (`fresh`). Both are
brought to one KL on game-sides of part K + 3, which neither the gradient nor a product has seen: OUT/part_K.pt holds the
part's gradient, both steps at that length and what they read, also as they were after FEWER products; OUT/solved_K.pt the
directions that each solution was made of, with their products. `read`: each step's slope by the gradients of the other parts, in
Elo a root nat of the network's own decisions in new games.
"""
from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tools")]

from tools import pg_game_pass  # noqa: E402  (the repository's, found by the path above)
from tools.pg_game_pass import GamePass, GamePassConfig, game_records  # noqa: E402
from tools.pg_positions import record_facts  # noqa: E402
from tools.turn_data import copies_in_queue_option, hold_the_mode  # noqa: E402
from wesnoth_ai.fisher_solve import _coefficients, _dot, solve  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402

ELO = 800 / np.log(10)                  # of the result (-1..1), for one player's step
APART, AT_ONCE = 64, 16                 # game-sides that read a step's length, and how many of them stand on the card together
KL = 0.05
FEWER = (2, 4, 7)


class Solved:
    """`solve`, which keeps the directions it took and their products."""

    def __init__(self):
        self.d, self.w = [], []

    def __call__(self, b, precondition, product, products):
        def kept(d):
            self.d.append(d.clone())
            self.w.append(product(d))
            return self.w[-1]
        self.b = b
        return solve(b, precondition, kept, products)

    def after(self, count: int) -> torch.Tensor:
        """The solution by the first `count` products, at the length at which they tell a KL of KL."""
        d, w = self.d[:count], self.w[:count]
        c = _coefficients(torch.tensor([[_dot(x, y) for y in w] for x in d], dtype=torch.float64), [_dot(x, self.b) for x in d])
        x = torch.zeros_like(self.b)
        for y, one in zip(c, d):
            x.add_(one, alpha=y)
        return x.mul_((2 * KL / _dot(x, self.b)) ** 0.5)


class BothWays(GamePass):
    """The pass that solves for the policy's step twice from its gradient. `fresh`, `new`: game-sides of other games, by their
    numbers of decisions, for the second solution's products and for the reading of both steps' length."""
    fresh: Dict[GameSide, int] = {}
    new: Dict[GameSide, int] = {}
    apart, fewer = APART, FEWER

    def _natural(self, total):
        others, made, self.solved = self.others, {}, {}
        for name, first in (("others", others), ("fresh", self.fresh)):
            self.others = first                                     # whom the pass's solver draws on before its own
            pg_game_pass.solve = self.solved[name] = Solved()
            made[name] = super()._natural(total)
        pg_game_pass.solve = solve
        self.others = {**others, **self.fresh, **self.new}
        drawn = random.Random(0)
        read: Dict[str, Dict] = {name: {} for name in made}
        for where, of, count in (("new", self.new, self.apart), ("learned", self.lengths, self.apart // 2), ("others", others, AT_ONCE)):
            sides = sorted(g for g, k in of.items() if k > 0)
            sides = drawn.sample(sides, min(count, len(sides)))
            readers = [self._curvature(sides[i:i + AT_ONCE]) for i in range(0, len(sides), AT_ONCE)]
            decisions = [r.decisions for r in readers]

            def kl(x) -> List[float]:
                return [r.kl(x) for r in readers]
            def to_kl(x) -> Dict:
                """What times x has the KL, and what x itself has."""
                scale, asked = 1.0, None
                for _ in range(3):
                    got = kl(scale * x)
                    mean = float(np.average(got, weights=decisions))
                    scale, asked = scale * (KL / mean) ** 0.5, mean if asked is None else asked
                return {"scale": scale, "asked": asked, "parts": got}
            for name, (step, _) in made.items() if readers else ():
                x = readers[0].flat.vector(step)
                if where == "new":
                    read[name].update(to_kl(x), decisions=decisions, fewer={})
                    for count in self.fewer:
                        x = self.solved[name].after(count)
                        got = to_kl(x)
                        read[name]["fewer"][count] = {"step": {n: d.clone() for n, d in readers[0].flat.tensors(x.mul_(got["scale"])).items()},
                                                      "asked": got["asked"]}
                else:
                    read[name][where] = float(np.average(kl(read[name]["scale"] * x), weights=decisions))
        self.others = others
        self.both = {name: {"step": {n: d * read[name]["scale"] for n, d in step.items()}, "natural": natural, **read[name]}
                     for name, (step, natural) in made.items()}
        return made["fresh"]


def run(a) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    hold_the_mode(a)
    if a.copies_in_queue:
        let_copies_run()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.mkdir(parents=True, exist_ok=True)
    itself, past = (game_records([d]) for d in (a.games_self, a.games_past))

    def part(of: Dict[str, Path], k: int) -> Dict[str, Path]:
        return {name: of[name] for name in sorted(of)[k % a.parts::a.parts]}
    for k in a.part if a.part is not None else range(a.parts):
        config = GamePassConfig(workers=a.workers, fp16=device.type == "cuda", packed=True if device.type == "cuda" else None, lam=0.0,
                                both_estimates=True, opponent_edge=True, critic_estimates=str(a.critic), played_memories=True,
                                value_loss=False, rows_under=a.rows_under, natural_kl=KL, natural_products=a.products,
                                natural_games=a.natural_games)
        p = BothWays(a.checkpoint, {**part(itself, k), **part(past, k)}, device, config)
        p.apart, p.fewer = a.apart, [n for n in FEWER if n < a.products]
        for ahead in (2, 3):
            more = part(itself, k + ahead)
            p.loader.paths.update(more)
            sides = {GameSide(g, s): int(f["decisions"]) for g, of in record_facts(more).items() for s, f in of.items()}
            p.fresh, p.new = (sides, p.new) if ahead == 2 else (p.fresh, sides)
        got = p.run()
        torch.save({"total": got["total"], "both": p.both, "decisions": got["decisions"], "game_sides": got["game_sides"]}, a.out / f"part_{k}.tmp")
        (a.out / f"part_{k}.tmp").replace(a.out / f"part_{k}.pt")
        torch.save({name: {"d": torch.stack(s.d), "w": torch.stack(s.w), "b": s.b} for name, s in p.solved.items()}, a.out / f"solved_{k}.pt")
        for name, b in p.both.items():
            print(f"part {k}, {name}: a KL of {b['asked']:.4f} on own decisions in new games where {KL} was asked; at the length that has {KL} there, "
                  f"{b['learned']:.4f} in the games it learned from and {b.get('others', float('nan')):.4f} on the past selves' decisions; "
                  f"{({x: y for x, y in b['natural'].items() if not isinstance(y, list)})}", flush=True)
        del p


def read(a) -> None:
    parts = [torch.load(p, map_location="cpu", weights_only=True) for p in sorted(a.out.glob("part_*.pt"))]
    ratios = []
    for k, part in enumerate(parts):
        slopes = {}
        steps = {name: b["step"] for name, b in part["both"].items()}
        steps |= {f"{name} after {count}": f["step"] for name, b in part["both"].items() for count, f in b["fewer"].items()}
        for name, step in steps.items():
            by = [sum(float(torch.sum(d.double() * other["total"][n].double())) for n, d in step.items())
                  for i, other in enumerate(parts) if i != k]
            slopes[name] = np.array(by) * ELO / KL ** 0.5
        ratios.append(slopes["fresh"].mean() / slopes["others"].mean())
        print(f"part {k}: " + "; ".join(f"{name} {s.mean():+.0f} ({', '.join(f'{x:+.0f}' for x in s)})" for name, s in slopes.items())
              + f"; fresh over others {ratios[-1]:.3f}")
    print(f"fresh over others {np.mean(ratios):.3f} ± {np.std(ratios, ddof=1) / len(ratios) ** 0.5:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    of = ap.add_subparsers(dest="what", required=True)
    one = of.add_parser("run")
    for name in ("checkpoint", "critic", "out", "games_self", "games_past"):
        one.add_argument(name, type=Path)
    one.add_argument("--parts", type=int, default=4)
    one.add_argument("--part", type=int, nargs="+", default=None)
    one.add_argument("--workers", type=int, default=10)
    one.add_argument("--rows-under", type=float, default=0.0008)
    one.add_argument("--products", type=int, default=10)
    one.add_argument("--natural-games", type=int, default=8)
    one.add_argument("--apart", type=int, default=APART)
    copies_in_queue_option(one)
    of.add_parser("read").add_argument("out", type=Path)
    a = ap.parse_args()
    run(a) if a.what == "run" else read(a)


if __name__ == "__main__":
    main()
