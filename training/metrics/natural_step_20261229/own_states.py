"""Whose decisions the natural step's metric is taken over: the network's own, or first those of the past selves it played
against, as the pass had it until 2026-12-31 (README.md, "Whose decisions the step is measured on").

    <ROCm python> own_states.py run CHECKPOINT CRITIC.npz OUT FOLDER [FOLDER ...] [--parts 4] [--part K ...] [--copies-in-queue]
    python own_states.py read OUT

The FOLDERs hold a round's games, which CHECKPOINT played and the critic's file weighs. They are dealt into PARTS, and each goes
through the loop's pass by itself. There the step is solved twice from the same gradient, with the products over the past
selves' decisions first and over the network's own alone. Each solution is then brought to one KL on APART of the network's own
game-sides that no product used: OUT/part_K.pt holds the part's gradient, both steps at that length and what they read.
`read`: each step's slope by the gradient of the other parts, in Elo a root nat of the network's own decisions.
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

from tools.pg_game_pass import GamePass, GamePassConfig, game_records  # noqa: E402  (the repository's, found by the path above)
from tools.turn_data import copies_in_queue_option, hold_the_mode  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run  # noqa: E402

ELO = 800 / np.log(10)                  # of the result (-1..1), for one player's step
APART, AT_ONCE = 96, 16                 # game-sides that read a step's length, and how many of them stand on the card together
KL = 0.05


class BothWays(GamePass):
    """The pass that solves for the policy's step twice from its gradient."""
    apart = APART

    def _natural(self, total):
        others, made = self.others, {}
        for name, first in (("others", others), ("own", {})):
            self.others = first                                     # whom the pass's solver draws on before its own
            made[name] = super()._natural(total)
        self.others = others
        drawn = random.Random(self.checkpoint_sha256)               # the order in which that solver drew them
        own = sorted(g for g, k in self.lengths.items() if k > 0)
        drawn.shuffle(own)
        reading = {"own": own[-self.apart:], "others": random.Random(0).sample(sorted(others), min(len(others), AT_ONCE))}
        read: Dict[str, Dict] = {name: {} for name in made}
        for where, sides in reading.items():
            readers = [self._curvature(sides[i:i + AT_ONCE]) for i in range(0, len(sides), AT_ONCE)]
            if not readers:
                continue
            decisions = [r.decisions for r in readers]

            def kl(x) -> List[float]:
                return [r.kl(x) for r in readers]
            for name, (step, _) in made.items():
                x = readers[0].flat.vector(step)
                if where == "own":
                    read[name]["asked"] = float(np.average(kl(x), weights=decisions))
                    scale = (KL / read[name]["asked"]) ** 0.5
                    for _ in range(2):
                        got = kl(scale * x)
                        scale, last = scale * (KL / np.average(got, weights=decisions)) ** 0.5, got
                    read[name].update(scale=float(scale), parts=last, decisions=decisions)
                else:
                    read[name]["others"] = float(np.average(kl(read[name]["scale"] * x), weights=decisions))
        self.both = {name: {"step": {n: d * read[name]["scale"] for n, d in step.items()}, "natural": natural, **read[name]}
                     for name, (step, natural) in made.items()}
        return made["own"]


def run(a) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    hold_the_mode(a)
    if a.copies_in_queue:
        let_copies_run()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.mkdir(parents=True, exist_ok=True)
    folders = [game_records([d]) for d in a.folders]
    for k in a.part if a.part is not None else range(a.parts):
        records = {name: of[name] for of in folders for name in sorted(of)[k::a.parts]}
        config = GamePassConfig(workers=a.workers, fp16=device.type == "cuda", packed=True if device.type == "cuda" else None, lam=0.0,
                                both_estimates=True, opponent_edge=True, critic_estimates=str(a.critic), played_memories=True,
                                value_loss=False, rows_under=a.rows_under, natural_kl=KL, natural_products=a.products,
                                natural_games=a.natural_games)
        p = BothWays(a.checkpoint, records, device, config)
        p.apart = a.apart
        got = p.run()
        torch.save({"total": got["total"], "both": p.both, "decisions": got["decisions"], "game_sides": got["game_sides"]}, a.out / f"part_{k}.tmp")
        (a.out / f"part_{k}.tmp").replace(a.out / f"part_{k}.pt")
        for name, b in p.both.items():
            print(f"part {k}, {name}: a KL of {b['asked']:.4f} on its own decisions where {KL} was asked, {b['others']:.4f} on the others' at the "
                  f"length that has {KL}; {({x: y for x, y in b['natural'].items() if not isinstance(y, list)})}", flush=True)
        del p


def read(a) -> None:
    parts = [torch.load(p, map_location="cpu", weights_only=True) for p in sorted(a.out.glob("part_*.pt"))]
    ratios = []
    for k, part in enumerate(parts):
        slopes = {}
        for name, b in part["both"].items():
            by = [sum(float(torch.sum(d.double() * other["total"][n].double())) for n, d in b["step"].items())
                  for i, other in enumerate(parts) if i != k]
            slopes[name] = np.array(by) * ELO / KL ** 0.5
        ratios.append(slopes["own"].mean() / slopes["others"].mean())
        print(f"part {k}: " + "; ".join(f"{name} {s.mean():+.0f} ({', '.join(f'{x:+.0f}' for x in s)})" for name, s in slopes.items())
              + f"; own over others {ratios[-1]:.3f}")
    print(f"own over others {np.mean(ratios):.3f} ± {np.std(ratios, ddof=1) / len(ratios) ** 0.5:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    of = ap.add_subparsers(dest="what", required=True)
    one = of.add_parser("run")
    one.add_argument("checkpoint", type=Path)
    one.add_argument("critic", type=Path)
    one.add_argument("out", type=Path)
    one.add_argument("folders", type=Path, nargs="+")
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
