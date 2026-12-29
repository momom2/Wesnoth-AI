"""What the running self-play test's networks moved by, along the gradients of the rounds after them.

    python after.py [LAST]

347 <theta_b - theta_a, g_k> Elo for its kept networks a and b and the gradients g_k of rounds k > b (those up to LAST).
Where the level is a slope less a bend, the reading is the step's first-order gain less twice what its length cost.
"""
import json
import sys
from pathlib import Path

import torch

RUNS = Path("C:/Users/momom2/wesnoth_runs")
OWN = ("value_head", "belief_head")
KLS = {(16, 24): 0.0061, (8, 16): 0.0061, (0, 8): 0.0061, (8, 24): 0.0314, (0, 24): 0.0576}   # by the card, 7, 15, 23 rounds


def weights_of(k: int):
    ck = torch.load(RUNS / f"small_turns/round_{k:04d}/pi.pt", map_location="cpu", weights_only=True)
    return {**{"model." + n: t for n, t in ck["model_state"].items()}, **{"encoder." + n: t for n, t in ck["encoder_state"].items()}}


def noise_of(k: int) -> float:
    r = json.loads((RUNS / f"small_turns/round_{k:04d}/grad.json").read_text(encoding="utf-8"))
    return r["decisions"] * r["weight"]["mean_square"] / r["game_sides"] ** 2


if __name__ == "__main__":
    torch.set_num_threads(2)
    last, grads = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 6, {}
    for p in sorted((RUNS / "grad_bank_20261229").glob("grad_*.pt")):
        if int(p.stem[5:]) <= last:
            total = torch.load(p, map_location="cpu", weights_only=True)["total"]
            grads[int(p.stem[5:])] = {n: t.double() for n, t in total.items() if not any(o in n for o in OWN)}
    nets = {k: weights_of(k) for k in (0, 8, 16, 24)}
    for (a, b), kl in KLS.items():
        d = {n: (nets[b][n] - nets[a][n]).double() for n in grads[min(grads)]}
        row = {k: 347 * sum(float((d[n] * g[n]).sum()) for n in g) for k, g in grads.items() if k > b}
        x = torch.tensor(list(row.values()), dtype=torch.float64)
        own = 347 * (2 * kl * sum(noise_of(k) for k in row) / len(row)) ** 0.5
        print(f"{a}->{b}: " + " ".join(f"{k}:{v:+.1f}" for k, v in row.items()) + f"; mean {float(x.mean()):+.2f} ± "
              f"{float(x.std() / len(x) ** 0.5):.2f} by their scatter, {own / len(x) ** 0.5:.2f} by the gradients' noise")
