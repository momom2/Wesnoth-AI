"""A network one long step from round 1,040's, along the mean gradient of rounds 624 to 1,040 through the preconditioner.

    python one_step.py PRODUCTS.npz OUT_FOLDER SCALE [SCALE ...]

PRODUCTS: compare.py's, of the same windows. SCALE 1 is a step along one window's mean gradient as long as effect.py's; the
mean of all windows has the same signal and far less noise, so it bears a longer one. Prints each network's KL from round
1,040's and what the step gains to first order, against round 1,040's network.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import ELO  # noqa: E402
from effect import Policy  # noqa: E402
from windows import EVERY, LR, Sides, Windows, pairs, small, steps  # noqa: E402

KIND = ("kron", 1.0, 0.1)

if __name__ == "__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(3)
    t0, z, out = time.time(), np.load(sys.argv[1]), Path(sys.argv[2])
    names, total = [str(k) for k in z["kinds"]], z["D"].sum(1)
    w = Windows(int(z["marks"][0]), int(z["marks"][-1]))
    i, k = pairs(w.count)
    x = (total[:, i, k] + total[:, k, i]) / 2
    size = EVERY * LR * x[names.index(repr(("diag", 0.5)))].std() / x[names.index(repr(KIND))].std()
    gain = ELO * size * x[names.index(repr(KIND))].mean()
    step = {}
    for block in w.blocks:
        G = w.gradients(block)
        sides = None if small(G) else Sides(G)
        step.update(w.tensors(block, size * steps(KIND, G.mean(0, keepdim=True), w.squares(block), sides)[0]))
    policy = Policy()
    out.mkdir(parents=True, exist_ok=True)
    told = []
    for scale in map(float, sys.argv[3:]):
        kl = policy.kl({n: scale * t for n, t in step.items()})
        ck = dict(policy.ck)
        for part in ("model", "encoder"):
            state = dict(ck[part + "_state"])
            for n, t in step.items():
                if n.startswith(part + "."):
                    name = n[len(part) + 1:]
                    state[name] = state[name] + scale * t.to(state[name].dtype)
            ck[part + "_state"] = state
        torch.save(ck, out / f"natural_{scale:g}.pt")
        told.append(dict(scale=scale, kl=float(kl.mean()), median=float(np.median(kl)), first_order_elo=float(scale * gain)))
        print(f"scale {scale:g}: KL {kl.mean():.4f} a decision (median {np.median(kl):.4f}); to first order {scale * gain:+.0f} Elo; {time.time() - t0:.0f} s", flush=True)
    (out / "steps.json").write_text(json.dumps(told, indent=1) + "\n", encoding="utf-8")
