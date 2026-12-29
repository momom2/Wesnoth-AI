"""Two networks that differ from round 1,040's by nothing but noise of the natural step's kind: what does a nat of it cost?

    python noise_step.py PRODUCTS.npz OUT_FOLDER KL

The gradients of the old loop's windows of rounds 624 to 1,040 are added with alternating signs, so that what they share
cancels and their noise stays, and go through the preconditioner of one_step.py. The step is scaled to KL a decision; the
networks are round 1,040's plus and minus it, so that whatever a first order is left cancels between the two.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from effect import Policy  # noqa: E402
from one_step import KIND  # noqa: E402
from windows import Sides, Windows, small, steps  # noqa: E402

if __name__ == "__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(3)
    t0, z, out, asked = time.time(), np.load(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
    w = Windows(int(z["marks"][0]), int(z["marks"][-1]))
    signs = torch.tensor([1.0, -1.0] * (w.count // 2))[:, None, None]
    assert len(signs) == w.count, "an even number of windows, for the shared part to cancel"
    step = {}
    for block in w.blocks:
        G = w.gradients(block)
        sides = None if small(G) else Sides(G)
        step.update(w.tensors(block, steps(KIND, (signs * G).mean(0, keepdim=True), w, block, sides)[0]))
    policy = Policy()
    scale = 1e-3 / max(float(t.abs().max()) for t in step.values())
    for _ in range(4):                                  # the KL goes with the square of the length, nearly
        kl = policy.kl({n: scale * t for n, t in step.items()})
        print(f"scale {scale:.4g}: KL {kl.mean():.4g} a decision (median {np.median(kl):.4g}); {time.time() - t0:.0f} s", flush=True)
        if abs(kl.mean() / asked - 1) < 0.03:
            break
        scale *= (asked / kl.mean()) ** 0.5
    out.mkdir(parents=True, exist_ok=True)
    told = {"asked": asked, "scale": float(scale)}
    for sign, name in ((1, "plus"), (-1, "minus")):
        kl = policy.kl({n: sign * scale * t for n, t in step.items()})
        ck = dict(policy.ck)
        for part in ("model", "encoder"):
            state = dict(ck[part + "_state"])
            for n, t in step.items():
                if n.startswith(part + "."):
                    m = n[len(part) + 1:]
                    state[m] = state[m] + sign * scale * t.to(state[m].dtype)
            ck[part + "_state"] = state
        torch.save(ck, out / f"noise_{name}.pt")
        told[name] = {"kl": float(kl.mean()), "median": float(np.median(kl))}
        print(f"{name}: KL {kl.mean():.4f} (median {np.median(kl):.4f}); {time.time() - t0:.0f} s", flush=True)
    (out / "noise.json").write_text(json.dumps(told, indent=1) + "\n", encoding="utf-8")
