"""Does a step sharpen the law? The entropy of a network's law at round 1,040's positions (effect.py's), and its distance.

    python spread.py NET.pt [NET.pt ...]

Beside them, round 1,040's own law at temperatures under 1: a law as sharp as a step's, with nothing learned.
"""
import sys
from pathlib import Path

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from effect import Policy, _factors, kl_of  # noqa: E402


class Zeros:
    """A law's factors with every logarithm at 0: the KL from a law to it is minus that law's entropy."""

    def __init__(self, law):
        for name in ("actor", "type", "target", "weapon"):
            setattr(self, name, torch.zeros_like(getattr(law, name)))
        self.weapon_ok = law.weapon_ok


def entropy(law, batch) -> torch.Tensor:
    return -kl_of(law, Zeros(law), batch)


if __name__ == "__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(3)
    policy = Policy()
    own = torch.cat([entropy(law, batch) for _, law, batch in policy.before.values()]).numpy()
    print(f"round 1,040: entropy {own.mean():.4f} nats a decision, {len(own)} positions", flush=True)
    base = {n: p.clone() for n, p in policy.weights.items()}
    for path in sys.argv[1:]:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        new = {**{"model." + n: t for n, t in ck["model_state"].items()}, **{"encoder." + n: t for n, t in ck["encoder_state"].items()}}
        with torch.no_grad():
            for n, p in policy.weights.items():
                p.copy_(new[n])
            H, K = [], []
            for at, (memory, law, batch) in policy.before.items():
                now = _factors(policy._forward(at, memory), batch)
                H.append(entropy(now, batch))
                K.append(kl_of(law, now, batch))
            for n, p in policy.weights.items():
                p.copy_(base[n])
        H, K = torch.cat(H).numpy(), torch.cat(K).numpy()
        d = H - own
        print(f"{Path(path).stem}: entropy {H.mean():.4f} ({d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}), KL {K.mean():.4f}", flush=True)
