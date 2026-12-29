"""What a round's own step is worth, by the gradients of the other rounds, for the lessons there have been.

    python step_slopes.py CACHE.npz [FIRST_ROUND_WITH_THE_CRITIC=11]                                (processor)

g_j . step_k, over the root of the step's KL, is what step k gains a root nat at first order by round j's games (Elo). A step is
read by every round but its own: the running test's rounds 22 to 32, the natural line's 33 to 40 and this line's, each by its
noise. Rounds taken before the step and after it are told apart: a step takes twice its price off the slope along itself.
The error of a slope is the readers' noise, which the steps of one group share in part; `spread` is what the steps themselves
say. The lessons are told apart twice: whose step it is, and whose gradients read it.
"""
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
sys.path[:0] = [str(TREE / "training/metrics/natural_step_20261229"), str(TREE), str(TREE / "tools")]
from recycle import Blocks  # noqa: E402

from tools.pg_adam_step import noise_of  # noqa: E402

RUNS = Path("C:/Users/momom2/wesnoth_runs")
ELO = 347.0
BANKS = (("test", "grad_bank_20261229"), ("natural", "grad_bank_natural_20261229"), ("line", "grad_bank_small_main"))


def rounds_of(first_new: int):
    """(whose lesson, name, path) of every round whose gradient is kept, in the order they were played."""
    for line, bank in BANKS:
        for p in sorted((RUNS / bank).glob("grad_*.pt")):
            yield ("new" if line == "line" and int(p.stem[5:]) >= first_new else "old"), f"{line} {int(p.stem[5:])}", p


def read(cache: Path, rounds: list) -> dict:
    """The products of every gradient with every step, those that the cache has left as they are."""
    names = [n for _, n, _ in rounds]
    T, kl, noise = np.full((len(names),) * 2, np.nan), np.full(len(names), np.nan), np.array([noise_of(p) for _, _, p in rounds])
    old = dict(np.load(cache)) if cache.exists() else None
    if old is not None:
        at = [names.index(str(n)) for n in old["names"]]
        T[np.ix_(at, at)], kl[at] = old["T"], old["kl"]
    if np.isnan(T).all(0).any() or np.isnan(kl).any():
        past = Blocks(RUNS / "natural_step_20261229/fisher_all32.pt")
        G, S = {}, {}
        for i, (_, name, p) in enumerate(rounds):
            kept = torch.load(p, map_location="cpu", weights_only=True)
            G[i] = past.of(kept["total"])
            if "step" in kept and "span" not in kept["natural"]:
                S[i], kl[i] = past.of(kept["step"]), kept["natural"]["read"]
            elif name.startswith("natural"):                # its steps were made by the step tool: the networks tell them
                k = int(name.split()[1])
                a = RUNS / "small_natural/round_0032/pi.pt" if k == 33 else p.with_name(f"pi_{k - 1:04d}.pt")
                S[i], kl[i] = network(p.with_name(f"pi_{k:04d}.pt"), past) - network(a, past), 0.0
            else:
                kl[i] = 0.0
        for i in G:
            for k in S:
                T[i, k] = ELO * float(torch.dot(G[i].double(), S[k].double()))
        bare = [k for k in S if kl[k] == 0]
        if bare:                                            # their KL by the metric, set by the steps whose KL was read
            told = [k for k in S if kl[k] > 0]
            one = np.mean([square(past, S[k]) / kl[k] for k in told])
            for k in bare:
                kl[k] = square(past, S[k]) / one
        np.savez(cache, names=np.array(names), T=T, kl=kl)
    return {"names": names, "lesson": [w for w, _, _ in rounds], "T": T, "kl": kl, "noise": noise}


def network(path: Path, past: Blocks) -> torch.Tensor:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    named = {f"{part}.{n}": x for part in ("encoder", "model") for n, x in ck[part + "_state"].items()}
    return past.of({n: named[n] for x in past.blocks for n in x["names"]})


def square(past: Blocks, d: torch.Tensor) -> float:
    """d'Fd by the step tool's own Fisher matrix of the evidence, to a factor."""
    return sum(float(((x["U"].T @ m @ x["V"] if "U" in x else m).double() ** 2 * x["F"].double()).sum())
               for x, m in zip(past.blocks, past.matrices(d)))


def main() -> None:
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(3)
    t0, cache, first_new = time.time(), Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 11
    z = read(cache, list(rounds_of(first_new)))
    T, w, lesson, names = z["T"], 1 / z["noise"], np.array(z["lesson"]), z["names"]
    steps = [k for k in range(len(names)) if np.isfinite(T[:, k]).any() and z["kl"][k] > 0]
    print(f"{len(names)} rounds, {len(steps)} steps; {time.time() - t0:.0f} s")
    order = np.arange(len(names))
    for whose in ("old", "new"):
        for readers in ("old", "new", "all"):
            for when in ("before", "after", "both"):
                rows = []
                for k in steps:
                    if lesson[k] != whose:
                        continue
                    by = (order != k) & ((lesson == readers) | (readers == "all")) & {"before": order < k, "after": order > k, "both": True}[when]
                    if by.any():
                        s = T[by, k] / z["kl"][k] ** 0.5
                        rows.append(((s * w[by]).sum() / w[by].sum(), 2 * ELO ** 2 / w[by].sum()))
                if len(rows) > 1:
                    m, v = np.array(rows).T
                    mean = (m / v).sum() / (1 / v).sum()
                    print(f"  steps of the {whose} lesson by the {readers} one's gradients {when:6s}: {mean:+5.1f} ± {(1 / v).sum() ** -0.5:.1f} "
                          f"Elo a root nat ({len(rows)} steps, spread {m.std(ddof=1) / len(m) ** 0.5:.1f})")


if __name__ == "__main__":
    main()
