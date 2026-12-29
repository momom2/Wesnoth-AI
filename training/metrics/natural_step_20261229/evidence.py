"""What the gradients of rounds long past still tell the network that the self-play test has now.

    python evidence.py read OUT.npz          (and `show OUT.npz` prints it again)
    python evidence.py step BASE.pt OUT_FOLDER NAME KL [KL ...]

The evidence is the sum of rounds' gradients over their noise: the bank's (the self-play test's rounds 22 to 32) and PARTS, read
from what Adam moved between kept networks (windows.py): the old small loop's rounds in four (another lesson, other networks,
128 games a round), and the self-play test's first 16. `read` leaves each round of the bank out
in turn: the natural metric and the bank's own evidence come from the others, and the round's gradient reads the direction of
each part and of their sums. Printed: a, the Elo at first order over the root of the KL; the best step along a direction
gains a^2 / 4c where a nat costs c. `step` writes networks from BASE along the parts' sum with the weights of PARTS; the KL
goes by STRETCH, and kl_card.py reads what each one's really is.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]
from windows import EVERY, LR, RUN, Windows  # noqa: E402
from wesnoth_ai.natural_step import DAMPING, SMALL, blocks_of, matrix_of  # noqa: E402

BANK, OWN, ELO = Path("C:/Users/momom2/wesnoth_runs/grad_bank_20261229"), ("value_head", "belief_head"), 347.0
TEST = Path("C:/Users/momom2/wesnoth_runs/small_turns")
OLD_NOISE = 0.185           # a round of the old loop: decisions x mean w^2 / sides^2 at lambda 0.99 over the own estimate
OLD, NEW = (RUN, EVERY, LR, 1040, OLD_NOISE), (TEST, 8, 1.41e-5, 32, 0.0206)
PARTS = [(OLD, 16, 320, 0.5), (OLD, 320, 608, 0.5), (OLD, 624, 832, 1.0), (OLD, 832, 1040, 1.0), (NEW, 0, 16, 1.0)]
WEIGHTS = [part[-1] for part in PARTS]                          # near a / size of each part's reading
STRETCH = 586.0             # how much further the sum's direction moves the policy than the product has it: the card read a KL of
                            # 0.111 on 19,212 decisions of round 32 where 211, the step tool's first reading, asked for 0.04


def noise_of(path: Path) -> float:
    r = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return r["decisions"] * r["weight"]["mean_square"] / r["game_sides"] ** 2


def solve(sums, g, floor):
    """wesnoth_ai/natural_step.py's F^-1 g."""
    if len(sums) == 1:
        return g / (sums[0] + DAMPING ** 2 * sums[0].mean() + floor)
    (left, U), (right, V) = (torch.linalg.eigh(s) for s in sums)
    left, right = (x.clamp_min(0) + DAMPING * x.clamp_min(0).mean() for x in (left, right))
    F = left[:, None] * right / max(float(sums[0].diagonal().sum()), 1e-300) + floor
    return U @ (U.T @ g @ V / F) @ V.T


class Evidence:
    def __init__(self, more=()):
        self.paths = sorted(BANK.glob("grad_*.pt")) + [Path(p) for p in more]
        self.grads = [{n: t for n, t in torch.load(p, map_location="cpu", weights_only=True)["total"].items() if not any(o in n for o in OWN)}
                      for p in self.paths]
        self.noises = [noise_of(p) for p in self.paths]
        self.shapes = {x: tuple(t.shape) for x, t in self.grads[0].items()}
        self.floor = DAMPING ** 2 * float(np.mean([sum(float((t.double() ** 2).sum()) for t in g.values()) / z for g, z in zip(self.grads, self.noises)])
                                          ) / sum(t.numel() for t in self.grads[0].values())
        self.olds = [Windows(first, last, run, every, lr, state) for (run, every, lr, state, _), first, last, _ in PARTS]
        self.blocks_in = [{b[0]: b for b in o.blocks} for o in self.olds]

    def of(self, block):
        """A block's gradients in the bank, the metric's sums of each, and the evidence of the old loop's parts."""
        G = [matrix_of(block, g) for g in self.grads]
        W = [g / z ** 0.5 for g, z in zip(G, self.noises)]
        sums = [[w ** 2] if min(G[0].shape) < SMALL else [w @ w.T, w.T @ w] for w in W]
        past = []
        for old, blocks, ((_, every, _, _, noise), *_) in zip(self.olds, self.blocks_in, PARTS):
            theirs = blocks.get(block[0])
            same = theirs is not None and len(theirs) == len(block)
            past.append((old.gradients(theirs).double().sum(0) * every / noise).reshape(G[0].shape) if same else torch.zeros_like(G[0]))
        return G, sums, past


def read(out: str) -> None:
    t0, e, m = time.time(), Evidence(), len(PARTS) + 1
    n = len(e.paths)
    reads, norms = np.zeros((n, m)), np.zeros((n, m, m))
    for block in blocks_of(e.shapes):
        G, sums, past = e.of(block)
        whole, told = [sum(s[i] for s in sums) for i in range(len(sums[0]))], sum(g / z for g, z in zip(G, e.noises))
        for k in range(n):
            x = [told - G[k] / e.noises[k], *past]
            d = [solve([(a - s) / (n - 1) for a, s in zip(whole, sums[k])], y, e.floor) for y in x]
            reads[k] += [float((y * G[k]).sum()) for y in d]
            norms[k] += [[float((p * q).sum()) for q in d] for p in x]
    np.savez(out, reads=reads, norms=norms)
    show(out)
    print(f"{time.time() - t0:.0f} s")


def show(out: str) -> None:
    z = np.load(out)
    reads, norms, n = z["reads"], z["norms"], len(z["reads"])

    def line(name, w):
        w = np.array(w, float)
        x = ELO * (reads @ w) / np.sqrt(STRETCH / 2 * np.einsum("i,kij,j->k", w, norms, w))
        print(f"{name}: a = {x.mean():+.0f} ± {x.std(ddof=1) / n ** 0.5:.0f} Elo a root nat; by round " + " ".join(f"{v:+.0f}" for v in x))
    line(f"the bank's other {n - 1} rounds", [1, 0, 0, 0, 0, 0])
    for i, ((run, *_), first, last, _) in enumerate(PARTS):
        line(f"{run.name}, rounds {first} to {last}", [0] + [float(i == j) for j in range(len(PARTS))])
    line("the test's own, bank and first 16", [1, 0, 0, 0, 0, 1])
    line("the old loop's 624 to 1,040", [0, 0, 0, 1, 1, 0])
    line("the bank and those", [1, 0, 0, 1, 1, 0])
    line("all, each the same", [1, 1, 1, 1, 1, 1])
    line("all, by PARTS' weights", [1, *WEIGHTS])
    q = norms.mean(0)
    s = np.sqrt(np.diag(q))
    print("the directions' sizes", np.round(s / s[0], 2), "and overlaps\n", np.round(q / s[:, None] / s, 3))
    # What the parts' mean gradients share, in the metric: products of independent parts, each over its rounds and their noise.
    weight = np.array([(n - 1) / NEW[-1]] + [(last - first) / noise for (*_, noise), first, last, _ in PARTS])
    signal = q / weight[:, None] / weight
    signal[0] = signal[:, 0] = reads.mean(0) / weight
    new, old = (signal[0, 0] + signal[0, 5]) / 2, signal[3, 4]
    both = float(np.mean([signal[0, 3], signal[0, 4], signal[5, 3], signal[5, 4]]))
    print(f"the test's lesson and the old one's (rounds 624 to 1,040): a cosine of {both / (new * old) ** 0.5:.2f} between their mean gradients")


def step(base: Path, out: Path, name: str, kls) -> None:
    t0, e, d_of, square = time.time(), Evidence(), {}, 0.0
    for block in blocks_of(e.shapes):
        G, sums, past = e.of(block)
        told = sum(g / z for g, z in zip(G, e.noises)) + sum(w * p for w, p in zip(WEIGHTS, past))
        d = solve([sum(s[i] for s in sums) / len(sums) for i in range(len(sums[0]))], told, e.floor)
        square += float((told * d).sum())
        if len(block) == 2:
            d_of[block[1]], d = d[:, -1].float(), d[:, :-1]
        d_of[block[0]] = d.reshape(e.shapes[block[0]]).float()
    ck = torch.load(base, map_location="cpu", weights_only=True)
    out.mkdir(parents=True, exist_ok=True)
    record = {"base": str(base), "rounds": [int(p.stem[5:]) for p in e.paths], "parts": [[run.name, *part] for (run, *_), *part in PARTS], "networks": {}}
    for kl in kls:
        rate, new = (2 * kl / (STRETCH * square)) ** 0.5, dict(ck)
        for part in ("model", "encoder"):
            new[part + "_state"] = {n: t + rate * d_of[f"{part}.{n}"].to(t.dtype) if f"{part}.{n}" in d_of else t for n, t in ck[part + "_state"].items()}
        path = out / f"{name}_{round(1e4 * kl):05d}.pt"
        torch.save(new, path)
        record["networks"][path.name] = {"kl": kl, "norm": rate * float(sum((t.double() ** 2).sum() for t in d_of.values())) ** 0.5}
        print(path.name, record["networks"][path.name], f"{time.time() - t0:.0f} s", flush=True)
    (out / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(3)
    if sys.argv[1] in ("read", "show"):
        (read if sys.argv[1] == "read" else show)(sys.argv[2])
    else:
        step(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], [float(x) for x in sys.argv[5:]])
