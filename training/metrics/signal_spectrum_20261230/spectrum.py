"""Where the lesson's signal lies in the spectrum of the natural step's metric. For each group of rounds, the metric is told by the
other groups' rounds; each gradient is written in its eigenvectors, and the coordinates are put into bands by the curvature that the
metric gives them. In each band: the products of different rounds' gradients (signal) and of a gradient with itself (noise), in the
damped metric the step uses. Processor.

    spectrum.py OUT.npz NAME=BANK:FIRST-LAST …        (from 0.74.0 on)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from wesnoth_ai.natural_step import DAMPING, SMALL, blocks_of, matrix_of
from wesnoth_ai.param_groups import OWN_LOSS, group_of

torch.set_num_threads(3)
out, *groups = sys.argv[1:]
EDGES = 4.0 ** np.arange(-9, 6)                 # of the curvature over its mean over the whole policy


def noise_of(p):
    d = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
    return d["decisions"] * d["weight"]["mean_square"] / d["game_sides"] ** 2


rounds, label = [], []
for g in groups:
    name, of = g.split("=")
    bank, span = of.rsplit(":", 1)
    lo, hi = map(int, span.split("-"))
    for n in range(lo, hi + 1):
        rounds.append(Path(f"C:/Users/momom2/wesnoth_runs/{bank}/grad_{n:04d}.pt"))
        label.append(name)
label = np.array(label)
t0 = time.time()
grads = []
for p in rounds:
    t = torch.load(p, map_location="cpu", weights_only=True)["total"]
    k = noise_of(p) ** 0.5
    grads.append({n: x.float() / k for n, x in t.items() if group_of(n) not in OWN_LOSS})
shapes = {n: tuple(t.shape) for n, t in grads[0].items()}
blocks = blocks_of(shapes)
size = sum(int(np.prod(s)) for s in shapes.values())
print(f"{len(rounds)} rounds of {sorted(set(label))}, {size / 1e6:.1f} M weights, {len(blocks)} blocks, loaded in {time.time() - t0:.0f} s", flush=True)
res = {"label": label, "edges": EDGES, "blocks": np.array([b[0] for b in blocks]), "rounds": np.array([str(p) for p in rounds])}
for name in sorted(set(label)):
    read = np.flatnonzero(label == name)
    told = np.flatnonzero(label != name) if len(set(label)) > 1 else read
    mean = np.mean([sum(float(x.double().square().sum()) for x in grads[i].values()) for i in told]) / size
    gram = np.zeros((len(blocks), len(EDGES) + 1, len(read), len(read)))
    count, load = np.zeros((len(blocks), len(EDGES) + 1)), np.zeros((len(blocks), len(EDGES) + 1))
    for at, b in enumerate(blocks):
        ms = [matrix_of(b, grads[i]) for i in told]
        X = [matrix_of(b, grads[i]) for i in read]
        if min(ms[0].shape) < SMALL:
            f = (sum(m.double().square() for m in ms) / len(ms)).numpy().reshape(-1)
            damped = f + DAMPING ** 2 * (f.mean() + mean)
            C = np.stack([x.double().numpy().reshape(-1) for x in X])
        else:
            L = sum((m @ m.T).double() for m in ms).numpy() / len(ms)
            R = sum((m.T @ m).double() for m in ms).numpy() / len(ms)
            trace = max(float(np.trace(L)), 1e-12 * mean * L.shape[0] * R.shape[0])
            d = DAMPING * (1 + mean * L.shape[0] * R.shape[0] / trace) ** 0.5
            (left, U), (right, V) = np.linalg.eigh(L), np.linalg.eigh(R)
            left, right = np.maximum(left, 0), np.maximum(right, 0)
            f = (left[:, None] * right / trace).reshape(-1)
            damped = ((left + d * trace / len(left))[:, None] * (right + d * trace / len(right)) / trace).reshape(-1)
            U, V = torch.from_numpy(U).float(), torch.from_numpy(V).float()
            C = np.stack([(U.T @ x @ V).double().numpy().reshape(-1) for x in X])
        band = np.digitize(f / mean, EDGES)
        C /= damped ** 0.5
        for k in np.unique(band):
            c = C[:, band == k]
            gram[at, k] = c @ c.T
            count[at, k] = c.shape[1]
            load[at, k] = float((f / damped)[band == k].sum())
    res |= {f"{name}_gram": gram, f"{name}_count": count, f"{name}_load": load}
    print(f"{name}: {len(read)} rounds read, metric of {len(told)}, {time.time() - t0:.0f} s", flush=True)
np.savez(out, **res)
