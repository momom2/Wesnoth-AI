"""The turns' attention kernels with the rows' distance in memory varied, and with the blocks of one head or of all heads
next to one another: milliseconds a layer on two real batches of the self-play test.

    <ROCm python> layout.py TREE OUT.json"""
import json
import sys
import time
tree, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, tree)
import numpy as np  # noqa: E402 - of the tree named
import torch  # noqa: E402 - of the tree named
from wesnoth_ai import hip_turns as ht  # noqa: E402 - of the tree named
from wesnoth_ai.hip_distance import fixed_problem  # noqa: E402 - of the tree named
from wesnoth_ai.host_copy import to_device  # noqa: E402 - of the tree named
from wesnoth_ai.turn_attention import TurnLives  # noqa: E402 - of the tree named
D, LAYERS, ROUNDS = torch.device("cuda", 0), 8, 5
source, launch, turned = ht.scalar_source, ht.launch, [False]         # turned: the grids are (blocks, heads), as they were at first


def turned_source():
    t = source()
    for a, b in (("blockIdx.x", "blockIdx.@"), ("blockIdx.y", "blockIdx.x"), ("blockIdx.@", "blockIdx.y"), ("gridDim.y", "gridDim.x")):
        t = t.replace(a, b)
    return t


ht.launch = lambda hip, fn, grid, *rest: launch(hip, fn, (grid[1], grid[0], grid[2]) if turned[0] else grid, *rest)
kernels = {}
for distance in (False, True):
    kernels[False, distance] = ht.TurnForward(D, distance), ht.TurnBackward(D, distance)
ht.scalar_source = turned_source
for distance in (False, True):
    kernels[True, distance] = ht.TurnForward(D, distance), ht.TurnBackward(D, distance)
z = np.load("C:/Users/momom2/wesnoth_runs/surveys_20261228/lives.npz")
wait, done = torch.cuda.synchronize, []


def laid(rows, heads, d, pad, together, fill=None):
    """q, k and v (or their gradients) of `rows` rows, each row `pad` numbers further from the last than it needs."""
    width, parts = heads * d, 3 if together else 1
    base = [torch.empty(rows, parts * width + pad, dtype=torch.float16, device=D) for _ in range(1 if together else 3)]
    views = [b[:, i * width:(i + 1) * width].view(rows, heads, d) for b in base for i in range(parts)]
    for v, f in zip(views, fill or ()):
        v.copy_(f)
    return views


for heads, d, distance, pads in ((12, 32, False, ((False, 0), (False, 128), (False, 640), (True, 0), (True, 384), (True, 896))),
                                 (16, 64, True, ((False, 0), (False, 64), (False, 128), (True, 0), (True, 64), (True, 128)))):
    problems = []
    for i in (10, 60):
        life, cu = z[f"life{i}"], z[f"cu{i}"].tolist()
        problems.append((TurnLives(to_device(torch.from_numpy(np.ascontiguousarray(life)), D), life, cu),
                         fixed_problem(np.diff(cu).tolist(), heads, d, D, i)))
    kept = {}
    for together, pad in pads:
        for first in (False, True):
            turned[0], (fwd, bwd) = not first, kernels[not first, distance]
            f, b = np.zeros((ROUNDS, 2)), np.zeros((ROUNDS, 2))
            for p, (lives, (qkv, g, places, table, _, _)) in enumerate(problems):
                rows, tables = lives.cu_host[-1], ht.tables_of(lives, d)
                where, tab = (places, table.detach()) if distance else (None, None)
                q, k, v = laid(rows, heads, d, pad, together, [t.detach() for t in qkv])
                grads = laid(rows, heads, d, pad, together)
                o, up, _ = laid(rows, heads, d, pad, False)
                up.copy_(g.detach().view(up.shape))
                lse = torch.empty(heads, rows, device=D)
                delta = torch.empty_like(lse)
                forward = lambda: fwd.launch(q, k, v, o, tables.forward, where, tab, lse=lse)
                backward = lambda: bwd.launch(q, k, v, o, up, lse, delta, *grads, tables, lives.codes, ht.every_row(rows, D), where, tab)
                for r in range(-1, ROUNDS):
                    for at, call in ((f, forward), (b, backward)):
                        wait()
                        t = time.perf_counter()
                        for _ in range(LAYERS):
                            call()
                        wait()
                        if r >= 0:
                            at[r, p] = 1e3 * (time.perf_counter() - t) / LAYERS
                got = [t.float().cpu() for t in (o, *grads)]
                kept.setdefault(p, got)
                same = all(torch.equal(x, y) for x, y in zip(got, kept[p]))
            bytes_apart = 2 * ((3 if together else 1) * heads * d + pad)
            line = {"heads": heads, "d": d, "term": distance, "q, k and v": "together" if together else "apart", "bytes between rows": bytes_apart,
                    "in 256s": bytes_apart / 256, "side by side": "all heads" if first else "one head",
                    "forward_ms": round(float(np.median(f, 0).mean()), 3), "backward_ms": round(float(np.median(b, 0).mean()), 3), "same bits": same}
            print(json.dumps(line), flush=True)
            done.append(line)
with open(out, "w", encoding="utf-8") as f:
    json.dump(done, f, indent=1)
