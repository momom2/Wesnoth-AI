"""How strongly, and how consistently, each way of teaching the win estimate would push the shared layers, beside
the push of copying the moves: per stored game-side, the gradient of each loss in the trunk and the encoder of a
kept copy of the network, on the CPU. Three losses: the played action's cross-entropy, as taught; the win
estimate's cross-entropy on the game's result, not cut off; the same on the odds the player logged, (1+v)/2.
Nothing is trained.

    python grad_probe.py --net <pi.pt> --out grads.npz --sides N --max-decisions M --until ISO
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import argparse
import ctypes
import datetime
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from value_probe import OneSide, GamePassConfig, PGMemoryRouter, Step, action_log_probs, network_of, stage_step
from wesnoth_ai.pg_loss import value_cross_entropy
from wesnoth_ai.memory import MemoryBatch

LOSSES = ("moves", "result", "odds")


def side_loss(p, g, rows, which, bf16):
    router = PGMemoryRouter(p.model, p.device, {})
    z = torch.tensor([p.z[g]])
    total = torch.zeros(())

    def step(pos, padded, counts):
        staged = p.encoder.stage_raws([pos.raw], device=p.device)
        batch = stage_step([pos], staged, p.model, p.device)
        sink = []
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            streams = p.encoder.embed_staged(staged)
            with p.model.keeping_head_inputs(sink):
                out = p.model.forward_embedded(streams, memory=MemoryBatch(padded=padded, counts=counts), packed=True)
        out = out.float32()
        if which == "moves":
            loss = -action_log_probs(out, batch).sum()
        else:
            logits = out.value_logits.float()
            if which == "result":
                loss = value_cross_entropy(logits, z).sum()
            else:
                up = (1.0 + float(np.clip(pos.v, -1, 1))) / 2.0
                loss = (
                    up * value_cross_entropy(logits, torch.ones(1))
                    + (1 - up) * value_cross_entropy(logits, -torch.ones(1))
                ).sum()
        return loss, out.memory_padded

    for t, pos in enumerate(rows):
        steps = [Step(slot=0, game_side=g, offset=t, k=p.config.slots, starts=t == 0)]
        mems = router.batch(steps)
        loss, mem = checkpoint(step, pos, mems.padded, mems.counts, use_reentrant=False)
        total = total + loss
        router.wrote(steps, mem, [pos.shadow])
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sides", type=int, default=12)
    ap.add_argument("--skip", type=int, default=320)
    ap.add_argument("--min-decisions", type=int, default=60)
    ap.add_argument("--max-decisions", type=int, default=160)
    ap.add_argument("--until", default="")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--truncate", type=int, default=0)
    a = ap.parse_args()
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    torch.set_num_threads(4)
    say = lambda *x: print(datetime.datetime.now().strftime("%H:%M:%S"), *x, flush=True)
    chosen = json.loads((Path(__file__).resolve().parent / "games.json").read_text())
    chosen = chosen[: len(chosen) - a.skip]
    ck = torch.load(a.net, map_location="cpu", weights_only=True)
    encoder, model = network_of(ck, torch.device("cpu"))
    del ck
    cfg = GamePassConfig(
        streams=1, group_decisions=10**9, slots=64, workers=0, packed=True, recompute=False, verify=False
    )
    p = OneSide(
        (encoder, model),
        {g: Path(f) for g, f, _ in chosen},
        {g: s for g, _, s in chosen},
        torch.device("cpu"),
        cfg,
        "grads",
    )
    p.model.recompute_layers_from = None
    named = [(n, q) for n, q in p.named]
    shared = [(n, q) for n, q in named if n.startswith("encoder.") or n.startswith("model.encoder.")]
    say(
        len(named),
        "tensors,",
        len(shared),
        "of the encoder and the trunk,",
        sum(q.numel() for _, q in shared),
        "weights",
    )
    order = [grp[0] for grp in p.groups if a.min_decisions <= p.lengths[grp[0]] <= a.max_decisions][: a.sides]
    G, M = {k: [] for k in LOSSES}, []
    gen = torch.Generator().manual_seed(0)
    # Every 40th weight of the shared layers, drawn once: dot products between game-sides are read on these.
    pick = [torch.randint(0, q.numel(), (max(1, q.numel() // 40),), generator=gen) for _, q in shared]
    norms = {k: [] for k in LOSSES}
    for i, g in enumerate(order):
        if a.until and datetime.datetime.now() >= datetime.datetime.strptime(a.until, "%Y-%m-%dT%H:%M"):
            say("the time is up")
            break
        rows = p.loader.side(g.file, g.side)[: a.truncate or None]
        t0 = time.perf_counter()
        for k in LOSSES:
            for _, q in named:
                q.grad = None
            loss = side_loss(p, g, rows, k, not a.fp32)
            loss.backward()
            sq = sum(float((q.grad.double() ** 2).sum()) for _, q in shared if q.grad is not None)
            norms[k].append(sq**0.5 / len(rows))
            G[k].append(
                torch.cat(
                    [
                        (q.grad if q.grad is not None else torch.zeros_like(q)).reshape(-1)[ix]
                        for (_, q), ix in zip(shared, pick)
                    ]
                ).numpy()
                / len(rows)
            )
        M.append((len(rows), p.z[g], float(np.mean([r.v for r in rows]))))
        say(
            f"{i + 1} of {len(order)}: {len(rows)} decisions, result {p.z[g]:+.0f}, {time.perf_counter() - t0:.0f} s; the shared layers' gradient a decision:",
            ", ".join(f"{k} {norms[k][-1]:.4f}" for k in LOSSES),
        )
        np.savez(
            a.out,
            meta=np.array(M),
            **{k: np.stack(G[k]) for k in LOSSES},
            **{f"norm_{k}": np.array(norms[k]) for k in LOSSES},
        )
        p.loader.keep_only(())
    return 0


if __name__ == "__main__":
    sys.exit(main())
