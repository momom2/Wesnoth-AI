"""How well each weight of self-play's lesson points where the results say, over a
whole network (README.md).

    read_weights.py OUT --net pi.pt --adam adam.pt --run <simple_loop> --rounds 1033 1040 [--read-only]

Per round and per weight the sum over its self-play games of w_t grad log pi(a_t),
the memory's gradient uncut: each game-side is walked forward once for the memories
its turns read, then back, one forward a turn and one backward a weight. The sums
stand in OUT/round_NNNN.pt, so that a stopped reading goes on; OUT/result.json has
what they say of each other.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.pg_game_pass import GamePass, GamePassConfig  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.turn_walk import turns_of  # noqa: E402
from wesnoth_ai.host_copy import to_device, to_host  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.pg_loss import action_log_probs, both_sides_estimates, lambda_weights  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402

# name: (lambda, whether the estimates are the mean of both sides')
WEIGHTS = {"1": (1.0, False), "0.99": (0.99, False), "0.97 both": (0.97, True), "0.95 both": (0.95, True)}
TODAY, TRUTH = "0.99", "1"


class Reading(GamePass):
    """Every side of a round's games, whoever of the loop's networks played it."""

    def _sides(self, facts):
        return {GameSide(g, side): f for g, of in facts.items() for side, f in of.items()}, 0

    def weights_of(self, group, rows):
        """[weight][game-side]: the weight of each decision."""
        out = []
        for lam, both in WEIGHTS.values():
            of = []
            for side, mine in zip(group, rows):
                v = [p.v for p in mine]
                if both:
                    other = self.loader.side(side.file, 3 - side.side)
                    v = both_sides_estimates([(p.index, p.v) for p in mine], [(p.index, p.v) for p in other])
                of.append(lambda_weights(v, self.z[side], lam))
            out.append(of)
        return out

    def forward_turns(self, turns, memory, closing):
        staged, index, batch, _, *_ = self.turns._staged(turns, [0.0] * len(turns), closing=closing)
        with self.model.autocast_with_copy(self.device.type, self.autocast, self.autocast is not None):
            out, written = self.model.forward_turns(self.encoder.embed_staged(staged), index,
                                                    MemoryBatch(padded=memory, counts=[self.config.slots] * len(turns)))
        return action_log_probs(out.float32(), batch), written

    def add_group(self, group, sums, scale):
        """The group's gradient under each weight added to `sums` [weight][parameter]; whether they were finite, and
        the squared differences of the log probabilities from the logged ones."""
        rows = [self.loader.side(g.file, g.side) for g in group]
        sides = [turns_of(r, [0.0] * len(r)) for r in rows]
        w = [[np.split(np.asarray(of, dtype=np.float32), np.cumsum([len(t.positions) for t in s])[:-1])
              for of, s in zip(weight, sides)] for weight in self.weights_of(group, rows)]
        first = self.model.initial_memory(self.config.slots).to(self.device)[None]
        memory, read, steps = first.detach().expand(len(sides), -1, -1), [], []
        with torch.no_grad():
            for t in range(max(len(s) for s in sides)):
                read.append(memory)
                live = [i for i, s in enumerate(sides) if t < len(s)]
                for part in self.turns._parts(sides, live, t):
                    steps.append((t, part))
                    if any(t + 1 < len(sides[i]) for i in part):
                        at = to_device(torch.tensor(part), self.device, pin=False)
                        _, wrote = self.forward_turns([sides[i][t] for i in part], memory.index_select(0, at), True)
                        memory = memory.index_copy(0, at, wrote.float())
        owed = torch.zeros(len(WEIGHTS), *memory.shape, device=self.device)
        params = [p for _, p in self.named]
        mine, off, n = [[torch.zeros_like(p, dtype=torch.float32) for p in params] for _ in WEIGHTS], 0.0, 0
        for t, part in reversed(steps):
            turns = [sides[i][t] for i in part]
            closing = any(t + 1 < len(sides[i]) for i in part)
            at = to_device(torch.tensor(part), self.device, pin=False)
            held = (read[t].index_select(0, at).detach().requires_grad_() if t
                    else self.model.initial_memory(self.config.slots).to(self.device)[None].expand(len(part), -1, -1))
            logp, wrote = self.forward_turns(turns, held, closing)
            logged = to_device(torch.tensor([p.logp for x in turns for p in x.positions]), self.device, pin=False)
            off += float(((logp.detach() - logged) ** 2).sum())
            n += len(logp)
            for k, weight in enumerate(w):
                of = to_device(torch.from_numpy(np.concatenate([weight[i][t] for i in part])), self.device, pin=False)
                ends, begins = [(of * logp).sum() * scale], [None]
                if closing:
                    ends.append(wrote.float())
                    begins.append(owed[k].index_select(0, at))
                got = torch.autograd.grad(ends, [*params, *([held] if t else [])], begins, retain_graph=k + 1 < len(w),
                                          allow_unused=True)
                if t:
                    owed[k].index_copy_(0, at, got[-1])
                for total, g in zip(mine[k], got):
                    if g is not None:
                        total += g.float()
        finite = bool(torch.stack([torch.isfinite(g).all() for of in mine for g in of]).all())
        if finite:
            for of, total in zip(mine, sums):
                for g, s in zip(of, total):
                    s += g / scale
        return finite, off, n


def read_round(args, k, network, device, out):
    folder = args.run / f"round_{k:04d}" / "games_self"
    records = {p.name.split(".")[0]: p for p in sorted(folder.glob("game_*.game.jsonl.gz"))[:args.games]}
    config = GamePassConfig(streams=args.sides, group_decisions=args.group_decisions, workers=args.workers,
                            fp16=device.type == "cuda", recompute=False, packed=True)
    p = Reading(None, records, device, config, network=network)
    sums = [[torch.zeros_like(x, dtype=torch.float32) for _, x in p.named] for _ in WEIGHTS]
    begun, scale, off, n = time.time(), 2.0 ** 12 if device.type == "cuda" else 1.0, 0.0, 0
    for j, group in enumerate(p.groups):
        following = p.groups[min(j + 1, len(p.groups) - 1)]
        p.loader.prefetch({g.file for g in group} | {g.file for g in following})
        while True:
            finite, far, m = p.add_group(group, sums, scale)
            if finite:
                break
            scale /= 2
        off, n = off + far, n + m
        p.loader.keep_only({g.file for g in following})
    p.loader.close()
    told = {"round": k, "decisions": n, "game_sides": len(p.sides), "seconds": round(time.time() - begun, 1),
            "scale": scale, "half_mean_square_off": off / (2 * n)}
    tmp = out / f"round_{k:04d}.pt.tmp"
    torch.save({"told": told, "names": [x for x, _ in p.named],
                "sums": {name: torch.cat([to_host(s).flatten() for s in of]) for name, of in zip(WEIGHTS, sums)},
                "sizes": [x.numel() for _, x in p.named]}, tmp)
    tmp.replace(out / f"round_{k:04d}.pt")
    print(told, flush=True)


def verdict(out, rounds, adam):
    """The products between rounds, in the optimizer's own metric: 1 / sqrt(its second average)."""
    held = {k: torch.load(out / f"round_{k:04d}.pt", weights_only=True) for k in rounds}
    names, sizes = held[rounds[0]]["names"], held[rounds[0]]["sizes"]
    state = torch.load(adam, map_location="cpu", weights_only=True)
    second = {n: state["optimizer"]["state"][i]["exp_avg_sq"] for i, n in enumerate(state["names"])}
    parts, metric = [], []
    for n, size in zip(names, sizes):
        known = n in second and second[n].numel() == size
        metric.append(1.0 / second[n].flatten().double().sqrt().clamp_min(1e-12) if known else torch.zeros(size).double())
        parts.append(known)
    metric = torch.cat(metric)
    g = {w: torch.stack([held[k]["sums"][w].double() / held[k]["told"]["game_sides"] for k in rounds]) for w in WEIGHTS}
    R = len(rounds)
    gram = {(a, b): ((g[a] * metric) @ g[b].T).numpy() for a in (TRUTH, TODAY) for b in WEIGHTS}
    own = {b: ((g[b] ** 2) @ metric).numpy() for b in WEIGHTS}

    def pace(keep, b):
        """Signal along the unbiased lesson over the size of a round's own, `b`'s (up to one factor all share)."""
        cross = gram[(TRUTH, b)][np.ix_(keep, keep)]
        return (cross.sum() - np.trace(cross)) / (len(keep) * (len(keep) - 1)) / np.sqrt(own[b][keep].mean())
    everything = np.arange(R)
    result = {"rounds": rounds, "left_out": [n for n, known in zip(names, parts) if not known],
              "told": [held[k]["told"] for k in rounds], "weights": {}}
    for b in WEIGHTS:
        cross = gram[(TRUTH, b)]
        cos = cross / np.sqrt(np.outer(own[TRUTH], own[b]))
        of = cos[~np.eye(R, dtype=bool)]
        jack = np.array([pace(np.delete(everything, r), b) / pace(np.delete(everything, r), TODAY) for r in range(R)])
        result["weights"][b] = {
            "cosine_with_other_rounds_unbiased": [float(of.mean()), float(of.std(ddof=1) / np.sqrt(len(of)))],
            "pace_against_today": [float(pace(everything, b) / pace(everything, TODAY)),
                                   float(np.sqrt((R - 1) / R * ((jack - jack.mean()) ** 2).sum()))],
            "mean_square": float(own[b].mean()),
            "square_against_today": [float((own[b] / own[TODAY]).mean()),
                                     float((own[b] / own[TODAY]).std(ddof=1) / np.sqrt(R))]}
        print(f"{b:10s}", result["weights"][b], flush=True)
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--adam", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--rounds", type=int, nargs=2, required=True)
    ap.add_argument("--games", type=int, default=102)
    ap.add_argument("--sides", type=int, default=8)
    ap.add_argument("--group-decisions", type=int, default=2600)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--read-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rounds, device = list(range(args.rounds[0], args.rounds[1] + 1)), torch.device(args.device)
    todo = [k for k in rounds if not (args.out / f"round_{k:04d}.pt").exists()]
    if todo and not args.read_only:
        network = network_of(torch.load(args.net, map_location="cpu", weights_only=True), device)
        for k in todo:
            read_round(args, k, network, device, args.out)
    verdict(args.out, [k for k in rounds if (args.out / f"round_{k:04d}.pt").exists()], args.adam)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
