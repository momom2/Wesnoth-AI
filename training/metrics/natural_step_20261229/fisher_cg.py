"""The natural step by the policy's own curvature, where wesnoth_ai/natural_step.py has a product of two covariances a matrix.

    python fisher_cg.py prep EVIDENCE.pt [ROUND ...] [--all] [--more GRAD.pt ...]      (processor, half a minute each)
    python fisher_cg.py solve NET.pt EVIDENCE.pt GAMES_DIR OUT [--fit 24 --held 16 --steps 8 --kl 0.0015 --device cuda]
    python fisher_cg.py read OUT [BANK]                           (processor)
    python fisher_cg.py rounds OUT EVIDENCE.pt                    (processor)
    python fisher_cg.py make OUT NET.pt PRODUCTS KL [KL ...]      (processor)

For a direction v the policy's Fisher matrix gives F v = the gradient, at NET + v, of the KL from NET's whole laws to the moved
network's, to first order in v. So one pass over whole laws (wesnoth_ai/law_loss.py) multiplies by F, the memory's part
included. `solve` looks for x with F x = b, b the evidence of past rounds (`prep`: evidence.py's sum without the bank's
rounds), by steps of preconditioned conjugate gradients: each new direction is the step tool's own solution for what is left of
b. The first is the step that the tool takes today. The games of `--fit` give the products that the solution is made from; the
KL of each solution is read by the products over the `--held` games.

`read`: what the bank's gradients (rounds 22 to 32, none of them in b) say of each solution: a, the Elo at first order over the
root of its KL, as in evidence.py, and its difference from the first.

With ROUND, `prep` writes beside EVIDENCE.pt a file for each of these rounds of the bank: b is that round's own gradient and
the tool's metric comes from the other rounds, as when the loop takes a step. `solve` takes several such files, a comma between
them, each into a folder of OUT. `rounds` reads their solutions by the past evidence in EVIDENCE.pt.

`--all`: b has the bank's rounds too, and `--more`'s, rounds after the bank's; both also tell the tool's metric. `make` writes
networks into OUT, NET moved along the solution of the first PRODUCTS products as far as the held-out games' products say
makes each KL; kl_card.py reads what it really is.
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
sys.path[:0] = [str(HERE), str(TREE), str(TREE / "tools")]
from tools.pg_game_pass import GamePass, GamePassConfig, game_records  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.turn_walk import TurnWalk, _Forwarded, turns_of  # noqa: E402
from wesnoth_ai import law_loss  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run, to_device, to_host  # noqa: E402
from wesnoth_ai.law_loss import Law, choices_of, law_kl, stage_choices  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.natural_step import matrix_of  # noqa: E402
from wesnoth_ai.param_groups import named_model_parameters  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402
from wesnoth_ai.turn_form import layout_of, turn_index  # noqa: E402

ELO = 347.0


# ---- the evidence and the step tool's metric -------------------------------

def prep(out: str, of_round: int = 0, everything: bool = False, more=()) -> None:
    from evidence import DAMPING, SMALL, WEIGHTS, Evidence, blocks_of
    t0, e, blocks = time.time(), Evidence(more), []
    own = [int(p.stem[5:]) for p in e.paths].index(of_round) if of_round else None
    rest = [i for i in range(len(e.paths)) if i != own]
    if of_round:
        out = str(Path(out).with_name(f"{Path(out).stem}_{of_round:04d}.pt"))
    for block in blocks_of(e.shapes):
        G, sums, past = e.of(block)
        mean = [sum(sums[j][i] for j in rest) / len(rest) for i in range(len(sums[0]))]
        b = sum(w * p for w, p in zip(WEIGHTS, past)) if own is None else G[own] / e.noises[own]
        if everything:
            b = b + sum(g / z for g, z in zip(G, e.noises))
        if min(past[0].shape) < SMALL:
            axes = {"F": (mean[0] + DAMPING ** 2 * mean[0].mean() + e.floor).float()}
        else:
            (left, U), (right, V) = (torch.linalg.eigh(s) for s in mean)
            left, right = (x.clamp_min(0) + DAMPING * x.clamp_min(0).mean() for x in (left, right))
            axes = {"U": U.float(), "V": V.float(),
                    "F": (left[:, None] * right / max(float(mean[0].diagonal().sum()), 1e-300) + e.floor).float()}
        blocks.append({"names": list(block), "shape": e.shapes[block[0]], "b": b.float(), **axes})
    torch.save({"blocks": blocks, "bank": [str(p) for p in e.paths]}, out)
    print(out, len(blocks), "blocks,", sum(x["b"].numel() for x in blocks), "parameters,", f"{time.time() - t0:.0f} s")


# ---- a pass over whole laws ------------------------------------------------

def exact_laws(out, choices, batch):
    """law_loss.laws_of in float32: float16 would round the laws by more than a small step moves them."""
    q = law_loss._factors(out, batch)
    rows = np.cumsum([0] + [len(c.row_actor) for c in choices])
    per_row = to_host(batch.row_ok.sum(dim=1)).numpy()
    counts = {"actor": [int(c.actor_ok.sum()) for c in choices], "type": [int(c.type_ok.sum()) for c in choices],
              "target": [int(per_row[lo:hi].sum()) for lo, hi in zip(rows[:-1], rows[1:])],
              "weapon": [int(c.hit_weapons.sum()) for c in choices]}
    flat = {"actor": q.actor[batch.actor_ok], "type": q.type[batch.type_ok], "target": q.target[batch.row_ok],
            "weapon": q.weapon[q.weapon_ok]}
    flat = {k: np.split(to_host(t.detach()).numpy().copy(), np.cumsum(counts[k])[:-1]) for k, t in flat.items()}
    value = to_host(F.log_softmax(out.value_logits.float(), dim=-1).detach()).numpy().copy()
    return [Law(**{k: flat[k][i] for k in flat}, value=value[i]) for i in range(len(choices))]


class PolicyWalk(TurnWalk):
    """The walk whose loss is the KL from the policy's whole laws alone."""

    def _step(self, staged, index, batch, laws, memory, w, z, logged):
        held = MemoryBatch(padded=memory, counts=[self.slots] * memory.shape[0])
        with self.model.autocast_with_copy(self.device.type, self.autocast, self.autocast is not None):
            out, written = self.model.forward_turns(self.encoder.embed_staged(staged), index, held)
        kl = law_kl(out.float32(), laws)
        none = torch.zeros(len(kl), dtype=torch.float64, device=self.device)
        return _Forwarded(kl.sum(), none, none, none, written, torch.stack([kl.detach().sum(), kl.new_zeros(())]).double())

    @torch.no_grad()
    def laws(self, positions):
        """Per game-side the network's own laws at its decisions."""
        sides = [turns_of(p, [0.0] * len(p)) for p in positions]
        memory = self.model.initial_memory(self.slots).to(self.device)[None].expand(len(sides), -1, -1)
        got = [[] for _ in sides]
        for t in range(max(len(s) for s in sides)):
            for part in self._parts(sides, [i for i, s in enumerate(sides) if t < len(s)], t):
                turns = [sides[i][t] for i in part]
                layout = layout_of([x.rows for x in turns], self.slots, closing=any(t + 1 < len(sides[i]) for i in part))
                choices = [choices_of(p.masks) for x in turns for p in x.positions]
                at = to_device(torch.tensor(part), self.device, pin=False)
                staged = self.encoder.stage_raws([r for x in turns for r in x.rows.raws], device=self.device)
                held = MemoryBatch(padded=memory.index_select(0, at), counts=[self.slots] * len(part))
                with self.model.autocast_with_copy(self.device.type, self.autocast, self.autocast is not None):
                    out, written = self.model.forward_turns(self.encoder.embed_staged(staged), turn_index(layout, self.device), held)
                if written is not None:
                    memory = memory.index_copy(0, at, written)
                read = iter(exact_laws(out.float32(), choices, stage_choices(choices, layout.A_max, layout.H_max, self.device)))
                for i, x in zip(part, turns):
                    got[i] += [next(read) for _ in x.positions]
        return got


class LawPass(GamePass):
    """The pass over both sides of some games, taught the laws that the network had when `read_laws` was called."""

    def __init__(self, network, records, device, config):
        super().__init__(None, records, device, config, network=network)
        self.turns = PolicyWalk(self.encoder, self.model, device, autocast=self.autocast, slots=config.slots,
                                recompute=self.recompute, value_loss=False, rows=config.turn_rows)
        self.loader.keep_only = lambda games: None            # every product reads the same games
        self.held = {}

    def _sides(self, facts):
        return {GameSide(g, side): f for g, of in facts.items() for side, f in of.items()}, 0

    def _weights(self, side, rows):
        return [1.0] * len(rows)

    def _laws(self, group):
        return [self.held[g] for g in group]

    def read_laws(self) -> None:
        self.loader.prefetch({g.file for group in self.groups for g in group})
        for group in self.groups:
            self.held.update(zip(group, self.turns.laws([self.loader.side(g.file, g.side) for g in group])))

    @torch.no_grad()
    def glance(self) -> float:
        """The KL a decision over the last group alone, by a forward."""
        group, self.turns.recompute = self.groups[-1], False
        rows = [self.loader.side(g.file, g.side) for g in group]
        loss, r = self.turns.forward(rows, [[0.0] * len(x) for x in rows], [0.0] * len(rows), self._laws(group))
        self.turns.recompute = self.recompute
        return float(loss) / r["decisions"]

    def gradient(self):
        """(the KL a decision, its gradient by name, the decisions)."""
        total, kl, n = {}, 0.0, 0
        for _, _, grad, r, _ in self.group_gradients():
            for name, g in grad.items():
                total[name] = total[name] - g if name in total else -g
            kl += r["loss"]
            n += r["decisions"]
        return kl / n, {name: g / n for name, g in total.items()}, n


# ---- the solution ----------------------------------------------------------

def dot(a, b) -> float:
    return float(sum((x.double() * y.double().to(x.device)).sum() for x, y in zip(a, b)))


def solve(args) -> None:
    device, t0 = torch.device(args.device), time.time()
    cuda = device.type == "cuda"
    if cuda and os.environ.get("PAL_DISABLE_SDMA") == "1":
        let_copies_run()
    network = network_of(torch.load(args.net, map_location="cpu", weights_only=True), device)
    encoder, model = network
    if cuda:
        from wesnoth_ai.hip_trunk import trunk_kernels         # built before a recomputed step asks for them
        trunk_kernels(device, model.d_model, encoder_hidden(model))
    records = game_records([Path(args.games)])
    names = list(records)
    config = GamePassConfig(streams=8, group_decisions=2600, workers=args.workers, fp16=cuda, packed=True, replay_kl_limit=1e9,
                            loss_scale={"scale": 2.0 ** 19, "finite_run": 0} if cuda else None)
    passes = [LawPass(network, {n: records[n] for n in part}, device, config)
              for part in (names[:args.fit], names[args.fit:args.fit + args.held])]
    for p in passes:
        p.read_laws()
    print(f"{time.time() - t0:.0f} s: the laws of", [sum(p.lengths.values()) for p in passes], "decisions of",
          [len(p.sides) for p in passes], "game-sides", flush=True)
    kl0 = passes[1].gradient()[0]
    print(f"{time.time() - t0:.0f} s: at the start itself a KL of {kl0:.2e}", flush=True)
    files, out = args.evidence.split(","), Path(args.out)
    for path in files:
        solution(args, network, passes, path, out if len(files) == 1 else out / Path(path).stem, t0)
    for p in passes:
        p.loader.close()


def solution(args, network, passes, path: str, out: Path, t0: float) -> None:
    """The solutions for one right side, written to `out`; the network ends as it was."""
    encoder, model = network
    device = torch.device(args.device)
    out.mkdir(parents=True, exist_ok=True)
    blocks, params = torch.load(path, map_location="cpu", weights_only=True)["blocks"], dict(named_model_parameters(model, encoder))
    start = {n: params[n].detach().clone() for x in blocks for n in x["names"]}
    axes = [{k: x[k].to(device) for k in ("U", "V", "F") if k in x} for x in blocks]
    b = [x["b"].to(device) for x in blocks]

    def precondition(r):
        """(the step tool's solution for r, its size in the tool's metric)."""
        v, square = [], 0.0
        for y, x in zip(r, axes):
            y = x["U"].T @ y @ x["V"] if "U" in x else y
            z = y / x["F"]
            square += float((y.double() * z.double()).sum())
            v.append(x["U"] @ z @ x["V"].T if "U" in x else z)
        return v, square

    @torch.no_grad()
    def move(v, scale: float) -> None:
        for x, d in zip(blocks, v):
            names = x["names"]
            if len(names) == 2:
                params[names[1]].copy_(start[names[1]] + scale * d[:, -1].reshape(start[names[1]].shape))
                d = d[:, :-1]
            params[names[0]].copy_(start[names[0]] + scale * d.reshape(start[names[0]].shape))
        model.weights_changed()

    def matrices(grad):
        zero = {n: torch.zeros_like(start[n]) for x in blocks for n in x["names"] if n not in grad}
        return [matrix_of(x["names"], {**zero, **grad}).float() for x in blocks]

    V, W, ratio, c = [], [[], []], args.stretch, []
    A = [np.zeros((0, 0)), np.zeros((0, 0))]
    r, rows = b, []
    whole = precondition(b)[1]
    for k in range(args.steps):
        v, left = precondition(r)
        if V:                                                   # of the products so far, none has a part in the new direction
            part = np.linalg.solve((A[0] + A[0].T) / 2, [dot(w, v) for w in W[0]])
            v = [x - sum(float(a) * u[i].to(device) for a, u in zip(part, V)) for i, x in enumerate(v)]
        s = (2 * args.kl / (ratio * left)) ** 0.5
        for _ in range(4):                                      # its length, by a forward over a few game-sides
            move(v, s)
            seen = passes[0].glance()
            if args.kl / 1.5 < seen < args.kl * 1.5:
                break
            s *= (args.kl / max(seen, args.kl / 100)) ** 0.5
        (kl, g, n), (kl_held, g_held, n_held) = (p.gradient() for p in passes)
        ratio = 2 * kl / (s * s * left)
        V.append([(s * x).cpu() for x in v])
        for i, got in enumerate((g, g_held)):
            W[i].append([x.cpu() for x in matrices(got)])
            A[i] = np.array([[dot(u, w) for w in W[i]] for u in V])
            torch.save(W[i][-1], out / f"product_{'held' if i else 'fit'}_{k + 1}.pt")
        c.append(dot(V[-1], b))
        torch.save(V[-1], out / f"direction_{k + 1}.pt")
        y = np.linalg.solve((A[0] + A[0].T) / 2, c)
        r = [x - sum(float(a) * w[i].to(device) for a, w in zip(y, W[0])) for i, x in enumerate(b)]
        rows.append({"left": precondition(r)[1] / whole, "gain": float(y @ c), "fit": float(y @ A[0] @ y), "held": float(y @ A[1] @ y),
                     "kl": kl, "kl_held": kl_held, "length": s, "stretch": ratio, "y": y.tolist()})
        print(f"{time.time() - t0:.0f} s: direction {k + 1}, length {s:.3g}: a KL of {kl:.5f} on {n} decisions, {kl_held:.5f} on {n_held}, "
              f"stretch {ratio:.0f}; left of b {rows[-1]['left']:.3f}, b x {rows[-1]['gain']:.4g}, x F x held out {rows[-1]['held']:.4g}", flush=True)
        np.savez(out / "products.npz", fit=A[0], held=A[1], c=np.array(c))
        (out / "solve.json").write_text(json.dumps({"net": args.net, "evidence": path, "games": args.games, "decisions": [n, n_held],
                                                    "steps": rows}, indent=1) + "\n", encoding="utf-8")
    move([torch.zeros_like(x) for x in b], 0.0)
    print(f"asymmetry of the products: {np.abs(A[0] - A[0].T).max() / np.abs(A[0]).max():.3f}; {time.time() - t0:.0f} s", flush=True)


def encoder_hidden(model) -> int:
    return model.encoder.layers[0].linear1.out_features


def read(out: str, bank: str) -> None:
    z = np.load(Path(out) / "products.npz")
    fit, held, c = z["fit"], z["held"], z["c"]
    K = len(c)
    V = [torch.load(Path(out) / f"direction_{k + 1}.pt", weights_only=True) for k in range(K)]
    from evidence import OWN, blocks_of
    slopes = []
    paths = sorted(Path(bank).glob("grad_*.pt"))
    for path in paths:
        g = {n: t for n, t in torch.load(path, map_location="cpu", weights_only=True)["total"].items() if not any(o in n for o in OWN)}
        blocks = [matrix_of(x, g) for x in blocks_of({n: tuple(t.shape) for n, t in g.items()})]
        slopes.append([dot(v, blocks) for v in V])
    slopes = np.array(slopes)

    def line(name, y):
        k = len(y)
        a = ELO * slopes[:, :k] @ y / np.sqrt(y @ held[:k, :k] @ y / 2)
        return name, a
    first = None
    for k in range(1, K + 1):
        for name, m in (("fit", fit), ("all", fit + held)):
            y = np.linalg.solve((m[:k, :k] + m[:k, :k].T) / 2, c[:k])
            _, a = line(name, y)
            first = a if first is None else first
            d = a - first
            se = 1 / len(a) ** 0.5
            print(f"{k} products, {name}: a = {a.mean():+.0f} ± {a.std(ddof=1) * se:.0f} Elo a root nat; over the first {d.mean():+.1f} ± "
                  f"{d.std(ddof=1) * se:.1f}; held-out over fitted KL {y @ held[:k, :k] @ y / (y @ fit[:k, :k] @ y):.2f}")


def rounds(out: str, evidence: str) -> None:
    b = [x["b"] for x in torch.load(evidence, map_location="cpu", weights_only=True)["blocks"]]
    table = []
    for folder in sorted(p for p in Path(out).iterdir() if (p / "products.npz").exists()):
        z = np.load(folder / "products.npz")
        K = len(z["c"])
        told = np.array([dot(torch.load(folder / f"direction_{k + 1}.pt", weights_only=True), b) for k in range(K)])
        row = []
        for k in range(1, K + 1):
            y = np.linalg.solve((z["fit"][:k, :k] + z["fit"][:k, :k].T) / 2, z["c"][:k])
            row.append(float(told[:k] @ y / np.sqrt(y @ z["held"][:k, :k] @ y)))
        table.append(row)
        print(folder.name, " ".join(f"{x:.4g}" for x in row))
    t = np.array(table)
    n = len(t)
    for k in range(t.shape[1]):
        whole, without = t[:, k].sum() / t[:, 0].sum(), np.array([(t[:, k].sum() - t[i, k]) / (t[:, 0].sum() - t[i, 0]) for i in range(n)])
        print(f"{k + 1} products: {whole:.2f} ± {((n - 1) / n * ((without - without.mean()) ** 2).sum()) ** 0.5:.2f} of the first's reading a root nat")


def make(out: str, net: str, products: int, kls) -> None:
    out, k = Path(out), products
    z, told = np.load(out / "products.npz"), json.loads((out / "solve.json").read_text(encoding="utf-8"))
    y = np.linalg.solve((z["fit"][:k, :k] + z["fit"][:k, :k].T) / 2, z["c"][:k])
    square = float(y @ z["held"][:k, :k] @ y)                   # twice the KL of the solution as it stands
    blocks = torch.load(told["evidence"], map_location="cpu", weights_only=True)["blocks"]
    x = [0.0] * len(blocks)
    for i in range(k):
        x = [a + float(y[i]) * d.double() for a, d in zip(x, torch.load(out / f"direction_{i + 1}.pt", weights_only=True))]
    ck = torch.load(net, map_location="cpu", weights_only=True)
    for kl in kls:
        rate, new = (2 * kl / square) ** 0.5, {**ck, "model_state": dict(ck["model_state"]), "encoder_state": dict(ck["encoder_state"])}
        for b, d in zip(blocks, x):
            for name, part in zip(b["names"], (d[:, :-1], d[:, -1]) if len(b["names"]) == 2 else (d,)):
                where, _, key = name.partition(".")
                old = new[where + "_state"][key]
                new[where + "_state"][key] = old + (rate * part.reshape(old.shape)).to(old.dtype)
        path = out / f"step_{k}_{round(1e4 * kl):05d}.pt"
        torch.save(new, path)
        print(path, f"{rate:.4g} of the solution", flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    one = sub.add_parser("prep")
    one.add_argument("out")
    one.add_argument("rounds", type=int, nargs="*")
    one.add_argument("--all", action="store_true", help="the evidence has the bank's rounds too")
    one.add_argument("--more", nargs="*", default=[], help="gradients of rounds after the bank's")
    one = sub.add_parser("make")
    one.add_argument("out")
    one.add_argument("net")
    one.add_argument("products", type=int)
    one.add_argument("kl", type=float, nargs="+")
    one = sub.add_parser("rounds")
    one.add_argument("out")
    one.add_argument("evidence")
    one = sub.add_parser("solve")
    for name in ("net", "evidence", "games", "out"):
        one.add_argument(name)
    one.add_argument("--fit", type=int, default=24, help="games whose products make the solution")
    one.add_argument("--held", type=int, default=16, help="games that read its KL")
    one.add_argument("--steps", type=int, default=8)
    one.add_argument("--kl", type=float, default=0.0015, help="the KL at which a product is taken")
    one.add_argument("--stretch", type=float, default=586.0, help="the first guess of a direction's KL over the tool's")
    one.add_argument("--device", default="cuda")
    one.add_argument("--workers", type=int, default=3)
    one = sub.add_parser("read")
    one.add_argument("out")
    one.add_argument("bank", nargs="?", default="C:/Users/momom2/wesnoth_runs/grad_bank_20261229")
    args = ap.parse_args()
    if args.what == "solve":
        solve(args)
    else:
        import psutil
        psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
        torch.set_num_threads(3)
        if args.what == "prep":
            for of_round in args.rounds or [0]:
                prep(args.out, of_round, args.all, args.more)
        elif args.what == "make":
            make(args.out, args.net, args.products, args.kl)
        elif args.what == "read":
            read(args.out, args.bank)
        else:
            rounds(args.out, args.evidence)
