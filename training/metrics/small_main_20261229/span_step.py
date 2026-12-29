"""One more step along what past rounds told, weighed anew by what the line's own rounds say of it.

    python span_step.py make NET.pt OUT --rounds BANK --games GAMES_DIR [GAMES_DIR ...]
                             [--long FOLDER --evidence FILE --parts FILE --more BANK ... --fit 16 --held 24 --price ELO]
                             [--own FIRST:LAST ... --known FIT.npz]
    python span_step.py fit OUT [--price ELO]                                                      (processor)
    python span_step.py add OUT GRAD.pt                                                            (processor)

The span: the directions of the long step's products (../natural_step_20261229/long_step.py), which solved for the sum of the
past evidence, and the step tool's own solution for each part of that evidence: --parts, and the sum of each --more bank's
gradients. Along each direction the slope is read by the gradients of the line's rounds (--rounds), none of which had a
part in making the span. --own adds what those rounds did themselves, the sum of the steps they took: a round whose own step is in it
reads the others' alone, for as many rounds. So steps that should have been longer are weighed with the rest, and what the rounds told
counts once. The policy's Fisher matrix over the span comes from products over the same --fit games for all of them, so it is a
covariance as it stands and no direction is flat by an accident of its own games; --known: the fit of an earlier `make` over the same
games, whose products are not taken again.

In the span, scaled so that F is 1, a round's slopes are the true ones and noise of the round's own size alike in every
direction. The step is the best one by them: the slopes shrunk by the share of their squares that the rounds agree on,
times what games show of a first order (SHOWN), over the price of a nat (--price). Its KL is read on --held other games, and its
length set to the KL it was made for. OUT/step.pt is NET moved so far; OUT/fit.npz holds what `fit` reads again. `add` lays
the step on top of the one that a round's pass has left for the step tool (GRAD.pt, of the same NET), in a new file in the
old one's place: a second name of the old one keeps the round's own.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
sys.path[:0] = [str(TREE / "training/metrics/natural_step_20261229"), str(TREE), str(TREE / "tools")]
from recycle import Blocks  # noqa: E402

from tools.eval_provenance import file_sha256  # noqa: E402
from tools.pg_adam_step import noise_of  # noqa: E402
from tools.pg_game_pass import deal_groups, game_records  # noqa: E402
from tools.pg_loss_scale import LossScale  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import PositionLoader, record_facts, start_processes  # noqa: E402
from tools.policy_curvature import SCALE, PolicyCurvature, PolicyWalk  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run  # noqa: E402
from wesnoth_ai.param_groups import named_model_parameters  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402

RUNS = Path("C:/Users/momom2/wesnoth_runs")
PAST = RUNS / "natural_step_20261229"
ELO = 347.0                         # of a unit of the expected result
PRICE, SHOWN = 253.0, 0.9           # Elo a nat unless told, and the part of a first order that games show (../natural_step_20261229)
FLOOR = 1e-3                        # of the directions, scaled to d'Fd = 1, a combination under this is left out


def best_step(A: np.ndarray, slopes: np.ndarray, noise: np.ndarray, price: float) -> dict:
    """The step of the best expected gain within a span. A: d_i' F d_k. slopes: g_j . d_i, a row a round, in units of the
    result; noise: each round's (g_j's covariance is noise_j F). Its coefficients over the d_i, and what it is made of."""
    size = np.sqrt(np.diag(A))
    values, axes = np.linalg.eigh((A + A.T) / 2 / size[:, None] / size)
    held = values > FLOOR
    W = axes[:, held] / np.sqrt(values[held]) / size[:, None]                 # W' A W = 1
    s, p = slopes @ W, 1 / noise
    mean, var, k = p @ s / p.sum(), 1 / p.sum(), int(held.sum())
    pairs = p[:, None] * p * (1 - np.eye(len(p)))
    signal = float((pairs * (s @ s.T)).sum() / pairs.sum())                    # the true slopes' square: what two rounds share
    kept = max(signal, 0.0) / (max(signal, 0.0) + k * var)
    y = ELO * SHOWN / price * kept * mean
    kl = float(y @ y) / 2
    others = []                                                              # a step by the other rounds, read by the round left out
    for j in range(len(p)):
        m = np.arange(len(p)) != j
        d = p[m] @ s[m]
        others.append(ELO * float(s[j] @ d) / float(d @ d / 2) ** 0.5)
    return {"step": W @ y, "kl": kl, "gain": ELO * SHOWN * kept * float(y @ mean) - price * kl, "directions": k, "kept": kept,
            "signal": signal, "signal_error": float(np.sqrt(2 * k) * var), "if_known": ELO * (2 * max(signal, 0.0)) ** 0.5,
            "others": np.array(others)}


def tell(b: dict, rounds: int) -> None:
    o = b["others"]
    print(f"{rounds} rounds, {b['directions']} directions: the slopes' square {b['signal']:.4f} ± {b['signal_error']:.4f}, {b['if_known']:.0f} Elo a root "
          f"nat were they known; the rounds tell {b['kept']:.2f} of it; a step made without a round reads {o.mean():+.0f} ± "
          f"{o.std(ddof=1) / len(o) ** 0.5:.0f} by it; the best step: a KL of {b['kl']:.4f}, {b['gain']:+.1f} Elo expected", flush=True)


def span_of(args, past: Blocks):
    """The directions, one after the other, and their names."""
    def load(p):
        return torch.load(p, map_location="cpu", weights_only=True)
    for p in sorted(Path(args.long).glob("pair_*.pt"))[:args.directions]:
        yield p.stem, load(p)["direction"]
    parts = load(args.parts) if args.parts else []
    for i in range(len(parts[0]) if parts else 0):
        yield f"part {i}", past.precondition(past.flat([x[i] for x in parts]))
    for bank in args.more:
        files = sorted(Path(bank).glob("grad_*.pt"))
        yield Path(bank).name, past.precondition(sum(past.of(load(p)["total"]) / noise_of(p) for p in files))


def make(args) -> None:
    device, t0, out = torch.device(args.device), time.time(), Path(args.out)
    cuda = device.type == "cuda"
    if cuda and os.environ.get("PAL_DISABLE_SDMA") == "1":
        let_copies_run()
    out.mkdir(parents=True, exist_ok=True)
    pool = start_processes(args.workers)
    kept = torch.load(args.net, map_location="cpu", weights_only=True)
    encoder, model = network_of(kept, device)
    if cuda:
        from wesnoth_ai.hip_trunk import trunk_kernels
        trunk_kernels(device, model.d_model, model.encoder.layers[0].linear1.out_features)
    records = game_records([Path(g) for g in args.games])
    names = sorted(records, key=str)
    random.Random(20261229).shuffle(names)
    names = names[:args.fit + args.held]
    records = {n: records[n] for n in names}
    facts = record_facts(dict(records), pool=pool)
    loader = PositionLoader(records, dict(encoder.unit_type_to_id), dict(encoder.faction_to_id),
                            unit_row_version=encoder.unit_row_version, near=model.turn_form, pool=pool)
    loader.prefetch(set(names))
    walk = PolicyWalk(encoder, model, device, autocast=torch.float16 if cuda else None, slots=64, recompute=True, value_loss=False)
    past, everything = Blocks(args.evidence), dict(named_model_parameters(model, encoder))
    params, scale = {n: everything[n] for x in past.blocks for n in x["names"]}, LossScale(scale=SCALE) if cuda else None

    def curvature(games) -> PolicyCurvature:
        lengths = {GameSide(g, side): int(f["decisions"]) for g in games for side, f in facts[g].items()}
        return PolicyCurvature(walk, params, [[loader.side(g.file, g.side) for g in group] for group in deal_groups(lengths, 16, 5200)], scale)

    D, labels = [], []
    for label, d in span_of(args, past):
        D.append(d)
        labels.append(label)
    files = sorted(Path(args.rounds).glob("grad_*.pt"))
    rounds, gradients, steps = [int(p.stem.split("_")[1]) for p in files], [], []
    for p in files:
        of_round = torch.load(p, map_location="cpu", weights_only=True)
        gradients.append(past.of(of_round["total"]))
        steps.append(past.of(of_round["step"]) if args.own else None)
    ranges = [tuple(map(int, x.split(":"))) for x in args.own]
    for first, last in ranges:
        D.append(sum(s for k, s in zip(rounds, steps) if first <= k <= last))
        labels.append(f"rounds {first} to {last}")
    D = torch.stack(D)
    slopes = np.array([(D @ g).tolist() for g in gradients])
    for i, (first, last) in enumerate(ranges, start=len(labels) - len(ranges)):
        n = sum(first <= k <= last for k in rounds)
        for j, k in enumerate(rounds):
            if first <= k <= last:                          # the others' steps, for as many rounds
                slopes[j, i] = (slopes[j, i] - float(steps[j] @ gradients[j])) * n / (n - 1)
    del gradients, steps
    noise = np.array([noise_of(p) for p in files])
    print(f"{time.time() - t0:.0f} s: {len(labels)} directions, their slopes by {len(files)} rounds", flush=True)
    fitted, A, there = curvature(names[args.held:]), np.zeros((len(D), len(D))), []
    if args.known:
        z = np.load(args.known)
        there = [labels.index(str(x)) for x in z["labels"]]
        if np.abs(slopes[:, there] - z["slopes"]).max() > 1e-3 * np.abs(z["slopes"]).max():
            raise SystemExit("the known fit is of other directions or rounds")
        A[np.ix_(there, there)] = z["A"]
    for i, (d, label) in enumerate(zip(D, labels)):
        if i in there:
            continue
        fitted.per_square = 0.0                                # each finds its own length: the directions are not alike
        w = past.of(fitted.flat.tensors(fitted.product(fitted.flat.vector(past.tensors(d)))))
        A[i] = (D @ w).double().numpy()
        A[there, i] = A[i, there]
        print(f"{time.time() - t0:.0f} s: {label}, over {fitted.decisions} decisions", flush=True)
    np.savez(out / "fit.npz", A=A, slopes=slopes, noise=noise, labels=np.array(labels), rounds=np.array([p.stem for p in files]))
    print(f"asymmetry {np.abs(A - A.T).max() / np.abs(A).max():.4f}")
    b = best_step(A, slopes, noise, args.price)
    tell(b, len(files))
    x = torch.from_numpy(b["step"]).float() @ D
    reader, s, asked = curvature(names[:args.held]), 1.0, args.kl or b["kl"]
    for again in (True, True, True, False):
        read = reader.kl(reader.flat.vector(past.tensors(s * x)))
        print(f"{time.time() - t0:.0f} s: {s:.3f} of the step has a KL of {read:.4f} on {args.held} other games, {asked:.4f} asked", flush=True)
        if not again or abs(read / asked - 1) < 0.05:
            break
        s *= (asked / read) ** 0.5
    new = {**kept, "model_state": dict(kept["model_state"]), "encoder_state": dict(kept["encoder_state"])}
    for n, d in past.tensors(s * x).items():
        where, _, key = n.partition(".")
        old = new[where + "_state"][key]
        new[where + "_state"][key] = old + d.reshape(old.shape).to(old.dtype)
    torch.save(new, out / "step.pt")
    torch.save({"step": {n: d.clone() for n, d in past.tensors(s * x).items()}, "kl": read, "asked": asked,
                "checkpoint_sha256": file_sha256(Path(args.net))}, out / "move.pt")
    (out / "step.json").write_text(json.dumps({"net": args.net, "kl": read, "asked": asked, "length": s, "price": args.price, "expected": b["gain"],
                                               "labels": labels,
                                               "coefficients": (s * b["step"]).tolist()}, indent=1) + "\n", encoding="utf-8")
    loader.close()


def add(args) -> None:
    move = torch.load(Path(args.out) / "move.pt", map_location="cpu", weights_only=True)
    path = Path(args.grad)
    kept = torch.load(path, map_location="cpu", weights_only=True)
    if move["checkpoint_sha256"] != kept["checkpoint_sha256"] or "span" in kept["natural"]:
        raise SystemExit("the round's gradient is another network's, or holds the step already")
    if not 0.5 < move["kl"] / move["asked"] < 2 or set(move["step"]) - set(kept["step"]):
        raise SystemExit("the step is not of the length that was asked, or of other parameters")
    kept["step"] = {n: d + move["step"][n].reshape(d.shape).to(d.dtype) if n in move["step"] else d for n, d in kept["step"].items()}
    kept["natural"] = {**kept["natural"], "span": float(move["kl"])}
    part = path.with_suffix(".pt.part")
    torch.save(kept, part)
    os.replace(part, path)
    print(f"added to {path}: a step with a KL of {move['kl']:.4f}")


def fit(args) -> None:
    z = np.load(Path(args.out) / "fit.npz")
    labels = [str(x) for x in z["labels"]]
    tell(best_step(z["A"], z["slopes"], z["noise"], args.price), len(z["noise"]))
    p = 1 / z["noise"]
    for i, label in enumerate(labels):
        a = ELO * z["slopes"][:, i] / np.sqrt(z["A"][i, i] / 2)
        print(f"  {label:26s} {p @ a / p.sum():+5.0f} ± {ELO * (2 / p.sum()) ** 0.5:.0f} Elo a root nat along it alone")
    pairs = [i for i, x in enumerate(labels) if x.startswith("pair")]
    if 0 < len(pairs) < len(labels):
        print("the long step's directions alone: ", end="")
        tell(best_step(z["A"][np.ix_(pairs, pairs)], z["slopes"][:, pairs], z["noise"], args.price), len(z["noise"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    m = sub.add_parser("make")
    m.add_argument("net")
    m.add_argument("out")
    m.add_argument("--rounds", required=True)
    m.add_argument("--games", nargs="+", required=True)
    m.add_argument("--long", default=str(PAST / "long_32"))
    m.add_argument("--evidence", default=str(PAST / "fisher_all32.pt"))
    m.add_argument("--parts", default=str(PAST / "past_parts.pt"))
    m.add_argument("--more", nargs="*", default=[str(RUNS / "grad_bank_20261229"), str(RUNS / "grad_bank_natural_20261229")])
    m.add_argument("--own", nargs="*", default=[], help="FIRST:LAST of the line's rounds")
    m.add_argument("--known", default="", help="fit.npz of an earlier `make`")
    m.add_argument("--directions", type=int, default=24)
    m.add_argument("--fit", type=int, default=16)
    m.add_argument("--held", type=int, default=24)
    m.add_argument("--kl", type=float, default=0.0, help="0: the best step's own")
    m.add_argument("--workers", type=int, default=6)
    m.add_argument("--device", default="cuda")
    f = sub.add_parser("fit")
    f.add_argument("out")
    for p in (m, f):
        p.add_argument("--price", type=float, default=PRICE)
    on = sub.add_parser("add")
    on.add_argument("out")
    on.add_argument("grad")
    told = ap.parse_args()
    {"make": make, "fit": fit, "add": add}[told.what](told)
