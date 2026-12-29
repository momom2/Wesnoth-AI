"""Do games say what a lesson's rounds agree on? Two networks, one moved forward along what those rounds share and one moved back,
to play each other: the difference of their levels is twice the slope there, whatever a nat of a step costs.

    python along_rounds.py read CACHE.npz FIRST LAST                                      (processor)
    python along_rounds.py make CACHE.npz FIRST LAST NET.pt OUT KL
    python along_rounds.py take OUT READ GRAD.pt ROUND_KL ALONG_KL

The direction is the sum of the rounds' gradients, each by its noise, solved as their own steps were: a step is F^-1 g to a
factor, and the products of the gradients with the steps (step_slopes.py's CACHE, brought up to date) tell the factors, the KL of
the sum, and its slope by any other round. A round that is in the sum reads it without its own part. NET plus and minus the sum at
KL a decision are OUT/plus.pt and OUT/minus.pt, whose KL the card then reads (../natural_step_20261229/kl_card.py). `take`: the step
of the round whose pass left GRAD.pt gets a KL of ROUND_KL, and one of ALONG_KL along the sum on top (READ: what the card read for KL).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step_slopes import ELO, read, rounds_of  # noqa: E402

FIRST_NEW = 11                                          # the first round with the critic's lesson
SPAN_AT = 17                                            # the second long step went with this round's step


def solved(z: dict) -> tuple:
    """(M, scale): M[i, k] = g_i F^-1 g_k by step k; F^-1 g_k is step k over scale[k]."""
    own = np.diag(z["T"]) / ELO
    scale = np.where(z["kl"] > 0, 2 * z["kl"] / np.where(z["kl"] > 0, own, 1.0), np.nan)
    return z["T"] / ELO / scale[None], scale


def half_square(M: np.ndarray, w: np.ndarray, on: np.ndarray) -> float:
    """The KL of the sum over the rounds `on`, each by its weight w."""
    m = M[np.ix_(on, on)]
    return float((w[on, None] * w[None, on] * (m + m.T) / 2).sum() / 2)


def slope(M: np.ndarray, w: np.ndarray, on: np.ndarray, readers: np.ndarray) -> tuple:
    """(Elo a root nat along the sum over `on`, its error), by the rounds `readers`, each without its own part."""
    each = []
    for i in readers:
        others = on[on != i]
        each.append(ELO * float(M[i, others] @ w[others]) / half_square(M, w, others) ** 0.5)
    q = w[readers]
    return float(np.dot(each, q) / q.sum()), ELO * (2 / q.sum()) ** 0.5


def take(out: Path, read_kl: float, path: Path, round_kl: float, along_kl: float) -> None:
    move = torch.load(out / "move.pt", map_location="cpu", weights_only=True)
    kept = torch.load(path, map_location="cpu", weights_only=True)
    if move["checkpoint_sha256"] != kept["checkpoint_sha256"] or "span" in kept["natural"]:
        raise SystemExit("the round's gradient is another network's, or holds a long step already")
    if not 0.5 < read_kl / move["kl"] < 2 or set(move["step"]) - set(kept["step"]):
        raise SystemExit("the step is not of the length that was asked, or of other parameters")
    own, along = (round_kl / kept["natural"]["read"]) ** 0.5, (along_kl / read_kl) ** 0.5
    kept["step"] = {n: own * d + (along * move["step"][n].reshape(d.shape).to(d.dtype) if n in move["step"] else 0) for n, d in kept["step"].items()}
    kept["natural"] = {**kept["natural"], "kl": round_kl, "read": round_kl, "span": along_kl}
    part = path.with_suffix(".pt.part")
    torch.save(kept, part)
    os.replace(part, path)                                  # the bank's link keeps the round's own step
    print(f"{path}: the round's step at {own:.3f} of its length, a KL of {round_kl}, and {along_kl} along the sum")


def main() -> None:
    torch.set_num_threads(3)
    if sys.argv[1] == "take":
        return take(Path(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4]), *map(float, sys.argv[5:7]))
    what, cache, first, last = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    rounds = list(rounds_of(FIRST_NEW))
    z = read(cache, rounds)
    M, scale = solved(z)
    w, names = 1 / z["noise"], z["names"]
    number = np.array([int(n.split()[1]) if n.startswith("line") else -1 for n in names])
    on, old = np.flatnonzero((number >= first) & (number <= last)), np.array([x == "old" for x in z["lesson"]])
    told = {"the rounds of the sum": on, "those after the second long step": on[number[on] > SPAN_AT],
            f"this line's rounds before {FIRST_NEW}": np.flatnonzero(old & (number > 0)), "the lines before it": np.flatnonzero(old & (number < 0))}
    told = {k: slope(M, w, on, r) for k, r in told.items() if len(r)}
    print(f"along what rounds {first} to {last} share, Elo a root nat at first order, by")
    for k, (s, e) in told.items():
        print(f"   {k}: {s:.1f} ± {e:.1f}")
    if what == "read":
        return
    net, out, asked = Path(sys.argv[5]), Path(sys.argv[6]), float(sys.argv[7])
    total, length = {}, (asked / half_square(M, w, on)) ** 0.5
    for i in on:
        kept = torch.load(rounds[i][2], map_location="cpu", weights_only=True)
        assert "span" not in kept["natural"], "a step with a long one in it"
        for n, d in kept["step"].items():
            total[n] = total.get(n, 0) + length * w[i] / scale[i] * d.double()
    ck = torch.load(net, map_location="cpu", weights_only=True)
    out.mkdir(parents=True, exist_ok=True)
    for sign, name in ((1, "plus"), (-1, "minus")):
        new = {**ck, "model_state": dict(ck["model_state"]), "encoder_state": dict(ck["encoder_state"])}
        for n, d in total.items():
            where, _, key = n.partition(".")
            before = new[where + "_state"][key]
            new[where + "_state"][key] = (before.double() + sign * d.reshape(before.shape)).to(before.dtype)
        torch.save(new, out / f"{name}.pt")
    torch.save({"step": {n: d.float() for n, d in total.items()}, "kl": asked,
                "checkpoint_sha256": hashlib.sha256(net.read_bytes()).hexdigest()}, out / "move.pt")
    (out / "along.json").write_text(json.dumps({"net": str(net), "rounds": [first, last], "asked": asked, "slopes": told}) + "\n", encoding="utf-8")
    print(f"the sum at a KL of {asked}: {out}")


if __name__ == "__main__":
    main()
