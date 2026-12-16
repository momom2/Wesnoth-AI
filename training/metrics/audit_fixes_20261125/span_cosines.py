"""Whether a group's moves over separate spans of rounds share a direction.

The run keeps a checkpoint every 16 rounds. A group's move over a span is
the difference of its weights between the span's two checkpoints. The
cosine between the moves of two spans is read, by how many spans apart
they start (the lag).

Adam's step is an average of the last rounds' gradients (weights
(1 - b1) b1**k), so a round's gradient is still in the steps of the next
span: with gradients that have nothing in common from round to round, two
touching spans' moves still read a cosine of 0.38, and spans one apart
0.07 (`momentum_cosine`, for b1 = 0.9 and spans of 16). What a cosine holds
above that is the part of the gradient that keeps its direction. From a
lag of 4 on, the average's share is under 0.003.

`group_steps.py` reads how straight the sixteen steps inside one span are.
For the trunk that reads as unrelated steps in every span of the run, the
rounds where the loop gained included, so it cannot tell a gradient with a
small constant part from one with none. Over n spans the constant part
adds up as n and the rest as its root, so cosines between spans can.

    python -I -X utf8 span_cosines.py --out X.json <run dir> --first 0 --last 1024

Per group: the mean cosine by lag, beside what Adam's average alone gives;
for the pairs at `--far` spans or more, the mean inside each quarter of the
run, with an error from leaving each span out in turn (the pairs share
spans, so they are not independent); the same between blocks of an eighth
of the run; and the mean by lag inside each quarter. A cosine between two
unrelated directions scatters by 1 / sqrt(the group's weights).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from wesnoth_ai.param_groups import group_of  # noqa: E402  (after the path bootstrap)

SPAN = 16
GROUPS = ("trunk", "encoder", "actor_head", "type_head", "target_proj", "weapon_head", "value_head",
          "memory_write", "memory_slots")
LAGS = (1, 2, 3, 4, 6, 8, 16, 32)


def momentum_cosine(lag: int, beta1: float, span: int = SPAN, history: int = 400) -> float:
    """The cosine between two spans' moves, `lag` spans apart, when the
    rounds' gradients are unrelated and of one size: Adam's average alone.
    A move is the sum over its rounds t of sum_k (1 - b1) b1**k g_(t-k)."""
    def weights_of(first: int) -> list:
        # the weight of the gradient of round s in the move of rounds first .. first + span - 1
        return [sum((1.0 - beta1) * beta1 ** (t - s) for t in range(first, first + span) if t >= s)
                for s in range(-history, first + span)]
    a, b = weights_of(0), weights_of(lag * span)
    cov = sum(x * y for x, y in zip(a, b))          # zip stops at the first span's last round
    return cov / sum(x * x for x in a)


def weights(run: Path, round_number: int) -> dict:
    """The round's weights by group, each one flat vector."""
    ck = torch.load(run / f"round_{round_number:04d}" / "pi.pt", map_location="cpu", weights_only=True)
    named = {"model." + k: v for k, v in ck["model_state"].items()}
    named.update({"encoder." + k: v for k, v in ck["encoder_state"].items()})
    parts: dict = {}
    for name in sorted(named):
        value = named[name]
        if value.is_floating_point():
            parts.setdefault(group_of(name), []).append(value.reshape(-1).float())
    return {group: torch.cat(vs) for group, vs in parts.items()}


def mean_se(values) -> dict:
    n = len(values)
    if n == 0:
        return {"n": 0}
    m = sum(values) / n
    return {"n": n, "mean": m, "se": math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1) / n) if n > 1 else None}


def pairs_of(cosines: dict, spans, others, far: int, lag=None) -> list:
    """The cosines between a span of `spans` and one of `others`, `far`
    spans apart or more (or exactly `lag` apart), each pair once."""
    seen = {}
    for i in spans:
        for j in others:
            key = (min(i, j), max(i, j))
            if key in cosines and (abs(i - j) == lag if lag is not None else abs(i - j) >= far):
                seen[key] = cosines[key]
    return seen


def mean_of(seen: dict):
    return sum(seen.values()) / len(seen) if seen else None


def far_mean(cosines: dict, spans, others, far: int) -> dict:
    """Their mean, with the jackknife error over the spans: the mean is
    taken again with each span's pairs left out."""
    seen = pairs_of(cosines, spans, others, far)
    if not seen:
        return {"n": 0}
    mean = sum(seen.values()) / len(seen)
    left_out = []
    for s in sorted(set(spans) | set(others)):
        rest = [c for (i, j), c in seen.items() if s not in (i, j)]
        if rest and len(rest) < len(seen):
            left_out.append(sum(rest) / len(rest))
    k = len(left_out)
    se = math.sqrt((k - 1) / k * sum((x - mean) ** 2 for x in left_out)) if k > 1 else None
    return {"n": len(seen), "mean": mean, "se": se}


def show(cell: dict) -> str:
    if not cell.get("n"):
        return "none"
    se = f"{cell['se']:.4f}" if cell.get("se") is not None else "-"
    return f"{cell['mean']:+.4f} +- {se} (n={cell['n']})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--far", type=int, default=4, help="the least lag, in spans, of the pairs read by quarter")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rounds = list(range(args.first, args.last + 1, SPAN))
    beta1 = float(json.loads((args.run / f"round_{rounds[1]:04d}" / "pi.step.json").read_text(encoding="utf-8"))["betas"][0])
    moves: dict = {g: [] for g in GROUPS}
    before = weights(args.run, rounds[0])
    for r in rounds[1:]:
        after = weights(args.run, r)
        for g in GROUPS:
            same = g in after and g in before and after[g].numel() == before[g].numel()
            moves[g].append((after[g] - before[g]) if same else None)   # None: the group changed shape here
        before = after
    n = len(rounds) - 1
    quarters = [range(q * n // 4, (q + 1) * n // 4) for q in range(4)]
    eighths = [range(e * n // 8, (e + 1) * n // 8) for e in range(8)]
    alone = {lag: momentum_cosine(lag, beta1) for lag in LAGS}

    def label(spans) -> str:
        return f"rounds {rounds[spans[0]]} to {rounds[spans[-1] + 1]}"

    out = {"run": str(args.run), "rounds": [rounds[0], rounds[-1]], "span": SPAN, "beta1": beta1,
           "adam_average_alone": alone, "far": args.far, "groups": {}}
    for g in GROUPS:
        ms = moves[g]
        norms = [float(m.double().norm()) if m is not None else 0.0 for m in ms]
        cosines = {}
        for i in range(n):
            for j in range(i + 1, n):
                if ms[i] is None or ms[j] is None or ms[i].numel() != ms[j].numel() or not norms[i] or not norms[j]:
                    continue
                cosines[(i, j)] = float(ms[i].double() @ ms[j].double()) / (norms[i] * norms[j])
        if not cosines:
            continue
        by_lag = {lag: mean_se([c for (i, j), c in cosines.items() if j - i == lag]) for lag in LAGS}
        parts = {label(q): far_mean(cosines, q, q, args.far) for q in quarters}
        parts["the first quarter with the last"] = far_mean(cosines, quarters[0], quarters[3], args.far)
        parts["all"] = far_mean(cosines, range(n), range(n), args.far)
        blocks = [[mean_of(pairs_of(cosines, a, b, args.far)) for b in eighths] for a in eighths]
        inside = {label(q): {lag: mean_of(pairs_of(cosines, q, q, args.far, lag=lag)) for lag in range(1, 13)}
                  for q in quarters}
        whole = None
        if all(m is not None for m in ms):
            net = float(sum(m.double() for m in ms).norm())
            whole = {"distance": net, "if_unrelated_spans": math.sqrt(sum(x * x for x in norms)),
                     "if_a_straight_line": sum(norms)}
        out["groups"][g] = {"elements": int(next(m for m in ms if m is not None).numel()),
                            "scatter_of_an_unrelated_cosine": 1.0 / math.sqrt(next(m for m in ms if m is not None).numel()),
                            "by_lag": by_lag, "far_pairs": parts, "between_eighths": blocks,
                            "by_lag_inside_quarters": inside, "whole_run": whole, "move_norms": norms}
        print(f"{g} ({out['groups'][g]['elements']} weights)")
        for lag in LAGS:
            print(f"  lag {lag:>2}: {show(by_lag[lag])}   Adam's average alone {alone[lag]:+.4f}")
        for name, cell in parts.items():
            print(f"  pairs {args.far} spans apart or more, {name}: {show(cell)}")
        print("  between eighths of the run: " + " / ".join(
            " ".join("  -   " if x is None else f"{x:+.3f}" for x in row) for row in blocks))
        if whole:
            print(f"  the whole run: {whole['distance']:.4f}; unrelated spans {whole['if_unrelated_spans']:.4f}, "
                  f"a straight line {whole['if_a_straight_line']:.4f}")
    if args.out:
        args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
