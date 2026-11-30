"""Whether successive rounds' gradients agree, read from Adam's saved state.

Adam's first moment m is the average of the last rounds' gradients g_k with
the weights w_k = (1 - b1) * b1**k (k rounds back). So

    |m|**2 = sum_k w_k**2 |g_k|**2 + sum_{j != k} w_j w_k g_j . g_k.

With every round's |g_k| known from its step's record, what is left over is
the cross term, and its share of what it would be if all the gradients
pointed one way is the mean cosine between two different rounds' gradients
(weighted by w_j w_k |g_j| |g_k|): "agreement" below. At 0 the rounds are
unrelated, at 1 they push the same way. Under Adam a group's step grows when
its rounds agree, whatever the size of their gradients.

    python -I -X utf8 adam_agreement.py --out X.json <run dir> <round> [<round> ...]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from wesnoth_ai.param_groups import group_of  # noqa: E402  (after the path bootstrap)

GROUPS = ("value_head", "trunk", "encoder")
# b1**64 is 0.1%: the rounds further back weigh nothing in m.
ROUNDS_BACK = 64


def step_record(run: Path, round_number: int) -> dict:
    return json.loads((run / f"round_{round_number:04d}" / "pi.step.json").read_text(encoding="utf-8"))


def first_moment_norms(run: Path, round_number: int) -> dict:
    """|m| per group at the round, from its adam.pt."""
    saved = torch.load(run / f"round_{round_number:04d}" / "adam.pt", map_location="cpu", weights_only=True)
    states = saved["optimizer"]["state"]
    squares: dict = {}
    for index, name in enumerate(saved["names"]):
        state = states.get(index)
        if state is None:
            continue
        group = group_of(name)
        squares[group] = squares.get(group, 0.0) + float(state["exp_avg"].double().pow(2).sum())
    return {group: math.sqrt(total) for group, total in squares.items()}


def agreement(run: Path, round_number: int) -> dict:
    record = step_record(run, round_number)
    beta1 = float(record["betas"][0])
    moments = first_moment_norms(run, round_number)
    back = [step_record(run, round_number - k) for k in range(ROUNDS_BACK)]
    row = {"round": round_number, "groups": {}}
    for group in GROUPS:
        norms = [float(r["grad_norms"][group]) for r in back]
        weights = [(1.0 - beta1) * beta1 ** k for k in range(ROUNDS_BACK)]
        own = sum((w * g) ** 2 for w, g in zip(weights, norms))
        aligned = sum(w * g for w, g in zip(weights, norms)) ** 2
        moment = moments[group]
        row["groups"][group] = {
            "first_moment_norm": moment,
            "if_unrelated": math.sqrt(own),
            "if_aligned": math.sqrt(aligned),
            "agreement": (moment ** 2 - own) / (aligned - own),
            "gradient_norm_last_16": sum(norms[:16]) / 16,
            "update_norm": float(record["update_norms"][group]),
        }
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("rounds", nargs="+", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rows = [agreement(args.run, r) for r in args.rounds]
    for row in rows:
        for group, cell in row["groups"].items():
            print(f"round {row['round']:4d}  {group:11s} |m| {cell['first_moment_norm']:7.3f}  "
                  f"unrelated {cell['if_unrelated']:7.3f}  aligned {cell['if_aligned']:7.3f}  "
                  f"agreement {cell['agreement']:+.3f}  gradient {cell['gradient_norm_last_16']:6.2f}  "
                  f"update {cell['update_norm']:.5f}")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
