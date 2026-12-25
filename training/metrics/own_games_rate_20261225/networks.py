"""The two networks of docs/own_games_rate_prereg_20261225.md: the network the trial round started from, with the
round's one step taken N times over (plus_N.pt), and taken back N times over (minus_N.pt).

    python networks.py <the trial's loop folder> <out folder> N
"""
import json
import math
import sys
from pathlib import Path

import torch

STATES = ("encoder_state", "model_state")


def main() -> int:
    torch.set_num_threads(1)
    trial, out, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    start, after = (torch.load(trial / f"round_{r}/pi.pt", map_location="cpu", weights_only=True) for r in ("0000", "0001"))
    step = {(s, k): after[s][k].double() - v.double() for s in STATES for k, v in start[s].items()}
    moved = sum(int((d != 0).sum()) for d in step.values())
    print(json.dumps({"weights moved": moved, "of": sum(d.numel() for d in step.values()),
                      "largest change of one weight": max(float(d.abs().max()) for d in step.values()),
                      "the step's length": math.sqrt(sum(float((d ** 2).sum()) for d in step.values()))}))
    out.mkdir(parents=True, exist_ok=True)
    start.pop("optimizer_state", None)
    for name, times in ((f"plus_{n}.pt", n), (f"minus_{n}.pt", -n)):
        states = {s: {k: (v.double() + times * step[s, k]).to(v.dtype) for k, v in start[s].items()} for s in STATES}
        torch.save({**start, **states}, out / name)
        print(out / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
