"""The steps of past rounds, lengthened to what a step should have been: the rest of each is laid on top of a round's own step.

    python lengthen.py BANK GRAD.pt FIRST:LAST:TIMES [FIRST:LAST:TIMES ...]                         (processor)

A line of rounds that took steps of one KL, and learns that they should have been TIMES as long, stands where it would have stood
once TIMES - 1 of each is added: a round's step still has the slope it had when it was taken (step_slopes.py). BANK holds what the
rounds' passes left (grad_NNNN.pt with its `step`); GRAD.pt is what the last one's pass left for the step tool, of the network
that all the others led to. A new file takes GRAD.pt's place; the bank's second name of the old one keeps the round's own.
"""
import os
import sys
from pathlib import Path

import torch


def main() -> None:
    bank, path = Path(sys.argv[1]), Path(sys.argv[2])
    kept = torch.load(path, map_location="cpu", weights_only=True)
    if "longer" in kept["natural"]:
        raise SystemExit("the steps are lengthened already")
    step, square, told = {n: d.double() for n, d in kept["step"].items()}, 0.0, []
    for part in sys.argv[3:]:
        first, last, times = part.split(":")
        for k in range(int(first), int(last) + 1):
            past = torch.load(bank / f"grad_{k:04d}.pt", map_location="cpu", weights_only=True)
            if set(past["step"]) != set(step):
                raise SystemExit(f"round {k}'s step is of other parameters")
            for n, d in past["step"].items():
                step[n] += (float(times) - 1) * d.double()
            square += (float(times) - 1) ** 2 * past["natural"]["read"]
        told.append([int(first), int(last), float(times)])
    if not all(bool(torch.isfinite(d).all()) for d in step.values()):
        raise SystemExit("a step is not finite")
    kept["step"] = {n: d.to(kept["step"][n].dtype) for n, d in step.items()}
    kept["natural"] = {**kept["natural"], "longer": square, "lengthened": told}
    part = path.with_suffix(".pt.part")
    torch.save(kept, part)
    os.replace(part, path)
    print(f"added to {path}: {told}, a KL of {square:.4f} as the rounds read their own")


if __name__ == "__main__":
    main()
