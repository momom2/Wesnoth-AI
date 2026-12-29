"""Two networks that differ from one of the line's by nothing but the noise of its own rounds' steps: what does a nat of it cost?

    python noise_of_steps.py BANK FIRST LAST NET.pt OUT KL                                          (processor)

The steps of rounds FIRST to LAST (an even number of them, as their passes left them in BANK) are added with signs in the
order + - - + - + + - + - - + ..., so that what they share, also what drifts evenly along the rounds, cancels and their noise
stays. The sum is scaled to KL a decision, by the KL that each step read; NET plus and minus it are OUT/plus.pt and
OUT/minus.pt, whose KL the card then reads (../natural_step_20261229/kl_card.py).
"""
import json
import sys
from pathlib import Path

import torch


def main() -> None:
    bank, first, last, net, out, asked = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), float(sys.argv[6])
    rounds = list(range(first, last + 1))
    signs = [1 - 2 * (bin(i).count("1") % 2) for i in range(len(rounds))]
    assert sum(signs) == 0, "a number of rounds whose signs add up to nothing"
    total, kl = {}, 0.0
    for k, sign in zip(rounds, signs):
        kept = torch.load(bank / f"grad_{k:04d}.pt", map_location="cpu", weights_only=True)
        kl += kept["natural"]["read"]
        for n, d in kept["step"].items():
            total[n] = total.get(n, 0) + sign * d.double()
    scale = (asked / kl) ** 0.5
    ck = torch.load(net, map_location="cpu", weights_only=True)
    out.mkdir(parents=True, exist_ok=True)
    for sign, name in ((1, "plus"), (-1, "minus")):
        new = {**ck, "model_state": dict(ck["model_state"]), "encoder_state": dict(ck["encoder_state"])}
        for n, d in total.items():
            where, _, key = n.partition(".")
            old = new[where + "_state"][key]
            new[where + "_state"][key] = (old.double() + sign * scale * d.reshape(old.shape)).to(old.dtype)
        torch.save(new, out / f"{name}.pt")
    (out / "noise.json").write_text(json.dumps({"net": str(net), "rounds": rounds, "signs": signs, "asked": asked, "scale": scale}) + "\n", encoding="utf-8")
    print(f"{len(rounds)} steps, {scale:.3f} times their signed sum, for a KL of {asked}")


if __name__ == "__main__":
    main()
