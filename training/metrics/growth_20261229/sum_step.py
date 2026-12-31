"""sum_step.py SMALL.pt BANK OUT_BANK [--try] [--copies-in-queue] GAMES…: the natural step of the whole gradient in BANK/grad_0007.pt as the sum of its two
halves' own (BANK/grad_0007.halves.pt): F^-1 g = (n0 F^-1 g0 + n1 F^-1 g1) / n, so 20 products in place of 10. Its KL is read where the pass reads its own step's
(the first of the sets that `_natural` draws) and brought to the KL asked there, and read again on the checkpoint's own decisions in games that no product saw.
BANK/pi_0006.pt plays as SMALL does. Writes OUT_BANK/{grad_0007.pt,.json} for step_pm.py. Run from the tree whose pass made BANK."""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "tools")]
ELO = 347.4355855226014


def main():
    import torch
    import tools.eval_provenance as provenance
    import tools.pg_game_pass as gp
    from tools.turn_data import copies_in_queue_option, hold_the_mode
    from wesnoth_ai.host_copy import let_copies_run

    ap = argparse.ArgumentParser()
    ap.add_argument("small", type=Path)
    ap.add_argument("bank", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--try", dest="tiny", action="store_true")
    copies_in_queue_option(ap)
    ap.add_argument("games", type=Path, nargs="+")
    a = ap.parse_args()
    hold_the_mode(a)
    if a.copies_in_queue:
        let_copies_run()
    own, plain_sha = a.bank / "pi_0006.pt", provenance.file_sha256
    provenance.file_sha256 = lambda path, *x, **k: plain_sha(a.small if Path(path) == own else path, *x, **k)
    whole, halves = (
        torch.load(a.bank / f"grad_0007.{x}", map_location="cpu", weights_only=True) for x in ("pt", "halves.pt")
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    n = 1 if a.tiny else 8
    config = gp.GamePassConfig(
        workers=6,
        fp16=cuda,
        packed=True if cuda else None,
        lam=0.0,
        both_estimates=True,
        value_loss=False,
        streams=16,
        group_decisions=4096,
        turn_rows=6000,
        natural_kl=0.05,
        natural_products=10,
        natural_games=n,
    )
    begun = time.time()
    run = gp.GamePass(own, gp.game_records(a.games), device, config)
    print(len(run.lengths), "own sides,", len(run.others), "others,", round(time.time() - begun), "s", flush=True)
    drawn, pool = random.Random(run.checkpoint_sha256), []  # as `_natural` draws them
    for some in (run.others, run.lengths):
        some = sorted(g for g, k in some.items() if k > 0)
        drawn.shuffle(some)
        pool += some
    m = 2 * n
    used = {pool[i] for i in range(11 * m)}
    fresh = [g for g in pool if g not in used and g in run.lengths]
    if a.tiny:
        fresh.sort(key=lambda g: run.lengths[g])
        pool = fresh[:2]
        sets = {"the pass's": pool, "new 1": fresh[2:4]}
    else:
        sets = {"the pass's": pool[:m], **{f"new {i + 1}": fresh[i * m : (i + 1) * m] for i in range(4)}}
    run.loader.prefetch({g.file for of in sets.values() for g in of})
    readers = {name: run._curvature(of) for name, of in sets.items()}
    flat = next(iter(readers.values())).flat
    b = flat.vector(whole["total"])
    vec = {
        "whole": flat.vector(whole["step"]),
        "half 0": flat.vector(halves[0]["step"]),
        "half 1": flat.vector(halves[1]["step"]),
    }
    sides = [halves[h]["sides"] for h in (0, 1)]
    s = torch.zeros_like(b)
    for h in (0, 1):
        s.add_(
            vec[f"half {h}"],
            alpha=halves[h]["natural"]["slope"] / (2 * halves[h]["natural"]["kl"]) * sides[h] / sum(sides),
        )
    slope = float(torch.dot(b.double(), s.double()))
    vec["sum"] = s * (0.1 / slope) ** 0.5
    first = readers["the pass's"]
    for _ in range(2):
        read = first.kl(vec["sum"])
        vec["sum"] *= (0.05 / read) ** 0.5
        print("the sum's step read", read, "there, brought to 0.05", flush=True)
    for name, x in vec.items():
        kls = {r: c.kl(x) for r, c in readers.items()}
        tell = float(torch.dot(b.double(), x.double()))
        new = [k for r, k in kls.items() if r != "the pass's"]
        mean = sum(new) / len(new)
        print(
            f"{name}: the whole gradient along it {tell:.5f}, {tell * ELO / kls[chr(116) + 'he pass' + chr(39) + 's'] ** 0.5:.1f} Elo a root nat by the pass's reading, {tell * ELO / mean**0.5:.1f} on own decisions in new games; KL",
            {r: round(k, 5) for r, k in kls.items()},
            flush=True,
        )
    a.out.mkdir(parents=True, exist_ok=True)
    read = first.kl(vec["sum"])
    natural = {
        "kl": 0.05,
        "read": read,
        "slope": float(torch.dot(b.double(), vec["sum"].double())),
        "made": "the sum of the halves' steps",
    }
    torch.save(
        {
            **{k: whole[k] for k in ("names", "total", "norm", "game_sides")},
            "step": {k: v.clone() for k, v in flat.tensors(vec["sum"]).items()},
            "natural": natural,
        },
        a.out / "grad_0007.pt",
    )
    (a.out / "grad_0007.json").write_text(
        json.dumps({"natural": natural, "norm": whole["norm"], "game_sides": whole["game_sides"]}), encoding="utf-8"
    )
    if not (a.out / "pi_0006.pt").exists():
        os.link(own, a.out / "pi_0006.pt")
    print("DONE", natural, round(time.time() - begun), "s", flush=True)
    run.loader.close()


if __name__ == "__main__":
    main()
