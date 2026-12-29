"""The steps of the line's two lessons, read by the old loop's gradients.

    python by_past.py [FIRST_ROUND_WITH_THE_CRITIC=11] [LAST=0]                                     (processor)

The old loop's lesson (rounds 16 to 1,040, 128 games each, lambda 0.99 over the side's own estimate) leaned on the estimates
least: about a twenty-fifth of its square is their error. Its gradients are out of date, but alike for all of this line's steps,
and none of these had a part in them. So the ratio of what the steps of two lessons gain by them says which has more truth in it
for its length. `past_parts.pt`: per block of parameters the evidence of five stretches of rounds, four of the old loop's and the
self-play test's first 16. Its scale is one to a stretch, so only ratios are told; an error is the steps' own spread.
"""
import sys
from pathlib import Path

import numpy as np
import psutil
import torch

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
sys.path[:0] = [str(HERE), str(TREE / "training/metrics/natural_step_20261229"), str(TREE), str(TREE / "tools")]
from recycle import Blocks  # noqa: E402
from step_slopes import RUNS, network, rounds_of, square  # noqa: E402

PARTS = ("old loop 16-320", "320-608", "624-832", "832-1040", "test 1-16")


def main() -> None:
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(3)
    first_new, last = int(sys.argv[1]) if len(sys.argv) > 1 else 11, int(sys.argv[2]) if len(sys.argv) > 2 else 0
    past = Blocks(RUNS / "natural_step_20261229/fisher_all32.pt")
    parts = torch.load(RUNS / "natural_step_20261229/past_parts.pt", map_location="cpu", weights_only=True)
    told = torch.stack([past.flat([x[i] for x in parts]).double() for i in range(len(parts[0]))])
    rows = []
    for lesson, name, p in rounds_of(first_new):
        line, k = name.split()
        if line == "test" or line == "line" and last and int(k) > last:
            continue
        kept = torch.load(p, map_location="cpu", weights_only=True)
        if "step" in kept and "span" not in kept["natural"]:
            d = past.of(kept["step"])
        else:
            a = RUNS / "small_natural/round_0032/pi.pt" if int(k) == 33 else p.with_name(f"pi_{int(k) - 1:04d}.pt")
            d = network(p.with_name(f"pi_{int(k):04d}.pt"), past) - network(a, past)
        rows.append((lesson, name, (told @ d.double() / square(past, d) ** 0.5).tolist()))      # for its length by the metric
    s = np.array([r[2] for r in rows])
    old, new = (np.array([r[0] == w for r in rows]) for w in ("old", "new"))
    size = np.abs(s[old].mean(0))
    print(f"{old.sum()} steps of the old lesson, {new.sum()} with the critic; the old ones' mean is 1 for each stretch")
    everything = [*((PARTS[i], np.eye(len(PARTS))[i]) for i in range(len(PARTS)))]
    everything.append(("the old loop's four", np.array([1, 1, 1, 1, 0.0])))
    for name, w in everything:
        # the stretches are sums of evidence, gradients over their noise, so they add up as they are
        x = s @ w
        a, b = x[old], x[new]
        m, n, em, en = a.mean(), b.mean(), a.std(ddof=1) / len(a) ** 0.5, b.std(ddof=1) / len(b) ** 0.5
        # the noise of a stretch is the same size for every step: pool the spread
        pooled = np.sqrt((a.var(ddof=1) * (len(a) - 1) + b.var(ddof=1) * (len(b) - 1)) / (len(a) + len(b) - 2))
        em, en = pooled / len(a) ** 0.5, pooled / len(b) ** 0.5
        print(f"  {name:22s} old +1.00 ± {em / abs(m):.2f}   with the critic {n / m:+.2f} ± {en / abs(m):.2f}   apart {(n - m) / np.hypot(em, en):+.1f} errors"
              f"{'' if m > 0 else '   (the old ones lose by it)'}")
    print("size", size.round(3))


if __name__ == "__main__":
    main()
