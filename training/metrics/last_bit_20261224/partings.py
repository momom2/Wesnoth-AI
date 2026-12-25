"""When do two takings of a stretch of steps, from one save, first give other losses, if the rounding of one row's
gradient is all that differs between them?

Two takings of encoder.end_turn_token under Adam in float32, from its kept weights. The second's gradient is the
first's plus the card's noise: HIT of the 1,024 elements moved by NOISE of rms, in the mean gradient, as two takes of
one group read (training/metrics/pause_f_20261219/README.md, "Its reading, by its rule"). The network reads the row
only as its float32 sum with END_TURN's row of token_kind_embed, which gets the same gradient and does not differ. As
long as no element of that sum differs, the losses are the same to the bit; once one does, about one decision in ninety
changes (last_bit.py single), so the step's losses part.

Not known is the row's own gradient: its rms SIZE, and the root of Adam's second moment as a multiple of it (ROOT_V).
So each pair of them is weighed by what the logs show of stretches taken twice: at how many of the steps before a
parting the encoder's squared update differs between the takings, and by how much. This is done twice: by every stretch,
and by those that did not part, which the parting to be judged has no say in.

    python partings.py --net LEGS/step_008000/pi.pt --run TEACHING --out partings.json
"""
import argparse
import json
import os
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--net", type=Path, required=True)
ap.add_argument("--run", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--pairs", type=int, default=400, help="pairs of takings a setting")
a = ap.parse_args()
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np  # noqa: E402  the threads' number comes first
import psutil  # noqa: E402
import torch  # noqa: E402

psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
F = np.float32
LR, B1, B2, EPS = 1e-4, 0.9, 0.999, 1e-8        # the teaching's Adam
END_TURN = 4                                    # wesnoth_ai/model_output.py, TokenKind
NOISE, HITS = 3.3e-12, (33, 65)
SIZES, ROOT_VS = (3e-6, 5e-6, 1e-5, 2e-5, 3e-5, 6e-5, 1e-4), (1.0, 1.6, 2.5)
STEPS, WARM, SEEN = 17, 40, 1.5e-19             # SEEN: the smallest difference the logs' float64 shows
WITHIN = (4, 11, 16)                            # steps after the save's first: 11 is step 8,241, 16 its stretch's last
# Steps 2,475 to 2,490 on 2026-12-16, the second taking and the third, which came out the same (departure 11 in
# docs/large_network_prereg_20261204.md; the takings' files are outside the repository).
DECEMBER_16 = {"steps": list(range(2475, 2491)), "parts": False,
               "apart": [0, 0, 0, 0, 4.5e-16, 0, 0, 1.6e-19, 1.3e-17, 0, 5.3e-16, 0, 2.8e-16, 0, 0, 3.0e-18]}


def find(d, name):
    for k, v in d.items():
        got = find(v, name) if isinstance(v, dict) else v if k.endswith(name) and hasattr(v, "shape") else None
        if got is not None:
            return got
    return None


net = torch.load(a.net, map_location="cpu", weights_only=True, mmap=True)
ROW = find(net, "end_turn_token").clone().numpy().reshape(-1).astype(F)
KIND = find(net, "token_kind_embed.weight")[END_TURN].clone().numpy().astype(F)


def adam(w, m, v, g, t):
    m += (g - m) * F(1 - B1)
    v *= F(B2)
    v += F(1 - B2) * g * g
    return w - F(LR / (1 - B1 ** t)) * (m / (np.sqrt(v) / F((1 - B2 ** t) ** 0.5) + F(EPS)))


def takings(size, root_v, hit):
    """For each pair: the first step whose forward reads another sum (99: none), the logged updates' differences."""
    rng = np.random.default_rng(20261224)
    shape, each = (a.pairs, 1024), (size * np.exp(rng.normal(0, 0.5, 1024))).astype(F)
    m, v = np.zeros(shape, F), np.broadcast_to((root_v * each) ** 2, shape).astype(F)
    for _ in range(WARM):                       # the moments of a run under way
        m += ((rng.standard_normal(shape) * each).astype(F) - m) * F(1 - B1)
    one, two, kind = ([np.broadcast_to(w, shape).copy(), m.copy(), v.copy()] for w in (ROW, ROW, KIND))
    other, apart = np.zeros((STEPS + 1, a.pairs), bool), np.zeros((STEPS, a.pairs))
    for s in range(STEPS):
        g = (rng.standard_normal(shape) * each).astype(F)
        g2 = (g + np.where(rng.random(shape) < hit / 1024, rng.standard_normal(shape) * NOISE, 0.0)).astype(F)
        before = one[0], two[0]
        one[0], two[0], kind[0] = (adam(*x, y, 8230 + s) for x, y in ((one, g), (two, g2), (kind, g)))
        squares = [((x[0].astype(np.float64) - b) ** 2).sum(1) for x, b in zip((one, two), before)]
        apart[s] = np.abs(squares[0] - squares[1])
        other[s + 1] = (one[0] + kind[0] != two[0] + kind[0]).any(1)
    return np.where(other.any(0), other.argmax(0), 99), np.where(apart > SEEN, apart, 0.0)


def logged():
    """The run's stretches taken twice in the faster mode: for each, the difference of the encoder's squared update at
    its steps before the losses part, and whether they part."""
    def rows(name):
        return [json.loads(x) for x in (a.run / name).read_text(encoding="utf-8").splitlines() if x.strip()]
    now, out = {r["step"]: r for r in rows("log.jsonl")}, {}
    for r in sorted(rows("log.retaken.jsonl"), key=lambda r: r["step"]):
        out.setdefault(r["retaken"]["time"], []).append((r, now[r["step"]]))
    for key, pairs in out.items():
        same = next((i for i, (o, n) in enumerate(pairs) if o["teacher_kl"] != n["teacher_kl"]), len(pairs))
        out[key] = {"steps": [o["step"] for o, _ in pairs[:same]], "parts": same < len(pairs), "apart": [
            abs(o["update_norms"]["encoder"] ** 2 - n["update_norms"]["encoder"] ** 2) for o, n in pairs[:same]]}
    return list(out.values())


def weigh(stretches, apart):
    """How likely a setting makes these stretches' differences: how often one shows, and how large it is where it does."""
    seen, logs, weight = apart > 0, np.log10(apart[apart > 0]), 1.0
    for s in stretches:
        n = len(s["steps"])
        weight *= float((seen[:n].sum(0) == sum(x > SEEN for x in s["apart"])).mean())
        for x in s["apart"]:
            if x > SEEN:
                weight *= float((np.abs(logs - np.log10(x)) < 0.5).mean())
    return weight


stretches, result = logged() + [DECEMBER_16], []
for s in stretches:
    print(f"steps {s['steps'][0]} to {s['steps'][-1]}: the encoder's squared update apart at "
          f"{sum(x > SEEN for x in s['apart'])} of {len(s['steps'])}" + (", then the losses part" if s["parts"] else ""))
for size in SIZES:
    for root_v in ROOT_VS:
        for hit in HITS:
            first, apart = takings(size, root_v, hit)
            result.append({"size": size, "root_v": root_v, "hit": hit, "every": weigh(stretches, apart),
                           "unparted": weigh([s for s in stretches if not s["parts"]], apart),
                           "by_step": {n: float((first <= n).mean()) for n in WITHIN}})
means = {}
for by, what in (("every", "every stretch"), ("unparted", "the stretches that did not part")):
    total = sum(r[by] for r in result)
    for r in result:
        r[by] /= total
    means[by] = {n: sum(r[by] * r["by_step"][n] for r in result) for n in WITHIN}
    print(f"two takings' losses part, over the settings weighed by {what}:")
    for n, mean in means[by].items():
        ranked, w = zip(*sorted((r["by_step"][n], r[by]) for r in result))
        low, high = (ranked[min(int(np.searchsorted(np.cumsum(w), q)), len(w) - 1)] for q in (0.1, 0.9))
        print(f"  within {n} steps after the save's first: chance {mean:.2f} (a tenth of the weight lies under {low:.2f}, a tenth over {high:.2f})")
a.out.write_text(json.dumps({"stretches": stretches, "chance": means, "settings": result}, indent=1) + "\n", encoding="utf-8")
