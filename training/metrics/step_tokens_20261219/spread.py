"""spread.py: the real error of a window's speed reading, read from windows
of one code whose true difference is nil (README.md, "How far the adjacent
blocks' figure holds").

    python training/metrics/step_tokens_20261219/spread.py <steps.csv> <step_flags.csv> <spread.json> \\
        [--code 698442d7] [--steps 3112-4210] [--end 4210] [--lags 5] [--window 100]

For the plain ratio and each model read (fit_seconds.py's), with twice the
RMS of the differences as the empirical two standard errors (windows of
100 steps below; of --window steps in general):
- placements: fit_seconds.py's adjacent blocks (each pair of adjacent
  100-step blocks, the model fitted on the set without the pair), for each
  of the 100 placements of the blocks, the last block ending at `end`,
  `end` - 1, ... `end` - 99;
- lags: the same for blocks L apart (L = 1 to --lags), at the placement
  ending at `end` and as the mean over the 100 placements;
- unrelated: each block's ratio, the model fitted on the set without it;
  their spread across blocks times 2 sqrt(2) is two standard errors of the
  difference of two windows that share none of the machine's drift;
- restarts: the 100 steps of the set before each start of a process inside
  it against the 100 from that start (departure 13's design: the last 100
  steps before a stop against the first 100 of the new process), the model
  fitted on the set without them.

A block of fewer than half a block's steps (the first, cut short by the
placement) is in the fits but in no pair. Only numpy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fit_seconds import (BLOCK, HEADLINE, Steps, blocks, difference, fit, load_steps,  # noqa: E402
                         ranges, window_ratio)

# The readings: the plain ratio, the run's session's adjustment, the hypothesis' model, the per-side form, and the
# hypothesis' model with the apply's time (a lead, README.md).
READINGS: Tuple[Tuple[str, str], ...] = (("plain", "none"), ("d+T", "none"), (HEADLINE, "none"),
                                         ("d+T+staged+Q", "none"), (HEADLINE, "apply"))


def _name(model: str, machine: str) -> str:
    return model if machine == "none" else f"{model} x {machine}"


def pair(s: Steps, m1: np.ndarray, m2: np.ndarray, model: str, machine: str) -> Tuple[float, float]:
    """(the second window against the first in %, its nominal standard error),
    the model fitted on the steps of `s` in neither window."""
    w1, w2 = s.take(m1), s.take(m2)
    if model == "plain":
        d = difference(window_ratio(w1.seconds, w1.decisions), window_ratio(w2.seconds, w2.decisions))
    else:
        f = fit(s.take(~(m1 | m2)), model, machine)
        d = difference(window_ratio(w1.seconds, f.predict(w1)), window_ratio(w2.seconds, f.predict(w2)))
    return d["pct"], d["se_pct"]


def block_ratio(s: Steps, m: np.ndarray, model: str, machine: str) -> float:
    w = s.take(m)
    if model == "plain":
        return window_ratio(w.seconds, w.decisions)[0]
    return window_ratio(w.seconds, fit(s.take(~m), model, machine).predict(w))[0]


def two_rms(d: Sequence[float]) -> Optional[float]:
    return float(2 * np.sqrt(np.mean(np.square(d)))) if len(d) else None


def mean_of(values: Sequence[Optional[float]]) -> Optional[float]:
    """The mean of the placements that have a value (a short set has no pair
    at a long lag for some placements)."""
    v = [x for x in values if x is not None]
    return float(np.mean(v)) if v else None


def full_blocks(s: Steps, end: int, size: int) -> List[np.ndarray]:
    return [m for m in blocks(s, end, size) if m.sum() >= size // 2]


def lag_differences(s: Steps, end: int, size: int, lag: int, model: str, machine: str) -> List[float]:
    bs = full_blocks(s, end, size)
    return [pair(s, bs[i], bs[i + lag], model, machine)[0] for i in range(len(bs) - lag)]


def unrelated(s: Steps, end: int, size: int, model: str, machine: str) -> Optional[float]:
    r = np.array([block_ratio(s, m, model, machine) for m in full_blocks(s, end, size)])
    if len(r) < 3:
        return None
    return float(100 * 2 * np.sqrt(2) * np.std(r / r.mean(), ddof=1))


def restarts(s: Steps, size: int, model: str, machine: str) -> List[Dict]:
    """The `size` steps before each process start inside `s` against the
    `size` from it (both whole), the model fitted on the rest of `s`."""
    out = []
    for i in np.flatnonzero(s.process_first > 0):
        if i < size or i + size > len(s):
            continue
        m1, m2 = np.zeros(len(s), bool), np.zeros(len(s), bool)
        m1[i - size:i] = True
        m2[i:i + size] = True
        pct, se = pair(s, m1, m2, model, machine)
        out.append({"start": int(s.step[i]), "before": [int(s.step[i - size]), int(s.step[i - 1])],
                    "after": [int(s.step[i]), int(s.step[i + size - 1])], "pct": pct, "nominal_se_pct": se})
    return out


def spread(s: Steps, end: int, lags: int, size: int = BLOCK) -> Dict:
    ends = list(range(end, end - size, -1))
    out: Dict = {"n": len(s), "end": end, "window": size, "readings": {}}
    for model, machine in READINGS:
        per_end = [{lag: lag_differences(s, e, size, lag, model, machine) for lag in range(1, lags + 1)}
                   for e in ends]
        adjacent = [two_rms(p[1]) for p in per_end]
        placed = [a for a in adjacent if a is not None]
        unrel = [unrelated(s, e, size, model, machine) for e in ends]
        out["readings"][_name(model, machine)] = {
            "adjacent_at_end": {"two_se_pct": adjacent[0], "pairs": len(per_end[0][1]),
                                "differences_pct": per_end[0][1]},
            "adjacent_over_placements": {"min": min(placed), "median": float(np.median(placed)),
                                         "max": max(placed), "by_end": dict(zip(ends, adjacent))},
            "lags": {lag: {"pairs_at_end": len(per_end[0][lag]), "two_se_pct_at_end": two_rms(per_end[0][lag]),
                           "two_se_pct_mean_over_placements": mean_of([two_rms(p[lag]) for p in per_end])}
                     for lag in range(1, lags + 1)},
            "unrelated": {"two_se_pct_at_end": unrel[0], "two_se_pct_mean_over_placements": mean_of(unrel)},
            "restarts": restarts(s, size, model, machine)}
    return out


def _f(x: Optional[float]) -> str:
    return "-" if x is None else f"{x:.2f}"


def _print(r: Dict) -> None:
    for name, x in r["readings"].items():
        lags = " ".join(f"L{k}:{_f(v['two_se_pct_at_end'])}/{_f(v['two_se_pct_mean_over_placements'])}"
                        for k, v in x["lags"].items())
        p = x["adjacent_over_placements"]
        print(f"{name:26s} adjacent {_f(x['adjacent_at_end']['two_se_pct'])} (placements {p['min']:.2f} to "
              f"{p['max']:.2f}, median {p['median']:.2f}) | lags at end/mean {lags} | unrelated "
              f"{_f(x['unrelated']['two_se_pct_at_end'])}/{_f(x['unrelated']['two_se_pct_mean_over_placements'])}")
        for t in x["restarts"]:
            print(f"    restart at {t['start']}: {t['before'][0]}-{t['before'][1]} -> {t['after'][0]}-{t['after'][1]} "
                  f"{t['pct']:+.2f} (nominal se {t['nominal_se_pct']:.2f})")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="The real error of a window's speed reading, from same-code windows.")
    ap.add_argument("table", type=Path)
    ap.add_argument("flags", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--code", default="698442d7")
    ap.add_argument("--steps", default="3112-4210")
    ap.add_argument("--end", type=int, help="the last block's last step (default: the set's last step)")
    ap.add_argument("--lags", type=int, default=5)
    ap.add_argument("--window", type=int, default=BLOCK, help="steps a window (default: departure 13's 100)")
    args = ap.parse_args(argv)
    s = load_steps(args.table, args.flags, args.code, *ranges(args.steps))
    result = {"code": args.code, "steps": args.steps,
              **spread(s, args.end or int(s.step.max()), args.lags, args.window)}
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    _print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
