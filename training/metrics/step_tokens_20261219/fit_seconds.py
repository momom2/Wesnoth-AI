"""fit_seconds.py: a teaching step's `seconds` fitted on its size and on the
packed trunk's tokens of its time steps, and the speed reading of a window
adjusted by the fit (README.md, "The fit").

    python training/metrics/step_tokens_20261219/fit_seconds.py flags <teaching folder> <step_flags.csv>
    python training/metrics/step_tokens_20261219/fit_seconds.py fit <steps.csv> <step_flags.csv> <fit.json> \
        [--code 698442d7] [--steps 3112-4210]
    python training/metrics/step_tokens_20261219/fit_seconds.py compare <steps.csv> <step_flags.csv> \
        --fit 3112-4010 --windows 4011-4210 4211-4410 [--fit-code 698442d7] [--out <json>]
    python training/metrics/step_tokens_20261219/fit_seconds.py drift <steps.csv> <step_flags.csv> <drift.json> \
        [--sets 698442d7:3112-4210 b4717c21:4211-4410 1dc38da7:2505-3089]

- flags: each logged step's process of the tool, its code and wait mode (the
  runner's leg line for that process in runner.log), its place in the
  process, whether a held-out probe ran just before it (outside its
  `seconds`), whether its group's gradient overflowed and was run again
  (inside its `seconds`: tools/pg_game_pass.py, `_group_gradient`), and its
  row's `apply_seconds`, `others_mb`, `own_mb` and hour of the day;
- fit: the models below on the steps of one code, in sample and out of
  sample (k-fold by 100-step blocks; fitted on a block, tested on the next),
  and the speed readings of adjacent same-code blocks, whose true
  difference is nil;
- compare: the speed reading of two windows, plain and adjusted, the model
  fitted on a range of one code that holds neither window;
- drift: the headline model's relative residual through time on each code's
  steps, its correlation with the row's readings of the machine (the
  apply's time, the card's memory, the hour), and each process's first 100
  steps against its next 100.

How far apart two windows may be read by the adjacent blocks' figure is
spread.py's (block placements, blocks further apart, windows split by a
restart).

Only numpy: no torch, nothing on the card.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

STAMP = r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)"
START = re.compile(rf"^==== {STAMP} (.*)$")
STEP = re.compile(rf"^{STAMP},\d+ pg_teach INFO step (\d+): ")
OVERFLOW = re.compile(rf"^{STAMP},\d+ pg_game_pass INFO a group's gradient overflowed")
PROBE = re.compile(rf"^{STAMP},\d+ pg_teach INFO probe at step (\d+):")
LEG = re.compile(rf"^{STAMP} leg to step \d+: scripts/teach_local\.py .*\(cut at [^;]*; code ([0-9a-f]+)(\+dirty)?, "
                 r"(copies waited for|serialized)\)\s*$")
COPIES = "copies waited for"
# A leg's line in runner.log and its process's start line in teach.log carry the same second (both written at the
# runner's launch); a few seconds of slack.
LAUNCH_SLACK_S = 5
# A step's row in log.jsonl is written just before its line in teach.log.
ROW_SLACK_S = 5
BLOCK = 100            # steps a window, as departures 11 to 13 read them


@dataclass
class StepFlags:
    step: int
    process: str           # the start time of the tool's process that took the step of record
    ordinal: int           # 1 for the process's first step
    code: str
    mode: str              # "copies waited for", "serialized", or "" when no leg line names the process
    after_probe: bool
    overflow: bool
    apply_seconds: float
    teach_log_time: str
    others_mb: float = float("nan")     # the row's: the card's memory the other programs held (nan: no reading)
    own_mb: float = float("nan")        # the row's: the card's memory the tool's process held
    hour: float = float("nan")          # the row's time, in hours since midnight


def _seconds(stamp: str) -> int:
    return int(datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").timestamp())


def _number(v) -> float:
    return float("nan") if v is None else float(v)


def read_jsonl(path: Path) -> List[Dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def legs(runner_log: Path) -> List[Tuple[int, str, str]]:
    """(launch time, code, mode) of each leg's launch of the tool."""
    out = []
    for line in runner_log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = LEG.match(line)
        if m:
            out.append((_seconds(m.group(1)), m.group(2) + (m.group(3) or ""), m.group(4)))
    return out


def step_flags(teaching: Path) -> List[StepFlags]:
    """Each step of record's flags, from teach.log, runner.log and log.jsonl.
    A step taken again after a restart has a line in teach.log for each
    taking; the last is the row's (held to the row's time)."""
    launches = legs(teaching / "runner.log")
    rows = {int(r["step"]): r for r in read_jsonl(teaching / "log.jsonl")}
    last: Dict[int, StepFlags] = {}
    process, ordinal, code, mode = "", 0, "", ""
    probe = overflow = False
    for line in (teaching / "teach.log").read_text(encoding="utf-8", errors="replace").splitlines():
        m = START.match(line)
        if m:
            process, ordinal, probe, overflow = m.group(1), 0, False, False
            t = _seconds(process)
            near = sorted((abs(t - lt), c, md) for lt, c, md in launches if abs(t - lt) <= LAUNCH_SLACK_S)
            code, mode = (near[0][1], near[0][2]) if near else ("", "")
            if near and (mode == COPIES) != ("--wait-copies-only" in m.group(2)):
                raise SystemExit(f"process {process}: runner.log says {mode!r}, its command line disagrees")
            continue
        if OVERFLOW.match(line):
            overflow = True
            continue
        if PROBE.match(line):
            probe = True
            continue
        m = STEP.match(line)
        if m:
            ordinal += 1
            k = int(m.group(2))
            last[k] = StepFlags(k, process, ordinal, code, mode, probe, overflow, 0.0, m.group(1))
            probe = overflow = False
    out = []
    for k in sorted(rows):
        f = last.get(k)
        if f is None:
            raise SystemExit(f"step {k}: no line in teach.log")
        if abs(_seconds(f.teach_log_time) - _seconds(rows[k]["time"])) > ROW_SLACK_S:
            raise SystemExit(f"step {k}: teach.log's last line at {f.teach_log_time}, the row at {rows[k]['time']}")
        f.apply_seconds = float(rows[k].get("apply_seconds") or 0.0)
        f.others_mb, f.own_mb = _number(rows[k].get("others_mb")), _number(rows[k].get("own_mb"))
        t = datetime.strptime(rows[k]["time"], "%Y-%m-%d %H:%M:%S")
        f.hour = t.hour + t.minute / 60 + t.second / 3600
        out.append(f)
    return out


def write_flags(teaching: Path, out: Path, flags: Optional[List[StepFlags]] = None) -> int:
    flags = step_flags(teaching) if flags is None else flags
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[x.name for x in fields(StepFlags)])
        w.writeheader()
        for s in flags:
            w.writerow(asdict(s))
    print(f"{len(flags)} steps written to {out}")
    return 0


# ---------------------------------------------------------------------------
# The steps and the models
# ---------------------------------------------------------------------------

@dataclass
class Steps:
    """The steps of a selection, as arrays."""
    step: np.ndarray
    seconds: np.ndarray
    decisions: np.ndarray
    time_steps: np.ndarray
    tokens_sum: np.ndarray
    tokens_sq_sum: np.ndarray
    staged_sum: np.ndarray
    side_sq_sum: np.ndarray
    rows_longest_sq_sum: np.ndarray
    chunk_first: np.ndarray
    process_first: np.ndarray
    after_probe: np.ndarray
    overflow: np.ndarray
    apply_seconds: np.ndarray
    others_mb: np.ndarray
    own_mb: np.ndarray
    hour: np.ndarray

    def take(self, mask: np.ndarray) -> "Steps":
        return Steps(**{f.name: getattr(self, f.name)[mask] for f in fields(Steps)})

    def __len__(self) -> int:
        return len(self.step)


def _truth(v) -> bool:
    return str(v).strip().lower() == "true"


def load_steps(table: Path, flags: Path, code: Optional[str], first: int, last: int) -> Steps:
    """The steps of `code` (None: any) from `first` to `last` whose run of the
    tool waited for copies only (departure 13's rule: runner.log names its
    run "copies waited for"; the runner runs serialized while LAUNCH_WAIT
    stands), with their layers kept together and their count agreeing with
    their row."""
    fl = {}
    with open(flags, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fl[int(r["step"])] = r
    cols: Dict[str, list] = {f.name: [] for f in fields(Steps)}
    with open(table, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = int(r["step"])
            g = fl.get(k)
            if g is None or not (first <= k <= last) or (code is not None and g["code"] != code):
                continue
            if g["mode"] != COPIES or not _truth(r["layers_together"]) or not _truth(r["agrees"]):
                continue
            cols["step"].append(k)
            cols["seconds"].append(float(r["seconds_logged"]))
            for name in ("decisions", "time_steps", "tokens_sum", "tokens_sq_sum", "staged_sum", "side_sq_sum",
                         "rows_longest_sq_sum"):
                cols[name].append(float(r[name]))
            cols["chunk_first"].append(float(int(r["group"]) == 0))
            cols["process_first"].append(float(int(g["ordinal"]) == 1))
            cols["after_probe"].append(float(_truth(g["after_probe"])))
            cols["overflow"].append(float(_truth(g["overflow"])))
            for name in ("apply_seconds", "others_mb", "own_mb", "hour"):
                cols[name].append(float(g.get(name) or "nan"))
    return Steps(**{k: np.asarray(v) for k, v in cols.items()})


# Each model's columns (an intercept is added unless it is the plain ratio).
MODELS: Dict[str, Tuple[str, ...]] = {
    "ratio": ("decisions",),                                        # departure 11's: seconds = R x decisions
    "d+T": ("decisions", "time_steps"),                             # the run's session's adjustment
    "d+T+S1+S2": ("decisions", "time_steps", "tokens_sum", "tokens_sq_sum"),   # the hypothesis as stated
    "d+T+staged+Q": ("decisions", "time_steps", "staged_sum", "side_sq_sum"),  # the attention per side
    "d+T+staged+Q+L": ("decisions", "time_steps", "staged_sum", "side_sq_sum", "rows_longest_sq_sum"),
    "d+T+staged+Q+flags": ("decisions", "time_steps", "staged_sum", "side_sq_sum", "chunk_first",
                           "process_first", "after_probe"),
}
HEADLINE = "d+T+S1+S2"
# The machine's speed, read from a row field of each step: "none"; "apply", the apply's own time (`apply_seconds`:
# the same Adam step over the same weights every step), valid between two windows only where the apply's code is the
# same in both (README.md, "The machine variants"); "others_mb", "own_mb" and "hour", the other row readings tried
# against it. A median over each window ("apply-window") was dropped: its slope, fitted on the nine or ten block
# medians a fit held, was unstable (README.md).
MACHINE = ("none", "apply", "others_mb", "own_mb", "hour")


@dataclass
class Fit:
    model: str
    machine: str
    coef: np.ndarray
    scale: np.ndarray
    speed: Tuple[float, float]           # seconds x (1 + a + b x): (a, b)

    def base(self, s: Steps) -> np.ndarray:
        """The model's seconds; a step whose gradient overflowed ran its group
        twice, both runs inside its `seconds`, so twice."""
        return (design(s, self.model) / self.scale @ self.coef) * (1.0 + s.overflow)

    def predict(self, s: Steps) -> np.ndarray:
        """Predicted seconds of `s`, times the machine's speed as its row
        field reads it."""
        p = self.base(s)
        if self.machine == "none":
            return p
        a, b = self.speed
        return p * (1.0 + a + b * machine_reading(s, self.machine))


def design(s: Steps, model: str) -> np.ndarray:
    cols = [getattr(s, c) for c in MODELS[model]]
    if model != "ratio":
        cols = [np.ones(len(s))] + cols
    return np.column_stack(cols)


def machine_reading(s: Steps, machine: str) -> np.ndarray:
    x = {"apply": s.apply_seconds, "others_mb": s.others_mb, "own_mb": s.own_mb, "hour": s.hour}[machine]
    x = x.astype(float)
    if np.isnan(x).any():
        raise ValueError(f"{int(np.isnan(x).sum())} steps have no {machine} reading")
    return x


def fit(s: Steps, model: str, machine: str = "none") -> Fit:
    """Least squares on the steps whose gradient did not overflow; with a
    machine reading, the steps' relative residuals are then fitted on it."""
    keep = s.overflow == 0
    X = design(s, model)[keep]
    scale = np.abs(X).max(axis=0)
    scale[scale == 0] = 1.0
    coef, *_ = np.linalg.lstsq(X / scale, s.seconds[keep], rcond=None)
    f = Fit(model, machine, coef, scale, (0.0, 0.0))
    if machine != "none":
        rel = s.seconds / f.base(s) - 1.0
        x = machine_reading(s, machine)[keep]
        x0 = float(x.mean())                       # centred: a reading in thousands of MB conditions badly
        b, a = np.polyfit(x - x0, rel[keep], 1)
        f.speed = (float(a - b * x0), float(b))
    return f


def in_sample(s: Steps, model: str, machine: str) -> Dict:
    f = fit(s, model, machine)
    keep = s.overflow == 0
    pred = f.predict(s)
    y, e = s.seconds[keep], (s.seconds - pred)[keep]
    p = design(s, model).shape[1] + (2 if machine != "none" else 0)
    sd = float(np.sqrt((e ** 2).sum() / (len(e) - p)))
    names = (["1"] if model != "ratio" else []) + list(MODELS[model])
    return {"n": int(keep.sum()), "params": p, "r2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "resid_sd_s": sd, "resid_sd_pct_of_mean": 100 * sd / float(y.mean()), "mean_seconds": float(y.mean()),
            "resid_lag1_autocorr": float(np.corrcoef(e[:-1], e[1:])[0, 1]),
            "coef": dict(zip(names, (f.coef / f.scale).tolist())), "speed": list(f.speed)}


# ---------------------------------------------------------------------------
# The speed reading of a window
# ---------------------------------------------------------------------------

def window_ratio(seconds: np.ndarray, expected: np.ndarray) -> Tuple[float, float]:
    """A = sum(seconds) / sum(expected) and its standard error,
    sqrt(sum((s_i - A e_i)^2) / (n (n - 1))) / mean(e): departure 11's
    estimator when `expected` is the decisions, the adjusted one when it is
    a fit's prediction. It takes the steps as independent."""
    n = len(seconds)
    a = float(seconds.sum() / expected.sum())
    se = float(np.sqrt(((seconds - a * expected) ** 2).sum() / (n * (n - 1))) / expected.mean())
    return a, se


def difference(w1: Tuple[float, float], w2: Tuple[float, float]) -> Dict:
    """The second window against the first, in % of the first: (A2 / A1 - 1)
    and its standard error from the two relative errors in quadrature."""
    (a1, s1), (a2, s2) = w1, w2
    rel = float(np.hypot(s1 / a1, s2 / a2))
    return {"pct": 100 * (a2 / a1 - 1), "se_pct": 100 * rel * a2 / a1}


def reading(train: Steps, windows: Sequence[Steps], model: str, machine: str) -> Dict:
    """Plain and adjusted readings of each window, and the second against the first."""
    f = fit(train, model, machine)
    out: Dict = {"model": model, "machine": machine, "fit_n": int((train.overflow == 0).sum()), "windows": []}
    plain, adjusted = [], []
    for w in windows:
        p = window_ratio(w.seconds, w.decisions)
        a = window_ratio(w.seconds, f.predict(w))
        plain.append(p)
        adjusted.append(a)
        out["windows"].append({"first": int(w.step.min()), "last": int(w.step.max()), "n": len(w),
                               "overflow_steps": [int(k) for k in w.step[w.overflow > 0]],
                               "plain_ms_a_decision": 1000 * p[0], "plain_se_ms": 1000 * p[1],
                               "adjusted": a[0], "adjusted_se": a[1],
                               "apply_median_s": float(np.median(w.apply_seconds))})
    if len(windows) == 2:
        out["plain"] = difference(*plain)
        out["adjusted"] = difference(*adjusted)
        keep = [w.overflow == 0 for w in windows]
        out["plain_without_overflow"] = difference(*[window_ratio(w.seconds[k], w.decisions[k])
                                                     for w, k in zip(windows, keep)])
    return out


# ---------------------------------------------------------------------------
# Out of sample, on the steps of one code
# ---------------------------------------------------------------------------

def blocks(s: Steps, end: int, size: int = BLOCK) -> List[np.ndarray]:
    """Masks of 100-step blocks (`size`) counted back from step `end`:
    (end - 100, end], (end - 200, end - 100], ... down to the first step held
    (its block may be short), in step order. From end 4,210 the two windows
    of one code that departure 13 cites (4,011 to 4,110 and 4,111 to 4,210)
    are blocks."""
    out, hi = [], end
    while hi >= s.step.min():
        m = (s.step > hi - size) & (s.step <= hi)
        if m.any():
            out.append(m)
        hi -= size
    return out[::-1]


def _oos_errors(f: Fit, t: Steps) -> Tuple[np.ndarray, np.ndarray]:
    keep = t.overflow == 0
    return (t.seconds - f.predict(t))[keep], t.seconds[keep]


def _r2(e: np.ndarray, y: np.ndarray) -> float:
    return float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum())


def out_of_sample(s: Steps, end: int, model: str, machine: str) -> Dict:
    bs = blocks(s, end)
    # k-fold by blocks: each block predicted by the fit on the others (a block as one window)
    pairs_e = [_oos_errors(fit(s.take(~m), model, machine), s.take(m)) for m in bs]
    e, y = np.concatenate([p[0] for p in pairs_e]), np.concatenate([p[1] for p in pairs_e])
    rmse = float(np.sqrt((e ** 2).mean()))
    kfold = {"r2": _r2(e, y), "rmse_s": rmse, "rmse_pct_of_mean": 100 * rmse / float(y.mean())}
    # fitted on one block, tested on the next
    nxt = []
    for m1, m2 in zip(bs, bs[1:]):
        ee, yy = _oos_errors(fit(s.take(m1), model, machine), s.take(m2))
        nxt.append({"r2": _r2(ee, yy), "rmse_pct_of_mean": 100 * float(np.sqrt((ee ** 2).mean()) / yy.mean()),
                    "bias_pct": 100 * float(ee.sum() / yy.sum())})
    # the speed reading of adjacent blocks, the fit made on the other blocks
    pairs = []
    for m1, m2 in zip(bs, bs[1:]):
        f = fit(s.take(~(m1 | m2)), model, machine)
        w1, w2 = s.take(m1), s.take(m2)
        pairs.append({"first": [int(w1.step.min()), int(w1.step.max())],
                      "second": [int(w2.step.min()), int(w2.step.max())],
                      "adjusted": difference(window_ratio(w1.seconds, f.predict(w1)),
                                             window_ratio(w2.seconds, f.predict(w2))),
                      "plain": difference(window_ratio(w1.seconds, w1.decisions),
                                          window_ratio(w2.seconds, w2.decisions))})
    summary = {}
    for kind in ("adjusted", "plain"):
        d = np.array([p[kind]["pct"] for p in pairs])
        se = np.array([p[kind]["se_pct"] for p in pairs])
        rms = float(np.sqrt((d ** 2).mean()))
        summary[kind] = {"pairs": len(d), "nominal_two_se_pct": float(2 * np.sqrt((se ** 2).mean())),
                         "rms_difference_pct": rms, "empirical_two_se_pct": 2 * rms,
                         "rms_z": float(np.sqrt(((d / se) ** 2).mean())), "mean_difference_pct": float(d.mean())}
    return {"in_sample": in_sample(s, model, machine), "kfold_blocks": kfold,
            "fit_one_test_next": {"pairs": len(nxt), "mean_r2": float(np.mean([x["r2"] for x in nxt])),
                                  "mean_rmse_pct": float(np.mean([x["rmse_pct_of_mean"] for x in nxt])),
                                  "rms_bias_pct": float(np.sqrt(np.mean([x["bias_pct"] ** 2 for x in nxt]))),
                                  "each": nxt},
            "adjacent_blocks": {"summary": summary, "each": pairs}}


def ranges(text: str) -> Tuple[int, int]:
    a, b = text.split("-")
    return int(a), int(b)


DRIFT_MEAN = 25        # steps a mean of the residual through time
AGE = 100              # a process's first steps, against its next as many


def drift(table: Path, flags: Path, code: str, first: int, last: int) -> Dict:
    """The headline model's relative residual on one code's steps, fitted on
    those steps: its means over runs of 25 steps, its correlation with the
    apply's time, and each process's first 100 steps against its next 100."""
    s = load_steps(table, flags, code, first, last)
    rel = s.seconds / fit(s, HEADLINE).base(s) - 1.0
    keep = s.overflow == 0
    fl = {}
    with open(flags, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fl[int(r["step"])] = r
    process = np.array([fl[int(k)]["process"] for k in s.step])
    ordinal = np.array([int(fl[int(k)]["ordinal"]) for k in s.step])
    means = []
    for i in range(0, len(s), DRIFT_MEAN):
        m = np.zeros(len(s), bool)
        m[i:i + DRIFT_MEAN] = True
        m &= keep
        if m.any():
            means.append({"first": int(s.step[m].min()), "last": int(s.step[m].max()), "n": int(m.sum()),
                          "rel_pct": 100 * float(rel[m].mean())})
    ages = []
    for p in sorted(set(process)):
        early = keep & (process == p) & (ordinal <= AGE)
        later = keep & (process == p) & (ordinal > AGE) & (ordinal <= 2 * AGE)
        if early.sum() >= AGE // 2 and later.sum() >= AGE // 2:
            ages.append({"process": p, "early_n": int(early.sum()), "later_n": int(later.sum()),
                         "early_minus_later_pct": 100 * float(rel[early].mean() - rel[later].mean())})
    d = np.array([a["early_minus_later_pct"] for a in ages])
    corr = {}
    for machine in MACHINE[1:]:
        x = getattr(s, {"apply": "apply_seconds"}.get(machine, machine))[keep]
        ok = ~np.isnan(x)
        corr[machine] = float(np.corrcoef(x[ok], rel[keep][ok])[0, 1]) if ok.sum() > 2 else None
    return {"code": code, "steps": f"{first}-{last}", "model": HEADLINE, "means": means,
            "corr_apply_rel": corr["apply"], "corr_rel": corr,
            "process_age": ages,
            "process_age_mean_pct": float(d.mean()) if len(d) else None,
            "process_age_se_pct": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None}


def _print_fit(name: str, r: Dict) -> None:
    i, k, a = r["in_sample"], r["kfold_blocks"], r["adjacent_blocks"]["summary"]
    print(f"{name:34s} R2 {i['r2']:.4f} sd {i['resid_sd_pct_of_mean']:5.2f}% lag1 {i['resid_lag1_autocorr']:+.2f} | "
          f"k-fold R2 {k['r2']:.4f} rmse {k['rmse_pct_of_mean']:5.2f}% | next R2 {r['fit_one_test_next']['mean_r2']:.4f} | "
          f"2SE adj {a['adjusted']['nominal_two_se_pct']:.2f}% emp {a['adjusted']['empirical_two_se_pct']:.2f}% | "
          f"plain {a['plain']['nominal_two_se_pct']:.2f}% emp {a['plain']['empirical_two_se_pct']:.2f}%")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="A step's seconds fitted on its size and tokens; adjusted speed readings.")
    sub = ap.add_subparsers(dest="what", required=True)
    a = sub.add_parser("flags")
    a.add_argument("teaching", type=Path)
    a.add_argument("out", type=Path)
    b = sub.add_parser("fit")
    b.add_argument("table", type=Path)
    b.add_argument("flags", type=Path)
    b.add_argument("out", type=Path)
    b.add_argument("--code", default="698442d7")
    b.add_argument("--steps", default="3112-4210")
    c = sub.add_parser("compare")
    c.add_argument("table", type=Path)
    c.add_argument("flags", type=Path)
    c.add_argument("--fit", required=True, help="the steps the model is fitted on, as 'FIRST-LAST'")
    c.add_argument("--fit-code", default="698442d7")
    c.add_argument("--windows", nargs=2, required=True, metavar=("FIRST-LAST", "FIRST-LAST"))
    c.add_argument("--models", nargs="*", default=list(MODELS))
    c.add_argument("--machine", nargs="*", default=["none"], choices=MACHINE)
    c.add_argument("--out", type=Path)
    e = sub.add_parser("drift")
    e.add_argument("table", type=Path)
    e.add_argument("flags", type=Path)
    e.add_argument("out", type=Path)
    e.add_argument("--sets", nargs="+", default=["698442d7:3112-4210", "b4717c21:4211-4410", "1dc38da7:2505-3089"],
                   help="CODE:FIRST-LAST, each fitted on its own steps")
    args = ap.parse_args(argv)
    if args.what == "flags":
        return write_flags(args.teaching, args.out)
    if args.what == "drift":
        sets = []
        for text in args.sets:
            code, span = text.split(":")
            sets.append(drift(args.table, args.flags, code, *ranges(span)))
        ages = [a["early_minus_later_pct"] for r in sets for a in r["process_age"]]
        result = {"sets": sets, "process_age_all": {
            "n": len(ages), "mean_pct": float(np.mean(ages)),
            "se_pct": float(np.std(ages, ddof=1) / np.sqrt(len(ages))) if len(ages) > 1 else None}}
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        for r in sets:
            print(r["code"], r["steps"], "corr with the relative residual:",
                  " ".join(f"{k} {v:+.3f}" for k, v in r["corr_rel"].items() if v is not None))
            print("  " + " ".join(f"{m['first']}-{m['last']}:{m['rel_pct']:+.2f}" for m in r["means"]))
            print("  age " + " ".join(f"{a['process']}:{a['early_minus_later_pct']:+.2f}" for a in r["process_age"]))
        print("process age, all:", result["process_age_all"])
        return 0
    if args.what == "fit":
        first, last = ranges(args.steps)
        s = load_steps(args.table, args.flags, args.code, first, last)
        end = int(s.step.max())
        over = s.overflow > 0
        single = fit(s, HEADLINE).base(s) / (1.0 + s.overflow)       # one run of the group
        result: Dict = {"code": args.code, "steps": args.steps, "n": len(s),
                        "overflow_steps": [int(k) for k in s.step[over]],
                        "overflow_seconds_over_one_run": [float(x) for x in s.seconds[over] / single[over]],
                        "blocks": [[int(s.step[m].min()), int(s.step[m].max()), int(m.sum())] for m in blocks(s, end)],
                        "fits": {}}
        for machine in MACHINE:
            for model in MODELS:
                name = model if machine == "none" else f"{model} x {machine}"
                result["fits"][name] = out_of_sample(s, end, model, machine)
                _print_fit(name, result["fits"][name])
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        return 0
    result = compare(args.table, args.flags, args.fit, args.fit_code, args.windows, args.models, args.machine)
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print_compare(result)
    return 0


def compare(table: Path, flags: Path, fit_span: str, fit_code: Optional[str], window_spans: Sequence[str],
            models: Sequence[str] = tuple(MODELS), machines: Sequence[str] = ("none",)) -> Dict:
    """The two windows' readings, plain and adjusted, the model fitted on
    `fit_code`'s steps of `fit_span` (which must hold neither window)."""
    train = load_steps(table, flags, fit_code, *ranges(fit_span))
    windows = [load_steps(table, flags, None, *ranges(w)) for w in window_spans]
    for w, text in zip(windows, window_spans):
        if len(w) < 2:                     # a window's standard error needs two steps
            raise SystemExit(f"window {text} holds {len(w)} step(s) of the copies-only mode with its layers "
                             f"together: too few to read")
        if w.step.min() <= train.step.max() and w.step.max() >= train.step.min():
            raise SystemExit(f"window {text} overlaps the fit's steps {fit_span}")
    return {"fit": fit_span, "fit_code": fit_code,
            "readings": [reading(train, windows, m, x) for x in machines for m in models]}


def print_compare(result: Dict) -> None:
    w1, w2 = result["readings"][0]["windows"]
    print(f"windows {w1['first']}-{w1['last']} ({w1['n']} steps) and {w2['first']}-{w2['last']} ({w2['n']} steps); "
          f"plain {w1['plain_ms_a_decision']:.1f} +- {w1['plain_se_ms']:.1f} and "
          f"{w2['plain_ms_a_decision']:.1f} +- {w2['plain_se_ms']:.1f} ms a decision")
    for r in result["readings"]:
        print(f"{r['model']:22s} {r['machine']:13s} plain {r['plain']['pct']:+.2f} +- {r['plain']['se_pct']:.2f}%  "
              f"adjusted {r['adjusted']['pct']:+.2f} +- {r['adjusted']['se_pct']:.2f}% (nominal)")


if __name__ == "__main__":
    sys.exit(main())
