"""Departure 15's rule computed from the run's own files (item 15 of
docs/large_network_prereg_20261204.md, which adopts d15_draft.md's
"What it reads"; change 8 moved the start to S = 5,200).

    python ema_rule.py --run <the teaching's folder> [--start 5200] [--n 16] [--json out.json]

It reads three files of the teaching's folder, each whole in one call and
closed at once: log.jsonl (each step's `update_norm`), probe.jsonl (the raw
probe's `teacher_kl`, `policy_ce`, `value_ce`) and probe_ema.jsonl (one row
an average's probe, tools/pg_ema.py `TeachingEMA._row`). It opens no .pt
file and writes nothing in the run's folder. Rows of steps taken again are
not in these files: a start moves them to *.retaken.jsonl
(tools/pg_teach.py `Teaching._trim`), which this tool does not read; a row
that carries `retaken` is refused. After a pin back to 554355c3, whose
start moves only log.jsonl's and probe.jsonl's rows, an average's row past
probe.jsonl's last step is a step taken again: it is passed over and
listed (item 15: "The counted rows' rule passes over them").

Per row of an average at step P (draft lines 137-141):
- d = the raw row's teacher_kl - the average's (positive: the average reads lower);
- u_s = the mean of update_norm^2 over the logged steps s - 19 to s, both
  included (draft line 139; `ema_common.u_windows`); u_P its value at P;
- u-bar_P = sum_j w_j u_(S'+j), j = 0..n, S' the row's `start_step`, n its
  `updates`, w_j the weight the average gives the weights of step S' + j
  (draft line 140; `ema_common.u_bar_own`, whose `ema_weights` is
  wesnoth_ai/weight_ema.py's schedule at warm-up 2, tools/pg_ema.py:90);
- d_adj = d - 3.0 (u_P - u-bar_P) (draft line 141).
A row counts when its `updates` reach 2/(1 - decay) (200 at 0.99, 1,000 at
0.998), its `raw_teacher_kl` is probe.jsonl's at P, its policy_ce
difference agrees with its teacher_kl difference to 1e-5, and P is not a
step named by --exit5-step (draft lines 127-133, 153). The rule is read
once, at each decay's N-th counted row, on the first N counted rows: the
mean of d_adj above LINE (2.35) standard errors sd/sqrt(n), the standard
error times sqrt((1 + rho)/(1 - rho)) when the rows' lag-1 autocorrelation
rho exceeds 0.5 (draft lines 147, 152, 180, 192-193; s4_rule.py `centred`,
`rho_rule`). Before that row every figure is recorded, not acted on.

Exit 0 with the report; exit 3 with one line naming why when the files
cannot give the reading (missing, inconsistent, or not the registered run)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ema_common import (CV_COEF, LINE, ROW_NEED, T15, U_WINDOW, best_exp_fit,  # noqa: E402
                        ema_weights, schedule_facts, u_bar_own, u_windows)

EXIT_REFUSED = 3
START = 5200        # the registered S (item 15, change 8: the stop at step 5,200)
N_ROWS = 16         # the registered N (item 15, "The reading: 16 counted rows a decay")
# The draft's "about 1e-5" (line 153): teacher_kl - policy_ce is the players' own mean log-probability on the
# probe's games, the same at every probe to 3.9e-6 (-0.7420720 to -0.7420681 over 62 probes), so the two
# differences of a row agree to a few 1e-6 when the row is whole.
PCE_TOLERANCE = 1e-5
LOCAL_SPAN = 500    # the design's second baseline: the raw probes' line over +-500 steps (draft line 216)
TIE_FIRSTS = (2000, 3000)                  # the probes the tie to u is read on (draft line 156)
TIE_C_GRID = np.linspace(400, 6000, 281)   # the trend's scale, as s2_updates.py `C_GRID`
SLOPE_BLOCK = 100   # u's slope over a span from 100-step block means, as s2_updates.py
FILES = ("log.jsonl", "probe.jsonl", "probe_ema.jsonl")


class Refused(Exception):
    """The files cannot give the reading; the message is the one line printed."""


@dataclass
class Mean:
    n: int
    mean: Optional[float]
    sd: Optional[float]
    se: Optional[float]


@dataclass
class RowReading:
    step: int
    decay: float
    updates: int
    start_step: int
    start: str
    mean_age: float
    effective_iterates: float
    raw_teacher_kl: float
    teacher_kl: float
    d: float
    d_policy_ce: float
    d_value_ce: float
    u_p: float
    u_bar_p: float
    d_adj: float
    d_line: Optional[float]
    line_probes: int
    line_complete: bool
    counted: bool
    why_not: str
    seconds: Optional[float]
    swap_seconds: Optional[float]


@dataclass
class Rule:
    n: int
    mean: Optional[float]
    sd: Optional[float]
    se: Optional[float]
    rho: Optional[float]
    inflation: float
    se_used: Optional[float]
    line: Optional[float]
    ratio: Optional[float]
    fires: Optional[bool]
    status: str


@dataclass
class DecayReading:
    decay: float
    need: int
    counted_steps: List[int]
    used_steps: List[int]
    reached: bool
    rule: Rule
    plain: Mean
    plain_ratio: Optional[float]
    earlier: Mean
    earlier_ratio: Optional[float]
    earlier_u_bar: Optional[float]
    centres_gap: Optional[float]
    u_slope: Optional[float]
    u_slope_se: Optional[float]
    local_line: Mean
    local_line_complete: int
    value_ce: Mean
    restarts: List[str]


@dataclass
class Tie:
    first: int
    n: int
    slope: Optional[float]
    se: Optional[float]
    partial_r: Optional[float]
    c: Optional[float]


@dataclass
class Result:
    run: str
    start: int
    n_rule: int
    last_step: int
    last_probe: int
    rows: List[RowReading]
    decays: List[DecayReading]
    pair_steps: List[int]
    pair_d: Mean
    pair_d_adj: Mean
    ties: List[Tie]
    passed_over: List[str] = field(default_factory=list)   # averages' rows of steps taken again, no raw row left
    notes: List[str] = field(default_factory=list)
    void: Optional[str] = None


# ---- the files ---------------------------------------------------------------
def read_rows(path: Path) -> Tuple[List[Dict], bool]:
    """(a .jsonl file's rows, whether a last line cut short was dropped),
    read in one call (Path.read_text opens, reads and closes). A last line
    that is not whole is the tool writing it, and is left out as
    tools/pg_teach.py `_rows` leaves it; a bad line elsewhere is refused."""
    if not path.is_file():
        raise Refused(f"{path} is missing")
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows, cut = [], False
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise Refused(f"{path.name}: line {i + 1} is not JSON") from None
            cut = True
    for r in rows:
        if "retaken" in r:
            raise Refused(f"{path.name}: a row of step {r.get('step')} is marked retaken: that is a *.retaken.jsonl "
                          f"row, not the record")
    return rows, cut


def need(row: Dict, key: str, where: str):
    if row.get(key) is None:
        raise Refused(f"{where}: a row of step {row.get('step')} has no {key}")
    return row[key]


def by_step(rows: Sequence[Dict], name: str) -> Dict[int, Dict]:
    out: Dict[int, Dict] = {}
    for r in rows:
        s = int(need(r, "step", name))
        if s in out:
            raise Refused(f"{name} holds two rows of step {s}")
        out[s] = r
    return out


# ---- the statistics ------------------------------------------------------------
def mean_of(values: Sequence[float]) -> Mean:
    """The mean, sd (ddof 1) and sd/sqrt(n), as s4_rule.py `centred`."""
    v = np.asarray(values, float)
    if not len(v):
        return Mean(0, None, None, None)
    if len(v) == 1:
        return Mean(1, float(v[0]), None, None)
    sd = float(v.std(ddof=1))
    return Mean(len(v), float(v.mean()), sd, sd / math.sqrt(len(v)))


def lag1(values: Sequence[float]) -> Optional[float]:
    """The rows' lag-1 autocorrelation, as s4_rule.py `rho_rule`."""
    a = np.asarray(values, float)
    if len(a) < 2:
        return None
    a = a - a.mean()
    den = float(a @ a)
    return None if den == 0.0 else float(a[1:] @ a[:-1]) / den


def rule_of(d_adj: Sequence[float], reached: bool, n_rule: int, nth_step: Optional[int]) -> Rule:
    m = mean_of(d_adj)
    rho = lag1(d_adj)
    # The registered inflation (draft line 152), its floor on 1 - rho as s4_rule.py `rho_rule`'s.
    inflation = math.sqrt((1 + rho) / max(1 - rho, 1e-9)) if rho is not None and rho > 0.5 else 1.0
    se_used = None if m.se is None else m.se * inflation
    line = None if se_used is None else LINE * se_used
    ratio = None if not se_used else m.mean / se_used
    if reached:
        fires = bool(line is not None and m.mean > line)
        status = (f"read at the {n_rule}th counted row (step {nth_step}): "
                  f"{'FIRES: propose the match' if fires else 'does not fire'}")
    else:
        fires = None
        status = f"recorded, not acted on ({m.n} of {n_rule} counted rows)"
    return Rule(m.n, m.mean, m.sd, m.se, rho, inflation, se_used, line, ratio, fires, status)


def ratio_of(m: Mean) -> Optional[float]:
    return None if not m.se else m.mean / m.se


def block_slope(sq: np.ndarray, lo: int, hi: int) -> Tuple[Optional[float], Optional[float]]:
    """update_norm^2's slope a step over steps lo..hi from 100-step block
    means, and its standard error, as s2_updates.py; None under 3 blocks."""
    y = sq[lo - 1:hi]
    nb = len(y) // SLOPE_BLOCK
    if nb < 3:
        return None, None
    t = np.arange(lo, hi + 1)[:nb * SLOPE_BLOCK].reshape(nb, SLOPE_BLOCK).mean(1)
    yb = y[:nb * SLOPE_BLOCK].reshape(nb, SLOPE_BLOCK).mean(1)
    b = np.polyfit(t, yb, 1)
    r = yb - np.polyval(b, t)
    return float(b[0]), float(math.sqrt(r.var(ddof=2) / ((t - t.mean()) ** 2).sum()))


def local_line(probes: Dict[int, Dict], step: int) -> Tuple[Optional[float], int, bool]:
    """(the raw probes' line over step +-500 at `step`, the probes it used,
    whether probes reach step + 500); every raw probe in the span, the
    step's own included (the design's second baseline)."""
    pts = [(s, float(r["teacher_kl"])) for s, r in probes.items() if abs(s - step) <= LOCAL_SPAN]
    complete = max(probes) >= step + LOCAL_SPAN
    if len(pts) < 3:
        return None, len(pts), complete
    x = np.array([p[0] for p in pts], float)
    y = np.array([p[1] for p in pts])
    b = float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum())
    return float(y.mean() + b * (step - x.mean())), len(pts), complete


def tie_to_u(probes: Dict[int, Dict], u: np.ndarray, first: int) -> Tie:
    """The probe's residual about its exponential trend against u_P: the
    slope, its standard error, the partial r and the trend's scale, as
    s2_updates.py's first block (draft lines 156, 219)."""
    sel = [s for s in sorted(probes) if s >= first and s <= len(u) and not math.isnan(u[s - 1])]
    if len(sel) < 6:
        return Tie(first, len(sel), None, None, None, None)
    s = np.array(sel, float)
    k = np.array([float(probes[p]["teacher_kl"]) for p in sel])
    uu = u[np.array(sel) - 1]
    sse, c, b, _, X = best_exp_fit(s, k, TIE_C_GRID, (uu,))
    if np.linalg.matrix_rank(X) < X.shape[1]:          # u constant over the probes: no slope to read
        return Tie(first, len(sel), None, None, None, c)
    se = math.sqrt(sse / (len(s) - 4) * np.linalg.inv(X.T @ X)[2, 2])
    X0 = X[:, :2]
    r0 = k - X0 @ np.linalg.lstsq(X0, k, rcond=None)[0]
    ru = uu - X0 @ np.linalg.lstsq(X0, uu, rcond=None)[0]
    pr = float(np.corrcoef(r0, ru)[0, 1]) if r0.std() > 0 and ru.std() > 0 else None
    return Tie(first, len(sel), float(b[2]), se, pr, c)


def windows(sq: np.ndarray) -> np.ndarray:
    """u_s by step - 1 (`ema_common.u_windows`), NaN wherever a step of its
    window is not logged, so that a gap leaves only the windows over it."""
    miss = np.isnan(sq)
    u = u_windows(np.where(miss, 0.0, sq))
    u[u_windows(miss.astype(float)) > 0] = np.nan
    return u


# ---- the reading -----------------------------------------------------------------
def read_run(run: Path, start: int = START, n_rule: int = N_ROWS, exit5: Sequence[int] = ()) -> Result:
    """The reading of the module docstring from the folder `run`."""
    if not run.is_dir():
        raise Refused(f"{run} is not a folder")
    loaded, notes = {}, []
    for name in FILES:
        loaded[name], cut = read_rows(run / name)
        if cut:
            notes.append(f"{name}: a last line cut short (being written) was left out")
    steps = by_step(loaded["log.jsonl"], "log.jsonl")
    probes = by_step(loaded["probe.jsonl"], "probe.jsonl")
    for name, rows in (("log.jsonl", steps), ("probe.jsonl", probes), ("probe_ema.jsonl", loaded["probe_ema.jsonl"])):
        if not rows:
            raise Refused(f"{name} holds no row")
    if min(steps) < 1:
        raise Refused(f"log.jsonl holds a step {min(steps)}")
    last = max(steps)
    sq = np.full(last, np.nan)
    for s, r in steps.items():
        sq[s - 1] = float(need(r, "update_norm", "log.jsonl")) ** 2
    u = windows(sq)

    keyed: Dict[Tuple[int, float], Dict] = {}
    for r in loaded["probe_ema.jsonl"]:
        step, decay = int(need(r, "step", "probe_ema.jsonl")), float(need(r, "decay", "probe_ema.jsonl"))
        if decay not in ROW_NEED:
            raise Refused(f"probe_ema.jsonl: the row of step {step} has decay {decay}, not one of the registered "
                          f"{', '.join(map(str, sorted(ROW_NEED)))}")
        if (step, decay) in keyed:
            raise Refused(f"probe_ema.jsonl holds two rows of step {step} at decay {decay}")
        keyed[(step, decay)] = r
    for decay in sorted(ROW_NEED):
        mine = sorted(s for s, d in keyed if d == decay)
        if not mine:
            notes.append(f"no row at decay {decay} yet")
            continue
        first = int(need(keyed[(mine[0], decay)], "start_step", "probe_ema.jsonl"))
        if first != start:
            raise Refused(f"probe_ema.jsonl: the first row at decay {decay} (step {mine[0]}) has start_step {first}, "
                          f"not --start {start}")

    rows: List[RowReading] = []
    passed: List[str] = []
    void = None
    for (step, decay), r in sorted(keyed.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        where = f"probe_ema.jsonl: the row of step {step} at decay {decay}"
        s0, n = int(need(r, "start_step", where)), int(need(r, "updates", where))
        if s0 < start or step < s0:
            raise Refused(f"{where} has start_step {s0}, before --start {start} or after its own step")
        if step not in probes:
            if step < max(probes):
                # Not a step taken again: the tool probes every cadence step it takes (pg_teach.py `probe`), and
                # writes the raw row before the averages' (`:559` before `:592`), so a later raw row means P's
                # was taken and is gone.
                raise Refused(f"{where} has no raw row at its step in probe.jsonl, which holds later rows")
            if last > step:
                # A pin back cuts log.jsonl and probe.jsonl back together (Teaching._trim on both), and step P is
                # probed again when it is taken again: log.jsonl past P with no raw row at P is not that.
                raise Refused(f"{where} has no raw row at its step in probe.jsonl, though log.jsonl runs to step "
                              f"{last}")
            # A row of a step taken again after a pin back (item 15, "After a pin back and forth, probe_ema.jsonl
            # may keep rows of steps taken again. The counted rows' rule passes over them."): 554355c3's start
            # moves only log.jsonl's and probe.jsonl's later rows off (d15_draft.md line 360).
            passed.append(f"step {step} at decay {decay}: no raw row (probe.jsonl ends at step {max(probes)}): a "
                          f"row of a step taken again, passed over")
            continue
        if n != step - s0:
            raise Refused(f"{where} has {n} updates, not its step less its start_step ({step - s0}): the weighting "
                          f"this tool rebuilds assumes one update a step")
        age, eff = schedule_facts(decay, n)
        if not (math.isclose(age, float(need(r, "mean_age", where)), rel_tol=1e-9, abs_tol=1e-9)
                and math.isclose(eff, float(need(r, "effective_iterates", where)), rel_tol=1e-9)):
            raise Refused(f"{where}: its mean_age and effective_iterates are not the schedule's at warm-up 2, so its "
                          f"weighting is not the one this tool rebuilds")
        lo = s0 - U_WINDOW + 1
        gap = [s for s in range(lo, step + 1) if s < 1 or s > last or math.isnan(sq[s - 1])]
        if gap:
            part = "among the 20 steps of its u_P" if gap[0] > step - U_WINDOW else "in its average's span"
            raise Refused(f"log.jsonl lacks step {gap[0]}, {part} ({where} needs steps {lo} to {step})")
        raw = probes[step]
        raw_kl = float(need(raw, "teacher_kl", "probe.jsonl"))
        kl = float(need(r, "teacher_kl", where))
        d = raw_kl - kl
        d_p = float(need(raw, "policy_ce", "probe.jsonl")) - float(need(r, "policy_ce", where))
        d_v = float(need(raw, "value_ce", "probe.jsonl")) - float(need(r, "value_ce", where))
        u_p, u_bar = float(u[step - 1]), u_bar_own(u, s0, step, decay)
        line, line_n, complete = local_line(probes, step)
        why = []
        if n < ROW_NEED[decay]:
            why.append(f"{n} updates, under {ROW_NEED[decay]}")
        held = r.get("raw_teacher_kl")
        if held is None or float(held) != raw_kl:
            why.append("its raw_teacher_kl is not probe.jsonl's teacher_kl at the step (a retaken line's)")
        if abs(d - d_p) > PCE_TOLERANCE:
            why.append(f"void: its policy_ce difference is {d_p - d:+.2e} off its teacher_kl difference")
        if step in exit5:
            why.append("its probe step ended in an exit 5 (--exit5-step)")
        if n > 0 and kl == raw_kl:
            why.append("equal to the raw row to the bit after updates")
            void = void or (f"the row of step {step} at decay {decay} equals the raw row to the bit after {n} updates: "
                            f"the averages' readings are void (item 15, kill criteria)")
        rows.append(RowReading(step, decay, n, s0, str(r.get("start", "")), age, eff, raw_kl, kl, d, d_p, d_v, u_p,
                               u_bar, d - CV_COEF * (u_p - u_bar), None if line is None else line - kl, line_n,
                               complete, not why, "; ".join(why), r.get("seconds"), r.get("swap_seconds")))

    decays = [decay_reading(decay, [x for x in rows if x.decay == decay], sq, start, n_rule, void)
              for decay in sorted(ROW_NEED) if any(x.decay == decay for x in rows)]
    lo_d, hi_d = sorted(ROW_NEED)
    c_lo = {x.step: x for x in rows if x.decay == lo_d and x.counted}
    c_hi = {x.step: x for x in rows if x.decay == hi_d and x.counted}
    common = sorted(set(c_lo) & set(c_hi))
    notes += switch_in_notes(rows)
    return Result(str(run), start, n_rule, last, max(probes), rows, decays, common,
                  mean_of([c_hi[s].d - c_lo[s].d for s in common]),
                  mean_of([c_hi[s].d_adj - c_lo[s].d_adj for s in common]),
                  [tie_to_u(probes, u, f) for f in TIE_FIRSTS], passed, notes, void)


def decay_reading(decay: float, rows: List[RowReading], sq: np.ndarray, start: int, n_rule: int,
                  void: Optional[str]) -> DecayReading:
    """One decay's rule and its recorded readings (draft lines 147-152,
    192-193, 212-220), on its first `n_rule` counted rows."""
    counted = [x for x in rows if x.counted]
    used = counted[:n_rule]
    reached = len(counted) >= n_rule
    rule = rule_of([x.d_adj for x in used], reached, n_rule, used[-1].step if reached else None)
    if void:
        rule.fires, rule.status = None, f"VOID: {void}"
    plain = mean_of([x.d for x in used])
    earlier, centre, gap, slope, slope_se = Mean(0, None, None, None), None, None, None, None
    if used:
        # The earlier centre (s4_rule.py F1): one mean of update_norm^2 over the counted rows' span, from the
        # first row's u window (its step - 19) to the last row.
        lo, hi = used[0].step - U_WINDOW + 1, used[-1].step
        if not np.isnan(sq[lo - 1:hi]).any():
            centre = float(sq[lo - 1:hi].mean())
            earlier = mean_of([x.d - CV_COEF * (x.u_p - centre) for x in used])
            gap = CV_COEF * (centre - float(np.mean([x.u_bar_p for x in used])))
            slope, slope_se = block_slope(sq, lo, hi)
    lines = [x.d_line for x in used if x.d_line is not None]
    return DecayReading(decay, ROW_NEED[decay], [x.step for x in counted], [x.step for x in used], reached, rule,
                        plain, ratio_of(plain), earlier, ratio_of(earlier), centre, gap, slope, slope_se,
                        mean_of(lines), sum(1 for x in used if x.d_line is not None and x.line_complete),
                        mean_of([x.d_value_ce for x in used]),
                        sorted({f"from step {x.start_step} ({x.start})" for x in rows if x.start_step != start}))


def switch_in_notes(rows: List[RowReading]) -> List[str]:
    """The read-after items these files hold (draft lines 320-326): a row
    at 0 updates against the raw row, and two decays' rows at a step where
    both hold the same average, to the bit."""
    out = []
    for x in rows:
        if x.updates == 0:
            out.append(f"step {x.step}, decay {x.decay}: 0 updates (the weights of record); equal to the raw row to "
                       f"the bit: {'yes' if x.d == 0.0 else f'no, d {x.d:+.3g}'}")
    by: Dict[int, List[RowReading]] = {}
    for x in rows:
        by.setdefault(x.step, []).append(x)
    for step, pair in sorted(by.items()):
        if len(pair) == 2 and pair[0].updates == pair[1].updates and pair[0].start_step == pair[1].start_step:
            n = pair[0].updates
            if n < 1000 and np.array_equal(ema_weights(pair[0].decay, n), ema_weights(pair[1].decay, n)):
                same = pair[0].teacher_kl == pair[1].teacher_kl
                out.append(f"step {step}: both decays hold the same average ({n} updates); their rows equal to the "
                           f"bit: {'yes' if same else f'no, by {pair[1].teacher_kl - pair[0].teacher_kl:+.3g}'}")
    return out


# ---- the report ----------------------------------------------------------------
def fmt(x: Optional[float], spec: str = "+.4f") -> str:
    return "-" if x is None else format(x, spec)


def pm(m: Mean) -> str:
    return f"{fmt(m.mean)} +- {fmt(m.se, '.4f')} (n {m.n}, sd {fmt(m.sd, '.4f')})"


def report(res: Result) -> str:
    out = [f"Departure 15's rule from {res.run} (S = {res.start}, N = {res.n_rule}; item 15 and d15_draft.md)",
           f"read: log.jsonl to step {res.last_step}, probe.jsonl to step {res.last_probe}, probe_ema.jsonl "
           f"{len(res.rows) + len(res.passed_over)} rows. Rows of steps taken again are in *.retaken.jsonl, which "
           f"is not the record and is not read."]
    out += [f"passed over: {p}" for p in res.passed_over]
    if res.n_rule != N_ROWS:
        out.append(f"NOTE: the line {LINE} and t15's {T15:.3f} were set for N = {N_ROWS}, not {res.n_rule}.")
    if res.void:
        out.append(f"VOID: {res.void}")
    for dr in res.decays:
        out.append(f"\n== decay {dr.decay} (rows count from {dr.need} updates)")
        out.append("   step   upd  start    age     eff   raw_kl   avg_kl        d      u_P  u_bar_P    d_adj   line_d"
                   "  counted")
        for x in (x for x in res.rows if x.decay == dr.decay):
            out.append(f"  {x.step:5d} {x.updates:5d} {x.start_step:6d} {x.mean_age:6.1f} {x.effective_iterates:7.1f} "
                       f"{x.raw_teacher_kl:8.4f} {x.teacher_kl:8.4f} {x.d:+8.4f} {x.u_p:8.5f} {x.u_bar_p:8.5f} "
                       f"{x.d_adj:+8.4f} {fmt(x.d_line):>8s}{'' if x.line_complete else '*'} "
                       f"{'yes' if x.counted else 'no: ' + x.why_not}")
        r = dr.rule
        out.append(f"  THE RULE: {r.status}")
        out.append(f"    mean d_adj over the counted rows {fmt(r.mean)} +- {fmt(r.se, '.4f')} (sd {fmt(r.sd, '.4f')}); "
                   f"rho-hat {fmt(r.rho, '+.3f')}{', SE inflated x ' + fmt(r.inflation, '.3f') if r.inflation > 1 else ''};"
                   f" line {LINE} x {fmt(r.se_used, '.4f')} = {fmt(r.line, '.4f')}; mean / SE {fmt(r.ratio, '+.2f')}")
        out.append(f"    counted at steps {', '.join(map(str, dr.counted_steps)) or 'none yet'}")
        out.append("  recorded, deciding nothing:")
        out.append(f"    plain mean of d {pm(dr.plain)}; mean / SE {fmt(dr.plain_ratio, '+.2f')} (t15's line {T15:.3f})")
        out.append(f"    earlier centre (one mean of update_norm^2 over the rows' span, {fmt(dr.earlier_u_bar, '.5f')}): "
                   f"mean d_adj {pm(dr.earlier)}; mean / SE {fmt(dr.earlier_ratio, '+.2f')}; it exceeds the rule's mean "
                   f"by 3.0 x (its u-bar - the rows' mean u-bar_P) = {fmt(dr.centres_gap, '+.5f')}")
        out.append(f"    update_norm^2's slope over the span (100-step block means) {fmt(dr.u_slope, '+.2e')} +- "
                   f"{fmt(dr.u_slope_se, '.1e')} a step")
        out.append(f"    against the raw probes' line over +-{LOCAL_SPAN} steps: {pm(dr.local_line)}, "
                   f"{dr.local_line_complete} rows with the whole span (* above: not yet); neighbouring rows share "
                   f"probes, so the SE overstates its precision")
        out.append(f"    value_ce's paired difference (raw - average) {pm(dr.value_ce)}")
        if dr.restarts:
            out.append(f"    restarts of the average: {'; '.join(dr.restarts)}")
    out.append(f"\n== d(0.998) - d(0.99) (= the 0.99 average's teacher_kl - the 0.998's) at the "
               f"{len(res.pair_steps)} steps counted for both: {pm(res.pair_d)}; of d_adj {pm(res.pair_d_adj)}")
    out.append("== the probe's tie to u (residual about the exponential trend against u_P, as s2_updates.py):")
    for t in res.ties:
        out.append(f"   probes from {t.first} (n {t.n}): slope {fmt(t.slope, '.2f')} +- {fmt(t.se, '.2f')}, partial r "
                   f"{fmt(t.partial_r, '+.2f')}, c {fmt(t.c, '.0f')}")
    out.append("== not in these files: which probe steps ended in an exit 5 (teach.log's PG_TEACH_STOPPED line and the "
               "STOP file; pass them as --exit5-step), the cost lines (a) to (h) (teach.log, log.jsonl's times, the "
               "machine), and the match.")
    out += [f"note: {n}" for n in res.notes]
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Departure 15's rule from the teaching's own files (module docstring).")
    ap.add_argument("--run", type=Path, required=True, help="the teaching's folder (log.jsonl, probe.jsonl, "
                                                             "probe_ema.jsonl)")
    ap.add_argument("--start", type=int, default=START, help=f"the step the averages started from (registered {START})")
    ap.add_argument("--n", type=int, default=N_ROWS, help=f"the rule's N (registered {N_ROWS})")
    ap.add_argument("--exit5-step", type=int, action="append", default=[],
                    help="a probe step that ended in an exit 5 (teach.log): its rows do not count; repeatable")
    ap.add_argument("--json", type=Path, help="write the whole result here (not in the run's folder)")
    args = ap.parse_args(argv)
    try:
        if args.n < 2:
            raise Refused(f"--n is at least 2, got {args.n}")
        if args.json is not None and args.json.resolve().is_relative_to(args.run.resolve()):
            raise Refused(f"--json {args.json} is inside the run's folder: this tool writes nothing there")
        res = read_run(args.run, args.start, args.n, args.exit5_step)
    except Refused as e:
        print(f"ema_rule: refused: {e}", file=sys.stderr)
        return EXIT_REFUSED
    print(report(res))
    if args.json is not None:
        args.json.write_text(json.dumps(asdict(res), indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
