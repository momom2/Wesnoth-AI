"""Shared pieces of the record's scripts: the frozen rows, the update sizes
u_P, the exponential trend, the noise model's likelihood, the averages'
schedule, and the registered centre u-bar_P (u_windows, u_bar_own: the
reading's own computation from log.jsonl's update_norm and a row's
start_step). No torch; the files are read from this folder."""
import csv
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROBE_END_DRAFT = 4519   # the last probe written before the draft's reviews ran (4,600 came at 12:42:50)
PROBE_END = 4600         # the last probe the draft names
LOG_END = 4605           # the draft read log.jsonl to step 4,605 (12:47)
CV_COEF = 3.0            # the draft's coefficient, fixed now ("The statistic")
U_WINDOW = 20            # u_P: update_norm squared over the 20 logged steps P - 19 to P
T15 = 2.131449545559323  # one-sided 2.5% point of Student's t with 15 degrees of freedom (s4 recomputes it)
LINE = 2.35              # the registered line in standard errors: s4 sets it so that a false proposal over
                         # both decays comes 2.5% of the time (the 16-row means correlate about 0.74)
ROW_NEED = {0.99: 200, 0.998: 1000}   # a row counts from 2/(1 - decay) updates ("The rows that count")
C_GRID = np.linspace(300, 20000, 400)  # the exponential trend's scale, as ema_noise.py


def probes(last=PROBE_END):
    """probe_rows.csv as a list of dicts, steps up to `last`."""
    out = []
    with open(HERE / "probe_rows.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {k: (r[k] if k == "time" else float(r[k])) for k in r}
            row["step"] = int(row["step"])
            if row["step"] <= last:
                out.append(row)
    return out


def steps(last=None):
    """step_rows.csv as numpy columns (steps 1, 2, ... consecutive), up to `last`."""
    with open(HERE / "step_rows.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if last is not None:
        rows = [r for r in rows if int(r["step"]) <= last]
    cols = {}
    for k in rows[0]:
        if k == "time":
            cols[k] = [r[k] for r in rows]
        elif k in ("step", "decisions", "time_steps", "chunk"):
            cols[k] = np.array([int(r[k]) for r in rows])
        else:
            cols[k] = np.array([float(r[k]) for r in rows])
    if not np.array_equal(cols["step"], np.arange(1, len(rows) + 1)):
        raise SystemExit("step_rows.csv is not steps 1, 2, ... in order")
    return cols


def window_mean(per_step, step, win=U_WINDOW, lag=0):
    """Mean of per_step (indexed by step - 1) over steps step - lag - win + 1 to step - lag."""
    hi = step - lag
    return float(np.mean(per_step[hi - win:hi]))


def exp_design(s, c, extra=()):
    """The probes' exponential trend, a + b exp(-(s - 4000)/c), with extra columns."""
    return np.column_stack([np.ones_like(s), np.exp(-(s - 4000.0) / c), *extra])


def best_exp_fit(s, k, c_grid, extra=()):
    """Least squares over the c grid: (sse, c, beta, residuals, X)."""
    best = None
    for c in c_grid:
        X = exp_design(s, c, extra)
        beta, *_ = np.linalg.lstsq(X, k, rcond=None)
        r = k - X @ beta
        sse = float(r @ r)
        if best is None or sse < best[0]:
            best = (sse, float(c), beta, r, X)
    return best


def reml_loglik(s, k, X, vn, vm, T):
    """Gaussian log-likelihood of a nugget (variance vn) plus an AR(1) of
    time constant T steps (variance vm) about the trend X beta, at the probes'
    irregular steps, with the REML-like term for the trend's coefficients."""
    H = np.abs(s[:, None] - s[None, :])
    C = vm * np.exp(-H / T) + vn * np.eye(len(s))
    Ci = np.linalg.inv(C)
    A = X.T @ Ci @ X
    beta = np.linalg.solve(A, X.T @ Ci @ k)
    r = k - X @ beta
    _, logdet = np.linalg.slogdet(C)
    _, logdetx = np.linalg.slogdet(A)
    return -0.5 * (logdet + r @ Ci @ r + logdetx), beta


def fit_noise_grid(s, k, c_list, T_grid, extra=(), tot_grid=None):
    """The reviews' grid (ema_model.py): total variance 0.0010 to 0.0040 in
    31 values (or tot_grid), the AR share 0 to 1 in 21. Returns best and the
    profile over T."""
    best, prof = None, {}
    for c in c_list:
        X = exp_design(s, c, extra)
        for T in T_grid:
            for tot in (np.linspace(0.0010, 0.0040, 31) if tot_grid is None else tot_grid):
                for frac in np.linspace(0.0, 1.0, 21):
                    vm, vn = tot * frac, tot * (1 - frac) + 1e-9
                    ll, beta = reml_loglik(s, k, X, vn, vm, T)
                    if T not in prof or ll > prof[T][0]:
                        prof[T] = (ll, vn, vm, c, beta)
                    if best is None or ll > best[0]:
                        best = (ll, vn, vm, T, c, beta)
    return best, prof


def scheduled_decay(decay, warmup, t):
    """d_t of update t (0 first): wesnoth_ai/weight_ema.py:29-31 (e3dbff8e and
    0aee9546), `min(decay, (1.0 + t) / (warmup + t))`, copied here so that no
    script imports torch."""
    return min(decay, (1.0 + t) / (warmup + t))


def ema_weights(decay, n, warmup=2.0):
    """The average's weights over the iterates theta_S .. theta_{S+n} after n
    updates: the average starts at theta_S (WeightEMA.__init__) and each
    update lerps it toward the new weights by 1 - d_t (WeightEMA.update)."""
    w = np.zeros(n + 1)
    w[0] = 1.0
    for t in range(n):
        d = scheduled_decay(decay, warmup, t)
        w[: t + 1] *= d
        w[t + 1] = 1.0 - d
    return w


def schedule_facts(decay, n, warmup=2.0):
    """(mean age in steps, effective iterates) after n updates."""
    w = ema_weights(decay, n, warmup)
    ages = np.arange(n, -1, -1, dtype=float)
    return float(w @ ages), float(1.0 / (w @ w))


def u_windows(per_step_sq, win=U_WINDOW):
    """u_s, indexed by step - 1: the mean of update_norm squared over the
    logged steps s - win + 1 .. s (NaN for s < win). per_step_sq is
    update_norm squared indexed by step - 1, every logged step."""
    cs = np.concatenate([[0.0], np.cumsum(per_step_sq)])
    u = np.full(len(per_step_sq), np.nan)
    u[win - 1:] = (cs[win:] - cs[:-win]) / win
    return u


def u_bar_own(u, start, P, decay, warmup=2.0):
    """The registered centre u-bar_P: u at the average's iterates, steps
    start .. P, weighted as the average weighs them after P - start updates
    (ema_weights). `start` is the row's start_step, u comes from u_windows."""
    return float(ema_weights(decay, P - start, warmup) @ u[start - 1:P])


def counted_rows(decay, start, n=16):
    """The first n counted rows: probe steps at multiples of 200 from start
    on (start itself when it is one) with P - start >= ROW_NEED[decay]."""
    need = ROW_NEED[decay]
    first = next(p for p in range(200 * math.ceil(start / 200), 10 ** 6, 200) if p - start >= need)
    return [first + 200 * i for i in range(n)]


def kl_trends(last=PROBE_END):
    """The trends the lag is read on: the exponential a + b exp(-(s - 4000)/c),
    c over C_GRID, fitted to the probes from 2,000 and from 3,000 to `last`,
    to teacher_kl alone and to teacher_kl - 3.0 u_P (net of the update sizes,
    since the simulated path is trend + 3.0 (u - mean)). {(first, net): (c, beta)}."""
    sq = steps(last)["update_norm"] ** 2
    u = u_windows(sq)
    out = {}
    for first in (2000, 3000):
        sel = [r for r in probes(last) if r["step"] >= first]
        s = np.array([r["step"] for r in sel], float)
        k = np.array([r["teacher_kl"] for r in sel])
        for net in (False, True):
            y = k - CV_COEF * u[s.astype(int) - 1] if net else k
            _, c, beta, _, _ = best_exp_fit(s, y, C_GRID)
            out[(first, net)] = (c, beta)
    return out


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
