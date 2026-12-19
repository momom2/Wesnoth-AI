"""The verification's own readers and helpers (written apart from the
record's ema_common.py). They read the frozen CSVs of the parent folder
only; numpy and scipy, no torch."""
import csv
import math
from pathlib import Path

import numpy as np
from scipy import stats

DATA = Path(__file__).resolve().parent.parent
COEF = 3.0          # the draft's fixed coefficient on u
WIN = 20            # u_P: steps P - 19 .. P


def probe_series(first, last):
    """(steps, teacher_kl) of probe_rows.csv with first <= step <= last."""
    s, k = [], []
    with open(DATA / "probe_rows.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            step = int(row["step"])
            if first <= step <= last:
                s.append(step)
                k.append(float(row["teacher_kl"]))
    return np.array(s, dtype=float), np.array(k)


def update_squares(last):
    """update_norm squared of steps 1 .. last, indexed by step - 1; the log
    must hold every step once, in order."""
    steps, sq = [], []
    with open(DATA / "step_rows.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            step = int(row["step"])
            if step <= last:
                steps.append(step)
                sq.append(float(row["update_norm"]) ** 2)
    if steps != list(range(1, last + 1)):
        raise SystemExit("step_rows.csv does not hold steps 1 .. last once each")
    return np.array(sq)


def u_at(sq, p, win=WIN):
    """Mean of update_norm squared over steps p - win + 1 .. p."""
    p = int(p)
    return float(sq[p - win:p].mean())


def trend_cols(s, scale):
    """The exponential trend's columns: 1 and exp(-(s - 4000)/scale)."""
    return np.column_stack([np.ones(len(s)), np.exp(-(np.asarray(s, float) - 4000.0) / scale)])


def ols(X, y):
    """(coefficients, their standard errors, residuals, residual variance)."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = float(r @ r) / dof
    cov = s2 * np.linalg.inv(X.T @ X)
    return beta, np.sqrt(np.diag(cov)), r, s2


def profiled_scale(s, y, extra, grid):
    """The exponential's scale minimising the OLS residual sum of squares of
    y on [1, exp, extra columns]."""
    best = None
    for c in grid:
        X = np.column_stack([trend_cols(s, c), *extra]) if extra else trend_cols(s, c)
        _, _, r, _ = ols(X, y)
        sse = float(r @ r)
        if best is None or sse < best[0]:
            best = (sse, c)
    return best[1]


def schedule_weights(decay, n, warmup=2.0):
    """Weights of the iterates theta_S .. theta_{S+n} in the average after n
    updates, by running WeightEMA's recursion (wesnoth_ai/weight_ema.py:
    average starts at theta_S; update t lerps by 1 - min(decay, (1+t)/(warmup+t)))
    on unit vectors, backwards: w_j = (1 - d_{j-1}) * prod_{t >= j} d_t."""
    d = np.array([min(decay, (1.0 + t) / (warmup + t)) for t in range(n)])
    w = np.empty(n + 1)
    tail = 1.0
    for j in range(n, 0, -1):
        w[j] = (1.0 - d[j - 1]) * tail
        tail *= d[j - 1]
    w[0] = tail
    return w


def t_quantile_975(dof):
    """Student's t 97.5% point (scipy)."""
    return float(stats.t.ppf(0.975, dof))


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
