"""The verification's simulation of the registered reading (written apart
from the record's s4_rule.py).

Per simulated run, steps S - 19 .. END:
- update_norm squared per step by a stationary bootstrap (random block
  lengths, mean 100) of steps 2,001-4,600, plus an optional linear drift;
- u20_t, its mean over steps t - 19 .. t;
- the iterate's KL on the probe's games, x_t = trend_t + tie (u20_t - mean)
  + e_t, e an AR(1) per step (plus an optional slow AR(1));
- each average's reading under the null (the KL linear in the weights): the
  average of the iterates' readings, computed by WeightEMA's own recursion
  (avg starts at x_S; update t: avg <- d_t avg + (1 - d_t) x, d_t =
  min(decay, (1 + t)/(2 + t))), recorded at the probe steps;
- d_P = x_P - avg_P at the counted rows (16 a decay, S = 5,000).
Benefits are added afterwards (v4)."""
import math

import numpy as np
from scipy.signal import lfilter

from vcommon import COEF, WIN, t_quantile_975, update_squares

S = 5000
END = 9000
DECAYS = (0.99, 0.998)
NEED = {0.99: 200, 0.998: 1000}
ROWS = {d: [p for p in range(S + 200, 20001, 200) if p - S >= NEED[d]][:16] for d in DECAYS}
FIRST = S - WIN + 1                 # the first per-step u simulated
NSTEPS = END - FIRST + 1
SRC = update_squares(4600)[2000:4600]   # steps 2,001-4,600
MU = float(SRC.mean())
T15 = t_quantile_975(15)


def boot_u(rng, n, mean_block=100):
    """n runs of per-step update_norm squared over steps FIRST .. END."""
    t = np.arange(NSTEPS)
    new = rng.random((n, NSTEPS)) < 1.0 / mean_block
    new[:, 0] = True
    start = np.maximum.accumulate(np.where(new, t[None, :], 0), axis=1)
    offset = np.take_along_axis(rng.integers(0, len(SRC), (n, NSTEPS)), start, axis=1)
    return SRC[(offset + t[None, :] - start) % len(SRC)]


def ar1(rng, n, length, T, sd):
    """n AR(1) paths of time constant T steps and stationary sd."""
    if sd <= 0.0:
        return np.zeros((n, length))
    rho = math.exp(-1.0 / T)
    burn = int(10 * T) + 10
    z = rng.standard_normal((n, length + burn))
    return lfilter([sd * math.sqrt(1.0 - rho * rho)], [1.0, -rho], z, axis=1)[:, burn:]


def simulate(rng, n, tie=COEF, e_T=5.0, e_sd=0.0226, slow=None, drift=0.0, trend=None):
    """Per decay: d (n x 16), u_P, u-bar over the span's steps, the average's own mean of u20 at P,
    and the rows' plain benefit carrier 'avg_u' (the same as the last; kept by name for v4)."""
    u = boot_u(rng, n)
    if drift:
        u = u + drift * (np.arange(FIRST, END + 1) - 7000.0)[None, :]
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(u, axis=1)], axis=1)
    u20 = (cs[:, WIN:] - cs[:, :-WIN]) / WIN                  # steps S .. END
    length = END - S + 1
    x = tie * (u20 - MU) + ar1(rng, n, length, e_T, e_sd)
    if slow is not None:
        x += ar1(rng, n, length, slow[0], slow[1])
    if trend is not None:
        x += trend[None, :]
    # the averages, by the recursion; stacked: [decay, series (x, u20), run]
    series = np.stack([x, u20])                                # (2, n, length)
    avg = np.repeat(series[None, :, :, 0], len(DECAYS), axis=0).copy()
    beta = np.array(DECAYS)[:, None, None]
    want = set(ROWS[0.99]) | set(ROWS[0.998])
    rec = {}
    for t in range(length - 1):
        dt = np.minimum(beta, (1.0 + t) / (2.0 + t))
        avg = dt * avg + (1.0 - dt) * series[None, :, :, t + 1]
        step = S + t + 1
        if step in want:
            rec[step] = avg.copy()
    out = {}
    for i, decay in enumerate(DECAYS):
        cols = [P - S for P in ROWS[decay]]
        d = x[:, cols] - np.stack([rec[P][i, 0] for P in ROWS[decay]], axis=1)
        uP = u20[:, cols]
        lo, hi = ROWS[decay][0] - WIN + 1, ROWS[decay][-1]
        ubar = u[:, lo - FIRST:hi - FIRST + 1].mean(axis=1)
        ema_u = np.stack([rec[P][i, 1] for P in ROWS[decay]], axis=1)
        out[decay] = {"d": d, "uP": uP, "ubar": ubar, "ema_u": ema_u}
    return out


def rule(est, se):
    return est > T15 * se


def forms(d, uP, ubar, ema_u, coef=COEF):
    """(estimate, reported standard error, fires) per form; F1 is the registered one, with the rho-hat rule."""
    n = d.shape[1]
    res = {}
    res["F0 plain mean"] = (d.mean(1), d.std(1, ddof=1) / math.sqrt(n))
    adj = d - coef * (uP - ubar[:, None])
    est, se = adj.mean(1), adj.std(1, ddof=1) / math.sqrt(n)
    a = adj - est[:, None]
    rho = (a[:, 1:] * a[:, :-1]).sum(1) / (a * a).sum(1)
    infl = np.where(rho > 0.5, np.sqrt((1.0 + rho) / np.maximum(1.0 - rho, 1e-9)), 1.0)
    res["F1 registered (span u-bar, rho rule)"] = (est, se * infl)
    adj2 = d - coef * (uP - uP.mean(1, keepdims=True))
    res["F2 rows' own u-bar, adjusted rows' SE"] = (adj2.mean(1), adj2.std(1, ddof=1) / math.sqrt(n))
    adj6 = d - coef * (uP - ema_u)
    res["F6 the average's own mean of u"] = (adj6.mean(1), adj6.std(1, ddof=1) / math.sqrt(n))
    return {k: (e, s, rule(e, s)) for k, (e, s) in res.items()}, rho


def run_batches(seed, total, batch=1000, **kw):
    rng = np.random.default_rng(seed)
    parts = [simulate(rng, batch, **kw) for _ in range(total // batch)]
    return {dec: {k: np.concatenate([p[dec][k] for p in parts]) for k in parts[0][dec]} for dec in DECAYS}
