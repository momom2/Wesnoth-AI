"""The calibration reading's arithmetic on stored laws (numpy, no torch).

A decision's law is kept as one segment of log weights over its legal
actions, with the place of the logged action in it. Tempering at tau
(beta = 1 / tau) gives

    log q_beta(i) = beta v_i - log sum_j exp(beta v_j)

which is the law tools/raw_player.py's `pick_index` draws from at
temperature tau when v is the log of the joint priors (form a), and the joint
tempering of the factors' law when v is the sum of the factors' log laws
(form b). The per-factor form (c) is a sum of such terms, one per factor of
the logged action (actor, type, target, weapon), each over its own factor's
legal entries.

-log q_beta(logged) is convex in beta for each segment (a log-sum-exp of
linear functions less a linear one), so the mean over decisions is convex
and a golden-section search on beta finds its one minimum. The KL estimate
at beta is mean(logged log p - log q_beta(logged)): `logged` is the players'
log probability of the action they sampled at temperature 1, so the mean is
an unbiased estimate of KL(player || q_beta), and its minimum over beta is
the best temperature's.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# The registered grid of temperatures (prereg.md); 1.0 first, the network's own law.
GRID = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4)
# The search's bracket on tau: 0.2 to 2.0 (beta 0.5 to 5). A minimum at
# either end is reported as at the edge, not as a found minimum.
TAU_LO, TAU_HI = 0.2, 2.0
BETA_TOL = 1e-7
_GOLD = (math.sqrt(5.0) - 1.0) / 2.0


@dataclass
class Segments:
    """Laws as segments: `vals` concatenated (float64), segment s is
    vals[off[s]:off[s+1]], `idx[s]` the logged entry's place in it."""
    vals: np.ndarray
    off: np.ndarray
    idx: np.ndarray
    seg: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.vals = np.asarray(self.vals, dtype=np.float64)
        self.off = np.asarray(self.off, dtype=np.int64)
        self.idx = np.asarray(self.idx, dtype=np.int64)
        lengths = np.diff(self.off)
        if len(lengths) != len(self.idx):
            raise ValueError(f"{len(lengths)} segments, {len(self.idx)} logged places")
        if (lengths <= 0).any():
            raise ValueError("an empty segment: every law holds its logged action")
        if ((self.idx < 0) | (self.idx >= lengths)).any():
            raise ValueError("a logged place outside its segment")
        self.seg = np.repeat(np.arange(len(lengths)), lengths)

    def __len__(self) -> int:
        return len(self.idx)

    def _lse(self, beta: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(z = beta v, each segment's log-sum-exp of z, exp(z - max))."""
        z = beta * self.vals
        m = np.maximum.reduceat(z, self.off[:-1])
        e = np.exp(z - m[self.seg])
        s = np.add.reduceat(e, self.off[:-1])
        return z, m + np.log(s), e

    def nll(self, beta: float) -> np.ndarray:
        """[N]: -log q_beta(logged)."""
        z, lse, _ = self._lse(beta)
        return lse - z[self.off[:-1] + self.idx]

    def entropy(self, beta: float) -> np.ndarray:
        """[N]: each tempered law's entropy, nats."""
        z, lse, e = self._lse(beta)
        s = np.add.reduceat(e, self.off[:-1])
        mean_z = np.add.reduceat(e * z, self.off[:-1]) / s
        return lse - mean_z

    def mass(self, beta: float) -> np.ndarray:
        """[N]: the tempered law's total (1 up to rounding)."""
        z, lse, _ = self._lse(beta)
        return np.add.reduceat(np.exp(z - lse[self.seg]), self.off[:-1])


@dataclass
class Paths:
    """Form (c): per decision, the logged action's factors, each a
    `Segments` over the decisions that have that factor (`ids`)."""
    n: int
    parts: List[Tuple[Segments, np.ndarray]]

    def nll(self, beta: float) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float64)
        for seg, ids in self.parts:
            if len(seg):
                out[ids] += seg.nll(beta)          # a decision has each factor once at most
        return out


def golden(f: Callable[[float], float], lo: float, hi: float, tol: float = BETA_TOL) -> Tuple[float, float]:
    """(x, f(x)) at the minimum of a unimodal f on [lo, hi]."""
    a, b = lo, hi
    c, d = b - _GOLD * (b - a), a + _GOLD * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - _GOLD * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLD * (b - a)
            fd = f(d)
    x = (a + b) / 2.0
    return x, f(x)


def best_tau(nll: Callable[[float], np.ndarray], logged: np.ndarray,
             select: Optional[np.ndarray] = None) -> Dict[str, float]:
    """The temperature minimizing the mean KL over the selected decisions
    (all by default): tau, its KL, the KL at tau = 1, and whether the
    minimum lies at the bracket's edge."""
    sel = np.ones(len(logged), dtype=bool) if select is None else select
    base = float(logged[sel].mean())

    def f(beta: float) -> float:
        return base + float(nll(beta)[sel].mean())

    beta, kl = golden(f, 1.0 / TAU_HI, 1.0 / TAU_LO)
    edge = beta - 1.0 / TAU_HI < 1e-5 or 1.0 / TAU_LO - beta < 1e-5
    return {"tau": 1.0 / beta, "kl": kl, "kl_1": f(1.0), "edge": bool(edge)}


def share(kl_best: float, kl_1: float) -> float:
    """The calibration share C = 1 - KL_best / KL_1 (undefined, NaN, when
    the KL at tau = 1 is under 1e-6 nats: nothing to share)."""
    return 1.0 - kl_best / kl_1 if abs(kl_1) >= 1e-6 else float("nan")


def jackknife(values: Sequence[float]) -> float:
    """The leave-one-cluster-out standard error of the full-sample statistic,
    from the G leave-one-out values."""
    v = np.asarray(values, dtype=np.float64)
    g = len(v)
    if g < 2:
        return float("nan")
    return float(math.sqrt((g - 1) / g * ((v - v.mean()) ** 2).sum()))


def tau_by_game(nll: Callable[[float], np.ndarray], logged: np.ndarray, games: np.ndarray) -> Dict[str, object]:
    """The best temperature over all decisions, with jackknife errors (by
    game) on tau, its KL and the calibration share; the leave-one-game-out
    values too (by game, in sorted order), for paired errors between two
    networks read on the same decisions."""
    full = best_tau(nll, logged)
    names, taus, kls, shares = [], [], [], []
    for g in np.unique(games):
        r = best_tau(nll, logged, games != g)
        names.append(str(g))
        taus.append(r["tau"])
        kls.append(r["kl"])
        shares.append(share(r["kl"], r["kl_1"]))
    return {**full, "C": share(full["kl"], full["kl_1"]), "tau_se": jackknife(taus), "kl_se": jackknife(kls),
            "C_se": jackknife(shares), "games": int(len(taus)),
            "loo": {"games": names, "tau": taus, "C": shares}}


def pack(vectors: Sequence[np.ndarray], places: Sequence[int], dtype=np.float64) -> Tuple[np.ndarray, np.ndarray,
                                                                                            np.ndarray]:
    """(vals, off, idx) of per-decision vectors, for `Segments`."""
    lengths = np.array([len(v) for v in vectors], dtype=np.int64)
    off = np.zeros(len(vectors) + 1, dtype=np.int64)
    np.cumsum(lengths, out=off[1:])
    vals = np.concatenate([np.asarray(v, dtype=dtype) for v in vectors]) if vectors else np.zeros(0, dtype)
    return vals, off, np.asarray(places, dtype=np.int64)
