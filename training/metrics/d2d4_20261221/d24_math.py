"""D2's distance and D4's counts on tensors (prereg.md, "D2" and "D4").

The repository's `tools.pg_adam_step` gives `squares`, `norm` and
`group_norms` (the logs' sums, float64 per tensor) and
`wesnoth_ai.param_groups.group_of`; the caller puts the repository on
sys.path first.
"""
from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence

import torch

BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
IDLE = 1e-3                  # |û| under this: idle (about 50 steps without a gradient)
EPS_MULT = 10.0              # √v̂ under this many ε: ε is 10% of the denominator or more
NOISE_R = 0.229              # pure noise's root mean square of û (levers.md)
PHI0 = 0.3989422804014327    # the standard normal density at 0


def tensors(ck: Mapping, names: Sequence[str]) -> Dict[str, torch.Tensor]:
    """A checkpoint's trained tensors by namespaced name, as float32."""
    out = {}
    for name in names:
        owner, _, key = name.partition(".")
        out[name] = ck[f"{owner}_state"][key].to(torch.float32)
    return out


def distance(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor], names: Sequence[str]) -> Dict:
    """‖b − a‖ over `names`, with its groups, summed as the logs sum."""
    from tools.pg_adam_step import group_norms, norm, squares
    for n in names:
        if a[n].shape != b[n].shape:
            raise ValueError(f"{n}: shapes {tuple(a[n].shape)} and {tuple(b[n].shape)}")
    sums = squares({n: b[n] - a[n] for n in names})
    total = norm(sums)
    groups = group_norms(sums)
    trunk = groups.get("trunk", 0.0)
    return {"distance": total, "groups": groups,
            "trunk_share_of_square": (trunk * trunk) / (total * total) if total else None}


def scaled(dist: float, update_rms: float) -> float:
    """X: the distance in units of the run's step norm at 0.229 (D1's scaling)."""
    return dist / update_rms * NOISE_R


def d2_words(x: float) -> str:
    if x < 6.0:
        return ("under 6.0: shorter than every simulated case; the weights come back toward their average "
                "within about 100 steps (curvature or cancellation at that span)")
    if x < 7.0:
        return "6.0 to 7.0: the jitter about the average is pure noise's, as D1 read over 1,000 steps"
    if x < 11.0:
        return "7.0 to 11: a small persistent part beside the jitter, between 0.001 and 0.01 of the energy"
    return ("11 or more: a constant part of 0.01 or more, at odds with D1's 22 (under pure noise's 30 to 32); "
            "said so, not explained away")


def adam_counts(opt_state: Mapping, names: Sequence[str], sizes: Mapping[str, int], step: int,
                beta1: float = BETA1, beta2: float = BETA2, eps: float = EPS) -> Dict:
    """D4's counts from an Adam state_dict whose parameters are `names` in
    order. û is torch's Adam step divided by the learning rate, computed in
    torch's order (torch/optim/adam.py, `_single_tensor_adam`): the
    denominator √v / √(1 − β2^t) + ε, then m over it, over 1 − β1^t."""
    from wesnoth_ai.param_groups import group_of
    ids: List[int] = [i for g in opt_state["param_groups"] for i in g["params"]]
    if len(ids) != len(names):
        raise ValueError(f"the state holds {len(ids)} parameters, the names {len(names)}")
    st = opt_state["state"]
    groups: Dict[str, Dict] = {}
    t_max, below, above = 0, [], []
    for i, name in zip(ids, names):
        g = groups.setdefault(group_of(name), {"coords": 0, "no_state": 0, "v_zero": 0, "eps10": 0, "idle": 0,
                                               "active": 0, "sum_u2": 0.0, "sum_u2_active": 0.0,
                                               "sum_u2_full": 0.0, "full": True})
        n = int(sizes[name])
        g["coords"] += n
        s = st.get(i)
        if not s or "exp_avg" not in s:
            g["no_state"] += n
            g["idle"] += n
            continue
        t = int(float(s["step"]))
        t_max = max(t_max, t)
        if t > step:
            above.append((name, t))
        m = s["exp_avg"].to(torch.float32)
        v = s["exp_avg_sq"].to(torch.float32)
        if m.numel() != n or v.numel() != n:
            raise ValueError(f"{name}: the state's sizes {m.numel()}, {v.numel()} against the weights' {n}")
        bc1, bc2 = 1 - beta1 ** t, 1 - beta2 ** t
        denom = v.sqrt() / math.sqrt(bc2) + eps
        u = m / denom / bc1
        a = u.abs()
        u2 = u.double().square()
        idle = a < IDLE
        g["v_zero"] += int((v == 0).sum())
        g["eps10"] += int(((v > 0) & ((v / bc2).sqrt() < EPS_MULT * eps)).sum())
        g["idle"] += int(idle.sum())
        g["active"] += int((~idle).sum())
        total_u2 = float(u2.sum())
        g["sum_u2"] += total_u2
        g["sum_u2_active"] += float(u2[~idle].sum())
        if t == step:
            g["sum_u2_full"] += total_u2
        else:
            g["full"] = False
            below.append((name, t))
    out_groups, all_coords = {}, 0
    tot = {"no_state": 0, "v_zero": 0, "eps10": 0, "idle": 0, "active": 0, "sum_u2": 0.0, "sum_u2_active": 0.0,
           "floor_count": 0.0}
    for name, g in groups.items():
        s_active = math.sqrt(g["sum_u2_active"] / g["active"]) if g["active"] else None
        floor = 2 * IDLE * PHI0 / s_active if s_active else 0.0
        floor_count = floor * g["active"]
        with_grad = g["coords"] - g["no_state"] - g["v_zero"]
        out_groups[name] = {
            "coords": g["coords"], "no_state": g["no_state"], "v_zero": g["v_zero"], "eps10": g["eps10"],
            "eps10_share_of_with_gradient": g["eps10"] / with_grad if with_grad else None,
            "idle": g["idle"], "idle_share": g["idle"] / g["coords"],
            "floor": floor, "idle_less_floor_share": (g["idle"] - floor_count) / g["coords"],
            "r_all": math.sqrt(g["sum_u2"] / g["coords"]), "r_active": s_active,
            "u_norm_full": math.sqrt(g["sum_u2_full"]) if g["full"] else None}
        all_coords += g["coords"]
        for k in ("no_state", "v_zero", "eps10", "idle", "active", "sum_u2", "sum_u2_active"):
            tot[k] += g[k]
        tot["floor_count"] += floor_count
    every_full = not below
    whole = {
        "coords": all_coords, "no_state": tot["no_state"], "v_zero": tot["v_zero"], "eps10": tot["eps10"],
        "idle": tot["idle"], "idle_share": tot["idle"] / all_coords,
        "floor_count": tot["floor_count"],
        "f": (tot["idle"] - tot["floor_count"]) / all_coords,
        "r_all": math.sqrt(tot["sum_u2"] / all_coords),
        "r_active": math.sqrt(tot["sum_u2_active"] / tot["active"]) if tot["active"] else None,
        "u_norm_all": math.sqrt(tot["sum_u2"]) if every_full else None}
    return {"groups": out_groups, "whole": whole, "t_max": t_max, "tensors_below_step": below,
            "tensors_above_step": above}


def logged_bar(counts: Dict, row: Mapping, lr: float, tol: float = 1e-3) -> Dict:
    """The state gives the logged step: lr × ‖û‖ against the row's
    update_norms, for every group whose tensors all have t = step, and the
    whole against update_norm when every tensor has."""
    checks, beside, ok = {}, {}, True
    logged = row.get("update_norms") or {}
    for name, g in counts["groups"].items():
        want = logged.get(name)
        got = None if g["u_norm_full"] is None else lr * g["u_norm_full"]
        if got is None or want is None:
            beside[name] = {"state": None if g["u_norm_full"] is None else lr * g["u_norm_full"], "logged": want,
                            "why": "a tensor below the step" if got is None else "no logged norm"}
            continue
        rel = abs(got - want) / want if want else (0.0 if got == 0 else math.inf)
        checks[name] = {"state": got, "logged": want, "relative": rel, "ok": rel <= tol}
        ok = ok and rel <= tol
    whole = counts["whole"]["u_norm_all"]
    if whole is not None:
        got, want = lr * whole, float(row["update_norm"])
        rel = abs(got - want) / want
        checks["whole"] = {"state": got, "logged": want, "relative": rel, "ok": rel <= tol}
        ok = ok and rel <= tol
    return {"ok": ok and bool(checks), "checks": checks, "beside": beside}


def d4_words(counts: Dict) -> Dict[str, str]:
    past = {name: g["eps10_share_of_with_gradient"] for name, g in counts["groups"].items()
            if g["eps10_share_of_with_gradient"] is not None and g["eps10_share_of_with_gradient"] >= 0.01}
    if not past:
        eps_words = "under 1% in every group with a gradient: A2's finding (ε is not a cap) is confirmed"
    else:
        eps_words = "past 1%: " + ", ".join(f"{k} {v:.2%}" for k, v in sorted(past.items()))
    f = counts["whole"]["f"]
    if f >= 0.05:
        idle_words = (f"f = {f:.2%}, 5% or more: idle coordinates are a material part of r's shortfall below "
                      f"0.229")
    elif f >= 0.02:
        idle_words = f"f = {f:.2%}, 2% to 5%: idle coordinates are a minor part of r's shortfall"
    else:
        idle_words = (f"f = {f:.2%}, under 2%: idle coordinates are not a part of r's shortfall; it is v's lag or "
                      f"cancellation, which D5's cosine would separate")
    return {"eps": eps_words, "idle": idle_words}


def sizes_of(ck: Mapping, names: Sequence[str]) -> Dict[str, int]:
    """Each trained tensor's number of coordinates, from a checkpoint."""
    out = {}
    for name in names:
        owner, _, key = name.partition(".")
        out[name] = int(ck[f"{owner}_state"][key].numel())
    return out


def first_missing(rows: Mapping[int, Mapping], first: int, last: int) -> Optional[int]:
    for s in range(first, last + 1):
        if s not in rows:
            return s
    return None
