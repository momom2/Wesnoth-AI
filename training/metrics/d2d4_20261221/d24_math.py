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
from tools.pg_adam_step import group_norms, norm, squares
from wesnoth_ai.param_groups import group_of

BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
IDLE = 1e-3                  # |û| under this: idle (about 50 steps without a gradient)
EPS_MULT = 10.0              # √v̂ under this many ε: ε is 1/11 of the denominator or more
NOISE_R = 0.229              # pure noise's root mean square of û, √((1 − β1)/(1 + β1)) (levers.md)
STEP_NORM = 0.229            # the run's mean update_norm, the references' scale (v3_walk.py's OBS_STEP 0.2292)
NEAR_LINE = 0.2              # an X this close to a word's line is read at the line (prereg.md, change 2)
LINE_TOL = 1e-9              # "within 0.2" includes 0.2 itself, past float rounding (prereg.md, change 3)
MIN_MEAN_AGE = 98.0          # the 0.99 average at its steady state (mean age 99 steps; prereg.md, change 2)
MIN_GAP = 0.01               # a shortfall of r̄ below 0.229 smaller than this is not split (prereg.md, change 3)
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
    return dist / update_rms * STEP_NORM


def ema_bar(teaching: Mapping, step: int) -> List[str]:
    """The 0.99 average's kept copy at its steady state: at the step, and
    its mean age at least MIN_MEAN_AGE (pg_ema.py writes `teaching.ema`)."""
    bars = []
    if int(teaching.get("step", -1)) != step:
        bars.append(f"the average is at step {teaching.get('step')}")
    ema = teaching.get("ema") or {}
    age = ema.get("mean_age")
    if age is None or float(age) < MIN_MEAN_AGE:
        bars.append(f"the 0.99 average's mean age is {age}, under {MIN_MEAN_AGE:g} (started again at step "
                    f"{ema.get('start_step')}, {ema.get('updates')} updates)")
    return bars


def d2_words(x: float) -> str:
    """The words by X (prereg.md, "Words", as changes 2 and 3 have them).
    The references, scaled to the run's step: pure noise 6.7; cancellation
    6.5 at 0.2 and 6.2 at 0.35; a constant part of 0.001 of the energy
    7.3, of 0.01 about 10.8. 6.6 splits the words only: it is no line."""
    if x < 6.0:
        words = ("under 6.0: shorter than every case in v3_walk.txt; the weights come back toward their average "
                 "within about 100 steps (curvature or cancellation at that span)")
    elif x < 6.6:
        words = ("6.0 to 6.6: at or below pure noise's 6.7, as mild cancellation (6.5 at 0.2, 6.2 at 0.35) or a "
                 "restoring force at this span would give; the references had a flat loss, so they do not say "
                 "which")
    elif x < 7.0:
        words = "6.6 to 7.0: at pure noise's level (6.7), consistent with no curvature at this span"
    elif x < 11.0:
        words = ("7.0 to 11: a persistent part beside the jitter, up to about 0.01 of the energy (0.001 reads "
                 "7.3, 0.01 about 10.8, pure noise 6.7)")
    else:
        words = ("11 or more: a constant part of 0.01 or more, at odds with D1's 22 (under pure noise's 30 to "
                 "32); said so, not explained away")
    near = [line for line in (6.0, 7.0, 11.0) if abs(x - line) <= NEAR_LINE + LINE_TOL]
    if near:
        words += (f"; X is within {NEAR_LINE} of the line at {near[0]:g}: read at the line, and D2 is read again "
                  f"at the step-7,000 stop before anything is acted on")
    return words


def adam_counts(opt_state: Mapping, names: Sequence[str], sizes: Mapping[str, int], step: int,
                beta1: float = BETA1, beta2: float = BETA2, eps: float = EPS) -> Dict:
    """D4's counts from an Adam state_dict whose parameters are `names` in
    order. û is torch's Adam step divided by the learning rate, computed in
    torch's order (torch/optim/adam.py, `_single_tensor_adam`): the
    denominator √v / √(1 − β2^t) + ε, then m over it, over 1 − β1^t."""
    ids: List[int] = [i for g in opt_state["param_groups"] for i in g["params"]]
    if len(ids) != len(names):
        raise ValueError(f"the state holds {len(ids)} parameters, the names {len(names)}")
    st = opt_state["state"]
    groups: Dict[str, Dict] = {}
    t_max, below, above = 0, [], []
    for i, name in zip(ids, names):
        g = groups.setdefault(group_of(name), {"coords": 0, "no_state": 0, "v_zero": 0, "eps10": 0,
                                               "eps10_active": 0, "idle": 0,
                                               "active": 0, "sum_u2": 0.0, "sum_u2_active": 0.0,
                                               "sum_u2_full": 0.0, "full": True, "skipped": 0.0})
        n = int(sizes[name])
        g["coords"] += n
        s = st.get(i)
        if not s or "exp_avg" not in s:
            g["no_state"] += n
            g["idle"] += n
            g["skipped"] += n
            continue
        t = int(float(s["step"]))
        t_max = max(t_max, t)
        g["skipped"] += n * max(0, step - t) / step     # its steps without a gradient, weighted by coordinates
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
        idle = a < IDLE
        u2 = u.double().square()
        g["v_zero"] += int((v == 0).sum())
        eps10 = (v > 0) & ((v / bc2).sqrt() < EPS_MULT * eps)
        g["eps10"] += int(eps10.sum())
        g["eps10_active"] += int((eps10 & ~idle).sum())     # count 3 among the moving: the ε words' count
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
    tot = {"no_state": 0, "v_zero": 0, "eps10": 0, "eps10_active": 0, "idle": 0, "active": 0, "sum_u2": 0.0,
           "sum_u2_active": 0.0, "floor_count": 0.0, "skipped": 0.0}
    for name, g in groups.items():
        s_active = math.sqrt(g["sum_u2_active"] / g["active"]) if g["active"] else None
        floor = 2 * IDLE * PHI0 / s_active if s_active else 0.0
        floor_count = floor * g["active"]
        with_grad = g["coords"] - g["no_state"] - g["v_zero"]
        out_groups[name] = {
            "coords": g["coords"], "no_state": g["no_state"], "v_zero": g["v_zero"], "eps10": g["eps10"],
            "eps10_share_of_with_gradient": g["eps10"] / with_grad if with_grad else None,
            "eps10_active": g["eps10_active"],
            "eps10_share_of_moving": g["eps10_active"] / g["active"] if g["active"] else None,
            "idle": g["idle"], "active": g["active"], "idle_share": g["idle"] / g["coords"],
            "floor": floor, "idle_less_floor_share": (g["idle"] - floor_count) / g["coords"],
            "r_all": math.sqrt(g["sum_u2"] / g["coords"]), "r_active": s_active,
            "skipped_share": g["skipped"] / g["coords"],
            "u_norm_full": math.sqrt(g["sum_u2_full"]) if g["full"] else None,
            "u_norm_any": math.sqrt(g["sum_u2"])}
        all_coords += g["coords"]
        for k in ("no_state", "v_zero", "eps10", "eps10_active", "idle", "active", "sum_u2", "sum_u2_active",
                  "skipped"):
            tot[k] += g[k]
        tot["floor_count"] += floor_count
    every_full = not below
    r_all = math.sqrt(tot["sum_u2"] / all_coords)
    r_active = math.sqrt(tot["sum_u2_active"] / tot["active"]) if tot["active"] else None
    whole = {
        "coords": all_coords, "no_state": tot["no_state"], "v_zero": tot["v_zero"], "eps10": tot["eps10"],
        "eps10_active": tot["eps10_active"],
        "idle": tot["idle"], "idle_share": tot["idle"] / all_coords,
        "floor_count": tot["floor_count"],
        "f": (tot["idle"] - tot["floor_count"]) / all_coords,
        "r_all": r_all, "r_active": r_active,             # step 6,000's alone: reported, no words on them
        "skipped_share": tot["skipped"] / all_coords,
        "u_norm_all": math.sqrt(tot["sum_u2"]) if every_full else None}
    return {"groups": out_groups, "whole": whole, "t_max": t_max, "tensors_below_step": below,
            "tensors_above_step": above}


def window_r(update_rms: float, lr: float, coords: int) -> float:
    """r̄: the root mean square of update_norm over D2's window (steps
    5,801-6,000), over lr·√N, so the window's r, not one step's."""
    return update_rms / (lr * math.sqrt(coords))


def shortfall_parts(r_bar: float, f: float) -> Dict[str, Optional[float]]:
    """r̄'s shortfall below pure noise's 0.229, split (prereg.md, change 3).
    An idle coordinate's û is about 0, so r̄² ≈ (1 − f) r_M², r_M the
    moving coordinates' r, and (0.229 − r̄) = (r_M − r̄) + (0.229 − r_M):
    the idle coordinates' part and the moving coordinates' part. f is the
    idle share less the floor (coordinates in the floor by chance count as
    moving), taken as 0 if negative. No split when r̄ is within MIN_GAP of
    0.229 or above it; the moving part is negative when r_M is above
    0.229."""
    r_m = r_bar / math.sqrt(1.0 - max(0.0, f))
    gap = NOISE_R - r_bar
    if gap < MIN_GAP:
        return {"r_bar": r_bar, "r_moving": r_m, "idle_part": None, "active_part": None}
    return {"r_bar": r_bar, "r_moving": r_m, "idle_part": (r_m - r_bar) / gap, "active_part": (NOISE_R - r_m) / gap}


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
            beside[name] = {"state": lr * g["u_norm_any"], "logged": want,
                            "why": ("a tensor that skipped a step: the state's number may hold an earlier step's "
                                    "update; not compared") if got is None else "no logged norm"}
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


def d4_words(counts: Dict, split: Mapping) -> Dict[str, str]:
    """The words on the ε count among moving coordinates and on the split
    of r̄'s shortfall (prereg.md, D4, as changes 2 and 3 have them)."""
    past = {name: g["eps10_share_of_moving"] for name, g in counts["groups"].items()
            if g["eps10_share_of_moving"] is not None and g["eps10_share_of_moving"] >= 0.01}
    if not past:
        eps_words = ("ε at 1/11 of the denominator or more for under 1% of every group's moving coordinates: "
                     "A2's finding (ε is not a cap) is confirmed")
    else:
        eps_words = ("past 1% of a group's moving coordinates, ε is 1/11 of the denominator or more: "
                     + ", ".join(f"{k} {v:.2%}" for k, v in sorted(past.items())))
    w = counts["whole"]
    r_bar, part = split["r_bar"], split["idle_part"]
    head = (f"f = {w['f']:.2%} of the coordinates idle less the floor; r̄ {r_bar:.4f} over steps 5,801-6,000 "
            f"(step 6,000 alone: r_all {w['r_all']:.4f}, no words on it)")
    if r_bar >= NOISE_R:
        idle_words = f"{head}; r̄ is at or above pure noise's 0.229: no shortfall to split"
    elif part is None:
        idle_words = f"{head}; r̄ is within {MIN_GAP} of pure noise's 0.229: the shortfall is too small to split"
    elif split["active_part"] < 0:
        idle_words = (f"{head}; the idle coordinates carry all of r̄'s shortfall below 0.229, and the moving ones "
                      f"read above pure noise (r_M {split['r_moving']:.4f})")
    else:
        pct = math.floor(100 * part)          # truncated, so the printed share never sits past a band it is under
        share = (f"{head}; of r̄'s shortfall below 0.229, the idle coordinates carry {pct}% and the moving "
                 f"ones {100 - pct}% (r_M {split['r_moving']:.4f})")
        if part >= 0.5:
            idle_words = f"{share}: idle coordinates carry most of it"
        elif part >= 0.2:
            idle_words = f"{share}: idle coordinates are a material part of it"
        elif part >= 0.05:
            idle_words = f"{share}: idle coordinates are a minor part of it"
        else:
            idle_words = (f"{share}: idle coordinates are not a part of it; it is in the coordinates that move: "
                          f"v's lag, cancellation (D5's cosine would separate it), gradients that lapsed for "
                          f"under about 50 steps, or ε's damping")
    if w["skipped_share"] >= 0.01:
        idle_words += (f"; {w['skipped_share']:.1%} of the coordinates' steps were taken without them (tensors "
                       f"that skipped steps, or never stepped)")
    return {"eps": eps_words, "idle": idle_words}


def sizes_of(ck: Mapping, names: Sequence[str]) -> Dict[str, int]:
    """Each trained tensor's number of coordinates, from a checkpoint."""
    out = {}
    for name in names:
        owner, _, key = name.partition(".")
        out[name] = int(ck[f"{owner}_state"][key].numel())
    return out
