"""D3 from the calibration reading's rows (prereg.md, "D3 from the stored
rows, added before any reading of it"): which factor of an action holds a
network's gap to s1040 on the probe's decisions.

Each network's rows hold, at every decision, its log law for each factor
of the logged action on the logged path (c1_step.py `StepReader._path`,
stored by c1_post.py `laws_npz` as `c_<factor>_vals/off/idx/ids`): the
actor (which unit, or which recruit or end slot, acts), the type (attack
or move, for a unit), the target (the hex of a move or an attack, the
castle hex of a recruit) and the weapon (attacks only). Here, for a
network N against s1040 on the same decisions:

- Δ_f, the mean over decisions of (−log q_N,f + log q_s1040,f), zero where
  the logged action has no such factor. The players' term cancels, so the
  factors' Δ sum to KL_N − KL_s1040 at tau = 1; each network's own
  mean(logged − Σ_f log q_f) is checked against its `kl_a` at tau = 1 in
  the readings, within 1e-6, and so is the sum, or the reading refuses.
- The same by the logged action's kind, each factor's share of the gap,
  and R_f = CE_N,f / CE_s1040,f (CE_X,f the mean of −log q_X,f over the
  decisions that have the factor).
- At move decisions, S_hex = Δ_target / Δ_all and Q = R_target / R_actor,
  read against the registered lines: heavy on the hex when S_hex − 2 SE ≥
  0.6 and Q − 2 SE ≥ 1.25.

Errors are leave-one-game-out jackknife errors (c1_calc.jackknife), each
statistic recomputed whole without a game. Numpy only; reads this
folder's `c1_rows/<mode>_*.npz` and its readings (`c1_readings.jsonl` for
the probe, `c1_checks.jsonl` for the one-game check), nothing of the
run's. Writes `d3_factors[_game].txt` and `.json` (the text on stdout too).

    python d3_factors.py [--mode probe|game]

Exit 0 with the reading, 3 on a refusal (said in one line).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import c1_calc as C  # noqa: E402  (numpy only)

FACTORS = ("actor", "type", "target", "weapon")
KINDS = {0: "attack", 1: "move", 2: "recruit", 3: "end_turn"}   # c1_sum.py's KINDS (server_priors' codes)
KIND_MOVE = 1
REF = "s1040"
NETS = ("s1024", "leg4000", "leg5000")                         # s1024 is the control: two teachers
DECIDING = ("leg5000", "leg4000")                              # the first one read decides (prereg)
TOL = 1e-6                                                     # the registered bar on the KL sums
HEX_SHARE, HEX_Q = 0.6, 1.25                                   # the registered line "heavy on the hex"


class Refused(Exception):
    pass


def load(mode: str, net: str, folder: Path = HERE) -> Optional[Dict[str, np.ndarray]]:
    """One network's rows: per decision, its log q of each factor of the
    logged action (zero where absent) and which factors it has; None when
    the network's rows do not exist."""
    path = folder / "c1_rows" / f"{mode}_{net}.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    n = len(d["logged"])
    lq = np.zeros((n, len(FACTORS)), dtype=np.float64)
    has = np.zeros((n, len(FACTORS)), dtype=bool)
    for f, name in enumerate(FACTORS):
        vals, off, idx, ids = (d[f"c_{name}_{x}"] for x in ("vals", "off", "idx", "ids"))
        if len(off) != len(ids) + 1 or len(idx) != len(ids) or off[-1] != len(vals):
            raise Refused(f"{net}: the {name} factor's segments do not fit their decisions")
        if len(ids) and ((idx < 0) | (idx >= np.diff(off))).any():
            raise Refused(f"{net}: a logged {name} entry lies outside its law")
        if len(np.unique(ids)) != len(ids) or (len(ids) and (ids.min() < 0 or ids.max() >= n)):
            raise Refused(f"{net}: the {name} factor's decision ids are not distinct decisions")
        lq[ids, f] = vals[off[:-1] + idx]
        has[ids, f] = True
    if not has[:, 0].all():
        raise Refused(f"{net}: a decision has no actor factor")
    return {"games": d["games"][d["game"]], "side": d["side"], "index": d["index"], "kind": d["kind"],
            "logged": d["logged"], "lq": lq, "has": has}


def readings_kl(mode: str, folder: Path = HERE) -> Dict[str, float]:
    """Each network's KL at tau = 1 (form a) from its last row of `mode` in
    the readings."""
    path = folder / ("c1_readings.jsonl" if mode == "probe" else "c1_checks.jsonl")
    out: Dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("mode") == mode and isinstance(r.get("means"), dict) and r["means"].get("kl_a"):
            if r.get("grid", [None])[0] != 1.0:
                raise Refused(f"{r.get('net')}: its grid does not start at tau = 1")
            out[r["net"]] = float(r["means"]["kl_a"][0])
    return out


def same_decisions(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray], name: str) -> None:
    for key in ("games", "side", "index", "kind", "logged", "has"):
        if a[key].shape != b[key].shape or not np.array_equal(a[key], b[key]):
            raise Refused(f"{name}: its decisions are not s1040's ({key} differs)")


def with_jackknife(stat: Callable[[np.ndarray], float], games: np.ndarray) -> Dict[str, float]:
    """The statistic on every decision, and its leave-one-game-out error."""
    with np.errstate(invalid="ignore", divide="ignore"):   # one game leaves nothing out: nan, read as no error
        full = stat(np.ones(len(games), dtype=bool))
        loo = [stat(games != g) for g in np.unique(games)]
    return {"value": full, "se": C.jackknife(loo)}


def compare(net: Dict[str, np.ndarray], ref: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Every reading of one network against s1040."""
    e_n, e_r = -net["lq"], -ref["lq"]            # zeros where a factor is absent, in both
    delta = e_n - e_r
    has, kind, games = ref["has"], ref["kind"], ref["games"]

    def gap(f: Optional[int], k: Optional[int], per: str) -> Callable[[np.ndarray], float]:
        def s(sel: np.ndarray) -> float:
            m = sel & (kind == k) if k is not None else sel
            num = delta[m].sum() if f is None else delta[m, f].sum()
            return float(num / (m.sum() if per == "kind" else sel.sum()))
        return s

    def share(f: int, k: Optional[int]) -> Callable[[np.ndarray], float]:
        def s(sel: np.ndarray) -> float:
            m = sel & (kind == k) if k is not None else sel
            return float(delta[m, f].sum() / delta[m].sum())
        return s

    def ratio(f: int, k: Optional[int]) -> Callable[[np.ndarray], float]:
        def s(sel: np.ndarray) -> float:
            m = (sel & (kind == k) if k is not None else sel) & has[:, f]
            return float(e_n[m, f].sum() / e_r[m, f].sum())
        return s

    def q_hex(sel: np.ndarray) -> float:
        return ratio(2, KIND_MOVE)(sel) / ratio(0, KIND_MOVE)(sel)

    out: Dict[str, object] = {"total": with_jackknife(gap(None, None, "all"), games), "factors": {}, "kinds": {}}
    for f, name in enumerate(FACTORS):
        if not has[:, f].any():
            continue
        out["factors"][name] = {"gap": with_jackknife(gap(f, None, "all"), games),
                                "share": with_jackknife(share(f, None), games),
                                "ratio": with_jackknife(ratio(f, None), games),
                                "ce_net": float(e_n[has[:, f], f].mean()), "ce_s1040": float(e_r[has[:, f], f].mean()),
                                "decisions": int(has[:, f].sum())}
    for k, kname in KINDS.items():
        mk = kind == k
        if not mk.any():
            continue
        row: Dict[str, object] = {"decisions": int(mk.sum()),
                                  "gap_per_decision": with_jackknife(gap(None, k, "kind"), games),
                                  "gap_in_total": with_jackknife(gap(None, k, "all"), games), "factors": {}}
        for f, name in enumerate(FACTORS):
            if not has[mk, f].any():
                continue
            row["factors"][name] = {"gap_per_decision": with_jackknife(gap(f, k, "kind"), games),
                                    "share": with_jackknife(share(f, k), games),
                                    "ratio": with_jackknife(ratio(f, k), games),
                                    "ce_net": float(e_n[mk & has[:, f], f].mean()),
                                    "ce_s1040": float(e_r[mk & has[:, f], f].mean())}
        out["kinds"][kname] = row
    out["S_hex"] = with_jackknife(share(2, KIND_MOVE), games)
    out["Q"] = with_jackknife(q_hex, games)
    out["reading"] = read_line(out)
    return out


def read_line(out: Dict[str, object]) -> Dict[str, object]:
    """The registered line on S_hex and Q, and which factor holds the most."""
    s, q = out["S_hex"], out["Q"]
    readable = all(np.isfinite(x["value"]) and np.isfinite(x["se"]) for x in (s, q))
    heavy = readable and s["value"] - 2 * s["se"] >= HEX_SHARE and q["value"] - 2 * q["se"] >= HEX_Q
    gaps = {n: v["gap"]["value"] for n, v in out["factors"].items()}
    moves = out["kinds"].get("move", {}).get("factors", {})
    if not readable:
        says = "no line is read: S_hex or Q, or its error, is not a number (one game gives no error)"
    elif heavy:
        says = "heavy on the hex: lever 4's hex part gets a reason, put to the user with this reading"
    else:
        says = "not heavy on the hex: D3 gives lever 4 no reason, and it stays last on weak evidence"
    return {"readable": bool(readable), "heavy_on_the_hex": bool(heavy),
            "most_of_the_gap": max(gaps, key=gaps.get),
            "most_of_the_move_gap": max(moves, key=lambda n: moves[n]["gap_per_decision"]["value"]) if moves else None,
            "says": says}


def fmt(x: Dict[str, float], p: int = 4) -> str:
    return f"{x['value']:.{p}f} +- {x['se']:.{p}f}"


def report(mode: str, rows: Dict[str, Dict[str, object]], kl: Dict[str, float], n: int, n_games: int,
           checks: Dict[str, float]) -> List[str]:
    lines = [f"D3 from the calibration rows ({mode}): {n} decisions, {n_games} games; each network against s1040 "
             f"on the same decisions; errors: leave-one-game-out jackknife",
             "checks: " + ", ".join(f"{k} {v:.1e}" for k, v in checks.items()) + f" (bar {TOL:.0e})", ""]
    for name, r in rows.items():
        t = r["total"]
        lines.append(f"== {name}: gap to s1040 {fmt(t)} nats a decision (KL {kl[name]:.5f} less s1040's "
                     f"{kl[REF]:.5f})")
        lines.append("  by factor: gap a decision (share of the gap); cross-entropy N / s1040 = ratio; decisions")
        for f, v in r["factors"].items():
            lines.append(f"    {f:>7}: {fmt(v['gap'])} ({fmt(v['share'], 3)}); {v['ce_net']:.4f} / "
                         f"{v['ce_s1040']:.4f} = {fmt(v['ratio'], 3)}; {v['decisions']}")
        lines.append("  by the logged action's kind: gap a decision of that kind (its part of the whole gap);"
                     " then each factor: gap a decision (share); ratio")
        for k, v in r["kinds"].items():
            lines.append(f"    {k:>8} ({v['decisions']}): {fmt(v['gap_per_decision'])} ({fmt(v['gap_in_total'])})")
            for f, w in v["factors"].items():
                lines.append(f"      {f:>7}: {fmt(w['gap_per_decision'])} ({fmt(w['share'], 3)}); "
                             f"{w['ce_net']:.4f} / {w['ce_s1040']:.4f} = {fmt(w['ratio'], 3)}")
        rd = r["reading"]
        lines.append(f"  at moves: S_hex {fmt(r['S_hex'], 3)} (line {HEX_SHARE}), Q {fmt(r['Q'], 3)} (line {HEX_Q}): "
                     f"{rd['says']}; most of the gap: {rd['most_of_the_gap']}; of the move gap: "
                     f"{rd['most_of_the_move_gap']}")
        lines.append("")
    deciding = next((x for x in DECIDING if x in rows), None)
    if deciding:
        lines.append(f"the registered reading ({deciding}'s; prereg.md, D3): {rows[deciding]['reading']['says']}. "
                     "Information for the run session and for lever 4, which is the user's; nothing changes.")
    else:
        lines.append("no student was read: D3 has no registered reading")
    return lines


def read(mode: str, folder: Path = HERE):
    """(rows, kl, ref, checks): every network read against s1040, after
    the checks; Refused when a check fails."""
    ref = load(mode, REF, folder)
    if ref is None:
        raise Refused(f"no {mode} rows of {REF}")
    kl_rows = readings_kl(mode, folder)
    checks: Dict[str, float] = {}
    kl: Dict[str, float] = {}
    nets: Dict[str, Dict[str, np.ndarray]] = {REF: ref}
    for name in NETS:
        x = load(mode, name, folder)
        if x is not None:
            same_decisions(x, ref, name)
            nets[name] = x
    for name, x in nets.items():
        if name not in kl_rows:
            raise Refused(f"{name}: no {mode} row in the readings")
        own = float((x["logged"] - x["lq"].sum(axis=1)).mean())
        checks[f"kl_{name}"] = abs(own - kl_rows[name])
        kl[name] = kl_rows[name]
    rows = {name: compare(x, ref) for name, x in nets.items() if name != REF}
    for name, r in rows.items():
        checks[f"sum_{name}"] = abs(r["total"]["value"] - (kl[name] - kl[REF]))
    bad = {k: v for k, v in checks.items() if not v <= TOL}
    if bad:
        raise Refused("the KL sums miss their bar: " + ", ".join(f"{k} {v:.2e}" for k, v in bad.items()))
    return rows, kl, ref, checks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("probe", "game"), default="probe")
    a = ap.parse_args()
    t0 = time.time()
    try:
        rows, kl, ref, checks = read(a.mode)
    except Refused as e:
        print(f"refused: {e}", flush=True)
        return 3
    stem = "d3_factors" if a.mode == "probe" else "d3_factors_game"
    text = report(a.mode, rows, kl, len(ref["logged"]), len(np.unique(ref["games"])), checks)
    text.append(f"read {time.strftime('%Y-%m-%d %H:%M:%S')} in {time.time() - t0:.1f} s")
    (HERE / f"{stem}.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    (HERE / f"{stem}.json").write_text(json.dumps({"mode": a.mode, "kl_tau1": kl, "checks": checks, "nets": rows},
                                                  indent=1) + "\n", encoding="utf-8")
    print("\n".join(text), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
