"""After one network's pass: its rows, its laws, its means and its sanity
(numpy and plain Python, no torch, so c1_posttest.py tests it on stand-ins).

The pass's hook (c1_step.py's `StepReader`) leaves, keyed (game, side,
decision index): each decision's readings (`rows`), the laws of forms (a)
and (b) as (log weights over the legal list, the logged action's place)
(`vec_a`, `vec_b`), and form (c)'s factors of the logged action
(`path_c`). Here they become:
- `columns`: each game-side's decisions in play order, field by field, for
  c1_rows/<mode>_<net>.json;
- `laws_npz`: the laws as c1_calc.py's segments, for the .npz beside it,
  the temperature search's point readings, and each form's grid KL from
  the stored laws held against the rows' (`grid_gap`);
- `means`: the grid's mean KL and entropy for each form, and the greedy
  readings' means;
- `ab_gaps`: forms (a) and (b) at one decision, held against each other on
  the grid (called by c1_step.py's hook);
- `sanity`: the registered bars (prereg.md, "Sanity", and "Changes before
  any reading", change 4).
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import c1_calc as C
import c1_code as CODE
from c1_calc import GRID

# The sanity bars (prereg.md, "Sanity").
SAME_CPU_NATS = 1e-4          # each form at tau = 1 against readings.jsonl's teacher_kl (CPU float32)
LOGP_NATS = 1e-5              # the logged action's log probability, each way, against the pass's own
MASS = 1e-5                   # every law's total, tempered or not
CARD_NATS = 0.005             # against probe.jsonl (the card, float16): k1_read.py's SANITY_NATS
GAME_ROW_NATS = 1e-6          # one game: the pass's own differences against the players' KL folder's rows
SAME_PASS_NATS = 1e-9         # each decision's difference here against the pass's own (the same arithmetic)
# The bars on the tempered numbers (prereg.md, "Changes before any reading", change 4):
# - forms (a) and (b) at a decision whose compact list and joint layout hold as many entries: the
#   logged action's tempered log probability and the tempered law's entropy, every grid point. They
#   differ only by float32 rounding: about 1e-6 nats for an entry of log probability -13 (the
#   probe's least likely logged action), 2.5 times that at tau 0.4.
AB_NATS = 1e-4
# - `pick_index`'s law against its own lines in the log domain (float64 on both sides).
SAMPLER_LOG_NATS = 1e-9
# - each form's mean KL on the grid, from the stored laws (c1_calc.py) against the rows'. (a) stores
#   the float64 log priors the rows read (only the rows' rounding to 8 digits differs); (b) stores its
#   joint log law as float32 (about 2e-6 nats a decision at tau 0.4); (c)'s rows are tempered in
#   float32 by `_log_softmax_masked`, its stored factors searched in float64 (about as much).
GRID_LAWS_NATS = {"a": 1e-6, "b": 1e-5, "c": 1e-5}
# - the best tau of forms (a) and (b) when neither misses a decision.
TAU_AB = 1e-3
# The first as k1_pair.py checks it; form (a)'s relative to max(1, |log p|) (a softmax's product
# against a log-softmax's sum); forms (b) and (c) add the same float32 log laws.
LOGP_CHECKS = ("logp_factors_vs_pass", "logp_a1_vs_pass_rel", "logp_b1_vs_pass", "logp_c_path_vs_factors")
MASS_CHECKS = ("mass_factors", "mass_a_raw", "mass_a_tau", "mass_b_raw", "mass_b_tau", "mass_c_tau")
AB_CHECKS = ("lq_a_vs_b", "H_a_vs_b")
ZERO_COUNTS = ("logged_not_in_compact", "logged_not_legal_flat", "logged_factor_not_legal")
FIELDS = ("index", "kind", "logged", "logp", "d", "lq_a", "lq_b", "lq_c", "H_a", "H_b", "H_c", "greedy",
          "greedy_eq", "q_greedy", "margin", "greedy_eo", "greedy_eo_eq", "q_greedy_eo", "margin_eo",
          "n_compact", "n_mask", "n_flat", "H_player")
FACTORS = ("actor", "type", "target", "weapon")


@dataclass
class Checks:
    """The checks' extremes and counts over a pass."""
    worst: Dict[str, float] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)

    def at_most(self, name: str, value: float) -> None:
        value = float(value)
        if value != value:
            self.count(name + "_nan")
            return
        self.worst[name] = max(self.worst.get(name, 0.0), value)

    def count(self, name: str, k: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + int(k)


def ab_gaps(row: Dict, checks: Checks) -> None:
    """Forms (a) and (b) at one decision, held against each other at every
    grid point: the logged action's tempered log probability (`lq_a_vs_b`)
    and the tempered law's entropy (`H_a_vs_b`). Only where the compact list
    and the joint layout hold as many entries (`ab_compared`); elsewhere a
    float32 factor underflowed to 0 and (a) left its entries out, and the
    decision is counted (`ab_not_compared`)."""
    la, lb = row.get("lq_a"), row.get("lq_b")
    if (row.get("n_flat") is None or row.get("n_compact") != row.get("n_flat") or la is None or lb is None
            or any(v is None for v in la) or any(v is None for v in lb)):
        checks.count("ab_not_compared")
        return
    checks.count("ab_compared")
    checks.at_most("lq_a_vs_b", max(abs(x - y) for x, y in zip(la, lb)))
    checks.at_most("H_a_vs_b", max(abs(x - y) for x, y in zip(row["H_a"], row["H_b"])))


def _grid_gap(nll, logged: np.ndarray, rows_kl: List[float]) -> float:
    """The largest difference over the grid between the mean KL from the
    stored laws and the rows' (`means`)."""
    return max(abs(float((logged + nll(1.0 / t)).mean()) - float(k)) for t, k in zip(GRID, rows_kl))


def _round(x, digits: int = 8):
    if isinstance(x, float):
        return round(x, digits)
    if isinstance(x, list):
        return [_round(v, digits) for v in x]
    return x


def columns(rows: Dict[tuple, Dict], sides_d: Dict[Tuple[str, int], List[float]],
            checks: Checks) -> Tuple[Dict[str, Dict[str, list]], List[tuple]]:
    """Each game-side's decisions in play order, field by field (keyed
    "game:side", in (game, side) order), and the decisions' keys in that
    order; each decision's difference held against the pass's own
    (`sides_d`, k1_read's accumulators)."""
    out, order = {}, []
    for f, s in sorted(sides_d):
        keys = sorted(k for k in rows if k[0] == f and k[1] == s)
        d_pass = sides_d[(f, s)]
        if len(keys) != len(d_pass):
            raise RuntimeError(f"{f} side {s}: {len(keys)} decisions read, {len(d_pass)} in the pass")
        side_rows = [dict(rows[k], index=k[2]) for k in keys]
        for r, d in zip(side_rows, d_pass):
            checks.at_most("d_vs_pass_sides", abs(r["d"] - d))
        out[f"{f}:{s}"] = {name: [_round(r[name]) for r in side_rows] for name in FIELDS}
        order.extend(keys)
    if len(order) != len(rows):
        raise RuntimeError(f"{len(rows)} decisions read, {len(order)} in the pass's game-sides")
    return out, order


def laws_npz(rows: Dict[tuple, Dict], vec_a: Dict, vec_b: Dict, path_c: Dict,
             order: List[tuple], means: Optional[Dict] = None) -> Tuple[bytes, Dict[str, object]]:
    """The .npz of the laws in `order` and the temperature search's point
    readings on them (c1_calc.py): form (a) as float64 log priors, form (b)
    as float32 joint log laws, form (c) one set of segments per factor.
    With `means` (the rows' own), each form's `grid_gap` too: the largest
    difference over the grid between its mean KL from these laws and the
    rows'."""
    games = sorted({k[0] for k in order})
    gi = {g: i for i, g in enumerate(games)}
    logged = np.array([rows[k]["logp"] for k in order], dtype=np.float64)
    arrays: Dict[str, np.ndarray] = {
        "games": np.array(games), "game": np.array([gi[k[0]] for k in order], dtype=np.int64),
        "side": np.array([k[1] for k in order], dtype=np.int64),
        "index": np.array([k[2] for k in order], dtype=np.int64),
        "kind": np.array([rows[k]["kind"] for k in order], dtype=np.int64), "logged": logged}
    points: Dict[str, object] = {}
    for form, store, dtype in (("a", vec_a, np.float64), ("b", vec_b, np.float32)):
        have = np.array([k in store for k in order], dtype=bool)
        vals, off, idx = C.pack([store[k][0] for k in order if k in store],
                                [store[k][1] for k in order if k in store], dtype)
        arrays.update({f"{form}_vals": vals, f"{form}_off": off, f"{form}_idx": idx, f"{form}_have": have})
        if have.all():
            seg = C.Segments(vals, off, idx)
            best = C.best_tau(seg.nll, logged)
            points[form] = {**best, "C": C.share(best["kl"], best["kl_1"]),
                            "entropy_1": float(seg.entropy(1.0).mean()),
                            "entropy_best": float(seg.entropy(1.0 / best["tau"]).mean())}
            if means is not None:
                points[form]["grid_gap"] = _grid_gap(seg.nll, logged, means[f"kl_{form}"])
        else:
            points[form] = {"missing": int((~have).sum())}
    parts = []
    for f, name in enumerate(FACTORS):
        ids = [i for i, k in enumerate(order) if path_c[k][f] is not None]
        vals, off, idx = C.pack([path_c[order[i]][f][0] for i in ids], [path_c[order[i]][f][1] for i in ids])
        ids_a = np.array(ids, dtype=np.int64)
        arrays.update({f"c_{name}_vals": vals, f"c_{name}_off": off, f"c_{name}_idx": idx, f"c_{name}_ids": ids_a})
        parts.append((C.Segments(vals, off, idx), ids_a))
    paths = C.Paths(len(order), parts)
    best = C.best_tau(paths.nll, logged)
    points["c"] = {**best, "C": C.share(best["kl"], best["kl_1"])}
    if means is not None:
        points["c"]["grid_gap"] = _grid_gap(paths.nll, logged, means["kl_c"])
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue(), points


def means(cols: Dict[str, Dict[str, list]]) -> Dict[str, object]:
    """The grid's mean KL and entropy for each form, and the greedy
    readings' means (their errors are c1_sum.py's)."""
    rows = [dict(zip(c.keys(), vals)) for c in cols.values() for vals in zip(*c.values())]
    n = len(rows)
    out: Dict[str, object] = {"decisions": n}
    for form in ("a", "b", "c"):
        kl, ent = [], []
        for j in range(len(GRID)):
            live = [r for r in rows if r[f"lq_{form}"][j] is not None]
            kl.append(sum(r["logp"] - r[f"lq_{form}"][j] for r in live) / max(1, len(live)))
            ent.append(sum(r[f"H_{form}"][j] for r in live) / max(1, len(live)))
        out[f"kl_{form}"], out[f"H_{form}"] = kl, ent
        out[f"missing_{form}"] = n - len([r for r in rows if r[f"lq_{form}"][0] is not None])
    for name in ("greedy_eq", "greedy_eo_eq", "q_greedy", "q_greedy_eo", "H_player"):
        out[name] = sum(r[name] for r in rows) / max(1, n)
    return out


def jsonl(path: Path) -> List[Dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def cpu_row(k1_dir: Path, net: str) -> Optional[Dict]:
    """readings.jsonl's probe row of `net` in the players' KL folder."""
    rows = [r for r in jsonl(k1_dir / "readings.jsonl") if r.get("net") == net and r.get("mode") == "probe"]
    return rows[-1] if rows else None


def game_rows(k1_dir: Path, net: str, game: str) -> Optional[Dict[str, List[float]]]:
    """The players' KL folder's per-decision differences of `net` on
    `game` (k1_rows/game_<net>.json), keyed "game:side"."""
    path = k1_dir / "k1_rows" / f"game_{net}.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v["d"] for k, v in data.items() if k.rsplit(":", 1)[0] == game} or None


def sanity(out: Dict, cols: Dict[str, Dict[str, list]], checks: Checks, cpu: Optional[Dict],
           stored: Optional[Dict[str, List[float]]], card: Optional[Dict]) -> Dict[str, object]:
    """PASS when every bar holds; NO REFERENCE when they hold and nothing
    was there to hold the reading against; FAIL otherwise. `cpu`:
    readings.jsonl's row; `stored`: the players' KL folder's rows of the
    one game; `card`: probe.jsonl's row at the checkpoint's teaching step."""
    failed, notes = [], {}
    for name in LOGP_CHECKS:
        v = checks.worst.get(name)
        if v is None or v > LOGP_NATS:
            failed.append(f"{name} {v}")
    for name in MASS_CHECKS:
        v = checks.worst.get(name)
        if v is None or v > MASS:
            failed.append(f"{name} {v}")
    for name in list(ZERO_COUNTS) + [k for k in checks.counts if k.endswith("_nan")]:
        if checks.counts.get(name, 0):
            failed.append(f"{name} {checks.counts[name]}")
    if checks.worst.get("d_vs_pass_sides", 0.0) > SAME_PASS_NATS:
        failed.append(f"d_vs_pass_sides {checks.worst['d_vs_pass_sides']}")
    # The tempered numbers (change 4).
    if not checks.counts.get("ab_compared"):
        failed.append("forms (a) and (b) were held against each other at no decision")
    for name in AB_CHECKS:
        v = checks.worst.get(name)
        if v is None or v > AB_NATS:
            failed.append(f"{name} {v}")
    v = checks.worst.get("sampler_law_vs_its_log")
    if v is None or v > SAMPLER_LOG_NATS:
        failed.append(f"sampler_law_vs_its_log {v}")
    search = out.get("search", {})
    for form, bar in GRID_LAWS_NATS.items():
        gap = search.get(form, {}).get("grid_gap")
        if "missing" not in search.get(form, {}) and (gap is None or gap > bar):
            failed.append(f"form {form}'s grid KL from the stored laws is {gap} from the rows'")
    if "tau" in search.get("a", {}) and "tau" in search.get("b", {}):
        gap = abs(search["a"]["tau"] - search["b"]["tau"])
        notes["tau_a_minus_b"] = search["a"]["tau"] - search["b"]["tau"]
        if gap > TAU_AB:
            failed.append(f"the best tau of forms (a) and (b) differ by {gap:.2e}")
    if "code_id" in out:
        ids = out["code_id"]
        for when in ("start", "end"):
            differs = CODE.same(ids.get("process"), ids.get(when))
            if differs:
                failed.append(f"the code at the network's {when}: {differs}")
    kl1 = {form: out["means"][f"kl_{form}"][0] for form in ("a", "b", "c")}
    for form in kl1:
        if out["means"][f"missing_{form}"]:
            failed.append(f"form {form} misses {out['means'][f'missing_{form}']} decisions")
    p = out["pass"]
    if cpu:
        notes["cpu"] = {"teacher_kl": cpu["teacher_kl"], "pass_minus_cpu": p["teacher_kl"] - cpu["teacher_kl"],
                        **{f"{f}_minus_cpu": kl1[f] - cpu["teacher_kl"] for f in kl1}}
        if (cpu["decisions"], cpu["game_sides"]) != (p["decisions"], p["game_sides"]):
            failed.append("counts differ from readings.jsonl's")
        for f in kl1:
            if abs(kl1[f] - cpu["teacher_kl"]) > SAME_CPU_NATS:
                failed.append(f"form {f} at tau 1 is {kl1[f] - cpu['teacher_kl']:+.2e} from readings.jsonl")
    if stored:
        worst = 0.0
        for side_key, d in stored.items():
            mine = cols.get(side_key, {}).get("d")
            if mine is None or len(mine) != len(d):
                failed.append(f"{side_key}: not the stored game-side")
                continue
            worst = max(worst, max(abs(a - b) for a, b in zip(mine, d)))
        notes["game_rows_worst"] = worst
        if worst > GAME_ROW_NATS:
            failed.append(f"the pass's differences are {worst:.2e} from the players' KL folder's game rows")
        n = sum(len(d) for d in stored.values())
        mean_stored = sum(sum(d) for d in stored.values()) / n
        notes["game_mean_stored"] = mean_stored
        for f in kl1:
            if abs(kl1[f] - mean_stored) > SAME_CPU_NATS:
                failed.append(f"form {f} at tau 1 is {kl1[f] - mean_stored:+.2e} from the stored game rows")
    if card:
        notes["card"] = {"step": card["step"], "teacher_kl": card["teacher_kl"], "policy_ce": card["policy_ce"],
                         "pass_minus_card": p["teacher_kl"] - card["teacher_kl"],
                         **{f"{f}_minus_card": kl1[f] - card["teacher_kl"] for f in kl1}}
        if (card["decisions"], card["game_sides"]) != (p["decisions"], p["game_sides"]):
            failed.append("counts differ from probe.jsonl's")
        if abs(p["teacher_kl"] - card["teacher_kl"]) > CARD_NATS or abs(p["policy_ce"] - card["policy_ce"]) > CARD_NATS:
            failed.append(f"the pass is more than {CARD_NATS} nats from probe.jsonl")
    held = bool(cpu or stored or card)
    verdict = "FAIL" if failed else ("PASS" if held else "NO REFERENCE")
    return {"verdict": verdict, "failed": failed, **notes,
            "bars": {"same_cpu": SAME_CPU_NATS, "logp": LOGP_NATS, "mass": MASS, "card": CARD_NATS,
                     "game_rows": GAME_ROW_NATS, "same_pass": SAME_PASS_NATS, "a_vs_b": AB_NATS,
                     "sampler_log": SAMPLER_LOG_NATS, "grid_laws": GRID_LAWS_NATS, "tau_a_vs_b": TAU_AB}}
