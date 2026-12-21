"""A test of the reading's torch-free half on stand-in data (numpy only).

Two made-up networks read made-up decisions: 3 games, 2 sides each. Each
decision's law is an actor's law times a target's law given the actor (the
joint in actor-major order, as the compact list orders it). The target's
law depends on the actor, so tempering the joint (forms a and b) and
tempering each factor (form c) give different laws, and the test tells them
apart. Form (b)'s law is the joint rounded to float32, as the hook stores
it. The players sampled each action from the network's joint law, its
logits blurred by noise, tempered at tau0: 1.0 for "s1040" (the players'
law is as sharp as the network's, with much noise) and 0.6 for "leg4000"
(sharper, with little noise). The rows go through c1_post.py (`ab_gaps`,
columns, laws, means, sanity) into a temporary folder under c1_test/, then
c1_sum.py's `summarize` reads them. It checks that:
- the search finds tau* near 1 with C under 0.1 for the first, and near
  0.6 with C past 0.25 for the second (form a);
- forms (a) and (b) agree and form (c) differs from them at tau = 0.6;
- each form's grid KL from the stored laws equals the rows', within its bar;
- the sanity reads PASS on the stand-ins, and FAIL on each registered
  bar's breach: a check past its bar, (a) against (b) at one decision, no
  decision held, the grid from the laws against the rows, the best taus of
  (a) and (b), and the code;
- the registered readings read a line only when the point and its 2-SE
  interval agree, and a network relative to s1040 by paired values;
- the summary runs to its end and prints every part;
- torch is never imported.

What it does not test: c1_step.py and c1_pass.py (torch), and whether the
real compact list and joint layout agree (the one-game check reads that).

    python c1_posttest.py --repo <the repository>    (k1_sum.py's `clustered`)
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import c1_calc as C  # noqa: E402
import c1_post as POST  # noqa: E402
import c1_record as REC  # noqa: E402
import c1_sum  # noqa: E402
from c1_calc import GRID  # noqa: E402
from c1_paths import k1_folder  # noqa: E402

# The players' logits are the network's plus noise of this spread (nats), then tempered at tau0, so their
# law is not the network's even at tau0 = 1 (its KL at tau = 1 is not 0 and C is defined). Noise in the
# ranking moves the best tau toward 1 (a flatter law hedges against it), so the second network's is small.
NOISE = {"s1040": 0.7, "leg4000": 0.2}
# Decisions a game-side (960 in all). With the target's law depending on the actor, 240 decisions put the
# second network's tau* anywhere from 0.53 to 0.67 over eight seeds (mean 0.600); 960 hold it near 0.6
# well within the test's 15%.
SIDE_DECISIONS = 160
# A stand-in code identity (c1_code.py's form).
IDENT = {"head": "0" * 40, "digest": "d" * 64, "files": 1, "dirty": [], "core": {"wesnoth_core.pyd": "c" * 64}}


def log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def tempered(v: np.ndarray, tau: float) -> np.ndarray:
    return log_softmax(v / tau)


def entropy(logq: np.ndarray) -> float:
    return float(-(np.exp(logq) * logq).sum())


def top_gap(v: np.ndarray):
    return float(np.sort(v)[-1] - np.sort(v)[-2]) if len(v) > 1 else None


def make_net(rng: np.random.Generator, tau0: float, noise: float, games: List[str]):
    """(rows, vec_a, vec_b, path_c, sides_d, checks) of a made-up network
    whose players drew from its joint law tempered at tau0."""
    rows, vec_a, vec_b, path_c, sides_d = {}, {}, {}, {}, {}
    checks = POST.Checks()
    for name in POST.LOGP_CHECKS:
        checks.at_most(name, 2e-7)
    for name in POST.MASS_CHECKS:
        checks.at_most(name, 5e-7)
    checks.at_most("sampler_law_vs_its_log", 1e-15)
    for game in games:
        for side in (1, 2):
            ds = []
            for index in range(side - 1, 2 * SIDE_DECISIONS, 2):
                m, k = int(rng.integers(1, 8)), int(rng.integers(1, 12))
                u = log_softmax(rng.normal(0, 2.0, m))
                w = [log_softmax(rng.normal(0, 2.0, k)) for _ in range(m)]       # the target's law given the actor
                joint = np.concatenate([u[i] + w[i] for i in range(m)])          # actor-major, as the compact list
                joint32 = joint.astype(np.float32)
                player = tempered(joint + rng.normal(0, noise, len(joint)), tau0)
                at = int(rng.choice(len(joint), p=np.exp(player)))
                i, j = divmod(at, k)
                kind = int(rng.integers(0, 4))
                key = (game, side, index)
                lq_c, h_c = [], []
                for t in GRID:
                    ut = tempered(u, t)
                    lq_c.append(float(ut[i] + tempered(w[i], t)[j]))
                    h_c.append(entropy(ut) + float(sum(np.exp(ut[a]) * entropy(tempered(w[a], t)) for a in range(m))))
                g = int(joint.argmax())
                logged = [i, kind, j, -1]
                greedy = [g // k, kind, g % k, -1]
                d = float(player[at] - joint[at])
                rows[key] = {"kind": kind, "logged": logged, "logp": float(player[at]), "d": d,
                             "lq_a": [float(tempered(joint, t)[at]) for t in GRID],
                             "lq_b": [float(tempered(joint32.astype(np.float64), t)[at]) for t in GRID],
                             "lq_c": lq_c, "H_a": [entropy(tempered(joint, t)) for t in GRID],
                             "H_b": [entropy(tempered(joint32.astype(np.float64), t)) for t in GRID], "H_c": h_c,
                             "greedy": greedy, "greedy_eq": int(g == at), "q_greedy": float(np.exp(joint[g])),
                             "margin": top_gap(joint), "greedy_eo": greedy, "greedy_eo_eq": int(g == at),
                             "q_greedy_eo": float(np.exp(joint[g])), "margin_eo": top_gap(joint),
                             "n_compact": len(joint), "n_mask": len(joint), "n_flat": len(joint),
                             "H_player": entropy(player)}
                POST.ab_gaps(rows[key], checks)
                vec_a[key] = (joint, at)
                vec_b[key] = (joint32, at)
                path_c[key] = [(u, i), None, (w[i], j), None]
                ds.append(d)
            sides_d[(game, side)] = ds
    return rows, vec_a, vec_b, path_c, sides_d, checks


def reading(net: str, rows, vec_a, vec_b, path_c, sides_d, checks, code=None):
    """(cols, order, npz, points, means, out) of a stand-in network, its
    sanity held against a stand-in readings row 2e-5 nats off."""
    cols, order = POST.columns(rows, sides_d, checks)
    means = POST.means(cols)
    npz, pts = POST.laws_npz(rows, vec_a, vec_b, path_c, order, means)
    kl1 = float(np.mean([rows[k]["d"] for k in order]))
    out = {"net": net, "mode": "probe", "status": "read", "grid": list(GRID), "eo": -1.5, "means": means,
           "pass": {"teacher_kl": kl1, "policy_ce": 1.0, "decisions": len(order), "game_sides": 6},
           "search": pts, "checks": {"worst": checks.worst, "counts": checks.counts},
           "code_id": code or {"process": IDENT, "start": IDENT, "end": IDENT}}
    cpu = {"teacher_kl": kl1 + 2e-5, "decisions": len(order), "game_sides": 6}
    out["sanity"] = POST.sanity(out, cols, checks, cpu=cpu, stored=None, card=None)
    return cols, order, npz, pts, means, out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=None, help="the repository (default: K1_REPO)")
    args = ap.parse_args()
    k1_folder(args.repo)
    from k1_sum import clustered
    results = []

    def case(name: str, ok: bool, detail: str = "") -> None:
        results.append(bool(ok))
        print(f"{'PASS' if ok else 'FAIL'}  {name}{': ' + detail if detail else ''}")

    def fails(out: Dict, cols, checks, what: str) -> bool:
        s = POST.sanity(out, cols, checks, cpu=None, stored=None, card=None)
        return s["verdict"] == "FAIL" and any(what in f for f in s["failed"])

    rng = np.random.default_rng(20261219)
    games = ["game_a", "game_b", "game_c"]
    (HERE / "c1_test").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HERE / "c1_test") as tmp:
        folder = Path(tmp)
        REC.HERE, REC.ROWS = folder, folder / "c1_rows"
        points: Dict[str, Dict] = {}
        kept = {}
        for net, tau0 in (("s1040", 1.0), ("leg4000", 0.6)):
            rows, vec_a, vec_b, path_c, sides_d, checks = make_net(rng, tau0, NOISE[net], games)
            kept[net] = (rows, vec_a, vec_b, path_c, sides_d, checks)
            cols, order, npz, pts, means, out = reading(net, rows, vec_a, vec_b, path_c, sides_d, checks)
            points[net] = pts
            case(f"{net}: sanity PASS on stand-ins", out["sanity"]["verdict"] == "PASS", str(out["sanity"]["failed"]))
            REC.write_atomic(REC.ROWS / f"probe_{net}.json", (json.dumps(cols) + "\n").encode("utf-8"))
            REC.write_atomic(REC.ROWS / f"probe_{net}.npz", npz)
            REC.append("probe", out)
            a = pts["a"]
            case(f"{net}: form (a)'s tau* {a['tau']:.3f} near {tau0}", abs(a["tau"] - tau0) < 0.15 * tau0,
                 f"KL at 1 {a['kl_1']:.4f}, at tau* {a['kl']:.4f}, C {a['C']:.3f}")
            case(f"{net}: forms (a) and (b) agree on tau*", abs(pts["a"]["tau"] - pts["b"]["tau"]) < POST.TAU_AB,
                 f"{pts['a']['tau'] - pts['b']['tau']:+.1e}")
            case(f"{net}: form (c) differs from (a) at tau 0.6", abs(means["kl_a"][4] - means["kl_c"][4]) > 1e-3,
                 f"KL (a) {means['kl_a'][4]:.4f}, (c) {means['kl_c'][4]:.4f}")
            case(f"{net}: KL at tau 1 from the laws equals the rows'", abs(a["kl_1"] - means["kl_a"][0]) < 1e-6,
                 f"{a['kl_1'] - means['kl_a'][0]:+.1e}")
            gaps = {f: pts[f]["grid_gap"] for f in "abc"}
            case(f"{net}: each form's grid from the stored laws is the rows', within its bar",
                 all(gaps[f] <= POST.GRID_LAWS_NATS[f] for f in "abc"), json.dumps({f: f"{g:.1e}" for f, g in gaps.items()}))
            case(f"{net}: (a) held against (b) at every decision, under the bar",
                 checks.counts.get("ab_compared") == len(order) and 0 < checks.worst["lq_a_vs_b"] < POST.AB_NATS
                 and checks.worst["H_a_vs_b"] < POST.AB_NATS,
                 f"{checks.counts.get('ab_compared')} of {len(order)}; lq {checks.worst['lq_a_vs_b']:.1e}, "
                 f"H {checks.worst['H_a_vs_b']:.1e}")
            seg = C.Segments(*C.pack([vec_a[k][0] for k in order], [vec_a[k][1] for k in order]))
            case(f"{net}: every tempered law sums to 1", float(np.abs(seg.mass(1.0 / 0.4) - 1).max()) < 1e-12)
        case("s1040's C under 0.1", abs(points["s1040"]["a"]["C"]) < 0.1, f"{points['s1040']['a']['C']:.3f}")
        case("leg4000's C past 0.25", points["leg4000"]["a"]["C"] > 0.25, f"{points['leg4000']['a']['C']:.3f}")

        # Each registered bar's breach reads FAIL.
        bad = POST.Checks(worst={"logp_factors_vs_pass": 3e-5}, counts={})
        case("a check past its bar reads FAIL",
             POST.sanity({"means": {f"kl_{f}": [0.0] * 7 for f in "abc"} | {f"missing_{f}": 0 for f in "abc"},
                          "pass": {"teacher_kl": 0.0, "policy_ce": 0.0, "decisions": 1, "game_sides": 1}},
                         {}, bad, None, None, None)["verdict"] == "FAIL")
        rows, vec_a, vec_b, path_c, sides_d, checks = copy.deepcopy(kept["leg4000"])
        cols, order, npz, pts, means, out = reading("leg4000", rows, vec_a, vec_b, path_c, sides_d, checks)
        k0 = order[0]
        off = dict(rows[k0], lq_b=[v + (1e-3 if j == 3 else 0.0) for j, v in enumerate(rows[k0]["lq_b"])])
        c2 = copy.deepcopy(checks)
        POST.ab_gaps(off, c2)
        case("(a) against (b) 1e-3 apart at one decision reads FAIL", fails(out, cols, c2, "lq_a_vs_b"))
        c3 = copy.deepcopy(checks)
        c3.counts.pop("ab_compared")
        case("(a) and (b) held at no decision reads FAIL", fails(out, cols, c3, "at no decision"))
        rows4 = {k: dict(r, lq_a=[v + (2e-6 if j == 3 else 0.0) for j, v in enumerate(r["lq_a"])]) for k, r in rows.items()}
        cols4, order4 = POST.columns(rows4, sides_d, POST.Checks())
        _, pts4 = POST.laws_npz(rows4, vec_a, vec_b, path_c, order4, POST.means(cols4))
        out4 = dict(out, means=POST.means(cols4), search=pts4)
        case("the rows' grid 2e-6 nats from the laws' at tau 0.7 reads FAIL (form a)",
             fails(out4, cols4, checks, "form a's grid"), f"{pts4['a']['grid_gap']:.1e}")
        out5 = dict(out, search=dict(pts, b=dict(pts["b"], tau=pts["a"]["tau"] + 2e-3)))
        case("best taus of (a) and (b) 2e-3 apart read FAIL", fails(out5, cols, checks, "best tau of forms"))
        moved = dict(IDENT, digest="e" * 64)
        out6 = dict(out, code_id={"process": IDENT, "start": IDENT, "end": moved})
        case("the code changed by the network's end reads FAIL", fails(out6, cols, checks, "network's end"))
        dirty = dict(IDENT, dirty=[" M tools/pg_game_pass.py"])
        out7 = dict(out, code_id={"process": dirty, "start": dirty, "end": dirty})
        case("code that differs from HEAD reads FAIL", fails(out7, cols, checks, "differs from HEAD"))

        # The registered readings.
        nan = float("nan")
        for args_, want in (((0.30, 0.01, 0.60, 0.02), "too flat"), ((0.30, 0.04, 0.60, 0.02), "between"),
                            ((0.30, 0.01, 0.75, 0.04), "between"), ((0.05, 0.01, 0.95, 0.02), "ranking"),
                            ((0.05, 0.03, 0.95, 0.02), "between"), ((0.30, 0.01, 0.90, 0.02), "no registered"),
                            ((0.05, nan, 0.95, 0.02), "between")):
            got = c1_sum.read_c(*args_)
            case(f"read_c{args_} reads '{want}'", want in got, got)
        for args_, want in (((-0.03, 0.01), "within"), ((-0.03, 0.02), "between"), ((-0.20, 0.02), "more than"),
                            ((-0.20, 0.03), "between"), ((0.02, 0.05), "between")):
            got = c1_sum.read_g(*args_, "s1040")
            case(f"read_g{args_} reads '{want}'", want in got, got)
        best = {"C": 0.40, "tau": 0.60, "loo": {"games": ["g1", "g2", "g3"], "C": [0.41, 0.39, 0.40],
                                                "tau": [0.61, 0.59, 0.60]}}
        ref = {"C": 0.15, "tau": 0.90, "loo": {"games": ["g1", "g2", "g3"], "C": [0.16, 0.14, 0.15],
                                               "tau": [0.91, 0.89, 0.90]}}
        dc, dc_se, ratio, ratio_se = c1_sum.relative(best, ref)
        case("relative to s1040: C less its, tau* over its, paired by game",
             math.isclose(dc, 0.25) and dc_se < 1e-9 and math.isclose(ratio, 0.6 / 0.9) and ratio_se < 0.01,
             f"{dc:+.3f} +- {dc_se:.1e}, {ratio:.3f} +- {ratio_se:.1e}")

        REC.not_read("probe", ["leg5000"], "a stand-in: the window ended", 5380)
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            c1_sum.summarize(folder, "probe", clustered)
        printed = text.getvalue()
        print(printed)
        case("the summary prints every part", all(s in printed for s in (
            "== s1040", "== leg4000", "best tau (a)", "G (raw:t0)", "by the logged action's kind",
            "the same greedy action, by pair", "the registered readings", "(the baseline)", "[registered]",
            "C less s1040's", "leg5000: not read", "code: HEAD")))
    case("torch was not imported", "torch" not in sys.modules)
    print(f"{sum(results)} of {len(results)} cases pass")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
