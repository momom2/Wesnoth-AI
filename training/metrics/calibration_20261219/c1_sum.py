"""The calibration reading summed up (numpy; no torch, no game read).

For each network of c1_readings.jsonl (the last row of each; c1_checks.jsonl
with --mode game):
- its sanity, as c1_pass.py recorded it;
- KL(player || q_tau) on the registered grid, forms (a), (b) and (c), with
  standard errors clustered by game (k1_sum.py's `clustered`), and each
  law's mean entropy there;
- the best tau of each form by an exact search over the stored laws
  (c1_calc.py), with jackknife errors by game for (a) and (c): tau*, KL at
  tau*, the calibration share C = 1 - KL_best / KL_1, and the entropy at
  tau = 1 and at tau* (forms a and b; form c's entropy is read on the grid
  only);
- the greedy decodes: G, the share of decisions where the network's greedy
  action is the logged one (an unbiased estimate of the players' mean
  probability of that action), at end_turn offset 0 and at the reference's
  offset, with clustered errors, and the network's own probability of it;
- by the logged action's kind (attack, move, recruit, end_turn, as
  k1_sum.py splits them): KL at tau = 1 and at tau*, G and G at the offset;
- the greedy action's kind against the logged action's;
- the checks' counts.
Then, for each pair of networks read, how often their greedy actions are the
same action, and the registered readings (prereg.md, "How the result reads",
as "Changes before any reading", change 7, amends it) for each network
against the reference network (s1040).

It waits first, sleeping 60 s at a time for at most --max-wait-min, while
a reading holds c1_read.lock or the guard's summary reading (c1_guard.py,
`state(end=False)`) is not GO; then it prints its start and end times and
the run's step at each, for the record of CPU work beside the run.

    python c1_sum.py --repo <the repository> [--mode probe|game] [--dir <folder>]

(--repo, or K1_REPO: where k1_sum.py is imported from; K1_RUNS: the run's
folder, for the guard. --dir: the folder holding c1_readings.jsonl and
c1_rows/, this one by default.)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import c1_calc as C  # noqa: E402
import c1_record as REC  # noqa: E402
from c1_calc import GRID  # noqa: E402
from c1_paths import k1_folder  # noqa: E402

KINDS = {0: "attack", 1: "move", 2: "recruit", 3: "end_turn"}
REFERENCE_NET = "s1040"
# The registered readings (prereg.md, "How the result reads", amended by change 7).
C_FLAT, TAU_FLAT, C_RANKING = 0.25, 0.8, 0.10
G_NEAR, G_FAR = 0.05, 0.15
# A line is read only when the point and its interval of this many standard errors lie on the same side.
SE_K = 2.0
# s1040's C (form a) at or past this: the probe's players are sharper or flatter than a loop network at
# tau = 1, and every other network's C lines are read relative to s1040's (its C less s1040's, and its tau*
# over s1040's).
TEACHER_C = 0.10


def jsonl(path: Path) -> List[Dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


class Net:
    """One network's stored reading: per-decision columns in the npz's
    order, and its laws."""

    def __init__(self, folder: Path, mode: str, row: Dict):
        self.row, self.name = row, row["net"]
        cols = json.loads((folder / "c1_rows" / f"{mode}_{self.name}.json").read_text(encoding="utf-8"))
        self.cols: Dict[str, list] = {}
        self.side_key: List[str] = []
        for key, c in cols.items():                 # written in the npz's order: by (game, side)
            self.side_key += [key] * len(c["index"])
            for f, v in c.items():
                self.cols.setdefault(f, []).extend(v)
        z = np.load(folder / "c1_rows" / f"{mode}_{self.name}.npz")
        self.z = {k: z[k] for k in z.files}
        games = self.z["games"]
        keys = [f"{games[g]}:{s}" for g, s in zip(self.z["game"], self.z["side"])]
        if keys != self.side_key or list(self.z["index"]) != self.cols["index"]:
            raise SystemExit(f"{self.name}: the npz's decisions are not the rows' (order or content)")
        self.game = np.array([k.rsplit(":", 1)[0] for k in self.side_key])
        self.logged = np.asarray(self.cols["logp"], dtype=np.float64)
        self.kind = np.asarray(self.cols["kind"], dtype=np.int64)
        self.keys = list(zip(self.side_key, self.cols["index"]))

    def values(self, x) -> Dict[str, List[float]]:
        """Per-decision values keyed "game:side", for `clustered`."""
        out: Dict[str, List[float]] = {}
        for k, v in zip(self.side_key, x):
            out.setdefault(k, []).append(float(v))
        return out

    def segments(self, form: str) -> Optional[C.Segments]:
        if not self.z[f"{form}_have"].all():
            return None
        return C.Segments(self.z[f"{form}_vals"], self.z[f"{form}_off"], self.z[f"{form}_idx"])

    def paths(self) -> C.Paths:
        parts = []
        for name in ("actor", "type", "target", "weapon"):
            parts.append((C.Segments(self.z[f"c_{name}_vals"], self.z[f"c_{name}_off"], self.z[f"c_{name}_idx"]),
                          self.z[f"c_{name}_ids"]))
        return C.Paths(len(self.logged), parts)


def fmt(m: float, se: Optional[float] = None, p: int = 4) -> str:
    return f"{m:.{p}f}" if se is None else f"{m:.{p}f} +- {se:.{p}f}"


def print_net(n: Net, clustered) -> Dict[str, object]:
    """Prints one network's readings; what the registered readings use."""
    r = n.row
    grid = tuple(r["grid"])
    if grid != GRID:
        print(f"  (its grid is {grid}, not {GRID})")
    s = r["sanity"]
    print(f"\n== {n.name}: {len(n.logged)} decisions, {len(set(n.side_key))} game-sides; pass teacher_kl "
          f"{r['pass']['teacher_kl']:.5f}; sanity {s['verdict']} {s['failed'] or ''}")
    for k in ("cpu", "card"):
        if k in s:
            print(f"  against {k}: " + ", ".join(f"{a} {b:+.2e}" if 'minus' in a else f"{a} {b}"
                                                 for a, b in s[k].items()))
    if "game_rows_worst" in s:
        print(f"  against the players' KL folder's game rows: worst decision {s['game_rows_worst']:.2e}")
    code = (r.get("code_id") or {}).get("process")
    if code:
        print(f"  code: HEAD {code.get('head')}, digest {str(code.get('digest'))[:12]} ({code.get('files')} files); "
              f"read {r.get('started')} to {r.get('time')}, the run's steps {r.get('run_step_at_start')} to "
              f"{r.get('run_step_at_end')}")
    print("  checks: worst " + ", ".join(f"{k} {v:.1e}" for k, v in sorted(r["checks"]["worst"].items()))
          + "; counts " + json.dumps(r["checks"]["counts"], sort_keys=True))
    out: Dict[str, object] = {}
    print("  tau:          " + " ".join(f"{t:>15.1f}" for t in grid))
    for form in ("a", "b", "c"):
        lq = np.array([[np.nan if v is None else v for v in x] for x in n.cols[f"lq_{form}"]], dtype=np.float64)
        cells = []
        for j in range(len(grid)):
            m, se, _ = clustered(n.values(n.logged - lq[:, j]))
            cells.append(fmt(m, se))
        print(f"  KL ({form}):       " + " ".join(f"{c:>15}" for c in cells))
        ent = np.array(n.cols[f"H_{form}"], dtype=np.float64).mean(axis=0)
        print(f"  entropy ({form}):  " + " ".join(f"{e:>15.4f}" for e in ent))
        out[f"lq_{form}"] = lq
    print(f"  the players' own entropy at these decisions: {np.mean(n.cols['H_player']):.4f}")
    nll_at = {}
    for form in ("a", "b", "c"):
        seg = n.paths() if form == "c" else n.segments(form)
        if seg is None:
            print(f"  best tau ({form}): not searched, a decision's law is missing")
            continue
        if form == "b":
            best = C.best_tau(seg.nll, n.logged)
            best.update(C=C.share(best["kl"], best["kl_1"]), tau_se=float("nan"), kl_se=float("nan"),
                        C_se=float("nan"))
        else:
            best = C.tau_by_game(seg.nll, n.logged, n.game)
        recheck = max(abs(float((n.logged + seg.nll(1.0 / t)).mean()) - float((n.logged - out[f"lq_{form}"][:, j])
                                                                            .mean())) for j, t in enumerate(grid))
        line = (f"  best tau ({form}): {fmt(best['tau'], best['tau_se'], 3)}{' (at the edge)' if best['edge'] else ''}; "
                f"KL there {fmt(best['kl'], best['kl_se'])}, at 1 {best['kl_1']:.4f}; C {fmt(best['C'], best['C_se'], 3)}")
        if form != "c":
            line += (f"; entropy at 1 {float(seg.entropy(1.0).mean()):.4f}, at tau* "
                     f"{float(seg.entropy(1.0 / best['tau']).mean()):.4f}")
        print(line + f"; the grid from the laws vs the rows: {recheck:.1e}")
        out[f"best_{form}"] = best
        nll_at[form] = seg.nll(1.0 / best["tau"])
    for col, what in (("greedy_eq", "raw:t0"), ("greedy_eo_eq", f"raw:t0+eo{r['eo']:g}")):
        m, se, _ = clustered(n.values(n.cols[col]))
        q = np.mean(n.cols["q_greedy" if col == "greedy_eq" else "q_greedy_eo"])
        print(f"  G ({what}): {fmt(m, se)}; the network's own probability of that action {q:.4f}")
        out[col] = (m, se)
    print("  by the logged action's kind: decisions; KL (a) at 1, at tau*(a); G; G at the offset")
    for code, name in KINDS.items():
        sel = n.kind == code
        if not sel.any():
            continue
        kl1 = float((n.logged - out["lq_a"][:, 0])[sel].mean())
        klb = float((n.logged + nll_at["a"])[sel].mean()) if "a" in nll_at else float("nan")
        g = float(np.asarray(n.cols["greedy_eq"])[sel].mean())
        ge = float(np.asarray(n.cols["greedy_eo_eq"])[sel].mean())
        print(f"    {name:>8}: {int(sel.sum()):5d}; {kl1:.4f}, {klb:.4f}; {g:.4f}; {ge:.4f}")
    conf = np.zeros((4, 4), dtype=np.int64)
    for k, gk in zip(n.cols["kind"], n.cols["greedy"]):
        conf[k, gk[1]] += 1
    print("  the greedy action's kind (columns) by the logged action's (rows): "
          + "; ".join(f"{KINDS[i]} " + " ".join(str(x) for x in conf[i]) for i in range(4)))
    return out


def pairs(nets: List[Net], clustered) -> None:
    print("\n== the same greedy action, by pair (raw:t0; at the offset), clustered by game")
    for x, y in combinations(nets, 2):
        common = set(x.keys) & set(y.keys)
        if not common:
            continue
        gy = dict(zip(y.keys, zip(y.cols["greedy"], y.cols["greedy_eo"])))
        same, same_eo, keys = [], [], []
        for k, g, ge in zip(x.keys, x.cols["greedy"], x.cols["greedy_eo"]):
            if k in common:
                same.append(float(g == gy[k][0]))
                same_eo.append(float(ge == gy[k][1]))
                keys.append(k[0])
        vals = {}
        vals_eo = {}
        for k, a, b in zip(keys, same, same_eo):
            vals.setdefault(k, []).append(a)
            vals_eo.setdefault(k, []).append(b)
        m, se, nd = clustered(vals)
        me, see, _ = clustered(vals_eo)
        print(f"  {x.name} / {y.name}: {nd} decisions; {fmt(m, se)}; {fmt(me, see)}")


def paired_g(x: Net, y: Net, col: str, clustered) -> Tuple[float, float]:
    """x's G less y's on the same decisions, clustered by game."""
    gy = dict(zip(y.keys, y.cols[col]))
    vals: Dict[str, List[float]] = {}
    for k, v in zip(x.keys, x.cols[col]):
        if k in gy:
            vals.setdefault(k[0], []).append(float(v) - float(gy[k]))
    m, se, _ = clustered(vals)
    return m, se


def read_c(c: float, c_se: float, tau: float, tau_se: float) -> str:
    """The registered reading of a calibration share and its best tau (or,
    relative to s1040's, of their difference and ratio): a line is read only
    when the point and its interval of SE_K standard errors agree on it. A
    standard error that is not a number agrees on nothing."""
    if c - SE_K * c_se >= C_FLAT and tau + SE_K * tau_se < TAU_FLAT:
        return "too flat: part of its KL is calibration"
    if c + SE_K * c_se < C_RANKING:
        return "the gap is ranking"
    if c >= C_FLAT and tau >= TAU_FLAT:
        return f"C at or past {C_FLAT} with tau* at or above {TAU_FLAT}: no registered reading"
    return "between the registered lines"


def read_g(d: float, se: float, ref: str) -> str:
    """The registered reading of a network's G less s1040's, as `read_c`."""
    if d - SE_K * se >= -G_NEAR:
        return f"within {G_NEAR} of {ref}'s, or above: its greedy play may be near teacher level"
    if d + SE_K * se < -G_FAR:
        return f"more than {G_FAR} below {ref}'s: it is not"
    return "between the registered lines"


def relative(best: Dict, ref: Dict) -> Optional[Tuple[float, float, float, float]]:
    """(C less the reference's, its paired jackknife error, tau* over the
    reference's, its paired jackknife error), the leave-one-game-out values
    taken game by game on the same decisions; None when the two networks'
    games differ."""
    lb, lr = best.get("loo"), ref.get("loo")
    if not lb or not lr or lb["games"] != lr["games"]:
        return None
    dc = [a - b for a, b in zip(lb["C"], lr["C"])]
    ratio = [a / b for a, b in zip(lb["tau"], lr["tau"])]
    return best["C"] - ref["C"], C.jackknife(dc), best["tau"] / ref["tau"], C.jackknife(ratio)


def readings(nets: List[Net], outs: Dict[str, Dict], clustered) -> None:
    print(f"\n== the registered readings (prereg.md, as change 7 amends them; a line is read when the point and its "
          f"{SE_K:g}-SE interval agree): information for the run session, never a verdict")
    ref = next((n for n in nets if n.name == REFERENCE_NET), None)
    ref_best = outs[ref.name].get("best_a") if ref is not None else None
    rel = ref_best is not None and ref_best["C"] >= TEACHER_C
    if ref_best is not None:
        print(f"  {ref.name} (the baseline): C (a) {ref_best['C']:.3f} +- {ref_best['C_se']:.3f}, tau* "
              f"{ref_best['tau']:.3f} +- {ref_best['tau_se']:.3f}: every other network's C lines are read "
              + (f"relative to it (its C is {TEACHER_C} or more)" if rel else f"on its own (its C is under {TEACHER_C})"))
    for n in nets:
        if n is ref:
            continue
        best = outs[n.name].get("best_a")
        if best:
            own = read_c(best["C"], best["C_se"], best["tau"], best["tau_se"])
            print(f"  {n.name}: C (a) {best['C']:.3f} +- {best['C_se']:.3f}, tau* {best['tau']:.3f} +- "
                  f"{best['tau_se']:.3f}: {own}{'' if rel else '  [registered]'}")
            r = relative(best, ref_best) if ref_best is not None else None
            if r is not None:
                dc, dc_se, ratio, ratio_se = r
                print(f"  {n.name}: C less {ref.name}'s {dc:+.3f} +- {dc_se:.3f}, tau* over {ref.name}'s {ratio:.3f} +- "
                      f"{ratio_se:.3f}: {read_c(dc, dc_se, ratio, ratio_se)}{'  [registered]' if rel else ''}")
            elif rel:
                print(f"  {n.name}: its C cannot be read relative to {REFERENCE_NET}'s (no paired values): "
                      f"no registered reading")
        if ref is None:
            continue
        for col, what in (("greedy_eq", "raw:t0"), ("greedy_eo_eq", "at the offset")):
            d, se = paired_g(n, ref, col, clustered)
            print(f"  {n.name}: G ({what}) less {ref.name}'s, same decisions: {d:+.4f} +- {se:.4f}: "
                  f"{read_g(d, se, ref.name)}")


def wait_turn(max_wait_s: float) -> Optional[str]:
    """Waits while a reading holds c1_read.lock or the guard's summary
    reading is not GO (the module docstring); None once clear, else why,
    after `max_wait_s`. Each new reason is printed once."""
    import c1_guard as G
    guard = G.from_runs()
    waited, said = 0.0, None
    while True:
        st = REC.lock_state()
        if st is not None and st.get("alive", True):
            why = f"{REC.LOCK.name} stands (pid {st.get('pid')}, since {st.get('started')}): a reading runs"
        else:
            what, why = guard.state(end=False)
            if what == G.GO:
                return None
        if waited >= max_wait_s:
            return why
        if why != said:
            print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} waiting: {why}", file=sys.stderr, flush=True)
            said = why
        time.sleep(G.WAIT_S)
        waited += G.WAIT_S


def run_step() -> Optional[int]:
    import c1_guard as G
    return G.from_runs().step()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=None, help="the repository (default: K1_REPO)")
    ap.add_argument("--mode", default="probe", choices=("probe", "game"))
    ap.add_argument("--dir", default=str(HERE), help="the folder of the readings (default: this one)")
    ap.add_argument("--max-wait-min", type=float, default=480.0, help="the longest wait for a clear turn")
    args = ap.parse_args(argv)
    k1_folder(args.repo)
    from k1_sum import clustered
    why = wait_turn(args.max_wait_min * 60.0)
    if why:
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} not summed: still waiting after {args.max_wait_min:g} min: {why}")
        return 1
    t0 = time.perf_counter()
    print(f"summed from {time.strftime('%Y-%m-%d %H:%M:%S')}, the run's last logged step {run_step()}")
    summarize(Path(args.dir), args.mode, clustered)
    print(f"\nsummed until {time.strftime('%Y-%m-%d %H:%M:%S')} ({time.perf_counter() - t0:.0f} s), the run's last "
          f"logged step {run_step()}")
    return 0


def summarize(folder: Path, mode: str, clustered) -> None:
    """Everything the module docstring lists, from `folder`'s readings."""
    rows = jsonl(folder / ("c1_readings.jsonl" if mode == "probe" else "c1_checks.jsonl"))
    last: Dict[str, Dict] = {}
    for r in rows:              # each network's last row, a reading kept over a later "not read"
        if r.get("status") == "read" or last.get(r["net"], {}).get("status") != "read":
            last[r["net"]] = r
    for name, r in last.items():
        if r.get("status") != "read":
            print(f"{name}: not read: {r.get('why')} (the run's step {r.get('run_step')}, {r.get('time')})")
    nets = [Net(folder, mode, r) for r in last.values() if r.get("status") == "read"]
    outs = {n.name: print_net(n, clustered) for n in nets}
    pairs(nets, clustered)
    readings(nets, outs, clustered)


if __name__ == "__main__":
    raise SystemExit(main())
