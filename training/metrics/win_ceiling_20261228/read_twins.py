"""How wrong the win estimate is, by twin games (play_twins.py).

For a position s with the true chance V*(s) = E[z | s], two games played on from it with independent luck give, for any
estimate V(s), E[(z1 - V)(z2 - V) | s] = (V* - V)^2: the estimate's own error, free of the luck that no estimate can
know. Its mean over the decisions of the stored games is the part of the squared error that a better estimate could
take away. A fork is drawn alike among its game's decisions, so a game's reading is weighed by its length.

    python read_twins.py STORED_GAMES TWINS_DIR TWINS [--out FILE]
"""
import argparse
import gzip
import json
import random
from pathlib import Path

import numpy as np

SEED_BASE = 700_000_000


def record(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.loads(f.readline())


def fork_of(stored: Path, decisions: int) -> int:
    """twin_game.fork_of."""
    return random.Random(f"twin|{stored.name.split('.')[0].rsplit('_', 1)[1]}").randrange(decisions)


def last_of_other(ds: list, at: int) -> float:
    """The other side's latest estimate before decision `at`, from the view of the side that decides there; NaN if none."""
    side = ds[at]["side"]
    return next((-d["v"] for d in reversed(ds[:at]) if d["side"] != side), float("nan"))


def read(stored_dir: Path, twins_dir: Path, twins: int) -> list:
    """Per stored game: the fork's position and its twins' results, from the view of the side that decides there."""
    by_seed = {int(p.name.split(".")[0].rsplit("_", 1)[1]): p for p in twins_dir.glob("*.game.jsonl.gz")}
    rows = []
    for root, path in enumerate(sorted(stored_dir.glob("*.game.jsonl.gz"))):
        mine = [by_seed[SEED_BASE + root * twins + j] for j in range(twins) if SEED_BASE + root * twins + j in by_seed]
        if not mine:
            continue
        rec = record(path)
        ds = rec["decisions"]
        fork = fork_of(path, len(ds))
        side = ds[fork]["side"]
        z, after, v_twins = [], [], []
        for p in mine:
            t = record(p)
            td = t["decisions"]
            same = [(a["side"], a["action"], a["n"]) == (b["side"], b["action"], b["n"]) for a, b in zip(ds[:fork], td)]
            if len(same) < fork or not all(same) or td[fork]["n"] != ds[fork]["n"]:
                raise SystemExit(f"{p.name}: its past is not {path.name}'s")
            z.append(0 if t["winner"] not in (1, 2) else 1 if t["winner"] == side else -1)
            after.append(len(td) - fork)
            v_twins.append(td[fork]["v"])
        turn = 1 + sum(d["side"] == side and d["action"][1] == 3 for d in ds[:fork])
        start = fork == 0 or ds[fork - 1]["side"] != side or ds[fork - 1]["action"][1] == 3
        rows.append(dict(game=path.name, fork=fork, length=len(ds), side=side, turn=turn, first=start, v=ds[fork]["v"],
                         v_twins=float(np.mean(v_twins)), v_other=last_of_other(ds, fork), z=z, after=after,
                         z_stored=0 if rec["winner"] not in (1, 2) else 1 if rec["winner"] == side else -1))
    return rows


def pairs(z: np.ndarray, v: float) -> float:
    """The mean of (zi - v)(zj - v) over the pairs of a position's games."""
    d = z - v
    return (d.sum() ** 2 - (d ** 2).sum()) / (len(z) * (len(z) - 1))


def table(rows: list, of) -> dict:
    """The means over positions, each weighed by its game's length: the squared error of the estimate `of(row)`, the part of
    it that is the estimate's own, and the share of the results' spread that it explains and that the truth would."""
    w = np.array([r["length"] for r in rows], float)
    z = [np.array(r["z"], float) for r in rows]
    v = np.array([of(r) for r in rows])
    keep = np.isfinite(v) & np.array([len(x) > 1 for x in z])
    w, v, z = w[keep], v[keep], [x for x, k in zip(z, keep) if k]
    se = np.array([((x - u) ** 2).mean() for x, u in zip(z, v)])
    own = np.array([pairs(x, u) for x, u in zip(z, v)])
    square = np.array([(x ** 2).mean() for x in z])

    def means(at):
        s, o, q = (np.average(y[at], weights=w[at]) for y in (se, own, square))
        return np.array([s, o, 1 - s / q, 1 - (s - o) / q])
    rng = np.random.default_rng(0)
    boot = np.stack([means(rng.integers(0, len(w), len(w))) for _ in range(2000)])
    return {"positions": len(w), **{k: [float(a), float(b)] for k, a, b in zip(
        ("squared_error", "its_own_part", "explains", "could_explain"), means(np.arange(len(w))), boot.std(0))}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stored", type=Path)
    ap.add_argument("twins_dir", type=Path)
    ap.add_argument("twins", type=int)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rows = read(a.stored, a.twins_dir, a.twins)
    both = lambda r: r["v"] if not np.isfinite(r["v_other"]) else (r["v"] + r["v_other"]) / 2         # noqa: E731
    views = {"own estimate": (rows, lambda r: r["v"]), "the other side's latest": (rows, lambda r: r["v_other"]),
             "their mean": (rows, both), "nothing (0)": (rows, lambda r: 0.0)}
    for name, lo, hi in (("turns 1 to 5", 1, 5), ("turns 6 to 10", 6, 10), ("turns 11 to 20", 11, 20), ("turns 21 on", 21, 999)):
        some = [r for r in rows if lo <= r["turn"] <= hi]
        if len(some) > 5:
            views[f"their mean, {name}"] = (some, both)
    out = {k: table(r, f) for k, (r, f) in views.items()}
    for k, t in out.items():
        print(f"{k:28s} {t['positions']:4d} positions | squared error {t['squared_error'][0]:.3f} ± {t['squared_error'][1]:.3f} | "
              f"its own part {t['its_own_part'][0]:.3f} ± {t['its_own_part'][1]:.3f} | explains {t['explains'][0]:.1%}, "
              f"could {t['could_explain'][0]:.1%} ± {t['could_explain'][1]:.1%}")
    print("estimate at the fork, stored against replayed: largest difference",
          round(max(abs(r["v"] - r["v_twins"]) for r in rows), 4))
    if a.out:
        a.out.write_text(json.dumps({"table": out, "positions": rows}, indent=0), encoding="utf-8")


if __name__ == "__main__":
    main()
