"""Tests of d3_factors.py on synthetic rows (numpy only, no torch, nothing
of the run's): the sums, the registered line, and the refusals.

    python d3_factorstest.py      (exit 0 when every case passes)
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import c1_calc as C  # noqa: E402
import d3_factors as D  # noqa: E402

# Which factors each kind has: attack (0) all four, move (1) actor type target, recruit (2) actor target, end (3) actor.
HAS = {0: (1, 1, 1, 1), 1: (1, 1, 1, 0), 2: (1, 0, 1, 0), 3: (1, 0, 0, 0)}
SIZES = (12, 2, 40, 3)


def log_law(rng: np.random.Generator, n: int, sharp: float) -> np.ndarray:
    z = rng.normal(size=n) * sharp
    return z - np.log(np.exp(z - z.max()).sum()) - z.max()


def decisions(n_games: int, per_game: int, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_games * per_game
    return {"game": np.repeat(np.arange(n_games), per_game), "side": np.zeros(n, dtype=np.int64),
            "index": np.tile(np.arange(per_game), n_games), "kind": rng.integers(0, 4, size=n),
            "logged": -rng.uniform(0.1, 2.0, size=n), "places": rng.integers(0, 2, size=(n, 4))}


def laws(dec: Dict[str, np.ndarray], seed: int, worse: Optional[Dict[int, float]] = None) -> List[List]:
    """Per decision, per factor, (log law, logged place) or None. `worse`
    maps a factor to nats taken off the logged entry's logit at moves (the
    law renormalised), so the network is worse there by construction."""
    rng = np.random.default_rng(seed)
    out = []
    for i, k in enumerate(dec["kind"]):
        row = []
        for f in range(4):
            if not HAS[int(k)][f]:
                row.append(None)
                continue
            v = log_law(rng, SIZES[f], 2.0)
            at = int(dec["places"][i, f])
            if worse and f in worse and int(k) == 1:
                z = v.copy()
                z[at] -= worse[f]
                v = z - np.log(np.exp(z - z.max()).sum()) - z.max()
            row.append((v, at))
        out.append(row)
    return out


def write(folder: Path, mode: str, net: str, dec: Dict[str, np.ndarray], path: List[List],
          kl_shift: float = 0.0, readings: Optional[List[Dict]] = None) -> None:
    rows = folder / "c1_rows"
    rows.mkdir(exist_ok=True)
    arrays = {"games": np.array([f"g{g}" for g in range(int(dec["game"].max()) + 1)]), "game": dec["game"],
              "side": dec["side"], "index": dec["index"], "kind": dec["kind"], "logged": dec["logged"]}
    total = np.zeros(len(dec["logged"]))
    for f, name in enumerate(D.FACTORS):
        ids = [i for i, r in enumerate(path) if r[f] is not None]
        vals, off, idx = C.pack([path[i][f][0] for i in ids], [path[i][f][1] for i in ids])
        arrays.update({f"c_{name}_vals": vals, f"c_{name}_off": off, f"c_{name}_idx": idx,
                       f"c_{name}_ids": np.array(ids, dtype=np.int64)})
        for i in ids:
            v, at = path[i][f]
            if 0 <= at < len(v):
                total[i] += v[at]
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    (rows / f"{mode}_{net}.npz").write_bytes(buf.getvalue())
    kl = float((dec["logged"] - total).mean()) + kl_shift
    if readings is not None:
        readings.append({"mode": mode, "net": net, "grid": [1.0, 0.9], "means": {"kl_a": [kl, 0.0]}})


def flush(folder: Path, mode: str, readings: List[Dict]) -> None:
    name = "c1_readings.jsonl" if mode == "probe" else "c1_checks.jsonl"
    (folder / name).write_text("".join(json.dumps(r) + "\n" for r in readings), encoding="utf-8")


def setup(folder: Path, worse: Optional[Dict[int, float]], n_games: int = 8, mode: str = "probe",
          student: str = "leg4000", **kw) -> None:
    dec = decisions(n_games, 60, seed=1)
    readings: List[Dict] = []
    write(folder, mode, "s1040", dec, laws(dec, 5), readings=readings)
    write(folder, mode, student, dec, laws(dec, 5, worse), readings=readings, **kw)
    flush(folder, mode, readings)


CASES: List = []


def case(fn: Callable) -> Callable:
    CASES.append(fn)
    return fn


@case
def sums_hold() -> None:
    with tempfile.TemporaryDirectory() as t:
        setup(Path(t), {2: 3.0, 0: 1.3})
        rows, kl, _, checks = D.read("probe", Path(t))
        r = rows["leg4000"]
        assert max(checks.values()) < 1e-9, checks
        parts = sum(v["gap"]["value"] for v in r["factors"].values())
        assert abs(parts - r["total"]["value"]) < 1e-12
        assert abs(r["total"]["value"] - (kl["leg4000"] - kl["s1040"])) < 1e-9
        assert abs(sum(v["share"]["value"] for v in r["factors"].values()) - 1.0) < 1e-12
        in_total = sum(v["gap_in_total"]["value"] for v in r["kinds"].values())
        assert abs(in_total - r["total"]["value"]) < 1e-12


@case
def hex_only_worse_reads_heavy() -> None:
    with tempfile.TemporaryDirectory() as t:
        setup(Path(t), {2: 4.0})
        rows, *_ = D.read("probe", Path(t))
        r = rows["leg4000"]
        assert r["reading"]["heavy_on_the_hex"], (r["S_hex"], r["Q"])
        assert r["reading"]["most_of_the_move_gap"] == "target"
        assert r["kinds"]["move"]["factors"]["actor"]["gap_per_decision"]["value"] == 0.0


@case
def actor_only_worse_reads_not_heavy() -> None:
    with tempfile.TemporaryDirectory() as t:
        setup(Path(t), {0: 4.0})
        rows, *_ = D.read("probe", Path(t))
        r = rows["leg4000"]
        assert r["reading"]["readable"] and not r["reading"]["heavy_on_the_hex"]
        assert r["reading"]["most_of_the_move_gap"] == "actor"
        assert "no reason" in r["reading"]["says"]


@case
def one_game_reads_no_line() -> None:
    with tempfile.TemporaryDirectory() as t:
        setup(Path(t), {2: 4.0}, n_games=1, mode="game")
        rows, *_ = D.read("game", Path(t))
        rd = rows["leg4000"]["reading"]
        assert not rd["readable"] and not rd["heavy_on_the_hex"] and "no line" in rd["says"]


@case
def leg5000_decides() -> None:
    with tempfile.TemporaryDirectory() as t:
        folder = Path(t)
        dec = decisions(8, 60, seed=1)
        readings: List[Dict] = []
        write(folder, "probe", "s1040", dec, laws(dec, 5), readings=readings)
        write(folder, "probe", "leg4000", dec, laws(dec, 5, {0: 4.0}), readings=readings)
        write(folder, "probe", "leg5000", dec, laws(dec, 5, {2: 4.0}), readings=readings)
        flush(folder, "probe", readings)
        rows, kl, ref, checks = D.read("probe", folder)
        text = D.report("probe", rows, kl, len(ref["logged"]), 8, checks)
        assert text[-1].startswith("the registered reading (leg5000's") and "heavy on the hex" in text[-1]


def refused(fn: Callable[[Path], None], needle: str) -> None:
    with tempfile.TemporaryDirectory() as t:
        fn(Path(t))
        try:
            D.read("probe", Path(t))
        except D.Refused as e:
            assert needle in str(e), str(e)
            return
        raise AssertionError(f"not refused ({needle})")


@case
def refuses_a_kl_off_its_reading() -> None:
    refused(lambda p: setup(p, {2: 2.0}, kl_shift=2e-6), "miss their bar")


@case
def refuses_other_decisions() -> None:
    def f(p: Path) -> None:
        dec = decisions(8, 60, seed=1)
        other = dict(dec, kind=(dec["kind"] + 1) % 4)
        readings: List[Dict] = []
        write(p, "probe", "s1040", dec, laws(dec, 5), readings=readings)
        write(p, "probe", "leg4000", other, laws(other, 5), readings=readings)
        flush(p, "probe", readings)
    refused(f, "not s1040's")


@case
def refuses_without_s1040() -> None:
    def f(p: Path) -> None:
        dec = decisions(8, 60, seed=1)
        readings: List[Dict] = []
        write(p, "probe", "leg4000", dec, laws(dec, 5), readings=readings)
        flush(p, "probe", readings)
    refused(f, "no probe rows of s1040")


@case
def refuses_a_place_outside_its_law() -> None:
    def f(p: Path) -> None:
        dec = decisions(8, 60, seed=1)
        bad = laws(dec, 5)
        bad[3][0] = (bad[3][0][0], SIZES[0])
        readings: List[Dict] = []
        write(p, "probe", "s1040", dec, laws(dec, 5), readings=readings)
        write(p, "probe", "leg4000", dec, bad, readings=readings)
        flush(p, "probe", readings)
    refused(f, "outside its law")


@case
def refuses_a_network_without_a_reading() -> None:
    def f(p: Path) -> None:
        dec = decisions(8, 60, seed=1)
        readings: List[Dict] = []
        write(p, "probe", "s1040", dec, laws(dec, 5), readings=readings)
        write(p, "probe", "leg4000", dec, laws(dec, 5))
        flush(p, "probe", readings)
    refused(f, "leg4000: no probe row")


def main() -> int:
    failed = 0
    for fn in CASES:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001  (a test runner reports every failure)
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"{len(CASES) - failed} of {len(CASES)} pass")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
