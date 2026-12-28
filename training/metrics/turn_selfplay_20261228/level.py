"""A match's Elo with its dice's luck and what its seeds are known for taken out.

    <.venv python> level.py fit EARLIER.jsonl            writes level_fit.json beside this file
    <.venv python> level.py check EARLIER.jsonl          the earlier matches, each corrected by the others
    <.venv python> level.py read MATCHES.jsonl           each match as played, and corrected by level_fit.json

The files are rows of tools/match_luck.py's walk (`walk --match NAME=FOLDER --out FILE`). EARLIER: matches against
the same reference on the same seeds, played before, by networks of about one level. They give the coefficients,
fitted once and then fixed:

    result = the match's level + b (the mean result of the other earlier matches on the game's seed, less its mean)
             + c . (the luck of the game's fights, tools/match_luck.py's columns)

A game's luck has mean zero whatever is played, and the seeds are the same in every match. So the correction takes
noise off a match's level, and off its difference with another, and moves neither on average.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

FIT = Path(__file__).with_name("level_fit.json")
COLUMNS = ("hp", "material", "material_nonterminal", "terminal", "value_50", "value_100", "value_200")


def rows_of(path: Path) -> Dict[str, List[dict]]:
    """By match, its decisive games in the order of their seeds."""
    out: Dict[str, List[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("decisive") and "error" not in row:
            out.setdefault(row["match"], []).append(row)
    return {m: sorted(rows, key=lambda r: r["seed"]) for m, rows in sorted(out.items())}


def results(rows: List[dict]) -> np.ndarray:
    return np.array([r["z"] for r in rows], dtype=float)


def history(matches: Dict[str, List[dict]], but: str = "") -> Dict[int, float]:
    """By seed, the mean result in `matches` but one, each less its match's mean; the seeds that at least half of
    them played."""
    sums: Dict[int, List[float]] = {}
    for m, rows in matches.items():
        if m != but:
            level = results(rows).mean()
            for r in rows:
                sums.setdefault(r["seed"], []).append(r["z"] - level)
    return {s: float(np.mean(v)) for s, v in sums.items() if len(v) >= 0.5 * (len(matches) - (but in matches))}


def features(rows: List[dict], seeds: Dict[int, float]) -> np.ndarray:
    centre = float(np.mean(list(seeds.values())))
    return np.array([[seeds.get(r["seed"], centre) - centre, *(r["S"][c] for c in COLUMNS)] for r in rows])


def fitted(matches: Dict[str, List[dict]]) -> np.ndarray:
    """The coefficients, each game against its own match's mean and the other matches' seeds."""
    xs, zs = [], []
    for m, rows in matches.items():
        x = features(rows, history(matches, m))
        xs.append(np.column_stack([x[:, :1] - x[:, :1].mean(0), x[:, 1:]]))
        zs.append(results(rows) - results(rows).mean())
    x = np.concatenate(xs)
    return np.linalg.lstsq(x - x.mean(0), np.concatenate(zs), rcond=None)[0]


def corrected(rows: List[dict], seeds: Dict[int, float], b: np.ndarray) -> np.ndarray:
    return results(rows) - features(rows, seeds) @ b


def elo(z: np.ndarray) -> Tuple[float, float]:
    """(Elo, its standard error) of results between -1 and 1 on average."""
    p = (1 + z.mean()) / 2
    return 400 * math.log10(p / (1 - p)), z.std(ddof=1) / math.sqrt(len(z)) / 2 * 400 / math.log(10) / (p * (1 - p))


def check(earlier: Dict[str, List[dict]]) -> None:
    raw, better, errors = [], [], []
    for m, rows in earlier.items():
        others = {k: v for k, v in earlier.items() if k != m}
        (e0, s0), (e1, s1) = elo(results(rows)), elo(corrected(rows, history(others), fitted(others)))
        raw.append(e0)
        better.append(e1)
        errors.append((s0, s1))
        print(f"{m}: {len(rows)} games, as played {e0:+.1f} +- {s0:.1f}, corrected {e1:+.1f} +- {s1:.1f}")
    s0, s1 = np.sqrt(np.mean(np.square(errors), axis=0))
    print(f"{len(raw)} matches: as played mean {np.mean(raw):+.1f}, scatter {np.std(raw, ddof=1):.1f} (claimed {s0:.1f}); "
          f"corrected mean {np.mean(better):+.1f}, scatter {np.std(better, ddof=1):.1f} (claimed {s1:.1f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("fit", "check", "read"))
    ap.add_argument("rows", type=Path)
    a = ap.parse_args()
    matches = rows_of(a.rows)
    if a.what == "check":
        check(matches)
        return
    if a.what == "fit":
        FIT.write_text(json.dumps({"matches": sorted(matches), "columns": COLUMNS,
                                   "coefficients": fitted(matches).tolist(),
                                   "seeds": {str(s): round(v, 6) for s, v in sorted(history(matches).items())}}) + "\n",
                       encoding="utf-8", newline="\n")
        return
    fit = json.loads(FIT.read_text(encoding="utf-8"))
    seeds, b = {int(s): v for s, v in fit["seeds"].items()}, np.array(fit["coefficients"])
    for m, rows in matches.items():
        (e0, s0), (e1, s1) = elo(results(rows)), elo(corrected(rows, seeds, b))
        known = sum(r["seed"] in seeds for r in rows)
        print(f"{m}: {len(rows)} games ({known} on known seeds), as played {e0:+.1f} +- {s0:.1f}, "
              f"corrected {e1:+.1f} +- {s1:.1f}")


if __name__ == "__main__":
    main()
