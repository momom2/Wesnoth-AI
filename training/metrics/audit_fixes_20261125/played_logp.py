"""How deterministic the loop's policy is, round by round, from its logs.

Each decision of a self game logs the log probability the policy gave the
action it sampled (`logp`, under the masked joint law it sampled from).
Its mean over a round's decisions is minus the policy's mean entropy at
the positions it meets: nearer 0, the policy is more deterministic. Read
overall and by the kind of decision, with a standard error over the games.

    python -I -X utf8 played_logp.py --run <run dir> --rounds 1 1025 --every 32 --out X.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from tools.game_record import read_records  # noqa: E402

RECORD_SUFFIX = ".game.jsonl.gz"
KINDS = {0: "attack", 1: "move", 2: "recruit", 3: "end_turn"}     # wesnoth_ai/server_priors.py


def ratio(sums, counts) -> dict:
    """The mean of a per-decision quantity, the games as units."""
    sums, counts = np.asarray(sums, dtype=float), np.asarray(counts, dtype=float)
    keep = counts > 0
    if not keep.any():
        return {"n": 0}
    mean = sums.sum() / counts.sum()
    g = int(keep.sum())
    se = math.sqrt(((sums[keep] - mean * counts[keep]) ** 2).sum() * g / (g - 1)) / counts.sum() if g > 1 else None
    return {"n": int(counts.sum()), "games": g, "mean": mean, "se": se}


def read_round(run: Path, k: int) -> dict:
    per_game = []
    for path in sorted((run / f"round_{k:04d}" / "games_self").glob("*" + RECORD_SUFFIX)):
        records = list(read_records(path))
        if len(records) != 1:
            continue
        ds = [d for d in records[0]["decisions"] if not d["refused"]]
        logp = np.array([float(d["logp"]) for d in ds])
        kinds = np.array([int(d["action"][1]) for d in ds])
        if len(ds) and np.isfinite(logp).all():
            per_game.append((logp, kinds))
    row = {"round": k, "all": ratio([x.sum() for x, _ in per_game], [len(x) for x, _ in per_game]),
           "decisions_a_turn": sum(len(x) for x, _ in per_game) / max(1, sum(int((c == 3).sum()) for _, c in per_game))}
    for code, name in KINDS.items():
        row[name] = ratio([x[c == code].sum() for x, c in per_game], [int((c == code).sum()) for _, c in per_game])
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--rounds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    ap.add_argument("--every", type=int, default=32)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rows = []
    print("round   games   all decisions        attack    move   recruit  end_turn   decisions a turn")
    for k in range(args.rounds[0], args.rounds[1] + 1, args.every):
        row = read_round(args.run, k)
        rows.append(row)
        a = row["all"]
        print(f"{k:>5}   {a['games']:>5}   {a['mean']:+.4f} +- {a['se']:.4f}   "
              + "  ".join(f"{row[name]['mean']:+.3f}" for name in KINDS.values())
              + f"   {row['decisions_a_turn']:.2f}", flush=True)
    if args.out:
        args.out.write_text(json.dumps({"run": str(args.run), "rounds": rows}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
