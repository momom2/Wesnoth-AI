"""Whether one tensor keeps moving the same way across the run's kept checkpoints.

Read at a list of rounds that each hold a checkpoint: the tensor's norm, the
move between each two neighbours of the list, the cosine between every two
of those moves, the cosine of each move with the tensor itself (a move along
the tensor is a rescaling of it), and the straight distance from the first
round to the last against the sum of the moves.

    python -I -X utf8 tensor_drift.py --tensor value_head.0.weight --out X.json <run dir> <round> <round> [...]
"""
import argparse
import json
from pathlib import Path

import torch


def tensor_at(run: Path, round_number: int, name: str) -> torch.Tensor:
    ck = torch.load(run / f"round_{round_number:04d}" / "pi.pt", map_location="cpu", weights_only=True)
    return ck["model_state"][name].double().flatten()


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("rounds", nargs="+", type=int)
    ap.add_argument("--tensor", default="value_head.0.weight")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    values = [tensor_at(args.run, r, args.tensor) for r in args.rounds]
    moves = [b - a for a, b in zip(values, values[1:])]
    spans = [[a + 1, b] for a, b in zip(args.rounds, args.rounds[1:])]
    out = {
        "tensor": args.tensor,
        "rounds": args.rounds,
        "norm": [float(v.norm()) for v in values],
        "spans": spans,
        "move": [float(m.norm()) for m in moves],
        "cosine_of_move_with_tensor": [cosine(m, v) for m, v in zip(moves, values)],
        "cosine_between_moves": [[cosine(a, b) for b in moves] for a in moves],
        "first_to_last": float((values[-1] - values[0]).norm()),
        "sum_of_moves": float(sum(m.norm() for m in moves)),
    }
    print(args.tensor, "norm by round:", " ".join(f"{r}:{n:.4f}" for r, n in zip(args.rounds, out["norm"])))
    for span, move, along in zip(spans, out["move"], out["cosine_of_move_with_tensor"]):
        print(f"  rounds {span[0]} to {span[1]}: moved {move:.5f}, cosine with the tensor {along:+.3f}")
    print("cosines between moves:")
    for span, row in zip(spans, out["cosine_between_moves"]):
        print(f"  {span[0]:4d}-{span[1]:<4d} " + " ".join(f"{c:+.2f}" for c in row))
    print(f"first to last {out['first_to_last']:.5f}, sum of the moves {out['sum_of_moves']:.5f}")
    if args.out:
        args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
