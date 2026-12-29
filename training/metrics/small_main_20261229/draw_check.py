"""Whether a pass that learns from a weighted draw of the turns (tools/turn_draw.py) tells what the whole pass over the same
games does, on the card (docs/small_main_prereg_20261229.md, departure 4).

    python draw_check.py WHOLE.pt DRAWN.pt --evidence FILE

Over the draws the drawn gradient's mean is the whole one, so what lies between the two is the draw's own noise: of the whole
gradient's square, which is nearly all noise itself, the share by which the draw makes the noise larger. Both are measured in
the step tool's metric (../natural_step_20261229/recycle.py). The part of the difference along the whole gradient should be 0.

The share should be the 0.06 that the logs say (draw.square, `expected`, counts the weights alone: a turn whose move was all but
forced, drawn at one chance in ten, puts it far up and tells nothing). Fine is a share between LEAST and MOST.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
sys.path[:0] = [str(TREE / "training/metrics/natural_step_20261229"), str(TREE), str(TREE / "tools")]
from recycle import Blocks  # noqa: E402

LEAST, MOST = 0.005, 0.2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("whole", type=Path)
    ap.add_argument("drawn", type=Path)
    ap.add_argument("--evidence", default="C:/Users/momom2/wesnoth_runs/natural_step_20261229/fisher_all32.pt")
    a = ap.parse_args()
    past = Blocks(a.evidence)
    kept = [torch.load(p, map_location="cpu", weights_only=True) for p in (a.whole, a.drawn)]
    told = [json.loads(p.with_suffix(".json").read_text(encoding="utf-8")) for p in (a.whole, a.drawn)]
    whole, drawn = (past.of(k["total"]) for k in kept)
    apart, flat = drawn - whole, past.precondition(whole)
    share = float(apart @ past.precondition(apart)) / float(whole @ flat)
    along = float(apart @ flat) / float(whole @ flat)
    square = told[0]["decisions"] * told[0]["weight"]["mean_square"]
    expected = told[1]["draw"]["square"] / square - 1
    steps = [past.of(k["step"]) for k in kept]
    alike = float(steps[0] @ steps[1]) / float(steps[0].norm() * steps[1].norm())
    fine = LEAST < share < MOST and abs(along) < 0.1
    print(json.dumps({"share": share, "expected": expected, "along": along, "steps_cosine": alike, "seconds": [t["seconds"] for t in told],
                      "decisions": [t["decisions"] for t in told], "draw": told[1]["draw"], "kl": [t["natural"]["read"] for t in told],
                      "slopes": [t["natural"]["slope"] for t in told], "fine": fine}, indent=1))
    return 0 if fine else 1


if __name__ == "__main__":
    raise SystemExit(main())
