"""The same weights in the view in which both sides see the board from the same end (wesnoth_ai/board_turn.py; unit row version 5).

    python tools/one_end.py --checkpoint pi.pt --out pi_one_end.pt

For a player's checkpoint or the judge's (tools/critic.py), of unit row version 3. Nothing but the version changes: as the first
side the network is what it was, and as the second it reads the board as the first side does.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.eval_provenance import file_sha256  # noqa: E402
from wesnoth_ai.checkpoint_structure import saved_structure  # noqa: E402

FROM, TO = 3, 5


def one_end(checkpoint: Path, out: Path) -> None:
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    version = int(saved_structure(ck)["unit_row_version"])
    if version != FROM:
        raise SystemExit(f"{checkpoint} has unit rows of version {version}, not {FROM}")
    part = out.with_name(out.name + ".part")
    torch.save({**ck, "unit_row_version": TO, "one_end": {"base_sha256": file_sha256(checkpoint)}}, part)
    part.replace(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    one_end(args.checkpoint, args.out)
