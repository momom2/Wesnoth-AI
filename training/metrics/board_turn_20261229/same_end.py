"""A network as it is, but that sees the second side's board from the first side's end: same_end.py NET.pt OUT.pt

The weights stay; the checkpoint's unit row goes from version 3 to 4 (wesnoth_ai/encoder.py), so that the second side's rows carry their
places on the board laid as the first side sees it (wesnoth_ai/board_turn.py)."""
import sys
from pathlib import Path

import torch

if __name__ == "__main__":
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if checkpoint["unit_row_version"] != 3 or out.exists():
        raise SystemExit(f"{source} reads version {checkpoint['unit_row_version']}, not 3, or {out} stands already")
    torch.save({**checkpoint, "unit_row_version": 4}, out)
    print(f"{out}: {source}, both sides from one end")
