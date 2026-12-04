"""The teaching on the local RX 6600 (tools/pg_teach.py;
docs/large_network_prereg_20261204.md).

    set HIP_VISIBLE_DEVICES=1
    <rocm venv>/python scripts/teach_local.py --keep-awake -- --start fresh.pt --run <simple_loop> ^
        --rounds 609 1027 --out <dir> --lr 1e-4 --warmup 100 --seed 20261204 --device cuda --fp16 --packed-trunk

Everything after `--` is the tool's. What the desktop adds:

- the GPU is picked (HIP_VISIBLE_DEVICES), and the pass's kernels run
  serialized (AMD_SERIALIZE_KERNEL=3, set here before torch loads:
  unserialized, the pg tools' fp16 kernels faulted the card);
- --keep-awake holds the machine awake while the run lives;
- a display-driver reset (Windows System event 4101) since the run began
  stops it before the next step is taken: the tool saves the state of the
  step before and writes a STOP file (exit 5).

The run stops between steps on a STOP file in the tool's --out (exit 2),
and the same command goes on from its state.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.local_machine import (  # noqa: E402
    SERIALIZE_ENV, display_resets_since, keep_awake, require_visible_gpu, reset_reason,
)


class ResetGuard:
    """The tool's guard: why the run stops (a display reset since it began),
    or None."""

    def __init__(self, resets=display_resets_since):
        self.since = time.time()
        self._resets = resets

    def __call__(self) -> Optional[str]:
        n = self._resets(self.since)
        return reset_reason(n, "the teaching") if n else None


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--keep-awake", action="store_true")
    args = ap.parse_args(argv[:cut])
    require_visible_gpu()
    os.environ.update(SERIALIZE_ENV)                 # before torch loads the device's runtime
    if args.keep_awake:
        keep_awake()
    from tools.pg_teach import main as teach
    return teach(argv[cut + 1:], guard=ResetGuard())


if __name__ == "__main__":
    raise SystemExit(main())
