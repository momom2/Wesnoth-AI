"""pdh_beside_hip.py: do Windows' readings made in process answer in a
process that holds the card?

Since 0.53.1 (fix/teach-between-steps) the teaching reads the GPU memory
counters in its own process before every step (tools/pg_teach.py,
`card_memory`, through PDH: scripts/windows_api.py), and counts the
display resets through the event log's API after every step's gradient
(scripts/teach_local.py, `display_resets`), where a PowerShell child read
both before. Neither has run beside the ROCm runtime: the lane that built
them had no card. This program holds a context and --mb of memory on the
card, as the teaching does, and takes --readings readings of the memory,
every other one with a burst of kernels queued and not waited for, and a
reading of the resets every 50th.

    set HIP_VISIBLE_DEVICES=1
    set AMD_SERIALIZE_COPY=3
    <the ROCm venv>\\python training\\metrics\\pdh_beside_hip_20261218\\pdh_beside_hip.py --out <a new folder>

AMD_SERIALIZE_COPY=3 is the teaching's setting (the wait at each copy
only). The run must be stopped first (a STOP file in its directory, and
its tool gone): one job is on the card at a time. Before it takes the
card, the program reads whether the card is the user's by the runners'
policy (scripts/gpu_yield.py) at the teaching's own levels (YIELD_PCT,
YIELD_MB), and does not run while it is (exit 2).

The readings read as the teaching needs them when every reading of the
memory answers, none takes 1 s (the teaching gives one 30 s), each finds
this process's own memory on the card, and no reset is counted. Exit 0
then, 1 otherwise, 2 not run; out/result.json holds the figures.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
import time
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.gpu_yield import GpuYield  # noqa: E402
from scripts.local_machine import require_visible_gpu  # noqa: E402

RESET_EVERY = 50                    # memory readings between two readings of the resets
SLOW_S = 1.0                        # a reading this long reads as wrong (the teaching waits 30 s)
BURST = 8                           # kernels queued before a busy reading, a few ms each
# The teaching's levels (docs/large_network_prereg_20261204.md, "The card", and departure 7's "The levels";
# its runner's --yield-gpu 25 --yield-gpu-mb 5100): an engine's time, and the MB the other programs hold.
# This program holds --mb (1,024 MB) beside its context, less than the teaching's pass (2,531 MB at its peak).
YIELD_PCT, YIELD_MB = 25.0, 5100.0


def summary(values: List[float]) -> dict:
    return {"min": min(values), "median": statistics.median(values), "max": max(values)} if values else {}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="a new folder")
    ap.add_argument("--readings", type=int, default=2000)
    ap.add_argument("--mb", type=int, default=1024, help="memory held on the card while reading")
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error(f"{args.out} exists: give a new folder")
    require_visible_gpu()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    why = GpuYield(threshold=YIELD_PCT, memory_mb=YIELD_MB).busy_now({os.getpid()})
    if why:                                 # read before this process takes the card
        print(f"the card is the user's ({why}): not run", file=sys.stderr)
        return 2
    import torch

    from scripts.teach_local import display_resets
    from tools.pg_teach import card_memory
    if not torch.cuda.is_available():
        print("no card visible to torch: not run", file=sys.stderr)
        return 2
    t0 = time.time()
    device = torch.device("cuda")
    held = torch.ones(args.mb * 2 ** 20 // 4, dtype=torch.float32, device=device)
    a = torch.randn(2048, 2048, device=device, dtype=torch.float16)
    torch.cuda.synchronize()
    seconds, own, others, resets = {"idle": [], "busy": []}, [], [], []
    missing = 0
    for i in range(args.readings):
        busy = i % 2 == 1
        if busy:
            for _ in range(BURST):
                a = torch.tanh(a @ a * 1e-3)
        t = time.perf_counter()
        reading = card_memory()
        seconds["busy" if busy else "idle"].append(time.perf_counter() - t)
        if busy:
            torch.cuda.synchronize()
        if reading is None:
            missing += 1
        else:
            others.append(reading[0])
            own.append(reading[1])
        if i % RESET_EVERY == RESET_EVERY - 1:
            t = time.perf_counter()
            resets.append((display_resets(t0), time.perf_counter() - t))
    reserved_mb = torch.cuda.memory_reserved(device) / 2 ** 20
    del held
    slowest = max(seconds["idle"] + seconds["busy"])
    counted = max((n for n, _ in resets), default=0)
    ok = missing == 0 and slowest < SLOW_S and bool(own) and min(own) > 0 and counted == 0
    result = {"ok": ok, "readings": args.readings, "missing": missing,
              "seconds": {k: summary(v) for k, v in seconds.items()},
              "own_mb": summary(own), "others_mb": summary(others), "torch_reserved_mb": reserved_mb,
              "resets": {"readings": len(resets), "counted": counted, "seconds": summary([s for _, s in resets])},
              "env": {k: os.environ.get(k) for k in ("HIP_VISIBLE_DEVICES", "AMD_SERIALIZE_COPY",
                                                     "AMD_SERIALIZE_KERNEL")},
              "torch": str(torch.__version__), "began": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
              "minutes": (time.time() - t0) / 60.0}
    args.out.mkdir(parents=True)
    (args.out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
