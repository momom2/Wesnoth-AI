"""Self-play's pass over one folder of games by several trees or settings: each one's time, and its gradient against
the first one's.

    <ROCm python> pass_ab.py OUT --net PI --games FOLDER [--loss-scale-from GRAD_JSON] NAME=TREE[|FLAG[|VALUE]...] ...

The games are self-play games of the network PI with the memories their play kept beside them (scripts/simple_loop_play.py;
the loop deletes a round's when its step is done). The same tree twice shows whether the gradient repeats to the bit.
Everything goes to OUT/result.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

PASS = ("--device", "cuda", "--fp16", "--packed-trunk", "--workers", "6", "--streams", "32", "--group-decisions", "8192",
        "--lam", "0.95", "--both-estimates", "--played-memories", "--copies-in-queue")


def against(total: dict, first: dict) -> dict:
    """How far a gradient is from the first: tensors of the same bits, the whole's distance, the four farthest."""
    off = {n: float((total[n] - first[n]).norm() / first[n].norm().clamp_min(1e-300)) for n in total}
    whole = sum(float((total[n] - first[n]).pow(2).sum()) for n in total) / sum(float(t.pow(2).sum()) for t in first.values())
    return {"same_bits": sum(torch.equal(total[n], first[n]) for n in total), "of": len(total), "whole": whole ** 0.5,
            "worst": sorted(((round(v, 7), n) for n, v in off.items()), reverse=True)[:4]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("passes", nargs="+", metavar="NAME=TREE")
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--loss-scale-from", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    # The pass's own rule for its waits, as the loop starts it under --copies-in-queue.
    env = {k: v for k, v in os.environ.items() if k not in ("AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY")}
    env["PAL_DISABLE_SDMA"] = "1"
    first, lines = None, []
    for k, given in enumerate(a.passes):
        name, tree = given.split("=", 1)
        tree, *flags = tree.split("|")
        grad = a.out / f"grad_{k}_{name}.pt"
        cmd = [sys.executable, "-u", "tools/pg_game_pass.py", "--checkpoint", str(a.net), "--games", str(a.games),
               "--out", str(grad), *PASS, *(["--loss-scale-from", str(a.loss_scale_from)] if a.loss_scale_from else []), *flags]
        begun = time.time()
        with open(a.out / f"{k}_{name}.log", "w", encoding="utf-8") as f:
            rc = subprocess.run(cmd, cwd=tree, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        line = {"name": name, "rc": rc, "wall_s": round(time.time() - begun, 1)}
        if rc == 0:
            got = torch.load(grad, map_location="cpu", weights_only=True)
            total = {n: t.double() for n, t in got["total"].items()}
            line.update(ms_a_decision=[round(1e3 * g["seconds"] / g["decisions"], 3) for g in got["groups"]],
                        decisions=got["decisions"], replay=got["replay"]["half_mean_square"], norm=got["norm"],
                        peak_mb=got["peak_memory_mb"], against_first=None if first is None else against(total, first))
            first = first or total
        lines.append(line)
        print(json.dumps(line), flush=True)
        (a.out / "result.json").write_text(json.dumps(lines, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
