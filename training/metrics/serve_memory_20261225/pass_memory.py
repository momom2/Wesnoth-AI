"""pass_memory.py: what the own games' pass holds of the card with the layers of its largest time steps recomputed, and
whether its gradient is then the same to the bit. README.md beside this file registers the reading.

    <.venv python> pass_memory.py <network> <folder of its games> <out, new> [--code CHECKOUT]

The loop's own pass over those games, twice: with every layer kept, then with --recompute-layers-from as the chain gives
it to the network's own games. The card must be free, as for serve_memory.py. <out>/result.json: what each pass held and
took, and the parameters whose gradients differ, each by how much of its size.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.gpu_yield import GpuYield  # noqa: E402
from scripts.local_machine import COPIES_IN_QUEUE, require_visible_gpu  # noqa: E402
from training.metrics.large_network_20261204.chain_20261207 import IN_TURN_FROM, MATCH_MB  # noqa: E402
from training.metrics.serve_memory_20261225.serve_memory import REPO, watched  # noqa: E402

WAYS = {"kept": [], "in_turn": ["--recompute-layers-from", str(IN_TURN_FROM)]}
CUT_S = 900.0
# What the forwards alone give: the same in both ways, or one of them computes something else.
SUMS = ("decisions", "game_sides", "replay", "value", "weight")


def pass_cmd(network: Path, games: Path, out: Path) -> List[str]:
    """The pass as the chain's own games run it (the trial round's command, 2026-12-25)."""
    return ["tools/pg_game_pass.py", "--checkpoint", str(network), "--games", str(games), "--out", str(out),
            "--device", "cuda", "--fp16", "--packed-trunk", "--workers", "6", "--streams", "4",
            "--group-decisions", "2600", "--lam", "0.99", COPIES_IN_QUEUE]


def compared(one: Path, two: Path) -> Dict:
    """The two passes' readings and gradients against each other, to the bit."""
    import torch
    a, b = (torch.load(p, map_location="cpu", weights_only=True)["total"] for p in (one, two))
    ra, rb = (json.loads(p.with_suffix(".json").read_text(encoding="utf-8")) for p in (one, two))
    apart = {n: float((b[n].double() - g.double()).norm() / max(float(g.double().norm()), 1e-300))
             for n, g in a.items() if not torch.equal(g, b[n])}
    return {"parameters": len(a), "sums_same": all(ra[k] == rb[k] for k in SUMS), "apart": apart}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("network", type=Path)
    ap.add_argument("games", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--code", type=Path, default=REPO, help="the checkout whose pass runs (default: this file's)")
    a = ap.parse_args(argv)
    require_visible_gpu()
    yields = GpuYield(threshold=25.0, memory_mb=MATCH_MB)
    why = yields.busy_now({os.getpid()})
    if why:
        print(f"not started, the card is the user's ({why})")
        return 2
    a.out.mkdir(parents=True)
    result: Dict = {}
    for way, more in WAYS.items():
        got = watched(pass_cmd(a.network, a.games, a.out / f"{way}.pt") + more, a.code, a.out / f"{way}.log", CUT_S, yields)
        result[way] = got
        well = got["ended_by_itself"] == 0 and not got["stepped_aside"] and not got["display_resets"]
        if not well:
            break
    if well:
        result["compared"] = compared(a.out / "kept.pt", a.out / "in_turn.pt")
        for way in WAYS:
            (a.out / f"{way}.pt").unlink()              # 640 MB each: the readings are what is kept
    (a.out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result))
    return 0 if well else 1


if __name__ == "__main__":
    raise SystemExit(main())
