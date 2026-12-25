"""serve_memory.py: what the servers of the larger network's own games hold of the card. README.md beside this file
registers the reading.

    <.venv python> serve_memory.py <network A> <network B> <out, new> [--code CHECKOUT] [--seconds 300]

Plays a round's games against a past self (scripts/simple_loop_play.py's own command, 64 in flight, the forward capped
as in the legs' matches) between two networks, reads the card's memory every second, and ends the games after
--seconds: none is kept. The card must be free: it runs at a stop of the run (scripts/move_pin.py's program after
`--`). <out>/result.json: per process the most it held, the other programs' most, and what each server had served.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.gpu_yield import GpuYield, card_adapter, gpu_memory, others_memory_mb, tree_pids  # noqa: E402
from scripts.local_machine import display_resets_since, kill_tree, require_visible_gpu, tool_env  # noqa: E402
from scripts.simple_loop_play import GAME_TIMEOUT_MIN, play_argv  # noqa: E402
from training.metrics.large_network_20261204.chain_20261207 import FORWARD_CAP, MATCH_MB, ROCM  # noqa: E402

GAMES, WORKER_GAMES = 64, 8       # the chain's own games: 64 in flight, the loop's default 8 a worker
SEED_BASE = 90_000_000            # under the loop's seeds (100,000,000 on), over the earlier rounds'
SMALL_MB = 200                    # a process that holds less than this is not a server


def last_counters(games: Path) -> Dict[str, dict]:
    """Each server's running totals as its timeline last wrote them (every 30 s)."""
    out = {}
    for p in sorted(games.glob(".inference_server_*.timeline.jsonl")):
        lines = p.read_text(encoding="utf-8").splitlines()
        if lines:
            out[p.name.split(".")[1]] = json.loads(lines[-1])
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--code", type=Path, default=REPO, help="the checkout whose games run (default: this file's)")
    ap.add_argument("--seconds", type=float, default=300.0)
    a = ap.parse_args(argv)
    require_visible_gpu()
    yields = GpuYield(threshold=25.0, memory_mb=MATCH_MB)
    why = yields.busy_now({os.getpid()})
    if why:
        print(f"not started, the card is the user's ({why})")
        return 2
    a.out.mkdir(parents=True)
    cmd = play_argv("a", a.a, "b", a.b, a.out / "games", GAMES, SEED_BASE, GAMES, WORKER_GAMES, GAME_TIMEOUT_MIN,
                    FORWARD_CAP)
    held: Dict[int, float] = {}
    others, t0, n = 0.0, time.time(), 0
    with open(a.out / "games.log", "w", encoding="utf-8") as log:
        p = subprocess.Popen([ROCM, "-u", *cmd], cwd=a.code, env=tool_env(cmd), stdout=log, stderr=subprocess.STDOUT)
        try:
            while time.time() - t0 < a.seconds and p.poll() is None and why is None:
                time.sleep(1.0)
                n += 1
                own, reading = tree_pids(p.pid) | {os.getpid()}, gpu_memory()
                card = card_adapter(reading[0])
                for (adapter, pid), mb in reading[1].items():
                    if adapter == card and pid in own:
                        held[pid] = max(held.get(pid, 0.0), mb)
                others = max(others, others_memory_mb(reading, own))
                if n % 20 == 0:
                    why = yields.step_aside(own)          # two samples in a row, as the runners ask
        finally:
            ended = p.poll()
            kill_tree(p)
    servers = sorted((round(mb) for mb in held.values() if mb >= SMALL_MB), reverse=True)
    resets = display_resets_since(t0)
    result = {"code": str(a.code), "seconds": round(time.time() - t0), "servers_mb": servers, "together_mb": sum(servers),
              "others_mb": round(others), "served": last_counters(a.out / "games"), "ended_by_itself": ended,
              "stepped_aside": why, "display_resets": resets}
    (a.out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    shutil.rmtree(a.out / "games", ignore_errors=True)
    print(json.dumps(result))
    return 0 if ended is None and why is None and not resets and len(servers) == 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
