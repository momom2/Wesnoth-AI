"""serve_memory.py: what the servers of the larger network's own games hold of the card. README.md beside this file
registers the reading.

    <.venv python> serve_memory.py <network A> <network B> <out, new> [--code CHECKOUT] [--seconds 300]
                                   [--in-flight 64] [--forward-cap 8] [--turns NEAR]

Plays a round's games against a past self (scripts/simple_loop_play.py's own command, 64 in flight, the forward capped
as in the legs' matches) between two networks, reads the card's memory every second, and ends the games after
--seconds: none is kept. The card must be free: it runs at a stop of the run (scripts/move_pin.py's program after
`--`). <out>/result.json: per process the most it held, all of them every five seconds, the other programs' most, and
what each server had served. The same network twice is served by one server, as in a round's games against itself.
--turns: both networks are first made to read a side's turn as one sequence (wesnoth_ai/turn_form.py), the hexes
within NEAR of a changed unit again (../large_turns_20261228).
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
from training.metrics.large_network_20261204.chain_20261207 import MATCH_MB, ROCM  # noqa: E402

IN_FLIGHT, FORWARD_CAP = 64, 8    # the chain's own games and the most positions of a forward when this was registered
WORKER_GAMES = 8                  # the loop's default
SEED_BASE = 90_000_000            # under the loop's seeds (100,000,000 on), over the earlier rounds'
SMALL_MB = 200                    # a process that holds less than this serves nothing


def last_counters(games: Path) -> Dict[str, dict]:
    """Each server's running totals as its timeline last wrote them (every 30 s)."""
    out = {}
    for p in sorted(games.glob(".inference_server_*.timeline.jsonl")):
        lines = p.read_text(encoding="utf-8").splitlines()
        if lines:
            out[p.name.split(".")[1]] = json.loads(lines[-1])
    return out


def watched(cmd: List[str], code: Path, log: Path, seconds: float, yields: GpuYield) -> Dict:
    """`cmd` run by the ROCm python in the checkout `code`, its words in `log`, for `seconds` at most, the card read
    every second: the most each of its processes held, the other programs' most, its exit status (None: ended here),
    why it gave the card up, if it did, and the display resets."""
    held: Dict[int, float] = {}
    course = []
    others, t0, n, why = 0.0, time.time(), 0, None
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.Popen([ROCM, "-u", *cmd], cwd=code, env=tool_env(cmd), stdout=f, stderr=subprocess.STDOUT)
        try:
            while time.time() - t0 < seconds and p.poll() is None and why is None:
                time.sleep(1.0)
                n += 1
                own, reading = tree_pids(p.pid) | {os.getpid()}, gpu_memory()
                card = card_adapter(reading[0])
                now = {pid: mb for (adapter, pid), mb in reading[1].items() if adapter == card and pid in own}
                held.update({pid: max(held.get(pid, 0.0), mb) for pid, mb in now.items()})
                if n % 5 == 0:
                    course.append([round(time.time() - t0), *(round(mb) for mb in now.values() if mb >= SMALL_MB)])
                others = max(others, others_memory_mb(reading, own))
                if n % 20 == 0:
                    why = yields.step_aside(own)          # two samples in a row, as the runners ask
        finally:
            ended = p.poll()
            kill_tree(p)
    took = time.time() - t0
    return {"code": str(code), "seconds": round(took), "held_mb": sorted((round(mb) for mb in held.values() if mb >= SMALL_MB),
                                                                       reverse=True),
            "others_mb": round(others), "ended_by_itself": ended, "stepped_aside": why,
            "display_resets": display_resets_since(t0), "every_5_s": course}


def reading_turns(source: Path, to: Path, near: int) -> Path:
    import torch
    from wesnoth_ai.turn_form import turn_form_of
    torch.save(turn_form_of(torch.load(source, map_location="cpu", weights_only=True), near), to)
    return to


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--code", type=Path, default=REPO, help="the checkout whose games run (default: this file's)")
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--in-flight", type=int, default=IN_FLIGHT, help="games at once")
    ap.add_argument("--forward-cap", type=int, default=FORWARD_CAP, help="0: the games in flight")
    ap.add_argument("--turns", type=int, default=0, metavar="NEAR")
    a = ap.parse_args(argv)
    require_visible_gpu()
    yields = GpuYield(threshold=25.0, memory_mb=MATCH_MB)
    why = yields.busy_now({os.getpid()})
    if why:
        print(f"not started, the card is the user's ({why})")
        return 2
    a.out.mkdir(parents=True)
    of = {network: network for network in (a.a, a.b)}
    if a.turns:
        of = {network: reading_turns(network, a.out / f"network_{i}.pt", a.turns) for i, network in enumerate(of)}
    # More games than are in flight, so that others take the place of those that end while the card is read.
    cmd = play_argv("a", of[a.a], "b", of[a.b], a.out / "games", 8 * a.in_flight, SEED_BASE, a.in_flight, WORKER_GAMES,
                    GAME_TIMEOUT_MIN, a.forward_cap)
    result = watched(cmd, a.code, a.out / "games.log", a.seconds, yields)
    servers = result["held_mb"]
    result.update(together_mb=sum(servers), served=last_counters(a.out / "games"))
    (a.out / "result.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
    for log in (a.out / "games").glob(".inference_server_*.log"):       # whether the weights left the card
        shutil.copy(log, a.out / log.name.lstrip("."))
    shutil.rmtree(a.out / "games", ignore_errors=True)
    for network in set(of.values()) - set(of):
        network.unlink()
    print(json.dumps({k: v for k, v in result.items() if k != "every_5_s"}))
    well = result["ended_by_itself"] is None and not result["stepped_aside"] and not result["display_resets"]
    return 0 if well and len(servers) == len(of) else 1


if __name__ == "__main__":
    raise SystemExit(main())
