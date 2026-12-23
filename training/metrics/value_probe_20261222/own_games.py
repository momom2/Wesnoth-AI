"""A network's estimate on the larger network's own games (pause A, the network of step 4,000 playing itself on the
card): every decision of both sides run forward through the network of --net on the CPU, beside the estimate the
larger network logged while it played and the game's result. No training, no card. The small network of round 1024
gives the reference (own_small_1024), a later copy of the larger one its rows on the same positions (own_large_6000).

    python own_games.py --net <pi.pt> --out <dir> [--until ISO]
"""

import argparse
import ctypes
import datetime
import glob
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from value_probe import KEYS, GamePassConfig, TeachPass, forward, network_of

GAMES = "C:/Users/momom2/wesnoth_runs/pause_a_20261218/b_play/games_self/*.game.jsonl.gz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--until", default="")
    ap.add_argument("--sides", type=int, default=0)
    ap.add_argument("--stop-at", type=int, default=0)
    a = ap.parse_args()
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    torch.set_num_threads(4)
    say = lambda *x: print(datetime.datetime.now().strftime("%H:%M:%S"), *x, flush=True)
    import json

    from tools.pg_positions import result_path

    files = {Path(f).name.split(".")[0]: Path(f) for f in sorted(glob.glob(GAMES))}
    players = {}
    for g, f in files.items():
        r = json.loads(result_path(f).read_text(encoding="utf-8"))
        assert r["checkpoint_sha256_a"] == r["checkpoint_sha256_b"], g
        players[g] = r["checkpoint_sha256_a"]
    ck = torch.load(a.net, map_location="cpu", weights_only=True)
    encoder, model = network_of(ck, torch.device("cpu"))
    del ck
    for q in list(model.parameters()) + list(encoder.parameters()):
        q.requires_grad_(False)
    cfg = GamePassConfig(streams=8, group_decisions=10**9, slots=64, workers=0, packed=True, recompute=False, verify=False)
    p = TeachPass((encoder, model), files, players, torch.device("cpu"), cfg, "own")
    say(len(files), "games,", len(p.sides), "game-sides,", sum(p.lengths.values()), "decisions,", len(p.groups), "groups")
    a.out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for k, group in enumerate(p.groups):
            f = a.out / f"group_{k:03d}.npz"
            if f.is_file():
                continue
            if a.until and datetime.datetime.now() >= datetime.datetime.strptime(a.until, "%Y-%m-%dT%H:%M"):
                say("the time is up")
                break
            t0 = time.perf_counter()
            rows = [p.loader.side(g.file, g.side) for g in group]
            got, n = forward(p, group, rows, True, stop_at=a.stop_at or None)
            X = {key: np.stack([m[0][c] for i in got for m in got[i]]) for c, key in enumerate(KEYS)}
            meta = np.array([m[1] for i in got for m in got[i]], np.float64)
            side = np.concatenate([np.full(len(got[i]), i) for i in got])
            if a.stop_at:
                say("test", n, "decisions", round(time.perf_counter() - t0, 1), "s", meta[:3, :3])
                return
            tmp = a.out / f"tmp_{k:03d}.npz"
            np.savez(tmp, meta=meta, side=side, names=np.array([f"{g.file}|{g.side}" for g in group]), **X)
            os.replace(tmp, f)
            p.loader.keep_only(())
            say(
                f"group {k + 1} of {len(p.groups)}: {n} decisions, {time.perf_counter() - t0:.0f} s; error of the reading"
                f" network's estimate {((meta[:, 0] - meta[:, 2]) ** 2).mean():.3f}, of the logged one"
                f" {((meta[:, 1] - meta[:, 2]) ** 2).mean():.3f}"
            )
    say("done")


main()
