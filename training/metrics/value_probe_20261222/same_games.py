"""The check of value_probe.py on the run's own reading: the 15 held-out game-sides of the teaching's probe, read by
a kept copy of the network on the CPU. The run logged the same copy on the same games on the card: the value's
squared error, the KL from the players' moves and the number of decisions have to come out alike.

    python same_games.py NET STEP [--averages DECAY]
"""

import ctypes
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "C:/Users/momom2/Desktop/perso/projects/wesnoth_ai/training/metrics/value_probe_20261222")
import numpy as np  # noqa: E402  the path comes first
import torch  # noqa: E402
import value_probe as vp  # noqa: E402

TEACHING = Path("C:/Users/momom2/wesnoth_runs/large_network/teaching")


def main():
    net, step = Path(sys.argv[1]), int(sys.argv[2])
    decay = float(sys.argv[4]) if len(sys.argv) > 4 else None
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    torch.set_num_threads(4)
    kept = json.loads((TEACHING / "config.json").read_text())
    records, players = vp.round_games(vp.RUN, 609, 1027)
    assert len(records) == kept["games"], (len(records), kept["games"])
    order = sorted(records)
    random.Random(kept["seed"]).shuffle(order)
    games = order[:kept["probe_games"]]
    ck = torch.load(net, map_location="cpu", weights_only=True)
    encoder, model = vp.network_of(ck, torch.device("cpu"))
    del ck
    for q in list(model.parameters()) + list(encoder.parameters()):
        q.requires_grad_(False)
    cfg = vp.GamePassConfig(streams=kept["streams"], group_decisions=kept["group_decisions"], slots=kept["slots"],
                            workers=0, fp16=False, packed=True, recompute=False, verify=False)
    p = vp.TeachPass((encoder, model), {g: records[g] for g in games}, {g: players[g] for g in games},
                     torch.device("cpu"), cfg, "probe")
    log = "probe.jsonl" if decay is None else "probe_ema.jsonl"
    logged = [r for r in map(json.loads, open(TEACHING / log)) if r["step"] == step and r.get("decay") == decay][-1]
    print(f"{len(p.sides)} game-sides, {sum(p.lengths.values())} decisions in {len(p.groups)} groups; "
          f"the run logged {logged['game_sides']} and {logged['decisions']}", flush=True)
    rows, t0 = [], time.time()
    with torch.no_grad():
        for k, group in enumerate(p.groups):
            got, n = vp.forward(p, group, [p.loader.side(g.file, g.side) for g in group], True)
            rows += [m[1] for i in got for m in got[i]]
            p.loader.keep_only(())
            x = np.array(rows)
            print(f"  group {k + 1}: {len(x)} decisions, {time.time() - t0:.0f} s; so far error {((x[:, 0] - x[:, 2])**2).mean():.4f}, "
                  f"players' {((x[:, 1] - x[:, 2])**2).mean():.4f}, KL {(x[:, 4] - x[:, 3])[x[:, 11] == 0].mean():.4f}", flush=True)
    x = np.array(rows)
    live = x[:, 11] == 0
    print(f"here on the CPU: value error {((x[:, 0] - x[:, 2])**2).mean():.4f}, players' {((x[:, 1] - x[:, 2])**2).mean():.4f}, "
          f"KL {(x[:, 4] - x[:, 3])[live].mean():.4f} ({(~live).sum()} refused decisions left out)")
    print(f"logged by the run: value error {logged['value_se']:.4f}, players' {logged['teacher_value_se']:.4f}, "
          f"KL {logged['teacher_kl']:.4f}")
    np.savez(f"same_games_{step}{'' if decay is None else '_' + str(decay)}.npz", rows=x)


if __name__ == "__main__":
    main()
