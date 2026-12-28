"""Small networks read on the teaching's held-out games: the KL from the players, the win estimate's squared error against the
result, and each one's exact KL from round 1040's network. One line a game-side.
    python read_small.py OUT THREADS NET [NET ...]   (NET: a checkpoint path)"""
import json
import os
import sys
import time
from pathlib import Path
import psutil
psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
R = "C:/Users/momom2/Desktop/perso/projects/wesnoth_ai"
os.environ["K1_REPO"], os.environ["K1_RUNS"] = R, "C:/Users/momom2/wesnoth_runs"
sys.path[:0] = [R, R + "/tools", R + "/training/metrics/players_kl_20261219"]
import torch  # noqa: E402
OUT, THREADS, NETS = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
torch.set_num_threads(THREADS)
import k1_pair as K  # noqa: E402
import k1_read as KR  # noqa: E402
from tools.pg_game_pass import GamePassConfig  # noqa: E402
from tools.pg_pass import network_of, stage_step  # noqa: E402
from tools.pg_teach import TeachPass  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
cpu = torch.device("cpu")
config = json.loads(Path("C:/Users/momom2/wesnoth_runs/large_network/teaching/config.json").read_text(encoding="utf-8"))
load = lambda path: network_of(torch.load(path, map_location="cpu", weights_only=True), cpu)
nets = [load(n) for n in NETS]
assert len({n[0].unit_row_version for n in nets}) == 1, [n[0].unit_row_version for n in nets]
records, players, games = KR.probe_games(config)
p = TeachPass(nets[0], {g: records[g] for g in games}, {g: players[g] for g in games}, cpu,
              GamePassConfig(streams=1, group_decisions=1, slots=int(config["slots"]), verify=True, recompute=False), "probe")
slots = int(config["slots"])
out = open(OUT, "a", encoding="utf-8")
sums, n = [[0.0] * 3 for _ in nets], 0
t0 = time.time()
with torch.no_grad():
    for g in sorted(p.sides, key=lambda x: (x.side, x.file)):
        rows = p.loader.side(g.file, g.side)
        mem = [m.initial_memory(slots).reshape(1, slots, -1) for _, m in nets]
        side = [[0.0] * 3 for _ in nets]
        for r in rows:
            first = None
            for i, (enc, model) in enumerate(nets):
                staged = enc.stage_raws([r.raw], device=cpu)
                batch = stage_step([r], staged, model, cpu)
                o = model.forward_embedded(enc.embed_staged(staged), memory=MemoryBatch(padded=mem[i], counts=[slots])).float32()
                L = K.laws_of(o, batch.views, batch.rows)
                first = first or L
                side[i][0] += r.logp - float(K.logged_logp(L, batch)[0])
                side[i][1] += (float(o.value[0, 0]) - p.z[g]) ** 2
                side[i][2] += float(K.chain(first, L)[0])
                if not r.shadow:
                    mem[i] = o.memory_padded
        n += len(rows)
        for a, b in zip(sums, side):
            for j in range(3):
                a[j] += b[j]
        out.write(json.dumps({"g": g.file, "side": g.side, "n": len(rows), "nets": NETS, "sums": side}) + "\n")
        out.flush()
        print(f"{g.file[-9:]} {g.side} n {len(rows)} ({n} so far, {time.time() - t0:.0f} s): " + "; ".join(
            f"KL from players {b[0]/len(rows):.4f} (all {a[0]/n:.4f}), value^2 {b[1]/len(rows):.3f} (all {a[1]/n:.4f}), KL from the first {b[2]/len(rows):.4f} (all {a[2]/n:.4f})"
            for a, b in zip(sums, side)), flush=True)
p.loader.close()
