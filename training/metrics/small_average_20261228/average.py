"""The plain mean of the small loop's kept networks over its level stretch (rounds 736 to 1024, one in 16),
written as a checkpoint the players load. Buffers and everything beside the weights are round 1024's.
    python average.py OUT.pt FIRST LAST
"""
import hashlib
import json
import sys
from pathlib import Path
import psutil
import torch
psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
torch.set_num_threads(2)
LOOP = Path("C:/Users/momom2/wesnoth_runs/simple_loop")
out, first, last = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rounds = [n for n in range(first, last + 1, 16) if (LOOP / f"round_{n:04d}" / "pi.pt").is_file()]
load = lambda n: torch.load(LOOP / f"round_{n:04d}" / "pi.pt", map_location="cpu", weights_only=True)
base = load(rounds[-1])
total = {s: {k: v.double().clone() if v.is_floating_point() else v for k, v in base[s].items()} for s in ("model_state", "encoder_state")}
shape = {k: base.get(k) for k in ("arch", "unit_row_version", "weapon_target", "observation_epoch", "memory_slots", "relevant_set_version")}
for n in rounds[:-1]:
    ck = load(n)
    assert {k: ck.get(k) for k in shape} == shape, (n, {k: ck.get(k) for k in shape}, shape)
    for s in total:
        assert ck[s].keys() == total[s].keys(), n
        for k, v in ck[s].items():
            if v.is_floating_point():
                total[s][k] += v.double()
            else:
                assert torch.equal(v, total[s][k]), (n, k)
moved = {}
for s in total:
    for k, v in total[s].items():
        if v.is_floating_point():
            total[s][k] = (v / len(rounds)).to(base[s][k].dtype)
            moved[k] = float((total[s][k] - base[s][k]).norm())
keep = [k for k in base if k not in ("model_state", "encoder_state", "optimizer_state", "training_meta", "sequence_resume", "pg_candidate", "pg_step")]
ck = {**{k: base[k] for k in keep}, **total, "average_of": {"run": "simple_loop", "rounds": rounds}}
torch.save(ck, out)
print(json.dumps({"rounds": rounds, "distance_from_last": sum(m * m for m in moved.values()) ** 0.5,
                  "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}))
