"""The copying's gradient in the logits' space, a decision: against the one move played (as the run teaches), and against
the whole law of the small network of round 1040. The student: the 0.998 average at a step. Held-out games (the probe's).
hard2 = E over a move drawn from the teacher's law of |d(-log q(a))/d logits|^2; soft2 = |d KL(p||q)/d logits|^2."""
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
import numpy as np  # noqa: E402
import torch  # noqa: E402
STEP, SIDES, THREADS, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
torch.set_num_threads(THREADS)
import k1_pair as K  # noqa: E402
import k1_read as KR  # noqa: E402
from tools.pg_game_pass import GamePassConfig  # noqa: E402
from tools.pg_pass import network_of, stage_step  # noqa: E402
from tools.pg_teach import TeachPass  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.server_priors import _SLOT_RECRUIT, _SLOT_UNIT, KIND_ATTACK, KIND_MOVE  # noqa: E402

T = Path("C:/Users/momom2/wesnoth_runs/large_network/teaching")
config = json.loads((T / "config.json").read_text(encoding="utf-8"))
load = lambda path: network_of(torch.load(path, map_location="cpu", weights_only=True), torch.device("cpu"))
student = load(T / f"ema/step_{int(STEP):06d}/pi_ema_0.998.pt")
teacher = load("C:/Users/momom2/wesnoth_runs/simple_loop/round_1040/pi.pt")
records, players, games = KR.probe_games(config)
p = TeachPass(student, {g: records[g] for g in games}, {g: players[g] for g in games}, torch.device("cpu"),
              GamePassConfig(streams=1, group_decisions=1, slots=int(config["slots"]), verify=True, recompute=False), "probe")
slots = int(config["slots"])


def forward(net, row, mem, bf16):
    enc, model = net
    staged = enc.stage_raws([row.raw], device=torch.device("cpu"))
    batch = stage_step([row], staged, model, torch.device("cpu"))
    with torch.autocast("cpu", torch.bfloat16, enabled=bf16):
        o = model.forward_embedded(enc.embed_staged(staged), memory=MemoryBatch(padded=mem, counts=[slots]))
    return o.float32(), batch


P = lambda part, ok: torch.where(ok, part.exp(), torch.zeros_like(part)).double()


def sizes(a, b):
    """(hard2, soft2, KL, hard2 by factor, soft2 by factor) of teacher laws a and student laws b."""
    h, s = {}, {}
    pa, qa = P(a["actor"], a["actor_ok"])[0], P(b["actor"], b["actor_ok"])[0]
    one = lambda p_, q_: 1 - 2 * (p_ * q_).sum(-1) + (q_ * q_).sum(-1)       # E_{x~p} |e_x - q|^2
    two = lambda p_, q_: ((p_ - q_) ** 2).sum(-1)
    h["actor"], s["actor"] = float(one(pa, qa)), float(two(pa, qa))
    slot = a["slot"][0]
    unit, rec = slot == _SLOT_UNIT, slot == _SLOT_RECRUIT
    pt, qt = P(a["type"], a["type_ok"])[0], P(b["type"], b["type_ok"])[0]
    h["type"] = float((pa * unit * one(pt, qt)).sum())
    s["type"] = float((pa ** 2 * unit * two(pt, qt)).sum())
    for name, w in (("attack", pa * unit * pt[:, KIND_ATTACK]), ("move", pa * unit * pt[:, KIND_MOVE]), ("recruit", pa * rec)):
        x, y = P(a[name], a[name + "_ok"])[0], P(b[name], b[name + "_ok"])[0]
        h[name] = float((w * one(x, y)).sum())
        s[name] = float((w ** 2 * two(x, y)).sum())
    return sum(h.values()), sum(s.values()), float(K.chain(a, b)[0]), h, s


out = open(OUT, "a", encoding="utf-8")
done = 0
for g in sorted(p.sides, key=lambda x: (x.side, x.file))[:SIDES]:
    rows, t0 = p.loader.side(g.file, g.side), time.time()
    ms = student[1].initial_memory(slots).detach().reshape(1, slots, -1)
    mt = teacher[1].initial_memory(slots).detach().reshape(1, slots, -1)
    acc = []
    with torch.no_grad():
        for r in rows:
            os_, batch = forward(student, r, ms, True)
            ot, bt = forward(teacher, r, mt, False)
            a, b = K.laws_of(ot, bt.views, bt.rows), K.laws_of(os_, batch.views, batch.rows)
            hard, soft, kl, h, s = sizes(a, b)
            lp = float(K.logged_logp(b, batch)[0])
            lt = float(K.logged_logp(a, bt)[0])
            acc.append((hard, soft, kl, lp, lt, r.logp, float(os_.value[0, 0]), float(ot.value[0, 0]), p.z[g], r.action[1]))
            if not r.shadow:
                ms, mt = os_.memory_padded.float(), ot.memory_padded
    x = np.array(acc)
    out.write(json.dumps({"g": g.file, "side": g.side, "rows": [[round(float(v), 6) for v in q] for q in acc]}) + "\n")
    out.flush()
    done += 1
    print(f"{g.file[-9:]} {g.side} n {len(x)}: hard2 {x[:,0].mean():.4f} soft2 {x[:,1].mean():.4f} ratio {x[:,0].mean()/x[:,1].mean():.2f}; exact KL {x[:,2].mean():.3f}; "
          f"-logq(a) {-x[:,3].mean():.3f} against the player's {-x[:,5].mean():.3f} and the teacher's {-x[:,4].mean():.3f}; value^2 student-z {((x[:,6]-x[:,8])**2).mean():.3f} teacher-z {((x[:,7]-x[:,8])**2).mean():.3f} student-teacher {((x[:,6]-x[:,7])**2).mean():.3f}; {time.time()-t0:.0f} s", flush=True)
p.loader.close()
