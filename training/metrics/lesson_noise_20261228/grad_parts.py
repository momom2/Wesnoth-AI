"""Of a game-side's policy gradient: how much comes from each decision taken alone (the memory it read held fixed), and
how much through the memory from later decisions. The small network of round 1024 on games it played (round 1025), on
the processor. One line a decision, one a game-side."""
import json
import sys
import time
from pathlib import Path
import psutil
psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
R = "C:/Users/momom2/Desktop/perso/projects/wesnoth_ai"
sys.path.insert(0, R)
sys.path.insert(0, R + "/tools")
import torch  # noqa: E402
torch.set_num_threads(int(sys.argv[3]))
from tools.pg_game_pass import GamePass, GamePassConfig, game_records  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.param_groups import group_of  # noqa: E402
from wesnoth_ai.pg_loss import action_log_probs  # noqa: E402
from tools.pg_pass import stage_step  # noqa: E402

RUN = Path("C:/Users/momom2/wesnoth_runs/simple_loop")
START, COUNT, OUT = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[4])
recs = game_records([RUN / "round_1025/games_self"])
names = sorted(recs)[START:START + COUNT]
p = GamePass(RUN / "round_1024/pi.pt", {n: recs[n] for n in names}, torch.device("cpu"),
             GamePassConfig(streams=1, group_decisions=1, lam=0.99, recompute=False))
params = [(n, q) for n, q in p.named if not n.startswith(("model.value", "value"))]
names_p, tensors = [n for n, _ in params], [q for _, q in params]
groups = [group_of(n) for n in names_p]
dot = lambda a, b: sum(float((x.double() * y.double()).sum()) for x, y in zip(a, b) if x is not None and y is not None)
sq = lambda a: dot(a, a)
out = open(OUT, "a", encoding="utf-8")
slots, d = p.config.slots, p.model.d_model


def forward(row, mem):
    staged = p.encoder.stage_raws([row.raw], device=p.device)
    batch = stage_step([row], staged, p.model, p.device)
    o = p.model.forward_embedded(p.encoder.embed_staged(staged), memory=MemoryBatch(padded=mem, counts=[slots]), packed=p.config.packed)
    return action_log_probs(o, batch), o.memory_padded


sides = sorted(p.sides, key=lambda g: (g.file, g.side))
for g in sides:
    t0 = time.time()
    rows = p.loader.side(g.file, g.side)
    w = p._weights(g, rows)
    reads, mem = [], p.model.initial_memory(slots).detach().reshape(1, slots, d)
    with torch.no_grad():
        for r in rows:
            reads.append(mem)
            _, wrote = forward(r, mem)
            if not r.shadow:
                mem = wrote.detach()
    owed = torch.zeros(1, slots, d)
    local, chain = [None] * len(tensors), [None] * len(tensors)
    add = lambda acc, g_: [x if y is None else (y.clone() if x is None else x.add_(y)) for x, y in zip(acc, g_)]
    lines = []
    for t in reversed(range(len(rows))):
        held = reads[t].clone().requires_grad_()
        lp, wrote = forward(rows[t], held)
        a = torch.autograd.grad((w[t] * lp).sum(), tensors + [held], retain_graph=True, allow_unused=True)
        e = a[-1]
        nl = sq(a[:-1])
        local = add(local, a[:-1])
        ow = float((owed.double() ** 2).sum())
        nc = 0.0
        through = torch.zeros_like(held)
        if ow > 0 and not rows[t].shadow:
            c = torch.autograd.grad(wrote, tensors + [held], grad_outputs=owed, allow_unused=True)
            nc = sq(c[:-1])
            chain = add(chain, c[:-1])
            through = c[-1]
        elif rows[t].shadow:
            through = owed
        lines.append({"g": g.file[-9:], "side": g.side, "t": t, "w": w[t], "logp": float(lp), "tokens": int(rows[t].raw.num_tokens) if hasattr(rows[t].raw, "num_tokens") else None,
                      "local2": nl, "chain2": nc, "e2": float((e.double() ** 2).sum()), "owed2": ow, "through2": float((through.double() ** 2).sum())})
        owed = (e + through).detach()
    by = {}
    for gr, x, y in zip(groups, local, chain):
        L = 0.0 if x is None else float((x.double() ** 2).sum())
        C = 0.0 if y is None else float((y.double() ** 2).sum())
        X = 0.0 if x is None or y is None else float((x.double() * y.double()).sum())
        b = by.setdefault(gr, [0.0, 0.0, 0.0])
        b[0] += L
        b[1] += C
        b[2] += X
    for ln in lines:
        out.write(json.dumps(ln) + "\n")
    s = {"side_total": g.file[-9:], "side": g.side, "n": len(rows), "local2": sq([x for x in local if x is not None]), "chain2": sq([x for x in chain if x is not None]),
         "cross": dot(local, chain), "sum_local2": sum(x["local2"] for x in lines), "sum_chain2": sum(x["chain2"] for x in lines), "by": by, "s": time.time() - t0}
    out.write(json.dumps(s) + "\n")
    out.flush()
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in s.items() if k != "by"}, {k: [round(x, 5) for x in v] for k, v in by.items()}, flush=True)
p.loader.close()
