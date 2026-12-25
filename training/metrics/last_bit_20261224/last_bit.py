"""How far does the last bit of one weight carry into a step's losses, under float16?

One step's group of game-sides is read forward on the CPU by weights kept on disk, as the pass reads it on the card:
the float16 autocast, the packed trunk on its float16 copy of the weights (WesnothModel.autocast_with_copy). Only
encoder.end_turn_token moves, the one parameter whose gradient the card does not repeat. It enters the trunk in one
place, a float32 sum with the END_TURN row of token_kind_embed (wesnoth_ai/model.py, `_forward_embedded_packed`).

  single  Every EVERY-th time step is read again with the unmoved chain's memory: unmoved (`base`: does the reading
          repeat?), with every element of the token moved by one float32 spacing, up or down at random (`all`), and
          with K of its elements moved so (`k`, DRAWS times). For each reading: how many elements of that sum changed,
          and in how many decisions did anything change?
  chains  The whole group, each game-side carrying its own memory, once unmoved and then CHAINS times with exactly one
          element of that sum moved by one spacing: how far apart are the step's losses, after how many decisions does
          a game-side first change, and by how much does a decision change from there on?
  faults  The unmoved token, and FAULTS times a fault put in by hand in each game-side: at one time step it reads its
          memory as it was a time step earlier, the whole of it or one slot in turn, as when a buffer is read before
          the card's copy into it has landed. How far apart are the losses then? `chains` comes first.

    WESNOTH_ROOT=<checkout of the run's code> python last_bit.py {single,chains,faults} --group GROUP.json --net PI.PT
        --out DIR

GROUP.json is group_inputs.py's. Idle priority; the results are written as they come, and `chains` and `faults` go on
from the files they find in DIR.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("part", choices=("single", "chains", "faults"))
ap.add_argument("--group", type=Path, required=True)
ap.add_argument("--net", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--threads", type=int, default=3)
ap.add_argument("--time-steps", type=int, default=0, help="read this many time steps at most (0: all)")
ap.add_argument("--every", type=int, default=8)
ap.add_argument("--k", type=int, default=64)
ap.add_argument("--draws", type=int, default=4)
ap.add_argument("--chains", type=int, default=3)
ap.add_argument("--faults", type=int, default=2)
a = ap.parse_args()
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(a.threads)
ROOT = Path(os.environ.get("WESNOTH_ROOT", Path(__file__).resolve().parents[3]))
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import psutil  # noqa: E402  the threads' numbers come first

psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
import torch  # noqa: E402

torch.set_num_threads(a.threads)
from tools.pg_pass import network_of, stage_step  # noqa: E402
from tools.pg_positions import positions_of, read_record  # noqa: E402
from tools.pg_schedule import PGMemoryRouter  # noqa: E402
from wesnoth_ai.model import TokenKind  # noqa: E402
from wesnoth_ai.pg_loss import action_log_probs, value_cross_entropy  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide, Step  # noqa: E402

DEV, SEED = torch.device("cpu"), 20261224
spec = json.loads(a.group.read_text(encoding="utf-8"))
checkpoint = torch.load(a.net, map_location="cpu", weights_only=True)
encoder, model = network_of(checkpoint, DEV)
at_step = checkpoint.get("teaching", {}).get("step")
del checkpoint
for p in [*encoder.parameters(), *model.parameters()]:
    p.requires_grad_(False)
group, rows, zs = [], [], []
for game, side, _, path, z in spec["sides"]:
    v = spec["vocab"]
    rows.append(positions_of(read_record(Path(path)), v["types"], v["factions"], game=game,
                             unit_row_version=v["row"]).sides[side])
    group.append(GameSide(game, side))
    zs.append(float(z))
T = max(len(r) for r in rows)
T = min(T, a.time_steps) if a.time_steps else T
token, kind = encoder.end_turn_token, model.token_kind_embed.weight[int(TokenKind.END_TURN)].clone()
kept = token.clone()
a.out.mkdir(parents=True, exist_ok=True)


def say(text):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + text
    print(line, flush=True)
    with open(a.out / f"{a.part}.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def append(name, row):
    with open(a.out / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def sum_changed(w):
    """How many elements of the trunk's input change when the token is `w` in place of the kept one."""
    return int(((w.reshape(-1) + kind) != (kept.reshape(-1) + kind)).sum())


def nudged(w, k, gen):
    """`w` with `k` of its elements moved by one float32 spacing, up or down at random."""
    flat = w.reshape(-1).clone()
    n = flat.numel()
    at = torch.randperm(n, generator=gen)[:k] if k < n else torch.arange(n)
    up = torch.randint(0, 2, (len(at),), generator=gen).bool()
    x = flat[at]
    inf = torch.full_like(x, float("inf"))
    flat[at] = torch.where(up, torch.nextafter(x, inf), torch.nextafter(x, -inf))
    return flat.view_as(w)


def one_of_the_sum(w, gen):
    """`w` with one element moved as far as moves its sum with the kind row by one spacing: (it, the element)."""
    while True:
        e, up = int(torch.randint(0, w.numel(), (1,), generator=gen)), bool(torch.randint(0, 2, (1,), generator=gen))
        x = w.reshape(-1)[e] + kind[e]
        wanted = torch.nextafter(x, torch.tensor(float("inf") if up else float("-inf")))
        flat = w.reshape(-1).clone()
        flat[e] = wanted - kind[e]
        if float(flat[e] + kind[e]) == float(wanted) and sum_changed(flat) == 1:
            return flat.view_as(w), e


def read(t, live, mems):
    """The decisions of the live game-sides at time step `t`: log probabilities, value logits, the cross-entropy of
    the result, the new memories."""
    pos = [rows[i][t] for i in live]
    staged = encoder.stage_raws([q.raw for q in pos], device=DEV)
    batch = stage_step(pos, staged, model, DEV)
    sink = []
    with torch.no_grad(), model.autocast_with_copy("cpu", torch.float16, True):
        streams = encoder.embed_staged(staged)
        with model.keeping_head_inputs(sink):
            out = model.forward_embedded(streams, memory=mems, packed=True)
        logits = model.value_logits_detached(sink[-1])
    lp = action_log_probs(out.float32(), batch).double()
    ce = value_cross_entropy(logits.float(), torch.tensor([zs[i] for i in live])).double()
    return lp, logits.float(), ce, out.memory_padded, pos


def steps_at(t):
    live = [i for i, r in enumerate(rows) if t < len(r)]
    return live, [Step(slot=i, game_side=group[i], offset=t, k=64, starts=t == 0) for i in live]


def single():
    gen = torch.Generator().manual_seed(SEED)
    router, tally = PGMemoryRouter(model, DEV, {}), {}
    for t in range(T):
        live, steps = steps_at(t)
        mems = router.batch(steps)
        lp, logits, ce, mem, pos = read(t, live, mems)
        if t % a.every == 0:
            for name, k in [("base", 0), ("all", kept.numel())] + [("k", a.k)] * a.draws:
                if k:
                    token.copy_(nudged(kept, k, gen))
                changed = sum_changed(token)
                lp2, logits2, ce2, mem2, _ = read(t, live, mems)
                token.copy_(kept)
                for j, i in enumerate(live):
                    d = [float((lp2[j] - lp[j]).abs()), float((logits2[j] - logits[j]).abs().max()),
                         float((mem2[j].float() - mem[j].float()).abs().max())]
                    c = tally.setdefault(name, [0, 0])
                    c[0] += any(d)
                    c[1] += 1
                    append("single.jsonl", {"t": t, "side": i, "what": name, "k": k, "sum_changed": changed,
                                            "d_log_p": d[0], "d_value": d[1], "d_memory": d[2]})
            say(f"time step {t}: decisions changed: " + "; ".join(f"{n} {c} of {m}" for n, (c, m) in tally.items()))
        router.wrote(steps, mem, [p.shadow for p in pos])


def chain(name, faults=None):
    """The group once through: {time step: [[game-side, log probability, the value head's cross-entropy], ...]}.
    `faults`: {game-side: (time step, slot or None)}: there it reads that slot of its memory, or the whole of it, as it
    read it a time step before."""
    router, out, begun, before = PGMemoryRouter(model, DEV, {}), {}, time.time(), {}
    for t in range(T):
        live, steps = steps_at(t)
        for i in live:
            if faults and faults[i][0] == t:
                (state, row), k = router._latest[i]
                stale = (state if row is None else state[row, :k]).clone()
                old, slot = before[i], faults[i][1]
                at = slice(None) if slot is None else slice(slot, slot + 1)
                assert not torch.equal(stale[at], old[at])
                stale[at] = old[at]
                router._latest[i] = ((stale, None), k)
        mems = router.batch(steps)
        before = {i: mems.padded[j, :mems.counts[j]].clone() for j, i in enumerate(live)}
        lp, _, ce, mem, pos = read(t, live, mems)
        out[t] = [[i, float(lp[j]), float(ce[j])] for j, i in enumerate(live)]
        router.wrote(steps, mem, [p.shadow for p in pos])
        if t % 32 == 31:
            say(f"{name}: {t + 1} of {T} time steps in {time.time() - begun:.0f} s")
    return out


def chains():
    whole = a.out / "chain_0.json"                       # the unmoved one
    if not whole.is_file():
        whole.write_text(json.dumps(chain("the unmoved chain")), encoding="utf-8")
    base = {(int(t), i): (lp, ce) for t, r in json.loads(whole.read_text(encoding="utf-8")).items() for i, lp, ce in r}
    n = len(base)
    policy, value = -sum(lp for lp, _ in base.values()) / n, sum(ce for _, ce in base.values()) / n
    say(f"{n} decisions: policy_ce {policy:.4f}, value_ce {value:.4f}")
    gen = torch.Generator().manual_seed(SEED)
    for c in range(1, a.chains + 1):
        moved, e = one_of_the_sum(kept, gen)              # drawn also for a chain already read, so the draws stay
        file = a.out / f"chain_{c}.json"
        if not file.is_file():
            token.copy_(moved)
            file.write_text(json.dumps(chain(f"chain {c}")), encoding="utf-8")
            token.copy_(kept)
        d = {(int(t), i): (lp - base[int(t), i][0], ce - base[int(t), i][1])
             for t, r in json.loads(file.read_text(encoding="utf-8")).items() for i, lp, ce in r}
        assert set(d) == set(base)
        first = {}
        for (t, i), x in sorted(d.items()):
            if any(x):
                first.setdefault(i, t)
        after = [x for (t, i), x in d.items() if t >= first.get(i, T)]
        row = {"chain": c, "element": e, "decisions": n, "changed": sum(any(x) for x in d.values()),
               "first_change_by_side": {str(i): t for i, t in sorted(first.items())},
               "policy_nats": -sum(x for x, _ in d.values()), "value_nats": sum(x for _, x in d.values()),
               "policy_ce_apart": abs(sum(x for x, _ in d.values())) / n / policy,
               "value_ce_apart": abs(sum(x for _, x in d.values())) / n / value,
               "largest_log_p": max(abs(x) for x, _ in d.values()),
               # a decision's difference from its game-side's first change on, by root mean square
               "rms_log_p": (sum(x * x for x, _ in after) / max(len(after), 1)) ** 0.5,
               "rms_value": (sum(x * x for _, x in after) / max(len(after), 1)) ** 0.5}
        say(json.dumps(row))


def faults():
    base = {(int(t), i): (lp, ce) for t, r in json.loads((a.out / "chain_0.json").read_text(encoding="utf-8")).items()
            for i, lp, ce in r}
    gen = torch.Generator().manual_seed(SEED + 1)
    for c in range(1, a.faults + 1):
        put = {}
        for i, r in enumerate(rows):
            t, slot = (int(torch.randint(1, min(len(r), T), (1,), generator=gen)), int(torch.randint(0, 64, (1,), generator=gen)))
            put[i] = (t, slot if (c + i) % 2 else None)
        file = a.out / f"fault_{c}.json"
        if not file.is_file():
            file.write_text(json.dumps(chain(f"fault {c}", put)), encoding="utf-8")
        d = {(int(t), i): (lp - base[int(t), i][0], ce - base[int(t), i][1])
             for t, r in json.loads(file.read_text(encoding="utf-8")).items() for i, lp, ce in r}
        for i, (at, slot) in put.items():
            x = [d[t, i] for t in range(at, min(len(rows[i]), T))]
            assert not any(any(d[t, i]) for t in range(at)), "something changed before the fault"
            say(json.dumps({"fault": c, "side": i, "at": at, "slot": "all" if slot is None else slot, "decisions_after": len(x),
                            "policy_nats": -sum(p for p, _ in x), "value_nats": sum(v for _, v in x),
                            "rms_log_p": (sum(p * p for p, _ in x) / len(x)) ** 0.5,
                            "rms_value": (sum(v * v for _, v in x) / len(x)) ** 0.5,
                            "largest_log_p": max(abs(p) for p, _ in x), "largest_value": max(abs(v) for _, v in x)}))


say(f"{a.part}: {sum(len(r) for r in rows)} decisions, {T} time steps, weights of step {at_step}, code of {ROOT.name}, "
    f"{a.threads} threads, priority {psutil.Process().nice()}")
{"single": single, "chains": chains, "faults": faults}[a.part]()
say("done")
