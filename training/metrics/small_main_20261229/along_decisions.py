"""Where a lesson goes wrong along a direction, decision by decision.

    python along_decisions.py make CACHE.npz OUT ROUND [ROUND ...]                         (processor)
    python along_decisions.py walk OUT ROUND [ROUND ...] [--games N] [--device cuda]
    python along_decisions.py read OUT ROUND [ROUND ...]                                    (processor)

`make`: for every round what the others of FIRST to LAST share (along_rounds.py), at a KL of 0.05 (move_NNNN.pt): a round's own games have no part
in the direction they are read along. `walk`: the network that played a round's games moved forward along it, and moved back, says how
likely each move made was; half the difference of the two log-probabilities over the root of the KL is l_t, how much the move's grows along the
direction (round_NNNN.npz). `read`: along a direction a lesson's slope is ELO times the mean over game-sides of sum_t w_t l_t, with
w_t = sum_k lam^k (v_{t+k+1} - v_{t+k}) over the side's own later decisions, v its estimate and at the end the result. With lam = 1 that is the result
less the estimate at the move: no error of the estimates is in it, only noise. So it says by lag, kind and game where a shorter lesson strays.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
sys.path[:0] = [str(HERE), str(TREE), str(TREE / "tools")]
from step_slopes import ELO, read, rounds_of  # noqa: E402

FIRST, LAST = 11, 21
KL = 0.05
RUN = Path("C:/Users/momom2/wesnoth_runs/small_main")
BANK = Path("C:/Users/momom2/wesnoth_runs/grad_bank_small_main")
LAGS = ((0, 1), (1, 4), (4, 10), (10, 20), (20, 40), (40, 80), (80, 100000))
KINDS = ("attack", "move", "recruit", "end")


def make(cache: Path, out: Path, numbers: list) -> None:
    from along_rounds import half_square, slope, solved
    rounds = list(rounds_of(FIRST))
    z = read(cache, rounds)
    M, scale = solved(z)
    w = 1 / z["noise"]
    number = np.array([int(n.split()[1]) if n.startswith("line") else -1 for n in z["names"]])
    on = np.flatnonzero((number >= FIRST) & (number <= LAST))
    steps = {}
    for i in on:
        kept = torch.load(rounds[i][2], map_location="cpu", weights_only=True)
        assert "span" not in kept["natural"], "a step with a long one in it"
        steps[i] = {n: d.double() / scale[i] for n, d in kept["step"].items()}
    out.mkdir(parents=True, exist_ok=True)
    for k in numbers:
        i = int(np.flatnonzero(number == k)[0])
        others = on[on != i]
        length = (KL / half_square(M, w, others)) ** 0.5
        move = {n: sum(length * w[j] * steps[j][n] for j in others).float() for n in steps[i]}
        torch.save({"step": move, "kl": KL, "net": f"pi_{k - 1:04d}.pt"}, out / f"move_{k:04d}.pt")
        print(f"round {k}: by its own gradient {slope(M, w, on, np.array([i]))[0]:.0f} ± {slope(M, w, on, np.array([i]))[1]:.0f} Elo a root nat", flush=True)


@torch.no_grad()
def logps(walk, positions: list) -> list:
    """By game-side the logged log-probability of each decision less the network's own, its memory carried through the turns."""
    from tools.turn_walk import turns_of
    from wesnoth_ai.host_copy import to_device, to_host
    sides = [turns_of(p, [0.0] * len(p)) for p in positions]
    memory = walk.model.initial_memory(walk.slots).to(walk.device)[None].expand(len(sides), -1, -1)
    owner, diffs = [], []
    for t in range(max(len(s) for s in sides)):
        for part in walk._parts(sides, [i for i, s in enumerate(sides) if t < len(s)], t):
            more = any(t + 1 < len(sides[i]) for i in part)
            staged, index, batch, _, *targets = walk._staged([sides[i][t] for i in part], [0.0] * len(part), closing=more)
            at = to_device(torch.tensor(part), walk.device, pin=False)
            done = walk._step(staged, index, batch, None, memory.index_select(0, at), *targets)
            if done.written is not None:
                memory = memory.index_copy(0, at, done.written)
            owner += [i for i in part for _ in sides[i][t].positions]
            diffs.append(done.diff)
    diff, owner = to_host(torch.cat(diffs)).numpy(), np.array(owner)
    return [diff[owner == i] for i in range(len(sides))]


def walk(out: Path, numbers: list, games: int, device: torch.device) -> None:
    from tools.pg_game_pass import game_records
    from tools.pg_pass import network_of
    from tools.pg_positions import PositionLoader, record_facts, start_processes
    from tools.turn_walk import TurnWalk
    from wesnoth_ai.host_copy import let_copies_run
    from wesnoth_ai.param_groups import named_model_parameters
    cuda = device.type == "cuda"
    if cuda and os.environ.get("PAL_DISABLE_SDMA") == "1":
        let_copies_run()
    pool = start_processes(8 if cuda else 2)
    for k in numbers:
        kept = torch.load(out / f"move_{k:04d}.pt", map_location="cpu", weights_only=True)
        encoder, model = network_of(torch.load(BANK / kept["net"], map_location="cpu", weights_only=True), device)
        if cuda:
            from wesnoth_ai.hip_trunk import trunk_kernels
            trunk_kernels(device, model.d_model, model.encoder.layers[0].linear1.out_features)
        params = {n: p for n, p in named_model_parameters(model, encoder) if n in kept["step"]}
        assert len(params) == len(kept["step"])
        ends = [{n: p.detach() + sign * kept["step"][n].reshape(p.shape).to(device) for n, p in params.items()} for sign in (1.0, -1.0)]
        walker = TurnWalk(encoder, model, device, autocast=torch.float16 if cuda else None, slots=64, recompute=False, value_loss=False)
        records = game_records([RUN / f"round_{k:04d}/games_self"])
        names = sorted(records, key=str)[:games or None]
        records = {n: records[n] for n in names}
        facts = record_facts(dict(records), pool=pool)
        loader = PositionLoader(records, dict(encoder.unit_type_to_id), dict(encoder.faction_to_id),
                                unit_row_version=encoder.unit_row_version, near=model.turn_form, pool=pool)
        groups = [names[i:i + 16] for i in range(0, len(names), 16)]
        got, t0, n = {}, time.time(), 0
        for g, group in enumerate(groups):
            loader.prefetch({x for ahead in groups[g:g + 4] for x in ahead})
            who = [(x, s) for x in group for s in (1, 2) if int(facts[x][s]["decisions"])]
            positions = [loader.side(x, s) for x, s in who]
            both = []
            for end in ends:
                with torch.no_grad():
                    for name, p in params.items():
                        p.copy_(end[name])
                model.weights_changed()
                both.append(logps(walker, positions))
            for (x, s), a, b in zip(who, *both):
                got[f"{x}|{s}"] = np.stack([a, b])
                n += len(a)
            for x in group:
                loader.release(x)
            if g % 10 == 9 or g == len(groups) - 1:
                np.savez(out / f"round_{k:04d}.part.npz", **got)
                print(f"round {k}: {min(16 * (g + 1), len(names))} games, {n} decisions, {time.time() - t0:.0f} s", flush=True)
        os.replace(out / f"round_{k:04d}.part.npz", out / f"round_{k:04d}.npz")


def weights(v: np.ndarray, z: float, lam: float) -> np.ndarray:
    change, w, last = np.diff(np.append(v, z)), np.zeros(len(v)), 0.0
    for t in range(len(v) - 1, -1, -1):
        w[t] = last = change[t] + lam * last
    return w


def show(out: Path, numbers: list) -> None:
    from tools.critic_round import decisions_of, estimates_of_both, name_of
    from tools.pg_game_pass import game_records
    from tools.pg_positions import read_record
    lams = (0.0, 0.8, 0.9, 0.95, 0.97, 0.99, 1.0)
    of = ("own", "both", "critic", "mean")
    rows, kls = [], []                                  # by game: the lessons' sums, by estimate
    for k in numbers:
        with np.load(out / f"round_{k:04d}.npz") as f:
            got = {x: f[x] for x in f.files}
        with np.load(RUN / f"round_{k:04d}/critic.npz") as f:
            critic = {x: f[x] for x in f.files}
        x = np.concatenate([a for a in got.values()], axis=1)
        s = float(np.mean([np.sqrt((y + np.exp(-y) - 1).mean()) for y in x]))
        kls.append(((x + np.exp(-x) - 1).mean(1).tolist(), s))
        for name, path in game_records([RUN / f"round_{k:04d}/games_self"]).items():
            if f"{name}|1" not in got and f"{name}|2" not in got:
                continue
            rec = read_record(path)
            ds = decisions_of(rec)
            side = np.array([d.side for d in ds])
            sign = np.where(side == 1, 1.0, -1.0)
            v = {"own": np.array([d.v for d in ds]), "both": np.asarray(estimates_of_both(ds)), "critic": critic[name_of(path)] * sign}
            v["mean"] = (v["both"] + v["critic"]) / 2
            kind = np.array([d.action[1] for d in ds])
            cut = rec.get("ended_by") == "decided"
            won = {1: 1.0, 2: -1.0}.get(rec.get("winner"), 0.0)
            row = {"round": k, "cut": cut, "passed": bool(rec.get("decided")), "sums": {}, "lags": {}, "kinds": {}, "early": {}}
            for s_ in (1, 2):
                if f"{name}|{s_}" not in got:
                    continue
                at = np.flatnonzero(side == s_)
                a, b = got[f"{name}|{s_}"]
                grow = (b - a) / (2 * s)                # logged less own: the forward network's is a
                assert len(at) == len(grow), (name, s_, len(at), len(grow))
                turn = np.concatenate([[0], np.cumsum(kind[at] == 3)[:-1]])
                for e in of:
                    ve = v[e][at]
                    end = float(v[e][-1] * sign[-1]) if cut else won
                    z = end if s_ == 1 else -end
                    for lam in lams:
                        w = weights(ve, z, lam)
                        row["sums"][e, lam] = row["sums"].get((e, lam), 0.0) + float(w @ grow)
                        if lam in (0.9, 1.0):
                            for q in range(4):
                                row["kinds"][e, lam, q] = row["kinds"].get((e, lam, q), 0.0) + float((w * grow)[kind[at] == q].sum())
                            for q, (lo, hi) in enumerate(((0, 4), (4, 8), (8, 14), (14, 999))):
                                row["early"][e, lam, q] = row["early"].get((e, lam, q), 0.0) + float((w * grow)[(turn >= lo) & (turn < hi)].sum())
                    ext, i = np.append(ve, z), np.arange(len(ve))
                    for q, (lo, hi) in enumerate(LAGS):
                        part = ext[np.minimum(i + hi, len(ve))] - ext[np.minimum(i + lo, len(ve))]
                        row["lags"][e, q] = row["lags"].get((e, q), 0.0) + float(part @ grow)
            rows.append(row)

    def slope_of(get, which=lambda r: True) -> str:
        x = ELO / 2 * np.array([get(r) for r in rows if which(r)])
        return f"{x.mean():7.1f} ± {x.std() / len(x) ** 0.5:4.1f}"

    print(f"{len(rows)} games of rounds {numbers}; KL forward and back, and the root used:", [([round(q, 4) for q in a], round(b, 4)) for a, b in kls])
    print("\nElo a root nat, by lam:\n" + "estimate " + "".join(f"{x:>15}" for x in lams))
    for e in of:
        print(f"{e:8s}", " ".join(slope_of(lambda r: r["sums"][e, lam]) for lam in lams))
    print("\nby how many of the side's own decisions later the estimate changed:\n" + "estimate " + "".join(f"{f'{a}-{b - 1}':>15}" for a, b in LAGS))
    for e in of:
        print(f"{e:8s}", " ".join(slope_of(lambda r: r["lags"][e, q]) for q in range(len(LAGS))))
    groups = {"ended as decided": lambda r: r["cut"], "played out past it": lambda r: r["passed"] and not r["cut"], "never decided": lambda r: not r["passed"]}
    print("\nby game, the mean's 0.9, both sides' 0.9 and the whole result (mean of the group's games, share of all):")
    for name, which in groups.items():
        print(f"{name:20s} {np.mean([which(r) for r in rows]):.2f}", " ".join(slope_of(lambda r: r["sums"][c], which) for c in (("mean", 0.9), ("both", 0.9), ("mean", 1.0))))
    for title, key, labels in (("kind", "kinds", KINDS), ("the side's turn", "early", ("1-4", "5-8", "9-14", "15 on"))):
        print(f"\nby {title}, the mean's 0.9, both sides' 0.9 and the whole result:")
        for q, label in enumerate(labels):
            print(f"{label:10s}", " ".join(slope_of(lambda r: r[key][e, lam, q]) for e, lam in (("mean", 0.9), ("both", 0.9), ("mean", 1.0))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("make", "walk", "read"))
    ap.add_argument("rest", nargs="+")
    ap.add_argument("--games", type=int, default=0, help="of each round (0: all)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.set_num_threads(3)
    if a.what == "make":
        make(Path(a.rest[0]), Path(a.rest[1]), [int(x) for x in a.rest[2:]])
    elif a.what == "walk":
        walk(Path(a.rest[0]), [int(x) for x in a.rest[1:]], a.games, torch.device(a.device))
    else:
        show(Path(a.rest[0]), [int(x) for x in a.rest[1:]])
    print(json.dumps({"done": a.what}), flush=True)


if __name__ == "__main__":
    main()
