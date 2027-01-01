"""advised.py: a network that asks a judge before it walks or recruits, against the same network alone (docs/own_view_judge_prereg_20270101.md).

    python advised.py match POLICY.pt JUDGE.pt FOLDER --games N --seed-base B [--processes 4] [--share 0.5] [--tau 0.005] [--moves 8]
    python advised.py read FOLDER

Both sides draw their moves from the network's law. Where side A has drawn a walk or a recruit, the judge reads the board that
side A expects after each of the likeliest walks of that unit, or recruits, and after the one drawn. One of them is taken, with a
chance of its share of the law times exp(share * word / tau). `share` is how much of such a word comes true. Which unit acts,
each fight and the turn's end stay the network's own. The judge sees what its side sees (tools/critic.py --own-view); --sees-all
allows one that sees the whole board, which no real player may ask.

Side A is side 1 in every other game. A game's line holds who won it and what the judge promised.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "tools")]
ELO = 1600 / np.log(10) / 2             # Elo of a unit of the mean result, which runs from -1 to 1, at an even score
SETTINGS = (("games", int, 1600), ("seed-base", int, 0), ("share", float, 0.5), ("tau", float, 0.005), ("moves", int, 8),
            ("least", float, 0.002), ("at-once", int, 48), ("most", int, 0))


class Judge:
    """What it says of the board of a decision and of those that its side expects of some orders, for that side."""

    def __init__(self, path, device, sees_all):
        import torch
        from tools.critic import Critic, CriticConfig
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if not ck.get("own_view") and not sees_all:
            raise SystemExit("this judge sees what its player does not (--sees-all)")
        self.critic, self.near = Critic(ck, device, CriticConfig()), int(ck["turn_form"])
        self.how = {"types": ck["unit_type_to_id"], "factions": ck["faction_to_id"], "unit_row_version": int(ck["unit_row_version"]),
                    "hexes_near": ck.get("hexes_near"), "own_view": bool(ck.get("own_view"))}

    def boards(self, cs, scenario, orders, salt):
        from tools.critic import known, open_view
        from tools.wesnoth_sim import WesnothSim
        sim = WesnothSim.on_core(known(cs) if self.how["own_view"] else cs.fork(), scenario)
        return [open_view(cs, **self.how), *(open_view(sim.led_to(order, f"{salt} {j}")[0], **self.how) for j, order in enumerate(orders))]

    def words(self, asked):
        """Of each (boards, what lays the map for its other end or None): the words on its boards."""
        import torch
        from tools.turn_walk import ROWS
        from wesnoth_ai.host_copy import to_host
        from wesnoth_ai.turn_form import whole_turn
        from wesnoth_ai.turn_rows import with_recruits_kept
        turns, out = [with_recruits_kept(whole_turn(boards, self.near)) for boards, _ in asked], [None] * len(asked)
        for two_ended in (False, True):
            parts, held = [], ROWS
            for i in (i for i, (_, end) in enumerate(asked) if (end is not None) == two_ended):
                n = turns[i].rows + self.critic.model.memory_slots
                if held + n > ROWS:
                    parts.append([])
                    held = 0
                parts[-1].append(i)
                held += n
            for part in parts:
                with torch.no_grad():
                    logits = self.critic.logits([turns[i] for i in part], [asked[i][1] for i in part])
                    said = to_host((torch.softmax(logits, -1) * self.critic.atoms).sum(-1).mean(0)).numpy()
                for i, words in zip(part, np.split(said, np.cumsum([turns[i].decisions for i in part])[:-1])):
                    out[i] = words
        return out


def among_its_like(law, p, rng, a):
    """(the moves that the judge may choose among: the one drawn from the law and the likeliest of its like; their shares of it)."""
    from wesnoth_ai.server_priors import KIND_MOVE, KIND_RECRUIT
    own, kind, actor = int(rng.choice(len(p), p=p)), np.asarray(law.kind).astype(int), np.asarray(law.actor).astype(int)
    if kind[own] not in (KIND_MOVE, KIND_RECRUIT):
        return np.array([own]), np.ones(1)
    like = (kind == kind[own]) & ((actor == actor[own]) | (kind == KIND_RECRUIT))
    shares = np.where(like, p, 0.0) / p[like].sum()
    best = np.argsort(-shares, kind="stable")[:a.moves]
    some = np.unique(np.append(best[shares[best] >= a.least], own))
    return some, shares[some] / shares[some].sum()


def play(a):
    import torch
    from tools.elo_eval_game import combat_salt
    from tools.eval_players import _load_policy
    from tools.inference_seam import InferenceServer
    from tools.preencode_sequences import ENCODING
    from tools.selfplay_game import _would_recruit_bounce
    from tools.serve_turns import TurnAsk, TurnStore, serve_turns
    from tools.turn_data import hold_the_mode
    from tools.wesnoth_sim import WesnothSim
    from wesnoth_ai.board_turn import board_turn
    from wesnoth_ai.host_copy import let_copies_run
    from wesnoth_ai.rules.scenario_pool import build_scenario_gamestate, random_setup
    from wesnoth_ai.server_priors import KIND_RECRUIT, compact_action, core_packed_masks
    from wesnoth_ai.turn_rows import TurnBuilder
    hold_the_mode(a)
    if a.copies_in_queue:
        let_copies_run()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    policy = _load_policy(a.policy, device, label="advised", infer_bf16=cuda, infer_compile=False)
    model, encoder = policy._inference_model, policy._inference_encoder
    policy.release_trained_instance()
    if cuda:
        model.infer_autocast_dtype, model.infer_packed_trunk = torch.float16, True
        model.release_trunk_weights(device)
    server = InferenceServer(model, encoder, device=device, output_device=torch.device("cpu"), autocast_bf16=cuda, packed_embed=True)
    store, judge = TurnStore(model, device, max_keys=2 * a.at_once + 2, games=a.at_once), Judge(a.judge, device, a.sees_all)
    how = {"type_to_id": dict(encoder.unit_type_to_id), "faction_to_id": dict(encoder.faction_to_id),
           "unit_row_version": int(encoder.unit_row_version), "masks": True, **ENCODING}
    done = {json.loads(line)["seed"] for line in open(a.out, encoding="utf-8")} if a.out.exists() else set()
    todo = [a.seed_base + i for i in range(a.first, a.games, a.step) if a.seed_base + i not in done][::-1]
    began, running, keys, over, asked, told = time.time(), [], 0, [], 0, 0

    def begin(seed):
        nonlocal keys
        setup = random_setup(random.Random(seed), forced_faction=None)
        sim = WesnothSim(build_scenario_gamestate(setup), scenario_id=setup.scenario_id, max_turns=200)
        sim.incremental_view, sim._seed_salt = True, combat_salt(seed)
        keys += 2
        return SimpleNamespace(seed=seed, sim=sim, scenario=setup.scenario_id, side_a=1 + (seed - a.seed_base) % 2, at=None,
                               keys={1: keys, 2: keys + 1}, number={1: 0, 2: 0}, rng=np.random.default_rng([seed, 7]),
                               end=board_turn(sim.gs.map.hexes) if a.both_ends else None,
                               made=0, chosen=0, other=0, kl=0.0, promised=np.zeros(2))

    with open(a.out, "a", encoding="utf-8") as out:
        while running or todo:
            while todo and len(running) < a.at_once:
                running.append(begin(todo.pop()))
            asks, packs = [], []
            for g in running:
                g.side, number = int(g.sim.gs.global_info.current_side), int(g.sim.gs.global_info.turn_number)
                if g.at != (number, g.side):
                    g.at, g.builder = (number, g.side), TurnBuilder(int(model.turn_form))
                    g.number[g.side] += 1
                g.raw = g.sim.core.encode_raw(**how)
                asks.append(TurnAsk(step=g.builder.add(g.raw), key=g.keys[g.side], number=g.number[g.side], at=len(g.builder) - 1,
                                    over=tuple(over) if not asks else ()))
                packs.append(core_packed_masks(g.raw))
            over.clear()
            batch, _ = serve_turns(server, store, [g.keys[g.side] for g in running], asks, packs)
            asked += len(asks)
            choices = []
            for g, law in zip(running, batch.compact):
                p = np.maximum(np.asarray(law.prior, np.float64), 0)
                p, g.law = p / p.sum(), law
                if g.side != g.side_a:
                    g.pick = int(g.rng.choice(len(p), p=p))
                    continue
                g.some, g.shares = among_its_like(law, p, g.rng, a)
                g.pick = int(g.some[0])
                g.made += 1
                if len(g.some) > 1:
                    orders = [compact_action(law, int(j), g.raw) for j in g.some]
                    choices.append((g, judge.boards(g.sim.core, g.scenario, orders, f"asks {g.seed} {asked}")))
            for (g, boards), words in zip(choices, judge.words([(boards, g.end) for g, boards in choices])):
                told += len(boards)
                word = a.share * (words[1:] - g.shares @ words[1:])
                chance = g.shares * np.exp((word - word.max()) / a.tau)
                chance /= chance.sum()
                j = int(g.rng.choice(len(chance), p=chance))
                g.pick = int(g.some[j])
                g.chosen += 1
                g.other += j != int(np.argmax(g.shares))
                g.kl += float((chance * np.log(np.maximum(chance, 1e-30) / g.shares)).sum())
                g.promised[int(g.law.kind[g.pick] == KIND_RECRUIT)] += float(chance @ word)
            still = []
            for g in running:
                action = compact_action(g.law, g.pick, g.raw)
                if _would_recruit_bounce(action, g.sim.gs):
                    g.sim.reject_recruit_hex(action["target_hex"].x, action["target_hex"].y)
                    still.append(g)
                    continue
                g.sim.step(action)
                if action["type"] == "end_turn":
                    over.append((g.keys[g.side], g.number[g.side]))
                if not g.sim.done:
                    still.append(g)
                    continue
                for k in g.keys.values():
                    store.release_connection(k)
                over[:] = [e for e in over if e[0] not in g.keys.values()]
                out.write(json.dumps({"seed": g.seed, "side_a": g.side_a, "winner": int(g.sim.winner), "ended_by": g.sim.ended_by,
                                      "turns": int(g.sim.gs.global_info.turn_number), "decisions": g.made, "chosen": g.chosen,
                                      "not_the_likeliest": g.other, "kl": g.kl, "promised": g.promised.tolist()}) + "\n")
                out.flush()
            running = still
            if a.most and asked >= a.most:
                print(f"stopped after {asked} decisions, {told} boards told, in {time.time() - began:.0f} s;",
                      [(g.seed, g.made, g.chosen, round(g.kl, 2), g.promised.round(3).tolist()) for g in running], flush=True)
                return 0
    print(f"DONE: {asked} decisions, {told} boards told, in {time.time() - began:.0f} s", flush=True)
    return 0


def match(a):
    a.out.mkdir(parents=True, exist_ok=True)
    flags = [x for name, *_ in SETTINGS for x in (f"--{name}", str(getattr(a, name.replace("-", "_"))))]
    flags += [f"--{name.replace('_', '-')}" for name in ("both_ends", "sees_all", "copies_in_queue") if getattr(a, name)]
    runs = [subprocess.Popen([sys.executable, "-u", __file__, "play", str(a.policy), str(a.judge), str(a.out / f"part_{k}.jsonl"), *flags,
                              "--first", str(k), "--step", str(a.processes)]) for k in range(a.processes)]
    codes = [r.wait() for r in runs]
    print("the parts ended with", codes)
    read(a)
    return max(codes, key=abs)


def read(a):
    rows = [json.loads(line) for p in sorted(a.out.glob("part_*.jsonl")) for line in open(p, encoding="utf-8")]
    won, lost = (sum(r["winner"] == (r["side_a"] if us else 3 - r["side_a"]) for r in rows) for us in (True, False))
    if not won or not lost:
        print(f"{won} to {lost} of {len(rows)} games")
        return 0
    n, p = won + lost, won / (won + lost)
    chosen, parts = sum(r["chosen"] for r in rows), ELO * np.mean([r["promised"] for r in rows], 0)
    print(f"{won} to {lost} of {len(rows)} games: {400 * np.log10(p / (1 - p)):+.1f} ± {400 / np.log(10) / np.sqrt(n * p * (1 - p)):.1f} Elo; "
          f"promised {parts.sum():+.0f} (walks {parts[0]:+.0f}, recruits {parts[1]:+.0f})")
    print(f"a game {sum(r['decisions'] for r in rows) / len(rows):.0f} decisions, {chosen / len(rows):.0f} that the judge had a word in, "
          f"{sum(r['not_the_likeliest'] for r in rows) / chosen:.2f} of them not the likeliest move; KL {sum(r['kl'] for r in rows) / chosen:.4f} each")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for what in ("play", "match"):
        p = sub.add_parser(what)
        for name in ("policy", "judge", "out"):
            p.add_argument(name, type=Path)
        for name, kind, standard in SETTINGS:
            p.add_argument(f"--{name}", type=kind, default=standard)
        for name in ("both-ends", "sees-all", "copies-in-queue"):
            p.add_argument(f"--{name}", action="store_true")
        for name, standard in (("first", 0), ("step", 1), ("processes", 4)):
            p.add_argument(f"--{name}", type=int, default=standard)
    sub.add_parser("read").add_argument("out", type=Path)
    a = ap.parse_args()
    return {"play": play, "match": match, "read": read}[a.what](a)


if __name__ == "__main__":
    raise SystemExit(main())
