"""The turn after a move that was not played, as the network itself would have gone on, kept as close to the turn that was played as
its law allows (README.md, "What an exchange is worth when the turn goes on by itself").

    python coupled.py play CHECKPOINT GAMES_FOLDER PAIRS.npz OUT [--at-once 96] [--copies-in-queue]

followed.py plays a turn on twice, each time with draws of its own, and most of the difference between the two ends is the luck of
those. Here the turn that was played is one of the two, and the other is played with the same luck.

*Who acts next:* every unit (and every recruit, and the turn's end) has a clock that goes at the rate of its chance on the board as it
stands, and acts when the clock has gone an exponential draw's way. The first to ring is a draw from the law, and what is left on the others' clocks
is as good as new, so they go on over the turn. The recorded turn tells how its clocks must have stood; the other turn takes them over as they stood before the move
in question. So a unit acts there at about its own time, and the one whose move was given up is likely to be next.
*What it does:* the choice whose log chance plus a noise of its own (Gumbel's) is the largest, with the noises of the recorded turn for the
same unit's same order (Oberst and Sontag 2019, https://arxiv.org/abs/1905.05824).

Each order is so drawn by the network's own law on the board it stands on. Fights and recruits that both turns have get the same dice.
`followed.py read` then has the judge read the ends; a turn that ends on the very board of the one played is worth the same.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import followed as f  # noqa: E402

END = 3


def gumbel(rng, n: int) -> np.ndarray:
    return -np.log(-np.log(rng.random(n)))


def noise_of(rng, logp: np.ndarray, chosen: int) -> np.ndarray:
    """The noises of a draw from the law `logp` that gave `chosen`."""
    top = gumbel(rng, 1)[0]
    g = -np.logaddexp(-top, -(logp + gumbel(rng, len(logp))))
    g[chosen] = top
    return g - logp


class Law:
    """A decision's law: who acts, and what that one does."""

    def __init__(self, compact, raw, names: dict):
        p = np.maximum(np.asarray(compact.prior, dtype=np.float64), 1e-30)
        actor, kind, target = (np.asarray(x, dtype=np.int64) for x in (compact.actor, compact.kind, compact.target))
        who = np.array([names.setdefault(u, len(names)) for u in raw.unit_ids] + [1_000_000 + int(t) for t in raw.recruit_type_ids] + [-1], dtype=np.int64)
        hexes = np.asarray(raw.hex_ys, dtype=np.int64) * 128 + np.asarray(raw.hex_xs, dtype=np.int64)
        self.compact, self.raw = compact, raw
        self.who = np.where(kind == END, -1, who[np.minimum(actor, len(who) - 1)])
        self.what = np.where(kind == END, 0, (hexes[np.where(kind == END, 0, target)] << 8 | np.where(kind == 0, np.asarray(compact.weapon, dtype=np.int64), 0) << 2) | kind)
        self.actors, at = np.unique(self.who, return_inverse=True)
        self.log_actor = np.log(np.bincount(at, p) / p.sum())
        self.log_what = np.log(p / p.sum()) - self.log_actor[at]

    def index(self, action) -> int:
        c = self.compact
        return int(np.flatnonzero((c.actor == action[0]) & (c.kind == action[1]) & (c.target == action[2]) & (c.weapon == action[3]))[0])


class Luck:
    """The clocks and noises of a recorded turn from its order `at` on, as the turn after another move uses them."""

    def __init__(self, turn, at: int, rng):
        self.rng, self.clocks, self.does = rng, {}, {}
        for law, played in zip(reversed(turn.laws[at:]), reversed(turn.played[at:])):        # from the turn's end back
            who, went = int(law.who[played]), rng.exponential()
            for u, rate in zip(law.actors.tolist(), np.exp(law.log_actor).tolist()):
                its = self.clocks.setdefault(u, [rng.exponential()])
                if u == who:
                    its.insert(0, rate * went)
                else:
                    its[0] += rate * went
        had = {}
        for law, played in zip(turn.laws, turn.played):
            who = int(law.who[played])
            its = np.flatnonzero(law.who == who)
            order = its[np.argsort(law.what[its])]
            self.does[who, had.get(who, 0)] = (law.what[order], noise_of(rng, law.log_what[order], int(np.flatnonzero(order == played)[0])))
            had[who] = had.get(who, 0) + 1

    def draw(self, law: Law, had: dict) -> int:
        actors, rates = law.actors.tolist(), np.exp(law.log_actor)
        left = np.array([self.clocks.setdefault(u, [self.rng.exponential()])[0] for u in actors])
        k = int(np.argmin(left / rates))
        went, who = left[k] / rates[k], actors[k]
        for u, rate in zip(actors, rates.tolist()):
            if u != who:
                self.clocks[u][0] = max(self.clocks[u][0] - rate * went, 0.0)
        self.clocks[who].pop(0)
        if not self.clocks[who]:
            self.clocks[who].append(self.rng.exponential())
        its = np.flatnonzero(law.who == who)
        codes, noise, held = law.what[its], gumbel(self.rng, len(its)), self.does.get((who, had.get(who, 0)))
        if held is not None:
            at = np.minimum(np.searchsorted(held[0], codes), len(held[0]) - 1)
            noise = np.where(held[0][at] == codes, held[1][at], noise)
        had[who] = had.get(who, 0) + 1
        return int(its[int(np.argmax(law.log_what[its] + noise))])


def turns(folder: Path, pairs, encode, skipped):
    """The recorded turns that have a pair, game after game, read to their ends."""
    from tools.critic import RECORD_SUFFIX, decisions_of, order_of, read_record, replayed, side_turns
    from tools.memory_log import memory_path
    for g in np.unique(pairs["game"]):
        name = str(pairs["names"][g])
        rec = read_record(folder / (name + RECORD_SUFFIX))
        decisions = decisions_of(rec)
        asked = {}
        for n in np.flatnonzero(pairs["game"] == g):
            asked.setdefault(int(pairs["decision"][n]), []).append((int(n), int(pairs["move"][n])))
        begun, of = {1: 0, 2: 0}, {}
        for t in side_turns(decisions):
            side = decisions[t[0]].side
            if any(i in asked for i in t):
                if decisions[t[-1]].kind == END:
                    turn = SimpleNamespace(name=name, scenario=rec["scenario_id"], side=side, number=begun[side], first=t[0], decisions=[decisions[i] for i in t],
                                           asked={i - t[0]: asked[i] for i in t if i in asked}, read=[], boards={}, dice=[], end=None)
                    of.update(dict.fromkeys(t, turn))
                else:                                                       # the game was stopped within it
                    skipped.append(sum(len(asked.get(i, ())) for i in t))
            begun[side] += 1
        memories = {side: np.load(memory_path(folder, name, side), mmap_mode="r") for side in (1, 2)}
        for i, cs in replayed(rec, decisions):
            turn = of.get(i)
            if turn is None:
                continue
            at, d = i - turn.first, decisions[i]
            turn.read.append(encode(cs))
            if at in turn.asked:
                turn.boards[at] = cs.fork()
            command, who, whom = (None, None, None) if d.refused else order_of(cs.core, rec["commands"][d.cmd], d.side)
            turn.dice.append(((who, whom, int(command[5])), command[7]) if command and command[0] == "attack" else
                             (command[1], command[4]) if command and command[0] == "recruit" else None)
            if at == len(turn.decisions) - 1:
                turn.end, turn.memory = cs.state_key(), np.array(memories[turn.side][turn.number])
                yield turn


def fork(store, pairs) -> None:
    """For each (key, new) of `pairs` the open turn of `key` once more, as `new`'s."""
    import torch
    from tools.serve_turns import _Open
    from wesnoth_ai.host_copy import to_device
    from wesnoth_ai.turn_cache import KeptTurn
    if not pairs:
        return
    cache, source, places = store.cache, [], []
    for key, new in pairs:
        held = store._open[key]
        rows = held.turn.rows
        there = cache._take(len(rows))
        at = np.full(cache.rows + 1, -1, dtype=np.int64)
        at[rows] = there
        source.append(rows)
        places.append(there)
        t = held.turn
        store._open[new] = _Open(cid=new, number=held.number, turn=KeptTurn(decisions=t.decisions, memory=at[t.memory], passing=at[t.passing],
                                                                            hexes=np.where(t.hexes >= 0, at[t.hexes], -1)))
    both = to_device(torch.from_numpy(np.concatenate(source + places).astype(np.int64)), store.device)
    source, places = both.chunk(2)
    for table in (*cache.keys, *cache.values, cache.reads, *(() if cache.places is None else (cache.places,))):
        table.index_copy_(0, places, table.index_select(0, source))


def copied(builder):
    from wesnoth_ai.turn_rows import TurnBuilder
    new = TurnBuilder(builder.near)
    new.steps, new._n_rows, new._last, new._row_at = list(builder.steps), builder._n_rows, builder._last, builder._row_at.copy()
    return new


def give(cs, scenario: str, action: dict, salt: str, fights: dict, recruits: dict):
    """followed.go_on with the recorded dice where the order is one of the recorded turn's too."""
    from tools.wesnoth_sim import PLAYER_SIDES, WesnothSim
    dice = None
    if action["type"] == "attack":
        a, b = action["start_hex"], action["target_hex"]
        dice = fights.pop((cs.core.unit_id_at(a.x, a.y), cs.core.unit_id_at(b.x, b.y), int(action["attack_index"])), None)
    elif action["type"] == "recruit" and recruits.get(action["unit_type"]):
        dice = recruits[action["unit_type"]].pop(0)
    sim = WesnothSim.on_core(cs, scenario)
    sim._seed_salt, sim._rng_requests = salt, 0
    cmd, _ = sim._action_to_command(action)
    if cmd is None:
        raise ValueError(f"no order of the side to move: {action!r}")
    if cmd[0].startswith("__"):
        return None, None
    if dice is not None and cmd[0] in ("attack", "recruit"):
        cmd = [*cmd[:-1], dice]
    cs.apply_command(cmd)
    alive = [side for side in PLAYER_SIDES if side in cs.core.leader_sides()]
    return cmd, None if len(alive) == 2 else sum(alive)


def play(a) -> None:
    import torch
    from tools.eval_players import _load_policy
    from tools.inference_seam import InferenceServer
    from tools.preencode_sequences import ENCODING
    from tools.serve_turns import TurnAsk, TurnStore, _Open, serve_turns
    from tools.turn_data import hold_the_mode
    from wesnoth_ai.host_copy import let_copies_run, to_device
    from wesnoth_ai.server_priors import compact_action, core_packed_masks
    from wesnoth_ai.turn_rows import TurnBuilder
    hold_the_mode(a)
    if a.copies_in_queue:
        let_copies_run()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = _load_policy(a.checkpoint, device, label="coupled", infer_bf16=device.type == "cuda", infer_compile=False)
    model, encoder = policy._inference_model, policy._inference_encoder
    policy.release_trained_instance()
    if device.type == "cuda":
        model.infer_autocast_dtype, model.infer_packed_trunk = torch.float16, True
        model.release_trunk_weights(device)
    server = InferenceServer(model, encoder, device=device, output_device=torch.device("cpu"), autocast_bf16=device.type == "cuda", packed_embed=True)
    store = TurnStore(model, device, max_keys=2 * a.at_once, games=2 * a.at_once)
    how = {"type_to_id": dict(encoder.unit_type_to_id), "faction_to_id": dict(encoder.faction_to_id), "unit_row_version": int(encoder.unit_row_version), "masks": True, **ENCODING}
    pairs = dict(np.load(a.pairs))
    a.out.mkdir(parents=True, exist_ok=True)
    rng, began, asked, key, gaps, skipped = np.random.default_rng(a.seed), time.time(), 0, 0, [], []
    waiting, running = turns(a.games, pairs, lambda cs: cs.encode_raw(**how), skipped), []
    n, held_back = {"turns": 0, "ends": 0, "same": 0}, 0
    out = open(a.out / "turns.jsonl.tmp", "w", encoding="utf-8")

    def ended(b, winner) -> None:
        same = winner is None and b.board.state_key() == b.turn.end
        out.write(json.dumps({"pair": b.pair, "which": b.which, "winner": winner, "same": same, "decisions": b.made, "orders": b.orders}) + "\n")
        n["ends"] += 1
        n["same"] += same

    with out, torch.no_grad():
        while True:
            fresh = []
            while len(running) + len(fresh) + held_back < a.at_once and waiting is not None:
                turn = next(waiting, None)
                if turn is None:
                    waiting = None
                    break
                key += 1
                held = store._open[key] = _Open(cid=key)
                held.row = store._row()
                fresh.append(SimpleNamespace(key=key, turn=turn, rows=TurnBuilder(int(model.turn_form)), branch=False))
                turn.laws, turn.played, turn.names, turn.held = [], [], {}, []
            if fresh:
                at = to_device(torch.tensor([store._open[t.key].row for t in fresh]), device)
                store.states.index_copy_(0, at, to_device(torch.from_numpy(np.stack([t.turn.memory for t in fresh])).float(), device))
                running = fresh + running
            if not running:
                break
            running.sort(key=lambda t: t.branch)                            # the turns as they were played first: their laws are needed
            asks, packs = [], []
            for t in running:
                t.raw = t.board.encode_raw(**how) if t.branch else t.turn.read[len(t.rows)]
                asks.append(TurnAsk(step=t.rows.add(t.raw), key=t.key, number=1, at=len(t.rows) - 1))
                packs.append(core_packed_masks(t.raw))
            batch, _ = serve_turns(server, store, [t.key for t in running], asks, packs)
            asked += len(asks)
            still, new, over = [], [], []
            for t, compact in zip(running, batch.compact):
                turn = t.turn
                law = Law(compact, t.raw, turn.names)
                if not t.branch:
                    at = len(t.rows) - 1
                    d = turn.decisions[at]
                    turn.laws.append(law)
                    turn.played.append(law.index(d.action))
                    gaps.append(abs(float(law.log_actor[np.searchsorted(law.actors, law.who[turn.played[-1]])] + law.log_what[turn.played[-1]]) - d.logp))
                    for pair, move in turn.asked.get(at, ()):
                        fights, recruits = {}, {}
                        for x in turn.dice[at:]:
                            if x is not None and isinstance(x[0], tuple):
                                fights.setdefault(*x)
                            elif x is not None:
                                recruits.setdefault(x[0], []).append(x[1])
                        key += 1
                        had = {}
                        for past, k in zip(turn.laws[:-1], turn.played):
                            had[int(past.who[k])] = had.get(int(past.who[k]), 0) + 1
                        mine = law.index(d.beside[move][:4])
                        had[int(law.who[mine])] = had.get(int(law.who[mine]), 0) + 1
                        b = SimpleNamespace(key=key, turn=turn, rows=copied(t.rows), branch=True, pair=pair, which=move, board=turn.boards[at].fork(), at=at, made=1, orders=[],
                                            refused=0, had=had, fights=fights, recruits=recruits, salt=f"coupled {turn.name} {turn.first + at} {pair}")
                        order, winner = give(b.board, turn.scenario, compact_action(compact, mine, t.raw), f"{b.salt} 0", fights, recruits)
                        if order is not None:
                            b.orders.append(order)
                        if winner is not None:
                            ended(b, winner)
                        else:
                            new.append((t.key, b.key))
                            turn.held.append(b)
                            held_back += 1
                    if len(t.rows) == len(turn.decisions):                  # its laws are all there: the other turns begin
                        n["turns"] += 1
                        over.append(t.key)
                        for b in turn.held:
                            b.luck = Luck(turn, b.at, rng)
                        held_back -= len(turn.held)
                        still += turn.held
                    else:
                        still.append(t)
                    continue
                pick = t.luck.draw(law, t.had)
                t.made += 1
                if int(compact.kind[pick]) == END:
                    ended(t, None)
                    over.append(t.key)
                    continue
                order, winner = give(t.board, turn.scenario, compact_action(compact, pick, t.raw), f"{t.salt} {t.made}", t.fights, t.recruits)
                if order is not None:
                    t.orders.append(order)
                t.refused = 0 if order is not None else t.refused + 1
                if winner is not None or t.refused >= 8 or t.made >= f.LONGEST:
                    ended(t, winner)
                    over.append(t.key)
                else:
                    still.append(t)
            fork(store, new)
            for k in over:
                store.release_connection(k)
            if n["ends"] // 2000 > getattr(play, "told", 0):
                play.told = n["ends"] // 2000
                print(f"{n['ends']} of {len(pairs['row'])} ends, {asked} decisions in {time.time() - began:.0f} s; {n}", flush=True)
            running = still
    os.replace(a.out / "turns.jsonl.tmp", a.out / "turns.jsonl")
    print(f"DONE {n['ends']} ends ({sum(skipped)} pairs of turns that were stopped), {asked} decisions in {time.time() - began:.0f} s; {n}; the chance of the move played, against the "
          f"record's: log ratios {np.mean(gaps):.4f} in the mean, {np.max(gaps):.4f} at most", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("play")
    for name in ("checkpoint", "games", "pairs", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--at-once", type=int, default=96)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--copies-in-queue", action="store_true")
    play(ap.parse_args())


if __name__ == "__main__":
    main()
