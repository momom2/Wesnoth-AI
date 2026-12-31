"""Which of two moves was really better, by the judge's own words: the network plays the turn on after each
(README.md, "What an exchange is worth when the turn goes on by itself").

    python followed.py choose PAIRS.npz GAMES_FOLDER JUDGE.npz [--of 1000 1500 2500 2500 2500] [--seed 1]
    python followed.py play CHECKPOINT GAMES_FOLDER PAIRS.npz OUT [--at-once 96] [--copies-in-queue]
    python followed.py read CRITIC.pt GAMES_FOLDER OUT [--workers 6] [--copies-in-queue]

The lesson compares a move that was played with one that the policy drew beside it by the boards on which the turn ends with each,
the recorded orders given after both (tools/finished_turns.py, until 0.84.0). Here the network that played decides the rest of the turn itself,
once after each of the two moves, with new dice: the difference of the judge's words on the two boards is, on average, what the
choice was worth to that player. `choose` draws pairs by the size of their difference in JUDGE.npz (`--of`: how many of under
0.01, 0.03, 0.1, 0.3 and above) and writes with each the chance that it had. `play` runs the turns on the card; GAMES_FOLDER needs
the memories that the players kept (--log-memories). `read` gives OUT/said.npz: by pair the judge's words, for the side that
moved, on the end after the move played and after the other.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(os.environ.get("FOLLOWED_ROOT") or Path(__file__).resolve().parents[3])
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "training/metrics/lesson_truth_20261230")]
EDGES = (0.0, 0.01, 0.03, 0.1, 0.3, 9.0)
LONGEST = 150                           # decisions that a turn is played on for
log = logging.getLogger("followed")


def choose(a) -> None:
    import finished as f
    r = f.read(a.games, a.judge)
    of = r.drawn[:, 0]
    same = (r.drawn[:, 1:5] == r.played[of]).all(1)
    first = np.searchsorted(r.drawn[:, 0], np.arange(len(r.game) + 1))      # a decision's first drawn row
    ok = r.on[of] & ~same & (r.drawn[:, 2] != f.END)                        # with an end drawn nothing follows
    if a.only is not None:
        with np.load(a.only) as g:
            ok &= np.isin(r.game[of], [i for i, n in enumerate(r.names) if n in {str(x).removesuffix(f.SUFFIX) for x in g["names"]}])
    d = r.beside - r.ended[of]
    rng, rows, chance = np.random.default_rng(a.seed), [], []
    for low, high, n in zip(EDGES, EDGES[1:], a.of):
        there = np.flatnonzero(ok & (np.abs(d) >= low) & (np.abs(d) < high))
        some = rng.choice(there, min(n, len(there)), replace=False)
        rows.append(some)
        chance.append(np.full(len(some), len(some) / len(there)))
    rows, chance = np.concatenate(rows), np.concatenate(chance)
    order = np.argsort(rows)
    rows, chance = rows[order], chance[order]
    np.savez(a.pairs, names=np.array(r.names), row=rows, game=r.game[of[rows]], decision=of[rows] - r.first[r.game[of[rows]]],
             move=rows - first[of[rows]], side=r.side[of[rows]], d=d[rows], chance=chance)
    print(f"{len(rows)} pairs of {len(np.unique(r.game[of[rows]]))} games")


def go_on(cs, scenario_id: str, action: dict, salt: str):
    """Gives the order on the board of `cs`: (its command, None where it was refused; who has won by it, None while both leaders live)."""
    from tools.wesnoth_sim import PLAYER_SIDES, WesnothSim
    sim = WesnothSim.on_core(cs, scenario_id)
    sim._seed_salt, sim._rng_requests = salt, 0
    cmd, _ = sim._action_to_command(action)
    if cmd is None:
        raise ValueError(f"no order of the side to move: {action!r}")
    if cmd[0].startswith("__"):
        return None, None
    cs.apply_command(cmd)
    alive = [side for side in PLAYER_SIDES if side in cs.core.leader_sides()]
    return cmd, None if len(alive) == 2 else sum(alive)


def turns_to_play(folder: Path, pairs, encode):
    """Two for each pair, game after game: after the move played (-1) and after the other."""
    from tools.critic import RECORD_SUFFIX, decisions_of, read_record, replayed, side_turns
    from tools.memory_log import memory_path
    for g in np.unique(pairs["game"]):
        name = str(pairs["names"][g])
        rec = read_record(folder / (name + RECORD_SUFFIX))
        decisions = decisions_of(rec)
        asked = {}
        for n in np.flatnonzero(pairs["game"] == g):
            asked.setdefault(int(pairs["decision"][n]), []).append((int(n), int(pairs["move"][n])))
        last, number, begun = {}, {}, {1: 0, 2: 0}
        for t in side_turns(decisions):
            side = decisions[t[0]].side
            wanted = [i for i in t if i in asked]
            if wanted:
                last.update(dict.fromkeys(t, wanted[-1]))
                number.update(dict.fromkeys(wanted, begun[side]))
            begun[side] += 1
        memories = {side: np.load(memory_path(folder, name, side), mmap_mode="r") for side in (1, 2)}
        read, turn = [], None
        for i, cs in replayed(rec, decisions):
            if i > last.get(i, -1):
                continue
            if last[i] != turn:
                read, turn = [], last[i]
            read.append(encode(cs))
            for n, move in asked.get(i, ()):
                d = decisions[i]
                for which in (-1, move):
                    yield SimpleNamespace(pair=n, which=which, read=list(read), board=cs.fork(), scenario=rec["scenario_id"], decision=d,
                                          memory=np.array(memories[d.side][number[i]]), salt=f"followed {name} {i} {n} {which}")


def play(a) -> None:
    import torch
    from tools.eval_players import _load_policy
    from tools.inference_seam import InferenceServer
    from tools.preencode_sequences import ENCODING
    from tools.serve_turns import TurnAsk, TurnStore, _Open, serve_turns
    from tools.turn_data import hold_the_mode
    from wesnoth_ai.host_copy import let_copies_run, to_device
    from wesnoth_ai.server_priors import KIND_END_TURN, CompactActions, compact_action, core_packed_masks
    from wesnoth_ai.turn_rows import TurnBuilder
    hold_the_mode(a)
    if a.copies_in_queue:
        let_copies_run()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = _load_policy(a.checkpoint, device, label="followed", infer_bf16=device.type == "cuda", infer_compile=False)
    model, encoder = policy._inference_model, policy._inference_encoder
    policy.release_trained_instance()
    if device.type == "cuda":
        model.infer_autocast_dtype, model.infer_packed_trunk = torch.float16, True
        model.release_trunk_weights(device)
    server = InferenceServer(model, encoder, device=device, output_device=torch.device("cpu"), autocast_bf16=device.type == "cuda",
                             packed_embed=True)
    store = TurnStore(model, device, max_keys=2 * a.at_once, games=a.at_once)
    how = {"type_to_id": dict(encoder.unit_type_to_id), "faction_to_id": dict(encoder.faction_to_id),
           "unit_row_version": int(encoder.unit_row_version), "masks": True, **ENCODING}
    pairs = dict(np.load(a.pairs))
    a.out.mkdir(parents=True, exist_ok=True)
    rng, began, asked, done, key, gaps = np.random.default_rng(a.seed), time.time(), 0, 0, 0, []
    waiting, running = turns_to_play(a.games, pairs, lambda cs: cs.encode_raw(**how)), []
    with open(a.out / "turns.jsonl.tmp", "w", encoding="utf-8") as out, torch.no_grad():
        while True:
            fresh = []
            while len(running) + len(fresh) < a.at_once and waiting is not None:
                turn = next(waiting, None)
                if turn is None:
                    waiting = None
                    break
                key += 1
                turn.key, turn.rows, turn.at, turn.orders, turn.refused = key, TurnBuilder(int(model.turn_form)), 0, [], 0
                held = store._open[key] = _Open(cid=key)
                held.row = store._row()
                fresh.append(turn)
            if fresh:
                at = to_device(torch.tensor([store._open[t.key].row for t in fresh]), device)
                read = to_device(torch.from_numpy(np.stack([t.memory for t in fresh])).float(), device)
                store.states.index_copy_(0, at, read)
                running += fresh
            if not running:
                break
            asks, packs = [], []
            for t in running:
                t.raw = t.read[t.at] if t.at < len(t.read) else t.board.encode_raw(**how)
                asks.append(TurnAsk(step=t.rows.add(t.raw), key=t.key, number=1, at=t.at))
                packs.append(core_packed_masks(t.raw))
            batch, _ = serve_turns(server, store, [t.key for t in running], asks, packs)
            asked += len(asks)
            still = []
            for t, legal in zip(running, batch.compact):
                t.at += 1
                winner, over = None, False
                if t.at >= len(t.read):
                    if t.at == len(t.read):                                 # the choice that is asked about
                        there = np.stack([legal.actor, legal.kind, legal.target, legal.weapon], 1) == np.array(t.decision.action)
                        gaps.append(abs(float(np.log(legal.prior[there.all(1)][0])) - t.decision.logp))
                        actor, kind, target, weapon = t.decision.action if t.which < 0 else t.decision.beside[t.which][:4]
                        legal, pick = CompactActions(*(np.array([x]) for x in (actor, kind, target, weapon, 1.0))), 0
                    else:
                        chance = np.asarray(legal.prior, dtype=np.float64)
                        pick = int(np.searchsorted(np.cumsum(chance), rng.random() * chance.sum(), side="right")) if len(chance) else -1
                        pick = min(pick, len(chance) - 1)
                    if pick < 0 or int(legal.kind[pick]) == KIND_END_TURN:
                        over = True
                    else:
                        order, winner = go_on(t.board, t.scenario, compact_action(legal, pick, t.raw), f"{t.salt} {t.at}")
                        if order is not None:
                            t.orders.append(order)
                        t.refused = 0 if order is not None else t.refused + 1
                        over = winner is not None or t.refused >= 8 or t.at - len(t.read) >= LONGEST
                if over:
                    out.write(json.dumps({"pair": t.pair, "which": t.which, "winner": winner, "decisions": t.at - len(t.read) + 1, "orders": t.orders}) + "\n")
                    store.release_connection(t.key)
                    done += 1
                    if done % 1000 == 0:
                        print(f"{done} of {2 * len(pairs['row'])} turns, {asked} decisions in {time.time() - began:.0f} s", flush=True)
                else:
                    still.append(t)
            running = still
    os.replace(a.out / "turns.jsonl.tmp", a.out / "turns.jsonl")
    print(f"DONE {done} turns, {asked} decisions in {time.time() - began:.0f} s; the chance of the move played, against the record's: "
          f"log ratios {np.mean(gaps):.4f} in the mean, {np.max(gaps):.4f} at most", flush=True)


def ends_of(path: Path, checkpoint: dict):
    """The game at `path` for the judge, with the boards that `play` left in the place of the moves drawn beside."""
    from tools import critic as c
    folder = Path(os.environ["FOLLOWED"])
    rec = c.read_record(path)
    decisions = c.decisions_of(rec)
    how = {"types": checkpoint["unit_type_to_id"], "factions": checkpoint["faction_to_id"], "unit_row_version": int(checkpoint["unit_row_version"])}
    name = path.name.removesuffix(c.RECORD_SUFFIX)
    ours = json.loads((folder / "by_game" / f"{name}.json").read_text(encoding="utf-8"))
    at = np.array([t["decision"] for t in ours], dtype=np.int32)
    order = np.argsort(at, kind="stable")
    ours, at = [ours[i] for i in order], at[order]
    turns = c.side_turns(decisions)
    ends = {t[-1] for t in turns}
    read, lines, first, stopped = [[]], [[]], 0, -1
    boards, won, found = np.zeros(len(at), np.int32), np.zeros(len(at), np.float32), []
    held = []
    for i, cs in c.replayed(rec, decisions):
        d = decisions[i]
        lines[-1].append(len(read[-1]))
        read[-1].append(c.open_view(cs, **how))
        for n in np.flatnonzero(at == i):
            held.append((int(n), cs.fork()))
        if i not in ends:
            continue
        end = cs.fork()
        winner = c.finish(end, [] if d.refused else [c.order_of(cs.core, rec["commands"][d.cmd], d.side)], d.side, rec["scenario_id"])
        if winner is None:
            if i < len(decisions) - 1:
                lines[-1].append(len(read[-1]))
            else:
                stopped = len(read[-1])
            read[-1].append(c.open_view(end, over=True, **how))
        for n, board in held:
            for command in ours[n]["orders"]:
                board.apply_command(command)
            boards[n] = 1
            if ours[n]["winner"] is not None:
                won[n] = {1: 1.0, 2: -1.0}.get(ours[n]["winner"], 0.0)
            else:
                found.append((first + len(read[-1]), n))
                read[-1].append(c.open_view(board, over=True, **how))
        held = []
        if i < len(decisions) - 1:
            first += len(read[-1])
            read.append([])
            lines.append([])
    z = {1: 1.0, 2: -1.0}.get(rec["winner"], 0.0) * c.worth(rec)
    return c.OpenGame(name=name, z=z, sides=[decisions[t[0]].side for t in turns], turns=[c.whole_turn(raws, int(checkpoint["turn_form"])) for raws in read],
                      lines=[np.array(x) for x in lines], drawn=c.Drawn(at, boards, won, np.array(found, dtype=np.int32).reshape(-1, 2)), stopped=stopped,
                      logged=np.array([d.v if d.side == 1 else -d.v for d in decisions], dtype=np.float32))


def idle() -> None:
    import psutil
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if sys.platform == "win32" else 19)


def read(a) -> None:
    import torch
    from tools import critic as c
    from tools.turn_data import hold_the_mode
    from wesnoth_ai.host_copy import let_copies_run
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    hold_the_mode(a)
    if a.copies_in_queue:
        let_copies_run()
    pairs = dict(np.load(a.out / "pairs.npz"))
    with open(a.out / "turns.jsonl", encoding="utf-8") as f:
        turns = [json.loads(line) for line in f]
    by_game: dict = {}
    for t in turns:
        by_game.setdefault(str(pairs["names"][pairs["game"][t["pair"]]]), []).append({**t, "decision": int(pairs["decision"][t["pair"]])})
    (a.out / "by_game").mkdir(exist_ok=True)
    for name, of in by_game.items():
        (a.out / "by_game" / f"{name}.json").write_text(json.dumps(of), encoding="utf-8")
    os.environ["FOLLOWED"] = str(a.out)
    c.open_game = ends_of
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(a.critic, map_location="cpu", weights_only=True)
    critic = c.Critic(checkpoint, device, c.CriticConfig(rows=a.rows, fp16=device.type == "cuda"))
    names, words, ended, began = sorted(by_game), np.full((len(pairs["row"]), 2), np.nan), np.full(len(pairs["row"]), np.nan), time.time()
    with ProcessPoolExecutor(a.workers, initializer=idle) as pool:
        group = []
        for k, game in enumerate(c.games_in_order([a.games / (n + c.RECORD_SUFFIX) for n in names], critic.ck, pool)):
            group.append(game)
            if len(group) == 16 or k == len(names) - 1:
                for g, r in zip(group, critic.walk(group)[0]):
                    _, stood, said = g.told(r)
                    ours = sorted(by_game[g.name], key=lambda t: t["decision"])         # as ends_of has them: a stable sort
                    for t, w in zip(ours, said):
                        sign = 1.0 if pairs["side"][t["pair"]] == 1 else -1.0
                        words[t["pair"], int(t["which"] >= 0)] = sign * w
                        ended[t["pair"]] = sign * stood[t["decision"]]
                group = []
                if k % 64 == 63:
                    print(f"{k + 1} of {len(names)} games in {time.time() - began:.0f} s", flush=True)
    length = np.zeros((len(pairs["row"]), 2), np.int32)
    for t in turns:
        length[t["pair"], int(t["which"] >= 0)] = t["decisions"]
    np.savez(a.out / "said.npz", **pairs, words=words, ended=ended, decisions=length)
    print(f"DONE {len(names)} games in {time.time() - began:.0f} s; {np.isnan(words).sum()} words missing", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    c = sub.add_parser("choose")
    for name in ("pairs", "games", "judge"):
        c.add_argument(name, type=Path)
    c.add_argument("--of", type=int, nargs=5, default=[1000, 1500, 2500, 2500, 2500])
    c.add_argument("--only", type=Path, default=None, help="a file whose `names` are the games to draw from")
    c.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("play")
    for name in ("checkpoint", "games", "pairs", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--at-once", type=int, default=96)
    p.add_argument("--seed", type=int, default=1)
    r = sub.add_parser("read")
    for name in ("critic", "games", "out"):
        r.add_argument(name, type=Path)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--rows", type=int, default=12000)
    for one in (p, r):
        one.add_argument("--copies-in-queue", action="store_true")
    a = ap.parse_args()
    {"choose": choose, "play": play, "read": read}[a.what](a)


if __name__ == "__main__":
    main()
