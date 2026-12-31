"""tilted.py: a network that picks among its own drawn moves by a judge's word, against the same network as it plays.

    python tilted.py check JUDGE.pt GAME.game.jsonl.gz WORDS.npz [--decisions N]
    python tilted.py play POLICY.pt JUDGE.pt OUT.jsonl --games N --seed-base B [--tau 0.005] [--word completed|first] [--fights] [--throws 12] [--choose any|like] [--moves 9] [--at-once 48] [--copies-in-queue]
    python tilted.py match POLICY.pt JUDGE.pt FOLDER --games N --seed-base B [--processes 3] [the same options]
    python tilted.py read FOLDER

At each decision of side A nine moves are drawn from the network's law, as the play for the lesson draws them. The judge reads the board after each (without fog; it is a component of the training, no player's), the words are completed as in completed.py, and one
of the nine is taken with a chance of its share of the draws times exp(word / tau). Without --fights a fight keeps its share. Side B plays the network's law.
With --choose like the player draws its own move, and the judge may only put another walk of the same unit in its place, or another recruit in the place of a recruit: of the --moves that the law holds likeliest, each with a chance of its share of the law times exp(--share of the word / tau).
Each game's line has a `log`, one row for every decision of side A: the game's turn, the kind of the move taken, the judge's word before it; and where there was a choice, how much the word on the move taken is above the mean under the law, the same of the word that the choice went by, the gain promised, the KL. Run from a tree whose tools/critic.py has `boards_beside` (wt/over)."""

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
FIGHT, WALK, RECRUIT, END = 0, 1, 2, 3
NONE = np.zeros(0, np.int64)
#                fight's word, walk's, recruit's; fight's unit, walk's unit, recruits; a fight, a recruit, an end (completed.py on round 7's 500 games and the 800 since, by their moves played)
ELO = 347  # Elo of a unit of the mean result at an even score: 1600 / ln 10 / 2
NINE = np.array([0.020, -0.677, -0.281, 1.567, 0.686, 1.470, 0.0014, -0.0038, 0.0104])


def completed(p, word, kind, unit, a):
    """each distinct draw's word less the draws' mean, completed by what the rest of the turn adds"""
    x = word - p @ word
    if a.word != "completed":
        return x
    s = np.array([(p * x)[unit == u].sum() for u in unit])
    f = np.stack(
        [
            *(x * (kind == k) for k in (0, 1, 2)),
            *(-s * (kind == k) for k in (0, 1, 2)),
            *(1.0 * (kind == k) for k in (0, 2, 3)),
        ],
        1,
    )
    return x + (f - p @ f) @ NINE


def chances(n, words, kind, unit, a):
    """(the tilted chances of the distinct draws, their KL from the shares of the draws, the gain promised, by the kind of the move that gains or loses the chance). A fight's words are of two sets of throws, one to choose by, one to promise by"""
    p = n / n.sum()
    q, other = (completed(p, w, kind, unit, a) for w in words)
    free, out = np.ones(len(n), bool) if a.fights else kind != FIGHT, p.copy()
    if free.sum() > 1:
        w = p[free] * np.exp((q[free] - q[free].max()) / a.tau)
        out[free] = p[free].sum() * w / w.sum()
    return out, float((out * np.log(np.maximum(out, 1e-30) / p)).sum()), np.bincount(kind, (out - p) * other, 4), p, q


def among_its_like(c, p, rng, a):
    """the policy's own draw from its law p over the legal list c, and the moves that the judge may put in its place: the walks of the same unit, or the recruits, those that the law holds likely, `--moves` of them at most. (their indices, their shares of the law)"""
    own = int(rng.choice(len(p), p=p))
    kind, actor = np.asarray(c.kind).astype(int), np.asarray(c.actor).astype(int)
    if kind[own] not in (WALK, RECRUIT):
        return np.array([own]), np.ones(1)
    like = (kind == kind[own]) & ((actor == actor[own]) | (kind == RECRUIT))
    law = np.where(like, p, 0.0) / p[like].sum()
    best = np.argsort(-law, kind="stable")[: a.moves]
    drawn = np.unique(np.append(best[law[best] >= a.least], own))
    return drawn, law[drawn]


def leaning(n, word, kind, a):
    """as `chances`, for moves of one like: the word counts for `--share` of its size, the share of it that the judge's later words bear out"""
    p = n / n.sum()
    q = a.share * (word - p @ word)
    out = p * np.exp((q - q.max()) / a.tau)
    out /= out.sum()
    return out, float((out * np.log(np.maximum(out, 1e-30) / p)).sum()), np.bincount(kind, (out - p) * q, 4), p, q


class Judge:
    """The judge's words on boards of open turns, for the side to move; `peek` reads a board that a move would lead to and forgets it."""

    def __init__(self, path, device, at_once):
        import torch
        from tools.eval_players import _load_policy
        from wesnoth_ai.turn_cache import TurnCache

        policy = _load_policy(path, device, label="judge", infer_bf16=device.type == "cuda", infer_compile=False)
        self.model, self.encoder = policy._inference_model, policy._inference_encoder
        policy.release_trained_instance()
        self.device, self.cuda = device, device.type == "cuda"
        if self.cuda:
            self.model.infer_autocast_dtype, self.model.infer_packed_trunk = torch.float16, True
            self.model.release_trunk_weights(device)
        self.near, self.slots = int(self.model.turn_form), int(self.model.memory_slots)
        self.start = self.model.initial_memory(self.slots).detach().to(device)
        self.cache = TurnCache(self.model, device, rows=at_once * 450)
        self.how = {
            "types": dict(self.encoder.unit_type_to_id),
            "factions": dict(self.encoder.faction_to_id),
            "unit_row_version": int(self.encoder.unit_row_version),
        }

    def words(self, turns, steps, most=9000):
        import torch
        from wesnoth_ai.host_copy import to_host
        from wesnoth_ai.memory import MemoryBatch

        out, i = [], 0
        while i < len(turns):
            j, rows = i, 0
            while j < len(turns) and (j == i or rows < most):
                r = steps[j].raw
                rows += (
                    len(r.hex_xs)
                    + len(r.unit_xs)
                    + len(r.recruit_type_ids)
                    + 2
                    + self.slots * (turns[j].decisions == 0)
                )
                j += 1
            begins = sum(t.decisions == 0 for t in turns[i:j])
            memory = (
                MemoryBatch(padded=self.start[None].expand(begins, -1, -1), counts=[self.slots] * begins)
                if begins
                else None
            )
            with (
                torch.no_grad(),
                self.model.autocast_with_copy(self.device.type, torch.float16 if self.cuda else None, self.cuda),
            ):
                streams = self.encoder.encode_from_raw_embedded([s.raw for s in steps[i:j]], device=self.device)
                got, _ = self.cache.decide(streams, turns[i:j], steps[i:j], memory)
            out.append(to_host(got.value.float()).numpy().reshape(-1))
            i = j
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def peek(self, asked):
        """for each (open turn, its builder, a board): the word on the board as the turn's next, the turn left as it was"""
        from wesnoth_ai.turn_cache import KeptTurn
        from wesnoth_ai.turn_rows import TurnBuilder, TurnStep

        turns, steps = [], []
        for base, builder, raw in asked:
            new = TurnBuilder(builder.near)
            new.steps, new._n_rows, new._last, new._row_at = (
                list(builder.steps),
                builder._n_rows,
                builder._last,
                builder._row_at.copy(),
            )
            step = new.add(raw)
            hexes = base.hexes.copy()
            hexes[step.dead] = -1
            turns.append(KeptTurn(decisions=base.decisions, memory=base.memory, passing=NONE, hexes=hexes))
            steps.append(TurnStep(raw=step.raw, hex_rows=step.hex_rows, dead=np.zeros(0, np.int32)))
        said = self.words(turns, steps)
        for t, (base, _, _) in zip(turns, asked):
            self.cache._give(t.hexes[len(base.hexes) :], t.passing)
        return said


def boards_after(cs, scenario, drawn, seen, how, throws, salt):
    """for each distinct draw (its index, the number of the throw, a board that it leads to or the result for the side to move)"""
    from tools.critic import open_view
    from tools.wesnoth_sim import WesnothSim
    from wesnoth_ai.server_priors import compact_action

    side, sim = int(cs.core.globals_export()["current_side"]), WesnothSim.on_core(cs.fork(), scenario)
    for j in range(len(drawn.kind)):
        if drawn.kind[j] == END:
            yield j, 0, open_view(cs, over=True, **how)
            continue
        for throw in range(throws if drawn.kind[j] == FIGHT else 1):
            core, winner = sim.led_to(compact_action(drawn, j, seen), f"{salt} {j} {throw}")
            yield (
                j,
                throw,
                open_view(core, **how)
                if winner is None
                else (0.0 if winner not in (1, 2) else 1.0 if winner == side else -1.0),
            )


def mode(a):
    import torch
    from tools.turn_data import hold_the_mode
    from wesnoth_ai.host_copy import let_copies_run

    hold_the_mode(a)
    if a.copies_in_queue:
        let_copies_run()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def check(a):
    """the words of a stored game's boards, against those that tools/critic.py wrote of them"""
    from tools.critic import RECORD_SUFFIX, boards_beside, decisions_of, open_view, read_record, replayed, side_turns
    from wesnoth_ai.turn_cache import KeptTurn
    from wesnoth_ai.turn_rows import TurnBuilder

    judge = Judge(a.judge, mode(a), 4)
    f = dict(np.load(a.words))
    name = a.game.name.removesuffix(RECORD_SUFFIX)
    g = [str(n) for n in f["names"]].index(name)
    mine = np.flatnonzero(f["game"] == g)
    rec = read_record(a.game)
    decisions = decisions_of(rec)
    first = {t[0] for t in side_turns(decisions)}
    sign = lambda i: 1.0 if decisions[i].side == 1 else -1.0
    at = f["beside_at"][f["beside_game"] == g]
    stored = f["beside"][f["beside_game"] == g]
    pairs, turn, builder = [], None, None
    for i, cs in replayed(rec, decisions):
        if i >= a.decisions:
            break
        if i in first:
            if turn is not None:
                judge.cache.drop(turn)
            turn, builder = KeptTurn(), TurnBuilder(judge.near)
        said = judge.words([turn], [builder.add(open_view(cs, **judge.how))])[0]
        pairs.append(("before", said, f["critic"][mine[i]] * sign(i)))
        had = len(judge.cache._free)
        found = (
            [(m, b) for m, b in boards_beside(cs, rec["scenario_id"], decisions[i], f"{name} {i}", judge.how)]
            if decisions[i].beside
            else []
        )
        boards = [(m, b) for m, b in found if not isinstance(b, float)]
        got = judge.peek([(turn, builder, b) for _, b in boards])
        assert len(judge.cache._free) == had, "places lost"
        by = {}
        for (m, _), w in zip(boards, got):
            by.setdefault(m, []).append(w)
        for m, b in found:
            if isinstance(b, float):
                by.setdefault(m, []).append(b * sign(i))
        where = np.flatnonzero(at == i)
        for m, w in by.items():
            pairs.append(
                (
                    ("fight", "walk", "recruit", "end")[decisions[i].beside[m][1]],
                    float(np.mean(w)),
                    stored[where[m]] * sign(i),
                )
            )
        if (i + 1) % 20 == 0:
            print(i + 1, "decisions", flush=True)
    for what in ("before", "fight", "walk", "recruit", "end"):
        z = np.array([(x, y) for w, x, y in pairs if w == what])
        if len(z):
            print(
                f"{what:8s} {len(z):5d} words: mean {z[:, 0].mean():+.4f} here, {z[:, 1].mean():+.4f} there; difference rms {np.sqrt(np.mean((z[:, 0] - z[:, 1]) ** 2)):.4f}, at most {np.abs(z[:, 0] - z[:, 1]).max():.4f}"
            )


def play(a):
    import torch
    from tools.eval_players import _load_policy
    from tools.inference_seam import InferenceServer
    from tools.elo_eval_game import combat_salt
    from tools.critic import open_view
    from tools.preencode_sequences import ENCODING
    from tools.selfplay_game import _would_recruit_bounce
    from tools.serve_turns import TurnAsk, TurnStore, serve_turns
    from tools.wesnoth_sim import WesnothSim
    from wesnoth_ai.rules.scenario_pool import build_scenario_gamestate, random_setup
    from wesnoth_ai.server_priors import CompactActions, compact_action, core_packed_masks
    from wesnoth_ai.turn_cache import KeptTurn
    from wesnoth_ai.turn_rows import TurnBuilder

    device = mode(a)
    cuda = device.type == "cuda"
    policy = _load_policy(a.policy, device, label="tilted", infer_bf16=cuda, infer_compile=False)
    model, encoder = policy._inference_model, policy._inference_encoder
    policy.release_trained_instance()
    if cuda:
        model.infer_autocast_dtype, model.infer_packed_trunk = torch.float16, True
        model.release_trunk_weights(device)
    server = InferenceServer(
        model, encoder, device=device, output_device=torch.device("cpu"), autocast_bf16=cuda, packed_embed=True
    )
    store = TurnStore(model, device, max_keys=2 * a.at_once + 2, games=a.at_once)
    judge = Judge(a.judge, device, a.at_once)
    how = {
        "type_to_id": dict(encoder.unit_type_to_id),
        "faction_to_id": dict(encoder.faction_to_id),
        "unit_row_version": int(encoder.unit_row_version),
        "masks": True,
        **ENCODING,
    }
    done = {json.loads(line)["seed"] for line in open(a.out, encoding="utf-8")} if a.out.exists() else set()
    todo = [a.seed_base + i for i in range(a.first, a.games, a.step) if a.seed_base + i not in done][::-1]
    began, running, keys, ended, asked, peeked = time.time(), [], 0, [], 0, 0
    spent = dict.fromkeys(("encode", "policy", "boards", "judge", "step"), 0.0)

    def begin(seed):
        nonlocal keys
        setup = random_setup(random.Random(seed), forced_faction=None)
        sim = WesnothSim(build_scenario_gamestate(setup), scenario_id=setup.scenario_id, max_turns=200)
        sim.incremental_view = True
        sim._seed_salt = combat_salt(seed)
        keys += 2
        return SimpleNamespace(
            seed=seed,
            sim=sim,
            side_a=1 + (seed - a.seed_base) % 2,
            keys={1: keys, 2: keys + 1},
            number={1: 0, 2: 0},
            at=None,
            rng=np.random.default_rng([seed, 7]),
            kinds=np.zeros((2, 3, 4), int),
            turns=np.zeros((2, 3), int),
            kl=0.0,
            promised=np.zeros(4),
            tilted=0,
            log=[],
            moved=0,
            made=[0, 0],
            refused=0,
            turn=None,
            scenario=setup.scenario_id,
        )

    def hear(g, j, throw, word):
        to = throw % 2 if g.few.kind[j] == FIGHT else slice(None)
        g.sum[to, j] += word
        g.times[to, j] += 1

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a", encoding="utf-8") as out:
        while running or todo:
            while todo and len(running) < a.at_once:
                running.append(begin(todo.pop()))
            t0 = time.time()
            asks, packs = [], []
            for g in running:
                cs = g.sim.core
                g.side, number = int(g.sim.gs.global_info.current_side), int(g.sim.gs.global_info.turn_number)
                g.mine = g.side == g.side_a
                if g.at != (number, g.side):
                    g.at = (number, g.side)
                    g.number[g.side] += 1
                    g.builder = TurnBuilder(int(model.turn_form))
                    g.part = min(2, (number - 1) // 6)
                    g.turns[0 if g.mine else 1, g.part] += 1
                    if g.turn is not None:
                        judge.cache.drop(g.turn)
                        g.turn = None
                    if g.mine:
                        g.turn, g.seen = KeptTurn(), TurnBuilder(judge.near)
                g.raw = cs.encode_raw(**how)
                asks.append(
                    TurnAsk(
                        step=g.builder.add(g.raw),
                        key=g.keys[g.side],
                        number=g.number[g.side],
                        at=len(g.builder) - 1,
                        over=tuple(ended) if not asks else (),
                    )
                )
                packs.append(core_packed_masks(g.raw))
            ended.clear()
            t1 = time.time()
            batch, _ = serve_turns(server, store, [g.keys[g.side] for g in running], asks, packs)
            asked += len(asks)
            t2 = time.time()
            spent["encode"] += t1 - t0
            spent["policy"] += t2 - t1
            mine = []
            for g, c in zip(running, batch.compact):
                p = np.maximum(np.asarray(c.prior, np.float64), 0)
                p /= p.sum()
                g.law = c
                if not g.mine:
                    g.pick = int(g.rng.choice(len(p), p=p))
                    continue
                if a.choose == "like":
                    g.drawn, g.n = among_its_like(c, p, g.rng, a)
                else:
                    g.drawn, g.n = np.unique(g.rng.choice(len(p), size=a.moves, p=p), return_counts=True)
                mine.append(g)
                g.few = CompactActions(
                    actor=c.actor[g.drawn],
                    kind=c.kind[g.drawn],
                    target=c.target[g.drawn],
                    weapon=c.weapon[g.drawn],
                    prior=c.prior[g.drawn],
                )
                g.boards = []
                if len(g.drawn) > 1:
                    g.boards = list(
                        boards_after(
                            g.sim.core, g.scenario, g.few, g.raw, judge.how, a.throws, f"tilt {g.seed} {sum(g.made)}"
                        )
                    )
            t3 = time.time()
            before = judge.words([g.turn for g in mine], [g.seen.add(open_view(g.sim.core, **judge.how)) for g in mine])
            peeks = [(g, j, throw, b) for g in mine for j, throw, b in g.boards if not isinstance(b, float)]
            said = judge.peek([(g.turn, g.seen, b) for g, _, _, b in peeks])
            peeked += len(peeks)
            t4 = time.time()
            spent["boards"] += t3 - t2
            spent["judge"] += t4 - t3
            for g in mine:
                g.sum, g.times = np.zeros((2, len(g.drawn))), np.zeros((2, len(g.drawn)))
            for (g, j, throw, _), w in zip(peeks, said):
                hear(g, j, throw, w)
            for g, v in zip(mine, before):
                line = [int(g.sim.gs.global_info.turn_number), 0, round(float(v), 4)]
                g.log.append(line)
                for j, throw, b in g.boards:
                    if isinstance(b, float):
                        hear(g, j, throw, b)
                if len(g.drawn) == 1:
                    g.pick = int(g.drawn[0])
                    line[1] = int(g.law.kind[g.pick])
                    continue
                kind = np.asarray(g.few.kind).astype(int)
                words = g.sum / g.times
                if a.choose == "like":
                    w, kl, promised, p, x = leaning(g.n, words[0], kind, a)
                else:
                    unit = np.where(kind < RECRUIT, np.asarray(g.few.actor).astype(int), 4000 + kind)
                    w, kl, promised, p, x = chances(g.n.astype(float), words, kind, unit, a)
                j = int(g.rng.choice(len(w), p=w / w.sum()))
                g.pick, line[1] = int(g.drawn[j]), int(kind[j])
                line += [round(float(y), 5) for y in (words.mean(0)[j] - p @ words.mean(0), x[j] - p @ x, promised.sum(), kl)]
                g.kl += kl
                g.promised += promised
                g.tilted += 1
            still = []
            for g in running:
                action = compact_action(g.law, g.pick, g.raw)
                who = 0 if g.mine else 1
                kind = int(g.law.kind[g.pick])
                g.made[who] += 1
                g.kinds[who, g.part, kind] += 1
                if _would_recruit_bounce(action, g.sim.gs):
                    g.sim.reject_recruit_hex(action["target_hex"].x, action["target_hex"].y)
                    still.append(g)
                    continue
                over = action["type"] == "end_turn"
                g.sim.step(action)
                g.refused += g.sim.last_step_refusal == "mask_disagreement"
                if over:
                    ended.append((g.keys[g.side], g.number[g.side]))
                if not g.sim.done:
                    still.append(g)
                    continue
                if g.turn is not None:
                    judge.cache.drop(g.turn)
                    g.turn = None
                for k in g.keys.values():
                    store.release_connection(k)
                ended[:] = [e for e in ended if e[0] not in g.keys.values()]
                out.write(
                    json.dumps(
                        {
                            "seed": g.seed,
                            "side_a": g.side_a,
                            "winner": int(g.sim.winner),
                            "ended_by": g.sim.ended_by,
                            "turns": int(g.sim.gs.global_info.turn_number),
                            "decisions": g.made,
                            "tilted": g.tilted,
                            "kl": g.kl,
                            "promised": g.promised.tolist(),
                            "refused": int(g.refused),
                            "kinds": g.kinds.tolist(),
                            "own_turns": g.turns.tolist(),
                            "log": g.log,
                        }
                    )
                    + "\n"
                )
                out.flush()
            running = still
            spent["step"] += time.time() - t4
            if asked // 20000 > getattr(play, "told", 0):
                play.told = asked // 20000
                print(
                    f"{asked} decisions, {peeked} boards beside in {time.time() - began:.0f} s; {len(running)} games on, {len(todo)} to come;",
                    {k: round(v) for k, v in spent.items()},
                    store.summary(),
                    judge.cache.rows,
                    flush=True,
                )
            if a.most and asked >= a.most:
                print(
                    "stopped after",
                    asked,
                    "decisions in",
                    round(time.time() - began, 1),
                    "s",
                    {k: round(v, 1) for k, v in spent.items()},
                    "boards",
                    peeked,
                    "KL a tilted decision",
                    sum(g.kl for g in running) / max(1, sum(g.tilted for g in running)),
                    "promised",
                    sum(g.promised for g in running) / max(1, sum(g.tilted for g in running)),
                )
                return
    print("DONE", round(time.time() - began), "s", flush=True)


def match(a):
    a.out.mkdir(parents=True, exist_ok=True)
    own = [str(Path(__file__)), "play", str(a.policy), str(a.judge)]
    flags = (
        [
            "--games",
            a.games,
            "--seed-base",
            a.seed_base,
            "--tau",
            a.tau,
            "--word",
            a.word,
            "--throws",
            a.throws,
            "--moves",
            a.moves,
            "--least",
            a.least,
            "--share",
            a.share,
            "--choose",
            a.choose,
            "--at-once",
            a.at_once,
            "--step",
            a.processes,
        ]
        + ["--fights"] * a.fights
        + ["--copies-in-queue"] * a.copies_in_queue
    )
    runs = [
        subprocess.Popen(
            [sys.executable, "-u", *own, str(a.out / f"part_{k}.jsonl"), *map(str, flags), "--first", str(k)]
        )
        for k in range(a.processes)
    ]
    codes = [r.wait() for r in runs]
    print("the parts ended with", codes)
    read(a)
    return max(codes, key=abs)


def read(a):
    rows = [json.loads(line) for p in sorted(a.out.glob("part_*.jsonl")) for line in open(p, encoding="utf-8")]
    won = sum(r["winner"] == r["side_a"] for r in rows)
    lost = sum(r["winner"] == 3 - r["side_a"] for r in rows)
    n = won + lost
    if not n:
        print("no game yet")
        return
    p = won / n
    elo = 400 * np.log10(p / (1 - p)) if 0 < p < 1 else float("inf")
    error = 400 / np.log(10) / np.sqrt(n * p * (1 - p)) if 0 < p < 1 else float("nan")
    many = sum(r["tilted"] for r in rows)
    decided = sum(r["decisions"][0] for r in rows)
    drift = sum(r["kl"] for r in rows)
    parts = [ELO * sum(r["promised"][k] for r in rows) / len(rows) for k in range(4)]
    kinds = ", ".join(f"{what} {x:+.0f}" for what, x in zip(("fights", "moves", "recruits", "ends"), parts))
    ends = {k: sum(r["ended_by"] == k for r in rows) for k in {r["ended_by"] for r in rows}}
    print(f"{won} to {lost} of {len(rows)} games: {elo:+.0f} ± {error:.0f} Elo, promised {sum(parts):+.0f} ({kinds})")
    print(
        f"  {many / len(rows):.0f} tilted decisions a game; KL {drift / many:.4f} a tilted decision, {drift / decided:.4f} a decision"
    )
    print(f"  refused {sum(r['refused'] for r in rows)}; ended by", ends)
    k, t = (np.sum([r[w] for r in rows], 0).astype(float) for w in ("kinds", "own_turns"))
    for who, label in enumerate(("tilted", "plain")):
        print(
            f"  {label:7s} a turn, turns 1-6 | 7-12 | later: "
            + "; ".join(
                f"{what} " + " ".join(f"{k[who, part, j] / t[who, part]:.2f}" for part in range(3))
                for j, what in enumerate(("fights", "moves", "recruits", "ends"))
            )
        )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("check")
    p.add_argument("judge", type=Path)
    p.add_argument("game", type=Path)
    p.add_argument("words", type=Path)
    p.add_argument("--decisions", type=int, default=10**6)
    p.add_argument("--copies-in-queue", action="store_true")
    for what in ("play", "match"):
        p = sub.add_parser(what)
        for name in ("policy", "judge", "out"):
            p.add_argument(name, type=Path)
        for name, kind, standard in (
            ("games", int, 800),
            ("seed-base", int, 0),
            ("tau", float, 0.005),
            ("throws", int, 12),
            ("moves", int, 9),
            ("least", float, 0.002),
            ("share", float, 0.5),
            ("at-once", int, 48),
            ("first", int, 0),
            ("step", int, 1),
            ("processes", int, 3),
            ("most", int, 0),
        ):
            p.add_argument("--" + name, type=kind, default=standard)
        p.add_argument("--word", choices=("completed", "first"), default="completed")
        p.add_argument("--choose", choices=("any", "like"), default="any")
        p.add_argument("--fights", action="store_true")
        p.add_argument("--copies-in-queue", action="store_true")
    p = sub.add_parser("read")
    p.add_argument("out", type=Path)
    a = ap.parse_args()
    return {"check": check, "play": play, "match": match, "read": read}[a.what](a)


if __name__ == "__main__":
    raise SystemExit(main())
