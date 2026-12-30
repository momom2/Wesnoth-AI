"""What a game teaches when the judge also weighs moves that were drawn and not played (README.md, "Moves that were not played").

    python not_played.py take OUT.npz --known FOLDER --judge critic.pt [--games 800] [--moves 8] [--copies-in-queue]
    python not_played.py read OUT.npz --known FOLDER

take: one decision of each side's turn is drawn evenly. There stand the law of the network that played and that of the same one moved a little (undo.pt);
M more actions are drawn from the first law; the simulator says where each leads, with dice of its own; and the judge reads those boards and the one that came of the
move played, one after the other behind the turn so far, in a drawn order.
read: what the credits see along the known loss, and their noise: the move played alone, against what the judge said before it; and the moves drawn beside it,
each against the mean of them all. FOLDER holds pi_0000.pt, undo.pt, games/round_0001/games_self and rows/along_0001.npz.
"""
from __future__ import annotations

import argparse
import functools
import multiprocessing as mp
import random
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

TREE = Path.cwd()
sys.path[:0] = [str(TREE), str(TREE / "tools")]

from tools.critic import Critic, CriticConfig, _idle, open_view, side_turns  # noqa: E402
from tools.decided_games import worth  # noqa: E402
from tools.pg_game_pass import deal_groups, game_records  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import PositionLoader, read_record, record_facts, replayed  # noqa: E402
from tools.preencode_sequences import ENCODING  # noqa: E402
from tools.turn_data import copies_in_queue_option, hold_the_mode  # noqa: E402
from tools.turn_walk import TurnWalk, turns_of  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run, to_device, to_host  # noqa: E402
from wesnoth_ai.law_loss import Law, choices_of, stage_choices  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.model_output import target_logits_for, weapon_logits_for, weapon_slots  # noqa: E402
from wesnoth_ai.own_loss import _log_softmax_masked  # noqa: E402
from wesnoth_ai.pg_records import decisions_of  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402
from wesnoth_ai.server_priors import KIND_ATTACK, KIND_END_TURN, KIND_MOVE, KIND_RECRUIT  # noqa: E402
from wesnoth_ai.turn_form import whole_turn  # noqa: E402

SCALE, ELO, SUFFIX = 0.094, 347.0, ".game.jsonl.gz"


# ---- the laws ----------------------------------------------------------------------------------------------------
def chosen_of(path: str):
    """{decision: how many its side's turn has}, one of each turn, drawn evenly."""
    rng = random.Random(f"one a turn: {Path(path).name}")
    return {rng.choice(t): len(t) for t in side_turns(decisions_of(read_record(Path(path))))}


def laws_at(out, choices, rows, device):
    """The laws at the output's rows `rows`, float32."""
    batch = stage_choices(choices, out.actor_logits.shape[1], out.hex_row.shape[1], device)
    at = to_device(torch.tensor(rows), device, pin=False)
    b, a = at[batch.row_b], batch.row_actor
    weapon_ok = torch.arange(weapon_slots(out), device=device)[None] < batch.hit_weapons[:, None]
    flat = {"actor": _log_softmax_masked(out.actor_logits[at].float(), batch.actor_ok)[batch.actor_ok],
            "type": _log_softmax_masked(out.type_logits[at].float(), batch.type_ok)[batch.type_ok],
            "target": _log_softmax_masked(target_logits_for(out, b, a), batch.row_ok)[batch.row_ok] if len(b) else torch.empty(0, device=device),
            "weapon": _log_softmax_masked(weapon_logits_for(out, b[batch.hit_row], a[batch.hit_row], batch.hit_target), weapon_ok)[weapon_ok]
            if len(batch.hit_row) else torch.empty(0, device=device)}        # a forward whose drawn decisions leave nothing but the end of the turn
    counts = {"actor": [int(c.actor_ok.sum()) for c in choices], "type": [int(c.type_ok.sum()) for c in choices],
              "target": [int(np.unpackbits(c.row_bits).sum()) for c in choices], "weapon": [int(c.hit_weapons.sum()) for c in choices]}
    split = {k: np.split(to_host(flat[k]).numpy(), np.cumsum(n)[:-1]) for k, n in counts.items()}
    return [Law(**{k: split[k][i] for k in flat}, value=np.empty(0)) for i in range(len(choices))]


class Laws(TurnWalk):
    """A network's whole laws at some decisions of the games."""

    @torch.no_grad()
    def take(self, positions, wanted):
        sides = [turns_of(p, [0.0] * len(p)) for p in positions]
        memory, got = self._first_memories(self.model, len(sides)), {}
        for t in range(max(len(s) for s in sides)):
            for part in self._parts(sides, [i for i, s in enumerate(sides) if t < len(s)], t):
                turns = [sides[i][t] for i in part]
                staged, index, *_ = self._staged(turns, [0.0] * len(part), closing=any(t + 1 < len(sides[i]) for i in part))
                at = to_device(torch.tensor(part), self.device, pin=False)
                held = MemoryBatch(padded=memory.index_select(0, at), counts=[self.slots] * len(part))
                with self.model.autocast_with_copy(self.device.type, self.autocast, self.autocast is not None):
                    out, written = self.model.forward_turns(self.encoder.embed_staged(staged), index, held)
                if written is not None:
                    memory = memory.index_copy(0, at, written.to(memory.dtype))
                flat = [(i, p) for i, x in zip(part, turns) for p in x.positions]
                rows = [r for r, (i, p) in enumerate(flat) if p.index in wanted[i]]
                if rows:
                    choices = [choices_of(flat[r][1].masks) for r in rows]
                    for r, c, law in zip(rows, choices, laws_at(out.float32(), choices, rows, self.device)):
                        i, p = flat[r]
                        got[i, p.index] = p, c, law
        return got


class Options:
    """A decision's legal actions, (actor, kind, hex, weapon) with -1 for what one has not: drawn from a law, and their log probabilities."""

    def __init__(self, c):
        self.c, self.actors = c, np.flatnonzero(c.actor_ok)
        self.place = {int(a): i for i, a in enumerate(self.actors)}
        self.type_at = np.cumsum(c.type_ok.reshape(-1).astype(np.int64)) - 1
        self.row = {(int(a), int(k)): r for r, (a, k) in enumerate(zip(c.row_actor, c.row_kind))}
        self.hexes = [np.flatnonzero(x) for x in np.unpackbits(c.row_bits, axis=1)] if len(c.row_bits) else []
        self.hex_from = np.cumsum([0] + [len(h) for h in self.hexes])
        self.hit = {(int(r), int(h)): i for i, (r, h) in enumerate(zip(c.hit_row, c.hit_target))}
        self.weapon_from = np.cumsum([0, *c.hit_weapons])

    def _entries(self, law, a, k=None, h=None):
        """The log probabilities of the next part, what is chosen so far given."""
        if k is None:
            return law.type[self.type_at[2 * a + np.flatnonzero(self.c.type_ok[a])]]
        r = self.row[a, k]
        if h is None:
            return law.target[self.hex_from[r]:self.hex_from[r + 1]]
        i = self.hit[r, h]
        return law.weapon[self.weapon_from[i]:self.weapon_from[i + 1]]

    def draw(self, law, rng):
        def pick(lp):
            p = np.exp(lp.astype(np.float64))
            return int(rng.choice(len(p), p=p / p.sum()))
        a = int(self.actors[pick(law.actor)])
        if a == len(self.c.actor_ok) - 1:
            return a, KIND_END_TURN, -1, -1
        k = KIND_RECRUIT
        if self.c.type_ok[a].any():
            k = int(np.flatnonzero(self.c.type_ok[a])[pick(self._entries(law, a))])
        h = int(self.hexes[self.row[a, k]][pick(self._entries(law, a, k))])
        return a, k, h, pick(self._entries(law, a, k, h)) if k == KIND_ATTACK else -1

    def log_prob(self, law, action):
        a, k, h, w = action
        lp = float(law.actor[self.place[a]])
        if k == KIND_END_TURN:
            return lp
        if k in (KIND_ATTACK, KIND_MOVE):
            lp += float(law.type[self.type_at[2 * a + k]])
        lp += float(self._entries(law, a, k)[np.searchsorted(self.hexes[self.row[a, k]], h)])
        return lp + (float(self._entries(law, a, k, h)[w]) if k == KIND_ATTACK else 0.0)


# ---- where the moves lead -------------------------------------------------------------------------------------------
def order_of(action, seen):
    """The simulator's order for (actor, kind, hex, weapon), `seen`: the player's own view."""
    a, k, h, w = (int(x) for x in action)
    if k == KIND_RECRUIT:
        return {"type": "recruit", "unit_type": seen.recruit_types[a - len(seen.unit_positions)], "target_hex": seen.hex_positions[h]}
    out = {"type": "attack" if k == KIND_ATTACK else "move", "start_hex": seen.unit_positions[a], "target_hex": seen.hex_positions[h]}
    return {**out, "attack_index": w} if k == KIND_ATTACK else out


def sim_on(cs, scenario_id, salt):
    """A simulator that goes on from the core `cs`, with dice of its own."""
    from tools.wesnoth_sim import WesnothSim
    s = WesnothSim.__new__(WesnothSim)
    for name, x in dict(core=cs, _gs=None, _view_cache=None, scenario_id=scenario_id, max_turns=10 ** 6, max_actions_per_side=10 ** 6, no_progress_turns=0,
                        _last_progress_turn=0, done=False, winner=0, ended_by="", _actions_by_side={}, _rng_requests=0, _seed_salt=salt,
                        _is_search_fork=True).items():
        setattr(s, name, x)
    if not hasattr(s, "incremental_view"):
        s.incremental_view = True
    return s.fork()


def after_states(path: str, wanted, judge, player):
    """Per decision of `wanted` ({decision: the actions drawn there}): (it, how many readings come before, which move each later reading is of (0: the one
    played), the result where a move ends the game, else NaN, the turn's rows)."""
    path = Path(path)
    rec = read_record(path)
    decisions, z = decisions_of(rec), {1: 1.0, 2: -1.0}.get(rec["winner"], 0.0) * worth(rec)
    view = functools.partial(open_view, types=judge["unit_type_to_id"], factions=judge["faction_to_id"], unit_row_version=int(judge["unit_row_version"]))
    turn_of = {i: t for t in side_turns(decisions) for i in t}
    out, raws, waits = [], [], None

    def close(i, after, ended):
        order = list(range(len(after)))
        random.Random(f"{path.name} {i}").shuffle(order)
        order = [j for j in order if after[j] is not None]
        out.append((i, len(raws), order, ended, whole_turn([*raws, *(after[j] for j in order)], int(judge["turn_form"]))))

    for i, cs in replayed(rec, decisions):
        t, sign = turn_of[i], 1.0 if decisions[i].side == 1 else -1.0
        if waits is not None:
            waits[1][0] = view(cs)
            close(*waits)
            waits = None
        if i == t[0]:
            raws, taken = [], False
        if not taken:
            raws.append(view(cs))
        if i not in wanted:
            continue
        taken, seen = True, cs.encode_raw(type_to_id=player["unit_type_to_id"], faction_to_id=player["faction_to_id"], masks=False,
                                          unit_row_version=int(player["unit_row_version"]), **ENCODING)
        after, ended = [None] * (len(wanted[i]) + 1), [float("nan")] * (len(wanted[i]) + 1)
        for j, action in enumerate(wanted[i], 1):
            if action[1] == KIND_END_TURN:
                after[j] = view(cs, over=True)
                continue
            sim, order = sim_on(cs, rec["scenario_id"], f"{path.name} {i} {j}"), order_of(action, seen)
            sim.step(order)
            if sim.done:
                ended[j] = {1: 1.0, 2: -1.0}.get(sim.winner, 0.0) * sign
            elif int(sim.current_side) != decisions[i].side:
                after[j] = view(cs, over=True)
            else:
                if sim.last_step_rejected and action[1] == KIND_RECRUIT:
                    sim.reject_recruit_hex(order["target_hex"].x, order["target_hex"].y)
                after[j] = view(sim.core)
        if i != t[-1]:
            waits = [i, after, ended]
        else:
            if i == len(decisions) - 1:
                ended[0] = z * sign
            else:
                after[0] = view(cs, over=True)
            close(i, after, ended)
    return out


# ---- the program ----------------------------------------------------------------------------------------------------
def moved_by(ck, move, scale):
    ck, found = {**ck, "model_state": dict(ck["model_state"]), "encoder_state": dict(ck["encoder_state"])}, 0
    for part, tag in (("model_state", "model."), ("encoder_state", "encoder.")):
        for n, x in ck[part].items():
            d = move.get(n, move.get(tag + n))
            if d is not None:
                ck[part][n], found = x + scale * d.to(x.dtype), found + 1
    assert found == len(move), (found, len(move))
    return ck


def take(a) -> None:
    begun, device = time.time(), torch.device(a.device)
    fp16 = device.type == "cuda"
    pool = ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_idle)
    files = game_records([a.known / "games/round_0001/games_self"])
    names = sorted(files, key=lambda g: Path(files[g]).stat().st_size)[:a.games] if a.smallest else random.Random("which games").sample(sorted(files), a.games)
    files = {g: Path(files[g]) for g in sorted(names)}
    chosen = dict(zip(files, pool.map(chosen_of, [str(p) for p in files.values()], chunksize=8)))
    ck = torch.load(a.known / "pi_0000.pt", map_location="cpu", weights_only=True)
    nets = [network_of(c, device) for c in (ck, moved_by(ck, torch.load(a.known / "undo.pt", map_location="cpu", weights_only=True), SCALE))]
    walks = [Laws(e, m, device, autocast=torch.float16 if fp16 else None, slots=64, recompute=False, value_loss=False, rows=12000) for e, m in nets]
    facts = record_facts(dict(files), pool=pool)
    lengths = {GameSide(g, s): int(f["decisions"]) for g, of in facts.items() for s, f in of.items() if int(f["decisions"]) > 0}
    encoder, model = nets[0]
    loader = PositionLoader(files, dict(encoder.unit_type_to_id), dict(encoder.faction_to_id), unit_row_version=encoder.unit_row_version, near=model.turn_form,
                            pool=pool)
    groups, drawn, off = deal_groups(lengths, 32, 8192), {}, []
    for n, group in enumerate(groups):
        for of in groups[n:n + 2]:
            loader.prefetch({g.file for g in of})
        positions = [loader.side(g.file, g.side) for g in group]
        first, second = (w.take(positions, [chosen[g.file] for g in group]) for w in walks)
        for (i, index), (p, c, law) in first.items():
            other, options, rng = second[i, index][2], Options(c), np.random.default_rng([index, *Path(group[i].file).name.encode()])
            played = tuple(int(x) for x in p.action)
            actions = [played] + [options.draw(law, rng) for _ in range(a.moves)]
            drawn[group[i].file, index] = (group[i].side, chosen[group[i].file][index], np.array(actions), np.array([options.log_prob(law, x) for x in actions]),
                                           np.array([options.log_prob(other, x) for x in actions]))
            off.append(drawn[group[i].file, index][3][0] - p.logp)
        for f in {g.file for g in group} - {g.file for later in groups[n + 1:] for g in later}:
            loader.release(f)
        if n % 10 == 0:
            print(f"laws: group {n + 1} of {len(groups)}, {len(drawn)} decisions, {time.time() - begun:.0f} s", flush=True)
    print(f"laws at {len(drawn)} decisions in {time.time() - begun:.0f} s; the played moves' log probabilities against the logged: rms {np.std(off):.4f}", flush=True)
    del walks, nets, loader, encoder, model
    if fp16:
        torch.cuda.empty_cache()

    judge_ck = torch.load(a.judge, map_location="cpu", weights_only=True)
    judge = Critic(judge_ck, device, CriticConfig(fp16=fp16))
    said = {k: judge_ck[k] for k in ("unit_type_to_id", "faction_to_id", "unit_row_version", "turn_form")}
    player = {k: ck[k] for k in ("unit_type_to_id", "faction_to_id", "unit_row_version")}
    todo, waiting, rows, part, held, begun = iter(files), deque(), [], [], 0, time.time()

    def read() -> None:
        nonlocal part, held
        if part:
            with torch.no_grad():
                v = to_host((torch.softmax(judge.logits([x[-1] for x in part]), 1) * judge.atoms).sum(1)).numpy()
            for (g, i, before, order, ended, turn), x in zip(part, np.split(v, np.cumsum([x[-1].decisions for x in part])[:-1])):
                q = np.array(ended)
                q[order] = x[before:]
                rows.append((g, i, x[before - 1], q, np.argsort(np.argsort([order.index(j) if j in order else 99 for j in range(len(q))]))))
        part, held = [], 0

    while True:
        while len(waiting) < 64 and (g := next(todo, None)) is not None:
            waiting.append((g, pool.submit(after_states, str(files[g]), {i: drawn[g, i][2][1:].tolist() for i in chosen[g] if (g, i) in drawn}, said, player)))
        if not waiting:
            break
        g, got = waiting.popleft()
        for i, before, order, ended, turn in got.result():
            if held + turn.rows + 64 > 12000:
                read()
            part.append((g, i, before, order, ended, turn))
            held += turn.rows + 64
        if len(waiting) % 32 == 0:
            print(f"the judge: {len(rows)} decisions, {time.time() - begun:.0f} s", flush=True)
    read()
    pool.shutdown()
    number, keys = {g: n for n, g in enumerate(files)}, [(g, i) for g, i, *_ in rows]
    np.savez(a.out, names=np.array([Path(files[g]).name.removesuffix(SUFFIX) for g in files]), game=np.array([number[g] for g, _ in keys]), index=np.array([i for _, i in keys]),
             side=np.array([drawn[k][0] for k in keys]), n=np.array([drawn[k][1] for k in keys]), action=np.stack([drawn[k][2] for k in keys]),
             logp=np.stack([drawn[k][3] for k in keys]), moved=np.stack([drawn[k][4] for k in keys]), before=np.array([r[2] for r in rows]), q=np.stack([r[3] for r in rows]),
             place=np.stack([r[4] for r in rows]))
    print(f"{len(rows)} decisions of {len(files)} games read in {time.time() - begun:.0f} s", flush=True)


def read(a) -> None:
    with np.load(a.out) as f:
        f = {k: f[k] for k in f.files}
    games, n = len(f["names"]), f["n"].astype(float)
    rho, q = np.expm1(f["moved"] - f["logp"]), f["q"]
    with np.load(a.known / "rows/along_0001.npz") as x:
        on = np.isin([str(s).removesuffix(SUFFIX) for s in x["names"]], [str(s) for s in f["names"]])[x["game"]]
        kl = float(np.mean((x["moved"] - x["logged"])[on] ** 2) / 2)
    unit = ELO / np.sqrt(kl) / 2
    print(f"{games} games, {len(q)} decisions, one of each turn; {np.isfinite(q).all(1).mean():.4f} of them read whole; KL {kl:.6f}, from the drawn ones "
          f"{np.average((f['moved'] - f['logp'])[:, 0] ** 2, weights=n) / 2:.6f}, from the others {np.average(((f['moved'] - f['logp'])[:, 1:] ** 2).mean(1), weights=n) / 2:.6f}")

    def show(name, x):
        by = np.bincount(f["game"], n * x, games) * unit
        m, s = by.mean(), by.std() / np.sqrt(games)
        print(f"{name:58s} {m:+7.1f} ± {s:5.1f}   (reading / error)² {(m / s) ** 2:7.1f}   mean square x 1e6 {np.average(x ** 2, weights=n) * 1e6:9.3f}")
        return by
    base = show("the move played, against what was said before it", (q[:, 0] - f["before"]) * rho[:, 0])
    for m in (1, 2, 4, 8, 16):
        if m < q.shape[1]:
            some, r = q[:, :m + 1], rho[:, :m + 1]
            by = show(f"with {m} more drawn, each against the mean of all", ((some - some.mean(1, keepdims=True)) * r).sum(1) / m)
            less = by - base
            print(f"{'':58s} less the move alone {less.mean():+.1f} ± {less.std() / np.sqrt(games):.1f}")
    some, r = q[:, 1:], rho[:, 1:]
    show(f"the {q.shape[1] - 1} drawn alone, without the one played", ((some - some.mean(1, keepdims=True)) * r).sum(1) / (q.shape[1] - 2))
    show("the move played, against the mean of the drawn ones", (q[:, 0] - q[:, 1:].mean(1)) * rho[:, 0])
    print(f"what the judge says before a decision less the mean over the drawn moves: {np.average(f['before'] - q[:, 1:].mean(1), weights=n):+.4f}, rms "
          f"{np.sqrt(np.average((f['before'] - q[:, 1:].mean(1)) ** 2, weights=n)):.4f}; the drawn moves' spread at a decision {np.sqrt(np.average(q[:, 1:].var(1, ddof=1), weights=n)):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("take", "read"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--known", type=Path, required=True)
    ap.add_argument("--judge", type=Path)
    ap.add_argument("--games", type=int, default=800)
    ap.add_argument("--smallest", action="store_true", help="the smallest games (a trial)")
    ap.add_argument("--moves", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    copies_in_queue_option(ap)
    a = ap.parse_args()
    if a.what == "read":
        read(a)
        return
    hold_the_mode(a)
    if a.copies_in_queue:
        let_copies_run()
    take(a)


if __name__ == "__main__":
    main()
