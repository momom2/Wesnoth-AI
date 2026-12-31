"""Plain facts of the boards that a unit's drawn walks lead to (README).

    python facts.py OUT.npz CHECKPOINT GAMES_DIR [GAMES_DIR ...] [--jobs 3] [--games N]

For every walk that was played, where other walks of the same unit were drawn beside it: the board after the move played and after
each of those, read with the fog off, each told by the numbers of FACTS. Run it from a tree whose tools read the games. OUT.npz:
`names` (the games), `game` and `index` (a board's game and its decision's place in the game's log), `times` (how often the move
was drawn, the one played counted too), `played` (which board is the played move's), `facts` (boards by facts).

CHECKPOINT gives the types' numbers alone; no network is run. "Strike" is a unit getting next to another with the moves it has, on
the board as it stands: hexes free or its own, the zones of control as they are. A strike's damage is the expected one of the
weapon that does most, without the time of day, leadership or specials. These facts ask what a judge does not know; they are not
what a network would be shown."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "tools")]

FACTS = ("chance to be hit", "enemies that can strike it", "of its hitpoints they take", "own others: strikes on them",
         "own others: gold at risk", "strikes on the leader", "leader's hitpoints they take", "enemies next to it",
         "own units next to it", "own villages", "enemy's villages", "stands on a village", "share of moves left",
         "distance to the nearest enemy", "distance to its leader", "distance to the enemy's leader",
         "enemies to strike this turn", "enemy gold to take this turn", "enemies it can strike this turn",
         "enemies it can strike next turn", "own that can strike the enemy's leader next turn",
         "own villages the enemy can reach", "other villages own units can reach next turn", "hexes next to it open to enemies")
STANDS_AT, WALK = 110, 1                                                        # the unit row's chance to be hit where it stands


def distance(x, y, xs, ys):
    """hexes between (x, y) and each (xs, ys), on Wesnoth's grid, counted from 0 (even columns stand higher)"""
    dx = np.abs(xs - x)
    lower, upper = ((x & 1) == 1) & ((xs & 1) == 0), ((x & 1) == 0) & ((xs & 1) == 1)
    slip = np.where((upper & (y < ys)) | (lower & (y > ys)), 1, 0)
    return np.maximum(dx, np.abs(y - ys) + slip + dx // 2)


class Board:
    """what stays the same on a game's map"""

    def __init__(self, core):
        hx, hy, nbrs, _, _, village, _ = core.geometry_export()
        self.x, self.y, self.count = hx, hy, len(hx)
        self.next = np.where(nbrs < 0, self.count, nbrs).reshape(self.count, 6)
        self.village = np.flatnonzero(village)
        self.at = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(hx, hy))}


def strikes(core, board, units, budget, taken):
    """(for each unit: the hexes it can stand on, a last one for "off the map"), with `budget(u)` moves"""
    stand = np.zeros((len(units), board.count + 1), bool)
    for i, u in enumerate(units):
        reach = core.unit_reach(u["x"], u["y"], int(budget(u)))
        if reach is None:
            continue
        stand[i, :-1] = (reach[0] >= 0) & ~taken
        stand[i, board.at[u["x"], u["y"]]] = True
    return stand


def harm(units, others, hit):
    """expected damage of each unit's best weapon on each of the others, which are hit with the chances `hit`"""
    out = np.zeros((len(units), len(others)))
    for i, u in enumerate(units):
        for kind, count, damage, _, _ in u["attacks"]:
            out[i] = np.maximum(out[i], [count * damage * o["resistances"][kind] for o in others])
    return out * hit


def facts_of(core, raw, board, moved, side):
    """FACTS of the board of `core` for the side `side`, whose unit `moved` just walked"""
    hit = {i: float(f[STANDS_AT]) for i, f in zip(raw.unit_ids, raw.unit_feats)}
    units = [u for u in core.units_export() if u["side"] in (1, 2)]
    own, foe = [u for u in units if u["side"] == side], [u for u in units if u["side"] != side]
    m = next(i for i, u in enumerate(own) if u["id"] == moved)
    u = own[m]
    at = lambda us: np.array([board.at[v["x"], v["y"]] for v in us], dtype=int)
    taken = np.zeros(board.count, bool)
    taken[at(units)] = True
    on, off = at(own), at(foe)
    x, y = (np.array([v[k] for v in foe]) for k in ("x", "y"))
    if len(foe) == 0:
        return None
    hp_own, hp_foe = (np.array([v["current_hp"] for v in us], float) for us in (own, foe))
    gold_own, gold_foe = (np.array([v["cost"] for v in us], float) for us in (own, foe))
    lead = next((i for i, v in enumerate(own) if v["is_leader"]), None)
    foe_lead = next((i for i, v in enumerate(foe) if v["is_leader"]), None)
    foe_stand = strikes(core, board, foe, lambda v: v["max_moves"], taken)
    can = foe_stand[:, board.next[on]].any(2)                                   # which enemy can strike which own unit
    part = np.minimum((can * harm(foe, own, np.array([hit.get(v["id"], 0.5) for v in own]))).sum(0) / hp_own, 1.0)
    rest = np.arange(len(own)) != m
    ready = [v for v in own if not v["has_attacked"]]
    now = strikes(core, board, ready, lambda v: v["current_moves"], taken)[:, board.next[off]].any(2)
    hit_foe = np.array([hit.get(v["id"], 0.5) for v in foe])
    take = np.minimum((now * harm(ready, foe, hit_foe)).sum(0) / hp_foe, 1.0) if ready else np.zeros(len(foe))
    later_stand = strikes(core, board, own, lambda v: v["max_moves"], taken)
    later = later_stand[:, board.next[off]].any(2)
    owner = np.full(board.count, 0)
    for (a, b), s in owners(core).items():
        owner[board.at[a, b]] = s
    mine, theirs = board.village[owner[board.village] == side], board.village[owner[board.village] == 3 - side]
    other = board.village[owner[board.village] != side]
    here, near = board.at[u["x"], u["y"]], board.next[board.at[u["x"], u["y"]]]
    far = distance(u["x"], u["y"], x, y)
    return [hit.get(moved, 0.5), can[:, m].sum(), part[m], can[:, rest].sum(), (gold_own * part)[rest].sum() / 20,
            can[:, lead].sum() if lead is not None else 0, part[lead] if lead is not None else 0,
            np.isin(off, near).sum(), np.isin(on, near).sum(), len(mine), len(theirs), here in board.village,
            u["current_moves"] / max(u["max_moves"], 1), far.min(),
            distance(u["x"], u["y"], np.array([own[lead]["x"]]), np.array([own[lead]["y"]]))[0] if lead is not None else 0,
            far[foe_lead] if foe_lead is not None else 0, now.any(0).sum(), (gold_foe * take).sum() / 20,
            sum(now[i].sum() for i, v in enumerate(ready) if v["id"] == moved), later[m].sum(),
            later[:, foe_lead].sum() if foe_lead is not None else 0, foe_stand[:, mine].any(0).sum() if len(mine) else 0,
            later_stand[:, other].any(0).sum() if len(other) else 0, foe_stand[:, near].any(0).sum()]


def owners(core):
    got = core.village_owner_export()
    return got if isinstance(got, dict) else {(int(a), int(b)): int(s) for a, b, s in got}


def game(path, how):
    from tools.critic import ENCODING, CompactActions, compact_action, decisions_of, read_record, replayed
    from tools.wesnoth_sim import WesnothSim
    rec = read_record(path)
    decisions, rows, board = decisions_of(rec), [], None
    for i, cs in replayed(rec, decisions):
        d = decisions[i]
        like = [b for b in d.beside or () if b[1] == WALK and b[0] == d.action[0] and tuple(b[:4]) != tuple(d.action)]
        if d.action[1] != WALK or d.refused or not like:
            continue
        board = board or Board(cs.core)
        times = [1 + sum(b[4] for b in d.beside if tuple(b[:4]) == tuple(d.action)), *(b[4] for b in like)]
        actor, kind, target, weapon = np.array([d.action, *(b[:4] for b in like)], dtype=np.int32).T
        moves = CompactActions(actor=actor, kind=kind, target=target, weapon=weapon, prior=np.array(times))
        seen = cs.encode_raw(masks=False, **how, **ENCODING)
        sim, found = WesnothSim.on_core(cs.fork(), rec["scenario_id"]), []
        for k in range(len(times)):
            core, winner = sim.led_to(compact_action(moves, k, seen), f"{i} {k} 0")
            fork = core.fork()
            fork.core.set_globals({**fork.core.globals_export(), "fog_on": False})
            raw = fork.encode_raw(masks=False, **how, **ENCODING)
            found.append(None if winner is not None else facts_of(fork.core, raw, board, seen.unit_ids[d.action[0]], d.side))
        if any(f is None for f in found):
            continue
        rows += [(i, t, k == 0, f) for k, (t, f) in enumerate(zip(times, found))]
    return path.name.removesuffix(".game.jsonl.gz"), rows


def idle():
    import psutil
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if sys.platform == "win32" else 19)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--games", type=int, default=0)
    a = ap.parse_args()
    import torch
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    how = {"type_to_id": ck["unit_type_to_id"], "faction_to_id": ck["faction_to_id"], "unit_row_version": int(ck["unit_row_version"])}
    paths = sorted(p for d in a.folders for p in d.glob("*.game.jsonl.gz"))[:a.games or None]
    if a.jobs:
        with ProcessPoolExecutor(a.jobs, initializer=idle) as pool:
            got = list(pool.map(game, paths, [how] * len(paths), chunksize=4))
    else:
        got = [game(p, how) for p in paths]
    of = np.repeat(np.arange(len(got)), [len(r) for _, r in got])
    rows = [r for _, rs in got for r in rs]
    np.savez(a.out, names=np.array([n for n, _ in got]), game=of.astype(np.int32), index=np.array([r[0] for r in rows], np.int32),
             times=np.array([r[1] for r in rows], np.int16), played=np.array([r[2] for r in rows]),
             facts=np.array([r[3] for r in rows], np.float32))
    print(f"{len(got)} games, {sum(r[2] for r in rows)} walks, {len(rows)} boards", flush=True)


if __name__ == "__main__":
    main()
