"""When and how a match's games are won and lost (docs/small_main_prereg_20261229.md, "The quick win").

    python where_won.py take OUT.npz GAMES_DIR     both sides' material (cost by hit points), units, gold and villages at the
                                                   start of each of the candidate's turns (the processor, half a minute for 800 games)
    python where_won.py read NAME=OUT.npz ...      of all games the share won and lost by the turn they end; the winner's lead
                                                   two turns before the end; and, turn by turn, what the games going on won
                                                   beyond what their material says (a logistic fit over all matches named)
"""
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

TURNS = 30
ENDS = ((1, 12), (13, 18), (19, 999))
LEADS = ((-9.0, 0.0), (0.0, 0.3), (0.3, 0.8), (0.8, 9.0))       # log ratio of the material: behind, up to 1.35 and 2.2 times, more


def walk(path):
    """(the candidate won, its turns, [turn, (own and their material, units, gold, villages)]) of a game's record."""
    import psutil

    from tools import game_record
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if sys.platform == "win32" else 19)
    record = json.loads(gzip.open(path, "rt", encoding="utf-8").read())
    result = json.loads(Path(str(path).replace(".game.jsonl.gz", ".json")).read_text(encoding="utf-8"))
    mine, rows, turn = int(result["side_a"]), np.full((TURNS, 8), np.nan), 0
    for _, state, command in game_record.walk_core(record, verify=False):
        if command[0] != "init_side" or int(command[1]) != mine:
            continue
        if turn < TURNS:
            row = np.zeros(8)
            for side, (_, _, gold, _, villages, _) in enumerate(state.core.sides_export(), 1):
                row[4 + (side != mine)], row[6 + (side != mine)] = gold, villages
            for u in state.core.units_export():
                if u["side"] in (1, 2):
                    row[int(u["side"] != mine)] += u["cost"] * min(1.0, u["current_hp"] / max(1, u["max_hp"]))
                    row[2 + (u["side"] != mine)] += 1
            rows[turn] = row
        turn += 1
    return result["outcome_a"] == "win", turn, rows


def take(out, folder):
    with ProcessPoolExecutor(3) as pool:
        games = list(pool.map(walk, sorted(Path(folder).glob("*.game.jsonl.gz")), chunksize=10))
    won, turns, rows = zip(*games)
    np.savez(out, won=np.array(won, float), turns=np.array(turns), rows=np.array(rows))
    print(len(games), "games")


def lead_at(rows, turn):
    """The log ratio of own to their material at the candidate's turn `turn` (from 0), nan where the game was over."""
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.log(rows[:, turn, 0] / rows[:, turn, 1])
    return np.where(np.isfinite(x), x, np.nan)


def share(mask):
    p = mask.mean()
    return f"{100 * p:4.1f} +- {100 * (p * (1 - p) / len(mask)) ** 0.5:3.1f}"


def expected(x, y):
    """The chance to win by the lead: a logistic fit on x and x |x|."""
    a, b = np.stack([np.ones_like(x), x, x * np.abs(x)], 1), np.zeros(3)
    for _ in range(30):
        p = 1 / (1 + np.exp(-a @ b))
        b += np.linalg.solve((a * (p * (1 - p))[:, None]).T @ a + 1e-6 * np.eye(3), a.T @ (y - p))
    return 1 / (1 + np.exp(-a @ b))


def read(named):
    games = {name: np.load(path) for name, path in (n.split("=", 1) for n in named)}
    for name, g in games.items():
        won, turns, rows = g["won"], g["turns"], g["rows"]
        last = np.array([lead_at(rows[i:i + 1], max(min(int(t), TURNS) - 2, 0))[0] for i, t in enumerate(turns)])
        print(f"{name}: {int(won.sum())} of {len(won)} won")
        for word, w in (("won", 1.0), ("lost", 0.0)):
            by_turn = " | ".join(share((won == w) & (turns >= a) & (turns <= b)) for a, b in ENDS)
            by_lead = " | ".join(share((won == w) & ((last if w else -last) > a) & ((last if w else -last) <= b)) for a, b in LEADS)
            print(f"  {word:4s} by turn 12 | 13 to 18 | later: {by_turn} %; the winner behind | up to 1.35 times | 2.2 | more: {by_lead} %")
    for turn in (3, 5, 7, 9, 11, 13, 16, 20):
        x = {name: lead_at(g["rows"], turn - 1) for name, g in games.items()}
        on = {name: ~np.isnan(v) for name, v in x.items()}
        p = expected(np.concatenate([x[n][on[n]] for n in games]), np.concatenate([games[n]["won"][on[n]] for n in games]))
        line, at = [], 0
        for name, g in games.items():
            n = int(on[name].sum())
            over = g["won"][on[name]] - p[at:at + n]
            at += n
            line.append(f"{name} {n} going on, lead {x[name][on[name]].mean():+.3f}, won {100 * over.mean():+.1f} +- "
                        f"{100 * over.std() / n ** 0.5:.1f} points more than that says")
        print(f"turn {turn:2d}: " + "; ".join(line))


if __name__ == "__main__":
    if sys.argv[1] == "take":
        take(sys.argv[2], sys.argv[3])
    else:
        read(sys.argv[2:])
