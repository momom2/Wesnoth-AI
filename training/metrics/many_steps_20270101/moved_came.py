"""What a change of a network is worth on stored games that it has not learned from.

    python moved_came.py MOVED.npz GAMES_DIR[,DIR ...]=WORDS.npz [--base START] [--player NAME]
        [--like JUDGE.npz] [--kl KL.json] [--clip 5]

MOVED.npz is moved_to.py's: the log probabilities that networks give the games' moves, those
played and those drawn beside them. For each network but the base:

- **by what came**, over the move played at every decision: the change of its chance from the
  base's over the chance at which it was drawn (the record's `logp`), times its return (by the
  words of WORDS.npz and each lambda) less the word before it. So a move that the base has all but
  given up counts for nothing, where a ratio to the base's own chance would count it a thousandfold.
- **by a judge's words** (--like), over the nine like draws of a decision: the change of each one's
  chance times its word less the nine's mean, over eight. This needs the network that played the
  games among those in MOVED.npz (--player); without it, to first order, the change of the log.

With --player only the sides count that it played, told by its own chances: games against past selves
hold sides in which another network drew the moves and made the states.

Each ratio is at most --clip. Elo a side, errors over games; with --kl (part_kl.py's file) also a
root of a nat. Run from the repository's root.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "training/metrics/lesson_truth_20261230")
ELO = 347.4355855  # a side whose results move from 0 by 1 (they run from -1 to 1), near even
LAMBDAS = (0.0, 0.5, 0.87, 0.95, 0.98, 0.99, 1.0)
KINDS = ("fights", "walks", "recruits", "ends")
SUFFIX = ".game.jsonl.gz"


def bare(name):
    return Path(str(name)).name.removesuffix(SUFFIX)


def logged(folders, names):
    """{game: the log probability at which each of its decisions was drawn}."""
    got = {}
    for folder in folders:
        for path in Path(folder).glob("*" + SUFFIX):
            if bare(path) in names:
                with gzip.open(path, "rt", encoding="utf-8") as g:
                    got[bare(path)] = [d["logp"] for d in json.load(g)["decisions"]]
    return got


def main():
    import completed
    from results_told import ahead

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("moved", type=Path)
    ap.add_argument("games")
    ap.add_argument("--base", default="START")
    ap.add_argument("--player")
    ap.add_argument("--like", type=Path)
    ap.add_argument("--kl", type=Path)
    ap.add_argument("--clip", type=float, default=5.0)
    a = ap.parse_args()
    kls = json.loads(a.kl.read_text(encoding="utf-8")) if a.kl else {}
    with np.load(a.moved) as g:
        m = {k: g[k] for k in g.files}
    f, played, drawn, stop, _ = completed.read(a.games)
    sign = np.where(f["side"] == 1, 1.0, -1.0)
    t, count = ahead(f, stop, LAMBDAS) * sign, len(played)
    number = {bare(n): i for i, n in enumerate(f["names"])}
    first = np.searchsorted(f["game"], np.arange(len(f["names"])))
    of = np.array([number[bare(n)] for n in m["names"]])
    games, sides = len(of), 2 * len(of)
    row_of = first[of[m["game"]]] + m["index"]  # the decision of every move in MOVED
    own = m["place"] == 0
    dec, game = row_of[own], m["game"][own]
    said = logged(a.games.partition("=")[0].split(","), {bare(n) for n in m["names"]})
    drew = np.array(
        [said[bare(m["names"][g])][i] for g, i in zip(game, m["index"][own])], float
    )
    its = np.ones(2 * games, bool)
    if a.player:
        side = 2 * game + (m["side"][own] == 2)
        apart = np.bincount(side, np.abs(m[a.player][own] - drew), 2 * games)
        its = apart < 0.05 * np.bincount(side, minlength=2 * games)
    its_moves = its[2 * m["game"] + (m["side"] == 2)]
    mine, sides = its_moves[own], int(its.sum())
    nets = [n for n in m if n not in ("names", "game", "side", "index", "place", a.base)]

    def elo(x, group=game, on=None):
        """A sum over decisions, a side: (Elo, its error over games)."""
        by = np.bincount(group if on is None else group[on], x if on is None else x[on], games)
        return ELO * by.sum() / sides, ELO * by.std() * games**0.5 / sides

    def ratio(net):
        return np.minimum(np.exp(m[net][own].astype(float) - drew), a.clip)

    print(f"{games} games, {sides} sides, {mine.sum() / sides:.0f} decisions a side; lambda", *LAMBDAS)
    print(
        f"{a.base} against the law that played: KL {(drew - m[a.base][own])[mine].mean():.4f}, "
        f"mean ratio {ratio(a.base)[mine].mean():.4f}"
    )
    for net in nets:
        root = kls[net]["kl"] ** 0.5 if net in kls else None
        change = ratio(net) - ratio(a.base)
        change -= change[mine].mean()
        print(f"{net}: mean ratio {ratio(net)[mine].mean():.4f}")
        kinds = [(k, mine & (played[dec, 1] == i)) for i, k in enumerate(KINDS)]
        for label, on in [("all", mine), *kinds]:
            cells = [elo(change * x[dec], on=on) for x in t]
            print(f"  {label:9s}", *(f"{x:+6.1f} ± {e:4.1f} " for x, e in cells))
            if label == "all" and root:
                print(
                    f"   a root nat (KL {root * root:.4f})",
                    *(f"{x / root:+5.0f} ± {e / root:3.0f} " for x, e in cells),
                )
    if a.like is None:
        return
    with np.load(a.like) as g:
        if [bare(n) for n in g["names"]] != [bare(n) for n in f["names"]]:
            raise ValueError("the judge read other games")
        after, beside = g["after"].astype(float), g["beside"].astype(float)
    row = np.searchsorted(drawn[:, 0], np.arange(count))[row_of] + m["place"].astype(int) - 1
    row[own] = 0
    often = np.where(own, 1.0, drawn[row, 5])
    q = np.where(own, after[row_of], beside[row]) * sign[row_of]
    last = np.append(np.diff(f["game"]) != 0, True)  # the word after it is the result
    use = ((np.bincount(row_of, often, count) == 9) & ~last)[row_of] & its_moves
    lead = q - (np.bincount(row_of, often * q, count) / 9)[row_of]
    how = f"chances over {a.player}'s" if a.player else "to first order"
    print(f"like moves by the judge's words, {how}:")
    for net in nets:
        if a.player:
            over = [np.exp(m[n].astype(float) - m[a.player]) for n in (net, a.base)]
            change = np.minimum(over[0], a.clip) - np.minimum(over[1], a.clip)
        else:
            change = m[net].astype(float) - m[a.base]
        x, e = elo(often * change * lead / 8, group=m["game"], on=use)
        root = kls[net]["kl"] ** 0.5 if net in kls else None
        print(f"  {net:9s} {x:+6.1f} ± {e:4.1f}", f"{x / root:+5.0f} a root nat" if root else "")


if __name__ == "__main__":
    main()
