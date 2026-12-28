"""How far the copy is from its teacher on the copy's own games, against how far it is on the teacher's (README.md).

    read_states.py OUT --laws DIR --vocab pi.pt --set own GAMES --set teacher GAMES

DIR holds, for each set, `<set>_teacher` and `<set>_student`: the two networks' whole laws at every decision of the
same game-sides (tools/turn_laws.py). One line a decision in OUT/<set>.npz; OUT/result.json has the means.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.pg_game_pass import game_records  # noqa: E402
from tools.pg_positions import positions_of, read_record  # noqa: E402
from tools.turn_data import read_laws  # noqa: E402
from wesnoth_ai.law_loss import choices_of, law_fits  # noqa: E402
from wesnoth_ai.server_priors import KIND_ATTACK, KIND_MOVE, KIND_RECRUIT  # noqa: E402

COLUMNS = ("turn", "place", "kl", "kl_back", "entropy_teacher", "entropy_student", "kl_actor", "kl_target", "kl_value")
TURNS = ((1, 5), (6, 10), (11, 20), (21, 999))


def entries(choices):
    """Per legal entry of each factor, the entry it hangs from: of a type its actor's, of a target its actor's and
    its type's (-1: a recruit has none), of a weapon its target's; in the order of law_loss.Law."""
    actor_at = np.cumsum(choices.actor_ok.astype(np.int64)) - 1
    a, kind = np.nonzero(choices.type_ok)
    type_at = np.full(choices.type_ok.shape, -1, dtype=np.int64)
    type_at[a, kind] = np.arange(len(a))
    row, hexes = np.nonzero(np.unpackbits(choices.row_bits, axis=1))
    of_kind = choices.row_kind[row]
    target_type = np.where(of_kind == KIND_RECRUIT, -1, type_at[choices.row_actor[row], np.minimum(of_kind, KIND_MOVE)])
    # The hits are the attack rows' legal targets, row after row, and the attack rows come first.
    n_hits = int((of_kind == KIND_ATTACK).sum())
    assert n_hits == len(choices.hit_row) and np.array_equal(row[:n_hits], choices.hit_row)
    return actor_at[a], actor_at[choices.row_actor[row]], target_type, np.repeat(np.arange(n_hits), choices.hit_weapons)


def joint(law, of):
    """Each factor's entries as log probabilities of having come that far, and the entries' own."""
    type_actor, target_actor, target_type, weapon_target = of
    own = [np.asarray(getattr(law, f), dtype=np.float64) for f in ("actor", "type", "target", "weapon")]
    actor, kind, target, weapon = own
    kinds = np.append(kind, 0.0)                               # -1: a recruit, whose row has no type
    j_type = actor[type_actor] + kind
    j_target = actor[target_actor] + kinds[target_type] + target
    return [actor, j_type, j_target, j_target[weapon_target] + weapon], own


def reading(p, q, choices):
    """(KL(p || q), KL(q || p), the two entropies, the actor's part of the first, the target's) of one decision."""
    of = entries(choices)
    (jp, op), (jq, oq) = joint(p, of), joint(q, of)
    parts = [float((np.exp(j) * (a - b)).sum()) for j, a, b in zip(jp, op, oq)]
    back = sum(float((np.exp(j) * (b - a)).sum()) for j, a, b in zip(jq, op, oq))
    entropies = [-sum(float((np.exp(j) * a).sum()) for j, a in zip(*x)) for x in ((jp, op), (jq, oq))]
    return (sum(parts), back, *entropies, parts[0], parts[2])


def read_set(name, games, laws, vocab):
    records = game_records([games])
    lines, sides = [], []
    for path in sorted((laws / f"{name}_teacher").glob("*.npz")):
        other = laws / f"{name}_student" / path.name
        if not other.exists():
            continue
        game, side = path.name[:-len(".npz")].rsplit(".s", 1)
        ps = positions_of(read_record(records[game]), vocab["unit_type_to_id"], vocab["faction_to_id"], game=game,
                          verify=False, unit_row_version=int(vocab.get("unit_row_version", 1))).sides[int(side)]
        teacher, student = read_laws(path), read_laws(other)
        assert len(teacher) == len(student) == len(ps)
        turn = place = None
        for pos, p, q in zip(ps, teacher, student):
            place = place + 1 if pos.turn == turn else 0
            turn = pos.turn
            c = choices_of(pos.masks)
            assert law_fits(p, c) and law_fits(q, c)
            v = np.asarray(p.value, dtype=np.float64), np.asarray(q.value, dtype=np.float64)
            lines.append((turn, place, *reading(p, q, c), float((np.exp(v[0]) * (v[0] - v[1])).sum())))
            sides.append(game)
    return np.array(lines), np.array(sides)


def mean_of(x, games, column, weights=None):
    """(the mean over the decisions, its standard error over the games drawn again); `weights`: the share of each
    span of turns, in place of the set's own."""
    names, at = np.unique(games, return_inverse=True)
    span = np.zeros(len(x), dtype=np.int64) if weights is None else np.searchsorted([hi for _, hi in TURNS], x[:, 0])
    k = 1 if weights is None else len(TURNS)
    weights = np.ones(1) if weights is None else weights
    total, count = np.zeros((len(names), k)), np.zeros((len(names), k))
    np.add.at(total, (at, span), x[:, COLUMNS.index(column)])
    np.add.at(count, (at, span), 1)
    draws = np.random.default_rng(0).integers(0, len(names), (2000, len(names)))

    def value(t, c):
        return (weights * t / np.maximum(c, 1)).sum(-1)
    return float(value(total.sum(0), count.sum(0))), float(value(total[draws].sum(1), count[draws].sum(1)).std())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--laws", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True, help="a checkpoint of either network")
    ap.add_argument("--set", nargs=2, action="append", required=True, metavar=("NAME", "GAMES"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    vocab = torch.load(args.vocab, map_location="cpu", weights_only=True, mmap=True)
    read = {}
    for name, games in args.set:
        read[name] = read_set(name, Path(games), args.laws, vocab)
        np.savez(args.out / f"{name}.npz", x=read[name][0], games=read[name][1], columns=np.array(COLUMNS))
    first = read[args.set[0][0]][0]                            # the spans of turns are weighed as the first set has them
    share = np.array([np.mean((first[:, 0] >= lo) & (first[:, 0] <= hi)) for lo, hi in TURNS])
    result = {"share_of_turns": dict(zip(map(str, TURNS), share.round(3).tolist()))}
    for name, (x, games) in read.items():
        r = {"decisions": len(x), "games": len(set(games))}
        for c in COLUMNS[2:]:
            r[c] = [round(v, 4) for v in mean_of(x, games, c)]
        r["kl, the turns weighed as the first set's"] = [round(v, 4) for v in mean_of(x, games, "kl", share)]
        for lo, hi in TURNS:
            on = (x[:, 0] >= lo) & (x[:, 0] <= hi)
            if on.any():
                r[f"kl, turns {lo} to {hi}"] = [round(v, 4) for v in mean_of(x[on], games[on], "kl")]
        for lo, hi in ((0, 0), (1, 3), (4, 8), (9, 999)):
            on = (x[:, 1] >= lo) & (x[:, 1] <= hi)
            if on.any():
                r[f"kl, decisions {lo + 1} to {hi + 1} of a turn"] = [round(v, 4) for v in mean_of(x[on], games[on], "kl")]
        result[name] = r
        print(name, json.dumps(r, indent=1), flush=True)
    (args.out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
