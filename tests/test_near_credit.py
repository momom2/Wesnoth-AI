"""What of a game's later events a walk is credited with (wesnoth_ai/near_credit.py)."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import game_core as gc  # noqa: E402
from wesnoth_ai.attention_distance import hex_distance  # noqa: E402
from wesnoth_ai.near_credit import NO_EVENT, hexes_apart, near_changes  # noqa: E402
from wesnoth_ai.server_priors import KIND_ATTACK, KIND_END_TURN, KIND_MOVE, KIND_RECRUIT  # noqa: E402


def test_the_distance_between_hexes_is_wesnoths():
    a, b = np.random.default_rng(0).integers(0, 40, (2, 500, 2))
    assert hexes_apart(a, b).tolist() == [hex_distance(*p, *q) for p, q in zip(a.tolist(), b.tolist())]


def test_a_walk_is_credited_with_its_unit_and_its_neighbourhood():
    rng, n, lam, radius = np.random.default_rng(1), 80, 0.8, 3
    events = np.concatenate([rng.integers(-1, 6, (n, 2)), rng.integers(0, 12, (n, 4))], axis=1)
    events[rng.random(n) < 0.2] = NO_EVENT                                      # ends of turns
    walks, changes, counted = [i for i in range(n) if events[i, 0] >= 0], rng.normal(size=n), Counter()
    want = []
    for i in walks:
        unit, x, y = events[i, 0], events[i, 2], events[i, 3]
        total = 0.0
        for k in range(i, n):
            its = unit in events[k, :2]
            near = events[k, 2] >= 0 and min(hex_distance(x, y, *events[k, 2:4]), hex_distance(x, y, *events[k, 4:])) <= radius
            counted[its, near] += 1
            total += lam ** (k - i) * changes[k] if its or near else 0.0
        want.append(total)
    assert min(counted[a, b] for a in (False, True) for b in (False, True)) > 20
    assert near_changes(changes, events, walks, lam, radius) == pytest.approx(want, abs=1e-12)
    # A unit that no order names is not the same as the next one that none names.
    nobody = np.array([(-1, -1, 0, 0, 1, 0), (-1, -1, 30, 30, 30, 30)])
    assert near_changes(np.array([1.0, 1.0]), nobody, [0], lam, radius) == [1.0]


@pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
def test_the_events_of_a_game_follow_each_unit():
    """A unit keeps its number wherever it goes, and is found where its last walk went."""
    from helpers.pg_games import played_games
    from tools.pg_positions import positions_of, read_record
    games, kinds, again = played_games(), Counter(), 0
    for path in games.records.values():
        rec = read_record(path)
        positions = sorted((p for side in positions_of(rec, games.encoder.unit_type_to_id, games.encoder.faction_to_id).sides.values()
                            for p in side), key=lambda p: p.index)
        ways, sides = {}, {}
        for p, d in zip(positions, rec["decisions"]):
            if d["refused"]:
                assert p.event == NO_EVENT
                continue
            command, (unit, struck, *places) = rec["commands"][d["cmd"]], p.event
            kinds[p.action[1]] += 1
            if p.action[1] == KIND_MOVE:
                xs, ys = command[1:3]
                assert places == [xs[0], ys[0], xs[-1], ys[-1]] and struck == -1
            elif p.action[1] == KIND_ATTACK:
                assert places == list(command[1:5]) and sides.get(struck) != d["side"]         # the scenario's own are of neither side
            elif p.action[1] == KIND_END_TURN:
                assert p.event == NO_EVENT
            elif command[0] == "recruit":
                assert p.event == (-1, -1, *command[2:4], *command[2:4])
            for who, at in ((unit, tuple(places[:2])), (struck, tuple(places[2:]))):
                if who >= 0:
                    again += who in ways
                    assert at in ways.get(who, {at})
                    ways[who] = {at}
            assert unit < 0 or sides.setdefault(unit, d["side"]) == d["side"]
            if p.action[1] == KIND_MOVE:
                ways[unit] = set(zip(*command[1:3]))                            # it may have been stopped on its way
    assert again > 10 and min(kinds[k] for k in (KIND_ATTACK, KIND_MOVE, KIND_RECRUIT, KIND_END_TURN)) > 0
