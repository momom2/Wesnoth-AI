"""What a decision adds to its turn's rows, found quickly, is what the plain definitions say (wesnoth_ai/turn_rows.py)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wesnoth_ai import turn_rows as tr  # noqa: E402


def _distance(ax, ay, bx, by):
    """Between two hexes, the odd columns half a hex lower: in cube coordinates."""
    az, bz = ay - ax // 2, by - bx // 2
    return max(abs(ax - bx), abs(az - bz), abs(ax + az - bx - bz))


@pytest.mark.parametrize("radius", [0, 1, 2, 5])
def test_the_hexes_near_a_place_are_those_within_the_radius(radius):
    """On boards with holes in them, at the corners of the largest board too."""
    rng = np.random.default_rng(radius)
    for corner in (0, tr._SPAN - 14):
        xs, ys = (corner + np.stack(np.meshgrid(np.arange(14), np.arange(14)), -1).reshape(-1, 2)[rng.permutation(196)[:150]].T)
        places = corner + rng.integers(0, 14, size=(2, rng.integers(1, 6)))
        got = tr._near(xs.astype(np.int16), ys.astype(np.int16), places[1] * tr._SPAN + places[0], radius)
        want = [any(_distance(int(x), int(y), int(a), int(b)) <= radius for a, b in places.T) for x, y in zip(xs, ys)]
        assert got.tolist() == want and 0 < sum(want) < len(want)
    assert not tr._near(xs, ys, np.zeros(0, dtype=np.int64), radius).any() and not tr._near(xs, ys, places[1], -1).any()


def test_the_places_where_a_unit_row_changed_came_or_went():
    def board(units):
        at = np.array([u[:2] for u in units]).reshape(-1, 2)
        return SimpleNamespace(unit_xs=at[:, 0], unit_ys=at[:, 1], unit_type_ids=np.array([u[2] for u in units]),
                               unit_side_ids=np.zeros(len(units), np.int64), unit_feats=np.array([[u[3], 1.0] for u in units]))

    before, after = board([(3, 4, 1, 0.5), (127, 127, 2, 1.0), (9, 9, 3, 1.0)]), board([(0, 0, 1, 0.5), (3, 4, 1, 0.5), (9, 9, 3, 0.9)])
    places = tr._changed_places(before, after)
    assert sorted(places.tolist()) == sorted(y * tr._SPAN + x for x, y in ((0, 0), (9, 9), (127, 127)))
    keys, others = np.array([5, 2, 9, 7]), np.array([9, 5, 1])
    assert tr._not_among(keys, others).tolist() == [2, 7] and len(tr._not_among(keys[:0], others)) == 0
