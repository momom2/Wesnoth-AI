"""The attention's distance term in plain torch (wesnoth_ai/attention_distance.py):
the places' codes, the entry a pair reads, and a segment's bias.

Checked here: the codes' cube distance against the engine's formula on
every pair of a board; the entries that are shared (far pairs, a token
that stands nowhere); the bias's layout and its gradient to the table; and
the codes of a batch's stream rows.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import attention_distance as ad  # noqa: E402


def _codes(points) -> torch.Tensor:
    """The codes of tokens at `points`: (x, y), or None for a token that
    stands nowhere."""
    xs, ys = zip(*[p or (0, 0) for p in points])
    codes = ad.place_codes(np.array(xs), np.array(ys))
    codes[[p is None for p in points]] = ad.NO_PLACE_CODE
    return torch.from_numpy(codes)


def test_every_pair_of_a_board_reads_the_engines_distance():
    """A board of both parities of column and row, wider than it is tall:
    the entry of each pair is Wesnoth's distance_between."""
    points = list(itertools.product(range(13), range(11)))
    got = ad.pair_entries(_codes(points))
    want = torch.tensor([[ad.hex_distance(*a, *b) for b in points] for a in points])
    assert want.max() < ad.FAR, "premise: no pair of this board is far"
    assert torch.equal(got, want)
    # The six hexes around (4, 4), an even column, by the engine's layout:
    # an odd column's hexes sit half a hex lower.
    around = {(4, 3), (4, 5), (3, 3), (3, 4), (5, 3), (5, 4)}
    assert {p for p in points if ad.hex_distance(4, 4, *p) == 1} == around


def test_the_engines_formula_on_known_pairs():
    """Pairs worked by hand from src/map/location.cpp:546-564."""
    assert ad.hex_distance(0, 0, 0, 0) == 0
    assert ad.hex_distance(0, 0, 1, 0) == 1       # even to odd, same row: no penalty (a.y < b.y is false)
    assert ad.hex_distance(0, 0, 1, 1) == 2       # even to odd, a row down: the penalty
    assert ad.hex_distance(1, 1, 0, 0) == 2       # the same pair from its other end
    assert ad.hex_distance(1, 0, 0, 1) == 1       # odd to even, a row down: none
    assert ad.hex_distance(0, 0, 10, 0) == 10
    assert ad.hex_distance(0, 0, 0, 7) == 7
    assert ad.hex_distance(2, 3, 9, 20) == 21     # 7 columns over, 17 rows down: max(7, 17 + 1 + 3)


def test_far_pairs_share_an_entry_and_unplaced_tokens_have_their_own():
    points = [(0, 0), (0, ad.FAR - 1), (0, ad.FAR), (0, ad.FAR + 40), None, None]
    got = ad.pair_entries(_codes(points))
    assert got[0, 1] == ad.FAR - 1
    assert got[0, 2] == ad.FAR and got[0, 3] == ad.FAR and got[3, 0] == ad.FAR
    # A token that stands nowhere: every pair with it, itself included.
    assert (got[4] == ad.NO_PLACE).all() and (got[:, 5] == ad.NO_PLACE).all()
    assert got[4, 4] == ad.NO_PLACE
    assert got[0, 0] == 0
    assert ad.NO_PLACE == ad.DISTANCE_ENTRIES - 1 and ad.FAR == ad.NO_PLACE - 1
    assert torch.equal(got, got.T)


def test_the_codes_hold_signed_coordinates_and_no_place_has_the_code_of_none():
    from wesnoth_ai.encoder import MAX_MAP_SIZE
    xs, ys = np.array([0, 1, 49, 2]), np.array([0, 0, 0, 45])
    codes = ad.place_codes(xs, ys)
    assert codes.dtype == np.int32
    q, r, placed = ad._axial(torch.from_numpy(codes))
    assert q.tolist() == [0, 1, 49, 2]
    assert r.tolist() == [0, 0, -24, 44]         # r = y - floor(x / 2), negative on the top row's right
    assert placed.all()
    assert not ad._axial(torch.tensor([ad.NO_PLACE_CODE], dtype=torch.int32))[2].any()
    # Every place the encoder can embed has a code of its own, none of them the code of no place.
    board = np.array(list(itertools.product(range(MAX_MAP_SIZE), range(MAX_MAP_SIZE))))
    all_codes = ad.place_codes(board[:, 0], board[:, 1])
    assert len(set(all_codes.tolist())) == MAX_MAP_SIZE ** 2 and ad.NO_PLACE_CODE not in set(all_codes.tolist())
    with pytest.raises(ValueError, match="16 bits"):
        ad.place_codes(np.array([40000]), np.array([0]))
    # The device's expression is the host's.
    assert torch.equal(ad._codes(torch.from_numpy(board[:, 0]), torch.from_numpy(board[:, 1])).to(torch.int32),
                       torch.from_numpy(all_codes))


def test_a_segments_bias_is_the_tables_entry_for_each_pair_and_trains_the_table():
    torch.manual_seed(0)
    heads = 3
    table = torch.randn(heads, ad.DISTANCE_ENTRIES, requires_grad=True)
    codes = _codes([(2, 2), (3, 2), (9, 9), None])
    bias = ad.segment_bias(table, codes)
    assert bias.shape == (heads, 4, 4)
    d = ad.hex_distance(2, 2, 9, 9)
    for h in range(heads):
        assert bias[h, 0, 0] == table[h, 0] and bias[h, 0, 1] == table[h, 1]
        assert bias[h, 0, 2] == table[h, d] == bias[h, 2, 0]
        assert bias[h, 3, 1] == table[h, ad.NO_PLACE] == bias[h, 0, 3]
    # The gradient of a sum over pairs counts the pairs of each entry.
    weights = torch.arange(heads * 16, dtype=torch.float32).view(heads, 4, 4)
    (bias * weights).sum().backward()
    entries = ad.pair_entries(codes)
    for h in range(heads):
        for e in range(ad.DISTANCE_ENTRIES):
            assert table.grad[h, e] == weights[h][entries == e].sum()
    with pytest.raises(ValueError, match="entries"):
        ad.segment_bias(torch.zeros(heads, 8), codes)


def test_a_terms_segment_biases_follow_the_offsets_and_are_built_once():
    table = torch.randn(2, ad.DISTANCE_ENTRIES)
    codes = _codes([(0, 0), (5, 1), None, (7, 7), (7, 8)])
    term = ad.DistanceTerm(table, codes)
    biases = term.segment_biases([0, 3, 3, 5], torch.float32)        # an empty segment between the two
    assert [tuple(b.shape) for b in biases] == [(2, 3, 3), (2, 2, 2)]
    assert torch.equal(biases[0], ad.segment_bias(table, codes[:3]))
    assert torch.equal(biases[1], ad.segment_bias(table, codes[3:]))
    assert biases[1][0, 0, 1] == table[0, 1]                         # (7, 7) and (7, 8) are neighbours
    assert term.segment_biases([0, 3, 3, 5], torch.float32) is biases
    with pytest.raises(ValueError, match="int32"):
        ad.DistanceTerm(table, codes.to(torch.int64))


def test_stream_rows_and_a_states_tokens_get_their_places():
    """Hexes, units and sightings stand on their hex, and a recruit row
    where the core puts it (the leader's hex, or the hex of the unit whose
    options the rows are); the rows after the sightings stand nowhere."""
    hexes, units, sights = [(0, 0), (1, 0), (2, 5), (3, 1)], [(2, 5), (9, 9), (1, 0)], [(4, 4)]
    recruits = [(2, 5), (9, 9), (9, 9)]                  # the first sample's leader, then the second's
    as_arrays = lambda pts: tuple(np.array(c, dtype=np.int64) for c in zip(*pts))  # noqa: E731
    (hx, hy), (ux, uy), (sx, sy), (rx, ry) = (as_arrays(hexes), as_arrays(units), as_arrays(sights),
                                              as_arrays(recruits))
    positions = {"hex_xs": torch.from_numpy(hx), "hex_ys": torch.from_numpy(hy),
                 "unit_xs": torch.from_numpy(ux), "unit_ys": torch.from_numpy(uy),
                 "recruit_xs": torch.from_numpy(rx), "recruit_ys": torch.from_numpy(ry),
                 "sight_xs": torch.from_numpy(sx), "sight_ys": torch.from_numpy(sy)}
    # Two samples: (U, R, H) = (2, 1, 3) and (1, 2, 1); one sighting in the second; 5 rows after them.
    sizes, sightings = [(2, 1, 3), (1, 2, 1)], [0, 1]
    n_rows = 4 + 3 + 3 + 1 + 5
    got = ad.stream_places(positions, sizes, sightings, n_rows)
    want = _codes(hexes + units + recruits + sights + [None] * 5)
    assert got.dtype == torch.int32 and torch.equal(got, want)
    raw = SimpleNamespace(hex_xs=hx[:3], hex_ys=hy[:3], unit_xs=ux[:2], unit_ys=uy[:2],
                          recruit_xs=rx[:1], recruit_ys=ry[:1], sight_xs=sx, sight_ys=sy)
    assert torch.equal(torch.from_numpy(ad.state_places(raw)),
                       _codes(hexes[:3] + units[:2] + recruits[:1] + sights))
    raw.sight_xs = None                                               # an encoder without the sighting stream
    assert torch.equal(torch.from_numpy(ad.state_places(raw)), _codes(hexes[:3] + units[:2] + recruits[:1]))
