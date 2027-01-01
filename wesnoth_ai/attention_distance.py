"""The attention's distance term (docs/large_network_prereg_20261204.md,
"What is built", item 2; the user's choice of 2026-12-04 for the sixth
weakness of the play).

For each pair of tokens, a learned number per attention head is added to
the pair's attention score before the softmax. The number is looked up by
the distance in hexes between the two tokens' places on the board. A pair
in which either token stands nowhere reads one entry of its own. It is the
relative-position term of Graphormer's spatial encoding (Ying et al., "Do
Transformers Really Perform Bad for Graph Representation?", 2021, section
3.1.2): a scalar per head indexed by the distance, one table shared by
every layer, here with the board's hex distance as the distance.

The table is [heads, DISTANCE_ENTRIES] and starts at zero, so a network
with the term begins as the same network without it.

Which tokens stand on the board (the user's ruling of 2026-12-07:
"Recruit should always be located, and advancement too."):
- a hex token, a unit token and a sighting token, each on its hex;
- a row of the recruit stream, where its own position embedding already
  puts it (the core's `recruit_xs`, `recruit_ys`): a recruit option on
  the hex of the side's leader, who recruits it, and an advancement
  option on the hex of the unit that waits for the choice. A side with
  no leader on the board has its recruit rows at (0, 0), as in the
  embedding.

The memory tokens, the global token and the end-of-turn token stand
nowhere.

This module is the term's definition in plain torch: the places' codes,
the pair's entry, and the bias matrix of one segment. The packed trunk's
reference attention uses it as is (packed_trunk._segment_sdpa); the RX
6600's kernels compute the same entry from the same codes
(wesnoth_ai/hip_distance.py) and are checked against it.

Hex distance. Wesnoth's `distance_between` (src/map/location.cpp:546-564
at 1.18.4) on its internal, 0-indexed locations, which are this code's
(x, y):

    hdistance = |a.x - b.x|
    vpenalty  = 1 if (a.x even and b.x odd and a.y < b.y)
                  or (b.x even and a.x odd and b.y < a.y) else 0
    distance  = max(hdistance, |a.y - b.y| + vpenalty + hdistance / 2)

It equals the cube distance max(|dq|, |dr|, |dq + dr|) of the axial
coordinates q = x, r = y - floor(x / 2) (`hex_distance` below is the
engine's formula, and tests/test_attention_distance.py checks the two
against each other on every pair of a board).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from wesnoth_ai.board_turn import on_the_grid

# The table's entries a head. Distances 0 to FAR - 1 have an entry each,
# FAR hexes or more share one, and NO_PLACE is the pair in which a token
# stands nowhere. 64 covers the Ladder pool but for its two largest boards:
# the farthest hexes are 68 apart on Arcanclave Citadel and 63 on Aethermaw,
# and at most 51 on the other 19 maps (their boards with the border,
# 2026-12-04).
DISTANCE_ENTRIES = 64
FAR = 62
NO_PLACE = 63
# A place's code is one int32: the axial q in its low 16 bits and r in its
# high 16 bits, both signed (the encoder's coordinates are below its
# MAX_MAP_SIZE, 128). A token that stands nowhere has this code, which no
# place of such a board has.
NO_PLACE_CODE = -2 ** 31


def hex_distance(ax: int, ay: int, bx: int, by: int) -> int:
    """Wesnoth's distance_between on 0-indexed (x, y) (module docstring)."""
    hdistance = abs(ax - bx)
    vpenalty = 1 if ((ax % 2 == 0 and bx % 2 == 1 and ay < by)
                     or (bx % 2 == 0 and ax % 2 == 1 and by < ay)) else 0
    return max(hdistance, abs(ay - by) + vpenalty + hdistance // 2)


def _codes(xs, ys):
    """The codes of 0-indexed (xs, ys), int64 arrays or tensors: r in the
    high half, q in the low 16 bits. `>>` floors, and r's sign carries."""
    xs, ys = on_the_grid(xs), on_the_grid(ys)
    return ((ys - (xs >> 1)) << 16) | (xs & 0xFFFF)


def place_codes(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """The codes of tokens at 0-indexed (xs, ys) on the host, int32."""
    xs = np.asarray(xs, dtype=np.int64)
    ys = np.asarray(ys, dtype=np.int64)
    if xs.size and max(np.abs(xs).max(), np.abs(ys - (xs >> 1)).max()) >= 2 ** 15:
        raise ValueError("a place outside the codes' 16 bits a coordinate")
    return _codes(xs, ys).astype(np.int32)


def state_places(raw) -> np.ndarray:
    """The codes of one state's tokens in stream order (its hexes, units,
    recruit rows and sightings), int32 on the host, from its RawEncoded."""
    parts = [place_codes(raw.hex_xs, raw.hex_ys), place_codes(raw.unit_xs, raw.unit_ys),
             place_codes(raw.recruit_xs, raw.recruit_ys)]
    if getattr(raw, "sight_xs", None) is not None:
        parts.append(place_codes(raw.sight_xs, raw.sight_ys))
    return np.concatenate(parts)


def stream_places(positions: Dict[str, torch.Tensor], sizes: Sequence[Tuple[int, int, int]],
                  sighting_counts: Optional[Sequence[int]], n_rows: int) -> torch.Tensor:
    """The codes of a batch's stream rows (packed_trunk.EmbeddedStreams'
    order: every sample's hexes, then the units, the recruit rows, the
    sightings, and after them rows that stand nowhere), int32 [n_rows] on
    the device, from the staged batch's position fields (`hex_xs`, `hex_ys`,
    `unit_xs`, `unit_ys`, `recruit_xs`, `recruit_ys`, `sight_xs`,
    `sight_ys`; int64) and the per-sample sizes (U_b, R_b, H_b)."""
    n_hex, n_unit, n_recruit = (sum(s[i] for s in sizes) for i in (2, 0, 1))
    out = torch.full((n_rows,), NO_PLACE_CODE, dtype=torch.int32, device=positions["hex_xs"].device)
    if n_hex:
        out[:n_hex] = _codes(positions["hex_xs"], positions["hex_ys"])
    if n_unit:
        out[n_hex:n_hex + n_unit] = _codes(positions["unit_xs"], positions["unit_ys"])
    if n_recruit:
        r0 = n_hex + n_unit
        out[r0:r0 + n_recruit] = _codes(positions["recruit_xs"], positions["recruit_ys"])
    n_sighting = sum(sighting_counts or ())
    if n_sighting:
        s0 = n_hex + n_unit + n_recruit
        out[s0:s0 + n_sighting] = _codes(positions["sight_xs"], positions["sight_ys"])
    return out


def _axial(codes: torch.Tensor):
    """(q, r, placed) of int32 codes, as int64 tensors and a bool one."""
    c = codes.to(torch.int64)
    q = ((c & 0xFFFF) ^ 0x8000) - 0x8000     # the low 16 bits, sign-extended
    r = c >> 16                              # the high 16 bits (the shift keeps the sign)
    return q, r, c != NO_PLACE_CODE


def pair_entries(codes: torch.Tensor) -> torch.Tensor:
    """The table entry of every pair of one segment's tokens: [n, n] int64
    from the tokens' codes [n]."""
    q, r, placed = _axial(codes)
    dq = q[:, None] - q[None, :]
    dr = r[:, None] - r[None, :]
    distance = torch.maximum(torch.maximum(dq.abs(), dr.abs()), (dq + dr).abs()).clamp_(max=FAR)
    both = placed[:, None] & placed[None, :]
    return torch.where(both, distance, torch.full_like(distance, NO_PLACE))


def segment_bias(table: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """The term of one segment: [heads, n, n], the number added to the score
    of query i and key j at [h, i, j], from the table [heads,
    DISTANCE_ENTRIES] and the tokens' codes [n]. Differentiable in the
    table."""
    if table.shape[-1] != DISTANCE_ENTRIES:
        raise ValueError(f"a distance table of {table.shape[-1]} entries a head: {DISTANCE_ENTRIES}")
    return table[:, pair_entries(codes)]


class DistanceTerm:
    """One forward's distance term: the table [heads, DISTANCE_ENTRIES] and
    the packed tokens' codes (int32 [total]). One table serves every layer,
    so what a layer's attention builds from the two is kept for the
    others: the reference attention's bias of each segment
    (`segment_biases`), and whatever a kernel keeps in `cache`."""

    def __init__(self, table: torch.Tensor, places: torch.Tensor):
        if places.dtype != torch.int32 or places.dim() != 1:
            raise ValueError(f"the packed tokens' codes are int32 [total], got {places.dtype} {tuple(places.shape)}")
        self.table = table
        self.places = places
        self.cache: Dict[str, object] = {}

    def segment_biases(self, cu_host: Sequence[int], dtype: torch.dtype) -> List[torch.Tensor]:
        """`segment_bias` of every non-empty segment in `dtype`, in order,
        for the offsets `cu_host` of the packed layout."""
        key = ("segments", dtype)
        if key not in self.cache:
            self.cache[key] = [segment_bias(self.table, self.places[lo:hi]).to(dtype)
                               for lo, hi in zip(cu_host[:-1], cu_host[1:]) if hi > lo]
        return self.cache[key]
