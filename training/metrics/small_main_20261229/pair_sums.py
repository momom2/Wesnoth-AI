"""The loss's gradient in the attention's scores, added up by what the pair of rows is: the gradients of tables that the network does
not have (new_parts.py), and what the tables ask about: where the rows stand, and which hexes a unit can move to.

    python pair_sums.py             checks the kernel on the processor against torch (tests/host_kernels.py)

For a query row i and a key row j that counts for it, dS_ij = P_ij (dO_i . v_j - dO_i . O_i) is that gradient (wesnoth_ai/hip_turns.py);
the kernel adds it up a head and block. FINE entries tell the pair by its rows and by the way from one hex to the other: the query a hex
or not, the key a hex, a unit or another, times 64: the 49 offsets of 3 hexes or less in each coordinate, the distances from 4 on (17
and more together), and the pairs with a row that stands nowhere. PAIRS entries tell what a unit can do: whether it can move to the
other row's hex or only strike at it from a hex it can move to, for a unit that reads a hex, for a hex that a unit's row is read by,
and for units of two sides.
"""
import sys
from pathlib import Path
from typing import Dict, NamedTuple, Sequence, Tuple

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(TREE), str(TREE / "tools"), str(TREE / "tests")]
import tools.pg_positions as pg_positions  # noqa: E402
from wesnoth_ai import hip_distance, hip_turns  # noqa: E402
from wesnoth_ai.attention_distance import NO_PLACE_CODE, place_codes  # noqa: E402
from wesnoth_ai.encoder import MOVES_NORM  # noqa: E402
from wesnoth_ai.hip_kernels import launch  # noqa: E402
from wesnoth_ai.hip_scalar import ROWS, scalar_source  # noqa: E402

FINE, PAIRS = 384, 24
ENTRIES = FINE + PAIRS
SPAN = 64                       # a hex's number is y * SPAN + x; no board of the pool is as wide or as high
WORDS = SPAN * SPAN // 32

_SOURCE = r'''
#define FINE FINE_VALUE
#define ENTRIES ENTRIES_VALUE
#define WORDS WORDS_VALUE
// A row's four facts: its place's code (attention_distance.py), its kind (0 other, a statue too; 1 a hex, 2 a unit of the side to move, 3 one
// of the enemy's), the number of its hex and that of its two maps (the hexes it can move to, those it can strike at).
__device__ __forceinline__ int fine_entry(int at, int kind, int at1, int kind1)
{
    const int of = 64 * ((kind == 1 ? 0 : 3) + (kind1 == 1 ? 0 : kind1 ? 1 : 2));
    if (at == DIST_NOWHERE || at1 == DIST_NOWHERE) return of + 63;
    const int dq = (int)(short)at - (int)(short)at1, dr = (at >> 16) - (at1 >> 16);
    const int aq = __builtin_abs(dq), ar = __builtin_abs(dr), as = __builtin_abs(dq + dr);
    const int d = aq > ar ? (aq > as ? aq : as) : (ar > as ? ar : as);
    return of + (d <= 3 ? (dq + 3) * 7 + dr + 3 : d < 17 ? 45 + d : 62);
}
__device__ __forceinline__ int marked(const int* maps, int map, int which, int hex)
{ return (int)(((unsigned)maps[(map * 2 + which) * WORDS + (hex >> 5)] >> (hex & 31)) & 1u); }
__device__ __forceinline__ int pair_entry(int kind, int hex, int map, int kind1, int hex1, int map1, const int* maps)
{
    if (kind >= 2 && kind1 == 1)
        return 1 + 3 * (kind - 2) + (marked(maps, map, 0, hex1) ? 2 : marked(maps, map, 1, hex1));
    if (kind == 1 && kind1 >= 2)
        return 7 + 3 * (kind1 - 2) + (marked(maps, map1, 0, hex) ? 2 : marked(maps, map1, 1, hex));
    if (kind >= 2 && kind1 >= 2 && kind != kind1)
        return 13 + 4 * (kind - 2) + marked(maps, map, 1, hex1) + 2 * marked(maps, map1, 1, hex);
    return 0;
}

// In the forward's blocks: at most 32 query rows, a lane each, that read one list of rows.
template <int D>
__device__ __forceinline__ void pair_sums(
    const _Float16* __restrict__ q, const _Float16* __restrict__ k, const _Float16* __restrict__ v,
    const _Float16* __restrict__ g, const float* __restrict__ lse, const float* __restrict__ delta,
    const int* __restrict__ blocks, const int* __restrict__ rows, int sq, int sk, int sv, int sg, int ls, float scale_log2,
    const int* __restrict__ facts, const int* __restrict__ maps, float* __restrict__ out)
{
    constexpr int L = D / 32;
    __shared__ float Bn[32][ENTRIES + 1];
    const scalars told = as_scalars(blocks) + 4 * blockIdx.y;
    const int start = told[0], n = told[1], nk = told[3], hd = blockIdx.x, lane = threadIdx.x;
    const scalars list = as_scalars(rows) + told[2];
    for (int e = 0; e < ENTRIES; ++e) Bn[lane][e] = 0.f;
    const bool active = lane < n;
    const int row = start + (active ? lane : 0);
    const int at = facts[4 * row], kind = facts[4 * row + 1], hex = facts[4 * row + 2], map = facts[4 * row + 3];
    h2 qr[D / 2], gr[D / 2];
    row_of<D>(qr, q + (long long)row * sq + hd * D);
    row_of<D>(gr, g + (long long)row * sg + hd * D);
    const float lr = lse[(long long)hd * ls + row], dl = delta[(long long)hd * ls + row];
    #pragma clang loop unroll(disable)
    for (int j = 0; j < nk; ++j) {
        const int a = list[j];
        const scalars other = as_scalars(facts) + 4 * a;
        const int at1 = other[0], kind1 = other[1], hex1 = other[2], map1 = other[3];
        float x = 0.f, y = 0.f;
        #pragma unroll
        for (int p = 0; p < L; ++p) {
            const i16u ka = line_of(k + hd * D, a, sk, p), va = line_of(v + hd * D, a, sv, p);
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                x = __builtin_amdgcn_fdot2(of_int(ka[c]), qr[16 * p + c], x, false);
                y = __builtin_amdgcn_fdot2(of_int(va[c]), gr[16 * p + c], y, false);
            }
        }
        const float s = active ? __builtin_amdgcn_exp2f(x * scale_log2 - lr) * (y - dl) : 0.f;
        Bn[lane][fine_entry(at, kind, at1, kind1)] += s;
        Bn[lane][FINE + pair_entry(kind, hex, map, kind1, hex1, map1, maps)] += s;
    }
    __syncthreads();
    for (int e = lane; e < ENTRIES; e += 32) {
        float sum = 0.f;
        for (int u = 0; u < 32; ++u) sum += Bn[u][e];
        out[((long long)hd * gridDim.y + blockIdx.y) * ENTRIES + e] = sum;
    }
}
#define PAIR_INSTANCE(D) \
extern "C" __global__ void __launch_bounds__(ROWS_VALUE) \
pair_sums_f16_d##D(const _Float16* q, const _Float16* k, const _Float16* v, const _Float16* g, const float* lse, const float* delta, \
                   const int* blocks, const int* rows, int sq, int sk, int sv, int sg, int ls, float scale_log2, const int* facts, \
                   const int* maps, float* out) \
{ pair_sums<D>(q, k, v, g, lse, delta, blocks, rows, sq, sk, sv, sg, ls, scale_log2, facts, maps, out); }
PAIR_INSTANCE(32)
PAIR_INSTANCE(64)
'''


def _source() -> str:
    text = _SOURCE.replace("FINE_VALUE", str(FINE)).replace("ENTRIES_VALUE", str(ENTRIES)).replace("WORDS_VALUE", str(WORDS))
    return scalar_source() + text.replace("ROWS_VALUE", str(ROWS))


class PairSums(hip_distance._Kernels):
    def __init__(self, device: torch.device):
        super().__init__(device, _source(), "wesnoth_pair_sums.hip", {"sums": "pair_sums_f16"})

    def of(self, q, k, v, g, lse, delta, told, facts, maps) -> torch.Tensor:
        """float32 [heads, ENTRIES], from what the backward's first kernel reads and writes. `told`: its blocks
        (hip_turns.TurnTables.dq)."""
        _rows, heads, d = q.shape
        out = torch.empty((heads, told.table.shape[0], ENTRIES), dtype=torch.float32, device=q.device)
        launch(self.hip, self.functions["sums"][d], (heads, told.table.shape[0], 1), ROWS,
               [q, k, v, g, lse, delta, told.table, told.rows, q.stride(0), k.stride(0), v.stride(0), g.stride(0), lse.stride(0),
                hip_turns._LOG2E / d ** 0.5, facts, maps, out], q.device)
        return out.sum(dim=1)


# ---- what the rows are ---------------------------------------------------------------------------------------------
class Reach(NamedTuple):
    """The hexes that each unit row of one decision can move to: how many, and their numbers one unit after the other."""
    counts: np.ndarray          # uint16 [units]
    hexes: np.ndarray           # uint16


def reach_of(cs, raw) -> Reach:
    """Of the units that `raw`'s side sees: its own with the moves they have left, the enemy's with a whole turn's, by the core's own
    search (the units and zones of control that the unit's side sees). A hex that a unit stands on is left out, but for its own."""
    places = np.array([y * SPAN + x for x, y in cs.geometry().keys], dtype=np.int64)
    if places.max() >= SPAN * SPAN or max(x for x, _ in cs.geometry().keys) >= SPAN:
        raise ValueError("a board wider or higher than this program is written for")
    stand = raw.unit_ys * SPAN + raw.unit_xs
    taken = np.isin(places, stand)
    counts, hexes = [], []
    for x, y, side, feats, own in zip(raw.unit_xs, raw.unit_ys, raw.unit_side_ids, raw.unit_feats, stand):
        whole = round(float(feats[2]) * MOVES_NORM)
        got = cs.core.unit_reach(int(x), int(y), round(float(feats[3]) * max(whole, 1)) if side == 0 else whole)
        there = np.zeros(0, dtype=np.int64) if got is None else places[(got[0] >= 0) & ~taken]
        hexes.append(np.append(there, own))
        counts.append(len(hexes[-1]))
    return Reach(np.array(counts, dtype=np.uint16), np.concatenate(hexes).astype(np.uint16) if hexes else np.zeros(0, np.uint16))


def build_with_reach(game: str, path: str, settings: Dict) -> pg_positions.GamePositions:
    """pg_positions._build, each position with what the units it shows can move to."""
    rec = pg_positions.read_record(Path(path))
    out = pg_positions.positions_of(rec, game=game, **settings)
    at = {p.index: p for ps in out.sides.values() for p in ps}
    for i, cs in pg_positions.replayed(rec, pg_positions.decisions_of(rec)):
        at[i].reach = reach_of(cs, at[i].step.raw)
    return out


def beside(m: torch.Tensor) -> torch.Tensor:
    """bool [n, SPAN, SPAN]: the hexes next to one of `m` (rows y, columns x), and those of `m`."""
    def moved(t, dy, dx):
        t = torch.roll(t, (dy, dx), (1, 2))
        if dy:
            t[:, 0 if dy > 0 else -1] = False
        if dx:
            t[:, :, 0 if dx > 0 else -1] = False
        return t
    even = torch.arange(SPAN, device=m.device) % 2 == 0
    out = m | moved(m, 1, 0) | moved(m, -1, 0)
    for part, dy in ((m & even, -1), (m & ~even, 1)):            # an even column stands half a hex higher than its neighbours
        side = part | moved(part, dy, 0)
        out = out | moved(side, 0, 1) | moved(side, 0, -1)
    return out


class Facts(NamedTuple):
    rows: torch.Tensor          # int32 [rows, 4]
    maps: torch.Tensor          # int32 [units, 2, WORDS]
    marks: torch.Tensor         # float32 [rows, MARKS]: a hex row's and a unit row's own numbers


HEX_MARKS = ("own can move there", "how many", "an enemy can move there", "how many", "own can strike there", "how many",
             "an enemy can strike there", "how many")
UNIT_MARKS = ("the other side can strike at it", "how many", "how many hexes it can move to")
MARKS = len(HEX_MARKS) + len(UNIT_MARKS)


def facts_of(raws: Sequence, reaches: Sequence[Reach], src: torch.Tensor) -> Facts:
    """The facts of a forward's rows. `raws`: the decisions' new rows, as they are staged; `src`: each row's place among the tokens
    (turn_rows.TurnLayout.src: every decision's hexes, then the units, the recruits, the sightings, the rest). A unit of neither side (a
    map's statue) moves nowhere and counts for nobody. Every number that picks a place in the card's memory is held against its
    range here first: one past the end of a table stops the card, and the display with it (docs/new_parts_prereg_20261229.md)."""
    device, codes, more = src.device, [], []
    decisions = np.arange(len(raws))
    n_hex, n_unit = (np.array([len(getattr(r, f)) for r in raws]) for f in ("hex_xs", "unit_xs"))
    hx, hy, ux, uy, us = (np.concatenate([getattr(r, f) for r in raws]) for f in ("hex_xs", "hex_ys", "unit_xs", "unit_ys", "unit_side_ids"))
    sights = [r for r in raws if r.sight_type_ids is not None]
    for xs, ys in ((hx, hy), (ux, uy), *((np.concatenate([getattr(r, f + "_xs") for r in some] or [np.zeros(0)]),
                                          np.concatenate([getattr(r, f + "_ys") for r in some] or [np.zeros(0)]))
                                         for f, some in (("recruit", raws), ("sight", sights)))):
        codes.append(place_codes(xs.astype(np.int64), ys.astype(np.int64)))
        more.append(len(xs))
    told = np.zeros((len(src), 4), dtype=np.int32)
    told[:, 0] = NO_PLACE_CODE
    told[:sum(more), 0] = np.concatenate(codes)
    hexes, units = slice(0, more[0]), slice(more[0], more[0] + more[1])
    told[hexes, 1], told[hexes, 2] = 1, hy * SPAN + hx
    ours = np.flatnonzero(us < 2)                                 # the units of the two sides
    told[units, 1], told[units, 2], told[units, 3] = np.where(us < 2, 2 + us, 0), uy * SPAN + ux, np.arange(more[1])
    reached = np.concatenate([r.hexes for r in reaches]).astype(np.int64)
    for name, x, end in (("a hex", told[:, 2], SPAN * SPAN), ("a hex in reach", reached, SPAN * SPAN), ("a side", us, 3), ("a row", src.cpu().numpy(), len(src))):
        if len(x) and not 0 <= x.min() <= x.max() < end:
            raise ValueError(f"{name} from {x.min()} to {x.max()}, where {end} is the end")
    told = torch.from_numpy(told).to(device)
    counts = np.concatenate([r.counts for r in reaches]).astype(np.int64)
    if len(counts) != more[1]:
        raise ValueError(f"the reach of {len(counts)} units for {more[1]} rows")
    m = torch.zeros(more[1], SPAN * SPAN, dtype=torch.bool, device=device)
    m[torch.from_numpy(np.repeat(np.arange(more[1]), counts)).to(device),
      torch.from_numpy(reached).to(device)] = True
    strike = beside(m.view(-1, SPAN, SPAN)).view(-1, SPAN * SPAN)
    both = torch.stack([m, strike], dim=1)
    bits = (both.view(-1, 2, WORDS, 32).long() << torch.arange(32, device=device)).sum(-1)
    maps = torch.where(bits >= 2 ** 31, bits - 2 ** 32, bits).to(torch.int32)
    # How many units of each side can move to, and strike at, each hex at each decision.
    by_unit, some = np.repeat(decisions, n_unit)[ours], torch.from_numpy(ours).to(device)
    of = torch.from_numpy(by_unit * 2 + us[ours]).to(device)
    count = torch.zeros(2 * len(raws), 2, SPAN * SPAN, device=device).index_add_(0, of, both[some].float()).view(-1, 2, 2, SPAN * SPAN)
    marks = torch.zeros(len(src), MARKS, device=device)
    at = torch.from_numpy(np.repeat(decisions, n_hex)).to(device)
    seen = count.permute(0, 3, 2, 1)[at, told[hexes, 2].long()].reshape(-1, 4)            # move, strike x own, enemy
    marks[hexes, :8] = torch.stack([(seen > 0).float(), seen / 4], dim=2).reshape(-1, 8)
    of = torch.from_numpy(by_unit * 2 + 1 - us[ours]).to(device)                             # the unit's other side
    by = count.view(-1, 2, SPAN * SPAN)[of, 1, told[units, 2].long()[some]]
    marks[some + units.start, 8:] = torch.stack([(by > 0).float(), by / 4, m.sum(1)[some] / 40], dim=1)
    return Facts(told.index_select(0, src), maps, marks.index_select(0, src))


# ---- the check -----------------------------------------------------------------------------------------------------
def entries_in_torch(facts: torch.Tensor, maps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(the fine entry, the pair's entry) of every pair of rows [n, n], written another way than the kernel's."""
    at, kind, hexes, map_ = facts.long().unbind(1)
    q, r = ((at & 0xFFFF) ^ 0x8000) - 0x8000, at >> 16
    dq, dr = q[:, None] - q, r[:, None] - r
    d = torch.stack([dq.abs(), dr.abs(), (dq + dr).abs()]).amax(0)
    there = at != NO_PLACE_CODE
    ring = torch.where(d <= 3, (dq + 3) * 7 + dr + 3, 45 + d.clamp(max=17))
    ring = torch.where(there[:, None] & there, ring, torch.full_like(ring, 63))
    of = 3 * (kind != 1).long()[:, None] + torch.tensor([2, 0, 1, 1])[kind]
    table = ((maps.long()[..., None] >> torch.arange(32)) & 1).flatten(2).bool()                  # [units, 2, hexes]
    unit, hex_ = kind >= 2, kind == 1
    moves, strikes = (table[:, w][map_][:, hexes] for w in (0, 1))                                   # [n, n]: the row's unit, the column's hex
    state = torch.where(moves, 2, strikes.long())
    pair = torch.zeros_like(ring)
    pair = torch.where(unit[:, None] & hex_, 1 + 3 * (kind - 2)[:, None] + state, pair)
    pair = torch.where(hex_[:, None] & unit, 7 + 3 * (kind - 2) + state.T, pair)
    pair = torch.where(unit[:, None] & unit & (kind[:, None] != kind), 13 + 4 * (kind - 2)[:, None] + strikes.long() + 2 * strikes.T.long(), pair)
    return 64 * of + ring, pair


def check() -> None:
    import host_kernels
    from tools.check_turn_kernels import game_turns
    from wesnoth_ai.turn_attention import segment_masks
    cpu = torch.device("cpu")
    with host_kernels.on_the_host():
        def stand_in(hip, fn, grid, threads, args, device):
            host_kernels.launched(*fn, grid, threads, args)
        hip_distance_launch, globals()["launch"] = launch, stand_in
        for d in (32, 64):
            t = game_turns(2, 3, d, cpu)
            gen = np.random.default_rng(d)
            rows, units = t.cu_host[-1], 40
            facts = np.zeros((rows, 4), dtype=np.int32)
            xs, ys = gen.integers(0, 24, rows), gen.integers(0, 24, rows)
            facts[:, 0], facts[:, 1], facts[:, 2] = place_codes(xs, ys), gen.integers(0, 4, rows), ys * SPAN + xs
            facts[::7, 0], facts[::7, 1] = NO_PLACE_CODE, 0
            facts[:, 3] = gen.integers(0, units, rows)
            maps = gen.integers(-2 ** 31, 2 ** 31, (units, 2, WORDS)).astype(np.int32)
            facts, maps = torch.from_numpy(facts), torch.from_numpy(maps)
            lse, delta = torch.empty(3, rows), torch.empty(3, rows)
            o, dq, dk, dv = (torch.zeros(rows, 3, d, dtype=torch.float16) for _ in range(4))
            hip_turns._forward_for(cpu, False).launch(t.q, t.k, t.v, o, hip_turns.tables_of(t.lives, d).forward, lse=lse)
            tables = hip_turns.tables_of(t.lives, d)
            hip_turns._backward_for(cpu, False).launch(t.q, t.k, t.v, o, t.g, lse, delta, dq, dk, dv, tables, t.lives.codes)
            got = PairSums(cpu).of(t.q, t.k, t.v, t.g, lse, delta, tables.dq, facts, maps)
            want = torch.zeros(3, ENTRIES)
            for (lo, hi), mask in zip(zip(t.cu_host[:-1], t.cu_host[1:]), segment_masks(t.lives.codes, t.cu_host, torch.float32)):
                q, k, v, g = (x[lo:hi].float().transpose(0, 1) for x in (t.q, t.k, t.v, t.g))
                P = torch.softmax(q @ k.transpose(1, 2) / d ** 0.5 + mask, dim=-1)
                dS = P * (g @ v.transpose(1, 2) - (g * (P @ v)).sum(-1, keepdim=True))
                for entry, first in zip(entries_in_torch(facts[lo:hi], maps), (0, FINE)):
                    want.index_add_(1, entry.flatten() + first, dS.flatten(1))
            off = float((got - want).abs().max() / want.abs().max())
            print(f"heads of {d}: {rows} rows, {int((want != 0).any(0).sum())} of {ENTRIES} entries in use, apart by {off:.1e} of the largest")
            if not off < 2e-2:
                raise SystemExit("the kernel's sums are not torch's")
        globals()["launch"] = hip_distance_launch
    m = torch.rand(3, SPAN, SPAN, generator=torch.Generator().manual_seed(1)) < 0.01
    m[:, :2], m[:, -2:], m[:, :, :2], m[:, :, -2:] = False, False, False, False
    ys, xs = np.divmod(np.arange(SPAN * SPAN), SPAN)
    codes = torch.from_numpy(place_codes(xs, ys)).long()
    q, r = ((codes & 0xFFFF) ^ 0x8000) - 0x8000, codes >> 16
    near = torch.stack([(q[:, None] - q).abs(), (r[:, None] - r).abs(), (q[:, None] - q + r[:, None] - r).abs()]).amax(0) <= 1
    if not torch.equal(beside(m).flatten(1), (m.flatten(1).float() @ near.float()) > 0):
        raise SystemExit("the hexes beside a hex are not those at distance 1")
    print("the hexes beside a hex are those at distance 1")


if __name__ == "__main__":
    check()
