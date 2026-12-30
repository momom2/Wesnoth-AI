"""The source of the kernels of a turn's attention and its backward
(wesnoth_ai/hip_turns.py), in which the rows that a block reads come through
the scalar registers.

A block is one wave: 32 lanes, each with one row of its own, that read the
same list of rows. Every lane multiplies the same number of a listed row by
its own, so that number is read once, by the scalar cache, into a scalar
register, and `v_dot2c_f32_f16` takes it from there at no cost. No tile is
copied to shared memory and no lane waits at a barrier, which the kernels of
hip_kernels.py and hip_attention_grad.py do for every tile.

The rows of a list are taken two at a time: the scores of both, then the
sums over both, with the two rows' numbers of one dimension packed into one
scalar register.

    forward   O_i = sum_j P_ij V_j,  P_ij = exp2(s q_i.k_j + T[e_ij] - L_i),
              L_i the log2 of the sum over j
    dq        D_i = dO_i . O_i,  dS_ij = P_ij (dO_i . v_j - D_i),
              dQ_i = s sum_j dS_ij k_j,  dT[e] the sum of dS over e's pairs
    dkdv      dK_j = s sum_i dS_ij q_i,  dV_j = sum_i P_ij dO_i

The sums are in float32, the operands in float16, as in the other kernels.
Each lane adds its rows in the list's order whatever the other lanes do, so a
result depends on its own row and its list alone.

The queries of the backward are the rows of a list, in ascending order: every
row, or those drawn for the way back (wesnoth_ai/turn_trunk.py). `listed` is
how many they are, then their numbers, then a few zeros; `before` how many
listed rows come before each row, and before the end. What the way back
computes (g, delta, dq) has a row for each listed one, in that order; what the
forward left (q, k, v, o, lse) and the keys' gradients have one for each row.
"""
from wesnoth_ai.hip_kernels import distance_source

ROWS = 32               # the rows of a block, one a lane

_SOURCE = r'''
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
#define LOG2E 1.4426950408889634f
DISTANCE_SOURCE_HERE
// What the scalar kernels are written in. A line: 64 bytes read once for the whole wave through the scalar cache, 16 dwords
// in scalar registers.
typedef int i16v __attribute__((ext_vector_type(16)));
typedef i16v __attribute__((aligned(4))) i16u;
#ifdef __AMDGCN__
#define CONSTANT_SPACE __attribute__((address_space(4)))
#define ANY_LANE(x) (__builtin_amdgcn_ballot_w32(x) != 0)
// (low half of a, low half of b) and (high half of a, high half of b), of scalars.
__device__ __forceinline__ h2 low_halves(int a, int b)
{ int r; __asm__("s_pack_ll_b32_b16 %0, %1, %2" : "=s"(r) : "s"(a), "s"(b)); return __builtin_bit_cast(h2, r); }
__device__ __forceinline__ h2 high_halves(int a, int b)
{ int r; __asm__("s_pack_hh_b32_b16 %0, %1, %2" : "=s"(r) : "s"(a), "s"(b)); return __builtin_bit_cast(h2, r); }
#else
#define CONSTANT_SPACE
#define ANY_LANE(x) (x)
__device__ __forceinline__ h2 low_halves(int a, int b) { return __builtin_bit_cast(h2, (a & 0xffff) | (int)((unsigned)b << 16)); }
__device__ __forceinline__ h2 high_halves(int a, int b) { return __builtin_bit_cast(h2, (int)((unsigned)a >> 16) | (b & (int)0xffff0000)); }
#endif
typedef const CONSTANT_SPACE i16u* line16;
typedef const CONSTANT_SPACE int* scalars;
typedef const CONSTANT_SPACE float* scalar_floats;
__device__ __forceinline__ scalars as_scalars(const int* p) { return (scalars)(__UINTPTR_TYPE__)p; }
__device__ __forceinline__ scalar_floats as_scalars(const float* p) { return (scalar_floats)(__UINTPTR_TYPE__)p; }
__device__ __forceinline__ h2 of_int(int x) { return __builtin_bit_cast(h2, x); }

// Line `part` of row `row` of a matrix of rows `stride` halves apart.
__device__ __forceinline__ i16u line_of(const _Float16* base, int row, int stride, int part)
{ return *(line16)(__UINTPTR_TYPE__)(base + (long long)row * stride + part * 32); }

template <int D>
__device__ __forceinline__ void row_of(h2* dst, const _Float16* src)
{
    #pragma unroll
    for (int c = 0; c < D / 8; ++c) {
        const h8 t = ((const h8*)src)[c];
        dst[c * 4 + 0] = __builtin_shufflevector(t, t, 0, 1);
        dst[c * 4 + 1] = __builtin_shufflevector(t, t, 2, 3);
        dst[c * 4 + 2] = __builtin_shufflevector(t, t, 4, 5);
        dst[c * 4 + 3] = __builtin_shufflevector(t, t, 6, 7);
    }
}
template <int D>
__device__ __forceinline__ void row_to(_Float16* dst, const float* acc, float by)
{
    #pragma unroll
    for (int c = 0; c < D / 8; ++c) {
        h8 t;
        #pragma unroll
        for (int e = 0; e < 8; ++e) t[e] = (_Float16)(acc[c * 8 + e] * by);
        ((h8*)dst)[c] = t;
    }
}
// x0 += a . r and x1 += b . r over a line of each of two rows a and b (scalars), r a lane's own.
__device__ __forceinline__ void two_dots(float& x0, float& x1, i16u a, i16u b, const h2* r)
{
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        x0 = __builtin_amdgcn_fdot2(of_int(a[c]), r[c], x0, false);
        x1 = __builtin_amdgcn_fdot2(of_int(b[c]), r[c], x1, false);
    }
}
// to[d] += w.x a[d] + w.y b[d] over a line of each of two rows.
__device__ __forceinline__ void add_two(float* to, i16u a, i16u b, h2 w)
{
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        to[2 * c] = __builtin_amdgcn_fdot2(low_halves(a[c], b[c]), w, to[2 * c], false);
        to[2 * c + 1] = __builtin_amdgcn_fdot2(high_halves(a[c], b[c]), w, to[2 * c + 1], false);
    }
}
__device__ __forceinline__ h2 halves(float a, float b) { return h2{(_Float16)a, (_Float16)b}; }

// The grids are (heads, blocks), so that the waves next to one another read other heads: the rows of one head stand a whole
// row apart, which for the larger network's 1,024 numbers is always the same slice of the card's cache
// (training/metrics/compiled_trunk_20261228/README.md).
//
// The turns' forward. A block is one wave: at most 32 query rows that read one list of rows. Every lane multiplies the
// same dword of a key, held in a scalar register, by its own row's. The sums are kept over 2^ref, which moves to the
// largest score so far when that is more than 8 above it. lse: each row's log2 of the sum of 2^score.
template <int D, bool LSE, bool DIST>
__device__ __forceinline__ void attn_fwd(
    const _Float16* __restrict__ q, const _Float16* __restrict__ k, const _Float16* __restrict__ v,
    _Float16* __restrict__ o, const int* __restrict__ blocks, const int* __restrict__ rows,
    int sq, int sk, int sv, int so, float scale_log2, float* __restrict__ lse, int ls,
    const int* __restrict__ qpos, const int* __restrict__ kpos, const float* __restrict__ tab)
{
    constexpr int L = D / 32;
    __shared__ float Tb[DIST ? DIST_ENTRIES : 1];
    const scalars told = as_scalars(blocks) + 4 * blockIdx.y;
    const int start = told[0], n = told[1], nk = told[3], hd = blockIdx.x, lane = threadIdx.x;
    const scalars list = as_scalars(rows) + told[2];
    if (DIST) {
        for (int i = lane; i < DIST_ENTRIES; i += 32) Tb[i] = tab[hd * DIST_ENTRIES + i] * LOG2E;
        __syncthreads();
    }
    const int row = start + (lane < n ? lane : 0);                       // a lane without a row computes the first one's
    const int here = DIST ? qpos[row] : 0;
    h2 qr[D / 2];
    row_of<D>(qr, q + (long long)row * sq + hd * D);
    float ref = -1e30f, l = 0.f, acc[D];
    #pragma unroll
    for (int d = 0; d < D; ++d) acc[d] = 0.f;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < nk; j += 2) {
        const bool two = j + 1 < nk;
        const int a = list[j], b = list[two ? j + 1 : j];
        float x0 = 0.f, x1 = 0.f;
        #pragma unroll
        for (int p = 0; p < L; ++p)
            two_dots(x0, x1, line_of(k + hd * D, a, sk, p), line_of(k + hd * D, b, sk, p), qr + 16 * p);
        x0 = DIST ? __builtin_fmaf(x0, scale_log2, Tb[dist_entry(here, as_scalars(kpos)[a])]) : x0 * scale_log2;
        x1 = DIST ? __builtin_fmaf(x1, scale_log2, Tb[dist_entry(here, as_scalars(kpos)[b])]) : x1 * scale_log2;
        x1 = two ? x1 : -__builtin_inff();
        const float top = fmaxf(x0, x1);
        const bool moves = top > ref + 8.f;
        if (ANY_LANE(moves)) {
            const float to = moves ? top : ref, by = __builtin_amdgcn_exp2f(ref - to);
            l *= by;
            #pragma unroll
            for (int d = 0; d < D; ++d) acc[d] *= by;
            ref = to;
        }
        const h2 w = halves(__builtin_amdgcn_exp2f(x0 - ref), __builtin_amdgcn_exp2f(x1 - ref));
        l = __builtin_amdgcn_fdot2(h2{(_Float16)1, (_Float16)1}, w, l, false);
        #pragma unroll
        for (int p = 0; p < L; ++p)
            add_two(acc + 32 * p, line_of(v + hd * D, a, sv, p), line_of(v + hd * D, b, sv, p), w);
    }
    if (lane < n) {
        row_to<D>(o + (long long)(start + lane) * so + hd * D, acc, 1.f / l);
        if (LSE) lse[(long long)hd * ls + start + lane] = ref + log2f(l);
    }
}

// dQ and D of the turns' listed rows, by the forward's groups of rows that read alike: a block takes the next 32 listed rows of
// its group, if there are (hip_turns.query_groups). With the term each lane bins its row's dS by the pair's entry in shared
// memory of its own, and the block writes the bins' sums over its lanes to dtab [heads, blocks, DIST_ENTRIES].
template <int D, bool DIST>
__device__ __forceinline__ void attn_dq(
    const _Float16* __restrict__ q, const _Float16* __restrict__ k, const _Float16* __restrict__ v,
    const _Float16* __restrict__ o, const _Float16* __restrict__ g, const float* __restrict__ lse,
    float* __restrict__ delta, _Float16* __restrict__ dq, const int* __restrict__ blocks, const int* __restrict__ rows,
    int sq, int sk, int sv, int so, int sg, int sdq, int ls, int lsd, float scale_log2, float scale,
    const int* __restrict__ pos, const float* __restrict__ tab, float* __restrict__ dtab,
    const int* __restrict__ listed, const int* __restrict__ before)
{
    constexpr int L = D / 32;
    __shared__ float Tb[DIST ? DIST_ENTRIES : 1];
    __shared__ float Bn[DIST ? 32 : 1][DIST ? DIST_ENTRIES + 1 : 1];     // padded by one: hip_attention_grad.py says why
    const scalars told = as_scalars(blocks) + 5 * blockIdx.y;
    const int start = as_scalars(before)[told[0]] + told[2], n = as_scalars(before)[told[1]] - start;
    const int nk = told[4], hd = blockIdx.x, lane = threadIdx.x;
    const scalars list = as_scalars(rows) + told[3];
    float* const bins = DIST ? dtab + ((long long)hd * gridDim.y + blockIdx.y) * DIST_ENTRIES : nullptr;
    if (n <= 0) {
        if (DIST) for (int e = lane; e < DIST_ENTRIES; e += 32) bins[e] = 0.f;
        return;
    }
    if (DIST) {
        for (int i = lane; i < DIST_ENTRIES; i += 32) Tb[i] = tab[hd * DIST_ENTRIES + i] * LOG2E;
        for (int e = 0; e < DIST_ENTRIES; ++e) Bn[lane][e] = 0.f;
        __syncthreads();
    }
    const bool active = lane < n;
    const int at = start + (active ? lane : 0), row = listed[1 + at];
    const int here = DIST ? pos[row] : 0;
    h2 qr[D / 2], gr[D / 2];
    row_of<D>(qr, q + (long long)row * sq + hd * D);
    row_of<D>(gr, g + (long long)at * sg + hd * D);
    float dl = 0.f;
    {
        h2 os[D / 2];
        row_of<D>(os, o + (long long)row * so + hd * D);
        #pragma unroll
        for (int c = 0; c < D / 2; ++c) dl = __builtin_amdgcn_fdot2(gr[c], os[c], dl, false);
    }
    const float lr = lse[(long long)hd * ls + row];
    if (active) delta[(long long)hd * lsd + at] = dl;
    float acc[D];
    #pragma unroll
    for (int d = 0; d < D; ++d) acc[d] = 0.f;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < nk; j += 2) {
        const bool two = j + 1 < nk;
        const int a = list[j], b = list[two ? j + 1 : j];
        float x0 = 0.f, x1 = 0.f, y0 = 0.f, y1 = 0.f;
        #pragma unroll
        for (int p = 0; p < L; ++p)
            two_dots(y0, y1, line_of(v + hd * D, a, sv, p), line_of(v + hd * D, b, sv, p), gr + 16 * p);
        #pragma unroll
        for (int p = 0; p < L; ++p)
            two_dots(x0, x1, line_of(k + hd * D, a, sk, p), line_of(k + hd * D, b, sk, p), qr + 16 * p);
        int e0 = 0, e1 = 0;
        if (DIST) {
            e0 = dist_entry(here, as_scalars(pos)[a]); e1 = dist_entry(here, as_scalars(pos)[b]);
            x0 = __builtin_fmaf(x0, scale_log2, Tb[e0]); x1 = __builtin_fmaf(x1, scale_log2, Tb[e1]);
        } else {
            x0 *= scale_log2; x1 *= scale_log2;
        }
        const float s0 = __builtin_amdgcn_exp2f(x0 - lr) * (y0 - dl);
        const float s1 = (two ? __builtin_amdgcn_exp2f(x1 - lr) : 0.f) * (y1 - dl);
        if (DIST) {
            Bn[lane][e0] += active ? s0 : 0.f;
            Bn[lane][e1] += active ? s1 : 0.f;
        }
        const h2 w = halves(s0, s1);
        #pragma unroll
        for (int p = 0; p < L; ++p)
            add_two(acc + 32 * p, line_of(k + hd * D, a, sk, p), line_of(k + hd * D, b, sk, p), w);
    }
    if (active) row_to<D>(dq + (long long)at * sdq + hd * D, acc, scale);
    if (DIST) {
        __syncthreads();
        for (int e = lane; e < DIST_ENTRIES; e += 32) {
            float sum = 0.f;
            for (int u = 0; u < 32; ++u) sum += Bn[u][e];
            bins[e] = sum;
        }
    }
}

// dK and dV of the turns. A block is one wave of at most 32 key rows with like lives, and the stretch of rows that holds the
// queries that read one of them (turn_attention.read_blocks), of which the listed ones are taken; a pair whose rows' lives do
// not say so counts for nothing. Reads the D the dq kernel wrote.
template <int D, bool DIST>
__device__ __forceinline__ void attn_dkdv(
    const _Float16* __restrict__ q, const _Float16* __restrict__ k, const _Float16* __restrict__ v,
    const _Float16* __restrict__ g, const float* __restrict__ lse, const float* __restrict__ delta,
    _Float16* __restrict__ dk, _Float16* __restrict__ dv, const int* __restrict__ blocks, const int* __restrict__ rows,
    int sq, int sk, int sv, int sg, int sdk, int sdv, int ls, int lsd, float scale_log2, float scale,
    const int* __restrict__ life, const int* __restrict__ pos, const float* __restrict__ tab,
    const int* __restrict__ listed, const int* __restrict__ before)
{
    constexpr int L = D / 32;
    __shared__ float Tb[DIST ? DIST_ENTRIES : 1];
    const scalars told = as_scalars(blocks) + 4 * blockIdx.y;
    const int n = told[1], first = as_scalars(before)[told[2]], end = as_scalars(before)[told[3]];
    const int hd = blockIdx.x, lane = threadIdx.x;
    if (DIST) {
        for (int i = lane; i < DIST_ENTRIES; i += 32) Tb[i] = tab[hd * DIST_ENTRIES + i] * LOG2E;
        __syncthreads();
    }
    const bool active = lane < n;
    const int row = rows[told[0] + (active ? lane : 0)];
    const int here = DIST ? pos[row] : 0, mine = life[row], born = mine & 0xffff, gone = (int)((unsigned)mine >> 16);
    h2 kr[D / 2], vr[D / 2];
    row_of<D>(kr, k + (long long)row * sk + hd * D);
    row_of<D>(vr, v + (long long)row * sv + hd * D);
    float gk[D], gv[D];
    #pragma unroll
    for (int d = 0; d < D; ++d) { gk[d] = 0.f; gv[d] = 0.f; }
    const scalar_floats sums = as_scalars(lse) + (long long)hd * ls, means = as_scalars(delta) + (long long)hd * lsd;
    const scalars list = as_scalars(listed) + 1;
    int ra = list[first], next = list[first + 1];                        // a turn ahead, so that no load waits for its address
    #pragma clang loop unroll(disable)
    for (int a = first; a < end; a += 2) {
        const bool two = a + 1 < end;
        const int b = two ? a + 1 : a, rb = two ? next : ra;
        const int ta = as_scalars(life)[ra] & 0xffff, tb = two ? as_scalars(life)[rb] & 0xffff : 0x10000;   // no key lives then
        const int then = list[a + 2], after = list[a + 3];
        float x0 = 0.f, x1 = 0.f, y0 = 0.f, y1 = 0.f;
        #pragma unroll
        for (int p = 0; p < L; ++p)
            two_dots(x0, x1, line_of(q + hd * D, ra, sq, p), line_of(q + hd * D, rb, sq, p), kr + 16 * p);
        #pragma unroll
        for (int p = 0; p < L; ++p)
            two_dots(y0, y1, line_of(g + hd * D, a, sg, p), line_of(g + hd * D, b, sg, p), vr + 16 * p);
        float t0 = 0.f, t1 = 0.f;
        if (DIST) { t0 = Tb[dist_entry(as_scalars(pos)[ra], here)]; t1 = Tb[dist_entry(as_scalars(pos)[rb], here)]; }
        x0 = __builtin_fmaf(x0, scale_log2, -sums[ra]); x1 = __builtin_fmaf(x1, scale_log2, -sums[rb]);
        if (DIST) { x0 += t0; x1 += t1; }
        x0 = (born <= ta && ta < gone) ? x0 : -__builtin_inff();
        x1 = (born <= tb && tb < gone) ? x1 : -__builtin_inff();
        const float p0 = __builtin_amdgcn_exp2f(x0), p1 = __builtin_amdgcn_exp2f(x1);
        const h2 wv = halves(p0, p1), wk = halves(p0 * (y0 - means[a]), p1 * (y1 - means[b]));
        #pragma unroll
        for (int p = 0; p < L; ++p)
            add_two(gv + 32 * p, line_of(g + hd * D, a, sg, p), line_of(g + hd * D, b, sg, p), wv);
        #pragma unroll
        for (int p = 0; p < L; ++p)
            add_two(gk + 32 * p, line_of(q + hd * D, ra, sq, p), line_of(q + hd * D, rb, sq, p), wk);
        ra = then; next = after;
    }
    if (active) {
        row_to<D>(dk + (long long)row * sdk + hd * D, gk, scale);
        row_to<D>(dv + (long long)row * sdv + hd * D, gv, 1.f);
    }
}
'''


def scalar_source() -> str:
    """The templates, for a module that instantiates them."""
    return _SOURCE.replace("DISTANCE_SOURCE_HERE", distance_source())
