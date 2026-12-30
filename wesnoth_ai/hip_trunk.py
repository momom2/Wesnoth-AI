"""The kernels of a trunk in the turn form on the RX 6600, but for the
attention's (wesnoth_ai/hip_turns.py): a layer's norms, its matrix products
forward and back, and its parameters' gradients. wesnoth_ai/turn_trunk.py runs
a network's layers by them.

A layer is nn.TransformerEncoderLayer's, post-norm, with a ReLU:

    h = norm1(x + out(attention(in(x)))),   o = norm2(h + second(relu(first(h))))

The rows go from kernel to kernel in float16 (the residual stream too: a
norm's output is rounded once more than under autocast, by as much as the
other term of the sum it goes into), and every sum is in float32. A linear's
bias, the ReLU after it, the residual sum before a norm and the ReLU's mask in
the backward are each part of the kernel beside them.

The products follow what the card asks of a kernel
(training/metrics/compiled_trunk_20261228/README.md). The factor that all
lanes of a wave share comes through the scalar registers, as in the
attention's kernels. The other one stands so that the lanes read whole lines:
for this the weights are laid out in pairs, once for each direction
(`pairs_for_rows`, `pairs_for_gradients`). A work group is WAVES waves that
read the same piece of it at about the same time, which the compute unit's
own cache then serves; neighbouring groups read other pieces. Nothing is
added up between waves, so a result is the same each time.

The two products whose rows have passed the ReLU (the second linear, and the
first one's way back) leave out the hidden neurons that are off in all the
rows of a wave (`product_on`; training/metrics/products_on_20261230/README.md).
What they leave out is exactly 0: the results are those of the whole product,
to the bit.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from wesnoth_ai.hip_distance import _built
from wesnoth_ai.hip_kernels import compile_source, device_arch, hip_runtime, launch, load_module, module_function
from wesnoth_ai.hip_scalar import scalar_source
from wesnoth_ai.hip_turns import SPARE, Listed, every_row

WIDE = 128                  # the outputs that a wave of a product computes, or of a sum over the rows: four a lane
TILE = 20                   # the rows a wave of a product takes
WAVES = 4                   # the waves of a product's work group
ON_TILE = 8                 # the rows a wave takes of a product that leaves out the neurons that are off
_GRADIENT_WAVES = 4         # and of a weight gradient's, 16 outputs a wave
_SUM_ROWS = 16              # the rows whose loads a sum over all of them sends out together
_NORM_ROWS = 32             # the rows a wave of a norm takes, and of a draw's measure
_DRAWING = 256              # the threads that draw a list of rows
SURE = 1 << 16              # a sure row's chance to be drawn; the draw's sums hold for fewer than 2^16 rows
WIDEST = 1024               # the widest row a norm's wave holds in its registers
_BEHIND_THE_RELU = ("fwd_3", "back_2")      # the products whose rows are mostly zero, by `product_on`

_SOURCE = r'''
#define E WIDTH_VALUE
#define F HIDDEN_VALUE
#define TILE TILE_VALUE
#define WAVES GROUP_VALUE
#define GRADIENT_WAVES GRADIENT_GROUP_VALUE
#define ROWS_A_WAVE NORM_ROWS_VALUE
#define SUM_ROWS SUM_ROWS_VALUE
#define LANE LANE_VALUE
#define DRAWING DRAWING_VALUE
#define SPARE SPARE_VALUE
#define ON_TILE ON_ROWS_VALUE
#define ON_WIDE ON_BLOCKS_VALUE
#ifdef __AMDGCN__
#define GLOBAL_SPACE __attribute__((address_space(1)))
// The wave's place in its work group, the same for all its lanes, as the compiler has to know to load through scalars.
__device__ __forceinline__ int this_wave() { return __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5)); }
// In which lanes of the wave x is true, a bit each; and what x is in one of them, for all of them.
__device__ __forceinline__ unsigned lanes_where(bool x) { return __builtin_amdgcn_ballot_w32(x); }
__device__ __forceinline__ int of_lane(int x, int lane) { return __builtin_amdgcn_readlane(x, lane); }
#else
#define GLOBAL_SPACE
__device__ __forceinline__ int this_wave() { return (int)(threadIdx.x >> 5); }
__device__ __forceinline__ int of_lane(int x, int lane)
{ return __builtin_bit_cast(int, __shfl_xor(__builtin_bit_cast(float, x), (int)(threadIdx.x & 31) ^ lane, 32)); }
__device__ __forceinline__ unsigned lanes_where(bool x)
{
    int m = x ? (int)(1u << (threadIdx.x & 31)) : 0;
    for (int off = 16; off > 0; off >>= 1) m |= __builtin_bit_cast(int, __shfl_xor(__builtin_bit_cast(float, m), off, 32));
    return (unsigned)m;
}
#endif
// ---- the norms: a wave takes ROWS_A_WAVE rows one after the other, four elements a lane and step (width 128 NI) ----
typedef float f4 __attribute__((ext_vector_type(4)));
typedef _Float16 h4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ f4 wide(h4 x) { return __builtin_convertvector(x, f4); }
__device__ __forceinline__ float sum_of(f4 x) { return x[0] + x[1] + x[2] + x[3]; }
__device__ __forceinline__ float over_the_wave(float s)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
    return s;
}
// A row of x + y less its mean, and one over its deviation.
template <int NI>
__device__ __forceinline__ float centred(f4* v, const _Float16* x, const _Float16* y, int lane, float eps)
{
    constexpr float EACH = 1.f / (128 * NI);
    float s = 0.f, q = 0.f;
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        const int c = i * 128 + lane * 4;
        v[i] = wide(*(const h4*)(x + c)) + wide(*(const h4*)(y + c));
        s += sum_of(v[i]);
    }
    const float mean = over_the_wave(s) * EACH;
    #pragma unroll
    for (int i = 0; i < NI; ++i) { v[i] -= mean; q += sum_of(v[i] * v[i]); }
    return 1.f / sqrtf(over_the_wave(q) * EACH + eps);
}

// o = LN(x + y).
template <int NI>
__device__ __forceinline__ void norm_fwd(const _Float16* __restrict__ x, const _Float16* __restrict__ y,
                                         const float* __restrict__ w, const float* __restrict__ b,
                                         _Float16* __restrict__ o, int rows, float eps)
{
    const int lane = threadIdx.x, first = blockIdx.x * ROWS_A_WAVE;
    const int end = first + ROWS_A_WAVE < rows ? first + ROWS_A_WAVE : rows;
    f4 ws[NI], bs[NI];
    #pragma unroll
    for (int i = 0; i < NI; ++i) { ws[i] = *(const f4*)(w + i * 128 + lane * 4); bs[i] = *(const f4*)(b + i * 128 + lane * 4); }
    #pragma clang loop unroll(disable)
    for (int r = first; r < end; ++r) {
        const long long at = (long long)r * (128 * NI);
        f4 v[NI];
        const float by = centred<NI>(v, x + at, y + at, lane, eps);
        #pragma unroll
        for (int i = 0; i < NI; ++i)
            *(h4*)(o + at + i * 128 + lane * 4) = __builtin_convertvector(v[i] * by * ws[i] + bs[i], h4);
    }
}

// The gradient of that: du to the sum x + y, and each wave's part of the gradients to w and b, [waves, 2, width].
//
// The way back goes over the rows of a list (hip_turns.Listed): dout and du have a row for each of them in their order, and so
// have all the gradients below; x and y, as everything that the forward left, one for each row.
template <int NI>
__device__ __forceinline__ void norm_bwd(const _Float16* __restrict__ dout, const _Float16* __restrict__ x,
                                         const _Float16* __restrict__ y, const float* __restrict__ w,
                                         _Float16* __restrict__ du, float* __restrict__ parts, float eps,
                                         const int* __restrict__ listed)
{
    constexpr int D = 128 * NI;
    const scalars list = as_scalars(listed) + 1;
    const int rows = list[-1], lane = threadIdx.x, first = blockIdx.x * ROWS_A_WAVE;
    const int end = first + ROWS_A_WAVE < rows ? first + ROWS_A_WAVE : rows;
    if (first >= rows) return;
    f4 ws[NI], dw[NI], db[NI];
    #pragma unroll
    for (int i = 0; i < NI; ++i) { ws[i] = *(const f4*)(w + i * 128 + lane * 4); dw[i] = 0.f; db[i] = 0.f; }
    #pragma clang loop unroll(disable)
    for (int r = first; r < end; ++r) {
        const long long at = (long long)r * D, of = (long long)list[r] * D;
        f4 v[NI], g[NI];
        const float by = centred<NI>(v, x + of, y + of, lane, eps);
        float a = 0.f, c = 0.f;
        #pragma unroll
        for (int i = 0; i < NI; ++i) {
            g[i] = wide(*(const h4*)(dout + at + i * 128 + lane * 4));
            v[i] *= by;
            dw[i] += g[i] * v[i];
            db[i] += g[i];
            g[i] *= ws[i];
            a += sum_of(g[i]);
            c += sum_of(g[i] * v[i]);
        }
        a = over_the_wave(a) * (1.f / D);
        c = over_the_wave(c) * (1.f / D);
        #pragma unroll
        for (int i = 0; i < NI; ++i)
            *(h4*)(du + at + i * 128 + lane * 4) = __builtin_convertvector((g[i] - a - v[i] * c) * by, h4);
    }
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        float* to = parts + (long long)blockIdx.x * 2 * D + i * 128 + lane * 4;
        *(f4*)to = dw[i];
        *(f4*)(to + D) = db[i];
    }
}
// ---- the products: rows and weights float16, sums in float32 ----
typedef int i4v __attribute__((ext_vector_type(4)));
typedef i4v __attribute__((aligned(4))) i4u;
typedef int i8v __attribute__((ext_vector_type(8)));
typedef i8v __attribute__((aligned(4))) i8u;
typedef const CONSTANT_SPACE char* scalar_bytes;
typedef const GLOBAL_SPACE char* global_bytes;
__device__ __forceinline__ scalar_bytes scalars_at(const _Float16* p) { return (scalar_bytes)(__UINTPTR_TYPE__)p; }
#define SUMS_AT_ZERO(R, C) float acc[R][C]; \
    _Pragma("unroll") for (int r = 0; r < R; ++r) _Pragma("unroll") for (int c = 0; c < C; ++c) acc[r][c] = 0.f;

// Y = X P, X [rows, IN], P [IN / 2, OUT] of pairs (the two weights of a pair of inputs): TILE rows by 128 outputs a wave, four
// pairs of inputs a turn. The last wave ends at the last row, and so computes rows of the one before it again, to the
// same bits: X and Y have at least TILE rows. STORE 0: plus the bias; 1: that through the ReLU; 2: Y where the ReLU's output
// `other` is above zero, else 0; 3: Y plus `other`; 4: Y. On the way back X has the rows of the list `listed`, which says how
// many they are in the place of `rows`; the ReLU's output has a row for each row.
template <int IN, int OUT, int STORE>
__device__ __forceinline__ void product(const _Float16* __restrict__ x, const h2* __restrict__ pairs,
                                        const float* __restrict__ bias, const _Float16* __restrict__ other,
                                        _Float16* __restrict__ y, int rows, const int* __restrict__ listed)
{
    const int tile = blockIdx.y * WAVES + this_wave(), lane = threadIdx.x & 31;
    if (STORE >= 2) rows = as_scalars(listed)[0];
    if (tile * TILE >= rows) return;
    const int last = rows > TILE ? rows - TILE : 0;
    const int first = tile * TILE < last ? tile * TILE : last, m = blockIdx.x * 128 + lane * 4;
    const unsigned at_lane = lane * 16;
    const scalar_bytes xs = scalars_at(x) + (long long)first * IN * 2;
    global_bytes pv = (global_bytes)(const char*)(pairs + blockIdx.x * 128);
    SUMS_AT_ZERO(TILE, 4)
    #pragma clang loop unroll(disable)
    for (int at = 0; at < IN * 2; at += 16) {
        i4u a[TILE], b[4];
        #pragma unroll
        for (int r = 0; r < TILE; ++r) a[r] = *(const CONSTANT_SPACE i4u*)(xs + r * IN * 2 + at);
        #pragma unroll
        for (int p = 0; p < 4; ++p) b[p] = *(const GLOBAL_SPACE i4u*)(pv + p * OUT * 4 + at_lane);
        #pragma unroll
        for (int p = 0; p < 4; ++p)
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                #pragma unroll
                for (int r = 0; r < TILE; ++r)
                    acc[r][c] = __builtin_amdgcn_fdot2(of_int(a[r][p]), of_int(b[p][c]), acc[r][c], false);
        pv += 4 * OUT * 4;
    }
    const f4 b = STORE < 2 ? *(const f4*)(bias + m) : f4{0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int r = 0; r < TILE; ++r) {
        const long long to = (long long)(first + r) * OUT + m;
        f4 t = {acc[r][0], acc[r][1], acc[r][2], acc[r][3]};
        if (STORE < 2) t += b;
        if (STORE == 2 || STORE == 3) {
            const h4 o = *(const h4*)(other + (STORE == 2 ? (long long)as_scalars(listed)[1 + first + r] * OUT + m : to));
            if (STORE == 3) t += wide(o);
            #pragma unroll
            for (int c = 0; c < 4; ++c) if (STORE == 2 && !(o[c] > (_Float16)0)) t[c] = 0.f;
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) if (STORE == 1 && t[c] < 0.f) t[c] = 0.f;
        *(h4*)(y + to) = __builtin_convertvector(t, h4);
    }
}

// The same Y, to the bit, for an X that is mostly zero, as rows are behind a ReLU: a wave takes ON_TILE rows and ON_WIDE blocks
// of 128 outputs, and leaves out the pairs of inputs that are zero in all of its rows, which would add 0. It looks at 32 pairs at
// a time, one a lane, and what a lane has read of a pair goes to all of them through a scalar register. STORE: 0 or 3.
template <int IN, int OUT, int STORE>
__device__ __forceinline__ void product_on(const _Float16* __restrict__ x, const h2* __restrict__ pairs,
                                           const float* __restrict__ bias, const _Float16* __restrict__ other,
                                           _Float16* __restrict__ y, int rows, const int* __restrict__ listed)
{
    const int tile = blockIdx.y, lane = threadIdx.x;
    if (STORE == 3) rows = as_scalars(listed)[0];
    if (tile * ON_TILE >= rows) return;
    const int last = rows > ON_TILE ? rows - ON_TILE : 0;
    const int first = tile * ON_TILE < last ? tile * ON_TILE : last, block = blockIdx.x * ON_WIDE * 128;
    const unsigned at_lane = lane * 16, at_pair = lane * 4;
    const global_bytes xv = (global_bytes)(const char*)(x + (long long)first * IN);
    const global_bytes pv = (global_bytes)(const char*)(pairs + block);
    SUMS_AT_ZERO(ON_TILE, 4 * ON_WIDE)
    #pragma clang loop unroll(disable)
    for (int at = 0; at < IN / 2; at += 32) {
        int a[ON_TILE], any = 0;
        #pragma unroll
        for (int r = 0; r < ON_TILE; ++r) a[r] = *(const GLOBAL_SPACE int*)(xv + r * IN * 2 + at * 4 + at_pair);
        #pragma unroll
        for (int r = 0; r < ON_TILE; ++r) any |= a[r];
        unsigned on = lanes_where(any != 0);
        #pragma clang loop unroll(disable)
        while (on) {
            const int of = __builtin_ctz(on);
            on &= on - 1u;
            i4u b[ON_WIDE];
            int s[ON_TILE];
            #pragma unroll
            for (int q = 0; q < ON_WIDE; ++q)
                b[q] = *(const GLOBAL_SPACE i4u*)(pv + (long long)(at + of) * (OUT * 4) + q * 512 + at_lane);
            #pragma unroll
            for (int r = 0; r < ON_TILE; ++r) s[r] = of_lane(a[r], of);
            #pragma unroll
            for (int q = 0; q < ON_WIDE; ++q)
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    #pragma unroll
                    for (int r = 0; r < ON_TILE; ++r)
                        acc[r][4 * q + c] = __builtin_amdgcn_fdot2(of_int(s[r]), of_int(b[q][c]), acc[r][4 * q + c], false);
        }
    }
    #pragma unroll
    for (int q = 0; q < ON_WIDE; ++q) {
        const int m = block + q * 128 + lane * 4;
        const f4 b = STORE == 0 ? *(const f4*)(bias + m) : f4{0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int r = 0; r < ON_TILE; ++r) {
            const long long to = (long long)(first + r) * OUT + m;
            f4 t = {acc[r][4 * q], acc[r][4 * q + 1], acc[r][4 * q + 2], acc[r][4 * q + 3]};
            t += STORE == 0 ? b : wide(*(const h4*)(other + to));
            *(h4*)(y + to) = __builtin_convertvector(t, h4);
        }
    }
}

typedef _Float16 lane_inputs __attribute__((ext_vector_type(LANE), aligned(4)));
typedef float lane_sums __attribute__((ext_vector_type(LANE), aligned(4)));
// Two rows' part of 16 outputs by 32 LANE inputs: a and b the outputs' gradients (scalars), u and v a lane's inputs.
__device__ __forceinline__ void two_rows(float (&acc)[16][LANE], i8v a, i8v b, lane_inputs u, lane_inputs v)
{
    h2 pairs[LANE];
    #pragma unroll
    for (int c = 0; c < LANE; ++c) pairs[c] = h2{u[c], v[c]};
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const h2 low = low_halves(a[e], b[e]), high = high_halves(a[e], b[e]);
        #pragma unroll
        for (int c = 0; c < LANE; ++c) {
            acc[2 * e][c] = __builtin_amdgcn_fdot2(low, pairs[c], acc[2 * e][c], false);
            acc[2 * e + 1][c] = __builtin_amdgcn_fdot2(high, pairs[c], acc[2 * e + 1][c], false);
        }
    }
}

// A wave's part of G = dY^T X, [OUT, IN]: the 16 outputs from m by the 32 LANE inputs from k, summed over the rows of `list`, of
// which dY has those alone, in their order. Four rows are loaded together, a turn, and the next four's numbers with them; the
// rows left go two by two, a last odd one with zeros.
template <int IN, int OUT>
__device__ __forceinline__ void weight_gradient(const _Float16* __restrict__ dy, const _Float16* __restrict__ x,
                                                float* __restrict__ g, int m, int k, int rows, scalars list)
{
    typedef const GLOBAL_SPACE lane_inputs* inputs_at;
    typedef const CONSTANT_SPACE i4u* numbers_at;
    const unsigned at_lane = (threadIdx.x & 31) * LANE * 2;
    scalar_bytes ys = scalars_at(dy + m);
    const global_bytes xv = (global_bytes)(const char*)(x + k);
    SUMS_AT_ZERO(16, LANE)
    int n = 0;
    i4v at = *(numbers_at)list;
    #pragma clang loop unroll(disable)
    for (; n + 4 <= rows; n += 4) {
        i8u a[4]; lane_inputs u[4];
        const i4v next = *(numbers_at)(list + n + 4);
        #pragma unroll
        for (int l = 0; l < 4; ++l) a[l] = *(const CONSTANT_SPACE i8u*)(ys + l * OUT * 2);
        #pragma unroll
        for (int l = 0; l < 4; ++l) u[l] = *(inputs_at)(xv + (long long)at[l] * (IN * 2) + at_lane);
        two_rows(acc, a[0], a[1], u[0], u[1]);
        two_rows(acc, a[2], a[3], u[2], u[3]);
        ys += 4 * OUT * 2;
        at = next;
    }
    #pragma clang loop unroll(disable)
    for (; n + 2 <= rows; n += 2) {
        two_rows(acc, *(const CONSTANT_SPACE i8u*)ys, *(const CONSTANT_SPACE i8u*)(ys + OUT * 2),
                 *(inputs_at)(xv + (long long)list[n] * (IN * 2) + at_lane),
                 *(inputs_at)(xv + (long long)list[n + 1] * (IN * 2) + at_lane));
        ys += 2 * OUT * 2;
    }
    if (n < rows)
        two_rows(acc, *(const CONSTANT_SPACE i8u*)ys, i8v{}, *(inputs_at)(xv + (long long)list[n] * (IN * 2) + at_lane),
                 lane_inputs{});
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        lane_sums s;
        #pragma unroll
        for (int c = 0; c < LANE; ++c) s[c] = acc[r][c];
        *(lane_sums*)(g + (long long)(m + r) * IN + k + (threadIdx.x & 31) * LANE) = s;
    }
}

// The sum of `rows` rows' four elements at `at`, which lie `apart` of them from one row to the next. One wave goes over all
// the rows, so it sends the loads of SUM_ROWS rows out together: one at a time, this alone took longer than the products.
template <typename T>
__device__ __forceinline__ f4 sum_over_rows(const GLOBAL_SPACE T* at, int apart, int rows)
{
    f4 s = {0.f, 0.f, 0.f, 0.f};
    int n = 0;
    #pragma clang loop unroll(disable)
    for (; n + SUM_ROWS <= rows; n += SUM_ROWS) {
        T v[SUM_ROWS];
        #pragma unroll
        for (int l = 0; l < SUM_ROWS; ++l) v[l] = at[l * apart];
        #pragma unroll
        for (int l = 0; l < SUM_ROWS; ++l) s += __builtin_convertvector(v[l], f4);
        at += SUM_ROWS * apart;
    }
    #pragma clang loop unroll(disable)
    for (; n < rows; ++n) { s += __builtin_convertvector(*at, f4); at += apart; }
    return s;
}

// The gradients of a layer's parameters, float32, in one launch. A work group's task is a row of `told`: (linear, a first
// output, a first input), a part of that weight's gradient; (linear, a first output, -1), the sums over the rows that are its
// bias's; (4 or 5, a first column, 0), the sums of a norm's parts. Its waves take the next outputs or columns, if there are. The
// in-projection's rows are `listed0`'s, the others' `listed`'s.
__device__ __forceinline__ void gradients(
    const _Float16* const* dys, const _Float16* const* xs, float* const* gs, float* const* gbs,
    const float* const* parts, float* const* norms, const int* __restrict__ told,
    const int* __restrict__ listed0, const int* __restrict__ listed)
{
    constexpr int OUTS[4] = {3 * E, E, F, E};
    const scalars mine = as_scalars(told) + 4 * blockIdx.x;
    const int l = mine[0], k = mine[2], m = mine[1] + this_wave() * (l < 4 && k >= 0 ? 16 : 128), lane = threadIdx.x & 31;
    const scalars list = as_scalars(l == 0 ? listed0 : listed) + 1;
    const int rows = list[-1];
    if (m >= (l < 4 ? OUTS[l & 3] : 2 * E)) return;
    if (l < 4 && k >= 0) {
        if (l == 0) weight_gradient<E, 3 * E>(dys[0], xs[0], gs[0], m, k, rows, list);
        else if (l == 1) weight_gradient<E, E>(dys[1], xs[1], gs[1], m, k, rows, list);
        else if (l == 2) weight_gradient<E, F>(dys[2], xs[2], gs[2], m, k, rows, list);
        else weight_gradient<F, E>(dys[3], xs[3], gs[3], m, k, rows, list);
    } else if (l < 4) {
        const _Float16* const dy = l == 0 ? dys[0] : l == 1 ? dys[1] : l == 2 ? dys[2] : dys[3];
        *(f4*)((l == 0 ? gbs[0] : l == 1 ? gbs[1] : l == 2 ? gbs[2] : gbs[3]) + m + lane * 4) =
            sum_over_rows((const GLOBAL_SPACE h4*)(dy + m + lane * 4), OUTS[l & 3] / 4, rows);
    } else {
        *(f4*)((l == 4 ? norms[0] : norms[1]) + m + lane * 4) =
            sum_over_rows((const GLOBAL_SPACE f4*)((l == 4 ? parts[0] : parts[1]) + m + lane * 4), 2 * E / 4,
                          (rows + ROWS_A_WAVE - 1) / ROWS_A_WAVE);
    }
}
// ---- the rows drawn for the way back (wesnoth_ai/turn_trunk.py) ----
#define SURE 65536                                                         // the chance of a row that is listed for sure
// s plus the squares of a row's elements, a lane's own of each 128.
template <int NI>
__device__ __forceinline__ float plus_squares(float s, const _Float16* row, int lane)
{
    h4 v[NI];
    #pragma unroll
    for (int i = 0; i < NI; ++i) v[i] = *(const h4*)(row + i * 128 + lane * 4);
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        s = __builtin_amdgcn_fdot2(h2{v[i][0], v[i][1]}, h2{v[i][0], v[i][1]}, s, false);
        s = __builtin_amdgcn_fdot2(h2{v[i][2], v[i][3]}, h2{v[i][2], v[i][3]}, s, false);
    }
    return s;
}
// Each row's chance, in parts of SURE: `by` times the length of its gradient, one at most (and one for a number that is none).
// The gradient of a row at a layer's input is in three parts: dkdv [rows, 2 E], and dq and `past` (what goes past the
// attention) with a row for each that `before` counts; null for a part that is not there.
template <int NI>
__device__ __forceinline__ void chances(const _Float16* __restrict__ dkdv, const _Float16* __restrict__ dq,
                                        const _Float16* __restrict__ past, const int* __restrict__ before,
                                        int* __restrict__ chance, int rows, float by)
{
    constexpr int D = 128 * NI;
    const int lane = threadIdx.x, first = blockIdx.x * ROWS_A_WAVE;
    const int end = first + ROWS_A_WAVE < rows ? first + ROWS_A_WAVE : rows;
    #pragma clang loop unroll(disable)
    for (int r = first; r < end; ++r) {
        const int at = as_scalars(before)[r];
        float s = 0.f;
        if (dkdv) s = plus_squares<2 * NI>(s, dkdv + (long long)r * (2 * D), lane);
        if (as_scalars(before)[r + 1] > at) {
            s = plus_squares<NI>(s, past + (long long)at * D, lane);
            if (dq) s = plus_squares<NI>(s, dq + (long long)at * D, lane);
        }
        const float x = sqrtf(over_the_wave(s)) * by;
        const int c = !(x < 1.f) ? SURE : (int)(x * SURE);
        if (lane == 0) chance[r] = c == 0 && x > 0.f ? 1 : c;
    }
}
// The rows drawn by those chances, all with one comb: a row is listed if a multiple of SURE lies between the chances' sum before
// it and the sum with it, both plus `offset`. For an offset drawn evenly below SURE that has the row's chance. `scale`: one over
// it, for each listed row. `tally` takes the number of the listed rows on top of what it holds. One work group for all the rows.
__device__ __forceinline__ void draw(const int* __restrict__ chance, int* __restrict__ listed, int* __restrict__ before,
                                     float* __restrict__ scale, int* __restrict__ tally, int rows, int offset)
{
    __shared__ unsigned sums[DRAWING];
    const int lane = threadIdx.x, each = (rows + DRAWING - 1) / DRAWING;
    const int first = lane * each < rows ? lane * each : rows, end = first + each < rows ? first + each : rows;
    unsigned sum = 0;
    for (int r = first; r < end; ++r) sum += chance[r];
    sums[lane] = sum;
    __syncthreads();
    unsigned at = offset;
    for (int l = 0; l < lane; ++l) at += sums[l];
    for (int r = first; r < end; ++r) {
        const int c = chance[r], n = at / SURE;
        before[r] = n;
        at += c;
        if (at / SURE > n) { listed[1 + n] = r; scale[n] = (float)SURE / c; }
    }
    if (lane == DRAWING - 1) {
        const int n = at / SURE;
        before[rows] = listed[0] = n;
        *tally += n;
        for (int i = 1; i <= SPARE; ++i) listed[n + i] = 0;
    }
}
template <int NI>
__device__ __forceinline__ void put(_Float16* to, const _Float16* from, float by, bool there, int lane)
{
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        const int c = i * 128 + lane * 4;
        *(h4*)(to + c) = there ? __builtin_convertvector(wide(*(const h4*)(from + c)) * by, h4) : h4{0, 0, 0, 0};
    }
}
// The gradient of the rows of `listed` at a layer's input, from the parts `chances` reads, each row times its `scale` (null: as
// it is): that of q, k and v together, dqkv [listed, 3 E] (null: not there), and what goes past the attention, on [listed, E].
template <int NI>
__device__ __forceinline__ void take(const _Float16* __restrict__ dkdv, const _Float16* __restrict__ dq,
                                     const _Float16* __restrict__ past, const int* __restrict__ before,
                                     const int* __restrict__ listed, const float* __restrict__ scale,
                                     _Float16* __restrict__ dqkv, _Float16* __restrict__ on)
{
    constexpr int D = 128 * NI;
    const scalars list = as_scalars(listed) + 1;
    const int rows = list[-1], lane = threadIdx.x, first = blockIdx.x * ROWS_A_WAVE;
    const int end = first + ROWS_A_WAVE < rows ? first + ROWS_A_WAVE : rows;
    #pragma clang loop unroll(disable)
    for (int n = first; n < end; ++n) {
        const int r = list[n], at = as_scalars(before)[r];
        const bool there = as_scalars(before)[r + 1] > at;
        const float by = scale ? as_scalars(scale)[n] : 1.f;
        if (dqkv) {
            put<NI>(dqkv + (long long)n * (3 * D), dq + (long long)(there ? at : 0) * D, by, there, lane);
            put<2 * NI>(dqkv + (long long)n * (3 * D) + D, dkdv + (long long)r * (2 * D), by, true, lane);
        }
        put<NI>(on + (long long)n * D, past + (long long)(there ? at : 0) * D, by, there, lane);
    }
}
// The entry points for a network E wide with F hidden: the linears are 0 the in-projection (E to 3 E), 1 the
// out-projection (E to E), 2 the first of the feed-forward (E to F, a ReLU after it), 3 the second (F to E).
#define ENTRY(THREADS) extern "C" __global__ void __launch_bounds__(THREADS)
ENTRY(32) trunk_norm_fwd(const _Float16* x, const _Float16* y, const float* w, const float* b, _Float16* o, int rows, float eps)
{ norm_fwd<E / 128>(x, y, w, b, o, rows, eps); }
ENTRY(32) trunk_norm_bwd(const _Float16* dout, const _Float16* x, const _Float16* y, const float* w, _Float16* du, float* parts, float eps, const int* listed)
{ norm_bwd<E / 128>(dout, x, y, w, du, parts, eps, listed); }
#define PRODUCT(NAME, IN, OUT, STORE) \
ENTRY(32 * WAVES) trunk_##NAME(const _Float16* x, const h2* pairs, const float* bias, const _Float16* other, _Float16* y, int rows, const int* listed) \
{ product<IN, OUT, STORE>(x, pairs, bias, other, y, rows, listed); }
PRODUCT(fwd_0, E, 3 * E, 0) PRODUCT(fwd_1, E, E, 0) PRODUCT(fwd_2, E, F, 1)
PRODUCT(back_0, 3 * E, E, 3) PRODUCT(back_1, E, E, 4) PRODUCT(back_3, E, F, 2)
#define PRODUCT_ON(NAME, STORE) \
ENTRY(32) trunk_##NAME(const _Float16* x, const h2* pairs, const float* bias, const _Float16* other, _Float16* y, int rows, const int* listed) \
{ product_on<F, E, STORE>(x, pairs, bias, other, y, rows, listed); }
PRODUCT_ON(fwd_3, 0) PRODUCT_ON(back_2, 3)
ENTRY(32 * GRADIENT_WAVES) trunk_grads(
    const _Float16* dy0, const _Float16* dy1, const _Float16* dy2, const _Float16* dy3,
    const _Float16* x0, const _Float16* x1, const _Float16* x2, const _Float16* x3,
    float* g0, float* g1, float* g2, float* g3, float* gb0, float* gb1, float* gb2, float* gb3,
    const float* part1, const float* part2, float* norm1, float* norm2, const int* told, const int* listed0, const int* listed)
{
    const _Float16* const dys[4] = {dy0, dy1, dy2, dy3}; const _Float16* const xs[4] = {x0, x1, x2, x3};
    float* const gs[4] = {g0, g1, g2, g3}; float* const gbs[4] = {gb0, gb1, gb2, gb3};
    const float* const parts[2] = {part1, part2}; float* const norms[2] = {norm1, norm2};
    gradients(dys, xs, gs, gbs, parts, norms, told, listed0, listed);
}
ENTRY(32) trunk_chances(const _Float16* dkdv, const _Float16* dq, const _Float16* past, const int* before, int* chance, int rows, float by)
{ chances<E / 128>(dkdv, dq, past, before, chance, rows, by); }
ENTRY(DRAWING) trunk_draw(const int* chance, int* listed, int* before, float* scale, int* tally, int rows, int offset)
{ draw(chance, listed, before, scale, tally, rows, offset); }
ENTRY(32) trunk_take(const _Float16* dkdv, const _Float16* dq, const _Float16* past, const int* before, const int* listed, const float* scale, _Float16* dqkv, _Float16* on)
{ take<E / 128>(dkdv, dq, past, before, listed, scale, dqkv, on); }
'''


def lane_inputs(width: int, hidden: int) -> int:
    """The inputs a lane of a weight gradient's wave takes: 8 where the wave, 32 lanes of them, divides the linears' input
    sides, else 4. The more, the larger the products' share of the loop's instructions; six were slower than four."""
    return 8 if width % 256 == 0 and hidden % 256 == 0 else 4


def on_blocks(width: int) -> int:
    """The blocks of WIDE outputs that a wave of a product over the neurons that are on takes: the most, up to three, that
    divide the width's. The more, the fewer times the rows are read and searched."""
    return max(n for n in (1, 2, 3) if width // WIDE % n == 0)


def _source(width: int, hidden: int) -> str:
    text = _SOURCE
    for name, value in (("WIDTH", width), ("HIDDEN", hidden), ("TILE", TILE), ("GRADIENT_GROUP", _GRADIENT_WAVES),
                        ("GROUP", WAVES), ("NORM_ROWS", _NORM_ROWS), ("SUM_ROWS", _SUM_ROWS), ("DRAWING", _DRAWING),
                        ("SPARE", SPARE), ("ON_ROWS", ON_TILE), ("ON_BLOCKS", on_blocks(width)),
                        ("LANE", lane_inputs(width, hidden))):
        text = text.replace(name + "_VALUE", str(value))
    return scalar_source() + text


def pairs_for_rows(w: torch.Tensor) -> torch.Tensor:
    """A linear's float16 weight [outputs, inputs] as its product with rows reads it, [inputs / 2, outputs, 2]."""
    outputs, inputs = w.shape
    return w.view(outputs, inputs // 2, 2).transpose(0, 1).contiguous()


def pairs_for_gradients(w: torch.Tensor) -> torch.Tensor:
    """And as the way back reads it, [outputs / 2, inputs, 2]."""
    outputs, inputs = w.shape
    return w.view(outputs // 2, 2, inputs).transpose(1, 2).contiguous()


class TrunkKernels:
    """The module for one width and hidden size on one device. The linears by number: 0 the in-projection, 1 the
    out-projection, 2 the feed-forward's first (with the ReLU after it), 3 its second. Rows are float16 [rows, width]."""

    def __init__(self, device: torch.device, width: int, hidden: int):
        self.device, self.width = device, width
        self.hip, self.arch = hip_runtime(), device_arch(device)
        self.module = load_module(self.hip, compile_source(self.arch, _source(width, hidden), "wesnoth_trunk.hip"), device)
        self.fn = {name: module_function(self.hip, self.module, "trunk_" + name)
                   for name in ("norm_fwd", "norm_bwd", "grads", "chances", "draw", "take",
                                *(f"{way}_{n}" for way in ("fwd", "back") for n in range(4)))}
        self.outs, self.ins = (3 * width, width, hidden, width), (width, width, width, hidden)
        each, inputs = _GRADIENT_WAVES, 32 * lane_inputs(width, hidden)
        tasks = [(n, m, -1, 0) for n in range(4) for m in range(0, self.outs[n], WIDE * each)]      # the sums first: they
        tasks += [(4 + n, m, 0, 0) for n in range(2) for m in range(0, 2 * width, WIDE * each)]     # take a while alone
        tasks += [(n, m, k, 0) for n in range(4) for m in range(0, self.outs[n], 16 * each) for k in range(0, self.ins[n], inputs)]
        self.tasks = torch.tensor(tasks, dtype=torch.int32).to(device)

    def _rows(self, count: int, width: int) -> torch.Tensor:
        return torch.empty((count, width), dtype=torch.float16, device=self.device)

    def _launch(self, name: str, grid: Tuple[int, int], waves: int, args) -> None:
        launch(self.hip, self.fn[name], (*grid, 1), 32 * waves, args, self.device)

    def _product(self, name: str, width: int, x: torch.Tensor, pairs: torch.Tensor, bias: Optional[torch.Tensor],
                 other: Optional[torch.Tensor], listed: Optional[Listed] = None) -> torch.Tensor:
        rows, short = len(x), TILE - len(x)
        if short > 0:                                       # a wave computes TILE rows, there or not
            x, other = (None if t is None else F.pad(t, (0, 0, 0, short)) for t in (x, other))
        y = self._rows(len(x), width)
        rows_a_group, blocks, waves = (ON_TILE, on_blocks(width), 1) if name in _BEHIND_THE_RELU else (TILE * WAVES, 1, WAVES)
        self._launch(name, (width // (WIDE * blocks), -(-len(x) // rows_a_group)), waves,
                     [x, pairs, bias, other, y, len(x), None if listed is None else listed.rows])
        return y[:rows]

    def linear(self, n: int, x: torch.Tensor, pairs: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """Linear `n` of the rows x, with the ReLU for 2. `pairs`: `pairs_for_rows` of its weight; `bias`: float32."""
        return self._product(f"fwd_{n}", self.outs[n], x, pairs, bias, None)

    # The way back goes over the rows of a list (`hip_turns.Listed`): a gradient has a row for each of them, in their order, and
    # after these, up to the tensor's end, rows that hold nothing. What the forward left has every row.

    def back(self, n: int, dy: torch.Tensor, pairs: torch.Tensor, listed: Listed,
             other: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The gradient of linear `n`'s input: plus `other` for 0 and 2, whose input goes on into the residual sum; where
        `other`, the ReLU's output, is above zero for 3. `pairs`: `pairs_for_gradients` of its weight."""
        return self._product(f"back_{n}", self.ins[n], dy, pairs, None, other, listed)

    def norm(self, x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
        """The layer norm of x + y, with the float32 gain w and shift b."""
        o = self._rows(len(x), self.width)
        self._launch("norm_fwd", (-(-len(x) // _NORM_ROWS), 1), 1, [x, y, w, b, o, len(x), float(eps)])
        return o

    def norm_back(self, do: torch.Tensor, x: torch.Tensor, y: torch.Tensor, w: torch.Tensor,
                  eps: float, listed: Listed) -> Tuple[torch.Tensor, torch.Tensor]:
        """The gradient of the sum x + y, and the gain's and the shift's in parts, which `gradients` adds up."""
        waves = -(-len(x) // _NORM_ROWS)
        du = self._rows(len(x), self.width)
        parts = torch.empty((waves, 2, self.width), dtype=torch.float32, device=self.device)
        self._launch("norm_bwd", (waves, 1), 1, [do, x, y, w, du, parts, float(eps), listed.rows])
        return du, parts

    def draw(self, dkdv: Optional[torch.Tensor], dq: Optional[torch.Tensor], past: torch.Tensor, listed: Listed, under: float,
             offset: int, tally: torch.Tensor) -> Tuple[Listed, torch.Tensor]:
        """(Rows drawn by the length of their gradient at a layer's input, by what each one's is to be multiplied.) A row is
        drawn with the chance of its length over `under`, for sure from there on, and multiplied by one over that chance.
        The gradient: dkdv [rows, 2 width], that of its key and value, and, for the rows of `listed`, dq, its query's, and
        `past`, what goes past the attention; None for a part that is not there. `offset`: a number drawn evenly below SURE.
        `tally` (int32 [1]) takes on how many rows were drawn."""
        rows = len(listed.before) - 1
        if rows >= SURE:
            raise ValueError(f"a draw takes fewer than {SURE} rows, not {rows}")
        chance, drawn, before = (torch.empty(n, dtype=torch.int32, device=self.device) for n in (rows, 1 + rows + SPARE, rows + 1))
        scale = torch.empty(rows, dtype=torch.float32, device=self.device)
        self._launch("chances", (-(-rows // _NORM_ROWS), 1), 1, [dkdv, dq, past, listed.before, chance, rows, 1.0 / under])
        self._launch("draw", (1, 1), _DRAWING // 32, [chance, drawn, before, scale, tally, rows, int(offset)])
        return Listed(drawn, before), scale

    def take(self, dkdv: Optional[torch.Tensor], dq: Optional[torch.Tensor], past: torch.Tensor, listed: Listed, drawn: Listed,
             scale: Optional[torch.Tensor]) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """The gradient that `draw` reads, for the rows of `drawn`, times `scale` (None: as it is): (that of the query, the key
        and the value together [rows, 3 width], None without dkdv; what goes past the attention)."""
        rows = len(listed.before) - 1
        dqkv, on = None if dkdv is None else self._rows(rows, 3 * self.width), self._rows(rows, self.width)
        self._launch("take", (-(-rows // _NORM_ROWS), 1), 1, [dkdv, dq, past, listed.before, drawn.rows, scale, dqkv, on])
        return dqkv, on

    def gradients(self, dys: Sequence[torch.Tensor], xs: Sequence[torch.Tensor], parts: Sequence[torch.Tensor],
                  listed: Listed, listed_in: Optional[Listed] = None):
        """The float32 gradients of a layer's weights, biases and norms ([2, width], the gain's and the shift's), from its
        linears' output gradients and inputs and its norms' parts. `listed_in`: the in-projection's rows, if others."""
        def empty(*shape):
            return torch.empty(shape, dtype=torch.float32, device=self.device)
        weights, biases = [empty(o, i) for o, i in zip(self.outs, self.ins)], [empty(o) for o in self.outs]
        norms = [empty(2, self.width) for _ in range(2)]
        self._launch("grads", (len(self.tasks), 1), _GRADIENT_WAVES,
                     [*dys, *xs, *weights, *biases, *parts, *norms, self.tasks, (listed_in or listed).rows, listed.rows])
        return weights, biases, norms


# ---------------------------------------------------------------------
# On a device
# ---------------------------------------------------------------------

# By width and hidden size, then by device.
_kernels: Dict[Tuple[int, int], Dict[int, Optional[TrunkKernels]]] = {}


def trunk_kernels(device: torch.device, width: int, hidden: int) -> Optional[TrunkKernels]:
    """The kernels for a network of this shape, built and tested against float32 when first asked for; None where they do
    not serve (reported once in the log)."""
    if width % WIDE or hidden % WIDE or width > WIDEST:
        return None
    return _built(_kernels.setdefault((width, hidden), {}), device, lambda on: TrunkKernels(on, width, hidden), _self_test,
                  f"hip trunk kernels, {width} wide with {hidden} hidden")


def norm_and_gradients(t: torch.Tensor, gain: torch.Tensor, shift: torch.Tensor, eps: float, do: torch.Tensor):
    """A layer norm of the rows `t` and, for its output's gradient `do`, those of `t`, the gain and the shift, by their
    formulas. No autograd: the kernels are built inside a forward that a checkpoint takes again, whose hooks would hold a
    graph made here and run that forward from its backward (hip_attention_grad's `_self_test`)."""
    c = t - t.mean(-1, keepdim=True)
    s = (c.square().mean(-1, keepdim=True) + eps).sqrt()
    n, a = c / s, gain * do
    dt = (a - a.mean(-1, keepdim=True) - n * (a * n).mean(-1, keepdim=True)) / s
    return gain * n + shift, dt, (do * n).sum(0), do.sum(0)


def _first(t: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    """The rows `at` of t, and after them, up to its shape, rows that hold nothing: a gradient as the way back has it."""
    return torch.cat([t[at], torch.full_like(t[len(at):], float("nan"))])


def _drawn(kernels: TrunkKernels, parts: Sequence[Optional[torch.Tensor]], listed: Listed, at: torch.Tensor
           ) -> Tuple[Listed, torch.Tensor, float]:
    """Rows drawn, by the kernels, by the length of their gradient `parts`, (query's, key's and value's, past) with every row,
    of which the first and the last hold for the rows `at` alone: (the list, its rows, the relative error of what the
    gradients are multiplied by and of what is handed on, whichever is larger). Refuses a list that is none before any
    kernel or look-up goes by it."""
    (dq, dkdv, past), rows, device = parts, len(parts[-1]), kernels.device
    held = torch.zeros(rows, 1, device=device).index_fill(0, at, 1.0)
    whole = torch.cat([t.float() * by for t, by in ((dq, held), (dkdv, 1.0), (past, held)) if t is not None], dim=1)
    chance, tally = whole.norm(dim=1).clamp(max=1.0).cpu(), torch.zeros(1, dtype=torch.int32, device=device)
    dq, past = (None if t is None else _first(t, at) for t in (dq, past))
    drawn, scale = kernels.draw(dkdv, dq, past, listed, 1.0, SURE // 3, tally)
    numbers, before, n = drawn.rows.cpu().long(), drawn.before.cpu(), int(tally)
    went = torch.zeros(rows, dtype=torch.bool)
    if 0 < n <= rows and int(numbers[1:1 + n].min()) >= 0 and int(numbers[1:1 + n].max()) < rows:
        went[numbers[1:1 + n]] = True
    on = went.nonzero()[:, 0]
    if not (len(on) == n == int(numbers[0]) and torch.equal(numbers[1:1 + n + SPARE], F.pad(on, (0, SPARE)))
            and torch.equal(before, F.pad(went.cumsum(0), (1, 0)).int()) and abs(n - float(chance.sum())) < 1.01
            and went[chance == 1].all() and not went[chance == 0].any()):
        raise RuntimeError(f"a draw that is none: {n} of {rows} rows, {numbers.tolist()}, for the chances {chance.tolist()}")
    on = on.to(device)
    by = 1.0 / chance.to(device)[on]
    got = torch.cat([t[:n] for t in kernels.take(dkdv, dq, past, listed, drawn, scale) if t is not None], dim=1)
    want = whole[on] * by[:, None]
    return drawn, on, max(float((scale[:n] / by - 1).abs().max()), float((got.float() - want).norm() / want.norm()))


@torch.no_grad()
def errors(kernels: TrunkKernels, rows: int, seed: int = 0) -> Dict[str, float]:
    """The relative error of each kernel against float32, on `rows` rows drawn at random; the way back's over every row, and
    over rows that the kernels draw as in a pass: by a layer's output, and out of these by the gradient at its input."""
    gen, device, out = torch.Generator().manual_seed(seed), kernels.device, {}

    def rand(*shape, by=1.0, dtype=torch.float16):
        return (torch.randn(*shape, generator=gen) * by).to(device, dtype)

    def check(name, got, want):
        out[name] = float((got.float() - want).norm() / want.norm())
    width, eps = kernels.width, 1e-5
    every, all_rows = every_row(rows, device), torch.arange(rows, device=device)
    xs, dys = [rand(rows, i) for i in kernels.ins], [rand(rows, o, by=0.01) for o in kernels.outs]
    on = torch.rand(rows, kernels.ins[3], generator=gen) < 0.1           # the hidden neurons: a tenth, in some rows none or all
    on[::5], on[1::9] = False, True
    xs[3], dys[2] = (torch.where(on.to(device), t, 0) for t in (xs[3], dys[2]))
    ws = [rand(o, i, by=i ** -0.5) for o, i in zip(kernels.outs, kernels.ins)]
    with torch.autocast(device.type, enabled=False):
        long = torch.linspace(0.0, 2.0, rows)[:, None]                  # from no gradient to twice what is always drawn
        upper, up, out["a draw at an output"] = _drawn(
            kernels, (None, None, rand(rows, width, by=long * width ** -0.5)), every, all_rows)
        lower, low, out["a draw at an input"] = _drawn(
            kernels, [rand(rows, n * width, by=long * (4 * width) ** -0.5) for n in (1, 2, 1)], upper, up)
    # What is drawn at a layer's input is the in-projection's alone.
    ways = {"": [(every, all_rows)] * 2, ", drawn rows": [(lower, low), (upper, up)]}
    parts, wants = {name: [] for name in ways}, {name: [] for name in ways}
    with torch.autocast(device.type, enabled=False):
        for n, (x, dy, w) in enumerate(zip(xs, dys, ws)):
            b = rand(len(w), dtype=torch.float32)
            y = x.float() @ w.float().T + b
            check(f"linear {n}", kernels.linear(n, x, pairs_for_rows(w), b), F.relu(y) if n == 2 else y)
            other = None if n == 1 else rand(rows, kernels.ins[n], by=0.1)
            dx = dy.float() @ w.float()
            want = dx if n == 1 else torch.where(other > 0, dx, 0.0) if n == 3 else dx + other.float()
            for name, way in ways.items():
                listed, at = way[n > 0]
                got = kernels.back(n, _first(dy, at), pairs_for_gradients(w), listed,
                                   other if n in (1, 3) else _first(other, at))
                check(f"its input's gradient {n}{name}", got[:len(at)], want[at])
        for n in range(2):
            x, y, do = rand(rows, width, by=3.0), rand(rows, width), rand(rows, width, by=0.01)
            gain, shift = 0.5 + rand(width, dtype=torch.float32).abs(), rand(width, dtype=torch.float32)
            added = x.float() + y.float()
            check(f"norm {n}", kernels.norm(x, y, gain, shift, eps), norm_and_gradients(added, gain, shift, eps, do.float())[0])
            for name, (_, (listed, at)) in ways.items():
                _, du, dgain, dshift = norm_and_gradients(added[at], gain, shift, eps, do.float()[at])
                got, part = kernels.norm_back(_first(do, at), x, y, gain, eps, listed)
                check(f"its input's gradient, norm {n}{name}", got[:len(at)], du)
                parts[name].append(part)
                wants[name].append(torch.stack([dgain, dshift]))
        for name, way in ways.items():
            of = [way[n > 0][1] for n in range(4)]
            weights, biases, norms = kernels.gradients([_first(dy, at) for dy, at in zip(dys, of)], xs, parts[name],
                                                       way[1][0], way[0][0])
            for n, (x, dy, at) in enumerate(zip(xs, dys, of)):
                check(f"weight's gradient {n}{name}", weights[n], dy[at].float().T @ x[at].float())
                check(f"bias's gradient {n}{name}", biases[n], dy[at].float().sum(0))
            for n in range(2):
                check(f"norm's gradients {n}{name}", norms[n], wants[name][n])
    return out


def _self_test(kernels: TrunkKernels, _device: torch.device) -> None:
    """The kernels against float32 on fewer rows than a wave takes, and on a count that is odd and ends inside a tile."""
    for rows in (7, 5 * TILE + 7):
        worst = {name: e for name, e in errors(kernels, rows).items() if not e <= 2e-3}
        if worst:
            raise RuntimeError(f"self-test of the trunk's kernels on {rows} rows: {worst}")
