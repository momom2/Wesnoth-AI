"""What a dot product and its operands cost on the card, to design kernels by.

    <ROCm python> dots.py TREE OUT.json

1. Loops of 64 dot products written in the machine's own language, nothing read from memory: with a scalar operand, with
   an operand shared by a row of 16 lanes (row_share), with the registers read in one bank or in several, and with few
   sums that wait for each other; at 1, 2, 4, 8 and 12 waves a SIMD.
2. Lines of 64 bytes read by the scalar cache and by the vector cache (16 lanes a line), from regions of 8 KB to 64 MB,
   with 4 and with 16 dot products a line."""
import json
import sys
import time


def loop(name, body, shown=64):
    clobbers = ", ".join([f'"v{i}"' for i in range(4, 72)] + [f'"s{i}"' for i in range(20, 30)] + ['"scc"'])
    text = "".join(f'"  {line}\\n"\n' for line in (
        [f"v_mov_b32_e32 v{i}, 0x2e662e66" for i in range(4, 8)] + [f"s_mov_b32 s{i}, 0x2e662e66" for i in range(20, 28)]
        + [f"v_mov_b32_e32 v{i}, 0" for i in range(8, 72)] + ["s_mov_b32 s28, %0", f"{name}_%=:"]
        + body + ["s_add_i32 s28, s28, -1", "s_cmp_lg_u32 s28, 0", f"s_cbranch_scc1 {name}_%="]))
    return (f'extern "C" __global__ void __launch_bounds__(32) {name}(float* out, int turns)\n{{\n'
            f'    asm volatile({text} : : "s"(turns) : {clobbers});\n    out[blockIdx.x * 32 + threadIdx.x] = 1.f;\n}}\n')


def dots(form, bank_x, bank_mine, sums=64, first=0):
    """64 dot products; sum i's register is 8 + i % sums, in bank i % 4; the operands stand `bank` banks further."""
    lines = []
    for i in range(64):
        r = i % sums
        mine, x = f"v{4 + (r + bank_mine) % 4}", f"v{4 + (r + bank_x) % 4}"
        lines.append({"scalar": f"v_dot2c_f32_f16_e32 v{8 + r}, s{20 + i % 8}, {mine}",
                      "vector": f"v_dot2c_f32_f16_e32 v{8 + r}, {x}, {mine}",
                      "shared": f"v_dot2c_f32_f16_dpp v{8 + r}, {x}, {mine} row_share:{i % 16} row_mask:0xf bank_mask:0xf",
                      "long": f"v_dot2_f32_f16 v{8 + r}, s{20 + i % 8}, {mine}, v{8 + r}"}[form])
    return lines


LOOPS = {
    "scalar_apart": dots("scalar", 0, 1), "scalar_one_bank": dots("scalar", 0, 0),
    "scalar_quarter_in_one_bank": [a if i % 4 else b for i, (a, b) in enumerate(zip(dots("scalar", 0, 1), dots("scalar", 0, 0)))],
    "vector_apart": dots("vector", 2, 1), "vector_one_bank": dots("vector", 0, 0),
    "shared_apart": dots("shared", 2, 1), "shared_one_bank": dots("shared", 0, 0),
    "long_apart": dots("long", 0, 1),
    "two_sums": dots("scalar", 0, 1, sums=2), "four_sums": dots("scalar", 0, 1, sums=4), "eight_sums": dots("scalar", 0, 1, sums=8),
}
MEMORY = r'''
typedef unsigned int u16_ __attribute__((ext_vector_type(16)));
typedef const __attribute__((address_space(4))) u16_* line_;
typedef const __attribute__((address_space(1))) char* global_bytes;
__device__ __forceinline__ h2 pair_from(unsigned x) { h2 y; __builtin_memcpy(&y, &x, 4); return y; }
// `turns` lines a wave, one after the other from a place of its own, `mask` + 1 lines in all; DOTS products a line.
template <int DOTS> __device__ __forceinline__ void by_scalar(const char* data, float* out, int turns, int mask, int apart)
{
    float acc[16]; const h2 v = pair_from(0x2e662e66 + threadIdx.x);
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
    unsigned at = blockIdx.x * apart;
    #pragma clang loop unroll(disable)
    for (int t = 0; t < turns; t += 4) {
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u16_ x = *(line_)(__UINTPTR_TYPE__)(data + (long long)((at + l * 5) & mask) * 64);
            #pragma unroll
            for (int i = 0; i < DOTS; ++i) acc[i] = __builtin_amdgcn_fdot2(pair_from(x[i]), v, acc[i], false);
        }
        at += 20;
    }
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) s += acc[i];
    out[blockIdx.x * 32 + threadIdx.x] = s;
}
template <int DOTS> __device__ __forceinline__ void by_vector(const char* data, float* out, int turns, int mask, int apart)
{
    float acc[16]; const h2 v = pair_from(0x2e662e66 + threadIdx.x); const unsigned lane = 4 * (threadIdx.x & 15);
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
    unsigned at = blockIdx.x * apart;
    #pragma clang loop unroll(disable)
    for (int t = 0; t < turns; t += 4) {
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const global_bytes row = (global_bytes)data + (long long)((at + l * 5) & mask) * 64;
            const h2 x = *(const __attribute__((address_space(1))) h2*)(row + lane);
            #pragma unroll
            for (int i = 0; i < DOTS; ++i) acc[i] = __builtin_amdgcn_fdot2(x, v, acc[i], false);
        }
        at += 20;
    }
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) s += acc[i];
    out[blockIdx.x * 32 + threadIdx.x] = s;
}
#define MEM(N) \
extern "C" __global__ void __launch_bounds__(32) lines_scalar_##N(const char* data, float* out, int turns, int mask, int apart) { by_scalar<N>(data, out, turns, mask, apart); } \
extern "C" __global__ void __launch_bounds__(32) lines_vector_##N(const char* data, float* out, int turns, int mask, int apart) { by_vector<N>(data, out, turns, mask, apart); }
MEM(4)
MEM(16)
'''
SOURCE = "".join(loop(n, b) for n, b in LOOPS.items()) + MEMORY

if __name__ == "__main__":
    tree, out = sys.argv[1], sys.argv[2]
    sys.path.insert(0, tree)
    import numpy as np
    import torch
    from wesnoth_ai import hip_kernels as hk
    D = torch.device("cuda", 0)
    hip = hk.hip_runtime()
    HEAD = "typedef _Float16 h2 __attribute__((ext_vector_type(2)));\n"
    module = hk.load_module(hip, hk.compile_source(hk.device_arch(D), HEAD + SOURCE, "dots.hip"), D)
    wait = torch.cuda.synchronize
    sink = torch.zeros(1024 * 32, device=D)
    done = []
    def timed(fn, grid, args, rounds=5):
        hk.launch(hip, fn, grid, 32, args, D)
        ms = []
        for _ in range(rounds):
            wait()
            t = time.perf_counter()
            for _ in range(4):
                hk.launch(hip, fn, grid, 32, args, D)
            wait()
            ms.append(1e3 * (time.perf_counter() - t) / 4)
        return float(np.median(ms))
    print("TFLOP/s of 64 dot products a turn, by waves a SIMD (17.9 at one a clock)", flush=True)
    for name in LOOPS:
        fn, row = hk.module_function(hip, module, name), {}
        for waves in (1, 2, 4, 8, 12):
            ms = timed(fn, (56 * waves, 1, 1), [sink, 6000 // waves])
            row[waves] = round(64 * (6000 // waves) * 56 * waves * 32 * 4 / ms / 1e9, 2)
        print(f"  {name:28s}", row, flush=True)
        done.append({"loop": name, "tflops": row})
    data = torch.zeros(64 << 20, dtype=torch.uint8, device=D)
    print("lines of 64 bytes: GB/s (and TFLOP/s) by the region's size, 8 waves a SIMD", flush=True)
    for name in ("lines_scalar_4", "lines_vector_4", "lines_scalar_16", "lines_vector_16"):
        fn, row = hk.module_function(hip, module, name), {}
        for kb in (8, 64, 512, 4096, 65536):
            turns, waves = 4000, 448
            ms = timed(fn, (waves, 1, 1), [data, sink, turns, kb * 16 - 1, 7919])
            row[kb] = (round(turns * waves * 64 / ms / 1e6), round(turns * waves * int(name.split("_")[-1]) * 32 * 4 / ms / 1e9, 2))
        print(f"  {name:28s}", row, flush=True)
        done.append({"lines": name, "gb_s_and_tflops": row})
    with open(out, "w", encoding="utf-8") as f:
        json.dump(done, f, indent=1)
