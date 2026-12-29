"""The HIP kernels run on the processor, for tests where there is no card.

`on_the_host()` puts a processor build in the place of hiprtc and the HIP
runtime under wesnoth_ai/hip_kernels.py's functions, so the kernel classes and
their launches run as they are, from the same sources, on tensors of the CPU.
The numbers are the kernels' up to the rounding of the dot products and of
exp2f; the times say nothing about the card's.

What it catches that the card does not tell, or tells by a fault that only a
restart of the machine mends:
- a read or a write outside a tensor. Each tensor of a launch is copied beside
  a page that nobody may touch, so the process ends there;
- one outside an array of shared memory or of a thread's own, and a misaligned
  one (clang's sanitizers, as traps: the process ends too);
- what depends on the order in which threads or blocks run between two
  barriers. Each launch runs twice, the second time in the opposite order and
  against the page on the other side, and must give the same bits;
- a wave whose threads do not all come to the same barrier or shuffle.

A block's threads are coroutines that change where they wait. Needs clang
(`clang_path`): CI's machines have one, and so has the ROCm SDK beside torch.
Since a fault ends the process, tests/test_host_kernels.py runs each check in
one of its own.
"""
from __future__ import annotations

import _ctypes
import ctypes
import mmap
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Callable, Dict, List, Optional
from unittest import mock

import numpy as np
import torch

from wesnoth_ai import hip_attention_grad, hip_distance, hip_elementwise, hip_kernels, hip_trunk, hip_turns

WINDOWS = sys.platform == "win32"
MOST_ARGS, MOST_THREADS = 32, 256
SANITIZERS = "array-bounds,object-size,alignment,shift,signed-integer-overflow,integer-divide-by-zero"

# The kernels take Microsoft's calling convention on either system: from the fifth argument on, each is eight bytes of the
# stack whatever its type, so one call serves them all (no float is among the first four, which `launched` checks).
_SHIM = r'''
#ifdef _WIN32
#define EXPORTED extern "C" __declspec(dllexport)
#define __global__ __declspec(dllexport)
extern "C" int _fltused = 0;
extern "C" __attribute__((no_builtin)) void* memset(void* p, int c, unsigned long long n)
{ for (unsigned long long i = 0; i < n; ++i) ((volatile char*)p)[i] = (char)c; return p; }
extern "C" __attribute__((no_builtin)) void* memcpy(void* p, const void* q, unsigned long long n)
{ for (unsigned long long i = 0; i < n; ++i) ((volatile char*)p)[i] = ((const char*)q)[i]; return p; }
#else
#define EXPORTED extern "C" __attribute__((visibility("default")))
#define __global__ __attribute__((ms_abi, visibility("default")))
#endif
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(n)
#define __shared__ static
typedef unsigned long long u64;
struct Dim3 { int x, y, z; };
static Dim3 blockIdx, gridDim, threadIdx, blockDim;

typedef _Float16 shim_h2 __attribute__((ext_vector_type(2)));
static inline float shim_fdot2(shim_h2 a, shim_h2 b, float c, bool)
{ return (float)((double)(float)a.x * (float)b.x + (double)(float)a.y * (float)b.y + c); }
static inline float shim_exp2f(float x)
{
    if (x != x) return x;
    if (x >= 128.f) return __builtin_inff();
    if (x < -126.f) return 0.f;                       // the card's instruction flushes a denormal result
    const int i = (int)(x + 1000.5f) - 1000;
    const double y = ((double)x - i) * 0.69314718055994531;
    double term = 1., sum = 1.;
    for (int n = 1; n < 16; ++n) { term *= y / n; sum += term; }
    union { u64 b; double d; } two = {(u64)(1023 + i) << 52};
    return (float)(sum * two.d);
}
static inline float shim_log2f(float x)
{
    if (!(x > 0.f)) return x == 0.f ? -__builtin_inff() : __builtin_nanf("");
    if (x == __builtin_inff()) return x;
    union { double d; u64 b; } u = {(double)x};
    int e = (int)(u.b >> 52) - 1023;
    u.b = (u.b & ((1ull << 52) - 1)) | (1023ull << 52);
    if (u.d > 1.4142135623730951) { u.d *= .5; ++e; }
    const double z = (u.d - 1.) / (u.d + 1.);
    double power = z, sum = 0.;
    for (int n = 1; n < 40; n += 2) { sum += power / n; power *= z * z; }
    return (float)(e + 2. * sum * 1.4426950408889634);
}
static inline float shim_fmaf(float a, float b, float c) { return (float)((double)a * b + c); }
static inline float shim_fmaxf(float a, float b) { return a != a ? b : b != b ? a : a > b ? a : b; }
#define __builtin_amdgcn_fdot2 shim_fdot2
#define __builtin_amdgcn_exp2f shim_exp2f
#define log2f shim_log2f
#define fmaxf shim_fmaxf
#define __builtin_fmaf shim_fmaf
#define sqrtf __builtin_sqrtf

#define MOST_THREADS MOST_THREADS_VALUE
#define WAVE 32
#define STACK_BYTES (256 * 1024)
static __attribute__((aligned(64))) char stacks[MOST_THREADS][STACK_BYTES];
static void *main_at, *thread_at[MOST_THREADS];       // where each coroutine stands: its stack pointer
enum Waits { NOT, AT_A_BARRIER, AT_A_SHUFFLE, OVER };
static Waits waits[MOST_THREADS];
static int running;
static u64 given[MOST_ARGS_VALUE];
static void* kernel;

// Leaves this coroutine at *from and goes on with the one that stands at `to`.
__attribute__((noinline)) static void change(void** from, void* to)
{
    __asm__ volatile(
        "pushq %%rbp\n\t" "leaq 1f(%%rip), %%rax\n\t" "pushq %%rax\n\t" "movq %%rsp, (%0)\n\t" "movq %1, %%rsp\n\t"
        "retq\n" "1:\n\t" "popq %%rbp\n\t"
        : : "c"(from), "d"(to)
        : "rax", "rbx", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "memory", "cc",
          "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
          "xmm13", "xmm14", "xmm15");
}
static inline void wait_at(Waits what)
{
    waits[running] = what;
    change(&thread_at[running], main_at);
}
static inline void __syncthreads() { wait_at(AT_A_BARRIER); }
// What each thread tells its wave, by turns in two places: the first to go on may tell the next before all have read.
static float told[2][MOST_THREADS];
static bool turn[MOST_THREADS];
static inline float __shfl_xor(float x, int mask, int)
{
    const int t = running;
    told[turn[t]][t] = x;
    wait_at(AT_A_SHUFFLE);
    const float got = told[turn[t]][t ^ mask];
    turn[t] = !turn[t];
    return got;
}

#define TWO(i) u64, u64
typedef void (__attribute__((ms_abi)) *Kernel)(ALL_U64_VALUE);
__attribute__((noinline)) static void thread()
{
    for (;;) {
        ((Kernel)kernel)(ALL_GIVEN_VALUE);
        wait_at(OVER);
    }
}

// Every block of a launch, thread after thread between two waits; `backwards`: the blocks and the threads in the
// opposite order. 0, or 1 when threads of a wave wait for different things, or waves that are not over do.
EXPORTED int run(void* fn, const u64* args, int n_args, int threads, int gx, int gy, int gz, int backwards)
{
    kernel = fn;
    for (int i = 0; i < MOST_ARGS_VALUE; ++i) given[i] = i < n_args ? args[i] : 0;
    gridDim = {gx, gy, gz};
    blockDim = {threads, 1, 1};
    for (int t = 0; t < threads; ++t) {
        u64* top = (u64*)(stacks[t] + STACK_BYTES) - 8;
        *top = (u64)&thread;
        thread_at[t] = top;
    }
    const long long blocks = (long long)gx * gy * gz;
    for (long long b = 0; b < blocks; ++b) {
        const long long at = backwards ? blocks - 1 - b : b;
        blockIdx = {(int)(at % gx), (int)(at / gx % gy), (int)(at / gx / gy)};
        for (int t = 0; t < threads; ++t) { waits[t] = NOT; turn[t] = false; }
        for (Waits what = NOT; what != OVER;) {
            for (int i = 0; i < threads; ++i) {
                running = backwards ? threads - 1 - i : i;
                if (waits[running] == OVER) continue;
                threadIdx = {running, 0, 0};
                change(&main_at, thread_at[running]);
            }
            what = OVER;
            for (int t = 0; t < threads; ++t) {
                if (waits[t] != waits[t / WAVE * WAVE] || (waits[t] != OVER && what != OVER && waits[t] != what)) return 1;
                if (waits[t] != OVER) what = waits[t];
            }
        }
    }
    return 0;
}
'''


def clang_path() -> Optional[str]:
    beside = Path.home() / "venvs" / "wesnoth_rocm" / "Lib" / "site-packages" / "_rocm_sdk_core"    # docs/new_machine.md
    sdk = beside / "lib" / "llvm" / "bin" / "clang.exe"
    return shutil.which("clang") or (str(sdk) if sdk.is_file() else None)


def compiled(source: str, name: Path) -> ctypes.CDLL:
    """`source` built for this processor, as the library `name`."""
    shim = (_SHIM.replace("MOST_THREADS_VALUE", str(MOST_THREADS)).replace("MOST_ARGS_VALUE", str(MOST_ARGS))
            .replace("ALL_U64_VALUE", ", ".join(["u64"] * MOST_ARGS))
            .replace("ALL_GIVEN_VALUE", ", ".join(f"given[{i}]" for i in range(MOST_ARGS))))
    text = shim + source.replace("#pragma unroll\n", "\n")               # the same loops, a third of the build
    code, library = name.with_suffix(".cpp"), name.with_suffix(".dll" if WINDOWS else ".so")
    code.write_text(text, encoding="utf-8")
    system = (["--target=x86_64-pc-windows-msvc", "-fuse-ld=lld", "-Xlinker", "/noentry", "-mno-stack-arg-probe"]
              if WINDOWS else ["-fPIC", "-fvisibility=hidden"])
    done = subprocess.run([clang_path(), "-std=c++17", "-O2", "-mavx2", "-mf16c", "-mno-red-zone", "-w", "-shared",
                           "-nostdlib", "-ffp-contract=off", "-fno-math-errno", f"-fsanitize={SANITIZERS}",
                           "-fsanitize-trap=all", *system, str(code), "-o", str(library)], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"clang: {done.stderr[:3000]}")
    return ctypes.CDLL(str(library))


class _Beside:
    """A copy of `size` bytes at `address` that touches a page nobody may
    touch: the one after it, or the one before it (`first`)."""

    def __init__(self, address: int, size: int, first: bool):
        page = mmap.PAGESIZE
        room = -(-size // page) * page
        self.size, self.source = size, address
        if WINDOWS:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.VirtualAlloc.restype = ctypes.c_void_p
            self.base = kernel32.VirtualAlloc(None, ctypes.c_size_t(room + 2 * page), 0x3000, 0x04)
            was = ctypes.c_uint32()
            for at in (0, room + page):
                assert kernel32.VirtualProtect(ctypes.c_void_p(self.base + at), ctypes.c_size_t(page), 0x01,
                                               ctypes.byref(was)), ctypes.get_last_error()
            self._free = lambda: kernel32.VirtualFree(ctypes.c_void_p(self.base), ctypes.c_size_t(0), 0x8000)
        else:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.mmap.restype = ctypes.c_void_p
            libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_long]
            self.base = libc.mmap(None, room + 2 * page, mmap.PROT_READ | mmap.PROT_WRITE,
                                  mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
            for at in (0, room + page):
                assert libc.mprotect(ctypes.c_void_p(self.base + at), ctypes.c_size_t(page), 0) == 0, ctypes.get_errno()
            self._free = lambda: libc.munmap(ctypes.c_void_p(self.base), ctypes.c_size_t(room + 2 * page))
        self.address = self.base + page + (0 if first else room - size)
        ctypes.memmove(self.address, address, size)
        self.before = self.bytes()

    def bytes(self) -> bytes:
        return ctypes.string_at(self.address, self.size)

    def give_back(self) -> None:
        """The bytes that the launch changed: those between a tensor's
        elements can be another's of the same launch (dq, dk and dv beside
        each other)."""
        if not self.size:
            return
        after, before = (np.frombuffer(b, np.uint8) for b in (self.bytes(), self.before))
        there = np.ctypeslib.as_array(ctypes.cast(self.source, ctypes.POINTER(ctypes.c_uint8)), (self.size,))
        changed = after != before
        there[changed] = after[changed]

    def free(self) -> None:
        self._free()


def _extent(t: torch.Tensor) -> int:
    """The bytes from a tensor's first element to the end of its last one."""
    return 0 if t.numel() == 0 else (sum((n - 1) * s for n, s in zip(t.shape, t.stride())) + 1) * t.element_size()


def launched(library: ctypes.CDLL, fn: ctypes.c_void_p, grid, threads: int, args) -> None:
    """hip_kernels.launch on the processor, both ways round (module docstring)."""
    assert len(args) <= MOST_ARGS and threads <= MOST_THREADS and threads % 32 == 0 and min(grid) > 0
    assert not any(isinstance(a, float) for a in args[:4]), "a float among the first four arguments goes another way"
    results: List[List[bytes]] = []
    for backwards in (0, 1):
        held = {i: _Beside(a.data_ptr(), _extent(a), first=bool(backwards)) for i, a in enumerate(args)
                if isinstance(a, torch.Tensor)}
        slots = (ctypes.c_uint64 * MOST_ARGS)()
        for i, a in enumerate(args):
            if i in held:
                slots[i] = held[i].address
            elif isinstance(a, float):
                slots[i] = int.from_bytes(bytes(ctypes.c_float(a)), "little")
            elif a is not None:
                slots[i] = int(a) & 0xFFFFFFFF
        status = library.run(fn, slots, len(args), threads, *(int(g) for g in grid), backwards)
        assert status == 0, "a block's threads do not come to the same barrier"
        results.append([b.bytes() for b in held.values()])
        if backwards:
            assert results[0] == results[1], "the result depends on the order of the threads or of the blocks"
            for b in held.values():
                b.give_back()
        for b in held.values():
            b.free()


@contextmanager
def on_the_host(change: Callable[[str], str] = lambda source: source):
    """The HIP modules serve tensors of the CPU inside, by their kernels built
    for the processor and self-tested as on a card. `change`: applied to each
    source first."""
    libraries: List[ctypes.CDLL] = []
    built: Dict = {}

    def load_module(hip, source: str, device) -> ctypes.CDLL:
        libraries.append(compiled(change(source), folder / f"kernels_{len(libraries)}"))
        return libraries[-1]

    def once(key, build, test, device):
        if key not in built:
            kernels = build(device)
            test(kernels, device)
            built[key] = kernels
        return built[key]

    def of(module) -> Dict:
        """The stand-ins for what `module` has of these names."""
        return {
            "compile_source": lambda arch, source, name="": source,
            "hip_runtime": lambda: None,
            "device_arch": lambda device: "x86",
            "load_module": load_module,
            "module_function": lambda hip, library, name: (library, ctypes.cast(getattr(library, name), ctypes.c_void_p)),
            "launch": lambda hip, fn, grid, threads, args, device: launched(*fn, grid, threads, args),
            "_built": lambda cache, device, build, test, what: once(what, build, test, device),
            "_kernels_for": lambda device: once(module.__name__, module._DeviceKernels, lambda *_: None, device),
            "hip_varlen_applies": lambda device, dtype, d=None: dtype == torch.float16 and d in hip_kernels.HEAD_DIMS,
        }

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as made, ExitStack() as patches:
        folder = Path(made)
        for module in (hip_kernels, hip_attention_grad, hip_distance, hip_elementwise, hip_trunk, hip_turns):
            for name, stand_in in of(module).items():
                if hasattr(module, name):
                    patches.enter_context(mock.patch.object(module, name, stand_in))
        try:
            yield
        finally:
            for library in libraries:               # a library that is loaded cannot be deleted on Windows
                (_ctypes.FreeLibrary if WINDOWS else _ctypes.dlclose)(library._handle)
