# The compiled code under the training: what runs on the card, how fast, and what the card allows

Read on 2026-12-28, on `main` at dc6aa4e7, for the session that designs the next weeks' work.
Read only: nothing ran on the card, no network was run, nothing changed in the project or in the run.
Kernels were compiled, assembled and disassembled offline, with the tools in the ROCm venv.

**How each number is marked**

- **[M]** measured on this card, with its record.
- **[C]** computed from shapes, from a compiled kernel, or from a model fitted to measurements.
- **[R]** read in a binary: disassembled, or compiled offline and counted.
- **[P]** a public source; its card is named where it is not ours.
- **[G]** a guess; what it rests on is said.

"prereg" is `docs/large_network_prereg_20261204.md`. "pass-time" and "play-time" are the two companion
reports in this folder (`pass-time.md`, `play-time.md`); I take their time models for the present mode.
A **time step** is one forward or backward over the decisions that at most 4 game-sides take at the same
index; its **rows** are the tokens of those decisions together. FLOP counts 2 for a multiply and an add.

---

## 0. The answer in short

1. **The matrix products** take about 60% of a time step. The library's inner loop is good: 1,024 of its
   1,156 instructions are the fp16 dot product [R]. It runs at about 13 TFLOP/s where it is busy (11.5 to
   14.6 by shape), 73% of the card's peak [C from M]. The loss is around it: tiles that do not fit and uneven dealing (13% of the
   products' time), a pass of its own for each bias, casts and sums of the weights' gradient, and 0.13 ms a
   call that nobody has explained.
2. **The attention** is 11% of the arithmetic and 20 to 25% of the time. It runs at 3.2 TFLOP/s, 18% of the
   peak. **The likely reason** [C, not yet tested on the card]: at heads of 64 each thread serves one query row, so every dot product needs its
   own read from shared memory (LDS), and all 32 lanes read the same value. As compiled today (workgroup
   mode), the LDS cannot feed more than about 4.6 TFLOP/s of that. The same model gives the rates recorded
   at heads of 32 within 6% (one row a thread) and explains why three rows read 9.5.
3. **One compile option** (`-mcumode`) gives the LDS 1.7 times its bandwidth [P, read on a larger card of the
   family]. It should take 19 to 27% off the attention, 4 to 6% off a step, with the same bits [C]. No
   trial of it is on record. It needs 15 seconds of the card.
4. **A better form exists for both:** the value that all lanes share is read once into a scalar register, not 32
   times from the LDS. I wrote the three attention kernels and the products' loops that way and compiled
   them offline: 88 to 99% of their loops' vector instructions are dot products. KataGo ships such an attention on
   this family of cards, and AMD's own 1 x 1 convolution holds its weights in scalar registers. None of it has
   run on this card.
5. **What it adds up to** [C, nothing here is measured]:

| milliseconds a decision | teaching | own games' pass | a batch of 8 in the play |
|---|---:|---:|---:|
| now | 88.8 [M] | 70.1 [C, pass-time]; 64.4 on one group [M] | 157 ms [M] |
| attention, scalar operands (6 to 9 TFLOP/s) | -9 to -14 | -8 to -11 | -4 to -21 |
| products, own kernels (12.6 to 14.5 TFLOP/s) | -7 to -16 | -5 to -11 | -13 to -25 |
| the weights' gradient added where it is made | -2.7 to -3.8 | -2.7 to -3.7 | |
| the layers' small operations fused | -2 to -3.5 | -1 to -2.5 | -5 to -9 |
| **after all four** | **51 to 68** | **42 to 53** | **102 to 135** |
| the peak, for the same arithmetic | 34 | 27 | 67 |

   A round of its own games: about 90 minutes now, 55 to 70 after. The 64.4 is one group of 3,202 decisions, read
   on 2026-12-27 with its launches not waited for (`played_memories_20261226/result.json`); the 70.1 is pass-time's
   model over a whole round.

6. **First, two minutes of the card** (section 6): the clock under load, how fast scalar registers fill, the
   attention with `-mcumode`, the library's kernels in the same mode. They decide between the designs. The
   teaching ends about January 3, so of all this only the compile option pays before then.

---

## 1. The card and the tools

### 1.1 What the card allows

Radeon RX 6600: Navi 23, `gfx1032`, RDNA 2.

| limit | value | source |
|---|---|---|
| compute units | 28, in 14 pairs (a pair is a "workgroup processor", WGP); 56 vector units (SIMD) of 32 lanes | [P] AMD's product page |
| fp16 peak | one `v_dot2c_f32_f16` a clock a SIMD: 2 multiply-adds a lane, 7,168 FLOP a clock; 17.86 TFLOP/s at the 2,491 MHz boost (AMD's own figure), 14.65 at the 2,044 MHz game clock | [P], [C] |
| the clock during the training | **recorded nowhere.** At least 2.1 GHz in the best product: 13.4 TFLOP/s from a loop of which 88.6% is dot products | [C] from prereg:5808 |
| other arithmetic | fp32 8.93 TFLOP/s; int8 dot product 35.7 TOPS; exponentials at a quarter of the rate, beside other instructions | [P] |
| board power | 132 W | [P] AMD's partner sheet |
| memory | 224 GB/s (128 bits at 14 Gbit/s) | [C] from [P] |
| the same, in practice | 127 to 174 GB/s on the weights' casts; 197 on the small network's norms; 246 to 294 on its bias passes, which the caches hold in part | [C] from [M], section 2.5 and `hip_bias_fold_20261029` |
| caches | 32 MB (884 GB/s), L2 2 MB (2.1 TB/s): read on an RX 6600 XT, which has 32 units and a higher clock | [P] Chips and Cheese |
| shared memory (LDS) | 128 KB a WGP. In workgroup mode 140 bytes a clock a WGP, in compute-unit mode 236, of 256 | [P] read on an RX 6900 XT at 1 GHz |
| vector registers | 1,024 a SIMD, at most 256 a wave, given out by 16 | [P] |
| scalar registers | about 100 a wave | [P] |
| scalar cache | 16 KB a WGP, lines of 64 bytes. Its bandwidth: not found | [P] |
| waves | up to 16 a SIMD; an instruction's result is ready after 5 clocks, which other waves fill | [P] AMD's RDNA deck, p. 7 and 11 |
| a launch | 5 to 12 microseconds when not waited for, 52 to 61 when waited for | [M] prereg:5920-5926 |

Links are in section 5.

### 1.2 The tools that are present

In `C:/Users/momom2/venvs/wesnoth_rocm/Lib/site-packages`:

- **torch 2.14.0+rocm10.1.0**, HIP 7.16.
- **The compilers** (`_rocm_sdk_core`, 2.2 GB): `hiprtc0716.dll` and `amd_comgr.dll`, which the project's kernels
  use at run time; and, in `lib/llvm/bin`, `clang.exe`, `ld.lld`, `llvm-mc` (the assembler), `llvm-objdump`,
  `llvm-readobj`, `opt`, `clang-offload-bundler`. There is no `llc` and no `llvm-mca`.
  - So a kernel can be HIP C++, HIP C++ with inline assembly, or plain assembly made into a code object.
    All three can be compiled, checked and counted beside the run, on one idle thread, in about 3 seconds each.
    The command is in section 11. My offline counts are within 0.6% of what hiprtc's own build recorded.
- **rocBLAS** (`_rocm_sdk_libraries/bin/rocblas/library`, 24 MB, 142 files, all for gfx1032). Tuned assembly
  exists for fp16 (with float32 sums, `HH_HPA`), fp32 and int8. bf16 has only the generic fallback, which is why
  it reads 2.4 TFLOP/s (`training/metrics/local_gpu_20261028/README.md`:51-54).
- **hipBLASLt** ships no kernel for gfx1032.
- Settings that this rocBLAS reads, found as strings in `rocblas.dll` [R]: `ROCBLAS_TENSILE_LIBPATH` (another
  folder of kernels) and `ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH` (a file naming the kernel for given sizes). Lever E.

---

## 2. What a step runs

### 2.1 A time step in numbers

| | value | source |
|---|---:|---|
| rows, mean of 4,414 steps | 1,707 | [M] `step_tokens_20261219/result/steps.csv` |
| decisions | 3.79 | the same |
| sum of the squared lengths of its sides | 875,500 | the same: 231,012 a decision |
| time, teaching | 335 ms; 88.8 ± 0.8 ms a decision | [M] steps 10,301 to 10,747 of the run's log |
| launches, teaching | 2,123: 618 in the first forward, 1,505 in the recomputed forward and the backward; 48 fills, 18 copies on the card, 13 from the host | [M] `pause_a_20261218/result/a_counts.json` |
| of them in the trunk | about 945: 16 a layer a forward, 47 a layer in the backward | [C] counted in `packed_trunk.py`:592-770 |
| outside it (encoder, memory, gathers, heads) | about 1,180 | [C] the difference |

The teaching runs two forwards (one for the memories, one recomputed inside the backward) and one backward.
The own games' pass with the memories kept from the play runs one forward and one backward. Both run with launches
that do not wait (`--copies-in-queue`).

### 2.2 The products

Every product is rocBLAS's `gemm_ex`, fp16 in, float32 sums (prereg:5793-5802). A layer has four linears, each
with three products. I decoded the library's catalogue and its choice (the tuned size nearest to the call's
(M, N, K)), and disassembled two of the kernels. At 1,707 rows:

| product | M x N x K | tile; sums a thread; threads a group | groups | useful | GFLOP | ms | TFLOP/s | ms at the peak |
|---|---|---|---:|---:|---:|---:|---:|---:|
| in_proj, forward | 3072 x 1707 x 1024 | 128 x 128; 8 x 16; 128 | 336 | 0.95 | 10.7 | 0.93 | 11.5 | 0.60 |
| in_proj, to the input | 1024 x 1707 x 3072 | 128 x 256; 8 x 16; 256 | 56 | 0.95 | 10.7 | 0.88 | 12.2 | 0.60 |
| in_proj, to the weights | 1024 x 3072 x 1707 | 128 x 128; 8 x 16; 128 | 192 | 0.98 | 10.7 | 0.86 | 12.6 | 0.60 |
| out_proj, forward | 1024 x 1707 x 1024 | 128 x 128; 8 x 16; 128 | 112 | 0.95 | 3.6 | 0.36 | 10.1 | 0.20 |
| out_proj, to the input | 1024 x 1707 x 1024 | 128 x 128; 8 x 16; 128 | 112 | 0.95 | 3.6 | 0.30 | 11.9 | 0.20 |
| out_proj, to the weights | 1024 x 1024 x 1707 | 128 x 128; 8 x 8; 256 | 64 | 0.76 | 3.6 | 0.37 | 9.6 | 0.20 |
| linear1, forward | 4096 x 1707 x 1024 | 128 x 128; 8 x 16; 128 | 448 | 0.95 | 14.3 | 1.22 | 11.7 | 0.80 |
| linear1, to the input | 1024 x 1707 x 4096 | 128 x 128; 8 x 16; 128 | 112 | 0.95 | 14.3 | 1.17 | 12.3 | 0.80 |
| linear1, to the weights | 1024 x 4096 x 1707 | 128 x 128; 8 x 16; 128 | 256 | 0.91 | 14.3 | 1.22 | 11.8 | 0.80 |
| linear2, forward | 1024 x 1707 x 4096 | 128 x 256; 8 x 16; 256 | 56 | 0.95 | 14.3 | 1.22 | 11.7 | 0.80 |
| linear2, to the input | 4096 x 1707 x 1024 | 128 x 128; 8 x 16; 128 | 448 | 0.95 | 14.3 | 1.17 | 12.3 | 0.80 |
| linear2, to the weights | 4096 x 1024 x 1707 | 128 x 128; 8 x 16; 128 | 256 | 0.91 | 14.3 | 1.22 | 11.8 | 0.80 |

The kernels and tiles are [R]. The times are [C], by a model: whole tiles, whole groups dealt to 28 units,
13.0 TFLOP/s inside busy tiles, 0.012 ms a launch, 0.055 ms a bias pass. ("Useful" is the share of the
dealt tiles that is work.) The model against the recorded rates (prereg:5803-5812; 371, 1,311 and 4,096 rows):
inside busy tiles they come out at 11.5 to 14.6 TFLOP/s, the 4,096 square at 14.0. One case does not fit, below.

- **1,707 rows happen to fit well.** Over the 236 real time steps of step 3,880's group (602 to 2,242 rows) the
  useful share is 0.87 in the teaching: forward 0.866, to the input 0.846, to the weights 0.914 [C].
- **linear2 at 371 rows** gets a kernel with tiles of 32 x 32: 1.5 TFLOP/s [M]. The table picks badly for the
  smallest time steps.
- **The table was tuned on a larger card** [G]: the speeds it holds for the weights' gradients, 24.8 to 34.0
  TFLOP/s [R], are above this card's peak.

### 2.3 The library's inner loop

The forward of linear1, one turn, 16 deep, 256 threads in 8 waves of 32 lanes [R] (`fwd_linear1.s`):

- 1,156 instructions: 1,024 `v_dot2c_f32_f16`, 48 `ds_read_b128`, 24 `ds_write_b16`, 3 `buffer_load_dwordx4`,
  16 `s_setprio`, 1 `s_barrier`, the rest waits and counters.
- 199 vector registers; 28,672 bytes of LDS in two halves, one filled while the other is read.
- The weights' gradient kernel is alike: 1,024 of 1,158 (`wgrad_linear1.s`).
- What it asks of the memory is small: about 12 KB every 4,096 clocks a unit, 200 GB/s in all, which the caches
  serve. The operands of one product (at most 26 MB at 1,707 rows) fit in the 32 MB cache.
- What it asks of the LDS is not small: about 96 bytes a clock a WGP, where workgroup mode gives 140 [C, P]. All
  1,196 kernels of the three catalogues are built for workgroup mode, wave32 [R]. Lever E tries the other mode.

So this loop is near what the public record reaches on this family (section 5). To gain, change what is around
it, or replace the LDS altogether.

### 2.4 The attention

The project's own kernels, HIP C++ compiled by hiprtc at `-O3`. The larger network uses the instances with the
distance term and heads of 64 (`wesnoth_ai/hip_distance.py`).

| | forward (with the log-sum) | gradient to the queries (`dq`) | to the keys and values (`dkdv`) |
|---|---:|---:|---:|
| dot products a pair and head | 64 | 96 | 128 |
| GFLOP a time step (one pass) | 43.0 | 64.5 | 86.1 |
| launches a time step, teaching | 24 | 12 | 12 |
| vector registers [R] | 172 | 205 | 248 |
| LDS bytes a group [R] | 4,416 | 14,784 | 4,448 |
| 16-byte LDS reads to 1,024 dot products [R] | 260 | 256 | 262 |
| rate, serialized | 3.01 TFLOP/s [M] | 2.22 [M] | about 2.7 [C, by subtraction] |
| most the LDS can feed, workgroup mode, 2.4 GHz [C] | 4.6 | 4.7 | 4.6 |
| the same, compute-unit mode [C] | 7.7 | 7.9 | 7.7 |

Sources: the 2026-12-15 profile (forward 4.0 s, backward 8.5 s) on its 279,669 trunk tokens;
`pause_c_20261219/result/dq/measured.json` for `dq`. In the present mode the fit gives 3.2 TFLOP/s for the three
together, 19.5 ms a decision (pass-time, section 4); the profile's own rates would make it 23.

**Why they are slow, by a model** that the card has not tested. A group is one wave: 32 lanes, one query row each. The keys and values of a tile sit in
LDS, and every lane reads the same 4 bytes for each dot product. At heads of 32 three rows a thread share each
read; at 64 the sums fill the registers and one row is all that fits (`hip_kernels.py`:74-81). The model on the
record of 2026-10-28 (heads of 32):

| rows a thread | recorded [M] | the LDS's bound | the vector units' bound | what limits |
|---:|---:|---:|---:|---|
| 1 | 4.3 | 4.6 | | LDS |
| 2 | 7.8 | 9.1 | 10.1 | both |
| 3 | 9.5 | 13.7 | 10.1 | the vector units |

`dq` has a second limit: with 14,784 bytes a group only 8 groups fit a WGP, 2 waves a SIMD, too few to fill the
5-clock latency when a wave waits.

Two smaller losses: each pair's hex distance is worked out 768 times a time step (16 heads, 12 layers, 4
kernels); and each 16-key tile carries about 400 vector instructions beside its 1,024 dot products.

### 2.5 The rest

- **The weights' gradient.** Each product writes 151 million fp16 values; they are cast to float32, then added
  into `.grad`, every time step. 20 bytes a weight, 3.0 GB [C]. What such casts cost is known from the ones that
  pause C removed (the weights to fp16, twice a time step, 1.81 GB): 15.25 ms (prereg:6864-6872) [M], so 127 to 174
  GB/s, depending on what a launch costs in that mode.
- **The layers' small operations.** Around the four products of a forward run two casts, two adds, two norms,
  a ReLU, and four bias passes: 175 MB a layer at 1,707 rows [C]. One layer without its attention was timed at
  1,312 rows, launches not waited for: 4.64 ms forward, 11.11 forward and backward [M] (prereg:5926). The products
  are 3.2 to 3.7 ms of the 4.64 [C], so 0.9 to 1.4 ms a layer are something else. The bytes explain about 0.6 of it, at
  the rates of the small network: 197 GB/s for a norm (0.97 ms for the 191 MB of one add, norm and cast [M],
  `local_gpu_20261028`:177), 193 for the ReLU, 270 for the biases. The rest is the next point.
- **What is left over: about 0.13 ms a call.** Four linears in sequence take 4.27 ms, alone they add to 3.70
  (prereg:5819-5821) [M]. Nobody knows why. In the teaching's 96 forward calls that would be 12 ms a time step, 3 ms
  a decision. Lever F.
- **Outside the trunk:** about 1,180 launches, 1 to 2% of the arithmetic. At 5 to 12 microseconds each: 6 to 14
  ms a time step, if the card stands idle for them [C].

### 2.6 Where the time goes

| a mean time step | teaching | own games' pass |
|---|---:|---:|
| products | 189 to 205 ms | 147 to 157 ms |
| attention | 65 to 74 | 68 |
| weights' gradient, cast and added | 15 to 21 | 15 to 21 |
| the layers' small operations | 20 to 30 | 14 to 20 |
| the rest | 5 to 45 | 10 to 25 |
| **all** | **335 (1,707 rows)** | **270 (1,792 rows)** |

The totals are measured (teaching) and modelled (own games, pass-time). **No profile by kernel exists in the
present mode**, so the parts are estimates: the low product figure is my tile model on the isolated rates, the
high one pass-time's, from the profile inside the pass. Their difference is about the 0.13 ms a call.

**The play:** a full batch of 8 positions (3,708 rows) takes 157 ms [M, play-time 1.2]. Products about 100 ms,
attention 20 to 32, the rest 25 to 37 [C]. The card is busy 99% of that time [M], so a faster kernel is a faster round.

---

## 3. The gaps, largest first

Milliseconds a decision. "Reachable" assumes the levers of section 4 at the cautious end and the hopeful end.

| part | teaching now | at the peak | reachable | own games now | at the peak | reachable |
|---|---:|---:|---:|---:|---:|---:|
| products | 50 to 54 | 30.5 | 43 to 37.5 | 38 to 40.5 | 23.5 | 33 to 29 |
| attention | 19.5 (17 to 23) | 3.5 | 10.4 to 6.9 | 17.5 | 3.1 | 9.2 to 6.1 |
| weights' gradient | 4 to 5.6 | 1.4 | 1.6 | 4 to 5.5 | 1.4 | 1.6 |
| small operations | 5 to 8 | 2.3 (at 224 GB/s, fused) | 2.8 to 4.5 | 3.5 to 5 | 1.8 | 2.1 to 4 |

- In the products the gap to the peak is the largest number, but the library already holds most of what is
  known to be reachable. In the attention the gap is a factor of 5.6, and
  section 2.4's model names a cause that a few seconds of the card can test (section 6, readings 2 and 4).
- The peak is at 2,491 MHz. If the card runs at 2.2 GHz under a dense loop, every "at the peak" grows by 13%.

---

## 4. The levers

### A. `-mcumode` for the project's own kernels (one option)

- **What.** `compile_source` (`wesnoth_ai/hip_kernels.py`:370) passes `--offload-arch` and `-O3`. Add `b"-mcumode"`.
  The kernels then run in compute-unit mode: a group stays on one unit and reads that unit's half of the LDS.
- **Why.** Read on an RX 6900 XT: LDS 140 bytes a clock a WGP in workgroup mode, 236 in the other [P]. By the model
  of section 2.4, that is what limits the three attention kernels.
- **Checked offline** [R]: clang takes the option; the registers, the LDS and the instructions stay the same,
  except that the two cache invalidations a tile go (2,577 to 2,575, 3,547 to 3,545, 2,584 to 2,583
  instructions). Every sum keeps its order, so the bits should be the same. The string is known to hiprtc and
  comgr. No cache of compiled kernels exists that could hide the change.
- **Gain** [C]: 19 to 27% of the attention. Teaching -3.7 to -5.3 ms a decision (4 to 6%), own games -3.3 to -4.7
  (5 to 7%), the play -4 to -9 ms of a batch of 157. The kernels run at 47 to 66% of the present bound, so part of
  their time has other causes; the estimate counts that.
- **Work:** one line, the kernels' tests, the notes of `same_code.py`. A numbered departure.
- **Risk:** small. The gain may be less than computed.
- **Before:** no trace found (`git grep` for cumode, CU mode, WGP; the commit messages).

### B. The attention with scalar operands (three kernels)

**The idea.** All 32 lanes want the same dword at the same time. So load it once: `s_load_dwordx16` brings 64
bytes of a key into scalar registers through the scalar cache, and `v_dot2c_f32_f16 v, s, v` takes a scalar
operand at no cost. No LDS, no tiles, no barriers.

```
line a = key row j (32 dwords: 2 x s_load_dwordx16), b = key row j+1
s0 += a . q,  s1 += b . q                          64 dot products
if the running maximum moves by more than 8: rescale the 64 sums
p0, p1 = exp2(s0 - ref), exp2(s1 - ref)
line pairs (v[j][d], v[j+1][d]) (4 x s_load_dwordx16)
acc[d] += (p0, p1) . pair[d]                       64 dot products
```

**Compiled offline** [R], none of it run:

| | dot products among vector instructions | vector registers | waves a SIMD | spills |
|---|---:|---:|---:|---:|
| forward, HIP C++, two keys a turn | 89% (87 with the rescales) | 105 | 9 | 0 |
| forward, assembly, 16 / 32 keys a turn | 87.7 / 90.5% | 122 / 142 | 8 / 7 | |
| `dq`, HIP C++ | 91% | 142 | 7 by registers, 3.7 by LDS | 0 |
| `dq`, assembly | 92.2% | 170 | 5 | |
| `dkdv`, HIP C++ | 88% | 201 | 4 | 50 scalar |
| `dkdv`, assembly, 8 queries a turn | 94.6% | 214 | 4 | |

- **Plain C++ is enough for the forward and `dq`** if a turn of the loop takes two keys. Unrolled over 16 keys, clang
  moves all the loads to the top and spills. `dkdv` needs its loads placed by hand (inline assembly, or two loops).
- The bound is then 15.5 to 16 TFLOP/s; a first version should reach 6 to 9. Public kernels on this family that
  still use the LDS reach 40 to 56% of the peak (section 5).

**What the design has to hold**

1. **Fewer queries than keys** from the start: two lists of lengths, not one. The last layer needs outputs only
   where the loss reads them (pass-time 6.1), and a network that reads the board once a turn needs a few new rows
   against many old ones (pass-time 6.3, play-time 4.4). Then the attention outlives a change of the network, where
   own products for 1,700 rows may not.
2. **The distance entries once a time step,** as bytes (0.9 MB), in place of 768 computations. Hex distance is
   symmetric, so `dkdv` reads the key's row.
3. **Values (and for the backward keys, queries, the output's gradient) interleaved by pairs of rows:** a small
   kernel before, or two scalar packs a dword. Both compile without a spill in the forward (94 and 102 scalar
   registers).
4. **No read past the end:** the second key of an odd last pair must be clamped to the last row.
5. **The sums in a fixed order,** as now: each lane adds its keys in order; no atomics.
6. **The bins of the table's gradient** (64 floats a lane, 8 KB a wave) are what limits `dq` to 3 or 4 waves a SIMD.
7. **The biases for nothing:** the query's is added at the load; the key's shifts all of a query's scores alike, so
   the softmax does not see it; the value's is added once at the end. That removes in_proj's bias pass.
8. **The exponent's guard:** KataGo's version made NaNs until the rescaling factor was clamped to 1.
9. **The vector registers' four banks:** two operands from one bank can cost a clock (from LLVM's source, by
   memory). Keep a sum and its multiplier in different banks.

- **Coherence is not new:** today's kernels already read torch's tensors through the scalar cache (the segment
  bounds: `s_load_dword s24, s[2:3]`) [R].
- **Gain** [C]: at 6 to 9 TFLOP/s, teaching -9 to -14 ms a decision (10 to 16%), own games -8 to -11 (12 to 16%), the
  play -4 to -21 ms of 157.
- **Work:** three kernels of about 100 lines, one for the entries and pairs, the launch code, the self-tests
  against float32. All of it can be written and counted beside the run. The sketches are a start
  (`proto_fwd3.hip`, `proto_bwd3.hip`).
- **Risk:** the scalar cache's speed when it misses is not published; section 6 measures it first. The last bits
  change, so the play and the pass change together, and the pass's replay check (KL 1e-4, memory gap 0.001)
  must hold between them.
- **Before:** `BACKLOG.md`:80 lists a retiling at heads of 64 (3 to 9% by estimate, not started). No trial of this
  form was found.
- **If scalar loads disappoint:** the same loop with two query rows a thread and LDS tiles filled one ahead; or the
  shared value broadcast from one lane's register (`DPP`), which needs no LDS either.

### C. Own products

**Where a kernel of ours can win.** Not in the library's loop, but in what surrounds it:

| | teaching, ms a time step | basis |
|---|---:|---|
| tiles and balance | 23 | [C] |
| bias passes | 5 | [C] on 0.055 ms each |
| the call's unexplained 0.13 ms | up to 12 | [M] serialized |
| the weights' gradient, cast and added after | 10 to 14 | [C] on 127 to 174 GB/s |
| ReLU, casts and adds beside the products | 5 to 10 | [C] |

**Two forms for the loop.** The first measurement (section 6) chooses.

- **C-lds:** the library's form with other tiles. With tiles of 64, 128, 192 and 256 each way, and a partial tile's
  idle waves leaving at once, 0.952 to 0.968 of the dealt work is useful, against 0.874 [C]: 8 to 10% of the
  products' time.
- **C-scalar:** the weights in scalar registers, the rows in lanes. **A wave is a tile:** 32 rows by 96 outputs,
  no LDS, no barrier, no group. The weights are packed once an optimizer step as [block of 96 outputs][pair of
  inputs][96].
  - Loops assembled for gfx1032 [R]: 768 dot products in 776 vector instructions (99%), 116 registers, 8 waves a
    SIMD in wave32 or 4 in wave64. A buffer of 48 scalars lasts 384 clocks (160 ns at 2.4 GHz) while the next is on
    its way, against about 130 ns for a read from the 32 MB cache [P].
  - It asks 16 bytes a clock of each scalar cache in wave32, 8 in wave64.
  - Whole waves dealt to 56 SIMDs: 0.946 useful with 96 columns, 0.977 with a choice of 64, 80 or 96 [C].
  - **Precedent:** AMD's 1 x 1 convolution (MIOpen, `conv1x1u.s`), which is a matrix product, loads its filters with
    `s_buffer_load` and multiplies with `v_dot2_f32_f16 acc, s[filter], v[input], acc`, in wave64, on the cards before
    RDNA [P].

**The order inside C**

1. **The weights' gradient first.** It adds straight into the float32 `.grad` (one read and one write of 4 bytes
   a weight, not 20 bytes) and can sum the bias's gradient in the same pass. That removes, each time step, 48 fills,
   96 casts and 96 adds. It wins even if its loop is a tenth slower than the library's: -10 to -14 ms against +4. Its
   shapes do not depend on the rows, so its tiles can be fitted by hand. **One launch for a layer's four weight
   gradients,** each group reading its tile from a list, fills 28 units to 98% (768 tiles in 27.4 rounds) where
   the four launches fill 76 to 98%.
2. **The forward,** with the bias, the ReLU and the cast to fp16 done as the sums are stored.
3. **The gradient to the input.** It needs the weights paired the other way: a second packed copy (302 MB of the
   card) or two scalar packs a dword.

- **Gain** [C]: with the library's rate inside the tiles and nothing lost around it, 12.6 TFLOP/s: teaching -7 to -11
  ms a decision, own games -5 to -7. At 14.5 TFLOP/s, the best public share of the peak: -12 to -16 and -9 to -11.
  With the weights' gradient in place: another -2.7 to -3.8.
- **Work:** the largest item here. A generator for the loops exists (`kernels_gen_products.py`); the project's int8
  product (tag `archive/feature/int8-linear`, `wesnoth_ai/hip_int8.py`) shows the packing and the launch.
- **Risk:** real. That int8 product, in C++, reached 39 to 66% of its peak beside another job [M]
  (`int8_linear_20261029`), under the library's 73. So the loop must be assembly or inline assembly. A denser
  loop also draws more power, and the clock may fall.
- **A shorter way for C-lds:** Tensile, which generated the library's kernels, is public (MIT) and takes the tile
  and the group as parameters. I did not try it, and it is a download.
- **Before:** "a kernel of our own" was bounded only for Strassen's scheme (prereg:5887-5892). Not tried.

### D. The layers' small operations in fewer kernels

- **D1. The play, two lines.** `_run_hip_fp16_trunk` runs add, norm and cast in one kernel, and it takes the
  distance term since 2026-12-26. It refuses the larger network only because `_LN_NI` stops at 6 (768 wide)
  (`hip_elementwise.py`:46). Add 8 there and `LN_INSTANCE(8)`. Gain: about 5 ms of a batch of 157 [C],
  for the play and the matches. It is scaled from the small network: 0.97 to 0.52 ms for one add, norm and cast [M],
  of which a layer has two (`local_gpu_20261028`:177 and 194). play-time 4.3 has 2.4 ms, one a layer.
- **D2. The biases folded** into the kernels beside them (another 5 to 6 ms of 157 [C], play-time 4.3): the distance kernel
  needs a form with biases; B gives it for nothing. **Caution:** the fold hung the card on 2026-10-29 in the
  training tools, and its cause was not found then (`model.py`:184-192). The cause of the later faults (copies that
  did not wait) may be the same; test it alone.
- **D3. The same for the passes** [C]. Forward: 2.6 ms of a time step's 11 (0.50 GB less at 190 GB/s), twice in the
  teaching. Backward: about half of 10, less sure. The ReLU in the product's store: 1.8 ms a forward. Together -2 to
  -3.5 ms a decision in the teaching, -1 to -2.5 in the own games (pass-time: 3.1% of that pass).
- **Before:** "Fusing the small operations one by one is not taken up", for 1 to 3% each (prereg:5911-5913). The
  owner's goals of 2026-12-28 lift that bar.

### E. The library's own kernels, chosen better (no kernel to write)

- **E1. A file that names the kernel for each size.** `ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH` takes lines of
  `transA,transB,M,N,batch,K,alpha,beta,lda,ldb,ldc,f16_r,f16_r,f32_r,index` [P, Tensile's source]. The match is exact, so
  each row count needs its line: about 4,500 row counts by 12 products, 54,000 lines, made by a script. The
  indices are in the catalogue (from 1086849172 on [R]); the file wants them plus one.
  - The best of the library's own tiles with 128 sums a thread raises the useful share from 0.872 to 0.915: 4.7% of
    the products' time, -2.4 ms a decision in the teaching, -1.8 in the own games [C]. It also mends linear2 at small
    time steps.
- **E2. The library in compute-unit mode.** The mode is one bit in each kernel's descriptor. I made copies of the
  three catalogues with that bit cleared (`kernels_work/library_cu/`, 1,196 kernels; one byte differs a kernel,
  nothing else). To try them: copy the installed `rocblas/library` folder (24 MB), put the three files in the copy, set
  `ROCBLAS_TENSILE_LIBPATH` to it. Never run. Whether it helps: unknown [G]; the loop uses two thirds of the LDS's
  rate in the present mode, so some waits are likely.
- **Before:** TunableOp, on the small network at one size: -3.8%, dropped (`idle_measure_20261029`:14). Another BLAS is
  refused by torch on Windows (prereg:5800-5802).

### F. The 0.13 ms a call that nobody has explained

Products of different shapes in sequence take 15% longer than each alone (3.70 to 4.27 ms) [M, serialized]. If it is
still there when launches are not waited for, it is worth up to 3 ms a decision in the teaching. Suspects: the
weights leaving the cache (0.11 to 0.15 of the 0.57 ms by pass-time's count), the instruction cache (32 KB a WGP;
each library kernel is tens of KB), address translation. One bench separates them (section 6, reading 3).

### G. More rows a time step in the own games' pass

The pass takes one optimizer step a round, so how many sides walk together changes speed and memory only. What a
kernel sees of it [C]: the useful share of the library's tiles goes from 0.872 at 4 sides to 0.919 at 8, and the
costs that do not depend on the rows (the weights' gradient, about 1,500 launches) are shared by twice the
decisions. Read once on the teaching, serialized: 8.5 decisions a second with 8 sides, 7.3 with 4 (prereg:5786) [M]. pass-time 6.1 has the better form of it (batches filled by tokens, -6.8 to -13.6%) and its memory. C1
takes part of the same gain.

### H. Small

- **`dq`'s bins in rows of 67:** 507 to 513 ms where rows of 65 take 512 to 517 [M] (pause C), the same bits. About
  1%. Open (`BACKLOG.md`:77). B replaces it.
- **The launches outside the trunk:** 1,180 a time step; 6 to 14 ms if the card waits for each. Not examined which
  could go.
- **Strassen inside an own product:** at most an eighth of the products' time, and its rounding error is 5 times
  larger (0.094% against 0.018% [M], prereg:5885-5886). Only after C, if ever.

---

## 5. The state of the art on this family (public)

| what | card | result | source |
|---|---|---|---|
| fp16 product, own shader, two-half LDS tiles, 8 x 16 sums | RX 6800 XT (peak 41.5) | 26 to 31 TFLOP/s, best 34.1: **82%** | [torchvulkan PR 94](https://github.com/zainsharief/torchvulkan/pull/94) |
| fp16 product, rocBLAS, the same cards | RX 6800 XT | 4.5 to 33.8, by shape | the same |
| fp16 product, rocBLAS 5.6 | RX 6900 XT (46.1) | 37.7: 82% | [Strata PR 835](https://github.com/Niko1221/Strata/pull/835) |
| fp16 product, Composable Kernel | gfx1030 | 35.2 | its documentation, 5.6.1 |
| rocBLAS's default choice at small sizes | RX 6900 XT | 5.2, where the best of its kernels is about 6 times faster | Strata PR 835 |
| attention, own shader, heads of 64 / 128 | RX 6800 XT | 19.4 / 23.1: **47 / 56%** | torchvulkan PR 94 (rates by my arithmetic) |
| attention with scalar operands, HIP C++ | RX 6800 XT | whole program 1.7 to 2.4 times faster; no rate given | [KataGo PR 1269](https://github.com/lightvector/KataGo/pull/1269) |
| activation, bias, norm fused into the products' stores | RX 6800 XT | 1.5 to 15.8% of the program's time | [KataGo PR 1301](https://github.com/lightvector/KataGo/pull/1301) |
| weights in scalar registers, 1 x 1 convolution | AMD, before RDNA | in production; no rate given | [MIOpen conv1x1u.s](https://raw.githubusercontent.com/ROCm/MIOpen/develop/src/kernels/conv1x1u.s) |
| gap between two launches | gfx1030 | 4 to 9 microseconds | [radiance PR 67](https://github.com/opengfx1030/radiance/pull/67) |
| Strassen, one level, fused | V100, A100, H200 | up to 12% (22% for two levels) | SubCuber, doi 10.1145/3808267 |
| this card, rocBLAS | RX 6600 (17.86) | 13.4 to 14.0: 75 to 78% | [M] prereg:5808 |

- **KataGo's note on the attention is the closest to ours:** keys and values "read as scalar (SGPR) operands", since
  broadcasting them through the LDS tops out below the dot product's rate. That is what the model of section 2.4 says
  from the other side.
- The LDS figures of the two modes: [Chips and Cheese, 2024-01-01](https://old.chipsandcheese.com/2024/01/01/a-new-year-and-new-tests-gpu-l1-cache-bandwidth/).
  Caches: [its RDNA 2 article](https://chipsandcheese.com/p/amds-rdna-2-shooting-for-the-top) and
  [the RX 7600's](https://chipsandcheese.com/p/amds-rx-7600-small-rdna-3-appears). The architecture:
  [AMD's RDNA deck](https://gpuopen.com/download/RDNA_Architecture_public.pdf). Clocks and peak:
  [AMD's product page](https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6600.html).
  The override file: [rocBLAS's guide](https://rocm.docs.amd.com/projects/rocBLAS/en/latest/Programmers_Guide.html).

---

## 6. How to measure each, in under two minutes of the card

All at a stop of the run by its own rules, nothing else on the card, no single launch over 100 ms (the display
resets at 2 s). Launch 50 to 100 times in a row, wait once, and divide: that is the mode the run is in.

| # | reading | how | card | decides |
|---|---|---|---:|---|
| 1 | the clock and the loop's ceiling | a loop of `v_dot2c` on registers alone, on all 56 SIMDs: its TFLOP/s. The clock itself from `HW_REG_SHADER_CYCLES` (20 bits, wraps every 0.4 ms) against `s_memrealtime` | 1 s | whether power or code is the limit |
| 2 | what feeds the dot product | the same loop with its operand from (a) the LDS in both modes, (b) `s_load_dwordx16` over 4 KB, 1 MB, 16 MB, (c) in wave64 | 3 s | B and C: scalar or LDS |
| 3 | every kernel at real shapes | the 12 products and the 3 attention kernels at 1,000, 1,700 and 2,300 rows: alone; the four products of a layer in turn | 15 s | F; the table by kernel that is missing |
| 4 | A: `-mcumode` | `dq_bins_20261218/dq_bins.py`'s bench on step 3,880's group, both builds, three kernels, five repeats; the bits compared | 15 s | adopt at 10% less time and equal bits |
| 5 | E1, E2 | reading 3's products under the two settings, in fresh processes | 15 s | adopt at 3% |
| 6 | D1 | the play's server on stored positions, 100 full batches each way | 35 s | adopt if faster and `tests/test_hip_distance.py` passes |
| 7 | B, C when written | reading 4 and reading 3 with the new kernels, against float32 | 20 s | |
| 8 | the whole | `no_drain_20261219/speed_check.py` on pause F's group: 36 s a take, two takes | 75 s | the departure |

Readings 1 and 2 are one HIP file of about 120 lines with inline assembly. Every instruction form they need
assembles for gfx1032 (`kernels_work/forms.s`) [R].

---

## 7. Ruled out

| what | by what |
|---|---|
| another BLAS through torch | torch refuses it on Windows, prereg:5800-5802 [M]; hipBLASLt has no gfx1032 kernel [R] |
| bf16 on this card | only the generic kernels: 2.4 TFLOP/s against 12.5 [M], `local_gpu_20261028`:51-54 |
| int8 products | 2 times faster, but the outputs' error failed its gate [M], `int8_linear_20261029` |
| Strassen by library calls | 1.7 to 3.9 times the direct product [M], prereg:5867-5884 |
| weights stored transposed | 1.3% of a step [M], prereg:5826-5829; the own product replaces it |
| four query rows a thread, heads of 32 | registers spill [M], `local_gpu_20261028`:171 |
| storing the attention's probabilities for the backward | 22 to 28 MB a layer written and read, as long as computing them again at 9 TFLOP/s [C]. At today's rate it would pay; with B it does not |
| both gradients of the attention in one kernel | the keys' sums would need atomics, whose order changes: a step computed twice would differ. (Measured consequence of unordered sums: `last_bit_20261224`) |
| the weights' gradient once for several time steps | the activations to keep: about 393 KB a token [C] |
| staging in one copy | about 1% [C], and the idle time it aimed at is gone, `one_copy_staging_20261218/DESIGN.md` |
| fp8 trunk, graphed serving | CUDA only; they refuse the distance term (`graphed_serve.py`:360) |
| the distance table built once a step | 0.9% [M], rejected at prereg:5589-5595. B's entries as bytes are another thing: they serve the inner loop |

---

## 8. Not found, or not sure

- **The card's clock and power under load.** In no record.
- **A profile by kernel in the present mode** (launches not waited for).
- **Any tuning of the attention at heads of 64;** the time of `dkdv` alone.
- **The scalar cache's bandwidth and latency** on RDNA 2. AMD's whitepaper did not answer.
- **An absolute rate for KataGo's scalar kernels.** AMD's article on its attention's backward did not answer either.
- **Whether `-mcumode` gains what the model says.** The LDS figures come from a larger card at 1 GHz.
- **Why products in sequence cost 0.13 ms more a call.**
- **Whether the runtime takes E2's plain files** where the installed ones are compressed. The fallback files beside
  them are plain, so it should [G].

---

## 9. Corrections to the record

1. **The products' rates of 2026-12-15** (prereg:5771-5776: 6.4 forward, 9.6 backward, 7.7 together) were counted on
   the staged tokens. The trunk also runs 66 rows a decision (memory, global, end of turn). With them: 7.7, 11.5 and
   9.2. pass-time found the same on its own.
2. **"Alone" on the same page** (16.3 s and 13.2 s) was summed over the staged rows too; at the true rows about 17%
   more. So the pass's forward products lose about 0.15 ms a call against the bench, and the backward's nothing.
3. **"The products run at what this card's library gives at these sizes"** (prereg:5839-5840) holds for the library's
   default choice. Its own other kernels would give up to 4.7% more (E1).
4. **`model.py`:1124** and the serve-memory record are right that the width alone now keeps the larger network
   out of the fused loop.
5. **The gain of that loop's norms** is 0.45 ms for each add-and-norm, and a layer has two: `local_gpu_20261028`:177
   says "0.52 ms a layer", its line 194 "the two add-and-norms, 1.04 ms". Only the second fits the memory's speed (183
   GB/s; the other would need 367).

---

## 10. The order I would work in

1. **At the next stop, two minutes:** readings 1 to 5. Adopt A if it passes: the teaching has about 4.6 days left
   (4,250 steps of 94 s), and 4 to 6% of that is 5 to 7 hours.
2. **Beside the run:** D1 (two lines and a test); then B, forward first, because it serves the play, the matches and
   the pass, and because it outlives a change of the network.
3. **B's backward** (`dq`, `dkdv`), ready for the own games.
4. **C1, the weights' gradient,** then the forward with its bias and ReLU, if reading 2 or the library's rate leaves
   room. Decide about "the board once a turn" before the rest of C: by play-time's count (its section 0) it
   means 6 to 10 times less arithmetic, so far fewer rows a product.
5. **E1** as a bridge if C is put off: it costs a script.

---

## 11. Files

In `C:/Users/momom2/AppData/Local/Temp/claude/s/177482326072/scratchpad/away/understand/scripts/`. This folder is
temporary: copy what is wanted.

| file | what |
|---|---|
| `kernels_work/proto_fwd3.hip`, `proto_bwd3.hip` | the attention with scalar operands, HIP C++ |
| `kernels_gen_loops.py`, `kernels_work/gen_*.s` | the same loops as assembly, counted |
| `kernels_gen_products.py` | the products' loops with scalar operands; dealing of whole waves |
| `kernels_work/library_cu/` | the library's fp16 kernels in compute-unit mode (E2), by `kernels_patch_cu.py` |
| `kernels_work/fwd_linear1.s`, `wgrad_linear1.s` | two library kernels disassembled |
| `kernels_library_lib.py`, `kernels_table.py`, `kernels_repick.py`, `kernels_own_tiles.py`, `kernels_wider.py` | the tile model, section 2.2's table, E1, C-lds, G |
| `kernels_attention_rates.py`, `kernels_fit_seconds.py`, `kernels_budget.py`, `kernels_layer.py`, `kernels_present_speed.py` | rates, time fits, budgets |
| `kernels_work/forms.s` | instruction forms that assemble for gfx1032 |

**To compile a kernel offline** (idle priority, one thread, 3 seconds):

```
PY=.../wesnoth_ai/.venv/Scripts/python.exe
L=C:/Users/momom2/venvs/wesnoth_rocm/Lib/site-packages/_rocm_sdk_core/lib/llvm/bin
$PY kernels_idle.py $L/clang.exe -x hip --offload-arch=gfx1032 --offload-device-only -nogpuinc -O3 \
    -fms-extensions [-mcumode] -include kernels_prelude.h -S -o OUT.s IN.hip
```

`OUT.s` ends with the registers, the spills, the LDS and `.workgroup_processor_mode`.
