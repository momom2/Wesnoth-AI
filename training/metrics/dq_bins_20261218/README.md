# The dq kernel's distance bins, padded (2026-12-18)

Item R5 of the audit of 2026-12-18, branch `fix/dq-bins-padding`. The
change is one declaration in `wesnoth_ai/hip_attention_grad.py`; this
folder holds the reading that chose its form, and the check on the card
that decides whether it is adopted.

## What changed

The dq kernel with the distance term (`attn_bwd_dq`, instantiated with
the term by `wesnoth_ai/hip_distance.py`) sums the table's gradient in
shared memory. Each thread adds each of its pairs' dS to its own bin of
the pair's entry; after the key loop, lane l of the block sums entry l's
bins over the threads.

- The bins were a row of 64 floats a thread. Thread t's bin e was word
  64t + e, in bank e mod 32 of the 32 banks of 4 bytes. So the lanes that
  bin into one entry were all in one bank, at 32 different words, and the
  read and the write of `Bn[tid][e] += ...` each took as many cycles as
  there were such lanes.
- A token that stands nowhere (the 64 memory slots, the global token and
  the end_turn token: 66 of a segment's tokens) gives entry 63 to every
  pair it is in. A key that stands nowhere puts all 32 lanes in one entry,
  and so does every key for a block of rows that stand nowhere.
- The rows are now 65 floats. Thread t's bin e is word 65t + e, in bank
  (t + e) mod 32: the lanes of one entry are in 32 banks. The final sum
  reads bank (u + l) mod 32 when lane l reads thread u's bin, so it stays
  free of conflicts, as it was.

## What is exact

- The arithmetic and the order of every sum are unchanged. Each thread
  adds its pairs to a bin in key order, and the final sum adds the threads
  in order 0 to 31. hiprtc compiles at `-O3` with no fast-math flag, so
  nothing is reassociated. dq, D and the table's gradient should equal the
  old kernel's to the bit: the card check reads that at every time step of
  a real group.
- In the kernels without the term, `Bn` is `[1][1]` and unused, as
  before. They should compile to the same instructions. `same_code.py`
  reads that without the GPU (below).
- The forward kernels and the dk/dv kernel are not touched.

## The banks on a real group (`step3880/`, a CPU reading)

`dq_bins.py build` rebuilt step 3,880's group from the stored games, as
`tools/pg_teach.py` builds it. That is chunk 132, group 7: 4 game-sides,
933 decisions over 236 time steps, the median group of the steps since
3,112. It then took the places of every time step's tokens as the packed
trunk lays them out: 933 segments and 395,587 tokens, the longest segment
830 tokens.

From the places alone, it takes the entries the 32 lanes of a wave bin
into at each read or write of the bins, at every key of every block. That
is 6,101,040 accesses at head size 64. Each access's cost is taken as the
most lanes in one bank. 29.4% of the lanes are in the nowhere entry.

| the bins | mean lanes in one bank | accesses free of conflicts | accesses with all 32 lanes in one bank |
|---|---:|---:|---:|
| rows of 64 (before) | 12.98 | 0.005% | 26.7% |
| rows of 65 (now) | 4.20 | 26.7% | 0.0015% |
| rows of 67 (read only) | 2.44 | 26.7% | 0 |

This is a model of the LDS. Other waves hide part of each wait, so how
much of the kernel's time this is, only the card can say.

What is left at rows of 65 comes from the places' own pattern. Hexes
follow each other in token order, so along a block's lanes the entry often
moves by one a lane. Where it falls by one a lane, t + e is the same for
every such lane, and those lanes share a bank. Rows of 67 put bin e of
thread t in bank (3t + e) mod 32, so such a run takes at most two lanes a
bank. Rows of 67 are not in the code. The card check reads them beside
the other two, to decide whether to propose them.

## Shared memory

The static LDS of the dq kernel with the term, in bytes:

| head size | before | rows of 65 | rows of 67 | the audit's `Bn[64][33]` |
|---|---:|---:|---:|---:|
| 64 | 14,656 | 14,784 | 15,040 | 14,912 |
| 32 | 11,584 | 11,712 | 11,968 | 11,840 |

- Every size is far under the 64 KiB a workgroup may take.
- A block is one wave. On RDNA2 a workgroup processor holds 128 KiB of
  LDS (64 KiB a compute unit), so at these sizes the LDS is likely what
  sets how many blocks are resident: the registers (201 a thread at head
  size 32, by the module's comment) would allow more.
- The LLVM AMDGPU documentation gives the LDS out in 512-byte granules
  on GFX7 to GFX12 (`GRANULATED_LDS_SIZE` of `COMPUTE_PGM_RSRC2`:
  "roundup(lds-size / (128 * 4))"). Then rows of 65 keep the old
  allocation (29 granules at head size 64, 23 at 32). Rows of 67 and
  `Bn[64][33]` take one granule more (30, 24).
- At head size 64 that leaves 8 resident blocks a workgroup processor in
  every case. At head size 32, the extra granule can cost one block in
  11 a workgroup processor.
- The card check reads each kernel's shared bytes and resident blocks
  from the runtime.

**Why rows of 65 and not the audit's `Bn[DIST_ENTRIES][NT + 1]`.** Bin e
of thread t is in the same bank in both: (33e + t) mod 32 = (e + t) mod 32.
The final sum's banks are the same too. Rows of 65 add half the bytes (128
against 256) and change no index: the edit is one declaration.

## The card check

Run it in a pause of the teaching (a STOP file in its folder, and its
programs gone), in the ROCm venv with `HIP_VISIBLE_DEVICES=1`, from a
checkout of this change:

1. The kernels' tests:

       AMD_SERIALIZE_KERNEL=3 python -m pytest tests/test_hip_kernels.py tests/test_hip_distance.py -q -rfEs

2. The kernels without the term are the same code. This uses no GPU:

       python training/metrics/large_network_20261204/same_code.py --root . \
           --objdump <ROCm venv>/Lib/site-packages/_rocm_sdk_core/lib/llvm/bin/llvm-objdump.exe \
           --old-ref 1b4a86c5 --out <a folder>/same_code.json

3. The three layouts on the group:

       python training/metrics/dq_bins_20261218/dq_bins.py card --run <the teaching's folder> \
           --group-dir training/metrics/dq_bins_20261218/step3880 --out <a new folder>

   The kernels compile from 1b4a86c5's `hip_attention_grad.py` (rows of
   64), from the checked-out one (65), and from the checked-out one with
   the declaration's `+ 1` made `+ 3` (67). Rows of 67 exist only in this
   program.

   At head size 64 with 16 heads (the teaching's shape) and at 32 with 12
   (the simple loop's), it runs every time step. The inputs are seeded
   random q, k, v and dO, after the unchanged forward with the term. The
   three kernels' dq, D and table gradient are compared bit for bit with
   the old kernel's, and each kernel is timed 5 times, the order turned
   at each.

   It writes `result.json` and exits 0 when measured, 2 when not run, and
   5 on a failed tool or a display reset.

Cost: three compilations and the self-tests (about a minute), then per
shape 236 time steps × 3 kernels × 5 repeats, 3,540 launches of a few
milliseconds each (not yet measured), each with the forward of its time
step. Under 5 card-minutes in all; the program is cut at 20 minutes.

Safety:

- Every launch is waited for before the next.
- The time steps run from the fewest pairs to the most. A launch whose
  time, extrapolated from those before it, would pass 100 ms is not made
  (the display resets at 2 s), and a launch past 100 ms ends the check.
- The launches wait at each copy only (`AMD_SERIALIZE_COPY=3`), the
  teaching's own form since departure 11. Every launch waits instead
  while `LAUNCH_WAIT` stands in the teaching's folder.
- It does not start while the user's programs hold the card, and it stops
  if they take it.
- On exit 5, write `LAUNCH_WAIT` in the teaching's folder, with the
  reason, before the teaching starts again, and find the cause (the
  ruling of 2026-12-16).

The group can be rebuilt on the CPU, beside the run at Idle priority, in
about 10 seconds:

    .venv/Scripts/python training/metrics/dq_bins_20261218/dq_bins.py build --run <the teaching's folder> \
        --games-run <the simple loop's folder> --rounds 609 1027 \
        --network <the teaching's start checkpoint> --step 3880 --out <a folder>

## The decision rule (written before the reading)

Rows of 65 are adopted when all of these hold:

1. step 1's tests pass, and step 2 reads all ten kernels identical;
2. in `result.json`, `new_bit_identical`: the new kernel's dq, D and table
   gradient equal the old kernel's to the bit at every time step of the
   group, at both head sizes. `checked_out_backward_self_test` is true;
3. at 64x16, the new kernel's total over the group is below the old one's
   at each of the 5 repeats (`adopt_new`).

Otherwise the change is rejected, and the reading is recorded with the
reason. The gain is the ratio of the totals (`over_old_by_repeat`). What
that is worth in a step depends on the dq kernel's share of a step, which
this check does not read.

Rows of 67 may then follow, as an item of their own. That needs
`pad3_better_than_new`: bit-identical, and below rows of 65 at every
repeat at 64x16. The proposal would change `+ 1` to `+ 3`, with this
reading and the resident blocks at head size 32 beside it. Otherwise they
are recorded and dropped.

## Files

- `dq_bins.py`: `build` (CPU) and `card` (the card), above.
- `step3880/group.npz`: step 3,880's places and segment lengths by time
  step. `step3880/banks.json`: the bank reading above.
