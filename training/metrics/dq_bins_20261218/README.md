# The dq kernel's distance bins, padded (2026-12-18)

Item R5 of the audit of 2026-12-18, branch `fix/dq-bins-padding`. The
change is one declaration in `wesnoth_ai/hip_attention_grad.py`; this
folder holds the reading that chose its form, and the check on the card
that decides whether it is adopted.

## What changed

The dq kernel with the distance term (`attn_bwd_dq`, instantiated with
the term by `wesnoth_ai/hip_distance.py`) sums the table's gradient in
shared memory. Each thread adds each of its pairs' dS to its own bin of
the pair's entry; after the key loop, lane l of the block sums the bins
of entries l and l + 32 over the threads (64 entries, 32 lanes).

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
  (t + e) mod 32: the lanes of one entry are in 32 banks. In the final
  sum, lane l reads thread u's bin of entry l, then of entry l + 32: bank
  (u + l) mod 32 both times, so it stays free of conflicts, as it was.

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
  from the runtime. It refuses (exit 2) before the first launch of the
  three layouts' kernels if a kernel's static shared bytes are under
  this table's (below, "What it cannot cover").

**Why rows of 65 and not the audit's `Bn[DIST_ENTRIES][NT + 1]`.** Bin e
of thread t is in the same bank in both: (33e + t) mod 32 = (e + t) mod 32.
The final sum's banks are the same too. Rows of 65 add half the bytes (128
against 256) and change no index: the edit is one declaration.

## The card check

Run it in a pause of the teaching (a STOP file in its folder, and its
programs gone), in the ROCm venv with `HIP_VISIBLE_DEVICES=1`, from a
checkout of this change. One command reads every condition of the
decision rule (below):

    python training/metrics/dq_bins_20261218/dq_bins.py card --run <the teaching's folder> \
        --group-dir training/metrics/dq_bins_20261218/step3880 --out <a new folder>

**Every launch waits, in every part.** Each part runs with
`AMD_SERIALIZE_KERNEL=3` and without `AMD_SERIALIZE_COPY`: `run_tool`
sets that for each (`scripts/local_machine.py`, `tool_env`; no part's
command carries `--wait-copies-only`, which the program no longer takes,
and it no longer reads `LAUNCH_WAIT`). Before the first part, `card` reads
the mode each part's command will get, and refuses (exit 2) unless all
three wait for every launch (the modes are then in `result.json`'s
`waits`). The timing's
process refuses to start in any other mode (exit 2,
`guard_timing/refused.json`), and so does the tests' pytest
(`dq_guard_plugin.py`, `guard_tests/refused.json`). The first process
launches nothing on the card.

Before anything runs, it refuses (exit 2) unless 1b4a86c5's template is
the checked-out one but for the bins' declaration and comments, so that
what it reads between the two is the padding alone. Then it runs the
bounds check on the CPU (below), before anything is compiled or launched:
an index out of bounds, and nothing runs (exit 2; `result.json`'s
`bounds` holds the reading and names the index). When it passes, the
reading is in `bounds.json` in the folder. Then it runs three parts, in this order, each with its log in
the folder:

1. `same_code.py` (`training/metrics/large_network_20261204/`), with
   `--old-ref 1b4a86c5` and the ROCm venv's own `llvm-objdump`: whether
   the ten kernels without the term compile to the instructions they had
   before. It uses no GPU, and runs serialized all the same.
   `same_code.log`, `same_code.json`.
2. `tests/test_hip_kernels.py` and `tests/test_hip_distance.py`, through
   the machine's pytest lock (`wesnoth_runs/tools/pytest_locked.py`), with
   every launch waited for, and with `dq_guard_plugin.py`: each launch of
   a dq kernel is checked on its own arguments before it is made. A
   refused launch fails its test, stops the tests, and ends the check
   (exit 2). `tests.log`. If the tests fail, the check ends here, and the
   timing is not run.
3. The three layouts on the group (`card.log`, `measured.json`). The
   kernels compile from 1b4a86c5's `hip_attention_grad.py` (rows of 64),
   from the checked-out one (65), and from the checked-out one with the
   declaration's `+ 1` made `+ 3` (67). Rows of 67 exist only in this
   program.

   It reads each kernel's registers, scratch, shared bytes and resident
   blocks. Before any of these kernels is launched, it refuses (exit 2,
   `guard_timing/refused.json`) if the runtime's static shared bytes of
   one are under what the arrays its source declares take
   (`dq_bins.lds_short`). Then it runs the checked-out backward's
   self-test against the closed form. Then, at head size 64 with 16
   heads (the teaching's shape) and at 32 with 12 (the simple loop's), it
   runs every time step. The inputs are seeded random q, k, v and dO,
   after the unchanged forward with the term. The three kernels' dq, D
   and table gradient are compared bit for bit with the old kernel's, and
   each kernel is timed 5 times, the order turned at each. Each dq launch, the self-test's included, is checked on
   its own arguments before it is made, and each of the timing's must be
   the launch the bounds check read on the host.

`result.json` holds every part's reading, each condition of the rule
(`conditions`) and the verdict (`adopt_new`). The program exits:

- 0: every condition was read. The verdict is in `result.json`, either
  way.
- 2: not run, or stopped because the user's programs took the card. Not
  run is: refused before the card (the run not stopped, a file missing,
  the layouts, a part that would not wait for every launch, an index out
  of bounds on the host); or a part refused on the card, before the
  launch in question (its `refused.json`): a launch out of bounds, a
  process started in another mode, a compiled kernel's static shared
  memory under its source's, or the layouts or the mirror refused in the
  timing's own process. That last can happen only if the checkout
  changed after `card` read both.
- 3: the launch bound stopped the timing (below). That is not a fault of
  the card, and there is no verdict. Read `card.log` before a new run.
- 4: the kernels' tests failed: the change is rejected, and the timing
  was not run. If a failure in `tests.log` names a HIP error, handle it
  as 5.
- 5: a part failed, or a display reset was logged during a part on the
  card.

**The speed rule, read with every launch waited for.** The rule's third
condition compares the kernels' totals over the group. Each launch is
timed between two events recorded just before and just after it, and is
waited for before the next. With `AMD_SERIALIZE_KERNEL=3` the runtime
also waits for the stream before and after each launch
(`training/metrics/wait_cause_20261216/README.md`, "The runtime's
source"). Whatever those waits add between the two events, if anything,
is added to the three kernels alike: the same launches, as many of each,
in the same mode, the order turned at each repeat. A time added to both
sides does not change which total is the lower, so "below the old kernel
at every repeat" still reads the kernels' own time; it can only pull
`over_old_by_repeat` toward 1, so the gain read is if anything
understated. `shortest_launch_ms` bounds what the waits can add to one
launch's reading.

What the rule does not answer: the run's wall time in its own mode. The
teaching waits at each copy only (departure 11), so its launches queue
behind each other, and what the kernel's gain is worth there depends on
what else the card does meanwhile. That is read from the run's own step
times once its pin moves, not here (the rule below already says the gain
in a step is not read).

**Time on the card,** by estimate, every part serialized:

- `same_code.py`: four compilations on the CPU, about a minute (not
  measured).
- The tests: 43 tests in 20 s on 2026-12-07, every launch waited for.
- The timing: the three layouts' compilations, and the forward's and the
  checked-out backward's with their self-tests (about a minute, not
  measured). Then per shape 236 time steps × 3 kernels × 5 repeats: 3,540
  timed launches, with one forward a time step.
  - The kernels: the serialized profile of 2026-12-15
    (`docs/large_network_prereg_20261204.md`, "The profile") read the
    attention's backward at 8.5 s over 178 time steps × 12 layers, at
    1,311 tokens a time step: 4.0 ms a time step and layer, dq and dk/dv
    together (one launch of each). Step 3,880's group has 1,676 tokens a
    time step, so about 1.6 times the work (it goes as the square of the
    tokens): about 6.5 ms for the two. Taking all of that for dq, a dq
    launch at 64x16 takes at most about 8 ms: about 30 s for its 3,540
    launches, and about 11 s at 32x12 (12 heads of 32: 0.375 of the
    work).
  - The waits: on the new driver the run took 126.1 ms a decision with
    every launch waited for (22 steps), against 97.2 at each copy only
    (its first three steps after; `docs/large_network_prereg_20261204.md`,
    departure 11). That is 28.9 ms a decision. A time step is about 3.95
    decisions (the profiled group's 702 over 178; step 3,880's 933 over
    236), so about 114 ms a time step, over 2,123 launches a time step
    (pause A, (a)'s counts): about 54 µs a launch. The timing's 7,000
    launches and their fills add seconds.
  - For scale: pause A's (b) ran the loop's pass serialized at 160M over
    1,291 time steps (its three groups' 646, 419 and 226), so about
    15,500 launches of this kernel with the term at 64x16 (one a time
    step and layer) among the rest, in 536 s, with no fault and no
    display reset (`training/metrics/pause_a_20261218/`). The timing
    launches it fewer than half as often, alone.
- The bounds checks: 5.9 s for `bounds` on this group on the CPU
  (2026-12-18), before the first part, and about as much again in the
  guards.

About 5 minutes in all, under 10. Each part is cut at 20 minutes
(`--cut-min`).

Safety:

- Every launch is waited for before the next, in every part (above).
- Every launch of a dq kernel is checked on the host before it is made
  (below).
- The time steps run from the fewest pairs to the most. Each kernel is
  first launched once, untimed, on the fewest pairs, so that a module's
  first launch and the card's clocks after the pause do not weigh on the
  bound or on the first repeat. A launch whose time, extrapolated from
  the time steps before it, would pass 100 ms is not made (the display
  resets at 2 s). A launch that takes longer than 100 ms ends the timing.
  Both end with exit 3.
- It does not start while the user's programs hold the card, and it stops
  if they take it.
- On exit 5, write `LAUNCH_WAIT` in the teaching's folder, with the
  reason, before the teaching starts again, and find the cause (the
  ruling of 2026-12-16).

The group can be rebuilt on the CPU in about 10 seconds. The program
sets itself at Idle priority, with torch on 4 threads, so it can run
beside the teaching. `build` ends with the bounds check on the group it
wrote; `bounds` runs that check alone, to the file `--out` names (it has
no default, so that a reading of the committed group writes outside the
checkout and leaves it clean):

    .venv/Scripts/python training/metrics/dq_bins_20261218/dq_bins.py build --run <the teaching's folder> \
        --games-run <the simple loop's folder> --rounds 609 1027 \
        --network <the teaching's start checkpoint> --step 3880 --out <a folder>
    .venv/Scripts/python training/metrics/dq_bins_20261218/dq_bins.py bounds \
        --group-dir training/metrics/dq_bins_20261218/step3880 --out <a file outside the checkout>

## The bounds check

The dq kernel's indices are computed in Python as its source computes
them, and checked against what they index, before the kernel is launched
(`dq_bounds.py`, `dq_mirror.py`).

**Where it runs:**

- On the CPU, `dq_bounds.host_check`:
  - The end of `build` writes it to its folder's `bounds.json`, and
    `dq_bins.py bounds` to its `--out`. `step3880/bounds.json` is this
    group's: 474 launches, 1,896 checks, no index out of bounds
    (2026-12-18).
  - `dq_bins.py card` (`card`, after the layouts' check and before it
    looks at the card) runs it on the exact group, shapes and sources the
    card will launch, and refuses on any index out of bounds.

  It reads 8 kernels: `attn_bwd_dq` with the term at rows of 64, 65 and
  67, and without the term, each at head sizes 32 and 64. It reads them
  on 474 launches: each of the group's 236 time steps at 64x16 and at
  32x12, as `measure` makes them, and the checked-out backward's
  self-test at both head sizes, as `hip_distance._self_test_backward`
  makes them (rebuilt on the CPU from its seeded problem). The kernel
  without the term is the one the kernels' tests launch.
- On the card, `dq_bounds.Guard`, which checks each launch of a dq kernel
  on its own arguments (shapes, strides, addresses, offsets and places)
  just before it is made, and refuses it otherwise: its `refused.json`
  names the index, and the launch is not made.
  - In the timing, in `measure` (`dq_bins.py`); there each launch must
    also be the launch `host_check` read, but for its addresses.
  - In the checked-out backward's self-test, which the timing's process
    runs through the library: `dq_bounds.install` routes
    `hip_distance`'s and `hip_attention_grad`'s launches through the
    guard, and registers their dq kernels as they are built.
  - In the kernels' tests, through `dq_guard_plugin.py`.

**What it covers,** for every block of the grid, thread, row, key tile
and key:

- every index into shared memory (`Ks`, `Vs`, `Kp`, `Kn`, `Tb`, `Bn`),
  dimension by dimension, against the dimensions the source declares, and
  each 16-byte access on a 16-byte boundary;
- the bins' column: the entry of every pair of places (the kernel's
  `dist_entry`, in numpy, held to `attention_distance.pair_entries` by a
  test), with the rows and keys past a segment at the nowhere entry; and
  that each bin added is one the zeroing and the final sum cover;
- every read and write of the tensors passed (q, k, v, O, dO, lse, D, dq,
  the offsets, the places, the table and its gradient), against the
  elements the tensor's view spans;
- what those indices take for granted: the element types, the layouts
  (heads D apart, a unit stride within a head, the strides passed equal
  to the tensors'), the kernel's int arithmetic inside int32, the
  launch's ints inside C's int, its threads equal to the instance's NT.

**Its tie to the source.** The shared arrays' dimensions, the term's
constants and each instance's template parameters are parsed from the
source. The rest of the code the check mirrors (the template up to the
dk/dv kernel) is hashed with those values blanked. A source with another
hash is refused until the check is read against it again and the hash
updated (`dq_mirror.MIRRORED_SHA256`). `tests/test_dq_bounds.py` checks
that every line the check mirrors is in the source, that a changed kernel
is refused, that this group passes, and that shrunk declarations and
corrupted layouts are refused.

2026-12-28: the template has gained a flag, TURN, for the turns' kernels
(`wesnoth_ai/hip_turns.py`), whose blocks read the rows of a list. It is false
in every kernel that existed before it, and their machine code is what it was:
the ten without the term and the eight with it, by `same_code.py`'s
comparison. The mirror was read again against the changed text, and its hash
updated, in `step3880/bounds.json` too: with the flag false the keys are the
segment's rows in order, and no index and no shared array changes. The mirror
does not cover the turns' kernels. `tests/test_host_kernels.py` runs those, and
these, on the processor beside memory that they may not touch.
`dq_bins.py` refuses to compare templates that differ in more than the bins'
declaration, so it no longer takes `--old-ref 1b4a86c5` from a checkout with
the flag: to run it again, check out a commit from before.

The check's own arithmetic is held to the kernel's apart from that:
`tests/test_dq_bounds_literal.py` transcribes `attn_bwd_dq` statement by
statement, in plain loops over every block, thread, row, tile and key,
written apart from the check's vectorised form. On four small launches
(head sizes 32 and 64, with and without the term, rows and lse's rows
padded, segments that end inside a tile, on one, on a block and past
one, codes that stand nowhere) the largest index of every statement is
the check's reach at its site, site by site, and the two read the same
set of sites. A tensor one element short of what the kernel reads (q,
the table's gradient) is refused at its site, at that element. Thirteen
deliberate slips in the check (a dropped chunk or head term, the wrong
row stride, D's head offset, the block of the table's gradient, the pair
loads' second key, and others) each fail it (2026-12-18, a scratch run,
not kept).

**What it cannot cover: the compiler's lowering.** It reads the source,
not the machine code. The access widths the compiler emits, spills to
scratch, and how it lays out the shared arrays are not seen. Three things
cover part of that ground instead:

- `same_code.py` compares the machine code of the ten kernels without the
  term with 1b4a86c5's;
- the timing reads each layout's compiled dq kernel's static shared bytes
  from the runtime, and refuses before the first launch of any of them
  (exit 2) if one is under what the arrays its source declares take:
  14,656, 14,784 and 15,040 bytes at head size 64, 11,584, 11,712 and
  11,968 at 32. More is no harm (padding between the arrays). It does not
  see how the compiler places the arrays inside that, and it runs after
  the kernels' tests, whose launches of the checked-out kernel rest on
  the bounds check alone. Scratch (`spilled` in `measured.json`) and
  resident blocks are recorded, not checked;
- the timing compares dq, D and the table's gradient with the old
  kernel's to the bit, which reads the behaviour.

The forward and the dk/dv kernel are not checked: this change does not
touch them.

## The decision rule (written before the reading)

Rows of 65 are adopted when all of these hold:

1. the kernels' tests pass, and `same_code.py` reads all ten kernels
   identical;
2. `new_bit_identical`: the new kernel's dq, D and table gradient equal
   the old kernel's to the bit at every time step of the group, at both
   head sizes. `checked_out_backward_self_test` is true;
3. at 64x16, the new kernel's total over the group is below the old one's
   at each of the 5 repeats.

`card` reads all of them and writes each in `result.json`'s
`conditions`; `adopt_new` is true when every one holds. Otherwise the
change is rejected, and the reading is recorded with the reason. The gain
is the ratio of the totals (`over_old_by_repeat`). What that is worth in
a step depends on the dq kernel's share of a step, which this check does
not read.

Rows of 67 may then follow, as an item of their own. That needs
`pad3_better_than_new`: bit-identical, and below rows of 65 at every
repeat at 64x16. The proposal would change `+ 1` to `+ 3`, with this
reading and the resident blocks at head size 32 beside it. Otherwise they
are recorded and dropped.

## Files

- `dq_bins.py`: `build` and `bounds` (CPU) and `card` (the card), above.
  `card` writes `result.json`, `bounds.json` and the parts' readings and
  logs in its folder.
- `dq_group.py`: `build`'s group and its banks.
- `dq_mirror.py`: what the bounds check reads from the kernel's source,
  and its tie to it.
- `dq_bounds.py`: the bounds check (`host_check`) and the guard of the
  launches on the card (`Guard`, `install`).
- `dq_guard_plugin.py`: the guard in the kernels' tests.
- `step3880/group.npz`: step 3,880's places and segment lengths by time
  step. `step3880/banks.json`: the bank reading above.
  `step3880/bounds.json`: the bounds check on that group.
