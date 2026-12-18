# The pass's forms without a card-to-card copy: the card check (written 2026-12-18)

Note 1 of the one-copy-staging study
(`training/metrics/one_copy_staging_20261218/DESIGN.md`, "What else is
within reach"). The branch is `fix/exact-no-copies`. It reaches the
teaching only at a pin move, as a numbered departure written before it
takes effect (text below), and only if this check reads as below. **Not
run yet: there is no card time for it now.** It runs in a registered
pause of the teaching.

## What changed

Three forms of the whole-game pass, which both passes run: the
teaching's (`tools/pg_teach.py`) and the loop's (`tools/pg_game_pass.py`,
step 7 of the larger network's prereg).

| site | before | after | copies a time step before |
|---|---|---|---:|
| `wesnoth_ai/own_loss.py`, `_log_softmax_masked` | `logits.masked_fill(~valid, -inf)` | `torch.where(valid, logits, -inf)` | 12 |
| `wesnoth_ai/pg_loss.py`, `action_log_probs` | `legal_log_probs(...)[:, 0]` | `.squeeze(1)` when a row holds one action, `[:, 0]` otherwise | 1 |
| `tools/pg_game_pass.py`, `_add_readings` (the six lines of `_forward_group`, moved into a function the tests and this check can swap) | `sums[1] = torch.maximum(sums[1], m)` | `torch.maximum(sums[1], m, out=sums[1])` | 1 |

Each copy is a card-to-card `hipMemcpyAsync`. In the run's mode
(`AMD_SERIALIZE_COPY=3`, departure 11) each one waits for all the work
queued before it and again for itself, and by the study's model the card
then idles while the host records the next stretch of launches. The
study puts the 14 at 1.9 to 4.2% of a time step by that model, unread on
the card.

**Why each is exact.** Cited at torch 2.14.0's commit 11ef1093, the ROCm
build's (`DESIGN.md`, "What drains"):
- **The masked law.** The forward selects the same values: `where` takes
  each valid entry from `logits` and -inf elsewhere, as the clone that
  `masked_fill` fills does (`TensorAdvancedIndexing.cpp:2513-2522`). The
  backward of `where` is `where(condition, grad, 0)`
  (`derivatives.yaml:1967-1970`) and that of `masked_fill`
  `grad.masked_fill(mask, 0)` (`:1095-1096`), with `mask` = `~valid`:
  the gradient where valid, +0.0 elsewhere, in both.
- **The column.** `squeeze(1)` of an [n, 1] tensor is a view of the same
  values, and its backward is `unsqueeze_to`, a view of the gradient
  (`derivatives.yaml:1657-1660`, `FunctionsManual.cpp:1307-1328`).
  `select`'s backward wrote the same gradient into a zeroed [n, 1]
  (`TensorShape.cpp:2267-2275`): with one column, the same values. Every
  batch the passes stage holds one action a row (`stage_actions`). A
  batch of several actions a row keeps `[:, 0]` and its copy.
- **The maximum.** The same kernel on the same two values, written into
  `sums[1]` rather than into a new tensor then copied there. The output
  is the same element as one of the inputs, which torch's iterator
  allows (only a partial overlap is refused). Nothing there asks for a
  gradient.

**On the CPU** (`tests/test_exact_no_copies.py`, the old forms in
`tests/helpers/copy_forms.py`):
- the loop's pass, each step recomputed on the packed trunk as on the
  card, and without the recomputation: every group's gradient, its six
  sums and its loss the same to the bit;
- the teaching's steps and probes: every step's gradient, every line of
  `log.jsonl` and `probe.jsonl` but its times, and the saved state;
- the laws' other readings (the class masses, the head scores, the KL,
  the probes' offsets, the own rows' imitation loss at a teacher's top
  actions), each with its gradient on every logit, -inf entries and
  zeros included;
- a trace of the operations that become a card-to-card copy: 14 a
  recomputed time step at the three sites with the old forms (10 without
  the recomputation), none with the new, and no other added.

**A correction to the study.** `DESIGN.md` says `where` is "one kernel,
no copy". It is two kernels and no copy. With -inf given as a number,
torch makes it a 0-dim tensor on the card (`TensorCompare.cpp:657-663`,
`scalar_tensor`: `TensorFactories.cpp:1023`), which is a fill kernel
(`Fill.cpp:25-36`, `FillKernel.cu:24`), not a `hipMemsetAsync`. The
backward's 0 is made the same way. So at the three sites, a time step
holds, by torch's source (not traced on the card):

| | launches | card-to-card copies |
|---|---:|---:|
| before | 22 | 14 |
| after | 25 | 0 |

In the run's mode a launch does not wait, so the 14 waits go and the
three launches added do not wait.

**Not changed, and why:**
- the 3 `slice_backward` copies (`model.py:840-841`, `memory.py:104`): not
  exact without a change of the code's form (`DESIGN.md`, note 1);
- the 48 fills inside torch's reduction (`DESIGN.md`, note 2);
- `sums[1] = torch.maximum(...)` in `GamePass.run` (`tools/pg_game_pass.py`,
  the loop's total over its groups): one copy a group, not a time step,
  and the teaching does not run it.

## What the check reads

`one_group_old_new.py` differentiates one group of the teaching from its
saved state, read in place (`state.pt` and `config.json`; nothing is
written in the run's folder), in the two ways:
- **old:** the forms above as they were, swapped in by the check from
  `tests/helpers/copy_forms.py`;
- **new:** the branch's code.

Each take's row in `takes.jsonl` names the module each form came from,
so the swap can be read afterwards.

- **The group** is the one the teaching takes next, or the first after
  it in its chunk of at most 200 time steps (`MAX_TIME_STEPS`; or
  `--chunk` and `--group`).
- **The layers are kept together,** as the run keeps them since step
  1,813 while the user's programs leave it the room (`docs/status.md`),
  and each step is recomputed in the backward, as on the card.
- **Every launch is waited for** (`AMD_SERIALIZE_KERNEL=3`). `run_tool`'s
  `serialize=True` sets it, and the worker refuses to go on (exit 2)
  unless it is set before torch is loaded.
- **The host's data** reaches the card through `wesnoth_ai/host_copy.py`,
  as in the teaching, and no pinned memory is made (`host_copy.py` makes
  none on a ROCm build). The gradient comes back to ordinary memory.
- **One process, five takes:** old (which also warms the process), new,
  old, old, new. Each take's gradient is compared on the host with the
  first take of its way and with the other way's
  (`training/metrics/wait_cause_20261216/same_group_again.py`, `compare`).
  The loss and the six sums are kept as their float64 bits. The seconds
  of a take are the pass's own (`GamePass._clock`, which waits for the
  card).
- **The user's programs** are read from Windows' counters before the
  takes start (`GpuYield`, at 25% of an engine or 3,600 MB held by the
  others). The check does not start while they hold the card, and the
  takes are stopped if they take it (read every 30 s; exit 2).

It does not read the card's busy share, nor the memory each way holds:
the new forms save the same tensors as the old (a mask of the same shape
in each `where` for each `masked_fill`), and make no larger one.

## The decision rule (written before the check runs)

The program prints `ADOPT`, `OPEN` or `DO NOT ADOPT`, and `result.json`
holds `decision` with every reading and every take.

1. **Exact on the card.** The card does not repeat every gradient by
   itself: `encoder.end_turn_token` differs between two takes of one way
   in about 30 of its 1,024 elements, by at most 32 float32 spacings in
   three takes against a first (`training/metrics/wait_cause_20261216/README.md`,
   `same_group_again.py`). So "the same at every take" reads:
   - the loss and the six sums are the same to the bit in all five takes;
   - every parameter the old way repeats to the bit is the same to the
     bit between the ways and within the new way;
   - a parameter the old way does not repeat differs between the ways,
     and within the new way, by no more float32 spacings than within the
     old way;
   - `encoder.end_turn_token` differs between the ways, and within the
     new way, by no more than 32 spacings or than within the old way,
     whichever is more.

   If only `encoder.end_turn_token` is past its bar, exactness is open,
   not failed: a change in the arithmetic would show in the gradients
   the card repeats.
2. **Faster.** The new way's mean seconds over its two timed takes is
   below the old way's over its two by more than the two takes of one
   way differ (the larger of the two differences). The takes run new,
   old, old, new after the warm-up, so a drift through the process
   cancels.

**ADOPT** where 1 holds and the new way is faster. **DO NOT ADOPT**
where 1 fails: find the parameter and the layer that differ (the
`against_the_first_*` entries name them, with the rows) and the cause.
**OPEN** otherwise: exactness open, or the speed not resolved, or slower.

**What to expect, and what follows from it.** Every launch waits in this
check, and a card-to-card copy does not: its wait comes from
`AMD_SERIALIZE_COPY`, which this check does not set. So here the copies
removed were among the cheap commands, and the new way adds three
launches a time step, each now waited for (the table above). The study's
gain is a gain of the run's mode, and this check is not expected to show
it. Three takes of one group in one process, with every launch waited
for, spread over 99.27 to 99.55 s, 0.3% (`same_group_again.py` on
2026-12-16, takes 2 to 4, kept outside the repository in
`wesnoth_runs\wait_cause_20261216\same_group_again\takes.jsonl`). That is
more than three launches a time step added to about 2,123 (`DESIGN.md`,
"launches") are likely to move a take. So the expected reading is exact,
with the speed not resolved: OPEN. Read so, the check has done its part:
- exact on the card, and not measurably slower with every launch
  waited for;
- the speed in the run's mode is then read after the pin move from the
  run's first 100 steps against the 100 before, as departure 11 read
  its own; the departure says so;
- a reading of OPEN because exactness is open is run again once, in a
  pause of its own.

A reading of slower by more than the takes' spread is OPEN by the rule,
but the change is not moved in on it: the cause is read first.

## Running it

With the teaching stopped between steps (a STOP file in its folder, its
tool gone), and no program of the user's on the card, in a terminal (not
PowerShell's bash):

    set HIP_VISIBLE_DEVICES=1
    %USERPROFILE%\venvs\wesnoth_rocm\Scripts\python training\metrics\exact_copies_20261219\one_group_old_new.py --run %USERPROFILE%\wesnoth_runs\large_network\teaching --games-run %USERPROFILE%\wesnoth_runs\simple_loop --rounds 609 1027 --out %USERPROFILE%\wesnoth_runs\exact_copies_20261219

Run it from a checkout of the branch (a worktree), never from the pinned
run's: it refuses a checkout under `%USERPROFILE%\wesnoth_runs\worktrees`
(`--pinned-root`), and an out folder in the run's folder or under that
one. Afterwards, remove the STOP file only if this pause placed it, and
remove the worktree. The out folder can go once its `result.json` is
recorded.

**Exit status:**
- 0: read; `result.json` written and the decision printed;
- 2: not run or refused: the run not stopped or its tool alive, the out
  folder not empty or in the wrong place, the checkout under the pinned
  root, no GPU picked, the card the user's (before or during the takes),
  the wait at each launch not set in the worker, no group of at most 200
  time steps left in the chunk (pass `--chunk` and `--group`), or takes
  that did not run in the registered order;
- 5: the takes failed or were cut (15 minutes), or a display reset or a
  start of the display driver happened while they ran.

**Card time:** one process. Loading the network and replaying the
chunk's games, then five takes of at most 200 time steps, at most about
88 s each: about 7.3 minutes of takes, about 10 in all. Cut at 15
minutes.

**Tested on the CPU** (`tests/test_exact_copies_check.py`): the rule on
made-up takes, every refusal before a start and after the takes, and
the worker itself on the suite's games (`--device cpu`), which reads
exact and puts the new forms back after its takes.

## The departure's text

To be numbered and entered in `docs/large_network_prereg_20261204.md`
before the pin moves, with the check's reading filled in:

> **Departure N (written <date>, in effect from step S): the pass's
> forms without a card-to-card copy.** From step S the teaching runs from
> a pin at <commit>, whose pass differs from the one before in three
> forms only (`fix/exact-no-copies`): the masked log laws select their
> -inf entries with `where` instead of an out-of-place `masked_fill`
> (`wesnoth_ai/own_loss.py`), the one action's log probability is taken
> as a view instead of with `[:, 0]` (`wesnoth_ai/pg_loss.py`), and the
> running maximum of |d| is written into its element instead of assigned
> to it (`tools/pg_game_pass.py`). That removes 14 card-to-card copies a
> time step, each of which waits in the run's mode for all the work
> queued before it, and adds three launches, which do not wait. Nothing
> that is taught changes: the values and every gradient are the same to
> the bit, by construction and on the CPU by test
> (`tests/test_exact_no_copies.py`: the loop's pass, the teaching's
> steps and probes, the laws' other readings). On the card,
> `training/metrics/exact_copies_20261219/one_group_old_new.py` read one
> group of the teaching (chunk <c>, group <g>, <t> time steps) from its
> state at step <s>, old and new in one process with the wait at each
> launch: <exact: yes / open>, <the loss and the sums the same in all
> five takes>, <the parameters the card does not repeat, and by how
> much>; <seconds a take, old and new>, <decision>. The speed in the
> run's mode is read from the first 100 steps after the pin move against
> the 100 before it, as departure 11 read its own. The kill criteria are
> the run's own, unchanged.
