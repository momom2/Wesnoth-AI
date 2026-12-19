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
- **No take runs beside a replay.** At each take, `group_gradients`
  hands the group's games and the following group's to the replay's
  processes (`--workers 3`) and does not wait for the following group's
  (`tools/pg_game_pass.py`, `group_gradients`; `tools/pg_positions.py`,
  `PositionLoader.prefetch`). Left so, that replay would start in the
  warm-up take and might still run in the second, the new way's first
  timed take, while the later takes would find it done: an uneven
  footing that the order old, new, old, old, new does not cancel. So the
  check replays and holds both groups' games before the first take
  (`replay_ahead`), and no take hands any game to the replay. The first
  line of `takes.log` gives the games replayed and the seconds it took.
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
  first take of its way and with the other way's, twice:
  - by value (`training/metrics/wait_cause_20261216/same_group_again.py`,
    `compare`): per parameter, the elements that differ and the largest
    difference in float32 spacings. It compares with `!=`, so a -0.0
    against a 0.0 reads as the same;
  - by bits (`bits_differ`, each gradient read as 32-bit integers): the
    parameters whose gradients differ in any bit, a zero's sign included.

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
   `same_group_again.py`). "Differs" below means in any bit, a zero's
   sign included (`bits_differ`), and its size is the largest difference
   in float32 spacings (`compare`; 0 where only a zero's sign differs).
   - **The loss and the six sums** are the same to the bit in all five
     takes. If not: not exact.
   - **A parameter the old way repeats to the bit** (takes 3 and 4 the
     same as take 1 in every bit) differs in none of the seven
     comparisons (takes 2 to 5 against take 1, takes 3 to 5 against take
     2), between the ways or within the new way. If one does: not exact.
   - **A parameter the old way does not repeat, and
     `encoder.end_turn_token`,** are weighed like against like: the new
     way's two takes against the first take (takes 2 and 5 against take
     1) against the old way's two (takes 3 and 4 against take 1). The
     new way's widest is to be no wider than the old way's, and for
     `encoder.end_turn_token` no wider than 32 spacings or the old way's,
     whichever is more. Past that, exactness is open, not failed: chance
     most likely, since a change in the arithmetic at the loss would
     show in every gradient below it, the ones the card repeats
     included. (Weighed against every comparison of the new way, five
     against the old way's two, an exact change would read wider about 5
     times in 7 by chance alone; like against like, about 1 in 2, and
     then open.)
2. **Faster.** The new way's mean seconds over its two timed takes is
   below the old way's over its two by more than the two takes of one
   way differ (the larger of the two differences). The takes run new,
   old, old, new after the warm-up, so a drift through the process
   cancels, and no take runs beside a replay ("What the check reads").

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
- the speed in the run's mode is then read after the pin move, by the
  departure's own rule (its text below): the first 100 steps after the
  move against the last 100 before it, the pin moved back if the steps
  after are slower by more than two standard errors;
- a reading of OPEN because exactness is open is run again once, in a
  pause of its own. Open twice, the change stays out, and the parameters
  past the old way's spread are looked into first.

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
one.

- **It holds the machine awake** while it lives (`keep_awake`): the
  teaching's chain, which held it awake, is stopped, and a sleep in a
  take would end it as a fault or a hang.
- **`OPEN` stands in the out folder while the takes run.** An ordinary
  end removes it. A fault replaces it with `FAULT`, whose text names the
  check, its out folder and its end: the text `LAUNCH_WAIT` is to take.
  The check writes nothing in the run's folder, `LAUNCH_WAIT` included.

**Exit status:**
- 0: read; `result.json` written and the decision printed. A count of
  the display driver's starts that could not be read is no start
  (`DRIVER_CHECK_FAILED`, `scripts/local_machine.py`): the takes are
  decided, and `result.json`'s `display_driver_starts` says `not read`;
- 2: not run, refused or stopped, an ordinary end: the run not stopped
  or its tool alive, the out folder not empty or in the wrong place, the
  checkout under the pinned root, no GPU picked, the card the user's
  (before the takes, or taken during them, the takes then stopped), the
  wait at each launch not set in the worker, no group of at most 200 time
  steps left in the chunk (pass `--chunk` and `--group`), or takes that
  did not run in the registered order;
- 5: a fault, with `FAULT` written: a take failed or was cut (15
  minutes); or, whatever the takes' end, a display reset, a count of
  them that could not be read, or a start of the display driver while
  they ran.

**After an ordinary end** (0 or 2, no `OPEN` and no `FAULT` in the out
folder): remove the STOP file only if this pause placed it, and remove
the worktree. The out folder can go once its `result.json` is recorded.

**After a fault.** A fault is exit 5; or `OPEN` left standing with no
check alive (the check was killed, or the machine went down); or any
other end of the check itself (a status that is none of 0, 2 and 5, an
error of the check's own). The teaching's runner cannot see such an end:
it reads display resets while its own tool runs, and `LEG_OPEN` at a
start (`scripts/teach_legs_local.py`), and the check ran on the card
while the teaching was stopped, leaving neither. So:
1. **Leave the STOP file standing.**
2. **Write `LAUNCH_WAIT` in the run's folder** before the teaching goes
   on, with the text of `FAULT`, or, with no `FAULT`, a line naming this
   check, its out folder and how it ended. The session that ran the
   check writes it, since the check does not. The teaching then runs
   with the wait at each launch while the file stands (`CLAUDE.md`, "The
   desktop's GPU").
3. **Tell the run's session at once.** Nothing is relaunched until the
   card is shown to compute again. If HIP no longer starts (faults have
   wedged it until a restart before: `CLAUDE.md`, "The desktop's GPU"),
   the machine is restarted first, by the run's session's order.
4. **Find the cause and record it** (`takes.log`, Windows' System log,
   the device events). Only then is `LAUNCH_WAIT` removed, by the session
   that found it, which says so after.
5. The check's reading is lost with the fault: the change stays out
   until the check is run again, in a pause of its own.

**Card time:** one process. Loading the network, reading the chunk's
records and replaying the two groups' games, then five takes of at most
200 time steps, at most about 88 s each: about 7.3 minutes of takes,
about 10 in all. Cut at 15 minutes.

**Tested on the CPU** (`tests/test_exact_copies_check.py`): the rule on
made-up takes, bits and like-for-like included; `compare` against
`bits_differ` on a zero's sign; every refusal before a start; every end
after the takes, with `OPEN`, `FAULT` and `result.json` as above; and the
worker itself on the suite's games (`--device cpu`), which replays both
groups' games before its first take, reads exact by value and by bits,
and puts the new forms back after its takes.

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
> much>; <seconds a take, old and new>, <decision>.
>
> **The speed in the run's mode, and the number that decides.** Read
> from `log.jsonl`, as departure 11 read its own: seconds a decision
> (the steps' seconds over their decisions) over the first 100 steps
> after the move that keep their layers together, against the last 100
> steps before it that do. The standard error of each is the standard
> deviation of its steps' own figures (a step's seconds over its
> decisions) over the square root of 100; that of the difference, the
> two combined in quadrature.
> - **The pin moves back** if the steps after the move are slower by more
>   than two standard errors of the difference: to <the commit before>,
>   at the next stop between steps, recorded under this departure, and
>   the cause is read before the change is proposed again.
> - **Otherwise the pin stays,** within two standard errors either way
>   included: what is taught is the same to the bit, so the change has
>   no other cost.
> - **The gain is recorded** with its standard error either way. The
>   study's model puts it at 1.9 to 4.2% of a time step's time
>   (`training/metrics/one_copy_staging_20261218/DESIGN.md`); 100 steps
>   may not resolve a gain that size, and it is then recorded as not
>   resolved.
>
> The kill criteria are the run's own, unchanged.
