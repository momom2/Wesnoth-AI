# The trunk's float16 weights from a copy: the card check (2026-12-18)

The audit of 2026-12-18 (plan R8, `fp16-trunk-weights`, the exact part).
The branch is `feature/fp16-trunk-weights`. It reaches the run only at a
pin move, as a numbered departure (D13 in the plan), and only if this
check reads as below. The change is in `GamePass._step`
(`tools/pg_game_pass.py`), which two passes run:
- the teaching's (`tools/pg_teach.py`), from the pin move on;
- the loop's (`tools/pg_game_pass.py --fp16 --packed-trunk`, run by
  `scripts/simple_loop_local.py`), which the chain runs from the same
  pinned worktree for the larger network's own games (the prereg's step
  7), from whichever pin step 7 starts on.

Both take the same code and the same exactness. This check reads the
teaching's pass. What differs for the loop's is its memory (below).

## What changed

Each pass's step runs under the card's float16 autocast, which casts
each linear weight and bias of the trunk from float32 to float16 in every
forward. That is 151.0M weights in each of a time step's two forwards:
the step is recomputed in the backward pass, and autocast keeps a cast
only until its block ends (`tools/pg_game_pass.py`, `_step`). The audit's
verifier put the casts at 9-10 ms of about 368 ms a time step (2.4-2.7%),
from bandwidth. That is an estimate, not a measurement. Against it, the
nodes that stand in for the casts cost the CPU under 1 ms a time step:
about 0.6 ms for the 96 of a forward and their backward (the branch's
review, measured on this CPU at Idle priority, 4 threads).

Since the branch, the linears read their float16 values from the model's
frozen copy of the trunk (`WesnothModel._weight_copy`, the copy the fused
fp16 loop of the probe already reads). It is made again once after each
change of the weights, at the first forward that follows. Its values are
the casts' values, by the same conversion. In the graph, a node stands
where autocast's cast stood (`wesnoth_ai/fp16_weights.py`). Its backward
casts the gradient to float32, as autocast's cast does. There is one node
a parameter a block, as autocast's cache holds one cast. The float32
weights stay on the card, and the gradient lands in their `.grad` as
before.

One node a block is one cast a block only where autocast's cache lives
exactly as long as the block: where the block opens outside any other
autocast block, enabled or not. Inside a disabled one the cache keeps a
cast from one block to the next, and a copy read in each block gives
another gradient (shown on the CPU). So the copy is read only in a block
opened outside any other, as the step's forward is, or inside a backward,
where torch's checkpoint recomputes the step and throws the graph away
(only the values of what it saves count there). Anywhere else the trunk
takes autocast's casts.

On the CPU, under its float16 autocast, every parameter's gradient is
autocast's to the bit (`tests/test_fp16_weights.py`):
- over three steps with the weights written in place between them;
- with the forwards in one block or in several;
- recomputed with the layers together or in turn;
- inside an enabled autocast and inside a disabled one, where the copy is
  not read;
- and in the teaching itself, which reads the copy: six steps, every
  step's gradient and the saved state the same.

What is exact:
- the forward's values and every gradient, by construction and on the
  CPU by test;
- the probe's readings, since it reads the same copy, made at the same
  values.

What is not the same:
- the time;
- the memory the step holds on the card (below);
- when the copy is made: at a process's first step, and again at each
  step's first forward. Before, the probe's forward made it, every 100
  steps, and a process that starts on a probed step (a leg's first, or
  one ended by a save) leaves that probe to the process before it, so
  its own first probe can be up to 100 steps in. The loop's pass, which
  runs no probe, never made it.

On the card, the gradient is read here.

## The check

`one_group_both_ways.py` differentiates one group of the teaching from
its saved state in the two ways:
- old: torch's autocast alone, which runs main's code (d14dfc12) for the
  trunk to the call;
- new: the copy.

The group is the one the teaching takes next, or the first after it in
its chunk of at most 200 time steps (`MAX_TIME_STEPS`; or `--chunk` and
`--group`). A take is about 0.44 s a time step, with the wait at each
launch and the layers together (the run's `log.jsonl`, steps 1,813 to
2,504), so at most 88 s at 200 time steps. The median group of the run's
first 4,000 steps has 241 time steps, and the largest 1,361. The bound
keeps the check to about 10 card-minutes.

The layers are kept together, as the run keeps them since step 3,112, and
the wait is at each launch (`AMD_SERIALIZE_KERNEL=3`, run_tool's
`serialize=True`). It runs three fresh processes:

| process | takes | what it reads |
|---|---|---|
| `paired` | old (warms the process), new, old, old, new | each take's gradient against the first take of each way, on the host; the loss, the sums and the seconds of each take |
| `old` | old | `own_mb` (Windows' counters, as the teaching reads it before a step) and torch's peaks after one take; it holds the fused loop's copy first, as the teaching's process does from its first probe on (by the code: the probe's no-grad forward takes the fused loop, `WesnothModel._distance_layers`, which reads the copy) |
| `new` | new | the same |

So the check holds the card for 7 takes, at most about 10 minutes, plus
the loading of each process. Every call on the card is a call the
teaching makes, less the casts, plus the gradient's copy to the host, as
`same_group_again.py` makes it. The copy is made with one cast a weight,
the largest 4,096 x 1,024, far below 2 s.

### Running it

With the teaching stopped between steps (a STOP file in its folder, its
tool gone), and no program of the user's on the card, in a terminal (not
PowerShell's bash):

    set HIP_VISIBLE_DEVICES=1
    %USERPROFILE%\venvs\wesnoth_rocm\Scripts\python training\metrics\fp16_weights_20261218\one_group_both_ways.py --run %USERPROFILE%\wesnoth_runs\large_network\teaching --games-run %USERPROFILE%\wesnoth_runs\simple_loop --rounds 609 1027 --out %USERPROFILE%\wesnoth_runs\fp16_weights_20261218

Run it from a checkout of the branch (a worktree), never from the pinned
run's. It writes nothing in the run's folder. Afterwards, remove the STOP
file only if this pause placed it. A STOP file that was there before the
pause (the run stopped for another reason, at its `--until-step` for
one) stays, and the run stays as it was found: starting it again is the
work of the session that owns the run. Remove the worktree. The out
folder can go too, once its `result.json` is recorded.

## The decision rule (written before the check runs)

The program prints `ADOPT`, `OPEN: run the check again` or `DO NOT
ADOPT`, and `result.json` holds `decision` with every reading and every
take.

1. **Exact on the card.** The card does not repeat every gradient by
   itself: `encoder.end_turn_token` differs between two takes of one way
   in about 30 of its 1,024 elements, by at most 32 float32 spacings in
   three takes against a first (`training/metrics/wait_cause_20261216/README.md`,
   `same_group_again.py`). So:
   - the loss and the six sums are the same to the bit in all five
     `paired` takes;
   - every other parameter the old way repeats to the bit is the same to
     the bit between the ways, and within the new way;
   - a parameter the old way does not repeat differs between the ways,
     and within the new way, by no more float32 spacings than within the
     old way;
   - `encoder.end_turn_token` differs between the ways, and within the
     new way, by no more than 32 spacings or than within the old way,
     whichever is more.

   If only `encoder.end_turn_token` is past its bar, the reading is
   open, not a failure: a change in the trunk's arithmetic would show in
   the trunk's own gradients, which the card repeats.
2. **Faster.** The new way's mean seconds over its two timed takes is
   below the old way's over its two by more than the two takes of one
   way differ from each other (the larger of the two differences). The
   takes run new, old, old, new after the warm-up take, so a drift
   through the process cancels. Slower by as much fails; a gap within
   that is open. One group's takes in one process were 99.27 to 99.55 s
   (same_group_again, takes 2 to 4), and the saving expected is about
   2.5% or more, so the rule should resolve it.

ADOPT where both hold. DO NOT ADOPT where 1 fails or the new way is
slower. OPEN otherwise: run the check again once, in a pause of its own.
Open twice, the copy is not moved in at this pin move, and the cause is
read first. If rule 1 fails, find the parameter and the layer that
differ (the `against_the_first_*` entries name them, with the rows), and
the cause.

**Recorded either way**, in departure 13: `own_mb` old and new, and
torch's peaks. Departure 10's levels are set against what the teaching
holds on the card: it keeps its layers together under 3,400 MB of the
other programs, until 3,700, and steps aside at 5,100.

Expected, not measured, in the two ways a step keeps its layers (the
copy and all the casts of one forward are each 151.0M x 2 bytes = 302 MB;
one layer's are about 25 MB):
- **Layers together** (the teaching since step 3,112, and the loop's pass
  always: it passes no `--recompute-layers-from`). The old way holds all
  the casts through each forward (autocast's cache) and through the
  step's backward (the recomputation saves them). The new way makes none
  and saves views of the copy in their place.
  - The teaching: the old way holds the copy too from a process's first
    probe on, so `own_mb` is lower in the new way by up to the casts,
    302 MB. Before that probe, about the same.
  - The loop's pass: it runs no probe, so the old way never held the
    copy. The new way holds it from the first time step to the pass's
    end, in the place the casts held during each step: the peak is the
    same, and between steps the copy stays where the casts were freed.
    This check does not read the loop's pass. Each round's pass records
    torch's peak (`peak_memory_mb`, in `grad.json` and the loop's
    progress); pause A reads it on main's code before this branch, and
    step 7's first rounds read it on the new.
- **Layers in turn** (a process of the teaching that starts while the
  other programs hold 3,400 MB or more, or the fresh one that follows when
  they reach 3,700: `Teaching._layers`). Both ways cast a layer's
  weights again in that layer's own recomputation, one layer at a time.
  The old way holds all the casts through each forward but not through
  the layers' backward. So in a process before its first probe, where a
  layer's backward rather than a forward sets the step's peak, the new
  way holds up to 302 MB more. After that probe the old way holds the
  copy too, and its peak is at least the new way's: over a process's
  life the peak does not rise. This check does not read the layers in
  turn.

The speed in the run's own mode (the wait at each copy only) is read
after the pin move from the run's first 100 steps, as departure 11 read
its own. The share saved there need not be the serialized one: a cast's
launch waits under `AMD_SERIALIZE_KERNEL=3`, and so does the CPU's own
work around each launch.
