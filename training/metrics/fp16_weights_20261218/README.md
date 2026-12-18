# The trunk's float16 weights from a copy: the card check (2026-12-18)

The audit of 2026-12-18 (plan R8, `fp16-trunk-weights`, the exact part).
The branch is `feature/fp16-trunk-weights`. It reaches the teaching only
at a pin move, as a numbered departure (D13 in the plan), and only if
this check reads as below.

## What changed

The teaching's step runs under the card's float16 autocast, which casts
each linear weight and bias of the trunk from float32 to float16 in every
forward. That is 151.0M weights in each of a time step's two forwards:
the step is recomputed in the backward pass, and autocast keeps a cast
only until its block ends (`tools/pg_game_pass.py`, `_step`). The audit's
verifier put the casts at 9-10 ms of about 368 ms a time step (2.4-2.7%),
from bandwidth. That is an estimate, not a measurement.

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

On the CPU, under its float16 autocast, every parameter's gradient is
autocast's to the bit (`tests/test_fp16_weights.py`):
- over three steps with the weights written in place between them;
- with the forwards in one block or in several;
- recomputed with the layers together or in turn;
- inside an enabled autocast, where the copy is not read;
- and in the teaching itself: six steps, every step's gradient and the
  saved state the same.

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
  its own first probe can be up to 100 steps in.

On the card, the gradient is read here.

## The check

`one_group_both_ways.py` takes the group the teaching takes next from its
saved state. It differentiates that group from the state in the two ways:
- old: torch's autocast alone, which runs main's code (d14dfc12) for the
  trunk to the call;
- new: the copy.

The layers are kept together, as the run keeps them since step 3,112, and
the wait is at each launch (`AMD_SERIALIZE_KERNEL=3`, run_tool's
`serialize=True`). It runs three fresh processes:

| process | takes | what it reads |
|---|---|---|
| `paired` | old (warms the process), new, old, old, new | each take's gradient against the first take of each way, on the host; the loss, the sums and the seconds of each take |
| `old` | old | `own_mb` (Windows' counters, as the teaching reads it before a step) and torch's peaks after one take; it holds the fused loop's copy first, as the teaching's process does from its first probe on (by the code: the probe's no-grad forward takes the fused loop, `WesnothModel._distance_layers`, which reads the copy) |
| `new` | new | the same |

Each take is the step's pass over one group: about 180 time steps, about a
minute serialized. So the check holds the card for about 7 takes, 8 to 10
minutes, plus the loading of each process. Every call on the card is a
call the teaching makes, less the casts, plus the gradient's copy to the
host, as `same_group_again.py` makes it. The copy is made with one cast a
weight, the largest 4,096 x 1,024, far below 2 s.

### Running it

With the teaching stopped (a STOP file in its folder, its tool gone), and
no program of the user's on the card, in a terminal (not PowerShell's
bash):

    set HIP_VISIBLE_DEVICES=1
    %USERPROFILE%\venvs\wesnoth_rocm\Scripts\python training\metrics\fp16_weights_20261218\one_group_both_ways.py --run %USERPROFILE%\wesnoth_runs\large_network\teaching --games-run %USERPROFILE%\wesnoth_runs\simple_loop --rounds 609 1027 --out %USERPROFILE%\wesnoth_runs\fp16_weights_20261218

Run it from a checkout of the branch (a worktree), never from the pinned
run's. It writes nothing in the run's folder. Afterwards, remove the
STOP file, start the run again, and remove the worktree. The out folder
can go too, once its `result.json` is recorded.

## The decision rule (written before the check runs)

Adopt the copy at the next pin move only if both hold:

1. **Exact on the card.** The card does not repeat every gradient by
   itself: `encoder.end_turn_token` differs between two takes of one way
   in about 30 of its 1,024 elements, by at most 32 float32 spacings
   (`training/metrics/wait_cause_20261216/README.md`, `same_group_again.py`).
   So what the old way's three takes do not repeat sets the bar:
   - the loss and the six sums are the same to the bit in all five
     `paired` takes;
   - every parameter the old way repeats to the bit is the same to the
     bit between the ways, and within the new way;
   - a parameter the old way does not repeat differs between the ways,
     and within the new way, by no more float32 spacings than within the
     old way.

   If the old way's takes happen to repeat `encoder.end_turn_token` and
   the new way's do not, the reading is open, not a failure: run the check
   again.
2. **Faster.** The new way's mean seconds over its two timed takes is
   below the old way's over its two. The takes run new, old, old, new
   after the warm-up take, so a drift through the process cancels.

The program prints `ADOPT` or `DO NOT ADOPT`, and `result.json` holds
`decision` and every take. If rule 1 fails, the branch does not ship at
the pin move. Then find the parameter and the layer that differ (the
`against_the_first_*` entries name them, with the rows), and the cause.

**Recorded either way**, in departure 13: `own_mb` old and new, and
torch's peaks. Departure 10's levels are set against what the teaching
holds on the card: it keeps its layers together under 3,400 MB of the
other programs, until 3,700, and steps aside at 5,100. Expected, not
measured: `own_mb` lower in the new way by up to the casts of one forward,
151.0M x 2 bytes = 302 MB. The step's peak no longer holds them, and the
copy itself is held either way from a process's first probe on. Before
it, the new way holds the copy where the old way held only the casts, so
about the same.

The speed in the run's own mode (the wait at each copy only) is read
after the pin move from the run's first 100 steps, as departure 11 read
its own. The share saved there need not be the serialized one: a cast's
launch waits under `AMD_SERIALIZE_KERNEL=3`.
