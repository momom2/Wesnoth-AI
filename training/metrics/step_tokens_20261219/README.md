# The tokens of each time step of the teaching's steps, and a step's seconds fitted on them (2026-12-19)

**What it is for.** A step of the larger network's teaching
(docs/large_network_prereg_20261204.md, step 5) is one group of game-sides,
and its `seconds` move with the group. Adjusted for its decisions and time
steps, 16 to 18% of a step's time is left unexplained, and two windows of
one code still differ by -3.5 ± 2.6% (the run's session, 2026-12-19). The
hypothesis to test is that the trunk's cost goes with the tokens it stages
at each time step: its linears with the tokens, its attention with their
squares. This folder builds the count those regressors need, for any logged
step, on the CPU and without running the network (`step_tokens.py`), fits a
step's `seconds` on it (`fit_seconds.py`, "The fit" below), measures how
far the adjusted reading of a window can be trusted (`spread.py`), and
gives the run's session a window's adjusted reading in one command
(`adjusted_reading.py`, "A window's reading, for the run's session").

**The answer, in short** (every number is in "The fit", with its source):
- **The tokens explain a step's time almost entirely.** On the 1,094 steps
  of 698442d7 (3,112 to 4,210, copies only, five overflowed steps out), a
  step's seconds fitted on its decisions and time steps leave 18.5% of a
  step unexplained (residual SD over the mean step); with Σ tokens and
  Σ tokens² added, 4.2% (R² 0.920 to 0.996), and 4.5% out of sample
  (k-fold by 100-step blocks).
- **They do not make a 100-step window's speed reading fine enough for
  departure 13's 2.5 to 4%.** What the tokens leave is not noise from step
  to step but the machine's own speed drifting over hours (the residuals'
  lag-1 autocorrelation is 0.58). Read out of sample from windows of one
  code, whose true difference is nil, the token-adjusted reading's two
  standard errors are:
  - 5.4% for two adjacent 100-step windows placed as departure 13's cited
    windows are (blocks ending at step 4,210), and 4.2 to 6.0% (median
    5.1%) over the 100 placements of the blocks: the 5.4% is one draw;
  - 6.3 to 7.6% for windows two to five blocks apart, and 7.7% for two
    windows that share none of the drift;
  - no better for 200-step windows: 4.2% where placed as above, 2.5 to
    7.0% over placements, 5.3% sharing no drift;
  - for the plain ratio over the same windows, 8.5% (7.8 to 12.8% over
    placements; 9.3% sharing no drift).

  Departure 13's two windows lie either side of a stop and a relaunch,
  with the second window the first 100 steps of a new process. The two
  such pairs of the main set read −2.8% and +0.1% adjusted (−6.8% and
  −0.3% plain), too few for an error of their own. Read such a reading by
  about 5 to 8%, not by the adjacent windows' 5.4%. The standard error
  computed from the residuals as if the steps were independent (0.9% for
  two standard errors) is six times too small and must not be used.
- On a steadier stretch (1dc38da7, steps 2,505 to 3,089, 6 blocks) the
  same adjustment gives 1.4% for adjacent windows (0.4 to 2.1% over
  placements), against 5.4% plain: the resolution is the machine's, not
  the groups'.
- **The apply's own time** (`apply_seconds`, the same Adam step every step)
  follows the drift: with it, 2.8% for adjacent windows (2.2 to 3.5% over
  placements), 3.0 to 3.7% for windows further apart or sharing no drift.
  It was tried after the drift was seen: a lead, not a verdict. The
  card's memory (`others_mb`, `own_mb`) and the hour come nowhere near it
  (out of sample 6.1, 5.5 and 5.0%, against 5.4% with none).
- **The same-code control** (4,011 to 4,110 against 4,111 to 4,210):
  plain −3.81 ± 2.79%, token-adjusted −0.81% (nominal SE 0.31%; two
  standard errors about 5 to 8% by the drift).
- **Departure 12** (4,011 to 4,210 on 698442d7 against 4,211 to 4,410 on
  b4717c21, all 200 steps): plain +4.59 ± 2.79%, token-adjusted +0.36%
  (nominal SE 0.22%). The plain ratio's +4.6% is the groups; adjusted, no
  change of a step's seconds is resolved.
- **The row field was not built.** The task's condition for it, two
  standard errors of about 2.5% or less for the adjusted reading, is not
  met. The CPU count serves the run's readings with no change to the run:
  `adjusted_reading.py`, one command.

## The tool

`step_tokens.py` rebuilds, for each logged step (its `chunk` and `group` in
log.jsonl), the group the teaching took, with the teaching's own classes and
loader, and counts every time step's packed tokens. On the desktop, from
any folder, in one line (Git Bash or cmd; the CPU venv's python, the
worktree of `exp/step-tokens-20261219`):

    "C:/Users/momom2/Desktop/perso/projects/wesnoth_ai/.venv/Scripts/python.exe" C:/Users/momom2/wt/steptok/training/metrics/step_tokens_20261219/step_tokens.py --teaching C:/Users/momom2/wesnoth_runs/large_network/teaching --out <steps.jsonl> --steps 4415-4514 --no-lists --watch C:/Users/momom2/wesnoth_runs/large_network/teaching

Its options are `--steps 4001-4295` (any list of ranges, `1-10,20`;
default all), `--chunks 50-63`, `--workers 3`, `--watch <the teaching's
folder>` and `--no-lists`. Run as a program it lowers itself to Idle
priority, which its replay processes inherit, and holds each process to one
thread: 3 workers are 4 processes in all. With `--watch` it closes its
replay processes and waits while a STOP file stands or no LEG_OPEN, and
goes on once the STOP file is gone and LEG_OPEN stands. The run's folder,
rounds and start checkpoint are read from teach.log's newest start line
unless `--run`, `--rounds` and `--start` are given. A start goes on after
the steps its output already holds. About 0.8 s a step, its chunk's
replay included; a step alone, 4 to 5 s.

One line a step: `step`, `chunk`, `group`, `game_sides`, `decisions`,
`time_steps`, `shadow`, then
- `tokens_sum`, `tokens_sq_sum`, `tokens_max`: over the step's time steps,
  the sum, the sum of squares and the most of the trunk's input rows (the
  first dimension of `x` in `wesnoth_ai/packed_trunk.py`'s `packed_trunk`);
- `staged_sum`, `staged_max`: the same for the encoder's stream tokens
  alone (hexes, units, recruits, sightings);
- `side_sq_sum`: the sum over time steps and live sides of a side's tokens
  squared. The trunk's attention is per side (varlen: each row attends
  within its own segment, `cu_seqlens`), so this, and not `tokens_sq_sum`,
  is the attention's own work;
- `rows_longest_sq_sum`: the sum over time steps of the sides live times
  the longest side's tokens squared, the work of an attention that ran
  every side to the longest's length. The HIP kernels' grid is
  (ceil(max_len / block), heads, rows) (`wesnoth_ai/hip_kernels.py:478`,
  `wesnoth_ai/hip_distance.py:132`); whether its blocks past a short
  side's end cost anything is not read here, so both forms are given;
- `agrees` and `logged`: the rebuilt group's counts against log.jsonl's row
  (`game_sides`, `decisions`, `time_steps`, `shadow`; see gate 1 for what
  this does and does not check);
- `seconds_logged`, `layers_together`: the run's own, copied;
  `count_seconds`: the CPU's time for the step here;
- `sides`: each game-side (record, side, decisions);
- unless `--no-lists`, the per time step lists `tokens`, `staged`, `rows`
  (sides live), `side_squares` and `longest` (one side's most tokens).

A trunk token is a staged token or one of each row's 64 memory slots, its
global token and its end_turn token: `tokens[t] = staged[t] + rows[t] * 66`
at this teaching's memory size.

**The counts are one forward's.** On the card the teaching runs each time
step's trunk more than once. A step is recomputed in its backward
(`GamePass.recompute`, on for a CUDA device: `tools/pg_game_pass.py:274`
and `:345-349` at 9bb85614), so its trunk runs twice with the layers kept
together. With the layers in turn each layer is recomputed once more
(`wesnoth_ai/packed_trunk.py:653`). A group whose gradient overflowed is
run whole again inside the same `seconds` (`tools/pg_game_pass.py:372-385`).
The fit below takes only steps that kept their layers together and leaves
the overflowed ones out, so the factor is the same for all its steps. A fit
over earlier steps would mix factors: log.jsonl records the choice from
step 1,813 on (none before), and 36 steps (1,964 to 1,999) ran in turn.

### How a group is rebuilt

Line numbers are of main at 9bb85614 (the code departure 13 moves the run
to); the logic they cite is the same at every commit the teaching has run
on, which the count's agreement with its logged steps reads (gate 1).

- **The games.** `round_games` over the rounds 609 to 1027 of the simple
  loop's run; the names sorted, shuffled by the configuration's seed, the
  first 8 held out for the probe (`tools/pg_teach.py:310-312`). The tool
  holds the result to config.json's `games` (53,632) and `games_digest`.
- **The chunk.** Chunk c is the taught games c x 64 to (c + 1) x 64
  (`pg_teach.py:581-582`).
- **The groups.** A `TeachPass` over the chunk's games, built as
  `Teaching._pass` builds it (`pg_teach.py:434-443`: streams 4, group
  decisions 2,600, slots 64; order seed `"<seed>:<chunk>"`,
  `pg_teach.py:583`). The class itself picks each round's own game-sides
  (`TeachPass._sides`), deals them longest first (`deal_groups`,
  `tools/pg_game_pass.py:177-193`) and shuffles the groups
  (`pg_teach.py:237`). The logged `group` indexes that list
  (`pg_teach.py:612`). Each chunk's games, game-sides, groups and sides
  left out are held to teach.log's line for it (`pg_teach.py:584-585`).
- **The positions.** The pass's own `PositionLoader` replays the games
  through the Rust core (`tools/pg_positions.py`, `positions_of`), with the
  records' fingerprints checked as the teaching checks them.
- **A time step.** The live rows as `GamePass._forward_group` takes them
  (`pg_game_pass.py:337-340`), staged by the encoder's `stage_raws` (as
  `GamePass._step` stages, `pg_game_pass.py:295`) and laid out by the
  model's `trunk_index` at the pass's memory size (`Step(k=config.slots)`,
  `pg_game_pass.py:339`): the layout `_forward_embedded_packed` builds
  (`build_packed_layout`, `wesnoth_ai/model.py:820` and `:845`). Its
  length is the trunk's input rows.
- **Retaken steps.** log.jsonl holds one row a step: a step taken again
  after a restart has its earlier row in log.retaken.jsonl (none stands
  today), and both rows name the same chunk and group.

The network is a stand-in: the start checkpoint's vocabularies and
structure (unit rows 3, the weapon pointer, the distance term, 64 memory
slots, the parity observation) at the suite's tiny width, or at the
checkpoint's own with `--width checkpoint`. Staging and the layout read no
weight and no width; the unit test counts with a stand-in of another width
than the network it holds the count against.

`checks.py` holds the count against the independent readings and writes
the per-step table (its docstring has the commands; it names its folders
itself).

## The gates

1. **Every counted step agrees with its log.jsonl row**, and every chunk
   with teach.log: see "Results". The row check compares counts only
   (game-sides, decisions, time steps, refused rows), since log.jsonl
   names no group's members, and refused rows are 0 in every step, so that
   field never discriminates. Which game-sides make up a group, and the
   tokens of each time step, are tied down by the dealing code the tool
   shares with the teaching and by the outside readings of gate 2 and the
   test of gate 3.
2. **Independent readings.**
   - *Step 5's count of chunks 50 to 63 (2026-12-14).* 418 groups and
     113,397 time steps; the median time step 1,720 trunk tokens; 5% under
     816; the heaviest 3,542 staged tokens. Its "staged tokens" are the
     encoder's stream tokens and its "trunk tokens" the trunk's input
     (the heaviest time step holds 4 rows: 3,542 + 4 x 66 = 3,806 trunk
     tokens). `result/step5.json`.
   - *Pause A's pass (2026-12-18).* Its 6 games rebuilt into its 3 groups
     (its network's game-sides, dealt as `tools/pg_game_pass.py` deals,
     matched by size since a `TeachPass` shuffles their order), the
     heaviest time step of each held to what `pass_tokens.py` noted on the
     card (2,305, 2,168, 2,002) and the time steps to its grad.json (646,
     419, 226). `result/pause_a.json`.
   - *The review's own gate (2026-12-19).* A reviewer rebuilt 11 steps
     picked with fixed seeds before any token count was read (676, 1,599,
     2,673, 2,762, 2,976, 3,069, 3,182, 3,299, 3,654, 4,372, 4,392) with
     their own sampling and chunk slicing, ran the real
     `GamePass._forward_group` on the CPU with a stand-in network, and
     noted `x.shape[0]` at each call of `packed_trunk`: for the 10 the
     count then covered (4,016 time steps), equal to the count's list at
     every time step, and so were the staged counts, the side squares,
     rows, longest sides and the groups' members. Step 4,392, which the
     count reached after, equals the review's forward in its decisions,
     time steps, Σ tokens, most tokens, most staged tokens and Σ side
     squares.
3. **The unit test** `tests/test_step_tokens_20261219.py`: a real
   `Teaching` of the suite's games on the CPU with the packed trunk and a
   network of the larger one's structure, `packed_trunk` wrapped to note
   `x.shape[0]` at every call; the tool, given only the teaching's folder,
   rebuilds every step and counts each time step equal to the noted
   number, with a stand-in of another width. It needs the Rust core, not
   the corpus.

## Results (2026-12-19, 03:20 to 04:31, carried on to 06:46)

Counted on main at 9bb85614's code with the CPU venv (the phase-44 wheel,
the same file as the run's venv holds), at Idle priority, one thread a
process, 3 replay processes.

1. **Gate 1 passes: every logged step agrees.** Steps 1 to 4,414 (4,337 at
   04:31, then 4,338 to 4,391 as the run logged them from 04:54 to 06:11,
   4,392 to 4,413 at 06:45, and 4,414, the last before departure 13's
   stop, at 07:10): each step's game-sides, decisions, time
   steps and refused rows equal its log.jsonl row (0 of 4,414 differ), and
   each chunk's games, game-sides, groups and sides left out equal
   teach.log's line for it (chunks 0 to 150, each named there, 0 differ).
   The steps were taken on several commits of the teaching's code, so its
   sample, chunks and dealing did not change over them.
2. **Gate 2 passes on all three readings.**
   - *Step 5:* 418 groups, 113,397 time steps, the median time step 1,720
     trunk tokens, 4.99% under 816, the heaviest 3,542 staged tokens (step
     1,599, chunk 54, group 14, time step 509: 4 rows, 3,806 trunk tokens).
     The prereg's figures use both units: its median and its 816 are trunk
     tokens, its "staged tokens" (3,542, and group 27's 2,956 and group
     15's 1,797 beside its 0.37 MB a token) the encoder's stream tokens.
     My first comparison held 3,542 against the trunk count (3,806) and
     failed; the staged count was added after, on the prereg's own word.
     The review found chunk 57's groups 15, 23 and 27 at 1,797, 3,073 and
     2,956 staged tokens and group 27 at 2,477 decisions and 690 time
     steps, the registration's figures of 2026-12-14, which supports that
     reading of its units.
   - *Pause A:* its 3 groups rebuilt (the same sizes in game-sides and
     decisions; pause A recorded no more of them),
     with 646, 419 and 226 time steps and heaviest time steps of 2,305,
     2,168 and 2,002 trunk tokens, each equal to what its pass noted on the
     card.
   - *The review's gate:* above.
3. **Gate 3 passes:** the unit test, 3 passed, 2.2 s for the real teaching's
   test.

**Speed.** 3,448 s of wall clock (the tool's own count) for steps 1 to
4,301, 0.80 s a step and about 23 s a chunk of 64 games, the games' replay
included. A single step alone takes 4 to 5 s: its chunk's 64 records are
read for the dealing, and its own games replayed.

**What the count shows of the steps** (`result/steps.csv`, descriptive):
- the trunk tokens a decision (`tokens_sum / decisions`) average 428 over
  the steps, with a standard deviation of 68.5 across steps (16%; 286 to
  939); the attention's per-side squares a decision vary by 39%. So a
  step's decisions leave room for its tokens to explain part of its time;
- the heaviest time step of all steps holds 4,334 staged tokens (4,598
  trunk tokens, 4 rows) at step 2,762 (chunk 94, group 4, 2,593 decisions,
  800 time steps; its layers kept together), 22% above step 5's 3,542,
  which the registration's memory figures carry as the heaviest step.

**Beside the count.**
- `seconds` includes the wait for positions: teach.log gives it from chunk
  143 on (b4717c21's replay lines), 2.0 to 4.3 s a chunk over chunks 143
  to 147, at the chunk's first step.
- The per time step lists of every step (36 MB) are not kept here: the
  tool writes them again in about an hour.
- `result/steps_8001_8470.csv` is the same count for steps 8,001 to 8,470,
  made on 2026-12-25 for item 19 of the registration. Its last two columns
  are the time steps of 2,750 tokens or more, and their tokens.

## The fit

`fit_seconds.py` (numpy only) fits a step's `seconds` on its size and its
tokens and reads the speed of a window with the fit. Its inputs are
`result/steps.csv` (the count) and `result/step_flags.csv`, which it writes
from the run's logs (`flags`): for each step of record, the process of the
tool that took it, the code and wait mode of that process (its leg line in
runner.log, held to the process's command line), its place in the process,
whether a held-out probe ran just before it, whether its group's gradient
overflowed, and its row's `apply_seconds`, `others_mb`, `own_mb` and hour.

### The steps

- **One code, copies only.** The main set is 698442d7's steps 3,112 to
  4,210 (departure 12's pin). runner.log names each of their processes
  "copies waited for" (launches of 2026-12-17 14:54:44, 2026-12-18 00:06:41
  and 18:46:27); steps 3,090 to 3,111 ran serialized on 1dc38da7 after the
  `LAUNCH_WAIT` of 2026-12-17 12:24:40, so 3,112 is the first step of the
  copies-only mode on that pin. The runner runs serialized while
  `LAUNCH_WAIT` stands, so a process named "copies waited for" ran with
  none (departure 13's rule for its speed reading). All 1,099 steps kept
  their layers together and agree with their rows.
- **Overflowed steps.** A group whose gradient is not finite under the loss
  scale is run again inside the same `seconds`
  (`tools/pg_game_pass.py:380-398` and `:434-436` at 698442d7). Five such
  steps (3,317, 3,388, 3,798, 3,960, 4,210; the step line after teach.log's
  "overflowed" line) took 1.95 to 2.31 times the headline model's seconds
  for one run of their group (`overflow_seconds_over_one_run` in
  `result/fit_698442d7.json`; 1.98 and 2.04 on the secondary set). They are
  left out of every fit, and a window's expected seconds count them twice.
  The plain ratio cannot, which alone moves it: see the table.
- **A probe** runs before the step after it (`tools/pg_teach.py:537` at
  698442d7), outside `seconds` (`:545`); **the wait for positions** falls in
  a chunk's first step. Both are flags of the flags model.
- **The secondary set**, a check of the method on another stretch: 1dc38da7's
  copies-only steps 2,505 to 3,089 (three processes, all "copies waited
  for"; overflowed: 2,705 and 2,906), 585 steps. It ran on another pin and
  before the driver update the registration records on 2026-12-17, so it
  does not pool with the main set.

### The models

Least squares of a step's `seconds` on, with an intercept except the first:

| name | columns |
|---|---|
| ratio | decisions (departure 11's model: seconds = R x decisions) |
| d+T | decisions, time steps (the run's session's adjustment) |
| d+T+S1+S2 | + Σ_t tokens_t, Σ_t tokens_t² (the hypothesis as stated; the headline) |
| d+T+staged+Q | + Σ staged tokens, Σ over time steps and live sides of a side's tokens² (the trunk's attention is per side) |
| d+T+staged+Q+L | + Σ_t sides x the longest side's tokens² (the HIP grid's padded form) |
| d+T+staged+Q+flags | + the first step of a chunk, of a process, after a probe |

Since `tokens_t = staged_t + 66 x rows_t` and Σ_t rows_t is the decisions
(checked on all 1,099 steps), d+T+S1+S2 is d+T+staged+S2. The models and
the exclusions were fixed before any out-of-sample reading, but their
in-sample fits on the main set were looked at first.

### The machine variants

They multiply a model's seconds by (1 + a + b x), where a and b are fitted
on the training steps' relative residuals and x is a row field of the step:
- **"apply"**, its `apply_seconds`. The apply is the same work every step:
  an Adam step over the network's float32 weights on the CPU and their
  copy to the card (`tools/pg_teach.py:443-461` at 698442d7), timed outside
  `seconds` (`:555-562`). Added after the residuals were seen to drift
  (below). Valid between two windows only where the apply's code is the
  same in both.
- **"others_mb", "own_mb", "hour"**: the card's memory the other programs
  held, the memory the tool's process held, and the row's hour of the day,
  tried after the review asked whether any row field but the apply's time
  follows the drift.
- **Dropped: "apply-window"**, the median of `apply_seconds` over the
  step's 100-step window. Its slope is fitted on the nine or ten block
  medians a fit holds, and it is unstable: d+T x apply-window read 43.7%
  for two standard errors, one adjacent pair at −67.4%, RMS z 25.4 (the
  fit of a1ff5022, `result/fit_698442d7.json` there), though d+T+S1+S2 x
  apply-window had read 2.28%. It is out of the code.

### The estimators

- **The window's speed:** A = Σ s_i / Σ ŝ_i over the window's steps, ŝ_i the
  fit's seconds (twice for an overflowed step). With ŝ_i the decisions it
  is departure 11's R, seconds a decision. Its standard error as departure
  11 computes it: sqrt(Σ (s_i − A ŝ_i)² / (n(n − 1))) / mean(ŝ), which takes
  the steps as independent.
- **Two windows:** (A_2 / A_1 − 1) in %, the standard error from the two
  relative errors in quadrature.
- **Out of sample:** blocks of 100 steps counted back from 4,210
  ([3,112, 3,210] of 99, then [3,211, 3,310] ... [4,111, 4,210]), so that
  the two same-code windows departure 13 cites are blocks. (1) k-fold:
  each block predicted by the fit on the other ten; (2) fitted on one
  block, tested on the next; (3) **adjacent blocks:** each pair of adjacent
  blocks read as two windows, the model fitted on the other nine. Their
  true difference is nil (one code, one run), so the RMS of the ten
  differences measures the reading's real error; twice it is the
  **empirical two standard errors**, set beside the nominal one. Ten pairs
  (which share blocks) give that RMS to about ±25%, and it holds for
  adjacent windows at that one placement: `spread.py` reads the rest
  ("How far the adjacent blocks' figure holds").

### Results on the main set (698442d7, 3,112 to 4,210; `result/fit_698442d7.json`)

1,094 steps fitted, a mean step of 99.0 s. Residual SD in % of the mean
step; "next": fitted on a block, tested on the next (mean of 10).

| model | R² | resid. SD | lag-1 | k-fold R² | k-fold RMSE | next R² | 2 SE nominal | 2 SE empirical | RMS z |
|---|---|---|---|---|---|---|---|---|---|
| plain ratio (not fitted) | | | | | | | 7.56% | 8.54% | 1.33 |
| ratio (overflow counted twice) | 0.850 | 25.3% | +0.02 | 0.849 | 25.4% | 0.851 | 7.49% | 7.59% | 1.23 |
| d+T | 0.920 | 18.5% | +0.05 | 0.917 | 18.8% | 0.876 | 5.18% | 6.43% | 1.33 |
| **d+T+S1+S2** | **0.9958** | **4.22%** | +0.58 | 0.9954 | 4.46% | 0.9957 | 0.88% | **5.37%** | 5.62 |
| d+T+staged+Q | 0.9961 | 4.08% | +0.62 | 0.9957 | 4.30% | 0.9966 | 0.80% | 5.35% | 6.41 |
| d+T+staged+Q+L | 0.9961 | 4.08% | +0.62 | 0.9956 | 4.33% | 0.9965 | 0.81% | 5.38% | 6.45 |
| d+T+staged+Q+flags | 0.9962 | 4.06% | +0.63 | 0.9957 | 4.29% | 0.9967 | 0.80% | 5.32% | 6.44 |
| d+T x apply | 0.917 | 18.9% | +0.04 | 0.901 | 20.5% | 0.838 | 5.58% | 7.13% | 1.35 |
| d+T+S1+S2 x apply | 0.9973 | 3.38% | +0.22 | 0.9971 | 3.54% | 0.9969 | 0.82% | 2.76% | 3.42 |
| d+T+staged+Q x apply | 0.9977 | 3.17% | +0.25 | 0.9975 | 3.30% | 0.9975 | 0.73% | 2.79% | 3.84 |
| d+T+S1+S2 x others_mb | 0.9960 | 4.14% | +0.55 | 0.9944 | 4.90% | (b) | 1.06% | 6.06% | 5.11 |
| d+T+S1+S2 x own_mb | 0.9958 | 4.23% | +0.56 | 0.9951 | 4.58% | 0.9954 | 0.92% | 5.53% | 5.41 |
| d+T+S1+S2 x hour | 0.9960 | 4.15% | +0.57 | 0.9954 | 4.44% | 0.9901 | 0.90% | 4.96% | 5.26 |

(b) −119: a slope on `others_mb` fitted on one block's steps does not
carry to the next.

- **The coefficients** (d+T+S1+S2): 1.43 s + (−0.026 s) a decision +
  0.075 s a time step + 0.222 ms a trunk token + 2.6e-9 s a token². For
  d+T+staged+Q: 0.35 s + 8.5 ms a decision + 65 ms a time step + 0.145 ms a
  staged token + 6.8e-8 s a side token². The flags add 2.2 s at a chunk's
  first step (the wait for positions), 2.4 s at a process's first, 1.4 s
  after a probe, and nothing out of sample.
- **The per-side attention (Q) fits a little better than Σ tokens²**, and
  the padded grid (L) adds nothing.
- **The nominal standard error is wrong once the tokens are in.** The
  residuals are no longer independent (lag-1 autocorrelation 0.58 to
  0.63, against 0.02 to 0.05 for the size-only models, whose error is the
  groups'), and the adjacent blocks differ by 5.6 to 6.5 of their nominal
  standard errors (RMS). The empirical figure is the one to use.
- **Of the row fields, only the apply's time helps out of sample.** In
  sample, the relative residual of d+T+S1+S2 correlates with
  `apply_seconds` at +0.62, `others_mb` at −0.26, the hour at +0.20 and
  `own_mb` at −0.12 (`result/drift.json`). Out of sample `others_mb` and
  `own_mb` make the reading worse (6.06 and 5.53% against 5.37%); the
  hour's 4.96% is within the ten pairs' ±25% of 5.37%, and an hour of the
  day as a straight line has no mechanism behind it.

The ten adjacent pairs, second block against first, in % (each model fitted
on the other nine blocks):

| blocks | plain | d+T | d+T+S1+S2 | d+T+S1+S2 x apply |
|---|---|---|---|---|
| 3,112-3,210 → 3,211-3,310 | −4.53 | −3.33 | −3.53 | −1.36 |
| 3,211-3,310 → 3,311-3,410 | +4.63 | +1.01 | +1.95 | +0.88 |
| 3,311-3,410 → 3,411-3,510 | −7.58 | −6.04 | −4.07 | −1.42 |
| 3,411-3,510 → 3,511-3,610 | +2.41 | +3.22 | −1.50 | −1.26 |
| 3,511-3,610 → 3,611-3,710 | +1.00 | −0.14 | −0.63 | −0.32 |
| 3,611-3,710 → 3,711-3,810 | +6.76 | +4.12 | +5.48 | +3.16 |
| 3,711-3,810 → 3,811-3,910 | −2.05 | +0.07 | −2.07 | −1.47 |
| 3,811-3,910 → 3,911-4,010 | −3.42 | −2.54 | −1.20 | −0.73 |
| 3,911-4,010 → 4,011-4,110 | −0.08 | −0.69 | +0.26 | −0.11 |
| 4,011-4,110 → 4,111-4,210 | −3.81 | −4.54 | −0.81 | −0.11 |
| RMS | 4.27 | 3.21 | 2.69 | 1.38 |

### How far the adjacent blocks' figure holds (`spread.py`; `result/spread_698442d7.json`)

The 5.37% is one placement of the blocks and adjacent windows only.
`spread.py` reads the same out-of-sample difference for every placement of
the blocks (the last block ending at each of steps 4,111 to 4,210), for
blocks further apart (each pair L blocks apart, the model fitted on the set
without the pair), for windows that share no drift (each block's ratio
with the model fitted on the set without it; the spread of those ratios
across blocks, times 2√2), and for the 100 steps before each start of a
process inside the set against the 100 from it. Two standard errors of a
difference, in %, on the main set:

| reading | adjacent, at 4,210 | adjacent, over placements (min to max, median) | L = 2 | L = 3 | L = 4 | L = 5 | no shared drift |
|---|---|---|---|---|---|---|---|
| plain | 8.54 | 7.80 to 12.83, 9.39 | 9.19 | 12.29 | 10.36 | 8.10 | 9.30 |
| d+T | 6.43 | 4.81 to 8.51, 6.41 | 7.71 | 10.28 | 9.06 | 6.90 | 9.05 |
| **d+T+S1+S2** | **5.37** | **4.18 to 6.04, 5.08** | 6.28 | 7.62 | 7.27 | 7.05 | **7.74** |
| d+T+staged+Q | 5.35 | 3.98 to 5.88, 5.06 | 6.27 | 7.52 | 7.26 | 7.10 | 7.75 |
| d+T+S1+S2 x apply | 2.76 | 2.22 to 3.47, 2.55 | 3.48 | 3.51 | 3.23 | 2.99 | 3.61 |

(L = 2 to 5 and "no shared drift" at the placement ending at 4,210; their
means over the 100 placements are in the JSON and within about 0.5 of
these for the token models: 6.52, 7.17, 6.99, 7.18 and 7.65 for
d+T+S1+S2.) The pairs further apart rest on 9 down to 6 pairs.

**Windows of 200 steps** (`result/spread_698442d7_w200.json`, 5 blocks)
are no better: d+T+S1+S2 reads 4.20% for adjacent windows where placed at
4,210, 2.53 to 7.03% over placements (median 5.47%), 5.34% sharing no
drift; the plain ratio 8.02% (6.62 to 13.63%), 6.90%. With the apply's
time, 1.96% (1.29 to 4.45%), 2.55%. On four adjacent pairs, rough.

**Across a restart**, departure 13's design (the 100 steps before a stop
against the first 100 of the new process). The main set has two process
starts with 100 steps either side, the first after about an hour between
step lines, the second after about an hour and a half:

| start | windows | plain | d+T | d+T+S1+S2 | d+T+staged+Q | d+T+S1+S2 x apply |
|---|---|---|---|---|---|---|
| 3,398 (2026-12-18 00:06:41) | 3,298-3,397 → 3,398-3,497 | −6.76 | −5.89 | −2.76 | −2.74 | −0.56 |
| 4,001 (2026-12-18 18:46:27) | 3,901-4,000 → 4,001-4,100 | −0.31 | −0.65 | +0.06 | +0.32 | −0.14 |

Two pairs fix no error; they sit inside the adjacent and unrelated figures
above. The secondary set has no start with 100 steps of it either side.

**So**, for departure 13's reading (adjacent windows split by a stop, the
second the first 100 steps of a new process), the token-adjusted
difference has two standard errors of about 5 to 8%, and the plain ratio
about 8.5 to 12%. Neither resolves 2.5 to 4%.

### What the tokens leave: the machine's drift

The token model's relative residual (d+T+S1+S2 fitted on the main set),
in means of 25 steps, moves in stretches of hours, not from step to step
(`fit_seconds.py drift`, `result/drift.json`): +4.2 and +10.8% over steps
3,112 to 3,161, +0.4 to +3.2% from 3,162 to 3,386, +7.3% over 3,387 to
3,411, −1.0 to −2.0% over 3,412 to 3,536, −2.6 to −3.6% over 3,537 to
3,736, +4.6 and +5.0% over 3,737 to 3,786, then −2.8 to +1.5% to 4,209.
The apply's time moves with it (correlation 0.62 between a step's
`apply_seconds` and its relative residual; 0.31 on b4717c21's 200 steps,
0.20 on 1dc38da7's), which is why the apply variant halves the spread; the
other row fields do not (above).

- **A process's first steps** read slower than its next ones in four of
  the five long processes (its first 100 steps against its next 100, each
  set fitted on itself: +3.89, +2.17 and +1.12% on 698442d7, +0.77% on
  1dc38da7) and faster in one (b4717c21's, −0.77%): a mean of +1.44 ±
  0.77% over the five (`result/drift.json`). Not resolved, but departure
  13's window after its move is the first 100 steps of a new process and
  its window before is steps 105 to 204 of b4717c21's process, so the
  effect, if real, would read as a slowdown of about 1.4%.
- **The flags** (a chunk's first step, a process's first, after a probe)
  are a few seconds each and change nothing out of sample.

### The secondary set (1dc38da7, 2,505 to 3,089; `result/fit_1dc38da7.json`, `result/spread_1dc38da7.json`)

583 steps fitted, a mean step of 99.1 s, 6 blocks (the first of 85 steps),
5 adjacent pairs.

| model | R² | resid. SD | lag-1 | k-fold RMSE | 2 SE nominal | 2 SE empirical | over placements | no shared drift |
|---|---|---|---|---|---|---|---|---|
| plain ratio | | | | | 8.08% | 5.44% | 1.43 to 7.82% | 4.47% |
| d+T | 0.917 | 18.9% | −0.00 | 20.3% | 5.79% | 5.87% | 1.54 to 6.07% | 6.20% |
| d+T+S1+S2 | 0.9990 | 2.07% | +0.14 | 2.45% | 0.67% | 1.39% | 0.39 to 2.14% | 1.91% |
| d+T+staged+Q | 0.9995 | 1.45% | +0.31 | 1.58% | 0.37% | 1.30% | 0.37 to 1.72% | 2.18% |
| d+T+S1+S2 x apply | 0.9990 | 2.03% | +0.06 | 2.48% | 0.68% | 1.04% | 0.23 to 1.85% | 1.52% |

On this stretch the model leaves 1.5 to 2% of a step, and the adjusted
reading of two 100-step windows has two standard errors of 1.3 to 2.2%
(five pairs and six blocks: rough), within departure 13's 2.5 to 4%. The
method resolves what the machine lets it.

### The readings

The model is fitted on 698442d7's steps 3,112 to 4,010 alone, which hold
neither window, so no step of either window and nothing of b4717c21 enters
the fit (`fit_seconds.py compare`; `result/control.json`,
`result/departure12.json`). The nominal standard errors are given as
computed; the two standard errors to read them by are the empirical ones
above: about 5 to 8% for the token models and 8.5 to 12% for the plain
ratio (main set, 100-step windows).

**The same-code control, 4,011 to 4,110 against 4,111 to 4,210** (both
698442d7; steps 11 to 110 and 111 to 210 of the process launched at
2026-12-18 18:46:27, so the contrast holds the process-age effect above,
+1.12% for this process by its own fit):

| estimator | reading | nominal SE |
|---|---|---|
| plain (96.25 ± 2.08 and 92.59 ± 1.80 ms a decision) | −3.81% | 2.79% |
| plain without the overflowed step 4,210 | −4.24% | 2.77% |
| d+T | −4.54% | 2.55% |
| **d+T+S1+S2** | **−0.81%** | 0.31% |
| d+T+staged+Q | −0.85% | 0.22% |
| d+T+S1+S2 x apply | −0.11% | 0.34% |

The plain ratio's −3.8% was the groups: 4,111 to 4,210 held fewer tokens a
decision. Adjusted, the two windows agree.

**Departure 12, 4,011 to 4,210 (698442d7) against 4,211 to 4,410
(b4717c21)**, all 200 steps of each (the window before is steps 11 to 210
of its process, the window after steps 1 to 200 of its own). The apply
variant does not apply: departure 12 changed the apply (its median time
0.984 s before, 0.725 s after).

| estimator | reading | nominal SE |
|---|---|---|
| plain (94.43 ± 1.38 and 98.76 ± 2.20 ms a decision) | +4.59% | 2.79% |
| plain without the overflowed step 4,210 | +4.81% | 2.79% |
| d+T | +5.97% | 2.11% |
| **d+T+S1+S2** | **+0.36%** | 0.22% |
| d+T+staged+Q | +0.35% | 0.16% |

The steps after the move held more tokens a decision. Adjusted for them,
the reading is +0.4%, with no change resolved: for windows of 200 steps the
two standard errors are about 4 to 7% by the drift (above). Departure 12's
own second criterion compares 200-step means "with the same group sizes";
the adjusted reading is that comparison made for every step, and it is the
run's session's to read.

**b4717c21's two windows, 4,211 to 4,310 against 4,311 to 4,410**
(fitted on 698442d7's 3,112 to 4,210, whose step computes the same:
`result/b4717c21_pair.json`): plain −1.11 ± 4.41% (99.31 ± 3.28 and
98.21 ± 2.95 ms a decision), d+T −2.04 ± 2.90%,
d+T+S1+S2 +0.13 ± 0.29%, d+T+staged+Q +0.36 ± 0.23%, d+T+S1+S2 x apply
+0.09 ± 0.44% (nominal standard errors).

### What it shows, and what it does not

- **Shown:** the tokens of a step's time steps set its seconds almost
  entirely: out of sample, a step is predicted to 4.5% (main set) and 1.6
  to 2.5% (secondary), against 19 to 20% from its decisions and time
  steps. The per-side form of the attention fits best. The same-code
  windows departure 13 cites differ by −3.8% plain and −0.8% adjusted,
  departure 12's windows by +4.6% plain and +0.4% adjusted, b4717c21's two
  by −1.1% plain and +0.1% adjusted.
- **Shown:** what is left is a drift of the machine's speed over hours,
  which of the row fields only the apply's time follows. On the main set a
  100-step reading's two standard errors are about 5% for adjacent windows
  (4.2 to 6.0% by placement) and 6 to 8% for windows further apart or
  sharing no drift; 200-step windows do no better. The plain ratio's are
  8.5 to 12%, and the nominal formula's 5.5 to 5.9% for departure 13's own
  cited windows. Departure 13's 2.5 to 4% is not resolved by the tokens
  alone on a stretch like that one; it would be on one like 1dc38da7's.
- **Not shown:** that the apply variant holds on other stretches and
  codes. It was tried after the drift was seen, on 10 and 5 pairs. It is
  valid only where the apply's code is the same in both windows:
  `Teaching._apply` and `tools/pg_adam_step.py` are the same text at
  b4717c21 and 9bb85614 (and `wesnoth_ai/host_copy.py` at all three pins),
  and differ at 698442d7, whose apply departure 12 changed. For departure
  13 its slope can only be fitted on 698442d7's steps or on b4717c21's
  before-window and the few steps beside it; one fitted on 698442d7 (apply
  0.98 s) carries to b4717c21's level (0.73 s) only if the drift moves the
  apply's seconds by the same amount at both, which is not read.
- **Not shown:** the token counts were held to independent readings only
  at 2026-12-14 (step 5), 2026-12-18 (pause A) and on the review's 11
  steps (gate 2); for the other steps they assume the same encoding, which
  the phase-44 wheel and the agreement of every step's decisions and time
  steps support.
- **Not shown:** whether a process's first 100 steps are slower (+1.44 ±
  0.77% over five processes, not resolved); it would bias a reading that
  sets a new process's first steps against an old one's later steps, as
  departure 13's does, towards "slower".

### Whether log.jsonl should carry the tokens

Not built. The task set a condition: build the row field only if the
corrected two standard errors of a 100-step window's adjusted difference
came to about 2.5% or less. They are 4.2 to 6.0% for adjacent windows and
6 to 8% for windows further apart, so the condition is not met. The field
would be two integers a step, Σ_t tokens_t and Σ over time steps and sides
of a side's tokens², both known on the host when the pass lays out a time
step (the packed layout is built host-side from the rows' sizes:
`trunk_index`, `wesnoth_ai/model.py:809-829` at 9bb85614). Its use would be
to replace this CPU replay (0.8 s a step) with a reading in the row. It
would remove the groups' share of a window's error, not the machine's. The
replay does the same today without any change to the run (next section).

## A window's reading, for the run's session

`adjusted_reading.py` gives two windows' reading, plain and adjusted, in
one command, from the teaching's folder alone. It writes only in `--work`.
For departure 13 (the last 100 copies-only steps with their layers
together on the old code, against the first 100 on the new; the codes are
runner.log's leg lines' `code`, b4717c21 up to the stop of 06:48:48 after
step 4,414 and 9bb85614 from the relaunch of 07:06:04), from any folder:

    "C:/Users/momom2/Desktop/perso/projects/wesnoth_ai/.venv/Scripts/python.exe" C:/Users/momom2/wt/steptok/training/metrics/step_tokens_20261219/adjusted_reading.py --teaching C:/Users/momom2/wesnoth_runs/large_network/teaching --work <a folder of your own> --codes b4717c21 9bb85614

The window before is then steps 4,315 to 4,414. With fewer than 100 steps
logged on the new code, the window after holds those there are. Or give
`--windows FIRST-LAST FIRST-LAST` for any two spans: the fifth leg's
reading is `--windows 4211-4414 4415-5000`. It takes the flags from the run's
logs, picks the windows, counts the tokens of their steps that this
folder's `result/steps.csv` does not hold (steps 1 to 4,414; about 1 s a
step, a chunk's replay included), and fits the models on 698442d7's
3,112 to 4,210 (`--fit`, `--fit-code`; they hold neither window and
compute the step as b4717c21 does). Each step's seconds and layers are read
again from log.jsonl. It runs at Idle priority on at most 4 processes, and
pauses while a STOP file stands or no LEG_OPEN (`--no-watch`: it does not).
It refuses a window whose count disagrees with its rows. It writes
`reading.json`, `steps.csv`, `step_flags.csv` and its count, `steps.jsonl`,
in `--work`, and prints, for the plain ratio, d+T, d+T+S1+S2 and
d+T+staged+Q (each also x apply, valid here since the apply's code is the
same on both sides of departure 13): the two windows and the second
against the first, with the nominal standard error. Read the adjusted
difference by about 5 to 8% for two standard errors and the plain by about
8.5 to 12% ("How far the adjacent blocks' figure holds"), not by the
nominal figures; the apply variant by 2.8 to 3.7%, as a lead.

### Running the study

From the repository's root. `step_tokens.py` and `adjusted_reading.py`
lower their own priority; beside a run, start the others through a `.cmd`
file with `start /low /wait`:

    python training/metrics/step_tokens_20261219/checks.py table <steps.jsonl> training/metrics/step_tokens_20261219/result/steps.csv
    python training/metrics/step_tokens_20261219/fit_seconds.py flags C:/Users/momom2/wesnoth_runs/large_network/teaching training/metrics/step_tokens_20261219/result/step_flags.csv
    python training/metrics/step_tokens_20261219/fit_seconds.py fit training/metrics/step_tokens_20261219/result/steps.csv training/metrics/step_tokens_20261219/result/step_flags.csv training/metrics/step_tokens_20261219/result/fit_698442d7.json
    python training/metrics/step_tokens_20261219/fit_seconds.py fit ... result/fit_1dc38da7.json --code 1dc38da7 --steps 2505-3089
    python training/metrics/step_tokens_20261219/fit_seconds.py drift ... result/drift.json --sets 698442d7:3112-4210 b4717c21:4211-4410 1dc38da7:2505-3089
    python training/metrics/step_tokens_20261219/fit_seconds.py compare ... --fit 3112-4010 --windows 4011-4110 4111-4210 --machine none apply --out result/control.json
    python training/metrics/step_tokens_20261219/fit_seconds.py compare ... --fit 3112-4010 --windows 4011-4210 4211-4410 --out result/departure12.json
    python training/metrics/step_tokens_20261219/fit_seconds.py compare ... --fit 3112-4210 --windows 4211-4310 4311-4410 --machine none apply --out result/b4717c21_pair.json
    python training/metrics/step_tokens_20261219/spread.py ... result/spread_698442d7.json --code 698442d7 --steps 3112-4210 --end 4210
    python training/metrics/step_tokens_20261219/spread.py ... result/spread_1dc38da7.json --code 1dc38da7 --steps 2505-3089 --end 3089
    python training/metrics/step_tokens_20261219/spread.py ... result/spread_698442d7_w200.json --code 698442d7 --steps 3112-4210 --end 4210 --lags 2 --window 200

`tests/test_fit_seconds_20261219.py` checks the flags against a made-up
teaching's logs, the adjusted reading against steps of a known slowdown,
`spread.py`'s restart pairs and lags, and `adjusted_reading.py`'s choice of
departure 13's windows.

## The review (2026-12-19)

Two reviews read the count and the fit. What each finding changed:

- **The counts are one forward's** (the count's review, a nit): true; the
  card runs each time step's trunk twice with the layers together, three
  times in turn, and an overflowed group whole again. Added under "The
  tool". No number changes: every fitted step kept its layers together and
  the overflowed steps are out of the fits.
- **Gate 1 checks counts, not members** (the count's review, a nit): true;
  refused rows are 0 in every one of the 4,413 rows read at 06:44.
  Gate 1 now says so and names what ties the members down, the review's
  own gate among them.
- **The 5.37% is one draw, for adjacent windows only** (the fit's review,
  moderate): true. Read by `spread.py`: 4.2 to 6.0% over placements, 6.3
  to 7.6% for blocks 2 to 5 apart, 7.7% sharing no drift, no better for
  200-step windows; two restart pairs. The review's own figures (5.37,
  4.62, 4.18 and 5.94% at four placements; 7.74% unrelated) are matched;
  its pairs further apart, each block taken out of sample alone, read
  somewhat higher (5.90 to 8.37%) than the pairs fitted on the set without
  both blocks here (5.37 to 7.62%). The answer above now gives the range
  and 5 to 8% for departure 13's design.
- **"Within a fraction of a percent"** overstated departure 12's adjusted
  reading (moderate): true; reworded as +0.4% with no change resolved, and
  read again on all 200 steps.
- **No row field but the apply was checked** (minor): true; `others_mb`,
  `own_mb` and the hour are now machine variants. Their numbers are as the
  review found (6.06, 5.53 and 4.96% against 5.37%), but the review's
  "none lowers the figure" is not quite right: the hour's 4.96% is lower,
  within the ten pairs' ±25%.
- **The apply-window variant is fragile, and its slope cannot be fitted on
  b4717c21 alone** (minor): true; d+T x apply-window read 43.7% with a
  −67.4% pair, and b4717c21's 200 steps make 2 blocks, under the 3 medians
  it needed. The variant is dropped; the per-step "apply" stays as a lead,
  with its limits for departure 13 stated.
- **The control's windows are a process's steps 11 to 110 against 111 to
  210** (nit): true; said beside the control, and the process-age effect is
  stated for departure 13's windows (the after-window a new process's
  first 100 steps).
