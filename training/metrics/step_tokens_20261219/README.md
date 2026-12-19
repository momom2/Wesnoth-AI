# The tokens of each time step of the teaching's steps, and a step's seconds fitted on them (2026-12-19)

**What it is for.** A step of the larger network's teaching
(docs/large_network_prereg_20261204.md, step 5) is one group of game-sides,
and its `seconds` move with the group. Adjusted for its decisions and time
steps, 16 to 18% of a step's time is left unexplained, and two windows of
one code still differ by -3.5 ± 2.6% (the run's session, 2026-12-19). The
hypothesis to test is that the trunk's cost goes with the tokens it stages
at each time step: its linears with the tokens, its attention with their
squares. This folder builds the count those regressors need, for any logged
step, on the CPU and without running the network (`step_tokens.py`), and
fits a step's `seconds` on it (`fit_seconds.py`, "The fit" below).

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
  lag-1 autocorrelation is 0.58). Between adjacent 100-step blocks of that
  one code, whose true difference is nil, the adjusted reading differs by
  2.7% RMS: two standard errors of about 5.4%, against 8.5% for the plain
  ratio over the same pairs. The standard error computed from the
  residuals as if the steps were independent (0.9% for two standard
  errors) is six times too small and must not be used.
- On a steadier stretch (1dc38da7, steps 2,505 to 3,089, 5 pairs) the same
  adjustment gives 1.4% for two standard errors, against 5.4% plain: the
  resolution is the machine's, not the groups'.
- **The apply's own time** (`apply_seconds`, the same Adam step every step)
  follows the drift: with it, 2.3 to 2.8% on 698442d7. It is valid only
  between windows whose apply code is the same: not departure 12's move
  (which changed the apply), but departure 13's (which does not). It was
  tried after the data were seen: a lead, not a verdict.
- **The same-code control** (4,011 to 4,110 against 4,111 to 4,210): plain
  −3.81 ± 2.79%, token-adjusted −0.81% (nominal SE 0.31%; two standard
  errors about 5.4% by the drift).
- **Departure 12** (4,011 to 4,210 on 698442d7 against 4,211 to 4,391 on
  b4717c21, as far as the log went at 06:11, 181 of its 200 steps): plain
  +3.83 ± 2.59%, token-adjusted +0.30% (nominal SE 0.21%). The plain
  ratio's +3.8% is the groups; adjusted, no change of a step's seconds is
  resolved (two standard errors about 5.4% by the drift).
- **A row field** (Σ tokens and Σ of each side's tokens² a step in
  `log.jsonl`) is worth adding at a pin move of its own: two integers known
  on the host, and the adjustment then needs no CPU replay. It removes the
  groups' share of a window's error, not the machine's.

## The tool

`step_tokens.py` rebuilds, for each logged step (its `chunk` and `group` in
log.jsonl), the group the teaching took, with the teaching's own classes and
loader, and counts every time step's packed tokens:

    start "" /b /low /wait <repo>\.venv\Scripts\python.exe -u training/metrics/step_tokens_20261219/step_tokens.py ^
        --teaching C:/Users/momom2/wesnoth_runs/large_network/teaching --out <steps.jsonl> ^
        [--steps 4001-4295] [--chunks 50-63] [--workers 3] [--watch <the teaching's folder>] [--no-lists]

(through a `.cmd` file, as the desktop's other low-priority jobs start). The
run's folder, rounds and start checkpoint are read from teach.log's newest
start line unless `--run`, `--rounds` and `--start` are given. A start goes
on after the steps its output already holds.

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
- `agrees` and `logged`: the rebuilt group against log.jsonl's row
  (`game_sides`, `decisions`, `time_steps`, `shadow`);
- `seconds_logged`, `layers_together`: the run's own, copied;
  `count_seconds`: the CPU's time for the step here;
- `sides`: each game-side (record, side, decisions);
- unless `--no-lists`, the per time step lists `tokens`, `staged`, `rows`
  (sides live), `side_squares` and `longest` (one side's most tokens).

A trunk token is a staged token or one of each row's 64 memory slots, its
global token and its end_turn token: `tokens[t] = staged[t] + rows[t] * 66`
at this teaching's memory size.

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

1. **Every counted step agrees with its log.jsonl row** on game-sides,
   decisions, time steps and refused rows, and every chunk with teach.log:
   see "Results".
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
3. **The unit test** `tests/test_step_tokens_20261219.py`: a real
   `Teaching` of the suite's games on the CPU with the packed trunk and a
   network of the larger one's structure, `packed_trunk` wrapped to note
   `x.shape[0]` at every call; the tool, given only the teaching's folder,
   rebuilds every step and counts each time step equal to the noted
   number, with a stand-in of another width. It needs the Rust core, not
   the corpus.

## Results (2026-12-19, 03:20 to 04:31)

Counted on main at 9bb85614's code with the CPU venv (the phase-44 wheel,
the same file as the run's venv holds), at Idle priority, one thread a
process, 3 replay processes.

1. **Gate 1 passes: every logged step agrees.** Steps 1 to 4,337 (all
   log.jsonl held at 04:31), chunks 0 to 148: each step's game-sides,
   decisions, time steps and refused rows equal its log.jsonl row (0 of
   4,337 differ), and each chunk's games, game-sides, groups and sides left
   out equal teach.log's line for it (149 chunks, each named there, 0
   differ). The steps were taken on several commits of the teaching's code,
   so its sample, chunks and dealing did not change over them.
2. **Gate 2 passes on both readings.**
   - *Step 5:* 418 groups, 113,397 time steps, the median time step 1,720
     trunk tokens, 4.99% under 816, the heaviest 3,542 staged tokens (step
     1,599, chunk 54, group 14, time step 509: 4 rows, 3,806 trunk tokens).
     The prereg's figures use both units: its median and its 816 are trunk
     tokens, its "staged tokens" (3,542, and group 27's 2,956 and group
     15's 1,797 beside its 0.37 MB a token) the encoder's stream tokens.
     My first comparison held 3,542 against the trunk count (3,806) and
     failed; the staged count was added after, on the prereg's own word.
   - *Pause A:* its 3 groups rebuilt (the same sizes in game-sides and
     decisions; pause A recorded no more of them),
     with 646, 419 and 226 time steps and heaviest time steps of 2,305,
     2,168 and 2,002 trunk tokens, each equal to what its pass noted on the
     card.
3. **Gate 3 passes:** the unit test, 3 passed, 2.2 s for the real teaching's
   test.

**Speed.** 3,448 s of wall clock (the tool's own count) for steps 1 to
4,301, 0.80 s a step and about 23 s a chunk of 64 games, the games' replay
included. A single step alone
takes 4 to 5 s: its chunk's 64 records are read for the dealing, and its own
games replayed.

**What the count shows of the steps** (`result/steps.csv`, descriptive; no
fit to `seconds` is made here):
- the trunk tokens a decision (`tokens_sum / decisions`) average 428 over
  the 4,337 steps, with a standard deviation of 68.5 across steps (16%;
  286 to 939); the attention's per-side squares a decision vary by 39%. So
  a step's decisions leave room for its tokens to explain part of its time;
- the heaviest time step of all 4,337 steps holds 4,334 staged tokens
  (4,598 trunk tokens, 4 rows) at step 2,762 (chunk 94, group 4, 2,593
  decisions, 800 time steps), 22% above step 5's 3,542, which the
  registration's memory figures carry as the heaviest step.

**Beside the count.**
- `seconds` includes the wait for positions: teach.log gives it from chunk
  143 on (b4717c21's replay lines), 2.0 to 4.3 s a chunk over chunks 143
  to 147, at the chunk's first step.
- The per time step lists of every step (36 MB) are not kept here: the
  tool writes them again in about an hour.

**The count carried on to step 4,391** (2026-12-19, 04:54 to 06:11), for
the fit's readings of departure 12: steps 4,338 to 4,391, counted by the
same tool at Idle priority with 3 replay processes as the run logged them,
every one agreeing with its row (54 steps, 0 differ), 1 to 5 s a step with
its chunk's replay. `result/steps.csv` holds steps 1 to 4,391.

## The fit

`fit_seconds.py` (numpy only) fits a step's `seconds` on its size and its
tokens and reads the speed of a window with the fit. Its inputs are
`result/steps.csv` (the count) and `result/step_flags.csv`, which it writes
from the run's logs (`flags`): for each step of record, the process of the
tool that took it, the code and wait mode of that process (its leg line in
runner.log, held to the process's command line), its place in the process,
whether a held-out probe ran just before it, whether its group's gradient
overflowed, and its row's `apply_seconds`.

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

**The machine variants** multiply a model's seconds by (1 + a + b x),
where a and b are fitted on the training steps' relative residuals and x
is the step's `apply_seconds` ("apply") or the median of `apply_seconds`
over the step's window ("apply-window"). The apply is the same work every
step: an Adam step over the network's float32 weights on the CPU and their
copy to the card (`tools/pg_teach.py:443-461` at 698442d7), timed outside
`seconds` (`:555-562`). These variants were added after the residuals were
seen to drift (below).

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
  departure 13's same-code windows are blocks. (1) k-fold: each block
  predicted by the fit on the other ten; (2) fitted on one block, tested
  on the next; (3) **adjacent blocks:** each pair of adjacent blocks read
  as two windows, the model fitted on the other nine. Their true difference
  is nil (one code, one run), so the RMS of the ten differences measures
  the reading's real error; twice it is the **empirical two standard
  errors**, set beside the nominal one. Ten pairs (which share blocks)
  give that RMS to about ±25%.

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
| d+T+S1+S2 x apply | 0.9973 | 3.38% | +0.22 | 0.9971 | 3.54% | 0.9969 | 0.82% | 2.76% | 3.42 |
| d+T+S1+S2 x apply-window | 0.9973 | 3.42% | +0.47 | 0.9971 | 3.53% | (a) | 0.89% | 2.28% | 2.32 |
| d+T+staged+Q x apply | 0.9977 | 3.17% | +0.25 | 0.9975 | 3.30% | 0.9975 | 0.73% | 2.79% | 3.84 |
| d+T+staged+Q x apply-window | 0.9976 | 3.22% | +0.52 | 0.9974 | 3.32% | (a) | 0.81% | 2.38% | 2.89 |

(a) One block has one median: no slope is fitted from it.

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

The ten adjacent pairs, second block against first, in % (each model fitted
on the other nine blocks):

| blocks | plain | d+T | d+T+S1+S2 | d+T+S1+S2 x apply-window |
|---|---|---|---|---|
| 3,112-3,210 → 3,211-3,310 | −4.53 | −3.33 | −3.53 | −2.12 |
| 3,211-3,310 → 3,311-3,410 | +4.63 | +1.01 | +1.95 | +1.69 |
| 3,311-3,410 → 3,411-3,510 | −7.58 | −6.04 | −4.07 | +0.70 |
| 3,411-3,510 → 3,511-3,610 | +2.41 | +3.22 | −1.50 | −0.85 |
| 3,511-3,610 → 3,611-3,710 | +1.00 | −0.14 | −0.63 | +0.19 |
| 3,611-3,710 → 3,711-3,810 | +6.76 | +4.12 | +5.48 | +1.61 |
| 3,711-3,810 → 3,811-3,910 | −2.05 | +0.07 | −2.07 | −1.24 |
| 3,811-3,910 → 3,911-4,010 | −3.42 | −2.54 | −1.20 | −0.51 |
| 3,911-4,010 → 4,011-4,110 | −0.08 | −0.69 | +0.26 | +0.04 |
| 4,011-4,110 → 4,111-4,210 | −3.81 | −4.54 | −0.81 | −0.21 |
| RMS | 4.27 | 3.21 | 2.69 | 1.14 |

### What the tokens leave: the machine's drift

The token model's relative residual (d+T+S1+S2 fitted on the main set),
in means of 25 steps, moves in stretches of hours, not from step to step
(`fit_seconds.py drift`, `result/drift.json`): +4.2 and +10.8% over steps
3,112 to 3,161, +0.4 to +3.2% from 3,162 to 3,386, +7.3% over 3,387 to
3,411, −1.0 to −2.0% over 3,412 to 3,536, −2.6 to −3.6% over 3,537 to
3,736, +4.6 and +5.0% over 3,737 to 3,786, then −2.8 to +1.5% to 4,209. No
row field records what slows the machine; the apply's time moves with it
(correlation 0.62 between a step's `apply_seconds` and its relative
residual), which is why the apply variants halve the spread.

- **A process's first steps** read slower than its next ones in four of
  the five long processes (its first 100 steps against its next 100, each
  set fitted on itself: +3.89, +2.17 and +1.12% on 698442d7, +0.77% on
  1dc38da7) and faster in one (b4717c21's, −0.88%, against its next 81
  steps): a mean of +1.41 ± 0.79% over the five (`result/drift.json`). Not
  resolved, but departure 13's window after its move is the first 100
  steps of a new process, and its window before is not.
- **The flags** (a chunk's first step, a process's first, after a probe)
  are a few seconds each and change nothing out of sample.

### The secondary set (1dc38da7, 2,505 to 3,089; `result/fit_1dc38da7.json`)

583 steps fitted, a mean step of 99.1 s, 6 blocks (the first of 85 steps),
5 adjacent pairs.

| model | R² | resid. SD | lag-1 | k-fold RMSE | 2 SE nominal | 2 SE empirical |
|---|---|---|---|---|---|---|
| plain ratio | | | | | 8.08% | 5.44% |
| d+T | 0.917 | 18.9% | −0.00 | 20.3% | 5.79% | 5.87% |
| d+T+S1+S2 | 0.9990 | 2.07% | +0.14 | 2.45% | 0.67% | 1.39% |
| d+T+staged+Q | 0.9995 | 1.45% | +0.31 | 1.58% | 0.37% | 1.30% |
| d+T+S1+S2 x apply | 0.9990 | 2.03% | +0.06 | 2.48% | 0.68% | 1.04% |
| d+T+S1+S2 x apply-window | 0.9990 | 2.02% | +0.11 | 2.41% | 0.67% | 0.45% |

On this stretch the model leaves 1.5 to 2% of a step, and the adjusted
reading of two 100-step windows has two standard errors of 1.3 to 1.4%
(five pairs: a rough figure), within departure 13's 2.5 to 4%. The method
resolves what the machine lets it.

### The readings

The model is fitted on 698442d7's steps 3,112 to 4,010 alone, which hold
neither window, so no step of either window and nothing of b4717c21 enters
the fit (`fit_seconds.py compare`; `result/control.json`,
`result/departure12.json`). The nominal standard errors are given as
computed; the two standard errors to read them by are the empirical ones,
about 5.4% for the token models and 8.5% for the plain ratio (main set).

**The same-code control, 4,011 to 4,110 against 4,111 to 4,210** (both
698442d7):

| estimator | reading | nominal SE |
|---|---|---|
| plain (96.25 ± 2.08 and 92.59 ± 1.80 ms a decision) | −3.81% | 2.79% |
| plain without the overflowed step 4,210 | −4.24% | 2.77% |
| d+T | −4.54% | 2.55% |
| **d+T+S1+S2** | **−0.81%** | 0.31% |
| d+T+staged+Q | −0.85% | 0.22% |
| d+T+S1+S2 x apply / x apply-window | −0.11% / −0.21% | 0.34% / 0.31% |

The plain ratio's −3.8% was the groups: 4,111 to 4,210 held fewer tokens a
decision. Adjusted, the two windows agree.

**Departure 12, 4,011 to 4,210 (698442d7) against 4,211 to 4,391
(b4717c21)**: the window after the move as far as the log went when this
was read (06:11, step 4,391: 181 of its 200 steps). The apply variants do
not apply: departure 12 changed the apply (its median time 0.984 s before,
0.727 s after).

| estimator | reading | nominal SE |
|---|---|---|
| plain (94.43 ± 1.38 and 98.05 ± 1.98 ms a decision) | +3.83% | 2.59% |
| plain without the overflowed step 4,210 | +4.06% | 2.59% |
| d+T | +5.88% | 2.20% |
| **d+T+S1+S2** | **+0.30%** | 0.21% |
| d+T+staged+Q | +0.32% | 0.16% |

The steps after the move held more tokens a decision; adjusted for them, a
step takes the same time on both codes within a fraction of a percent,
which is what departure 12 expects of a step whose computation it did not
change. Read by the drift, the adjusted reading's two standard errors are
about 5.4% for windows of 100 steps (these are of 200 and 181: not
measured, and smaller only by what of the drift averages out inside a
window). Departure 12's own second criterion compares 200-step means "with
the same group sizes"; the adjusted reading is that comparison made for
every step, and it is the run's session's to read at step 4,410 with the
last 19 steps counted.

**The current stretch, 4,211 to 4,310 against 4,311 to 4,391** (both
b4717c21; fitted on 698442d7's 3,112 to 4,210, whose step computes the
same: `result/b4717c21_pair.json`): plain −2.79 ± 3.71%, d+T −2.65 ±
2.90%, d+T+S1+S2 +0.08 ± 0.30%, d+T+staged+Q +0.34 ± 0.24%. The second
window is short (81 steps).

### What it shows, and what it does not

- **Shown:** the tokens of a step's time steps set its seconds almost
  entirely: out of sample, a step is predicted to 4.5% (main set) and 1.6
  to 2.5% (secondary), against 19 to 20% from its decisions and time
  steps. The per-side form of the attention fits best. Departure 13's
  same-code windows differ by −3.8% plain and −0.8% adjusted, departure
  12's windows by +3.8% plain and +0.3% adjusted, b4717c21's two by −2.8%
  plain and +0.1% adjusted.
- **Shown:** what is left is a drift of the machine's speed over hours,
  which no row field but the apply's time follows. On the main set it is
  2.7% RMS between adjacent 100-step windows, so a 100-step reading has
  two standard errors of about 5.4% adjusted (8.5% plain over the same
  pairs; 5.5 to 5.9% for departure 13's own two windows by the nominal
  formula). Departure 13's 2.5 to 4% is not resolved by the tokens alone
  on a stretch like that one; it would be on one like 1dc38da7's.
- **Not shown:** that the apply variants hold on other stretches and
  codes. They were tried after the drift was seen, on 10 and 5 pairs. They
  are valid only where the apply's code is the same in both windows:
  `Teaching._apply` and `tools/pg_adam_step.py` are the same text at
  b4717c21 and 9bb85614 (and `wesnoth_ai/host_copy.py` at all three pins),
  and differ at 698442d7, whose apply departure 12 changed. For departure
  13 the slope would have to be fitted on b4717c21's steps alone (the
  apply's level moved at departure 12).
- **Not shown:** the token counts were held to independent readings only
  at 2026-12-14 (step 5) and 2026-12-18 (pause A) (gate 2); for the other
  steps they assume the same encoding, which the phase-44 wheel and the
  agreement of every step's decisions and time steps support.
- **Not shown:** whether a process's first 100 steps are slower (+1.41 ±
  0.79% over five processes, not resolved); it would bias a reading that
  sets a new process's first steps against an old one's later steps.

### Whether log.jsonl should carry the tokens

Worth adding, at a pin move of its own: two integers a step, Σ_t tokens_t
(or the staged tokens) and Σ over time steps and sides of a side's tokens²,
both known on the host when the pass lays out a time step (the packed
layout is built host-side from the rows' sizes: `trunk_index`,
`wesnoth_ai/model.py:809-829` at 9bb85614). They cost nothing on the card, and they replace a CPU
replay of 0.8 s a step (this tool) with a reading in the row, so a run can
adjust its speed readings as it goes. Σ_t tokens_t² as the hypothesis
states it fits about as well (4.22% against 4.08%), the per-side form a
little better. They remove the groups' share of a window's error, not the
machine's: on a stretch like 698442d7's the window's two standard errors
stay about 5.4%. The row already carries the apply's time, the one reading
found to follow the machine.

### Running it

From the repository's root, through a `.cmd` file that starts the CPU
venv's python with `start /low /wait` beside a run:

    python training/metrics/step_tokens_20261219/fit_seconds.py flags C:/Users/momom2/wesnoth_runs/large_network/teaching training/metrics/step_tokens_20261219/result/step_flags.csv
    python training/metrics/step_tokens_20261219/fit_seconds.py fit training/metrics/step_tokens_20261219/result/steps.csv training/metrics/step_tokens_20261219/result/step_flags.csv training/metrics/step_tokens_20261219/result/fit_698442d7.json
    python training/metrics/step_tokens_20261219/fit_seconds.py fit ... result/fit_1dc38da7.json --code 1dc38da7 --steps 2505-3089
    python training/metrics/step_tokens_20261219/fit_seconds.py compare ... --fit 3112-4010 --windows 4011-4110 4111-4210 --machine none apply apply-window --out result/control.json
    python training/metrics/step_tokens_20261219/fit_seconds.py compare ... --fit 3112-4010 --windows 4011-4210 4211-4391 --out result/departure12.json
    python training/metrics/step_tokens_20261219/fit_seconds.py compare ... --fit 3112-4210 --windows 4211-4310 4311-4391 --out result/b4717c21_pair.json
    python training/metrics/step_tokens_20261219/fit_seconds.py drift ... result/drift.json --sets 698442d7:3112-4210 b4717c21:4211-4391 1dc38da7:2505-3089

A later window (departure 13's) needs its steps counted first
(`step_tokens.py --steps <first>-<last>` into the jsonl, then `checks.py
table`), then `flags` again. `tests/test_fit_seconds_20261219.py` checks
the flags against a made-up teaching's logs and the adjusted reading
against steps of a known slowdown.
