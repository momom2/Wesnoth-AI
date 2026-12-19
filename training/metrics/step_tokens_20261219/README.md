# The tokens of each time step of the teaching's steps (2026-12-19)

**What it is for.** A step of the larger network's teaching
(docs/large_network_prereg_20261204.md, step 5) is one group of game-sides,
and its `seconds` move with the group. Adjusted for its decisions and time
steps, 16 to 18% of a step's time is left unexplained, and two windows of
one code still differ by -3.5 ± 2.6% (the run's session, 2026-12-19). The
hypothesis to test is that the trunk's cost goes with the tokens it stages
at each time step: its linears with the tokens, its attention with their
squares. This folder builds the count those regressors need, for any logged
step, on the CPU and without running the network. It holds no regression.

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
- `seconds` includes the wait for positions: teach.log gives it for chunks
  143 to 145 only, 2.0 to 2.7 s a chunk, at the chunk's first step.
- The per time step lists of every step (36 MB) are not kept here: the
  tool writes them again in about an hour.
