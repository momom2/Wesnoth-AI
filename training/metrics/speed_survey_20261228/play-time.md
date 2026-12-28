# Where the time goes outside the backward pass

Read on 2026-12-28, at main 0.64.0 (dc6aa4e7). For the session that designs the work of the next weeks.
Nothing here was run on the card. Every number is marked: **measured** (read from a log or a record),
**computed** (arithmetic or a simulation on measured inputs) or **estimated** (rests on something not measured, which is named).

Short names for the sources:

- `trial`: `C:/Users/momom2/wesnoth_runs/loop_trial_20261225/loop`, the only round played so far at this size (code 3babd82c).
- `matches`: `C:/Users/momom2/wesnoth_runs/large_network/teaching/matches`.
- `rec X`: `training/metrics/X/README.md` in the repository.
- `prereg`: `docs/large_network_prereg_20261204.md`.
- `s: X`: a script of mine in `scripts/` beside this file (list at the end).

---

## 0. The answer in short

1. **The play and the matches are the card's time, and scheduling cannot save it.** In the trial round the server of the main set was at work
   99% of the time (idle 7.6 s of 1,083 s, measured). The processor used about a tenth of one core. Batches were full (8 of 8) in 76% of the cases and held
   93% of the decisions. Better batching saves 31 to 72 s of the play's 1,385 s (computed).
2. **The pauses between tools are about 60 s a round, 1%** (measured).
3. **So what is left is less work for the card, or a second worker.** Four ways, the largest first:
   - **A turn as one sequence:** between two decisions of a turn about 5 of 397 board rows change, and all 463 are computed again.
     Encoding the board once a turn and only the changed rows after that is 6 to 10 times less arithmetic in the play, the pass, the matches and the
     teaching (computed from every position of the trial round). A round would take about 13 to 22 minutes, not 89. It is another network: it must be
     taught again, and its strength is unknown.
   - **The processor as a second player:** 4 to 13% of a round (part measured, part estimated).
   - **A smaller memory:** 16 slots, not 64, would take 10% off everything (computed).
   - **Games that are decided:** about 13% (computed), but it is a hand-set rule and needs the owner.
4. **Reading progress costs 5% of the loop's time and is where a cheap gain lies.** The training's own games against past selves already read strength
   as sharply as the matches do (measured on the small loop's 1,040 rounds). With them, and with the matches corrected for their seeds and their dice,
   the loop's own test would be met after about 231 rounds, not 313 (computed; the registration counts 304 for the plan). Or the matches can be four times
   rarer and the test still comes a little sooner than planned.
5. **"The same to the bit" does not exist in the play today.** The same network played the same 192 seeds twice in October: 3% of the games came out the same,
   and one decision in 83 differed (measured). What can be asked of a change is the same probabilities up to rounding, and the pass checks that already.

---

## 1. The play of a round

### 1.1 What is played

128 games at temperature 1: 102 where the network plays itself, then 26 against one past self
(`scripts/simple_loop_local.py:146-147`, the owner's numbers of 2026-11-17). 8 processes of 8 games each, 64 games in flight, one server for each
distinct network, at most 8 positions a batch (`FORWARD_CAP`, `chain_20261207.py:124`), float16.

All measured on the trial round (`s: play_decisions.py, trial_all_tokens.py`):

| | against itself | against a past self | together |
|---|---:|---:|---:|
| games | 102 | 26 | 128 |
| decisions | 52,138 | 11,649 | **63,787** (498 a game) |
| of which the pass learns from | 52,138 | 5,528 | 57,666 |
| tokens | 24,174,328 | 5,394,027 | **29,568,355** (463.5 a decision) |
| batches | 7,915 (mean 6.59) | 1,896 + 2,082 (mean 2.92, 2.94) | 11,893 |
| wall time of the games | 1,083 s | about 275 s | |
| wall time with start and end | 1,094 s | 291 s | **1,385 s** |

- **A position:** 367.6 hexes, 22.2 units, 7.2 recruits, 0.5 sightings, and 66 fixed rows (64 memory slots, the global row, the end-turn row).
  Another agent's count in this folder (`trial128.npz`) gives the same total to the token.
- **A turn of one side:** 13.8 decisions on average (5% have 6 or fewer, 5% have 23 or more, the longest 50). 4,629 side-turns in the round.
- **What is decided:** 62.5% moves, 21.6% attacks, 8.9% recruits, 7.0% ends of turn. In 1.3% of the decisions ending the turn is the only legal action.
  The choice is certain to 0.01 nats in 6% of them.
- **Batch sizes of the main set:** 6,040 full ones; 1,157 of one position; 718 between. The small ones are at the start and in the tail.

### 1.2 What a batch costs

Fitted on the server's own 30-second timeline (`s: fit_batch_time.py, fit_batch_time2.py`):

- 19.2 ms ± 1.0 a batch and 37.9 µs ± 0.35 a token (it misses a 30-second row by 0.6 s), or, a little closer,
  12.9 ms + 34.0 µs a token + 10.8 ns a squared token.
- **A full batch of 8 is about 157 ms (measured),** so 19.7 ms a decision, about 50 decisions a second.
- **The price of a batch is probably lower than fitted.** I tried the fit on another run: the 8 games of 2026-12-27 (`rec played_memories_20261226`:
  3,202 decisions, 1,463 batches, 1,392,140 tokens). It says 81 s where the server measured 66.8. Solved from that run and the trial's full batches, a batch
  costs 7 ms and a token 40.5 µs. So I give each saving that rests on this price as a range.

### 1.3 Who waits for whom

Main set, wall 1,083 s (measured, the server's counters and the workers' own):

| | seconds | share |
|---|---:|---:|
| the card computes (launch and completion 1,047.0, waiting while a batch runs 22.6) | 1,069.6 | 98.8% |
| the card has nothing to do | 7.6 | 0.7% |
| the 1.5 ms window after a first request | 4.7 | 0.4% |

- **The processor waits for the card nearly always.** A decision takes 1,036 ms from one end to the other. 1,032 of them are the wait for the server's reply
  and 1.5 ms are processor time (the simulator's step 1.1, the encoding 0.6, with overlaps). The 8 workers used 77 s of processor in 1,083 s.
- **The server's own work** is 7.4 ms a batch (launching the forward 43.0 s in all, the priors 9.1, staging 4.1, the rest 2.5). It overlaps the batch before it,
  so it costs nothing while batches are longer than that.
- **The past set** has two servers that share the card: 219 and 242 s of forwards in about 275 s. Together 47 decisions a second.

### 1.4 What the 157 ms hold

| | ms | share | basis |
|---|---:|---:|---|
| matrix products (12 layers, 25.2 MFLOP a token a layer) | about 102 | 63% | computed from their isolated rates (prereg:5800-5815) |
| attention | about 20 | 12% | estimated from one kernel rate |
| the rest: norms, adds, casts, ReLU, biases, embedding, heads, gaps | about 38 | 24% | what is left |

So a decision is 152 GFLOP and the card gives 7.5 TFLOP/s, 42% of its float16 peak. With every product at the best rate on record here (13.4, a 4,096 square), a decision
would take 11.2 ms, not 19.7: a factor of 1.78 is the ceiling for kernel work on the present network (computed). There is no profile of the serving by kernel at this size.

---

## 2. A match

800 decisive games against `own2`, always the seeds 900000 to 900799, the candidate sampling at temperature 1 and `own2` at its own decode, in the legs and in the
loop alike. 64 games in flight, one server a side.

The match at step 10,000 (`matches/ema_010000`, measured, `s: match_servers.py, match_timeline.py`):

| | the candidate (160 million) | `own2` (15.8 million) |
|---|---:|---:|
| decisions | 188,143 | 176,762 |
| batches (mean size) | 24,176 (7.78; 96% full) | 99,099 (1.78) |
| tokens a decision (60 games) | 486.8 | 430.0 |
| the server's forwards | 4,132.0 s | 1,788 s, nearly all of it waiting behind the other's |
| nothing to do | 13.9 s of 4,182.6 | 588.7 s |

- **4,201 s in all:** about 20 s before the first move, 4 s after the last game. In the steady stretch (3,960 s) 45.3 candidate decisions a second.
  The last 163 s run at 37.6.
- **Card time by the batch price (computed):** the candidate's forwards 3,955 s, `own2`'s about 200 s (at most 5%), start and tail about 40 s.
- **The other matches:** 3,874 to 4,510 s for those at a cap of 8 (ten of them). Only step 1,000's ran at a cap of 32 (mean batch 19.4): 44.9 µs a token where the others
  read 45.1 to 45.8. 429 MB of it had spilled out of the card's memory, so it is a poor test, but it shows no large gain.
- **The error** of one match is 12.3 to 12.9 Elo.

---

## 3. What is neither play nor pass

The trial round, 20:13:05 to 22:03:41: 6,636 s = play 1,385, pass 5,245, step 6 (measured, `trial/runner.log`, `round_0001.log`).
The pauses inside those numbers:

| | seconds |
|---|---:|
| main set: start of the program to the first request served | 8 |
| last game to the program's end | 5 |
| the past set's two servers up | 14 |
| last game to the end, and to the pass's start | 7 |
| the pass: imports, weights, kernels compiled | 12 |
| the pass's end, its last save | 1.6 |
| the step tool: start | 6.5 |
| Adam's step, checks, save | 6 |
| **together** | **about 60** |

- **In the teaching** (steps 9,001 to 10,000, `s: teach_pauses.py`): 94.1 s a step; between steps 1.0 s (1%); the held-out readings 1,732 s a leg (1.8%);
  the leg's match 4.2%; about 13 s to start the tool again after it.
- **What was not in the trial:** the match before round 1 was skipped there by a marker, and the play did not keep its memories.

---

## 4. What a second look could save

### 4.1 The budget these are counted on

The pass over kept memories takes 0.755 of its time (measured on 8 games, `rec played_memories_20261226`), so 3,960 s. Then (computed, `s: budget.py`):
**a round is 5,351 s = 89 minutes; 16 rounds and a match of 4,221 s are 25 hours: play 24.7%, pass 70.5%, match 4.7%. 15.4 rounds a day.**
At the 0.13 Elo a round that the learning rate's own arithmetic expects (`docs/own_games_rate_prereg_20261225.md`), 1% of time is worth about 0.02 Elo a day.

| change | saves a round | rounds a day | basis |
|---|---:|---:|---|
| **a turn as one sequence** | 67 to 76 min of 89 | 61 to 101 (from 15.4) | computed; 5 to 10% assumed not to shrink; the strength unknown |
| decided games end | 709 s | 17.6 | computed; a hand-set rule |
| the processor plays too, 7 decisions a second | 675 s | 17.5 | estimated rate |
| the same, 4 a second | 408 s | 16.6 | estimated rate |
| the same, today's torch, 1.9 a second | 201 s | 16.0 | scaled from a measured 1.26 on 4 threads |
| memory of 16 slots | 548 s | 17.1 | computed |
| int8 products in the play | 387 s | 16.8 | computed; other probabilities |
| products at the square's rate | 150 s (play only) | 15.9 | a ceiling |
| no forward where only end-turn is legal | 70 s | 15.6 | computed |
| fused norms and folded biases | 60 s | 15.6 | scaled from the small network's measurements |
| window 5 ms, cap 16 (32) | 31 to 55 s (40 to 72) | 15.5 | simulated |
| programs kept alive, one run for both sets | 50 s | 15.5 | computed from the clock |
| a match every 32 rounds | 132 s on average | 15.8 | computed |

### 4.2 Scheduling: larger batches, more games, both sets at once

I replayed the trial round as a queue: every decision with its real token count, the server's own rule, the fitted price (`s: simulate_play.py, simulate_window.py,
simulate_low.py`). It gives back what was measured (1,065 s against 1,083; 267 against 275; 11,813 batches against 11,893).

| | seconds saved of 1,332 |
|---|---:|
| 128 games in flight, not 64 | 4 |
| both sets in one run | 3 on the card, and one start and one end of a program (about 20) |
| the longest games first | at most 8 |
| window 5 ms, cap 8 | 9 to 18 |
| window 5 ms, cap 16 | 31 to 55 |
| window 5 ms, cap 32 | 40 to 72 |
| a window of 50 ms or more | loses |

- **Why the tail does not matter much:** fewer than 8 games are live for 78 s and 41 s, but the card still works then. It costs about 50 s in all.
- **Cap 16 fits the card where one server is up** (a server of 1,454 MB, `rec serve_memory_20261225`, line 152; not measured at 16).
  In a match it would save 85 to 155 s of 4,200 (computed).
- **On record:** in step 1's test with random weights a cap of 32 served a position in 15.3 ms where 16 took 15.7 (prereg:4751-4754). On the small network
  144 games in flight did no better than 96, and two servers of one network gave +2.5%, which is noise (`rec pipelined_serve_20261029`; `docs/box_specs.md:862` for a 4090).

### 4.3 Faster kernels for the forward

- **The small network's fused float16 loop is not used at this width.** `wesnoth_ai/hip_elementwise.py:46` has it for widths up to 768 (`_LN_NI`, 1,024 would be 8).
  The add, norm and cast in one kernel and the folded biases would give 2.4 and 4.9 ms of a batch of 157: 3.5 to 4.6% (computed: the small
  network's measured gains, scaled by the number of elements). The second needs the distance term's kernel in a form with biases.
- **The attention kernel at head size 64:** 3 to 9% by the backlog's own estimate, several days (`BACKLOG.md:80`).
- **The library's other kernels for the same products.** PyTorch's TunableOp found 3.8% on the small network's products at 20,480 rows, 2.4% of a forward, and needs batches padded to
  fixed token counts (`rec idle_measure_20261029`). Weights stored transposed make a product up to 17% faster at 1,311 rows (prereg:5826). Both were dropped when small gains did not count,
  and neither was read at the play's 3,700 rows and this width.
- **int8 products** run 2.02 times faster on this card (`rec int8_linear_20261029`), so a batch would take about 114 ms, a round 6.5 minutes less and a match 20 minutes less.
  They failed their gate there: logit errors 1.8 to 4.3 times bf16's and 7 changed choices of 200. The probabilities differ by 0.011 in total variation, so the pass
  would have to weigh each decision by the ratio of the two laws, or its check would refuse the games.

### 4.4 Work shared between the decisions of one turn

**What changes** (measured, `s: play_tokens.py`, 10,769 pairs of successive decisions of one side in 25 games; the neighbour's count over all 128 games agrees):

- 5 to 6 rows of the 397 that are not memory: about 3 hexes, 1 to 2 units, half a recruit row; the global row in a quarter of the cases.
- After an attack 3.3 rows, after a move 7.0, after a recruit 4.3.
- **All 64 memory rows change every time.**
- Across the enemy's turn 57% of the rows change.

**In the present network almost nothing of it can be kept.** Every row attends to every row in both directions, so one changed row changes all of them from the
second layer on, and 64 change always. Only the first layer's input product of the unchanged rows stays the same: 1.8% of the products.

**A turn as one sequence** is the standard way to have it, as language models do. This is the design I would test:

- At the side's first decision of a turn the board goes through the trunk as today. Each later decision adds only a few rows: the changed ones, and those the choice is
  read from. They attend to the rows already there, whose keys and values are kept. Each row carries the decision at which it appeared and the one at which it was replaced,
  and attends only to rows in force at its own time. So a decision never sees a board that is out of date.
- **The network still chooses one action at a time,** after seeing the dice of the last one. This is what the ruling of 2026-10-19 asks for
  (`docs/training_design_20261019/00_seed.md`, "The network picks actions, never whole turns").
- The pass goes over a turn in one forward and one backward with the same mask. Self-play and training compute the same thing.
- The memory is read at a turn's start and written at its end: about 19 steps of recurrence a game-side where there are about 250.

Computed on all 4,629 side-turns of the trial (`s: turn_as_sequence.py`):

| each later decision adds | tokens a decision | the trunk's arithmetic | rows of a turn: mean, 95%, largest | kept for a turn |
|---|---:|---:|---:|---:|
| today: everything again | 463.5 | 1 | | |
| the changed rows and one to read from | 43.7 | 10.5 times less | 602, 932, 1,683 | 28 MB |
| **all units, recruits, sightings, the global row, and the changed hexes** | 70.6 | **6.3 times less** | 974, 2,015, 3,934 | 46 MB |
| the first, and the 64 memory rows each time | 130 | 3.2 times less | | 84 MB |

- **I would take the second:** the rows from which the unit is chosen are fresh at every decision.
- **A round** would take 13 to 22 minutes (computed, with 5 to 10% of today's time not shrinking), and a match 14 to 20.
  64 games at once keep about 2.9 GB on the card.
- **The teaching** would shrink as well: the 10.4 million decisions of steps 1 to 10,000 are 10.9 days of steps at today's 90 ms each, and would be about 2.
- **What it costs.** It is another network, so it has to be taught from the stored games first. A row that is not refreshed does not know what happened after it. Whether that
  costs strength is the open question, and only a test answers it.
- **A cheap test:** two networks of the small one's size (384 wide, 8 layers), today's form and this one, taught the same stored games, read by their distance from the
  players on held-out games. About half a day to a day of card (estimated).
- **On record:** I found no trace of it (searched for cache of keys, causal, incremental, one sequence, successive decisions). It touches two things of the owner's: architectural
  changes are on the "ask first" list (their goals for these weeks say "you can rewrite everything"), and `BACKLOG.md:156-172`, where they want to rework the memory themselves
  and hoped "to reuse calculations to make this lightweight".

Reusing the unchanged rows of the present network although they would differ a little (known from video transformers) serves the play only. It
changes the probabilities by an amount nobody has measured, and the pass's check would see it.

### 4.5 Playing the next round while the pass runs

- **On the card there is no room.** The pass keeps it busy 88 to 92% (`rec pause_a_20261218`), so at most a tenth of the pass, about 400 s, could be used. The pass
  (3,375 MB) and a server (1,454 MB) also fit only while other programs hold less than about 3,300 MB.
- **The processor is nearly free during the whole round.** By the play's costs the pass's encoding is about 100 s of one core (computed). I timed this network's four products on one idle thread: float32 104 to 116 GFLOP/s, bf16 235 to 251, float16 11 to 16
  (measured, `s: cpu_products.py`, torch 2.14.1).
  - On record it plays 1.26 decisions a second on 4 threads in float32 (`rec players_kl_20261219`, section 3).
  - Six threads (the rule beside a run is four) in bf16 should give 1.35 to 1.4 TFLOP/s on the products: up to 7 decisions a second with kernels written for it, about 2.3 with today's code (estimated).
  - At 7 a second a round is 675 s shorter (12.6%), at 4 a second 408 s, at 1.9 201 s.
- **How, cleanly:** the processor plays games of the next round with the newest weights while the card computes the pass. The gradient is then taken at the weights that
  played the games, exactly, and applied one round later. That is ordinary gradient descent with a delay of one step. Or the processor takes part of the pass's
  game-sides, with no delay, but then it needs the backward kernels as well. The gain is the same: it adds a seventh to the machine.
- **What is missing:** a device for each server in `tools/run_elo_batch.py` (today one device for all).
- **The risks:** a job on the processor slows the card's tools. The rules in CLAUDE.md allow 4 threads at idle priority; one job at below-normal cost a round about an hour.
  And bf16 rounds eight times coarser than float16: on the small network its floor in the pass's check was 2.4e-4 where the limit is 1e-4
  (`docs/stage1_local_handoff_20261029.md:110-111`). So bf16 games need the ratio weight or a wider limit, and float32 does not.

### 4.6 Fewer tokens, fewer decisions

- **The memory's size.** 64 slots are 13.8% of the tokens. With 16 a round is 9 minutes shorter (548 s), with 32 6 minutes (computed). In October 16 slots played level with 64:
  0.0 ± 12.3 Elo over 1,021 games, another network of the small size (`docs/parity3_baselines_prereg_20261008.md`, "Measured"). A network can be played with fewer slots
  only if it was taught so. So this belongs to the next network that is taught, not to the present one.
- **Only end-turn is legal** (1.3% of decisions): their forward can be left out, 70 s a round. The memory is then not updated there, so the network changes slightly.
- **Decided games.** After a side's own estimate has fallen to -0.95, 13.4% of the trial's decisions are still to come, and in none of those 92 games did that side win.
  They hold 2.4% of the squared weights that the pass uses (measured, `s: decided.py`). Ending the game there, as AlphaGo Zero resigned, saves about 12 minutes a round.
  - The small network's estimate is sharper: 24% of its decisions come after -0.98, wrong in 0.5% of the games.
  - It is a rule set by hand that decides play and changes the training signal. Principle 3 excludes that, so it is the owner's.
  - Without that problem: the pass keeps such a stretch with probability q and counts it 1/q times. That is exact on average, gives about +2% now and shortens no game.

### 4.7 Matches: fewer games for the same error

**a. What an outcome depends on** (measured on 65 matches of the small loop and 11 of the legs, `s: seed_cv.py, luck_walk2.py, combine_cv.py`; the variance left in one match's result, with
the correction fitted on the other half of the games):

| corrected for | step 10,000 | 9,000 | 8,000 | mean |
|---|---:|---:|---:|---:|
| nothing | 1 | 1 | 1 | 1 |
| what earlier matches did on the same seed | 0.793 | 0.754 | 0.768 | 0.772 |
| the dice (every fight against its exact average) | 0.837 | 0.818 | 0.884 | 0.846 |
| **both** | 0.633 | 0.574 | 0.656 | **0.621** |

- **So 800 games are worth 1,290.** The error is 10.2 Elo, not 12.9; or 500 games (44 minutes, not 70) keep today's error.
- It takes about a minute of one processor thread a match and changes nothing that is played.
- **On record:** in October the same seven dice columns gave 0.848 over 23 matches between players of the small size. The column registered to decide gave 0.940, so the correction was judged
  negligible and left (`docs/match_luck_prereg_20261019.md:270-299`). A corrected Elo is no claim of strength until the owner says so (the same document). For the loop's own rules (halving the rate, its test) no claim is needed, only a numbered departure.
- **`tools/match_luck.py` has to be mended first.** It counts 652 to 695 fights a match as "outside support" since the side chooses its advancements. My walk (`luck_walk2.py`) reads a pending advancement as one and leaves none outside.
- **The loop's readers treat its matches as independent** (`training/metrics/own_games_rate_20261225/line.py`, `halving.py`, an error of 13.0). They share their seeds, and the difference of two matches
  has 0.66 to 0.77 of the variance they assume.
- **Each seed played twice with the sides changed** would do about what the first correction does, without a history (computed: 1 less the seed's share, 0.71 to 0.77). It does not add to it.

**b. The training's own games against past selves** (`s: past_fit.py, past_contrast.py`, all 27,040 such games of the small loop). One curve of strength over rounds, fitted to who won:

| rise of the small loop, Elo a round | from the past-self games | from the matches |
|---|---:|---:|
| rounds 0 to 64 | +1.08 ± 0.33 | +0.80 ± 0.22 |
| rounds 0 to 304 | +0.393 ± 0.036 (10.8 errors) | +0.324 ± 0.030 (10.9) |

- **Checked against an independent match:** round 1024's network over round 736's reads +23 to +28 ± 12 from these games. The two played each other in December: +30.4 ± 12.3
  (`docs/loop_head_to_head_prereg_20261216.md`).
- They are played anyway: about 290 s of every round.
- **On record:** their wins were counted by the past self's age in November (`docs/audit_fixes_prereg_20261125.md:1512-1655`), never fitted as a curve. A first count of 312 games misled
  (42.9%, later 50.8% of 1,456), so a stretch of a few rounds says nothing.
- **The limit:** they compare the network with its own past only. A line can gain on its past and on nobody else, so matches against `own2` stay the anchor.

**c. What this buys** (computed, `s: match_design.py`): the round at which a rise of 0.13 Elo a round stands four
errors up, which is where the loop's registered test (three errors, a line through twenty matches) is expected to pass. The registration counts 304 rounds; this arithmetic gives 313 for the same plan.

| | round | days of card | the matches' time over the rounds' |
|---|---:|---:|---:|
| as planned | 313 | 20.4 | 4.9% |
| matches corrected for seeds and dice | 267 | 17.4 | 4.9% |
| as planned, with the past-self games | 253 | 16.5 | 4.9% |
| **both** | **231** | **15.0** | 4.9% |
| both, a match every 32 rounds | 263 | 16.7 | 2.5% |
| both, a match every 64 rounds | 287 | 18.0 | 1.2% |

**d. Stopping rules.** They save nothing on a line through matches, where every game counts the same. They help where one match decides one question: telling 0 from +25 Elo at 2.5% each way takes 2,978 games at a fixed
number and about 1,350 with Wald's sequential test, about 480 if the truth is +50 (computed). That is a tool for adoptions and for A against B.

**e. The first match matters most.** Every later reading is a difference from it. With 2,400 games there, not 800, the error of such a difference falls from 18.4 to 15.0 Elo (computed).
- The loop's first match plays the network, the seeds and the decode of the leg's match at step 15,000 again.
- It is not wasted: only about 3% of the games come out the same (section 5), and the two results correlate at about 0.35. Together they give ± 10.7.
  On other seeds it would be ± 9.2. The change is one argument (`--seed-base`), which the loop does not pass on yet.

**f. A direct match** of two of the loop's networks costs 1.9 times the card time of one against `own2` (both sides are large) and reads no better once the first match is measured well.

### 4.8 Until step 15,000

- **The matches at steps 11,000 to 14,000 decide nothing.** Departure 25: "What decides is the step alone" (prereg:4631). Each costs 70 minutes, 44 steps. Without those four the switch comes
  about five hours sooner.
- **Or they can be put to use:** each is a free 70-minute bench for a change of the serving (cap 16, the fused loop). The candidate's server logs its seconds, the tokens can be
  counted from the games (`s: match_tokens.py`), and the matches so far agree within 1% in time a token, so 3% would show. It takes a numbered departure.
- **The held-out readings** (1.8% of a leg) could run on the processor: 4,956 decisions, 122 s on the card, took 65 minutes there on 4 idle threads (`rec players_kl_20261219`, section 3), and one is due
  every 2.6 hours. Or they could be rarer. I did not check what they feed.

---

## 5. What leaves the games the same to the bit

**Nothing does, today included.** Batches form by timing, and a batch's make-up changes the last bits. I compared five pairs of runs of 2026-10-29 in which the same network played the same
192 seeds (`s: repeats.py, why_games_split.py`; `own2`, 96 in flight; three pairs on one code, one pair with one server and with two, one with and without the folded biases; all alike):

- 33 of 960 games came out the same to the last command (3.4%). The same side won in 67.5%.
- One decision in 83 differed, although the two sets of probabilities stood only 8e-4 apart (total variation, one in 1,250).
- **The reason is the way an action is drawn.** One random number is looked up in the cumulated probabilities, so a tiny shift changes which of the hundreds of rare
  actions it falls on: at the first difference the chosen action had a median probability of 0.0004, and the two choices were neighbours in the list every time (552 of 552).
- **This is no error.** Each game is drawn from the right probabilities up to rounding.
- **A small tool out of it:** a draw with one random number for each action (Gumbel's form, the same law) would part at most about twice in 1,250 decisions. Then about half of the games would repeat,
  and a change of the serving could be checked move by move on the same seeds, not by statistics. `tools/raw_player.py:68-79` is the place.

| class | what is in it |
|---|---|
| **The same probabilities for a given batch;** only the grouping changes, as between two runs today | the window, more games at once, both sets in one run, programs kept alive, fewer or rarer matches, the corrections and the past-self curve (arithmetic only), a gradient one round late (the games are exact, the step is late) |
| **The same up to rounding,** which the pass checks (limit 1e-4 on half the mean square of the difference in log-probability; 1.0e-6 read at this size) | a cap of 16 or 32, the fused loop, folded biases, other kernels, float32 on the processor |
| **Rounding large enough to need a weight or a wider limit** | bf16 on the processor (2.4e-4 on the small network) |
| **Other probabilities or other games** | int8, reuse of old rows, leaving out forced decisions, fewer memory slots, ending decided games, a turn as one sequence |

---

## 6. Ruled out, and by what

- **More games in flight:** -0.3% at 128 (simulated); 144 no better than 96 (`rec pipelined_serve_20261029`).
- **Two servers of one network:** +2.5%, noise (`C:/Users/momom2/wesnoth_runs/ab_servers_result.txt`); refuted on a 4090 (`docs/box_specs.md:862`).
- **Exact reuse between decisions in the present network:** by its form (section 4.4).
- **Play and pass on the card at once,** beyond the pass's idle 8 to 12% (`rec pause_a_20261218`).
- **bf16 on this card:** 2.4 TFLOP/s against 12.5 in float16 (`rec local_gpu_20261028`). **fp8:** failed its gate (`docs/fp8_inference_prereg_20261019.md`).
- **int8 at fp16's fidelity:** failed its gate (`rec int8_linear_20261029`). A looser yardstick is left open there, for the owner.
- **hipBLASLt** (nothing for this card: `rec idle_measure_20261029`, prereg:5802) and **Strassen** (1.7 to 3.9 times slower: `docs/status.md:1053`).
- **An asynchronous writer of replies:** not adopted, 13% worse in one regime (`rec async_replies_20261029`, `rec pipe_buffer_20261029`).
- **By the owner's word:** the memory stays, its size is open (2026-10-05, 10-09). 26 of 128 games against a past self (2026-11-17). Nothing set by hand decides play or the training signal (2026-10-21).
  No training on search distillation (2026-10-06). The network picks actions, never whole turns (2026-10-19). A claim of strength is a match against the reference.

## 7. Not found

- What keeping the memories costs the play. The one reading (8 games, 66.8 s of forwards) shows no cost, but has nothing like it to be compared with.
- A profile of the serving by kernel at this size, and the card's busy share in play by Windows' counter (I had the server's own idle seconds).
- The whole network's rate on the processor in bf16, and how far bf16 play stands from the float16 pass at this size.
- A cap of 16 or 32 at this size without spilled memory, on the present code.
- How much of the pass is outside the trunk. I assumed 5 to 10%.
- An earlier trial of: a turn as one sequence; resigning; leaving out forced decisions; play on the processor and the card together; a curve of strength from the past-self games.

---

## 8. The order I would work in

1. **Now, without the card:** the curve from the past-self games and the two corrections as one reader for the loop's folder, `match_luck.py` mended, a departure that says which rule reads what.
   Ready before round 16.
2. **In the legs' matches left:** cap 16 with a window of 5 ms as a free bench. Or leave some of the matches out.
3. **The small test of a turn as one sequence,** between the end of the teaching and the first rounds or at a stop. It decides whether anything below matters: at 5 times the pace the remaining items change little.
4. **If that test fails:** the processor as a second player (float32 first: no new question of exactness), then the fused loop at width 1,024.
5. **For the owner when they are back:** decided games, a corrected match as a claim, int8 under a looser yardstick.

## 9. How this was done

- Read only. One idle thread, no network run, no use of the card. Nothing written outside this folder.
- **Two slips, no harm seen:** one command left a `python -` waiting for two minutes, against the rule (I stopped it, my own). And two one-line reads of under a second ran without the idle priority.
  The run's steps kept their usual times.
- **Scripts** (`scripts/`): `play_decisions, play_tokens, trial_all_tokens, match_tokens, match_servers, match_timeline, teach_pauses` (counts and clocks);
  `fit_batch_time, fit_batch_time2, check_cost_model` (the price of a batch); `simulate_play, simulate_window, simulate_low` (the queue); `turn_as_sequence`; `cpu_products`; `decided`;
  `seed_table, seed_cv, luck_walk2, combine_cv` (corrections); `past_games, past_fit, past_contrast` (past selves); `match_design`; `repeats, why_games_split`; `budget`; `cross_check_tokens`.
  The folder also holds other agents' files. From theirs I used the token counts `walk8.npz` and `trial128.npz`, to check mine.
