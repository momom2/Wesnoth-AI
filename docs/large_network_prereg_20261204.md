# A network ten times larger: pre-registration (2026-12-04)

**Status: step 1 is read (the shape fits the desktop: about 2.3 hours a
round against 22 minutes) and step 2 is built on a branch, not merged.
Step 3 is next.** Each step's result lands here whatever
it says, and each later step's deciding number is written here before
that step launches.

## Why

- The simple loop has not gained measurably in about 400 rounds: 26
  matches of rounds 624 to 1024 average +195.6 ± 2.8 Elo against the
  reference, with a slope of −0.4 ± 2.3 Elo per 100 rounds
  (`docs/simple_loop_prereg_20261117.md`, "Results").
- The user watched a self-play game, named six weaknesses, and ruled on
  their diagnosis (`docs/status.md`, "The user's rulings on the
  diagnosis"; readings in `training/metrics/play_diagnosis_20261204/`):
  nothing for the first four, two changes of what the network is shown,
  and: "For the rest, I guess it's time to upscale the network. Let's try
  to 10x the number of parameters."

## What is built

Four parts. The loop itself is not changed: one learning rate, the
result as the only reward, the memory as designed.

1. **An advancement option is shown as the unit it would become, and
   marked** (the user's ruling on the fifth weakness).
   - Today, while a unit waits for its side's choice, each option is a
     fresh unit of the new type: no traits, the type's cost, nothing that
     marks it as an advancement (`rust/wesnoth_core/src/lib.rs`, the
     note on phase 42).
   - To be: the row of the waiting unit after the core's own advancement
     to that type, so it carries the unit's traits and those the new
     type adds (a Dark Sorcerer that becomes a Lich gains undead), with
     one new column that says "an advancement option, not a unit on the
     board". The unit row's version becomes 3.
   - It is what a player sees. Wesnoth's dialog shows, for each option,
     a copy of the unit advanced to it: `previews.push_back(
     get_advanced_unit(u, advance))` (`src/actions/advancement.cpp:71`
     at 1.18.4), where `get_advanced_unit` (lines 312-329) clones the
     unit, calls `advance_to`, heals it fully and clears poison and slow.
2. **The attention gets a learned term for the hex distance between two
   tokens** (the user's choice for the sixth weakness: "Yes, add
   distance").
   - Today the network has no relation between places: a token's column
     and row enter as two learned embeddings, and nothing says which
     hexes touch (`docs/blindspot_audit_20261125.md`).
   - To be: for each pair of tokens that both stand on the board, a
     learned number per attention head, looked up by their distance in
     hexes, added to that pair's attention score. Tokens without a place
     get their own entry. This is the standard relative-position term.
   - No token per possible attack and no worked-out fight (the rulings
     of 2026-11-24 stand).
3. **The shape:** 1024 wide, 12 layers, 16 heads, feed-forward 4096.
   Its layers hold 151.0M weights against 14.2M today (384 wide, 8
   layers, 12 heads, feed-forward 1536), 10.7 times. Read from the built
   networks on 2026-12-04: today's whole network counts 15,776,571
   parameters (the model's 15,427,131 and the input encoder's 349,440),
   and the new one 159,957,307, 10.1 times. (The 15,427,182 first
   written here was the model's stored entries alone, without the input
   encoder.)
4. **The start: a fresh network taught on today's games** (the user's
   choice: "Taught on current games").
   - It learns from the stored games of rounds 609 to 1027, the rounds
     played under today's rules (about 26 million decisions): the action
     played, and the game's result for the value head, as in the loop.
   - The games are read again from their records with the new inputs, so
     the new network never sees the old rows.
   - Today's network qualifies as a teacher: its matches against the
     reference read +195.6 ± 2.8, the last +203.5 ± 14.4 (611 of 800
     decisive games).

**It trains on the desktop only** (the user's choice: "Desktop only").
No money is spent.

**Three things change at once** (the size, the distance term, the
advancement rows), on the user's choices. The taught network's match
cannot tell their effects apart.

## The order, and the first step

1. Measure what the desktop can do with the shape (below).
2. The advancement rows, in the Rust core and the encoder, with tests.
3. The distance term, in the model and in the RX 6600's attention
   kernels, with tests.
4. The teaching tool, and a small teaching run that shows the loss
   falls.
5. The teaching.
6. A match of the taught network.
7. The loop, relaunched with it on the user's word.

**Step 1: what the desktop can do.** A network of the shape with random
weights, and today's inputs, goes through the loop's own tools on stored
games: the games' serving (`tools/run_elo_batch.py`) and the gradient
pass (`tools/pg_game_pass.py`), in fp16 with serialized kernels.

- **Measured:** the longest single GPU call, the memory the pass holds at
  its peak, decisions a second in play, and positions a second in the
  pass.
- **How:** sizes are raised in steps (today's shape, then 768 wide, then
  the full shape; one game-side in a group before more), and each step is
  read before the next.
- **The numbers that decide:**
  - A single GPU call over 1.0 s: the grouping or the shape changes
    before anything trains. The card drives the display, and a stall past
    2 s resets its driver.
  - The pass of one game-side does not fit in the card's 8 GB: a
    whole-game gradient cannot run on the desktop at this shape. That
    goes back to the user before anything else is built, since "Desktop
    only" was chosen with it unknown.
  - Otherwise the measured rates replace the estimate given to the user
    (about 3.5 hours a round, by proportion to the size; today 22
    minutes).
- **Kill criteria:** a display-driver reset (System event 4101) or a HIP
  fault ends the measurement at once, and it is reported. The user asking
  for the GPU ends it.

## What decides for the network itself

Written before each step launches. Registered now:

- **The teaching's loss on held-out games is a crash barrier, never a
  verdict.**
- **The taught network is read by the loop's own match:** it samples at
  temperature 1 against the reference at its pinned decode, 800 decisive
  games (`scripts/match_local.py --sampled-candidate`), the form of the
  +195.6 series. Proposed, for the user to confirm before the teaching
  launches: at +167 or more (the series' mean less two standard errors of
  one match) it has reached its teacher and the loop may start from it;
  below, it is taught further before any loop.
- **Whether the size helps is read from the loop's matches** against the
  flat +195.6 ± 2.8. The number of matches and the level that decide are
  written here before the loop launches, with the measured round time.

## Departures

1. **2026-12-04, 11:31. Step 1 pauses while the user uses the card, and
   step 2 is built meanwhile.**
   - A game of the user's started on the card during the third timing
     run. That run was stopped at once (the kill criterion: the card is
     theirs when they want it).
   - Step 1's remaining readings (the pass at the full shape, then with
     more game-sides in a group; the play) wait for the card to be free.
     From now on the card's memory is read before each GPU job, and no
     job starts while another program holds a large part of it.
   - Meanwhile step 2, the advancement rows, is built. It is CPU work,
     and it is the user's ruling on what the network is shown, whatever
     the shape turns out to be. Its builds and tests run at Idle
     priority while the user plays.
   - Steps 4 and later still wait for step 1's reading of the 8 GB.
   - **Ended at 11:55:** the game had left the card (1.6 GB held on it,
     by other programs), and step 1's remaining readings were taken
     under a guard (Results, step 1). Step 2 was built by then.

## Results

### Step 1: what the desktop can do (2026-12-04)

**The shape fits the desktop, and a round would take about 2.3 hours**
(today 22 minutes; the estimate given to the user was 3.5 hours). No
GPU call came near 1.0 s, the pass of one game-side holds 3.1 GB, and
nothing reset the display. Two settings change for the shape: the pass
groups 8 game-sides (today up to 32), and the play caps a forward at 32
positions (today the games in flight, 96).

**The gradient pass** (`tools/pg_game_pass.py`, the loop's arguments but
for the group's size) on games of round 1027, fp16, serialized kernels,
random weights. Other programs held 1.62 to 1.67 GB of the card
throughout (Windows' count).

| Shape (width, layers, heads, feed-forward) | Parameters | Game-sides in a group | Decisions | Steps | Whole pass | A step | Decisions a second | Peak memory: torch's count, Windows' count |
|---|---|---|---|---|---|---|---|---|
| 384, 8, 12, 1536 (today's) | 15.8M | 4 | 1,352 | 415 | 71 s | 0.171 s | 18.9 | 668 MB, 1,186 MB |
| the same | | 16 | 5,340 | 559 | 127 s | 0.227 s | 42.2 | 1,437 MB, 2,301 MB |
| 768, 12, 12, 3072 | 90.3M | 4 | 1,352 | 415 | 137 s | 0.330 s | 9.9 | 2,125 MB, 2,989 MB |
| 1024, 12, 16, 4096 (registered) | 160.0M | 1 (two, one after the other) | 662 | 331 each | 183 s | 0.276 s | 3.6 | 3,119 MB, 3,644 MB |
| the same | | 4 | 1,352 | 415 | 186 s | 0.448 s | 7.3 | 3,304 MB, 4,126 MB |
| the same | | 8 | 2,725 | 559 | 322 s | 0.576 s | 8.5 | 4,238 MB, 5,204 MB |
| the same | | 16 | 5,340 | | stopped | | | 5,663 MB on the card and 1,441 MB off it |

- **One game-side fits** (3.1 GB), so the whole-game gradient runs on
  the desktop at this shape. **8 game-sides in a group fit on these
  games; 16 do not:**
  that run filled what the other programs left of the card and spilled
  1.4 GB into the machine's memory, which is slow and a stall risk. I
  stopped it after 10 minutes with no result. No display reset.
- **At this shape the pass is bound by the card, not by its steps:**
  doubling the group from 4 to 8 raised the rate from 7.3 to 8.5
  decisions a second. Today's shape still gains from larger groups
  (18.9 at 4, 42.2 at 16, about 56 in the loop).
- **The longest forward step** after the warm-up was 0.49 s (the full
  shape, 8 game-sides). A step is many GPU calls. The first step of each
  run took 1.8 to 2.4 s, a warm-up, and reset nothing.

**The play** (`tools/run_elo_batch.py`, the loop's flags), with random
weights. Random play does not end its games, so each run was cut after a
few minutes and read from the server's own counters.

| Shape | Games in flight, positions a forward at most | Positions served | Forwards (mean size) | GPU time a position | GPU time a forward |
|---|---|---|---|---|---|
| today's | 96, 96 | 123,152 in 390 s | 4,060 (30.3) | 3.0 ms | 92 ms |
| registered | 96, 16 | 9,336 in 150 s | 620 (15.1) | 15.7 ms | 237 ms |
| registered | 64, 32 | 9,588 in 150 s | 497 (19.3) | 15.3 ms | 295 ms |

- **A position costs about 5 times today's** in play (5.0 to 5.5 by
  the stretch compared), the same at both caps: the card is busy the
  whole time, so capping the forward loses nothing.
- **The forward must be capped.** By proportion, 32 positions take about
  0.5 s (the last half minute of the third run: 0.36 s for 21) and 96
  would take about 1.5 s, past the 1.0 s that decides. So the play runs
  with `--inference-max-batch 32`. No display reset in any run.
- The loop's own play today, with its trained network, costs 2.15 ms a
  position (round 1027: 54,168 positions, 116 s of GPU time); the random
  network's games cost more a position at either shape.

**What a round would take at the registered shape:**

| Part | Today (round 1027) | At the registered shape |
|---|---|---|
| The play: about 69,000 positions | 3.4 minutes | about 17 minutes (5 times today's) |
| The pass: about 61,500 decisions | 18 minutes, at about 56 a second | about 2.0 hours, at 8.5 a second |
| A round | 22 minutes, 65 a day | about 2.3 hours, 10 a day |

**What it means for the teaching** (step 5), which also needs the pass
through whole games, since the memory is taught through the game: at
8.5 decisions a second, one day teaches about 730,000 decisions. The
stored games of rounds 609 to 1027 hold about 26 million, so one pass
over all of them would take about 35 days. The teaching therefore takes
a sample of those games. Its size, in days of the desktop, is proposed
with step 4's small run, which shows how fast the loss falls, and is
written here for the user before the teaching launches.

**The first readings of this step are replaced.** Recorded at 0.38.30:
123 s at today's shape and 304 s at 768 wide, for the pass on 4
game-sides. Taken again on the same games, the two runs took 71 s and
137 s. The first were taken between 11:10 and 11:18, shortly before a
game of the user's was found holding the card; my check of the card
then was torch's own count of free memory, which does not see what
other programs hold, so it proved nothing. Since then each run reads
Windows' counters first and is stopped if another program takes the
card or if the run itself spills out of it
(`training/metrics/large_network_20261204/pass_guarded.ps1`).

Scripts and logs: `training/metrics/large_network_20261204/`.

### Step 2: the advancement rows (2026-12-04, built, not merged)

**Built on `feature/advance-rows`** (17e225e0 and c31d1b80, pushed).
CI is green on it (run 47320364960). It merges into `main` on the user's word.

- **What the network is shown.** Under the unit row of version 3, while
  a unit waits for its side's choice, each option is the whole row of
  that unit after the core's own advancement to the option: its traits
  and those the new type adds, its new weapons, full health, the
  experience past the cap, the moves it has left, and its fights' lines
  against the enemies beside it. One new column (the row is 342 wide)
  marks it as an option and not a unit on the board. Under version 2
  the same rows were fresh units of the option's type, with no trait.
- **Checked against the game itself.** For a Skeleton (Revenant,
  Deathblade) and a Dark Sorcerer (Lich, Necromancer), each option's row
  equals, column for column, the unit's own row once that option is
  really chosen. The Lich option shows "undead" and the Necromancer
  option does not. A tiny network of version 3 plays games with
  advancement choices through the inference server, and the gradient
  pass reproduces every probability the players logged
  (`tests/test_unit_rows3.py`).
- **A network of version 1 or 2 reads its rows unchanged:** the version
  rides the checkpoint, as version 2 does.

**A rule the simulator had wrong, found on the way and fixed on the same
branch** (Principle 4). The user's own example was the case.

- Wesnoth gives an advancing unit the must-have traits of its new type:
  `unit::advance_to` ends its trait step with `generate_traits(true)`
  (`src/units/unit.cpp:1008-1016` at 1.18.4), whose first loop
  (`:773-794`) appends each must-have trait the unit lacks. The
  simulator kept the unit's traits and added none.
- In the pinned unit data one advancement adds such a trait: a Dark
  Sorcerer that becomes a Lich gains "undead". So in every game the
  simulator has played, a Lich made by advancement could be poisoned,
  drained and raised by plague, and was not in Wesnoth. How many stored
  games hold such a Lich is not counted.
- Fixed in the core (phase 43), with the rule and its quotes in
  `docs/wesnoth_rules.md` ("Advancement adds the new type's must-have
  traits"). Game records of format 8 and earlier are rebuilt under the
  earlier rule (`advance_without_musthave`), so the games of rounds 609
  to 1027 are read as they were played. New records are format 9.

**Two existing tests were edited, for the user's confirmation.** Both
followed a number that this work moves; neither check is loosened in
what it tests.

- `tests/test_advancement_choice.py`: `rec["format"] ==
  game_record.FORMAT == 8` became `rec["format"] == game_record.FORMAT
  >= 8` (the record format is 9 now; `tests/test_sighting_stop.py` has
  the same form).
- `tests/test_unit_rows2.py`: the version it expects to be refused as
  unknown was 3 and is 4.

**The observation epoch becomes 15 when the branch merges** (for the
rule and the new row together). By the standing rule, a match played
after the merge does not chain with the +195.6 series, which is epoch
14's. What changed for a network of version 2 is small (only games in
which a Dark Sorcerer becomes a Lich), but it is a change to the games
both sides play. To compare the taught network with today's, either
today's network gets one match at the new epoch, or the user rules that
the series carries over. That is theirs to say before step 6.
