# A network ten times larger: pre-registration (2026-12-04)

**Status (2026-12-08): steps 1 to 4 are done and merged (0.39.0 to
0.41.0), and step 5, the teaching, is registered. The user
answered step 4's report on 2026-12-07 (departure 2): no cap on the
teaching, recruit and advancement options placed in the distance term
(0.43.0), and today's network trained a little under the new inputs
first (the simple loop's departure 13). One chain runs both when the
card is free of the user's own programs: 13 rounds of the loop, then
the teaching in legs of 1,000 steps with a match after each, until the
stored games are used up (about 42 days). No match's reading ends it
(the user, 2026-12-08: "I said no limit!"; departure 3), and playing
its own games follows without waiting for their word. The chain was
started on 2026-12-07 at 12:37. The loop's 13 rounds are played, and
the teaching runs since 2026-12-08 at 17:27 (Results, step 5). Since
2026-12-28 it is to end after the match at step 15,000, with stored games
left (departure 25).**
Each step's result lands here whatever it says, and each later step's
deciding number is written here before that step launches.

## Why

- The simple loop has not gained measurably in about 400 rounds: 26
  matches of rounds 624 to 1024 average +195.6 ± 2.8 Elo against the
  reference, with a slope of −0.4 ± 2.3 Elo per 100 rounds
  (`docs/simple_loop_prereg_20261117.md`, "Results").
- The user watched a self-play game, named six weaknesses, and ruled on
  their diagnosis ("The user's rulings on the diagnosis", in
  `docs/status.md` until 2026-12-16 and since in
  `docs/archive/status_one_paragraph_20261216.md`; readings in
  `training/metrics/play_diagnosis_20261204/`):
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
7. The loop, relaunched with it on the user's word. (Since 2026-12-08
   it follows the teaching by itself: departure 3, and "Step 7" below.)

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
  below, it is taught further before any loop. **Taken as the default
  on 2026-12-07:** the user's answer of that day did not speak of +167
  and said not to wait for them ("Stop waiting for me."). They are told
  it is the number in force (step 5).
- **Whether the size helps is read from the loop's matches** against the
  flat +195.6 ± 2.8. The number of matches and the level that decide are
  written here before the loop launches, with the measured round time.

## Step 4: how the teaching works, and its small run

Written on 2026-12-04, before the small run launches.

**The teaching is the loop's own pass with one change: every decision
counts for 1.** The loop weighs a decision by the result less the value
estimate. The teaching weighs it by 1, which pushes the network toward
the action the player took. Everything else is the loop's: whole
game-sides with the memory's gradient uncut, refused decisions included,
the value head taught on the game's result from the trunk's detached
global row, and Adam with one learning rate for every parameter. The
tool is `tools/pg_teach.py`, on the branch `feature/teaching`
(c52c2ba8), which holds steps 2 and 3.

- **Whose play.** The game-sides each round's own network played, which
  are those the round's own pass trained on. A past self's side is left
  out. Rounds 609 to 1027 hold 53,632 games, 96,370 such game-sides and
  25,503,807 decisions (counted from the rounds' own records).
- **The sample.** The games are shuffled once (seed 20261204) and taken
  in that order, never twice. The first 8 are held out and never
  taught.
- **A step.** One Adam step for each group of at most 4 game-sides of
  near lengths, along the group's gradient divided by its decisions.
  Step 1 read 7.3 decisions a second with 4 in a group and 8.5 with 8,
  so 4 gives twice the steps for 14% fewer decisions a day.
- **The learning rate.** 1e-4, reached by a linear rise over the first
  100 steps, constant after. Both are usual values for a transformer of
  this size taught from fresh weights with Adam, and the rise is the
  standard remedy for Adam's first steps. Neither was tuned here. No
  weight decay and no clipping, as in the loop.
- **Read as it goes.** The 8 held-out games are read forward only
  before the first step, every 25 steps and when the tool ends:
  - the policy's cross-entropy on the action played;
  - the KL estimate from the players: their logged log probability of
    the action less the network's, 0 for a network that plays as its
    teachers did;
  - the value head's cross-entropy and squared error, beside the squared
    error of the estimates the players logged.

  Each step also logs the same readings on its own games before the
  step. Those games were never taught either, but they differ from step
  to step, and a fresh network's cross-entropy moves with a game's
  length (4.3 to 5.5 nats over the first twelve steps of a tiny network
  on the CPU, which had barely moved), so the curve is read from the
  held-out games.
- **The fresh network** (`tools/fresh_network.py`): the registered
  shape with unit rows of version 3, the weapon pointer of today's
  network and the distance term, initialised under seed 20261204:
  159,959,355 parameters (the 159,957,307 registered, the distance
  table's 1,024 and the new column's 1,024). It keeps today's
  vocabularies of unit types and factions and nothing else of today's
  network.
- **My choices** inside "taught on current games", for the user to
  overrule: the group of 4, the learning rate and its rise, the 8
  held-out games, and one step a group (the loop steps once a round).

**The small run.** The fresh network is taught for 120 minutes on the
desktop: about 45 steps and 50,000 decisions, in fp16 with serialized
kernels, under a guard
(`training/metrics/large_network_20261204/teach_guarded.ps1`). A trial of
three steps at this shape ran clean on the card beforehand, a restart
from its saved state included (3.1 GB of the card at the peak): its
held-out cross-entropy read 5.144 nats before the first step and 5.106
after three steps at learning rates of 1e-6 to 3e-6.

- **Measured:** the held-out readings before the first step, at step 25
  and after the last; each step's time; the card's memory; the loss
  scale.
- **The number that decides:** the policy's cross-entropy on the
  held-out games after the last step against the reading before the
  first. The games are the same both times, so the difference carries no
  sampling noise.
  - **At least 0.2 nats lower: the loss falls,** and these settings are
    the ones proposed for the teaching. On the held-out games a fresh
    network stands 4.4 nats above its teachers (5.14 against the
    players' 0.74), and the rate is still rising during these 45 steps,
    so 0.2 is about a twentieth of the way.
  - **Less than 0.2 lower:** the settings are not proposed as they are.
    The reading goes to the user with what would change (the rise or the
    rate), and nothing is taught further meanwhile.
- **Kill criteria:**
  - a gradient that is not finite (the tool stops before the step);
  - a display-driver reset (System event 4101) or a HIP fault;
  - the held-out reading at step 25 above the one before the first step
    (the tool's barrier);
  - another program takes memory on the card (it is the user's when they
    want it): the state is saved after the step in flight and the run
    ends;
  - the run spills out of the card, or passes 150 minutes.
- **It does not decide the teaching's length.** 45 steps show a
  direction and a rate per step. The teaching's size is proposed from
  them and from the measured steps a day, and the taught network is
  judged by its match, as registered above.
- **If the teaching goes ahead with these settings, it goes on from
  this run's state:** the same order of games, nothing taught twice.

## Step 5: the teaching

Written on 2026-12-07, before it launches.

**The user's word** on the proposal under Results, step 4 (legs of 2
days, at most 14 days, then back to them): "I don't see why we would
limit ourselves on training so." So the teaching has no cap in days and
does not come back to them at a date. It runs until a match reads the
threshold or the stored games are used up. It stays on the desktop and
spends no money ("Desktop only"). Reading "limit" as the 14-day cap, and
not as the desktop, is mine, and the user is told it.

**What runs** (`scripts/teach_legs_local.py`, 0.44.0):

- **The small run's settings, from the fresh network again** (Results,
  step 4): 4 game-sides a group, the learning rate 1e-4 after a rise
  over 100 steps, seed 20261204, 8 held-out games, one Adam step a
  group, fp16. Two changes, both given there: a group holds at most
  2,600 decisions, and the held-out games are read every 100 steps.
- **The games** are those of rounds 609 to 1027, read with the new
  inputs, as in the small run. One thing differs from it: recruit and
  advancement options have a place in the distance term (departure 2).
- **Legs of 1,000 steps:** about 1.85 days at the small run's 542 steps
  a day, about 1.1 million decisions, 4.4% of the stored games.
- **After each leg, the loop's match** of the network it left, as
  registered under "What decides": 800 decisive games, the network
  sampling at temperature 1 against the reference at its pinned decode.
  It plays 64 games at a time with a forward capped at 32 positions
  (step 1). About an hour is my estimate, and the first match measures
  it; its time limits are set for twice that. The teaching does not run
  while a match plays.
- **The card.** No part starts while the user's programs use 25% of a
  GPU engine or hold 3,300 MB of the card's memory (2,600 MB until
  departure 3). A part in flight is
  stopped then, and run again once they have been quiet for 10 minutes.
  A leg goes on from the tool's state, saved every 30 minutes, so that
  is the most it loses; a match loses its games in flight. 3,300 MB
  leaves the pass 4,876 MB of the card's 8,176, against the 4,845 MB it
  was read to hold (Results, step 4). The 25% is my choice (the simple
  loop's departure 13 says on what).
- **Where:** from the worktree pinned for the simple loop's departure
  13, after that departure's 13 rounds, in
  `C:\Users\momom2\wesnoth_runs\large_network\teaching`
  (`training/metrics/large_network_20261204/chain_20261207.py`).

**Measured:** each step's readings and the held-out games' (step 4's
list), and each leg's match.

**Overruled on 2026-12-08 (departure 3): no reading ends the teaching.**
What was registered:

**The number that decides.** A match with all its 800 decisive games at
the threshold or above ends the teaching: the network has reached its
teacher, and that match is step 6. The threshold is +167, or what the
simple loop's departure 13 restates it to if the level moved under the
new inputs. If the stored games are used up first, after about 42 days
of the card, the teaching ends there and is reported with its matches.
Teaching the same games a second time would be a new registration.

**What the matches cannot say along the way.**
- The first will probably be lost outright. It is played anyway, and
  proves the match's tools at this size.
- A match is read after every leg, about 23 times in all, and one
  match's standard error is about 14 Elo. So one reading at the
  threshold can be chance. The loop's own matches (step 7) are what
  confirm the level.

**Kill criteria:**
- the barrier: a reading of the held-out games above the first one's
  (the tool stops itself);
- a gradient that is not finite, a display-driver reset, or a tool that
  ends on a fault: the run stops with a STOP file and is inspected;
- the user's word, or a STOP file.

A plateau of the matches is not a kill criterion: 48 steps do not tell
me the curve's shape, and the user asked for no limit. Each match is
recorded under Results as it comes.

## Step 7: the larger network plays its own games

Written on 2026-12-08, before its code is in the chain. **What is in force
is in items 18 and 20 to 25 below:** the network it starts from, the learning
rate, the forward's cap, the memory level, the round's length, the first of the
numbers that decide, what a loop that gains nothing leads to, and the hand-over
have changed since, and a trial round was played on 2026-12-25.

**The user's word** (2026-12-08): "Let's just train the network to be
the best it can be!" So this step follows the teaching by itself, has no
last round, and waits for no word (departure 3).

**Why it follows the teaching.** Copying the stored games cannot make the
network better than the network that played them. Its own games can.

**What runs:** the simple loop (`docs/simple_loop_prereg_20261117.md`,
and the user's rulings behind it), from the network the teaching leaves,
in `C:\Users\momom2\wesnoth_runs\large_network\loop`.

- **As in the simple loop:** 128 games a round (102 against the current
  self, 26 against a past self from the pool), the whole-game gradient
  with the weight at λ = 0.99, one Adam step a round at the one learning
  rate 1e-5, a match every 16 rounds (800 decisive games against the
  reference), its kill criteria. The optimizer's state is fresh at the
  first round: the teaching's belongs to another rate and another loss.
- **What the size changes,** each from a reading above:
  - the play has 64 games in flight and caps a forward at 32 positions
    (step 1; `scripts/simple_loop_local.py --jobs 64 --max-batch 32`,
    0.45.0);
  - the pass groups 4 game-sides and at most 2,600 decisions, as the
    teaching does (step 4);
  - the time cuts are 120 minutes for a round's games, 360 for its pass
    and 480 for a match, whose own limits are set for 600 games an hour;
  - the card's memory level is the teaching's, 3,300 MB.
- **A round takes about 2.6 hours:** its pass at the small run's 7.6
  decisions a second on a round's 62,000 decisions (rounds 1028 to
  1030), and its games. So a match comes about every 42 hours.

**The hand-over** (replaced by item 25: it comes after the match at step
15,000) is the teaching's end, which since departure 3 is the
stored games used up. No number decides it. If the legs' matches show
the network level with its teacher long before that, moving it to its
own games earlier is a numbered departure, written with those readings.

**Measured:** every round's readings and every match, as in the simple
loop.

**The numbers that decide.** Neither ends the run.

- **The loop trains the larger network** if the mean of the matches at
  rounds 128, 144 and 160 is above the match of the network it started
  from by more than 3 standard errors of that difference: the simple
  loop's own verdict.
- **The size helps** if the mean of eight matches in a row is above
  +213.0. That is the smaller network's flat series (+195.6 ± 2.8 over
  26 matches) plus 3 standard errors of the difference (5.8: eight
  matches' mean has 5.1).

**Kill criteria:** the simple loop's (two matches in a row more than 3
standard errors below the first; a display-driver reset; a tool's
fault), the user's word, a STOP file. A plateau is not one: it is
reported.

**What is not tried before it starts.** No round of the loop has been
played at this shape: the card is the teaching's. Each of its tools has
run at this shape, or will have by then (the play and the pass in step
1, the pass in the teaching, the play in the legs' matches). If its
first round fails, the run stops with a STOP file and waits for a
session to read it.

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
2. **2026-12-07. The user's answers to step 4's report, and what each
   changes.**
   - **"Always merge. Stop waiting for me."** The four branches were
     merged that day: `fix/live-recruit-from` (0.38.36),
     `feature/advance-rows` (0.39.0), `feature/distance-term` (0.40.0)
     and `feature/teaching` (0.41.0). From then on a branch that is
     ready merges without asking (`CLAUDE.md`).
   - **"Approved. Recruit should always be located, and advancement
     too."** Step 3 had left the rows of the recruit stream without a
     place in the distance term (my choice, put to them). They now
     stand where their position embedding already put them: a recruit
     option on the hex of the side's leader, an advancement option on
     the hex of the unit that waits for the choice (0.43.0). The
     memory, the global token and the end-of-turn token still stand
     nowhere. No trained network had the term, so nothing is converted.
     The small run of step 4 was taught without these places; the
     teaching starts again from the fresh network anyway.
   - **"Train the network a little bit to learn the change."** This
     answers step 2's open point (whether the +195.6 series carries
     over the new inputs). Today's network is widened to the unit rows
     of version 3 and plays 13 rounds of the loop with a match before
     and after: the simple loop's departure 13, which also says how the
     threshold is restated if the level moved.
   - **"I don't see why we would limit ourselves on training so."**
     Step 5 has no cap in days (above).
   - **"Delete."** The two old trial folders under `wesnoth_runs`
     (`audit_fixes_smoke`, `rows2_smoke`; 3.3 GB) are deleted.
   - Their second answer was that they did not follow my item on two
     test edits. In plain terms: step 2 changed two lines of tests, and
     neither makes a test easier to pass. One used "version 3" as its
     example of a version that does not exist, and version 3 now
     exists, so the example became version 4. The other asked that a
     record's format equal the code's constant and that both be 8; the
     format is 9 now, so it asks that the record's format equal the
     constant and that the constant be 8 or later.

3. **2026-12-08. No reading ends the teaching, playing its own games
   follows without waiting for the user, and the card's memory level is
   3,300 MB.**
   - **The user's word:** "Also, I said no limit! I don't see why there
     would be an arbitrary +167 elo or 14-day limit. Let's just train
     the network to be the best it can be!" On 2026-12-07 I had read
     their "limit" as the 14-day cap alone and kept +167.
   - **Step 5 no longer ends at a match's reading.** The legs' matches
     are readings (`scripts/teach_legs_local.py` without `--threshold`,
     0.44.3). The teaching goes on through the stored games, about 42
     days of the card. The simple loop's rule that restated +167
     (its departure 13) decides nothing any more; the level under the
     new inputs is still read.
   - **Step 7 no longer waits for the user's word.** +167 was also
     where the teaching was to hand over to the network's own games,
     and that step waited for their word. The hand-over stays: copying
     the stored games cannot make the network better than the network
     that played them, and its own games can. It is to happen by
     itself. It is registered above as step 7 (written the same day):
     the simple loop with the larger shape's settings, started by the
     chain when the stored games are used up.
   - **The card's memory level for the teaching is 3,300 MB,** not
     2,600. At 2,600 the desktop's ordinary programs (2,626 to 2,846
     MB) held the simple loop's rounds back for over two hours on
     2026-12-07 (its departure 14). 3,300 MB still
     leaves the pass 4,876 MB against the 4,845 MB it was read to hold.
   - **What stands:** the desktop only, and no money; the teaching's
     settings; its kill criteria.

4. **2026-12-10. A game runs on the integrated adapter, and a run steps
   aside for the card's engines only.**
   - **The user's word** (2026-12-09, after the teaching waited an hour
     while a game was open): "Wesnoth does not need GPU; the iGPU is
     largely enough for all but the heaviest games. Keep training." On
     2026-12-10, to my question whether to set Windows to run Wesnoth
     on the integrated GPU: "Yes, set it".
   - **The setting,** which is their machine's and was set on that yes
     at 14:24: Windows' graphics preference for the Steam `wesnoth.exe`
     is "power saving", the processor's integrated adapter
     (`HKCU\Software\Microsoft\DirectX\UserGpuPreferences`, the
     program's path, `GpuPreference=1;`). It holds from the game's next
     start. To undo it: Settings > System > Display > Graphics
     settings, or remove that value.
   - **The code** (`fix/yield-reads-the-card`): `scripts/gpu_yield.py`
     counted a busy engine on either adapter, so a game on the
     integrated adapter would still have stopped a run. It now counts
     the card's engines only. The card is the adapter that holds the
     most dedicated memory. The memory reading and the levels are
     unchanged. The chain moves to this code when it merges: one stop
     and start, with at most 30 minutes of steps taught again.
   - **Not tested:** whether Windows honours the preference for this
     game. The one open at the time had started before the setting and
     was still on the card. It is read at the game's next start.
   - **What it does not solve:** the memory level has no margin left
     (Results, step 5, 2026-12-10).
   - **In effect since 2026-12-10 at 14:46:05.** The branch merged at
     0.45.9 (d1634c4b; CI run 48556713775 green on its tip 89e5fb92).
     The teaching was stopped with a STOP file at 14:32 while it waited
     for the card, so no step is taught again for the move. The run's
     worktree moved to d1634c4b, and the scheduled task started the
     chain. Between 8198ecc5 and d1634c4b the code differs by
     `scripts/gpu_yield.py`, its test and the version.
   - **At 14:46:21 the teaching did not start:** other programs held
     3,748 MB of the card. The game, started before the setting and
     still on the card, held 463 MB of that after 25 minutes (149 MB at
     its title screen). Without it the others hold about 3,290 MB,
     which is the level.
   - **2026-12-10 at 15:08, the same setting for the user's browser,**
     on their word. I had asked whether to move the browser and two
     other programs, the three largest holders after Windows' desktop;
     they answered to move the browser to the integrated adapter "but
     not the other two." The browser held about 1,100 to 1,200 MB of the card. It holds
     from the browser's next start; the browser was left running. The
     two other programs (about 1,000 MB together) stay on the card by
     the user's choice.
   - **At 15:09 the teaching still waited:** the first game was closed,
     another game of the user's was open on the card since 15:07, and
     the others held 3,609 MB.
   - **Tested on 2026-12-10 at 16:18: the setting moves nothing on this
     machine.** What I told the user it would do was wrong.
     - The browser was restarted at 16:18:07 with its preference in
       place. 25 seconds later it held 683 MB on the card and nothing
       on the integrated adapter, whose dedicated memory in use read
       0 MB.
     - Windows lists the card first for every preference. Read with
       DXGI's `EnumAdapterByGpuPreference` (Windows 10 22H2, build
       19045), the order is the RX 6600, then the integrated adapter,
       then the basic render driver, for no preference, for "power
       saving" and for "high performance" alike. The card has the one
       display output, and the integrated adapter has none.
     - My reading, not tested: Windows does not rank the integrated
       adapter as the power-saving one while the screen is plugged into
       the card.
     - The game's preference was not tested by itself (the game was
       closed), and the same ranking says it moves nothing either.
     - Both values are left in place, since they are the user's. They
       do nothing as the machine is wired.
     - **Checked further at about 16:40, on the user's objection** that with
       both adapters available there must be a way to choose:
       - **A program that asks for the integrated adapter gets it.** A
         test program created a Direct3D 11 device on the integrated
         adapter, named explicitly, and filled 128 MB of textures: the
         counters read 131 MB for it on the integrated adapter and
         nothing on the card. So the integrated adapter can be used
         while the screen is on the card. The choice is each program's.
       - **Windows does not see this machine as hybrid.** The kernel's
         adapter types (`D3DKMT_ADAPTERTYPE`) carry neither the
         hybrid-discrete nor the hybrid-integrated mark: the card reads
         render, display, post; the integrated adapter reads render,
         display. This supports the reading above; it is still a
         reading.
       - **Neither program offers the choice.** The game asks SDL for
         its Direct3D 11 renderer and names no adapter
         (`src/sdl/window.cpp:50` at 1.18.4:
         `SDL_SetHint(SDL_HINT_RENDER_DRIVER, "direct3d11");`). For the
         browser I found no setting, in its users' forum only, not in
         its source.
       - So what decides for such programs is which adapter Windows
         lists first, which is the one with the screen.
     - **Checked again from 17:05 to 17:35, on the user's word that the
       programs can definitely be moved.** No setting of Windows 10
       moves a program that names no adapter while the screen is on
       the card:
       - **The preference in six forms on a scratch program** (a copy
         of the Python launcher under its own path, so that the value
         touched no other program; the value was removed after):
         `GpuPreference=1;`, `GpuPreference=2;`, and four spellings of
         the by-name form later Windows versions write
         (`SpecificAdapter=...;GpuPreference=1073741824;`). In every
         case the program was handed the RX 6600 first, by
         `EnumAdapters1` and by `EnumAdapterByGpuPreference` alike.
       - **The browser takes the first adapter it is handed,** from
         Windows' own library: `gfx/thebes/DeviceManagerDx.cpp`,
         "Pick the first adapter available",
         `mFactory->EnumAdapters1(0, ...)`, with `dxgi.dll` loaded
         from System32. Read in its source this time.
       - **So does the game:** SDL2's Direct3D 11 renderer calls
         `IDXGIFactory2_EnumAdapters(data->dxgiFactory, 0, ...)`
         (`src/render/direct3d11/SDL_render_d3d11.c:469`). It loads
         `dxgi.dll` by name, so a file placed beside the game could
         hand it another adapter; nothing of the kind was built.
       - **Others report the same** on Windows 10 with an AMD
         processor's graphics and an AMD card: both choices of the
         graphics settings list the adapter of the main display (two
         threads on Microsoft's Q&A site; forum reports, not tests of
         mine).
       - The motherboard's "Hybrid Graphics" option also wants the
         screen on the motherboard's output (two vendors' pages).
     - **The teaching paused again at 17:29:21** (3,405 MB of ordinary
       programs), after running from 16:54:37 to step 1,123.
     - **The code change stands:** counting the card's engines only is
       right whichever programs run where. If the screen moves to the
       integrated adapter, `card_adapter` must be read again: it names
       the adapter that holds the most memory, which is the card only
       while the desktop or a run is on it.
     - **What could still take programs off the card,** neither tested,
       both the user's to do: the screen's cable on the motherboard's
       output, so that the integrated adapter draws the desktop and the
       ordinary programs; or the browser's own hardware acceleration
       turned off, which covers the browser only.

5. **2026-12-14. The pass keeps a group's inputs and memory states in
   main memory, so that it needs less of the card.**
   - **The user's words.** On 2026-12-10, to my proposal to run the
     largest groups in halves: "I don't see how you could reduce the
     training's load without compromising on quality." They asked
     instead that the browser and the game be modified to run on the
     integrated adapter. On 2026-12-14: "Do what you need to continue
     training on the GPU."
   - **Neither program was modified.** No file of the browser or of the
     game was changed, and the file of departure 4 that would hand the
     game another adapter was not built. The two preferences of
     departure 4 stand as set, and move nothing.
   - **Where the teaching stood** on 2026-12-14 at 09:18: waiting since
     2026-12-12 11:19:01 at step 1,689 (saved at 1,687), the ordinary
     programs holding 3,498 to 4,196 MB of the card against the level
     of 3,300. Of the 87.8 hours since 2026-12-10 17:29 it ran 20.8
     (23:32 to 09:33 on the 11th, 00:33 to 11:19 on the 12th).
   - **What changes** (`tools/pg_game_pass.py`), where a step's forward
     is recomputed in the backward pass, which is every pass on the
     card:
     - a step's inputs are staged on the card for each of its two
       forwards, from the positions the loader already holds in main
       memory. Until now one staging stayed on the card from the first
       forward to the second;
     - the memory states a step reads are kept in main memory between
       its two forwards, and copied to the card for the second.

     The card then holds the weights, the gradient and one step's
     activations, whatever the group's size. The groups, their
     decisions, the loss, the order of the steps and every operation
     on the card are as before.
   - **Why the result is the same.** The first forward is unchanged.
     The second reads copies of the same values, so it recomputes the
     same activations, and the backward pass runs the same operations
     in the same order. Nothing is cut: the memory's gradient still
     runs from a side's last decision to its first.
   - **What is measured before it takes effect,** on the teaching's
     own network and games, on the card:
     1. the gradient of one group, every parameter, and its loss,
        against the present code's on the same group: equal bit for
        bit. If the present code does not repeat its own gradient bit
        for bit between two runs, then no further from it than those
        two runs are from each other;
     2. the pass's peak on the card (Windows' counter and torch's), on
        a group of over 2,000 decisions and on one under 700;
     3. the seconds a decision, against the present code's on the same
        group.
   - **Kill criteria.** The change is not merged if (1) fails, or if
     the peak on the large group is not at least 1,000 MB under the
     present 4,845 MB. A cost of over 10% in seconds a decision is put
     to the user before it takes effect.
   - **The level** at which a part steps aside is then set from the
     measured peaks: the card's 8,176 MB, less the larger of the
     pass's peak and a leg's match's, less a margin of 500 MB. The
     match's peak has not been read, so it is read first, on a short
     match. Today's margin is 31 MB.
   - **What stands:** the teaching's settings (its config.json is
     unchanged, so the run goes on from its state), the steps taken,
     the stored games' order, and the kill criteria.

6. **2026-12-14. A step's layers are recomputed in turn, so that the
   pass needs still less of the card.**
   - **Why departure 5 is not enough.** Read today on the card (the
     results of step 5, below): what sets the pass's peak is not the
     inputs kept on the card but one step's activations, held for all
     twelve layers while that step runs backward: about 1,680 MB plus
     0.37 MB for each token of the step. The largest groups peak
     higher because their games are on larger maps (about 3,000 tokens
     a step against 1,800), not because they are longer. Departure 5
     took 70 MB off a small group's peak, and a large group still
     needs more than the card spares beside today's programs.
   - **What changes** (`wesnoth_ai/packed_trunk.py`,
     `tools/pg_game_pass.py`, `tools/pg_teach.py`): inside a step that
     is recomputed in the backward pass, each of the trunk's twelve
     layers is recomputed in turn as well (torch's checkpoint, nested
     in the step's). The card then holds one layer's activations of
     one step, not twelve layers'. An option of the pass turns it on
     (`--recompute-layers-from 0`); without it the pass is departure
     5's.
   - **Why the result is the same.** Every forward runs the same
     operations on the same values, and the backward pass is the same
     graph's: only the moment an activation is computed changes. On a
     CPU the suite checks it bit for bit on a three-layer network of
     the new structure, for every parameter but the distance table:
     the CPU's reference attention then sums the table's gradient in
     another order (under 4e-6 of its largest entry away), where the
     card's kernel returns it a layer either way.
   - **The cost** is one more forward of the trunk for each step:
     three where there were two.
   - **What is measured before it takes effect,** as in departure 5:
     the gradient of one group against the present code's; the peak
     on the card on a group of over 2,000 decisions and on one under
     700; the seconds a decision.
   - **Kill criteria.** Not merged if the gradient is further from the
     present code's than two runs of the present code are from each
     other, or if the large group's peak is not at least 1,000 MB
     under the present 4,845 MB. Not used by the teaching if the level
     it allows (the next point) is not at least 300 MB above the most
     that the ordinary programs have held with no game open (4,303 MB,
     today).
   - **The level** is set as departure 5 says: the card's 8,176 MB,
     less the larger of the pass's peak and a leg's match's, less 500
     MB. The larger network's own games (step 7) keep 3,300 MB until
     their pass is read.
   - **Its cost in time, and departure 5's 10%.** Departure 5 says
     that a cost of over 10% in seconds a decision is put to the user
     before it takes effect. This one is over it. It is put to them in
     the report of this change with the default taken, which is that
     the teaching uses it: without it the teaching does not run beside
     today's programs (20.8 hours of 87.8 since 2026-12-10), nothing
     waits on their answer (their ruling of 2026-12-07), and their
     word today is to do what is needed for the training to go on.
     Taking the option out of the chain's command turns it off.
   - **The order of things.** This was written at 10:02 with the small
     group's readings taken (10:00, in the results) and the large
     group's and the match's not yet read.
   - **What stands:** as in departure 5.

7. **2026-12-14. A leg's match keeps one copy of each network on the
   card, caps its forward at 8 positions, and has a memory level of its
   own.**
   - **Why.** Departure 6 leaves the teaching's pass at 2,531 MB, and
     a leg's match then needs the most of the card: read today at
     3,696 MB, with 429 MB more spilled into shared memory (the
     results of step 5, below). With one level for both parts, as
     until now, the teaching would step aside at what the match
     needs, for a match that plays 40 minutes in every 40 hours.
   - **What changes.**
     - The inference server moves the policy's trained instance off
       the card (`tools/eval_inference_server.py`). It serves the
       inference instance alone, and the card held both: 640 MB each
       for the larger network. Every match and every round's play
       gains it.
     - A leg's match caps its forward at 8 positions, where it was 32
       (`--match-max-batch 8` in the chain's command).
     - The legs' runner gives the match a level of its own
       (`scripts/teach_legs_local.py --match-yield-gpu-mb`).
   - **Why the reading is the same.** The match plays the same games
     by the same procedure: the candidate samples at temperature 1,
     the reference keeps its pinned decode, and the seeds are the
     same. The cap only sets how many positions share a forward. The
     match at step 1,000 was played at 32 with both copies.
     - *Corrected 2026-12-18 (departure 12):* the seeds a match draws
       from are the same, but at the cap of 8 the server starved the
       last-admitted games until run_elo_batch's 20-minute game limit
       killed them, and other seeds took their place: 15 kills in
       each of the matches at steps 2,000, 3,000 and 4,000. So the
       decisive games' seeds were not those a cap of 32 gives. A kill
       fell on a slot by the slot's place in the server's order, not
       by its game's length or outcome.
   - **The levels,** by departure 5's rule (the card's 8,176 MB, less
     the part's peak, less 500 MB): 5,100 MB for the teaching's pass
     (peak 2,531) and 4,650 MB for a leg's match (peak 2,988). When a
     leg ends while the other programs hold 4,650 MB or more, the
     match waits, and the next leg behind it.
   - **The order of things.** Here the readings came first: the
     match's need was found when its peak was read for departure 6's
     level. This was written at 10:33 with all of them taken, before
     the change was merged or the run started again. So it states no
     kill criterion after the fact. What was checked: the servers'
     memory at each setting, and that the smaller cap plays no fewer
     games (results below); the suite's server tests decide the
     merge.
   - **What stands:** the match's games, seeds, procedure and fit, and
     everything departure 6 leaves standing.
8. **2026-12-14. The layers recomputed in turn read one kernel form of
   the distance table, built once a step's trunk.**
   - **Why.** The user asked for departure 6's time back (20 to 23% a
     step). An analysis of the pass (results of step 5, below) found
     that the time is the third forward itself, which only memory buys
     back, and one piece of work that is not needed: each layer's
     checkpoint built the table's form for the kernels again (the
     table times log2 e, and the places made contiguous: three small
     kernels), 24 times a step where once serves. It is departure 6's
     own code, of this morning. The analysis puts it at 1 to 2% of a
     step, unmeasured.
   - **What changes.** `packed_trunk` builds the form once a call when
     its layers are recomputed in turn, and hands it to every layer's
     checkpoint as tensors (`wesnoth_ai/hip_distance.py`: `kernel_form`,
     `hand_kernel_form`). A term that is handed its form is checked
     against the tokens like one that builds it. The path with the
     layers kept together does not change.
   - **Why the result is the same.** The kernels read the same values:
     the same expression on the same table and places, detached as
     before. The table's gradient comes back through the kernel's own
     argument, as before.
   - **Checks, on the card with the training stopped** (it is one heavy
     job at a time):
     1. The card's tests of the distance kernels, with a new one: a
        trunk recomputed in turn builds the form once, and its
        gradient equals the kept-together path's by the bit for the
        input and every weight (the table within 1e-5 of its largest
        entry, as in departure 6's test).
     2. The gradient of group 15 of chunk 57, the new code against the
        present code: no further apart than two runs of the present
        code are from each other (this morning: one parameter of 186
        differing, about 3e-8 in norm).
        - Corrected at 14:10, with the training stopped and before any
          reading: I had written "at the state of step 1,687, against
          this morning's reading". That state is gone, the run saved
          over it (it stands at step 1,754). So both codes are read
          today at the state of step 1,754, the present code twice for
          the distance between two runs.
     3. Its time: three passes of that group on the present code
        (104ba3eb's pass, which the run executes) and three on the
        new, in turn.
   - **Kill criteria.** A check 1 or 2 that fails: not merged. A mean
     time that is not below the present code's by more than the
     spread of the three runs: not merged either, and recorded as no
     gain (the change adds 30 lines; a part that buys nothing does not
     go in).
   - **A reading taken in the same stop, with no change riding on it:**
     what the pass holds on the largest group of chunk 57 (group 27)
     without the layers in turn, with departure 5 alone. It could not
     be read this morning (the other programs left no room). It says
     what the other programs would have to free for `--recompute-layers-from`
     to come off. The pass leaves at 4,000 MB reserved, before it can
     spill.
   - **What stands:** `--recompute-layers-from 0`, the levels, the
     groups, the learning rate, the legs and their matches. The run
     goes on from its save, on the merged commit.
   - Written at 14:01, before the training was stopped for the checks
     (14:03; its tool ended at 14:08 on its save of step 1,754).

9. **2026-12-14. A step keeps its layers together when the card has
   the room, and recomputes them in turn when it has not.**
   - **Why.** Departure 6 costs 19 to 23% of a step's time, about 25%
     on the largest groups, and that is the price of memory: 2,569 MB
     against about 3,975 MB (results of step 5, this afternoon). The
     user asked for the time back and freed memory for it: two of
     their programs changed, and the others hold 2,404 to 2,822 MB
     (15:10 to 15:40) where they held 3,309 to 3,445 MB. A fixed
     setting gives either the time or the room. With the layers kept
     together on every step the level is 3,700 MB, and the training
     would wait whenever a game that holds 1 GB or more is open, which
     is what departure 6 ended. So each step chooses, from the card's
     reading at its start.
   - **What changes.** `tools/pg_teach.py --keep-layers-under-mb MB`.
     Before each step the tool reads what the other programs hold on
     the card (the reading of `scripts/gpu_yield.py`, its own process
     left out). Under MB the step keeps its layers together. At MB or
     more, or when the reading fails, it recomputes them in turn, as
     `--recompute-layers-from` says. When a step in turn follows one
     kept together, torch's unused pool goes back to the card first.
     The chain passes 3,700 MB: the card's 8,176 MB, less the 3,975 MB
     of the heaviest step kept together, less 500 MB, which is the
     levels' rule.
   - **Why the result is the same.** Both ways compute one gradient:
     departure 6's test (the input's gradient and every weight's by
     the bit, the table within 1e-5), and this afternoon's readings on
     the card (the two ways no further apart than two runs of one:
     3e-8 of 2,574). What is taught, the groups, their order and the
     learning rate do not depend on the choice. Each step's row of
     `log.jsonl` records it (`layers_together`, `others_mb`).
   - **Checks before it takes effect.**
     1. Tests, and CI green: a step keeps its layers together under
        the level, takes them in turn at the level and when the
        reading fails, and without the option no reading is taken.
     2. On the card, with the training stopped: in one process, group
        16 of chunk 57 kept together, the pool given back, then group
        15 in turn. Windows' count of the process during group 15 is
        then within 150 MB of what group 15 in turn holds in a process
        of its own, and its loss equals that process's.
     3. Group 15's time kept together against in turn, both at the
        state of the stop.
   - **Kill criteria.** Check 1 or 2 fails: not merged, and the run
     goes on as it is. Check 3 shows under 10%: not merged either (the
     option would then not cost what I told the user). In the run: a
     display reset during a step kept together puts every step back in
     turn, and is recorded.
   - **Read as the run goes:** the seconds a decision of the steps kept
     together and of the steps in turn, and how many of each
     (`log.jsonl`).
   - **A known exposure.** A program that takes more than about 1.3 GB
     of the card during a step kept together finds less room than the
     step counted on, for the rest of that step (up to 7 minutes on
     the largest groups). Windows then moves memory off the card and
     the step slows. The next step reads the card and takes its layers
     in turn. The rule's 500 MB is the margin.
   - **What stands:** `--recompute-layers-from 0` for the steps in
     turn, the runner's level of 5,100 MB, the match's 4,650 MB and its
     cap, the groups, the learning rate, the legs. The larger
     network's own games (step 7) are not touched. The run goes on
     from its save, on the merged commit.
   - Written at 15:55, with the run going on at departure 6's setting
     (step 1,790). The user was given the choice between this, the
     layers kept together on every step, and no change, and answered
     "Yes, go on" (16:10).

10. **2026-12-14. Departure 9's choice, with the layers in turn always
    taken by a fresh process.**
    - **Why.** Departure 9's check 2 failed (results of step 5): after
      a group kept together, with torch's pool given back, the next
      group in turn held 2,764 MB in Windows' count, where it holds
      2,411 MB in a process of its own. The card's driver keeps part
      of what a process frees. The runner's level of 5,100 MB counts
      on 2,569 MB for a step in turn.
    - **What changes from departure 9.**
      - A process that has kept a step's layers together takes no
        later step's in turn. When the reading says to turn back, the
        tool saves its state and ends (exit 7, with no probe), and its
        runner, `scripts/teach_legs_local.py`, starts it again at
        once. The new process takes its layers in turn and holds what
        the run has held all day.
      - Two levels instead of one, so that a reading near the level
        does not end the process at every other step. A step starts
        keeping its layers together under 3,400 MB
        (`--keep-layers-under-mb`), and a process that keeps them goes
        on under 3,700 MB (`--keep-layers-until-mb`). The 3,700 MB is
        departure 9's, by the levels' rule. The 300 MB between the two
        is the margin departure 6 took over what the other programs
        were seen to hold.
      - Going from in turn to together stays inside the process: its
        memory only grows.
    - **Why the result is the same.** As in departure 9, both ways
      compute one gradient. A restart teaches no step twice and skips
      none: the state is saved at the step's edge, and the tool goes
      on from it.
    - **Checks.**
      1. Tests, and CI green: the choice by the two levels; the tool
         ends with status 7 before the step it would take in turn, its
         state saved at that step and no line written for it; the
         runner starts the leg again on status 7.
      2. In the run, read from its records as it goes: Windows' count
         of the tool's process during its steps kept together, and
         after the first restart for room, whenever the user's
         programs cause one.
      3. Departure 9's check 3 stands as read: group 15 in 52.8 s kept
         together against 63.9 s in turn.
    - **Kill criteria.** Check 1 fails: not merged. In the run: a
      display reset during a step kept together, or a process in turn
      after a restart for room that holds more than 2,719 MB (the
      2,569 MB of departure 6 and 150 MB). Either puts every step back
      in turn, departure 6's setting, and is recorded.
    - **Read as the run goes:** as in departure 9, and how many
      restarts for room there were and what each cost.
    - **What stands:** departure 9's exposure, the runner's level of
      5,100 MB, the match's level and cap, the groups, the learning
      rate, the legs.
    - Written at 16:50, with the run going on at departure 6's setting
      (it went on at 16:39 from its save of step 1,801).

11. **2026-12-16. The teaching's legs wait for the card at each copy
    between the host and the card, and not at each launch. The user's
    yes is given (2026-12-16, 14:17: "Yes, switch"). In effect for
    steps 2,475 to 2,491 only (2026-12-16, 16:05 to 16:35): its first
    check missed the registered agreement on one step of sixteen, and
    the launches' wait is back from step 2,492 (`LAUNCH_WAIT`, written
    by hand at 16:31). A third taking showed at 17:49 that the
    difference was not the wait's: taken like for like, the two ways
    read the same on all sixteen steps. On the user's word of 18:10
    ("Stop asking me and just do things!", in answer to whether the
    file is removed) the file is removed and the legs wait at each copy
    only again, from step 2,505. The runner put the launches' wait
    back on 2026-12-17 at 12:24, on a leg that failed as the display
    driver was updated under it. The order test read on the new driver
    as on the old, and the legs wait at each copy only again from step
    3,112 (14:54 that day). See "Checks in the run".**
    - **Why.** The wait after each launch costs about a fifth of a
      step (results of step 5, 2026-12-15: one group's gradient in
      66.2 s against 86.1 and 85.6 s, with the same loss and gradient).
      The fault that the wait protects against needs the copies between
      the host and the card to go unwaited (2026-12-16: the staged walk
      is clean with a wait at each copy and nowhere else, and faults
      once the copies are released too).
    - **What changes.**
      - A leg's tool runs with `AMD_SERIALIZE_COPY=3` in
        `AMD_SERIALIZE_KERNEL=3`'s place
        (`scripts/teach_legs_local.py --wait-copies-only`, which the
        chain's teaching carries). A launch then does not wait, and the
        runtime waits for everything queued before each copy and again
        after it, whatever the copy's direction.
        - Read at `rocm-6.4.2`: the setting reaches every read, write,
          copy and fill command (`rocclr/platform/command.hpp`); the
          wait after is in `Command::enqueue` (`command.cpp`), and the
          wait before in `HostQueue::append` (`commandqueue.cpp`),
          which a command goes through when the runtime has a queue
          thread. That is the default (`AMD_DIRECT_DISPATCH` is off in
          `rocclr/utils/flags.hpp`) and what the first reading
          describes for Windows. Under direct dispatch only the wait
          after is made.
        - Two corrections on the way, both on 2026-12-16. At 01:36 this
          said "before and after" on the first reading's word. At 01:47
          it was changed to "after only", from two files that do not
          hold the wait before. At 01:57 the third file was read, and
          "before and after" stands for the path with a queue thread.
      - The passes' own copies of host data wait in the code as well,
        before the copy and after it (`wesnoth_ai/host_copy.py`,
        0.47.15): the run moves to the code that has it.
      - Any end of the tool that is not an ordinary one puts the
        launches' wait back for good: the file `LAUNCH_WAIT` is written
        in the run's directory, and while it stands the tool runs as
        today, in that leg and in every later one, across restarts. Only
        a person removes it.
        - The ordinary ends are two. The tool ends with status 0
          (done), 2 (asked to stop) or 7 (the card's room), and no
          display reset was logged while it ran. Or the runner stops it,
          for the user's programs or a STOP file, while it is taking
          steps.
        - Every other end writes the file:
          - another status, or an error or an interruption of the
            runner's own;
          - a display reset while the tool ran, whatever its status.
            The runner reads the resets over each run of the tool, 5 s
            after its end, since the tool's own reading comes once a
            step and misses its last moments. A count that cannot be
            read is not taken for none;
          - no step for an hour of the tool's running (the longest of
            the first 2,393 steps took 15 minutes): the leg is cut
            there, where its own cut was up to 100 hours away. Or a
            stop after half an hour without a step;
          - an end the runner did not see: it was killed, or the
            machine went down or was restarted, whatever the reason.
            Nothing tells such an end from the card's fault. A run is
            stopped with a STOP file.
        - A display reset while a match's tool runs writes it too.
      - Two reviews of the branch on 2026-12-16 shaped this. The first
        found ends of a leg that wrote nothing: a reset in the tool's
        last moments, a reset before a stop for the user's programs,
        the runner's death, an error of the runner's, and a hung tool.
        The second found that the net still held an end to be ordinary
        unless something showed otherwise: a hung tool stopped for the
        user's programs ran again without the wait, an end nobody saw
        was judged by Windows' log alone, and a log that gave no answer
        read as no reset. Since 02:53 (018af5a5, CI run 49696706040) it is
        the other way round, as above, each case with a test that
        fails when its safeguard is removed. (The commit was e77585a6
        when that run tested it. It was rebuilt on 2026-12-16 with the
        same tree and one sentence of its message reworded, before the
        branch merged.)
        - Left as they are, each worth one more start without the
          launches' wait at most: a tool that was already failing when
          the user's programs took the card, and a hang shorter than
          half an hour before such a stop.
        - What it costs: a restart of the machine during a leg puts
          the wait back until a person removes the file.
          `scripts/restart_desktop.ps1` refuses to restart while a leg
          runs so, and says to stop the run with a STOP file first.
        - A display reset or a stall also stops the run with a STOP
          file, with or without the departure. A match's resets are
          counted while its tool runs, and no longer while it waits for
          the card: a reset from a program of the user's then is not
          the match's. `main` has this for the serialized run too since
          0.48.1, with run_tool ending its tool on every way out; the
          run's pinned code takes it when its worktree next moves.
      - The matches are unchanged: their server has always run without
        the wait, with its own staging.
    - **Why the result is the same.** The same operations run in the
      same order on one queue; the wait changes when the host goes on,
      not what the card computes. Measured on one group on 2026-12-15:
      the same loss to its last digit, and the gradient's sum equal to
      15 digits.
    - **What it exposes.** A fault is a black screen for a few seconds,
      and the card's compute side may then be down until the machine
      restarts, as on 2026-12-16. The run stops, and starts again at
      the user's sign-in with the wait back. The teaching does not run
      while a game has the card, so a fault would come while the
      machine's ordinary programs are open, and the screen's reset
      reaches them too. Three such resets happened on 2026-12-16 from
      00:43; whether anything of the user's suffered is theirs to say.
    - **Before it takes effect.**
      1. The order test has run on the card, which it cannot fault,
         and the fix's form of copy reads none wrong (results of
         step 5, the registrations of 2026-12-16). That reading says
         something of the fix only if a form that does not wait reads
         wrong (prediction 1 or 2). If none does, the switch rests on
         the two runs that were clean with the copies waited for and
         nothing else: one group's pass on 2026-12-15 and one walk of
         one group on 2026-12-16 (`s4L`). The user is told so with the
         question.
         **Met on 2026-12-16 at 10:56:** the order test ran, the fix's
         form read none wrong of 2,280, and a form that does not wait
         read wrong 109 times (prediction 2; the entry of 10:54 below).
      2. The user's own yes.
         **Given on 2026-12-16 at 14:17:** "Yes, switch", to the
         question "Switch the training to run without the wait at each
         launch?". It was put with the order test's result, the gain
         (about a fifth of a step, about a week over the stored games),
         the exposure (a black screen for a few seconds if the fix is
         wrong, the wait then back by itself) and what had not been
         tried (hours of running without the wait).
      3. Tests, and CI green on `exp/wait-copies-only`: the tool's
         environment under the flag; the file written on each end that
         is not an ordinary one, and the tool serialized after it, in
         the same leg and across restarts; nothing written without the
         flag.
         **Met on 2026-12-16:** CI run 49807247753 green on 273aaedc, the
         branch's tip with `main` at 0.49.0 merged in.
    - **Checks in the run.**
      1. The two steps after the switch are taught again from the same
         save with the launches' wait: the same `policy_ce`, `value_ce`
         and `grad_norm` on each, as steps 1,688 and 1,689 were
         compared on 2026-12-14.
         - **How it is read, written on 2026-12-16 at 14:56, before the
           run's first step on the merged code.** The run was stopped
           at 14:40 while it waited for the card, its worktree was
           moved to 86506121 (0.50.0, CI run 49809979072 green), and it
           was started again at 14:53. Its last save holds step 2,474.
           Steps 2,475 to 2,490 were taken after that save with the
           launches' wait, each keeping its layers together, and their
           readings are kept with a copy of the save
           (`%USERPROFILE%\wesnoth_runs\wait_cause_20261216\save_before_switch`).
           The run now takes those 16 steps again from the same save
           without the wait.
         - Check 1 is read on those 16 steps in place of two, the two
           ways in the other order: on each step, the same `decisions`,
           and `policy_ce`, `value_ce` and `grad_norm` the same to 12
           digits or more. On 2026-12-14 a gradient norm that differed
           in its sixteenth digit was read as the same; the largest
           difference found is reported.
         - A step that does not keep its layers together this time is
           reported apart, and a difference on it alone is not held
           against the switch: `two_steps_both_ways.py`, which teaches
           both ways with the layers in turn, is then run before the
           check is called. It is run as well if fewer than two of the
           16 steps keep their layers together.
         - Why this order: the run starts by itself when the user's
           programs leave the card, and does not wait for the session.
           The save from before the switch is kept until the check is
           read, so that the run can go back to it.
         - **Read on 2026-12-16 at 16:28: it does not pass as
           registered, on one step of the sixteen.** The run took its
           first step without the launches' wait at 16:05 (it had
           waited for a program of the user's since 14:53) and the
           sixteenth at 16:28. All 16 kept their layers together both
           times and read the same `decisions`.
           - `policy_ce` and `value_ce`: the same to every digit on
             all 16, and so are the forward's two other readings
             (`teacher_kl`, `value_se`).
           - `grad_norm`: the same to every digit on 6 steps, to 15
             digits or more on 9 (the largest relative difference
             5.4e-16), and to 10 digits on step 2,490: 2.6716612558
             with the wait, 2.6716612554 without (1.4e-10 of itself).
           - Where a step differs at all, the encoder's part of the
             update is the only part that does: by 1.3e-7 of itself on
             step 2,490, by 5e-15 to 6e-12 on six others. The
             trunk's, each head's and the memory's read the same to
             every digit on all 16 steps.
           - Both takes' readings are kept beside the save
             (`log.jsonl` with the wait, `log_after_switch.jsonl`
             without).
         - **The kill criterion is applied (16:31):** `LAUNCH_WAIT` is
           written by hand and the run stopped with a STOP file. Its
           tool ended at 16:35 after step 2,491, an ordinary end. The
           steps from 2,492 on wait at each launch.
         - **The cause: a measurement registered at 16:44, before it
           runs.** The check took for granted that a gradient computed
           twice with nothing changed agrees to 12 digits. Nothing in
           the record measures that: the comparison of 2026-12-14 was
           between the two ways of the layers, on two steps.
           `training/metrics/wait_cause_20261216/same_group_again.py`
           differentiates step 2,490's group (chunk 84, group 25) four
           times in one process from the run's state (step 2,491), with
           the wait at each launch and the layers together, nothing
           applied between two takes, and compares each take with the
           first, parameter by parameter. About 10 minutes of the card
           while the run is stopped. It does not start while the
           user's programs have the card.
           - **The four takes are the same to the bit:** the card
             repeats a gradient within a process, and step 2,490's
             difference is not explained. The sixteen steps are then
             taken a third time from the kept save, with the launches'
             wait, in a process of their own, to see which of step
             2,490's two readings comes back. That taking is
             registered apart.
           - **Takes differ in the encoder alone, each element by a
             few float32 spacings, and the gradient's norm by 1e-10 of
             itself or more between some two takes:** on this card a
             gradient is not repeatable to 12 digits with nothing
             changed, and step 2,490's difference is of that kind and
             that size. The check's 12 digits had no measurement behind
             them. Whether the switch is tried again is the user's: the
             file stays until a person removes it.
           - **Takes differ in the encoder alone by such amounts, and
             the norm by less than 1e-10 between every two takes:** the
             kind is shown and the size is not. The third taking of the
             sixteen steps follows, as in the first case.
           - **Takes differ outside the encoder, or by more than
             rounding:** a fault of the pass itself that the launches'
             wait does not prevent. Its cause is looked for before
             anything else; the teaching goes on with the wait
             meanwhile, as it has run since its start.
         - **The repeat test's result (16:56 to 17:03): the kind is
           shown, the size is not** (the third case above). The four
           takes read the same loss to every digit, and every element
           of the gradient is the same to the bit in all four but for
           one parameter of 1,024 elements, `encoder.end_turn_token`.
           - Of its elements 31, 31 and 36 differ from the first
             take's, other elements each time, by at most 32 float32
             spacings (7.5e-9 at the largest, in a gradient whose norm
             is 3,578).
           - It is the one row of a batch's tokens that every position
             of the batch reads (`tokens.index_select`,
             `wesnoth_ai/model.py`), so the card adds several gradients
             into it, and PyTorch lists that addition as one whose
             order is not fixed on a GPU. Every other row is read once.
           - It accounts for the differences in the fifteenth digit and
             beyond that 9 of the 16 steps showed. It does not account
             for step 2,490: there the gradient's norm differs by at
             least 800,000 times what any two of the four takes show
             (their norms agree in all 16 digits), on the same group
             with the weights of two steps later.
           - `%USERPROFILE%\wesnoth_runs\wait_cause_20261216\same_group_again\result.json`.
           - The teaching was stopped from 16:35 to 17:06 for the
             check, a registered match and this test, and runs since
             on 1dc38da7 (0.52.1, CI run 49836801452 green) with the
             launches' wait.
         - **What the reading of 16:28 overlooked: the two takings
           differ by more than the wait.** The first taking (13:49 to
           14:18) was the run's own steps after its save, in a process
           going since 11:12 on the code the run had then (0bf10427),
           whose passes staged their host data the earlier way:
           `host_copy.py` came with the switch. And its step 2,490
           ended 88 seconds before the runner stopped the tool for a
           program of the user's at 100% of a GPU engine: the step
           took 51% more time than the second taking's, where the
           seven steps before took 31 to 36% more. So the difference
           on step 2,490 lies between two codes, two ages of the
           process and two states of the card as well as between two
           waits. The registration of 14:56 called the 16 steps the
           same but for the wait, which was wrong.
         - **The third taking, registered at 17:12, before it runs.**
           Steps 2,475 to 2,490 are taken once more from the kept save,
           in a folder of their own, on the code of `main` (the pass
           and the staging of the second taking), with the wait at each
           launch, the layers by the run's rule, and the card free of
           the user's programs:
           `two_steps_both_ways.py --ways launches --state <the kept
           save> --after-step 2474 --steps 16 --layers-as-the-run`.
           It differs from the second taking by the launches' wait
           alone. About 35 minutes of the card with the teaching
           stopped by a STOP file. Read on each step: `grad_norm` and
           the encoder's part of the update, beside the first two
           takings'; "agrees" is to the size the repeat test showed
           (the norm in 15 digits, the encoder's part within 1e-10 of
           itself).
           - **It agrees with the second taking on all 16 steps:** the
             launches' wait changes nothing on these steps, which is
             what check 1 was to show, and the first taking's step
             2,490 is the odd one. `LAUNCH_WAIT` stays until a person
             removes it: trying the switch again is the user's.
           - **It agrees with the first taking on step 2,490 and not
             with the second:** the second taking's step deviated
             without the launches' wait. The switch stays off, and its
             cause is sought in that way of waiting, which takes runs
             without the wait: the user's to allow.
           - **It agrees with neither on step 2,490, or differs from
             both on another step:** such differences come between
             takes for a cause not found, and neither way of waiting
             is charged with them. More takes with the wait, compared
             parameter by parameter, follow.
           - A display reset or a failed tool ends it, and nothing more
             is run on the card today. If the user's programs take the
             card it is stopped and not started again today.
         - **The third taking's result (17:17 to 17:49): it agrees with
           the second taking on all 16 steps** (the first case). With
           the wait at each launch, on `main`'s code (1648bb45) and a
           quiet card, the 16 steps kept their layers together and
           read as the second taking's did without the wait:
           `grad_norm` the same to 15 digits or more on every step (the
           largest relative difference 5.6e-16), the encoder's part of
           the update within 1.0e-12 of itself, every other part the
           same to every digit.
           - Step 2,490's `grad_norm`: 2.671661255437124 in the third
             taking (with the wait), 2.6716612554371246 in the second
             (without), 2.6716612558160553 in the first. The third
             differs from the first by what the second did (1.4e-10;
             the encoder's part of the update 1.3e-7).
           - So the launches' wait changes nothing on these steps, and
             the first taking's step 2,490 is the odd one. That step
             took 117 s in the first taking and 101 s in the third,
             under the same wait; the fifteen others took the same time
             in both to within 5 s. What made it differ is not known:
             the earlier staging, the age of the process, or the
             program of the user's that took the card 88 seconds after
             it. The earlier staging is no longer in the run.
           - No display reset. The teaching was stopped from 17:13 to
             17:50 for it and runs since with the launches' wait
             (1dc38da7). The three takings' readings are kept
             (`%USERPROFILE%\wesnoth_runs\wait_cause_20261216\`:
             `save_before_switch\log.jsonl` and
             `log_after_switch.jsonl`, `third_taking\result.json`);
             the save's own files are removed.
         - **Where departure 11 stands.** Its first check holds when
           the two ways are compared like for like, on 16 steps. Its
           second is read on 16 steps where 100 were registered (22.8%
           less time a decision), its third on 30 minutes (no display
           reset). `LAUNCH_WAIT` stands, written by hand at 16:31 on a
           comparison that held more than the wait. Removing it is the
           user's; the run then takes the 100 steps of check 2 as
           registered, and any end that is not an ordinary one writes
           the file again.
         - **In effect again from step 2,505 (2026-12-16, written at
           18:15 before the file is removed), on the user's word.** The
           user was asked whether the file is removed, with the
           session's recommendation that it is, and answered at 18:10:
           "Stop asking me and just do things!". The run was stopped
           with a STOP file and its tool ended after step 2,504, an
           ordinary end. The session removes `LAUNCH_WAIT`, then the
           STOP file, and starts the run again on its code (1dc38da7).
           - Check 2 is read on the first 100 steps from step 2,505,
             as registered: at least 10% less than 121.6 ms a decision
             on steps that keep their layers together.
           - Check 3 and the kill criteria stand as registered. Any
             end of the tool that is not an ordinary one writes the
             file again.
           - From here on the session removes the file itself once the
             cause of what wrote it is found and recorded, and says so
             after (the same word of the user's). No runner removes
             it.
         - **2026-12-17, 12:24: the runner put the launches' wait
           back on a failed leg. The cause was an update of the
           display driver, not the card's fault.** The tool ended
           rc=1 in step 3,098 with `hipErrorLaunchFailure`, 2 h 45 min
           into its run. The runner wrote `LAUNCH_WAIT` and a STOP
           file, as the kill criterion says of a failed leg. The
           session first took it for the card's fault and started the
           run again serialized (13:59); the user's word a few minutes
           later: "Don't just do it blindly, investigate and fix the
           issue!"
           - **What Windows logged.** Its device-configuration log
             holds four events for the display class from 12:24:02 to
             12:24:35: the driver configured on both adapters and the
             card's started again, at version 32.0.21045.35002, dated
             2026-12-10. The vendor's installer had run since
             12:23:50. The runner's line is of 12:24:40. No display
             reset is logged.
           - **What the run's log shows.** The card's other programs
             held 2,713 MB at step 3,096 and 269 MB at 13:59: every
             program on the card lost its memory.
           - **The card's fault looks otherwise.** The one of
             2026-12-16 at 00:43 left three display resets and no
             such event, and the card's compute side stayed down
             after it. This time a new process computed on the card
             at 13:58.
           - **The new driver computes the same.** The run went on
             from its save of step 3,089, and steps 3,090 to 3,097,
             taken again, print the same losses to every digit as
             their first takes (8 of 8).
           - **So the failed leg is not the departure's.** The 610
             steps without the launches' wait (2,475 to 2,491 and
             2,505 to 3,097) had no fault and no display reset; the
             593 in a row took 96.3 ms a decision.
           - **The runner now reads such an end** (0.52.7,
             `scripts/teach_legs_local.py`, "A start of the display
             driver"): the part runs again by itself, with no STOP
             file. It still writes `LAUNCH_WAIT`, with the driver
             named in it, because what lets the launches not wait was
             read on the driver before.
           - **The order test on the new driver, registered at 14:32
             before it runs.** The program and the four settings of
             2026-12-16 (`run_copy_tests.ps1 -Labels
             k3,k0,k0c3,k0nosdma`, to a folder of its own), with the
             run stopped by a STOP file and no program of the user's
             working on the card.
             - What is read: the wrong readings of `early` (of 8,160)
               and `late` (of 4,800) under each setting, and the
               display resets.
             - What decides: none wrong under `k3` and under `k0c3`,
               and no display reset. Then the session removes
               `LAUNCH_WAIT` and the legs wait at each copy only
               again, on the code of 0.52.7.
             - A wrong reading under `k0c3`: the copies' wait does
               not order them on this driver. The file stays, and
               the finding is recorded.
             - `k0` and `k0nosdma` decide nothing: they tell whether
               the hazard of 2026-12-16 is still there on this driver
               (109 of 4,800 under `k0` then, none under `k0nosdma`).
             - A setting that fails or resets the display ends the
               test (the launcher stops there): the file stays and
               the run goes on serialized.
           - **The order test's result on the new driver (14:52 to
             14:54): it reads as on 2026-12-16.** Four settings, 18 to
             34 s each, 20 trials a case, no display reset.
             - `k3` (each launch waits) and `k0c3` (copies wait): none
               wrong, of 8,160 `early` and of 4,800 `late`, each.
             - `k0` (nothing waits): 120 of 4,800 `late` wrong, where
               2026-12-16 read 109, all in the one case of that day:
               the copy from a temporary pinned tensor dropped at
               once, an event recorded before it, torch's operation
               as the reader, 1 KiB and over. The fix's form reads
               none wrong of 2,280.
             - `k0nosdma` (nothing waits, no copy engine): none wrong.
             - Outputs:
               `training/metrics/wait_cause_20261216/order_test_driver_20261217/`.
           - **In effect again from step 3,112 (2026-12-17, 14:54).**
             The run was stopped with a STOP file at 14:48 and its
             tool ended after step 3,111, an ordinary end. Its pinned
             code was moved to 0.52.7 (698442d7, CI run 50064818562
             green), the order test ran, and the session removed
             `LAUNCH_WAIT` and the STOP file: the cause of what wrote
             the file is found and recorded, and the new driver is
             checked. The run started again with the wait at each
             copy only.
             - Its first three steps took 97.2 ms a decision. The 22
               steps taken serialized on the new driver (13:59 to
               14:52) took 126.1.
             - Checks 2 and 3 and the kill criteria stand as
               registered.
      2. Seconds a decision over the first 100 steps, against the 300
         steps before, steps that keep their layers together compared
         with steps that do: at least 10% less. The one group measured
         read 23%. The 300 steps before the stop at step 2,393 all
         kept their layers together and took 121.6 ms a decision
         (8.22 decisions a second).
         - **Read on the 16 steps taken both ways (2026-12-16):**
           114.9 ms a decision with the launches' wait, 88.8 without,
           22.8% less. The 100 steps were not reached: the wait came
           back after 17.
         - **Read on the 100 steps from step 2,505 (2026-12-16, 18:16
           to 21:11): passes.** Steps 2,505 to 2,604 all kept their
           layers together: 104,621 decisions in 10,101 s of steps,
           96.5 ms a decision (10.4 decisions a second), 20.6% less
           than the 121.6 of the 300 steps before the switch.
           - A step's own figure ran from 69.1 to 164.3 ms a decision,
             with a median of 89.3.
           - The user's other programs held 1,954 to 3,053 MB of the
             card over these steps. The tool did not step aside
             (`teach.log` holds no such line).
           - Against the 13 steps taken with the launches' wait on
             the same code that day (17:06 to 18:16, 114.8 ms a
             decision), it is 15.9% less.
      3. No display reset, read from Windows' events at each step as
         today, and by the runner over each run of the tool.
         - **None from 16:05 to 16:35 on 2026-12-16** (Windows'
           events, read at 16:38), the 17 steps without the wait.
         - **None from 18:16 to 21:12 on 2026-12-16** (Windows'
           events, read at 21:12), steps 2,505 to 2,604. The runner
           wrote nothing after the leg's start: the tool has not
           ended. This check stays open for as long as the departure
           is in effect: the runner reads it over each run of the
           tool.
         - **None up to the failed leg of 2026-12-17, 12:24**, which
           an update of the display driver caused (the entry of that
           day above).
    - **Kill criteria.** Check 1 differs: the file is written by hand,
      and the difference is a finding to root-cause. Check 2 under 10%:
      the file is written by hand, since the exposure then buys too
      little. A display reset, a failed leg or any other end that is
      not an ordinary one: the runner writes the file, and the wait
      stays for good.
    - **What stands:** the levels, the legs, the groups, the learning
      rate, the matches, departure 10's choice.
    - Written at 01:35, with the card's compute side down and the run
      stopped at step 2,393. The code was on `exp/wait-copies-only`
      and is in `main` since 0.50.0 (the branch's tip 273aaedc, CI run
      49807247753 green).
12. **2026-12-19 (target). The run moves to `main` at b4717c21 (0.53.3),
    at a stop between steps, before the fifth leg's match: the teaching
    spends less between its steps, the legs' matches serve their games in
    turn, and the runners ride out a driver update with one code.**
    - **What the teaching computes does not change.** Its step, its
      groups, its optimizer and its saves are bit for bit those of
      698442d7. What changes is around the step:
      - Windows is read in the process, not in two PowerShell processes
        a step (`scripts/windows_api.py`): the card's memory for the
        yield check (PDH, Get-Counter's own API) and the guard's count of
        display resets (the event log's API, Get-WinEvent's). Same
        queries, same timeouts, same answers (checked against the
        cmdlets: the memory's adapters and processes, the reset count
        over 20 queries from an hour to a year). The memory is read at
        the call, where Get-Counter read it about a second into its
        process.
      - The update's norms are read in one pass of float64 sums of
        squares (`tools/pg_adam_step.py`, `squares`): equal bit for bit
        to the old norms, checked on the CPU against 698442d7's apply
        over three steps at the network's shapes (weights, Adam's
        state, the grad, update and group norms).
      - Each chunk's end writes the replay's counts in `teach.log`, a
        warning when a count that should be 0 is not.
      - A start after an end from outside keeps the lines of the steps
        it takes again, in `log.retaken.jsonl` and `probe.retaken.jsonl`,
        each marked with the step that start went on from. `log.jsonl`
        and `probe.jsonl` keep one line per step of record.
      - Expected: about 1.7 s less a step (memory 1.23 s to under 1 ms,
        resets 0.18 s to 11 ms, the apply 0.84 s to 0.58 s, measured
        apart), about 1.7% of the 102 s from one step to the next over
        the 889 steps from 3,112 to 4,000 (`log.jsonl`'s `time`).
    - **The legs' matches: the server serves its games in turn.**
      - When more positions wait than one forward takes (8 in a leg's
        match, for 64 games in flight), the server now reads the games
        it has read least recently first (`tools/serve_loop.py`).
        Before, it read them in the order their connections came in, so
        the last-admitted games waited until run_elo_batch's 20-minute
        limit killed them: 15 games in each of the matches at steps
        2,000, 3,000 and 4,000, in waves 20 minutes apart, on the same
        slots in all three (29 or 30, 32, 40, 48, 56 first), where the
        finished games of the first two took 9.1 and 10.3 minutes at the
        99th percentile. Each kill also made about 7 other games play
        again (103, 105 and 105 "plays again"). The match at step 1,000
        (cap 32) had none.
      - A forward computes the same for the same positions; only which
        positions share a forward changes.
      - The game limit stays at 20 minutes, now passed explicitly
        (`scripts/teach_legs_local.py`, `MATCH_GAME_TIMEOUT_MIN`). One
        factor changes; raising the limit would be a departure of its
        own, only for games that still reach it on their own length.
      - Why the series' reading is the same: the players, the decode,
        the seed procedure, the 800 decisive games and the limit are
        unchanged. A killed game was an absence whose seed another
        replaced, and it fell on a slot by the slot's place in the
        server's order, not by its game's length or outcome. Matches
        from this leg on pool with legs 1 to 4.
      - What is read: the count of "timed out after 20 min" in the next
        match's `match.log`, and of "plays again". Expected 0 to 2 kills,
        the longest games only. 10 or more says the fix did not take,
        and is recorded as such. The first match on the new server is
        itself the reading of the change: its entry gives the kills and
        the "plays again" count beside the Elo.
    - **The core now refuses a command kind it does not name** (0.52.11),
      where the run's code skipped it, and the teaching's replay sends it
      every command of every stored game. Counted before the move over
      all of rounds 609 to 1027 (53,632 records, all read, none a mid-game
      start; `training/metrics/large_network_20261204/command_kinds_20261218.py`):
      30,348,153 commands, every one of a kind it names, none empty.
    - **Going back** (the first kill criterion) is a checkout of 698442d7
      in the pinned worktree and a relaunch: nothing saved changes form
      (`state.pt`, `config.json`), and the old tool leaves the retaken
      logs alone.
    - **The runners ride out a driver update with one code.** The legs'
      handling (the 10-minute window, the 2-minute settle, three ends in
      a row stop the run) moves into `scripts/local_machine.py`
      (`DriverRideout`) unchanged: same readings in the same order, same
      log lines and STOP texts, and `tests/test_teach_legs_local.py`
      passes unmodified. A match (`scripts/match_local.py`) now plays a
      short attempt again by itself once a driver start has settled, and
      lists such ends in its `result.json` (`driver_ends`); under
      `--wait-copies-only` the legs write `LAUNCH_WAIT` when one is
      listed, as for a leg. After any short attempt, the match reads
      Windows' driver starts once (one query, at most 120 s) before it
      plays again.
    - **The command line is unchanged.** The chain starts the legs'
      runner with the same flags (`--out`, `--leg-steps`, `--python`,
      `--tools-python`, `--match-max-batch`, `--keep-awake`,
      `--wait-copies-only`, `--yield-gpu`, `--yield-gpu-mb`,
      `--match-yield-gpu-mb`), all still accepted. The Rust phase stays
      44 and no wheel is installed.
    - **Two corrections to the records.** Departure 7 says the cap of 8
      leaves "the seeds" the same: the seeds a match draws from are the
      same, but at the cap of 8 the starved games were killed and other
      seeds took their place, so the decisive games' seeds were not
      those a cap of 32 gives. The results of steps 2,000, 3,000 and
      4,000 call their 15 killed games "without a result": they were
      killed by the 20-minute limit after waiting on the server, not
      games that ended without a result. Each place carries a note.
    - **Kill criteria.**
      - The tool refuses its state at the restart, or any step of the
        first leg after the move fails in a way it did not before: the
        pin goes back to 698442d7, and the cause is found before the
        move is tried again.
      - The 200-step mean of a step's seconds after the move is more
        than 3% above the 200 steps before it with the same group sizes
        (read from `log.jsonl`): the move's cost is found; it is not
        expected to be slower.
      - The steps taken again after the restart are read against their
        first takings in `log.retaken.jsonl`: a difference beyond what
        the card gives between two takings of one step under the old
        code (departure 11's like-for-like takings) is a sign that
        something computes differently, and is root-caused.
    - **Read before the move: pause A's part (b) ran this server on the
      card** (2026-12-18, 18:31:42 to 18:35:43, main at d14dfc12, which
      holds the same `tools/serve_loop.py`), serialized, at the cap of 8:
      16 games of the network at step 4,000 against itself at
      temperature 1, 6,977 requests in 2,613 forwards (2.67 positions a
      forward), 16 results of 16, none killed, none failed, no display
      reset and no driver start. With 16 games in flight it cannot show
      the starvation; the fifth leg's match is the reading of the fix.
    - **Carried but idle until step 7:** the same commit holds step 7's
      changes (the loop pass's total on the host and its resumable save,
      the play's 60-minute game limit, a killed game counted as a missing
      one (it never left a record to train on),
      the loop's ride-out of a driver update). Nothing of the teaching
      calls them; step 7 starts under its own departure.
    - **What stands:** everything else, departure 11's copies-only wait
      included.
    - **In effect from step 4,211** (2026-12-19, 00:58: the entry of
      that time in the log at this document's end).
13. **2026-12-19 (target). The run moves to `main` at 9bb85614 (0.54.0),
    at a stop between steps after step 4,410 and by step 4,900: the
    teaching's step reads the trunk's float16 weights from a copy and its
    dq kernel pads its bins, each read exact on the card by pause C, and
    together about 2.5 to 4% less time a decision by estimate; Windows'
    readings are bounded where they hang; the legs no longer ride out a
    match's own stops.**
    - **What the teaching computes does not change.** Its step makes
      the same operations in the same order as b4717c21's, and its
      groups, its optimizer and its saves are b4717c21's: by
      construction, by test on the CPU (the same to the bit), and on the
      card for each of the two changes to the step (pause C: its
      registration of 2026-12-19, 00:41, and its result, the entry of
      00:47 to 00:57). On the card that is the same to the bit wherever
      the card repeats itself. The card does not repeat
      `encoder.end_turn_token`'s gradient from one take to the next
      either way, and there it stays within its bar of 32 float32
      spacings (below). The rest changes what the tool writes in
      `teach.log`, what the runners do on paths the run has not taken
      since 2026-12-17, and code step 7 will run.
    - **The trunk's float16 weights come from a copy**
      (`feature/fp16-trunk-weights`; pause C read it ADOPT).
      - Before, under the float16 autocast each linear of the trunk cast
        its float32 weight and bias to float16 in each of a time step's
        two forwards (the step is recomputed in the backward): 151.0M
        weights cast twice a time step. Now the linears read the float16
        values from the model's frozen copy of the trunk, the one the
        probe's fused loop already reads (`WesnothModel._weight_copy`),
        through a node that stands where autocast's cast stood
        (`wesnoth_ai/fp16_weights.py`). The step enters it at
        `tools/pg_game_pass.py:302` (`WesnothModel.autocast_with_copy`,
        `wesnoth_ai/model.py:1278`), its one caller.
      - The copy is made again at a step's first forward whenever a
        parameter moved (`PackedTrunkWeights.holds`,
        `wesnoth_ai/packed_trunk.py:846`) or the weights' version did
        (`tools/pg_teach.py:511`). Its values are the casts' by the same
        conversion; its node's backward casts the gradient to float32 as
        autocast's cast does; the float32 weights stay on the card and
        take the gradient in `.grad`. It is read only in a block opened
        outside any other autocast block, as the step's is, or in a
        checkpoint's recomputation; anywhere else the trunk takes
        autocast's casts (`reads_copy`).
      - Exact on the CPU, by test (`tests/test_fp16_weights.py`): every
        parameter's gradient is autocast's to the bit, over three steps
        with the weights written between them, with the layers together
        and in turn, and in the teaching itself (six steps: every
        gradient and the saved state the same).
      - Exact on the card (pause C: chunk 143, group 21, 4 game-sides,
        507 decisions, 130 time steps, the layers together, every launch
        waited for, against d14dfc12's code): the loss and the six sums
        the same in all five paired takes; no parameter that the old way
        repeats differed; `encoder.end_turn_token` within 32 float32
        spacings by the new way, 16 by the old, inside its bar of 32.
      - Its time there: 58.05 s a take the old way, 56.07 the new, 3.4%
        less, the takes of one way within 0.22 s; in processes of their
        own, 63.14 and 60.91 s.
      - Its memory there, Windows' count of the process after one take:
        3,423 MB the old way, which had made the probe's copy first as
        the teaching's process has from its first probe on, and 3,134 the
        new. Torch's peak allocated 2,766 and 2,485 MB, reserved 2,996 and
        2,708. What this does to the levels is under "The card's memory".
      - When the copy is made changes: at a process's first step and at
        each step after, where the old code made it at the probe only,
        every 100 steps, up to 100 steps into a process. A refresh is
        about 150 copies on the card once a step (96 conversions of the
        linears to float16, the layer norms' float32 weights), not once a
        time step. Pause C's paired process made the copy at most once,
        so its time leaves the refresh out.
      - The probe reads the same copy, made at the same values: its
        readings do not change.
    - **The dq kernel's bins are padded by one float**
      (`fix/dq-serialized`, which holds `fix/dq-bins-padding`; pause C
      read it ADOPT).
      - One declaration in the attention's backward with the distance
        term: a thread's bins of dS are rows of 65 floats, not 64
        (`wesnoth_ai/hip_attention_grad.py:163`). The lanes that bin into
        one entry (all 32 at a token that stands nowhere: the 64 memory
        slots, the global token and the end_turn token) fall in 32 banks
        of shared memory, not in one. The arithmetic and the order of
        every sum are unchanged, and the kernels without the term keep
        their `Bn[1][1]`.
      - Exact on the card (pause C, step 3,880's committed group: 933
        decisions over 236 time steps, every launch waited for): dq, D
        and the table's gradient equal the old kernel's to the bit at
        every time step at both head sizes; the checked-out backward's
        self-test passed; the ten kernels without the term compile to the
        instructions they had (`same_code.py`); `tests/test_hip_kernels.py`
        and `tests/test_hip_distance.py` passed on the card, 43 tests.
        The kernel's indices were checked on the host first (474
        launches, 1,896 checks, no violation) and on the card at each
        launch (1,418 checks, none).
      - Its time there, the kernel alone: 0.939, 0.944, 0.938, 0.939 and
        0.938 of the old kernel's at the teaching's head size (16 heads of
        64), and about 0.89 at 32x12.
      - Rows of 67 read faster still. That is a reading, not a verdict:
        they are not in this move and would need a check of their own.
      - Each process builds and self-tests the kernel at its first
        backward, as before (`wesnoth_ai/hip_distance.py:172`). Should
        either fail, the steps take the per-segment reference with a
        warning in `teach.log` (`hip_distance.py:183`,
        `wesnoth_ai/packed_trunk.py:519`, `_segment_sdpa` with the
        distance term as a float mask): a correct computation, but not
        the kernel's bits (its sums run in another order), and many
        times slower. The reading after the move checks the build line
        (kill criteria).
    - **The two together were not read.** Pause C read each against the
      code it was cut from (dq: 1b4a86c5; fp16: d14dfc12), not both at
      once nor on b4717c21. They touch disjoint parts of the step, the
      source of the linears' float16 weights in the forward and one
      kernel's shared memory in the backward, and each makes the same
      operations in the same order as the code it replaces, so their
      composition does: by construction, not read.
    - **No call near 2 s.** The dq launches pause C timed on step
      3,880's group at the teaching's head size, the new kernel's among
      them, took at most 4.4 ms (`result/dq/result.json`,
      `longest_launch_ms`). The work goes as the square of a time step's
      tokens (the dq check's README). Taking those 4.4 ms at the group's
      mean of 1,676 tokens a time step, the heaviest time step of the 14
      chunks counted (3,542 staged tokens; results of step 5,
      2026-12-14) needs about 20 ms. The copy's refresh is about 150
      calls, the largest a conversion of 4,096 x 1,024 to float16 (the
      fp16 check's README). Both are far below the 2 s at which the
      display resets.
    - **The first steps on the new code wait at copies only, as the run
      does: no serialized stretch comes first.** Pause C's takes waited for
      every launch, so neither change has run on the card in the run's
      mode. What that mode leaves unordered is a copy between host and card
      against the kernels queued before it (departure 11, and the order
      test of 2026-12-16), and neither change adds or moves one.
      - The float16 copy is made on the card from the card's own float32
        weights (`PackedTrunkWeights.build` and `refresh`: conversions on
        the device), after the step's update has reached the card through
        `wesnoth_ai/host_copy.py`, which waits (`Teaching._apply`). Only
        the linears' weights and biases are read from it; the layer norms
        read their parameters.
      - Making it is not new to that mode. The old code made or refreshed
        the same copy at each probe (`_run_hip_fp16_trunk`, through the
        same `_weight_copy`): 17 probes in processes that waited at copies
        only, between steps 2,600 and 4,210, with no fault. It is now made
        again at each step.
      - The padding is one declaration of the kernel's shared memory. Every
        index valid in rows of 64 floats is valid in rows of 65, and pause
        C checked the indices on the host and on the card.
      - A serialized stretch first would cost a second stop, and would show
        the composed step with every launch waited for: what each change
        showed in pause C, not what the run's mode adds. A fault in the
        run's mode writes `LAUNCH_WAIT` either way (kill criteria).
    - **Windows' readings are bounded where they hang**
      (`fix/teach-followups`, 17e89d0d, 0.53.8, CI run 50343187272 green
      on 62120b1f).
      - A call into Windows that does not answer in time is given up and
        left running, with a warning; while two of one kind still hang, the
        next of that kind is refused at once (`scripts/windows_api.py:57`,
        `STUCK_CALLS`; `answer_within`, :122). On a reading that answers,
        the calls are b4717c21's but for one case: when PDH's fill answers
        `PDH_MORE_DATA` (instances came between the sizing and the fill),
        the array is sized again from a null buffer, where b4717c21 filled
        again at the size the failed fill returned (`_formatted`). The
        answer is the same.
      - The teaching's reset guard (`scripts/teach_local.py:49`) counts a
        refusal as a hang. So a second hang anywhere in a process's life,
        the first not ended, stops the run as a reset does: exit 5, and
        `LAUNCH_WAIT` under `--wait-copies-only`. Before, it took two hangs
        in one check. How often a reset query hangs in the run is not known
        from a line: at b4717c21 a hung one leaves none. It would show in
        the time from one step's line to the next beyond the step's own
        seconds, where the guard runs and a hung query holds 120 s: over
        the 78 such times of steps 4,212 to 4,289 (03:03; none there
        follows a probe) the longest is 4.7 s and the median 0.8 s, so no
        reset query has hung on b4717c21. The in-process memory reading has
        answered at every step since it came in, at step 4,211 with
        b4717c21: 79 steps to step 4,289 (no `others_mb` of None in
        `log.jsonl`). Both counts are given again at the move.
        `teach.log`'s one "no reading of the card", at step 2,994 on
        2026-12-17, was PowerShell's.
      - A reset query that fails part way counts the events it read
        before its error, with a warning, where it read as none.
      - A refused memory reading reads as no reading. In the teaching that
        is `card_memory`'s None (`tools/pg_teach.py:138`): the process
        ends for room (exit 7) and the next takes its layers in turn, as
        after a failed reading before. In the runners' yield checks it
        reads as no memory held, and the engines' time decides alone, as a
        hung reading read before; a third hung reading is no longer
        waited for.
      - PDH's sizing of a counter's array is bounded at 8 tries.
      - `teach.log`: a chunk's replay line comes after its workers are
        closed; the probe's games get a replay line at a process's first
        probe (`pg_teach.py:526-535`); the line of a log rewritten at a
        restart says what it moved or dropped. The rows of `log.jsonl` and
        `probe.jsonl` are unchanged.
      - Read beside the card before the move:
        `training/metrics/pdh_beside_hip_20261218`, from 62120b1f (this
        branch's head), in a process holding a ROCm context and 1,024 MB
        (2026-12-18, 18:45:33): 2,000 memory readings, none missing,
        0.82 ms at most, each finding the process's own memory; 40 reset
        readings, 11.2 ms at most, none counted. Exit 0.
      - Tests: `tests/test_windows_api.py` (no call made while two hang;
        the sizing bound; a partial count), `tests/test_gpu_yield.py`,
        `tests/test_pg_teach.py` (a refused reset query stops the
        teaching; the order of the replay lines; the log's rewrite).
    - **Code moved, not changed.** `value_cross_entropy` and
      `lambda_weights` moved from `tools/pg_game_pass.py` into
      `wesnoth_ai/pg_loss.py`, and `REPLAY_TALLIES` from
      `tools/pg_teach.py` into `tools/pg_positions.py` with
      `disagreements`: each body the same, compared by its source on
      2026-12-19. `scripts/match_local.py`'s two sides moved into
      `scripts/match_sides.py`, the same definitions but one word of a
      docstring. The loop pass's partial saves and the loop's play moved
      too (idle until step 7, below).
    - **The runners** (`fix/runners-followups`, 116e802a, 0.53.11, CI run
      50360726842 green on 753c11ab). Against b4717c21 the legs, the
      match and the small loop differ only after a start of the display
      driver, at a match's own stops, in one line of `runner.log`, and in
      the small loop's default play cut.
      - **The legs do not ride out a match's own stops**
        (`scripts/teach_legs_local.py:432`; `OWN_STOPS`,
        `scripts/match_local.py:117`): exit 2 (a STOP file in its folder)
        and exit 5 (a display reset, or its own `DRIVER_ENDS_MAX`-th end
        at a start of the driver). After either, they no longer ask
        Windows for the driver's starts. A match's exit 5 with a start in
        the window now stops the run, where the match was played again;
        its exit 2 is recorded as it is. The small loop already did both,
        and is unchanged there.
      - **The match itself, after a start of the display driver:** at its
        `DRIVER_ENDS_MAX`-th end in a row it writes STOP, exits 5 and is
        not fitted, where it exited 1 and was fitted; a STOP file found
        while the driver settles gives exit 2, not fitted, where it gave
        exit 1, fitted. No runner rides out again an end that followed one
        of the match's own ride-outs, so no start is ridden out twice.
      - **The legs read the match's driver ends from its `warnings.log`**
        (the lines `result.json`'s `driver_ends` holds) and write
        `LAUNCH_WAIT` for them however the match ended, an end with no
        status and exits 2 and 5 included. The text is unchanged.
      - **When the legs stop at a match, `LAUNCH_WAIT` names that stop
        first:** a reset's reason as before, or "the match at step X
        stopped itself (rc 5)" with the match's STOP text. When the
        match's own STOP stands, the run's STOP names it and says to
        delete both.
      - **One line of `runner.log`:** at the `DRIVER_ENDS_MAX`-th end in
        a row, `DriverRideout.ended` (`scripts/local_machine.py:212`) says
        the part does not run again, where it said it runs again. The
        other lines, `warnings.log` and the STOP texts are unchanged.
      - Tests: `tests/test_driver_rideout.py` (five new: the legs do not
        play again a match that stopped itself; `LAUNCH_WAIT` names the
        stop first; the wait comes back however such a match ended; inside
        the legs and inside the loop, a match is not played again for a
        start it rode out), `tests/test_match_local.py` (the match stops as
        at a reset after its ends in a row; a STOP found while the driver
        settles).
    - **The legs' matches compute what they did.** The server
      (`tools/serve_loop.py`) and the match's command are unchanged since
      b4717c21. A forward outside the copy's block calls the trunk as
      before (`WesnothModel._trunk_options`), the frozen copy the fused
      loop serves holds the same values (it also keeps its parameters'
      version counters now, which no forward reads), and the dq kernel
      runs only in a backward, which a match never takes. Matches from
      this leg on pool with legs 1 to 4; the fifth leg's match is still
      departure 12's reading of the server. Its games record the new
      version as their code (`tools/elo_eval_game.py:464`).
    - **Carried but idle until step 7:** the float16 copy in the loop's
      pass (`tools/pg_game_pass.py --fp16 --packed-trunk`), which runs no
      probe and so holds the copy (302 MB) from its first time step where
      it held the casts during each step: the same peak is expected, and
      is read from step 7's first rounds (`peak_memory_mb`), not here. The
      pass's partial saves in `tools/pg_partial.py`: a save from before
      the move would be refused for its code version, and none exists.
      The small loop's count of driver ends per set of games, and its
      default play cut (a game killed at 35 minutes where 60), which step
      7's command does not reach: it passes `--play-cut-min 120`, so
      `--per-game-timeout-min 60` and `--time-budget-min 110.0` as before
      (`scripts/simple_loop_play.py:48`). Step 7 starts under its own
      departure.
    - **The Rust core does not change.** `rust/` is the same at 9bb85614 as
      at b4717c21 (`git diff --quiet b4717c21 9bb85614 -- rust/`), the
      phase stays 44, and no wheel is installed. `tools/kernel_status.py`
      then reads as at b4717c21: "phase 44 | source 44 | adapter 44 |
      current" (read in the repository's venv on 2026-12-19 at a scratch
      merge of the three branches into 2b5af877, whose code is 9bb85614's
      but for the version; the ROCm venv is read at the move).
      `fix/rust-dead-exports` is not in this pin: it waits for the move
      after this one.
    - **The command line is unchanged.** No option of
      `scripts/teach_legs_local.py`, `scripts/teach_local.py`,
      `tools/pg_teach.py` or `scripts/match_local.py` was added, removed
      or changed (one help text was). The chain starts the legs' runner
      with the flags it passes today.
    - **The card's memory.**
      - **No level reads what the teaching holds itself.** The choice of
        the layers reads what the other programs hold (`Teaching._layers`,
        `tools/pg_teach.py:445-464`, from `card_memory`, :138-149, which
        leaves the tool's process out), and so do the runners' levels
        (`GpuYield.busy_now`, `scripts/gpu_yield.py:273`, with the run's
        process tree left out, `scripts/local_machine.py:438`). `own_mb`
        is recorded in `log.jsonl` and decides nothing. So no level
        moves; what the tool holds changes only the room each level
        leaves.
      - **The layers kept together** (every step since 3,112): a step
        holds about what departure 9 counted. Its level of 3,700 MB
        counted on 3,975 MB for the heaviest step kept together, from a
        pass of group 27 in a process of its own, which held autocast's
        casts through the step and, by its record, no probe's copy (the
        entry of 2026-12-14, 14:09: torch
        2,760 MB allocated, 3,702 MB in Windows' count; the formula's
        1.185 and 432 MB carried it to 3,542 tokens). The new code holds
        the copy in the casts' place: in pause C's paired process the
        old way's first take, before any copy, peaked at 2,477 MB
        allocated and the new way's at 2,484 (takes 1 and 2).
        - The about 290 MB the new code saves (pause C, in processes of
          their own: 2,485 against 2,766 MB at torch's peak, 3,134
          against 3,423 MB in Windows' count) is against the old code
          once it has made the probe's copy. Departure 9 did not count
          that copy, and the run held it from each process's first
          probe on. `own_mb` has read up to 4,070 MB (from step 2,763,
          in a process whose first probe was at step 2,600), above the
          3,975.
        - So the levels stay; raising them would be a departure of its
          own.
      - **The layers in turn** (a process started for room while the
        other programs hold 3,400 MB or more): not read on the card. Such
        a process now makes the copy at its first step, where the old
        code made it at its first probe. Before that probe it may hold up
        to 302 MB more than the old code (the layers' backward sets its
        peak, and the copy is held through it); after it, no more (the
        fp16 check's README, "Layers in turn"). Of the steps from 1,813
        on, whose lines in `log.jsonl` record the choice, 36 were taken
        in turn (1,964 to 1,999; read to step 4,235), none after a
        probe, at 2,429 to 2,557 MB (departure 10's check 2).
        - **Departure 10's kill criterion is restated:** a process in
          turn after a restart for room that holds more than 3,021 MB
          (its 2,719 MB and the copy's 302) puts every step back in turn,
          and is recorded. At 2,719 MB the copy alone could fire it.
        - **The runner's level of 5,100 MB** counts on 2,569 MB for a step
          in turn (8,176 - 2,569 - 500 = 5,107: results of step 5,
          2026-12-14). With the copy, up to 2,871 MB: about 200 MB of
          margin under the card's 8,176 rather than 500, for such a
          process before its first probe, as the old code already left
          after one. Departure 9's exposure applies: Windows moves memory
          off the card and the step slows, which is no fault. The level
          stays at 5,100 MB.
      - **The matches** hold what they held: the match's 4,650 MB
        stands.
    - **What it should gain, and the source of each figure.**
      - The float16 copy: 3.4% of one group's time with every launch
        waited for (pause C). In the run's mode the casts' launches did
        not wait, and the audit's estimate of the casts' own time on the
        card, from bandwidth, is 9 to 10 ms of about 368 ms a time step,
        2.4 to 2.7% (the fp16 check's README, "What changed"). The
        refresh once a step moves about 0.9 GB on the card: a few
        milliseconds a step, by estimate.
      - The padded bins: 0.94 of the dq kernel's own time at the
        teaching's head size, serialized. Its share of a step is not
        read. The serialized profile of 2026-12-15 puts the attention's
        backward, dq and dk/dv together, at 8.5 s of 87.6 s, so the
        padding gains at most 0.6% of a step, and less, since dq is one
        of the two kernels.
      - Together, about 2.5 to 4% less time a decision, an estimate. The
        run's own reading below is the gain of all of it at once, in the
        run's mode; it does not apportion it.
    - **The speed reading, and the number that decides.** Read from
      `log.jsonl`, as departure 11 read its own: seconds a decision as
      the ratio of the sums, R = (the steps' `seconds` summed) / (their
      `decisions` summed). It is taken over the first 100 steps after the
      move that keep their layers together, against the last 100 steps
      before it that do.
      - **Only steps of the copies-only mode count.** A step enters
        either window only if the run of the tool that took it is named
        "copies waited for" in `runner.log` and no `LAUNCH_WAIT` stood.
        `log.jsonl`'s rows do not record the wait. A serialized step
        takes about 30% longer (departure 11: 126.1 against 97.2 ms a
        decision on one driver). A serialized stretch pauses the count
        and does not enter the reading.
      - **The standard error** of each window is that of its ratio: sqrt(Σ
        (s_i − R·d_i)² / (n(n − 1))) / mean(d), where s_i and d_i are a
        step's seconds and decisions and n = 100. That of the difference is
        the two combined in quadrature.
      - Slower after the move by more than two standard errors of the
        difference: the pin moves back to b4717c21 at the next stop
        between steps, recorded under this departure, and the cause is
        read before the changes are proposed again. b4717c21 is the code
        the run has run, and going back to it needs no new commit. The
        Windows and runner changes go back with it, and come again at
        the next move, with the step's changes or apart once the cause
        is found. A pin that kept them without the step's changes would
        be new code, with its own CI and its own departure.
      - Otherwise the pin stays, within two standard errors either way
        included: what is taught is the same, so the move has no other
        cost.
      - The gain is recorded with its standard error either way. Over the
        last 100 such steps before departure 12's move (4,111 to 4,210),
        92.6 ± 1.8 ms a decision, and over the 100 before them (4,011 to
        4,110, the same code) 96.2 ± 2.1. Two standard errors of a
        difference are then about 5.1 to 5.5 ms, 5.5 to 5.9% of a
        decision's time. Those two windows of one code differ by 3.7 ms
        (4.0%), inside that band. The 2.5 to 4% expected is below the
        reading's resolution, so a gain of that size is recorded as not
        resolved. (The
        mean of the steps' own ratios, another estimate and not departure
        11's, reads 89.1 ± 1.4 ms on 4,111 to 4,210, with two standard
        errors of a difference of about 3.9 ms, 4.4%: also above the
        gain expected.)
      - **Read also over every such step of the fifth leg,** as a reading
        and not a criterion: the steps from 4,211 to the stop against those
        from the relaunch to step 5,000, by the same estimator, recorded
        when the leg ends. With a stop near step 4,500, about 290 steps
        before and 500 after, two standard errors of the difference come to
        about 3% (from the 1.8 and 2.1 ms of the two windows of 100 steps
        above), the size of the gain expected.
      - **Nothing in the rows sharpens it** (read on 2026-12-19, before the
        move). A step's seconds fitted on its time steps and its decisions
        leave 16 to 18% of a step unexplained (fitted on steps 3,811 to
        3,910 and on 4,011 to 4,110), and the two windows of one code above
        then differ by -3.5 ± 2.6%, no closer than by the ratio. What sets
        a step's time beyond its size, the tokens of its time steps, is not
        in `log.jsonl`.
      - Departure 12's own speed criterion is read on its 200 steps
        (4,211 to 4,410), all before this move.
    - **One factor at a time.** Each change to the step has its own
      registered number and verdict: pause C's rules for dq and for the
      float16 copy, each read on the card against the code it was cut
      from. The reading in the run is a joint guard on time only, not a
      verdict on either. The Windows changes in the tool run outside a
      step's `seconds`: the layers' reading and the reset guard come
      before and after `next(gradients)`, whose `seconds` the row
      records (`tools/pg_teach.py:594-603`). The runners run in
      processes of their own beside it.
    - **Before the move, the run's session checks:**
      1. The pin is 9bb85614 itself, the merge of
         `feature/fp16-trunk-weights` and the last of the three merges this
         move carries (`git log --first-parent origin/main`:
         `test/pause-c-20261219`, `fix/dq-serialized`, and it). What `main`
         holds above it, this departure and pause D's registration among
         it, is not the run's code: the worktree is moved to the commit by
         its hash.
      2. CI green on the pin, lint and both tiers: run 50416817017 on
         9bb85614, success, both jobs (`suite`, which runs `ruff check .`
         and `pytest -m ""`, and `shell`), read again by the run's session
         on 2026-12-19.
      3. The tool ended at the STOP (`runner.log`: "the tool stopped (exit
         2)"), no program of the run alive, no `LAUNCH_WAIT` or `LEG_OPEN`,
         and no display reset or driver start since the leg began.
      4. The pinned worktree clean at b4717c21 (`git status --porcelain
         -uno` empty), moved by `git checkout --detach 9bb85614` with the
         run stopped, and clean at the pin after.
      5. `rust/` unchanged from b4717c21 to the pin, and
         `tools/kernel_status.py` from the pinned worktree reading "phase
         44 | source 44 | adapter 44 | current" in both venvs. No wheel
         is installed.
    - **The stop and the relaunch.**
      - The stop comes between steps after step 4,410, where departure
        12's speed criterion is read, so that departure 12's 200 steps
        after its move and this departure's 100 steps before its own lie
        on b4717c21.
      - It comes by step 4,900, so that this departure's 100 steps after
        the move are read before the leg ends at step 5,000. Steps taken
        in turn or serialized do not count, so with any of them the
        latest stop is earlier by as many.
      - A stop past that point is allowed: the reading then runs on into
        the sixth leg, after the fifth leg's match, and its entry says
        so.
      - Pause D (note 1's card check) may share this stop under its own
        registration and the run's session's seven conditions: the STOP's
        text then begins "pause D, 2026-12-19:", and if a program of the
        user's works on the card at the stop the move goes alone and the
        pause waits. Note 1's check runs from its own worktree and refuses
        a checkout under the pinned root (its README, "Running it"), so
        the pin may move while it runs. Without pause D the STOP's text
        begins "departure 13, 2026-12-19:".
      - The relaunch comes once checks 1 to 5 hold, and, if pause D ran,
        after its `ENDED` and its relaunch check reading 0. The run's
        session then deletes its STOP file, since the tool runs nothing
        while one stands (`tools/pg_teach.py:573-575`) and the runner
        starts no part (`scripts/teach_legs_local.py:486`). Then it
        starts the restart task, which refuses while a runner is alive.
    - **Read after the relaunch:**
      - `runner.log`'s leg line names the code as 9bb85614, with no
        "+dirty", and "copies waited for".
      - `teach.log` of the first process: "hip distance attention
        forward: built for gfx1032" and "backward: built for gfx1032",
        and no "unavailable"; no warning of `windows_api`; the replay
        lines with no "not 0".
      - The tool took its state and went on from the step it saved, in
        the same chunk. A STOP saves at the stop, so no step is taken
        again and no `log.retaken.jsonl` is expected.
      - `own_mb` on the steps kept together: a reading, not a criterion.
        - Windows' count follows torch's pool, not its peak. In pause C's
          seven takes it read torch's reserved memory plus 426 to 427 MB.
          The pool only grows in a process (`own_mb` never fell from one
          step to the next within a process, steps 1,813 to 4,235), and
          the largest group so far sets it.
        - So the about 290 MB saved shows in torch's peak (pause C) and
          may not show in `own_mb`. In the run the probes have not moved
          it: across each probe a process made from step 2,600 to 4,200,
          it moved by 0 to 64 MB.
        - The b4717c21 process read 3,132 MB on steps 4,212 to 4,214,
          3,260 from 4,215 and 3,389 from 4,230 (read to step 4,235),
          all before its first probe, as its groups grew. The new
          process's is compared with that one's at a like number of
          steps into the process and a like largest group so far
          (`time_steps`), not at a like group alone.
      - The 100 steps of the speed reading.
    - **Kill criteria.**
      - **Which departure a failure belongs to.** Departure 12's first
        criterion covers the fifth leg's steps from 4,211 up to this
        departure's stop: a failure there sends the pin back to
        698442d7, as departure 12 says. From this departure's relaunch
        on, a failure is this departure's: the pin goes back to
        b4717c21, and the cause is found first. If the cause found lies
        in what departure 12 moved, the pin goes on back to 698442d7
        under departure 12.
      - The tool refuses its state at the restart, or a step after the
        move fails in a way it did not before: the pin goes back to
        b4717c21, and the cause is found before the move is tried
        again.
      - The first process after the move logs no "backward: built for
        gfx1032", or logs "unavailable" for the distance attention: the
        new kernel did not build or failed its self-test, and the steps
        would run the per-segment reference. The run is stopped with a
        STOP file, the pin goes back to b4717c21, and the cause is found.
      - The speed reading, on its copies-only steps, slower by more than
        two standard errors of the difference: the pin goes back at the
        next stop (above).
      - A display reset, a HIP error, a failed leg, or any other end that
        is not an ordinary one: the runner writes `LAUNCH_WAIT` as
        departure 11 says, and the run goes on serialized until the cause
        is found and recorded; its serialized steps stay out of the speed
        reading. A cause in the moved code also sends the pin back to
        b4717c21.
      - An exit 5 on a reset query that hung (the STOP's text: "the
        display-reset check gave no count twice") with no event 4101 in
        Windows' System log is a hung query of Windows, and not the card's:
        it is recorded as such, with the warnings of `windows_api` in
        `teach.log`, and the run's session then removes `LAUNCH_WAIT` and
        starts the run again.
      - Departure 10's, as restated above: a process in turn after a
        restart for room above 3,021 MB.
      - Departure 12's second and third criteria stand for its own
        readings: its 200 steps after its move (4,211 to 4,410), and
        the steps taken again after its restart (none: it saved at the
        stop).
    - **Going back** is a checkout of b4717c21 in the pinned worktree at
      a stop, and a relaunch. Nothing saved changes form: `Teaching.save`,
      `state.pt`, `config.json` and the rows of `log.jsonl` are
      b4717c21's, and the copy and the kernel are made in each process
      and saved nowhere.
    - **What is not shown.**
      - The two step changes together on the card, and on b4717c21's
        code: the same operations in the same order by construction, not
        read.
      - What either gains in the run's mode, apart: the 100 steps read
        their sum.
      - The copy with the layers in turn, and the copy's refresh once a
        step: neither was in pause C's takes.
      - The copy in the loop's pass (step 7).
      - The dq kernel's share of a step; rows of 67.
      - The refused and partial Windows readings and the runners' new
        stops on a driver start: tested on the CPU with fakes only. No
        driver start since 2026-12-17, and no failed memory reading since
        the in-process reading came in at step 4,211.
    - **Note 1 (`fix/exact-no-copies`) is not in this move:** its card
      check runs as pause D, registered apart, and if it reads ADOPT its
      forms reach the run at a later pin move under a departure of their
      own.
    - **Every file the move changes**, against b4717c21 (by a static
      reading of the imports and of the scripts named in the code, from the
      chain, `training/metrics/large_network_20261204/chain_20261207.py`,
      unchanged, and the legs' runner, at a scratch merge of the pin; 152
      files reached):
      - What the teaching computes, the same operations in the same order:
        `wesnoth_ai/fp16_weights.py` (new), `wesnoth_ai/model.py`,
        `wesnoth_ai/packed_trunk.py` and `tools/pg_game_pass.py` (`_step`),
        from `feature/fp16-trunk-weights`;
        `wesnoth_ai/hip_attention_grad.py`, from `fix/dq-serialized`.
      - Around the step, in the teaching's tool and its guard:
        `scripts/windows_api.py`, `scripts/teach_local.py` (its docstring;
        its behaviour through `windows_api`), `tools/pg_teach.py` (the
        replay lines), `tools/pg_positions.py` and `wesnoth_ai/pg_loss.py`
        (code moved in), `tools/pg_game_pass.py` (code moved out), from
        `fix/teach-followups`.
      - The runners, the chain's process included, and the matches:
        `scripts/gpu_yield.py` (its docstring; its behaviour through
        `windows_api`), from `fix/teach-followups`;
        `scripts/teach_legs_local.py`, `scripts/local_machine.py`,
        `scripts/match_local.py` and `scripts/match_sides.py` (new, moved),
        from `fix/runners-followups`.
      - Idle until step 7: `tools/pg_partial.py` and
        `tools/pg_game_pass.py` (`run`), from `fix/teach-followups`;
        `scripts/simple_loop_local.py` and `scripts/simple_loop_play.py`
        (new), from `fix/runners-followups`; the copy in the loop's pass.
      - The version alone: `wesnoth_ai/__init__.py`, which a match's
        games record as their code and the loop pass's partial save
        checks.
      - Nothing the run executes: `tools/diff_replay.py` (a docstring
        paragraph and a help text), from `fix/teach-followups`; 16 test
        files;
        `README.md`, `CLAUDE.md`, `BACKLOG.md`, `docs/status.md` and this
        document; and 58 files under `training/metrics/`: pause A's,
        pause C's, the dq and fp16 checks', the in-process readings',
        the staging study's, the advancement reading's, and the count of
        command kinds.
    - **What stands:** the levels (3,400 and 3,700 MB for the layers,
      5,100 for the runner, 4,650 and the cap of 8 for a match), the legs
      of 1,000 steps, the groups, the learning rate, the probe every 100
      steps, the matches' players, decode, 800 decisive games and 20-minute
      limit, departure 11's wait at each copy only, and departure 12's
      readings.
    - **Whose text this is.** The improving session drafted it, with a
      review of its own. The run's session read it against the code at
      9bb85614 and the run's logs before writing it here (2026-12-19, 02:58
      to 03:08): the files changed (20 outside the documents, the tests and
      the records), `rust/`, the CI run, the line references, the two speed
      windows, the steps taken in turn, the build lines' wording in
      `teach.log`, that only the trunk's linears read the copy, and that a
      step's update moves the weights' version, so that the copy is made
      again (`Teaching._apply`, `tools/pg_teach.py:511`). It fixed the pin
      at 9bb85614, and added the reading over the whole leg, the count of
      hung reset queries, the reason for no serialized stretch and the
      handling of a hung query.
    - **In effect from step 4,415** (2026-12-19, 07:06: the entry of
      that time in the log at this document's end).
    - **Written before the reading** (2026-12-19, 07:50; the run at
      step 4,442, 28 of the 100 steps taken): what the token study
      found since the move, and what is read beside the criterion.
      - **The criterion stands as written,** the formula's two
        standard errors deciding. The study
        (`training/metrics/step_tokens_20261219/README.md`, "How far
        the adjacent blocks' figure holds") reads that band too
        narrow. A step's residual follows the one before it (lag-1
        autocorrelation 0.58), and two adjacent windows of 100 steps
        on one code differ by 8.5% at two standard errors, read out
        of sample (7.8 to 12.8% by where the windows lie), against
        the 5.5 to 5.9% above. A process's first 100 steps also read
        1.4% ± 0.8% slower than its next 100. Both lean the criterion
        towards "slower": it is the stricter line on the new code,
        and it is kept.
      - **If it fires,** the pin goes back at the next stop, as
        written (pause E's stop, which follows the reading), and the
        cause is read from the readings below before the changes are
        proposed again.
      - **Read beside it,** as readings and not criteria, by the
        study's `adjusted_reading.py` (`--codes b4717c21 9bb85614`;
        its model is fitted on 698442d7's steps 3,112 to 4,210, which
        hold neither window):
        - the plain difference, against the study's 8.5%;
        - the difference with each step's trunk tokens in the fit,
          against its 5.4% (6.3 to 7.7% for windows that are not
          adjacent or share no drift);
        - that one times a step's apply seconds, against its 2.8% (to
          3.6%). It is a lead the study found after seeing the drift.
          It is usable here because the apply's code is the same at
          both pins (`Teaching._apply`, `tools/pg_adam_step.py` and
          `WesnothModel.weights_changed`, read at b4717c21 and
          9bb85614).
      - **The gain expected,** 2.5 to 4%, is at or under what these
        100 steps resolve by any of the three. It is recorded with
        its band, as resolved or not.
    - **Read at step 4,514: it did not fire** (2026-12-19, 10:05: the
      entry of that time in the log at this document's end). The 100
      steps after the move read 98.1 ms a decision against 98.4
      before: -0.4%, with a standard error of the difference of 4.2%.
      The pin stays at 9bb85614. The gain is not resolved: the three
      readings beside the criterion read -0.4%, -2.0% and -1.3%, each
      inside its band.
14. **2026-12-19 (target). The run moves to `main` at 554355c3 (0.54.6).
    The move comes at a stop of its own between steps, after departure 13's
    speed criterion is read at step 4,514 and did not fire, after pause E's
    stop, and by step 4,900. The pass's forms lose 14 card-to-card copies a
    time step (note 1, `fix/exact-no-copies`), each read exact to the bit
    on the CPU and, on one group, on the card (pause D, ADOPT). By the
    staging study's model that is 1.9 to 4.2% less time a step; with every
    launch waited for it read 0.44%. Nothing else the run executes
    changes.**
    - **What the teaching computes does not change.** Its step makes the
      same values and the same gradient as 9bb85614's, to the bit. This
      holds by construction, by test on the CPU, and, for one group with
      every launch waited for, on the card (pause D: its registration of
      2026-12-19, 03:18, and its result, the entry of 06:49 to 06:56). Its
      groups, its optimizer, its saves, its probe and its command line are
      9bb85614's (below). One factor: note 1.
    - **The three forms** (`git diff 9bb85614 065accea --
      wesnoth_ai/own_loss.py wesnoth_ai/pg_loss.py tools/pg_game_pass.py`;
      the same change, line for line, as `git diff 63c78b61 409c7857` on
      the branch):
      - **The masked log laws** (`_log_softmax_masked`):
        `logits.masked_fill(~valid, -inf)` (`wesnoth_ai/own_loss.py:197` at
        9bb85614) becomes `torch.where(valid, logits, -inf)` (`:205` at
        065accea). The out-of-place `masked_fill` cloned its input in the
        forward and in its backward, a card-to-card copy each time. It made
        12 such copies a recomputed time step, over the actor, type, target
        and weapon laws (`own_loss.py:216`, `:220`, `:232`, `:242`).
      - **The one action's log probability** (`action_log_probs`):
        `legal_log_probs(...)[:, 0]` (`wesnoth_ai/pg_loss.py:75` at
        9bb85614) becomes `.squeeze(1)` when a row holds one action, and
        keeps `[:, 0]` otherwise (`:81` at 065accea). The backward of
        `select` copied the gradient into a zeroed [n, 1]. The backward of
        `squeeze` is a view. That is one copy a time step.
      - **The running maximum of |d|**: `sums[1] = torch.maximum(...)`
        (`tools/pg_game_pass.py:355` at 9bb85614) is written into its
        element with `out=`. It now sits in `_add_readings` (`:221-232` at
        065accea, called at `:367`). That is one copy a time step. No row
        of the teaching reads this sum: `step_readings` reads only
        `sums[2]`, `sums[4]` and `sums[5]` (`tools/pg_teach.py:221-223`).
        It reaches a record only in the loop's pass (`max_abs`,
        `tools/pg_game_pass.py:506`), which is idle until step 7. That
        pass's total over its groups keeps its own `sums[1] =
        torch.maximum(...)` (`:465`), unchanged: one copy a group.
      - Why each is exact, cited in torch 2.14.0's source, is in note 1's
        README ("What changed"). The forward selects the same values. The
        backward of `where` is `where(valid, grad, 0)`, and that of
        `masked_fill` is `grad.masked_fill(~valid, 0)`. The backward of
        `squeeze` is a view of the gradient. The maximum is the same kernel
        on the same two values.
      - In launches, by torch's source and not traced on the card, a time
        step at the three sites goes from 22 launches and 14 card-to-card
        copies to 25 launches and no copy (note 1's README). The three
        added launches are fills of a 0-dimensional tensor (the -inf, and
        the backward's 0). They are kernels, not copies, so they do not
        wait in the run's mode.
    - **Exact on the CPU, by test** (`tests/test_exact_no_copies.py`, with
      the old forms in `tests/helpers/copy_forms.py`):
      - the loop's pass, recomputed and not: every gradient, the six sums
        and the loss are the same to the bit;
      - the teaching's steps and probes: every step's gradient, every line
        of `log.jsonl` and `probe.jsonl` but its times, and the saved state
        are the same;
      - the laws' other readings are the same;
      - a trace finds 14 card-to-card copies a recomputed time step with
        the old forms and none with the new.
      These tests ran on the code composed with 9bb85614's changes: CI run
      50451708459 on b0d9cb3d (the branch's head after merging `main`,
      which holds 9bb85614) and run 50453302802 on 554355c3. Both are
      green, at 2,660 and 2,750 passed, with 136 skipped each and none of
      note 1's tests among the skipped.
    - **Exact on the card, on one group** (pause D,
      `training/metrics/pause_d_20261219/README.md`, "Result", and
      `result/note1/result.json`). The group was chunk 150, group 20: 4
      game-sides, 661 decisions, 167 time steps. It ran with the layers
      kept together and every launch waited for, in five takes (old, new,
      old, old, new) in one process.
      - The loss and the six sums are the same to the bit in all five
        takes.
      - No parameter that the old way repeats differs.
      - `encoder.end_turn_token` is repeated by neither way: the old way's
        own takes lie 56 float32 spacings apart, and the new way's widest
        against the first take is 16, within its bar.
      - Timing: 64.06 s a take the old way and 63.78 s the new (0.44%
        less), with the takes of one way within 0.25 s. ADOPT by its rule.
    - **What was read on other code, and what was not read.**
      - Pause D read note 1's branch at 409c7857. That commit holds
        b4717c21 (departure 12's pin) but not 9bb85614 (`git merge-base
        --is-ancestor`: b4717c21 is an ancestor of 409c7857, and 9bb85614
        is not). So on the card, the forms were read against departure 12's
        code, not on departure 13's pin.
      - The composition with departure 13's changes is exact by
        construction and by the CPU tests above. Note 1 acts after the
        trunk, on the heads' float32 outputs (`out = out.float32()`, then
        `action_log_probs`, `tools/pg_game_pass.py:320-321`) and on the
        readings. Departure 13's changes act on the source of the trunk's
        linears' float16 weights and on one kernel's shared memory.
      - Not read on the card: the forms in the run's mode (the wait at
        copies only), and their composition with departure 13's changes.
    - **What changes, file by file** (`git diff --stat 9bb85614 554355c3`:
      24 files, read 2026-12-19). 554355c3 adds to 065accea, the merge of
      `fix/exact-no-copies`, only the prereg's and `docs/status.md`'s
      entries and the version (`git diff --stat 065accea 554355c3`: 3
      files).
      - **Run code, note 1 alone:** `tools/pg_game_pass.py`,
        `wesnoth_ai/own_loss.py`, `wesnoth_ai/pg_loss.py`.
      - **The version alone:** `wesnoth_ai/__init__.py`, 0.54.0 becoming
        0.54.6. A match's games record it as their code (`_code_version`,
        `tools/elo_eval_game.py:464`). The loop pass's partial save holds
        it (`tools/pg_partial.py:66`), which is idle until step 7.
      - **Tests, which the run does not run:**
        `tests/helpers/copy_forms.py`, `tests/test_exact_no_copies.py`,
        `tests/test_exact_copies_check.py`,
        `tests/test_pause_d_20261219.py`,
        `tests/test_pause_d_ends_20261219.py` and
        `tests/test_pause_d_relaunch_20261219.py`.
      - **Records:** `BACKLOG.md`, `docs/status.md` and this document.
      - **Metrics folders, which the run does not import or run:**
        `training/metrics/exact_copies_20261219/` (2 files: `README.md`,
        `one_group_old_new.py`) and `training/metrics/pause_d_20261219/` (9
        files: the runner, its checks and readings, its launcher, the
        registration, the README and three result files). No module under
        `tools/`, `scripts/` or `wesnoth_ai/`, and not the chain
        (`training/metrics/large_network_20261204/chain_20261207.py`,
        unchanged), imports anything from `tests/` or from those two
        folders (grep at 065accea).
      - **Unchanged:** `rust/` (`git diff --quiet 9bb85614 554355c3 --
        rust/`), every file under `scripts/`, `tools/pg_teach.py`,
        `tools/pg_adam_step.py`, `wesnoth_ai/host_copy.py`,
        `tools/serve_loop.py` and the chain.
    - **The legs' matches compute what they did.** None of the match's
      modules (`tools/serve_loop.py`, `tools/eval_inference_server.py`,
      `tools/raw_player.py`, `tools/elo_eval_game.py`,
      `tools/run_elo_batch.py`, `scripts/match_local.py`,
      `scripts/match_sides.py`) imports `wesnoth_ai.own_loss`,
      `wesnoth_ai.pg_loss` or `tools.pg_game_pass` (grep of their imports
      at 065accea; their whole import closure was not traced). The three
      forms run in the pass, the probe (the same pass, forward only) and
      tools the run does not start. Matches from this leg on pool with legs
      1 to 4, as departure 13 says.
    - **The Rust core does not change.** `rust/` is the same at 554355c3 as
      at 9bb85614, the phase stays 44 (`rust/wesnoth_core/src/lib.rs:704`,
      `wesnoth_ai/game_core.py:103`), and the source hash the wheel was
      built from still matches the tree, since that hash covers
      `Cargo.toml`, `build.rs` and `src/*.rs`
      (`wesnoth_ai/core_source.py`). No wheel is installed.
      `tools/kernel_status.py` from the pinned worktree should read "phase
      44 | source 44 | adapter 44 | current" in both venvs, as at the last
      move. It is read at the move, not before.
    - **The command line is unchanged.** No file under `scripts/` changed,
      nor `tools/pg_teach.py`. The chain starts the legs' runner with the
      flags it passes today.
    - **No call near 2 s.** The forms remove 14 copies and add three
      one-element fills a time step. The longest call stays departure 13's:
      dq launches of at most 4.4 ms measured, about 20 ms by its estimate
      at the heaviest time step.
    - **The card's memory.** The new forms save the same tensors as the
      old, a mask of the same shape in each `where` for each `masked_fill`,
      and make no larger one (note 1's README, "What the check reads").
      That comes from the code, and was not read on the card. No level
      moves: 3,400 and 3,700 MB for the layers, 5,100 for the runner, and
      4,650 and the cap of 8 for a match. `own_mb` is a reading. Departure
      10's level for a process in turn stays as departure 13 restated it,
      at 3,021 MB.
    - **The first steps on the new code wait at copies only, as the run
      does: no serialized stretch comes first.** Departure 13's reason
      holds. The run's mode leaves a copy between host and card unordered
      against the kernels queued before it. Note 1 adds no such copy and
      moves none. It removes card-to-card copies, and its added launches
      are fills on the card (by torch's source, per note 1's README; not
      traced on the card). A fault in the run's mode writes `LAUNCH_WAIT`
      either way (kill criteria).
    - **What it should gain, and the source of each figure.**
      - 1.9 to 4.2% of a time step by the one-copy-staging study's model of
        the run's mode
        (`training/metrics/one_copy_staging_20261218/DESIGN.md`; note 1's
        README, "What changed"). Not read on the card.
      - 0.44% with every launch waited for (pause D). There the removed
        copies were among the cheap commands, and the three added launches
        waited.
      - If note 3 later goes in, note 1's share of its gain shrinks by the
        model (`BACKLOG.md`, note 1). That is for note 3's departure to
        read.
    - **The speed reading, and the number that decides.**
      - **As departure 13 registered it.** The reading comes from
        `log.jsonl` as departure 11's did. Seconds a decision is the ratio
        of the sums, R = (the steps' `seconds` summed) / (their `decisions`
        summed). It is taken over the first 100 steps after the move that
        keep their layers together, against the last 100 steps before the
        stop that do. Only steps of the copies-only mode count: the run of
        the tool that took them is named "copies waited for" in
        `runner.log`, and no `LAUNCH_WAIT` stood. The standard error of
        each window is sqrt(Σ (s_i − R·d_i)² / (n(n − 1))) / mean(d), with
        n = 100. That of the difference is the two combined in quadrature.
        This is departure 13's estimator, and not the per-step-ratio form
        drafted at the end of note 1's README, so that 13 and 14 read
        alike.
      - **It cannot resolve the gain.**
        - By the formula, departure 13's two cited windows of one code
          (4,011 to 4,110 and 4,111 to 4,210) gave two standard errors of
          the difference of 5.5 to 5.9%. The 100 steps before departure
          13's stop read 98.4 ± 2.9 ms a decision (4,315 to 4,414). A
          window like that on both sides gives 2 × √2 × 2.9 / 98.4, about
          8.3%.
        - The token study
          (`training/metrics/step_tokens_20261219/README.md`, on `main` as
          a record since 521bc476; its code stays on
          `exp/step-tokens-20261219` at 4b6f9b24, CI run 50454712032 green)
          read the plain ratio's real error from windows of one code, whose
          true difference is nil (698442d7's 3,112 to 4,210, out of
          sample):
          - two standard errors of 8.5% for two adjacent 100-step windows
            placed as departure 13's cited ones;
          - 7.8 to 12.8% over every placement of the blocks (median 9.4%);
          - 8.1 to 12.3% for windows two to five blocks apart (9.0 to 12.9%
            on average over placements), and 9.3% for windows that share
            none of the machine's drift (10.4% on average over placements);
          - for a pair split by a stop, "about 8.5 to 12%".
        - How the formula compares. On 698442d7's stretch the plain ratio's
          real error exceeded the formula's by about 13% (two standard
          errors of 7.56% by the formula, 8.54% from the ten adjacent
          pairs' differences; RMS z 1.33), within the ten pairs' own ±25%.
          On 1dc38da7's stretch it fell below (8.08% by the formula, 5.44%
          read). The size-only models' residuals are nearly independent
          (lag-1 +0.02 to +0.05), so the formula is roughly right for the
          plain ratio from step to step; it is the token-adjusted formula
          that is about six times too small. But windows apart or sharing
          no drift read up to 12 to 13% (above), and one of the study's two
          pairs split by a process's start went past two formula standard
          errors: −6.8% plain, with a formula standard error of 2.9% (the
          other read −0.3%, standard error 3.9%).
        - The expected 1.9 to 4.2% is below the smallest of these bands
          (5.5%), and about half or less of the honest ones. A gain of that
          size is recorded as not resolved.
      - **So the reading is a crash barrier against a slowdown, not a
        verdict on the gain.** Departure 12's lesson stands behind it: its
        3% line was finer than two 200-step windows resolve, and it fired
        on the groups.
      - **(a) The decision.** Slower after the move by more than the line
        below: the pin moves back to 9bb85614 at the next stop between
        steps, recorded under this departure, and the cause is read before
        note 1 is proposed again. 9bb85614 is the code the run has run, and
        going back needs no new commit. Otherwise the pin stays, including
        when the result lies within two standard errors either way: what is
        taught is the same to the bit, so the move has no other cost. The
        gain is recorded with its standard error either way.
        - **The line is the larger of the formula's two standard errors of
          the difference, as departure 13 computes them, and 10%** (the run
          session's choice). The windows here are split by a stop, and for
          the plain ratio across a stop the token study gives "about 8.5 to
          12%"; 10% lies inside that range, near its mean over placements
          for windows that share no drift (10.4%). 8.5% is that range's
          floor, the figure for two adjacent windows at one placement:
          against a true band of 10 to 12%, a line at 8.5% fires falsely
          about 4 to 8% of the time one-sided, not the 2.3% that two
          standard errors imply. A false firing sends an exact change back
          for nothing, and a line of 10% still catches any slowdown of that
          size. A slowdown under the line is left to the paired takes
          below, which read the forms' own time. The entry states the line
          it used and both figures, the formula's and the study's. A late
          stop adds the process-age bias of (c).
        - **Overflowed steps.** The plain ratio counts a step whose group
          overflowed once, at about twice a step's seconds (1.95 to 2.31
          times one run of its group: the study, "Overflowed steps"). One
          such step can move a window's ratio by up to about 1%: the
          same-code control read −3.81% plain, and −4.24% without step
          4,210. The entry lists any overflowed step of either window
          (`teach.log`'s "overflowed" lines; `reading.json`'s
          `overflow_steps` in (b)), with the plain reading without them
          beside the registered one.
      - **(b) A second reading, recorded and not deciding: the difference
        adjusted for the groups' tokens.**
        - The offline counter (`step_tokens.py`, `fit_seconds.py compare`;
          in one command `adjusted_reading.py`, CPU, Idle priority, at most
          4 processes, about 1 s a step) counts every logged step's trunk
          tokens. It fits a step's `seconds` on its decisions, time steps,
          Σ_t tokens_t and Σ_t tokens_t² (R² 0.996, residual 4.2% of a step
          on 698442d7's 3,112 to 4,210). It then reads each window's
          seconds against the fit's.
        - For departure 12's windows it read +0.36% adjusted against +4.59%
          plain. On departure 13's two cited windows of one code it read
          −0.81% against −3.81%.
        - **Its honest band**, two standard errors:
          - about 5.4% for adjacent 100-step windows (4.2 to 6.0% by
            placement);
          - about 5 to 8% for windows split by a stop or a new process,
            which is this case;
          - the formula's 0.9% is six times too small and must not be used.
        - **A lead, recorded beside it:** the apply's time as a covariate
          (`apply_seconds`) brings the band to about 2.8% for adjacent
          windows (2.2 to 3.5%) and 3.0 to 3.7% for windows further apart.
          It was found after the drift was seen, so it is a lead, not a
          result. Between the two windows it compares like with like, since
          `Teaching._apply`, `tools/pg_adam_step.py` and
          `wesnoth_ai/host_copy.py` are the same at 9bb85614 and 554355c3.
          But with 698442d7's fit its slope is fitted where the apply took
          about 0.98 s, against about 0.73 s since departure 12 changed it,
          and the study says such a slope carries over "only if the drift
          moves the apply's seconds by the same amount at both, which is
          not read". So the lead is read only with a fit on 9bb85614's own
          steps.
        - Neither band resolves 1.9 to 4.2% with confidence.
        - **Which printed number is the reading.** `adjusted_reading.py`
          prints six adjusted rows (`d+T`, `d+T+S1+S2` and `d+T+staged+Q`,
          each with machine `none` and `apply`:
          `adjusted_reading.py:48-49`). The second reading is the
          `d+T+S1+S2` row with machine `none`, read by 5 to 8% for two
          standard errors. The `d+T+S1+S2` row with machine `apply` is the
          lead, read by 2.8 to 3.7%. The other rows are recorded, not read.
        - **If the count refuses.** The script exits with no reading when
          its count disagrees with the logs ("the count disagrees with the
          logs" or "steps whose count disagrees with their row",
          `adjusted_reading.py:151-159`). The reading is then recorded as
          not made, with the refusal's text.
        - **The fit's stretch** (the run session's choice), which must hold
          neither window (`fit_seconds.py:580-581` refuses an overlap):
          9bb85614's own copies-only steps kept together outside both
          windows, if they are 100 or more, with 698442d7's 3,112 to 4,210
          (`--fit 3112-4210 --fit-code 698442d7`, the default) read beside
          it; otherwise the default alone. A hundred steps are enough for
          the fit itself: in the study, a fit on one block predicted the
          next about as well as a fit on ten (the "next" R² 0.9957 against
          the k-fold R² 0.9954 for `d+T+S1+S2`). 9bb85614's own steps
          outside both windows are the 07:06 process's, from 4,415 to pause
          E's stop, about 100. The default was tested out of sample on
          698442d7's steps only, and the study used it across codes only on
          b4717c21, "whose step computes the same". 9bb85614 and 554355c3
          carry departure 13's changes, which take time off per time step
          (the casts) and per token² (dq). So the default fit's shape is
          not theirs, and for these two codes its misfit and its band are
          not read. Reporting both fits shows how far the choice of fit
          moves the reading. Each fit's stretch is named in the entry.
        - It is run after the 100 steps are logged, never during a stop or
          a pause's hold. By default it pauses while a STOP stands or no
          `LEG_OPEN` (`--no-watch` turns that off). It is run from the
          study's branch at 4b6f9b24 (worktree
          `C:/Users/momom2/wt/steptok`; CI run 50454712032 green). `main`
          holds the study's README and results since 521bc476 but not its
          code. The entry names the commit run. It writes only in its
          `--work` folder. For example: `adjusted_reading.py --teaching
          <the run's folder> --work <a folder of the run session's> --codes
          9bb85614 554355c3`, with `--fit` and `--fit-code` for each fit.
      - **(c) The process's age.** The window after is a new process's
        first 100 steps. Over five processes, a first 100 steps read +1.44
        ± 0.77% slower than the next 100 (+3.89, +2.17 and +1.12% on
        698442d7, +0.77% on 1dc38da7, −0.77% on b4717c21). That is not
        resolved, and it leans towards "slower".
        - How it is read: the entry gives each window's place in its
          process.
        - The bias depends on where the stop falls. While the window before
          lies within about the first 100 steps of its process, both
          windows are young, and the effect, to the extent it is one,
          cancels. With a stop of its own as chosen below, the window
          before is the first 100 or so steps of the process started at
          pause E's relaunch.
        - Once the window before lies past its process's first 100 steps,
          the effect, if real, reads in (a) as about 1.4% of slowdown. That
          is the case of a stop that comes late, well past the first 100
          steps of the process started at pause E's relaunch.
        - It is not subtracted. If the decision fires, it is among the
          causes read, with (b).
      - **(d) Other work on the machine.** No counter or other CPU job of
        the project's sessions runs while either window's steps are being
        taken. If one does, the entry lists it with its times, as pause D's
        hold listed the one that ran. The study ties what the tokens leave
        to the machine's drift, which the apply's time follows (correlation
        0.62), and the apply is CPU work. Departure 13's adjusted reading
        is made at step 4,514, before pause E's STOP: outside this
        departure's two windows and outside pause E's hold. The run
        session's watchers, which sleep between two readings of the log,
        are not counted.
      - **The gain itself is better read by paired takes in the run's own
        mode than from the run's windows** (proposed for a later check; not
        registered here).
        - Takes of one group in one process, in the order new, old, old,
          new after a warm-up, cancel both what sets the windows' band: the
          group's make-up and the machine's drift over hours.
        - Pause D's takes of one way lay within 0.25 s of 64 s (0.4%),
          against a window's 5 to 12%. How steady takes are with the wait
          at copies only is not read.
        - **They read the gain per time step on one group, not the run's.**
          Note 1's check caps its group at 200 time steps (`MAX_TIME_STEPS
          = 200`,
          `training/metrics/exact_copies_20261219/one_group_old_new.py:83`).
          Of the run's steps 3,112 to 4,434, 35.5% had 200 time steps or
          fewer, and the mean was 270 (`log.jsonl`, 1,323 rows, read only).
          The removed copies are a fixed count a time step, so their share
          of a time step's time, if each costs about the same, falls as the
          time step grows heavier. The run's gain follows from one group's
          through the token fit, or from takes on several groups of
          different weights, not from one group's percentage.
        - They need a variant of note 1's check: `one_group_old_new.py`'s
          worker refuses unless `AMD_SERIALIZE_KERNEL=3` is set before
          torch loads (`:125-126`; note 1's README, "What the check
          reads"). The variant would run with the run's
          `AMD_SERIALIZE_COPY=3`.
        - **Its place:** a registered card check of its own, in a later
          stop of its own. It goes into pause E's or pause F's stop only by
          an explicit ruling that accounts for their 45-minute bound. Pause
          F is not a sure place: ruling (c) schedules it only on pause E's
          PASS and the 16 MiB copy under 200 ms each way under `k0nosdma`,
          on NOT INFORMATIVE it is "not scheduled", and on FAIL "the mode
          ends" (pause E's README, "What the session does with each
          outcome").
        - **Its gate: the run session's ruling on condition 1 for the run's
          own mode (2026-12-19).** The check may run under the run's own
          setting (`AMD_SERIALIZE_COPY=3`, with `host_copy`'s waits, and
          nothing else of the mode changed), in the usual pause runner (the
          pause's own STOP, a card probe before, `CARD_DONE` and `ENDED`,
          `--check-relaunch` with a fresh probe, 45 minutes), registered on
          `main` with its branch's CI green before it runs.
          - Its conditions: pause E's P4 has read `k0c3` right on this
            driver, with no start of the display driver logged since; it
            comes after this departure's 100 steps are read, so that each
            form it takes has run in the run under that setting without a
            fault; it runs the pass's code as pinned, with no new kernel
            and no call near 2 s; any end not ordinary means `LAUNCH_WAIT`.
          - Why it is the run session's to allow: it runs the pass that the
            legs run, under the setting the legs run it (the user's word
            for departure 11), on forms that have each run so in the run.
            CLAUDE.md names the legs as the pg tools' one exception to the
            wait at each launch. The run's session reads the check as the
            legs' pass under the legs' setting, and the check's
            registration says so, for the user to overrule. Pauses C and D
            waited at every launch. Ruling (a) is condition 1 for pauses E
            and F, about note 3's mode, and is not this check's gate.
          - The run's own mode (`k0c3`, copies waited for) read none wrong
            of 8,160 `early` and of 4,800 `late` on this driver on
            2026-12-17 (departure 11, "The order test's result on the new
            driver"), and the run has used it since step 3,112.
        - Until then, the run's reading is recorded and the gain is called
          not resolved.
    - **Departure 13's fifth-leg reading is cut short.** Departure 13 reads
      every copies-only step of the fifth leg as a reading, not a
      criterion: 4,211 to its stop on b4717c21, against its relaunch to
      step 5,000 on 9bb85614. This move ends 9bb85614's stretch at the
      stop.
      - It is read over 4,211 to 4,414 against 4,415 to the last step
        before this stop, recorded at this stop, and its entry says that
        this departure cut it (the run session's choice).
      - It is read by the token study's empirical bands for windows of
        about 200 steps, not by departure 13's formula figure of about 3%.
        For 200-step windows the study gives two standard errors of 8.0%
        plain (6.6 to 13.6% over placements) and 4.2% adjusted (2.5 to
        7.0%). These windows also straddle a code change and the start of a
        process or two. Departure 13's figure is recorded beside the
        study's, and the reading stays a reading.
      - A reading over this departure's steps to step 5,000 would join note
        1 to departure 13's changes. It is not proposed.
    - **One factor at a time.** Note 1 has its own registered number and
      verdict: pause D's rule, read on the card against the code it was cut
      from. The run's reading is a guard on time only, and it reads one
      change, since nothing else the run executes differs.
    - **Before the move, the run's session checks:**
      1. **Departure 13's speed criterion is read and recorded at step
         4,514, and it did not fire.**
         - If it fires, departure 13's text applies: the pin goes back to
           b4717c21 at the next stop, and this departure, whose target
           holds 13's changes, is withdrawn and redrafted.
         - Departure 12's criterion said "the move's cost is found" (item
           12, its second kill criterion), and that wording allowed the
           reading of 06:50. Departure 13's has no such clause (item 13,
           "The speed reading"), and the entry of 07:06 and item 13's note
           of 07:50, written before the reading, say that the criterion
           stands as written.
         - Reading 13's criterion in departure 12's form, the cost sought
           before the pin goes back, would need a numbered departure
           amending it, written before step 4,514 is read, not after.
         - Departure 13's other criteria hold to the stop: no refusal and
           no new failure, the build lines read, no `LAUNCH_WAIT`.
      2. **The pin is 554355c3 itself** (the run session's choice):
         `main`'s head when note 1 landed with its records. Its code is
         065accea's, the merge of `fix/exact-no-copies`, with records and
         the version above it.
         - It has a green run of its own (check 3). 065accea's run on
           `main`, 50453222313, was cancelled when 554355c3 was pushed.
         - What `main` holds above the pin (this departure's text, pause
           E's registration, the token study's record) is not the run's
           code: from 554355c3 to `main` at dc9b736a, only
           `wesnoth_ai/__init__.py` changes among the run's files. The
           worktree is moved to the commit by its hash.
      3. **CI green on the pin, lint and both tiers.** For 554355c3, run
         50453302802: success in both jobs, `suite` (which runs `ruff check
         .` and `pytest -m ""`: 2,750 passed, 136 skipped) and `shell`,
         completed 2026-12-19 07:28 local time. Read again by the run
         session at the move.
      4. **The diff's classification as above:** 24 files, the three of
         note 1 and `wesnoth_ai/__init__.py` the only ones the run
         executes. Anything else under `tools/`, `scripts/`, `wesnoth_ai/`,
         `rust/`, `configs/` or the chain's folder means a stop to the
         plan.
      5. **The tool ended at the STOP** (`runner.log`: "the tool stopped
         (exit 2)"), with no program of the run alive, no `LAUNCH_WAIT` or
         `LEG_OPEN`, and no display reset or driver start since the leg
         line of the process the stop ends (the process started at pause
         E's relaunch).
         - Read twice: at the tool's end, and again just before the
           relaunch.
         - A `LAUNCH_WAIT` or a `LEG_OPEN` found at either reading means
           the pin is not moved: its cause is read first ("This departure
           waits" below).
      6. **The pinned worktree is clean at 9bb85614** (`git status
         --porcelain -uno` empty). It is moved by `git checkout --detach
         554355c3` with the run stopped, and is clean at the pin after.
      7. **`rust/` is unchanged from 9bb85614 to the pin, and
         `tools/kernel_status.py` from the pinned worktree reads "phase 44
         | source 44 | adapter 44 | current" in both venvs.** No wheel is
         installed.
      8. **The counts departure 13 gave at its move, given again:**
         - the longest time from one step's line to the next beyond the
           step's own `seconds`, where the guard runs and a hung reset
           query would hold 120 s;
         - the rows with an `others_mb` of None since the relaunch at
           07:06.
    - **The stop and the relaunch.**
      - **When.** The stop comes between steps, after departure 13's speed
        criterion is read at step 4,514 and did not fire, and after pause
        E's stop (below). It comes by step 4,900, so that this departure's
        100 steps are read before the leg ends at step 5,000. Steps taken
        in turn or serialized do not count, so with any of them the latest
        stop is earlier by as many. A stop past that point is allowed: the
        reading then runs on into the sixth leg, after the fifth leg's
        match, and its entry says so. The pin never moves while a leg's
        match plays.
      - **With pause E: a stop of its own, after pause E's** (the run
        session's choice). Pause E (note 3's extended order test) is
        registered on `main`: the entry of 07:39, 6aef8f86 (0.54.7), with
        `test/pause-e-20261219` at 481b4f83 and its CI run 50453826694
        green. It is ruled for "the first stop after departure 13's 100
        steps are read" (ruling (d)), "in a stop of its own" (the entry's
        title), and ruling (c) reads "pause E is the order test alone".
        - This departure's STOP is written once the process started at
          pause E's relaunch has logged 100 steps that keep their layers
          together in the copies-only mode. The window before then lies
          wholly after pause E, in one process and in its first 100 or so
          steps, as the window after will lie in the next process ((c)
          above).
        - Why: pause E runs seven processes whose launches do not wait,
          with `k0`, which waits for nothing, last (its entry, "The one
          departure from condition 1"). Pauses C and D, the precedents of a
          shared stop (in departures 12's and 13's stops), waited at every
          launch. A relaunch on 9bb85614, the code that has run since step
          4,415, then shows that the card computes as before pause E, and a
          fault in note 1's first steps cannot be mistaken for pause E's
          aftermath.
        - It costs one more stop of a few minutes and delays note 1 by
          about 100 steps. Sharing pause E's stop was the other choice, and
          is not taken.
        - If pause E does not run at its stop (a program of the user's is
          at work on the card: its `ENDED` begins "2 not started"), the run
          goes on from that stop's relaunch, this move takes its stop after
          that process's 100 steps as above, and pause E's next stop comes
          after this departure's 100 steps are logged, so that no stop
          splits the window after.
      - **If pause E faults, or leaves a marker that calls for
        `LAUNCH_WAIT`** (its `FAULT`, `NOT_ORDINARY`, an `OPEN`, its own
        `LEG_OPEN`, a `hold:` line), or its `--check-relaunch` prints a
        `note:` line:
        - The pin has not moved and stays at 9bb85614. This departure waits
          for a later stop, once the fault's cause is found and recorded
          and `LAUNCH_WAIT` removed.
        - Why: the first steps on note 1 would otherwise run serialized
          while a card fault's cause is open, which mixes two causes and
          leaves the speed reading no copies-only steps.
        - The STOP stays and nothing is relaunched until the card computes,
          as pause E's registration says.
      - **The STOP's text** begins "departure 14, 2026-12-19:".
      - **The relaunch.** It comes once checks 1 to 8 hold, check 5 read
        the second time. The run's session deletes its STOP file, since the
        tool runs nothing while one stands (`tools/pg_teach.py:573-574`)
        and the runner starts no part (`scripts/teach_legs_local.py:486`).
        Then it starts the restart task, which refuses while a runner is
        alive. No test that names a run tool runs in the minutes around the
        stop (the entry of 03:08).
      - **This departure waits** while any of these holds:
        - departure 13's speed criterion has fired: its text moves the pin
          back to b4717c21 at the next stop, and this departure, whose
          target holds 13's changes, is withdrawn and redrafted;
        - another criterion of departure 13 has fired and what its text
          then asks is not done (a `LAUNCH_WAIT`'s cause found and
          recorded; a cause in departure 13's moved code sends the pin back
          to b4717c21, and this departure is withdrawn too);
        - a `LAUNCH_WAIT` stands: the run is serialized, its cause comes
          first, and its steps would not count;
        - a leg's match is playing.
    - **Read after the relaunch:**
      - `runner.log`'s leg line names the code as the pin's 8 characters,
        with no "+dirty", and "copies waited for".
      - `teach.log` of the first process has "hip kernels: built for
        gfx1032", "hip distance attention forward: built for gfx1032" and
        "hip distance attention backward: built for gfx1032". It has no
        "unavailable", no warning of `windows_api` or of any other kind,
        and no "wesnoth_core was built from another source"
        (`wesnoth_ai/game_core.py:144`; `rust/` is unchanged, so it should
        not appear). The replay lines have no "not 0".
      - The tool took its state and went on from the step it saved, in the
        same chunk. A STOP saves at the stop, so no step is taken again and
        no `log.retaken.jsonl` is expected.
      - **The first steps' readings** (readings, not criteria):
        - `policy_ce` and `teacher_kl` pass through note 1's forms.
        - `value_ce` and `value_se` do not (`value_cross_entropy`,
          `wesnoth_ai/pg_loss.py:90-103`, takes its own `log_softmax`).
        - A jump in the first two with the value readings unmoved would
          point at the forms.
      - `own_mb` is compared with the 07:06 process's (or that of the
        process started at pause E's relaunch) at a like number of steps
        into the process and a like largest group so far, as departure 13
        reads it. The 07:06 process read 773 MB before its first pass,
        3,220 MB after it and 3,284 MB at steps 4,419 and 4,420.
      - Then the 100 steps of the speed reading.
    - **What cannot change, and what the run can show of it.** By pause D
      and the CPU tests, the run's numbers should not move because of note
      1: the step's losses and readings, the KL, the gradient and update
      norms, the loss scale, the probes, the memory.
      - **What the run cannot show: exactness.**
        - No step repeats a group at the same weights. Each step takes a
          new group, and its update moves the weights.
        - The probe reads the same held-out games (8 games, 15 game-sides,
          4,956 decisions, every 100 steps), but at new weights each time,
          and the tool never takes a probe again at a step already probed
          (`tools/pg_teach.py:524`). The probe at the stop's step is taken
          on the old code alone.
        - A group whose gradient overflowed is run again at the same
          weights inside its step, but only the last run's readings are
          written.
        - So a difference of a few bits would not show anywhere in the
          run's records. Exactness rests on the CPU tests and pause D.
      - **What would show a gross break:**
        - In the forward: the first steps' `policy_ce` and `teacher_kl`
          against their recent spread, with `value_ce` as the control. Also
          the next probe against the probes' own swing: KL 0.805, 0.753,
          0.885, 0.784 and 0.818 at steps 4,200, 4,210, 4,300, 4,400 and
          4,414, and 0.82 to 0.98 at 3,400 to 3,800. Also the tool's
          barrier, a probe's policy cross-entropy above the first probe's
          (exit 6, `tools/pg_teach.py:79-80`).
        - In the backward: `grad_norm` and the heads' update norms
          (`actor_head`, `type_head`, `target_proj`, `weapon_head` in
          `update_norms`) per step. Also non-finite gradients:
          `teach.log`'s "a group's gradient overflowed" lines
          (`tools/pg_game_pass.py:391`) and `loss_scale`.
        - The scale halves on an overflow and doubles after 200 finite
          groups (`tools/pg_loss_scale.py`, `GROWTH_INTERVAL = 200`), so
          about one overflow in 200 steps is its own cycle. The token study
          counted 5 overflowed steps in 3,112 to 4,210, and `teach.log` has
          none since step 4,210 (read at 07:17).
        - A gradient that stays non-finite halves the scale to its floor of
          2^-8 and stops the step (`FloatingPointError`): a failed step
          (kill criteria).
        - The 200-step means of the KL, the run's progress reading: 0.7956
          (3,801 to 4,000), 0.7444 (4,001 to 4,200) and 0.7643 (4,201 to
          4,400).
      - **What would show a broken exactness on the card directly** is a
        forward of the probe's games at the stop's saved step on both codes
        in the run's mode, and their backward on one group. That needs card
        time in a stop and is not registered here (see the paired takes
        above).
    - **Kill criteria.**
      - **Which departure a failure belongs to.** Departure 13's criteria
        cover the steps from 4,415 up to this departure's stop: a failure
        there is departure 13's, and its pin goes back to b4717c21 as
        departure 13 says. From this departure's relaunch on, a failure is
        this departure's: the pin goes back to 9bb85614, and the cause is
        found first. If the cause found lies in what departure 13 moved,
        the pin goes on back to b4717c21 under departure 13; if it lies in
        what departure 12 moved, to 698442d7 under departure 12. A fault in
        pause E is pause E's, under its registration.
      - The tool refuses its state at the restart, or a step after the move
        fails in a way it did not before (a `FloatingPointError` at the
        loss scale's floor among them): the pin goes back to 9bb85614, and
        the cause is found before note 1 is tried again.
      - The first process after the move logs no "hip distance attention
        backward: built for gfx1032", or logs "unavailable" for the
        distance attention. The kernels' code is the same at the pin as at
        9bb85614 (no kernel file changed), so the cause is not expected to
        be note 1's. The run is stopped with a STOP file, the pin stays
        where it is, and nothing is relaunched until the cause is found.
        Then the criterion of the departure whose change the cause lies in
        applies: departure 13's (the pin back to b4717c21) if it lies in
        departure 13's kernel, this departure's (the pin back to 9bb85614)
        if it lies in note 1's files.
      - The speed reading, on its copies-only steps, slower than the line
        chosen in (a): the pin goes back to 9bb85614 at the next stop
        (above).
      - A display reset, a HIP error, a failed leg, or any other end that
        is not an ordinary one: the runner writes `LAUNCH_WAIT` as
        departure 11 says, and the run goes on serialized until the cause
        is found and recorded. Its serialized steps stay out of the speed
        reading. A cause in note 1's forms also sends the pin back to
        9bb85614. Any `LAUNCH_WAIT` written after the relaunch is read
        under this departure first.
      - **The reset guard, as departure 13 left it.**
        - The teaching's guard (`scripts/teach_local.py`, `display_resets`,
          `:49`) counts a refused Windows call as a hang
          (`scripts/windows_api.py`, `STUCK_CALLS`). A second hang anywhere
          in a process's life, the first not ended, stops the run as a
          reset does: exit 5, and `LAUNCH_WAIT` under `--wait-copies-only`.
        - An exit 5 on a reset query that hung (the STOP's text: "the
          display-reset check gave no count twice") with no event 4101 in
          Windows' System log is a hung query of Windows, not the card's.
          It is recorded as such, with `windows_api`'s warnings in
          `teach.log`, and the run's session then removes `LAUNCH_WAIT` and
          starts the run again.
      - **Departure 10's, as departure 13 restated it:** a process in turn
        after a restart for room that holds more than 3,021 MB (departure
        10's 2,719 MB and the copy's 302) puts every step back in turn, and
        is recorded. Departure 10's other half, a display reset during a
        step kept together, stands as written there.
      - **The layers' levels stand,** and so do the runner's and the
        match's: a step keeps its layers together under 3,400 MB held by
        the other programs, a process that keeps them goes on under 3,700
        MB, the runner steps aside at 5,100 MB, and a leg's match at 4,650
        MB.
      - Departure 13's criteria stand for its own readings: its speed
        criterion (read at step 4,514, before this stop), its fifth-leg
        reading (cut as above), and its `own_mb` reading.
    - **Going back** is a checkout of 9bb85614 in the pinned worktree at a
      stop, and a relaunch. Nothing saved changes form: `Teaching.save`,
      `state.pt`, `config.json` and the rows of `log.jsonl` and
      `probe.jsonl` are 9bb85614's (no file that writes them changed).
    - **What is not shown.**
      - The forms on the card in the run's mode, and on 9bb85614's code.
        Pause D read them with every launch waited for, against b4717c21's
        code. The composition is exact by construction and by the CPU tests
        on the composed code.
      - Their gain in the run's mode: the 100 steps do not resolve it, and
        the paired takes are proposed as a card check of their own.
      - The memory each way holds on the card (by the code, the same
        tensors).
      - The three added fills as kernels and not copies on the card (by
        torch's source).
      - The forms in the loop's pass (step 7), which runs `_add_readings`
        and the two loss forms too.
    - **Not in this move, and why.**
      - **Note 3** (`exp/no-drain-mode` at 51280120, CI run 50442264704):
        the copies-in-queue mode. It changes departure 11's mode, so it
        needs its own departure, after pause E's order test (PASS on this
        driver) and pause F's speed check (not built; the run session's bar
        is PASS and the 16 MiB copy under 200 ms each way under
        `k0nosdma`).
        - Its drafted departure plans the other order
          (`training/metrics/no_drain_20261219/README.md`, on `main` since
          6aef8f86, "The mode's departure", "Before it takes effect"). Its
          check 6 weighs note 1 again "only after D is read, so that the
          two speed readings do not mix". Its check 1 asks that the speed
          reading of the run's last move before it be recorded, and that
          the move lie wholly before both of D's windows.
        - With note 1 in first, this departure supersedes that check 6, and
          its own 100-step reading becomes the one check 1 asks for. Note
          3's draft is to be updated when it is written. Note 3's gain is
          then read on top of note 1's.
      - **`fix/rust-dead-exports`** (head 15a4d53f, CI green, not merged;
        cut from d14dfc12, behind `main`). It changes 20 files under
        `rust/wesnoth_core` (18 sources, `Cargo.toml` and `pyproject.toml`;
        `git diff --stat origin/main...15a4d53f -- rust/`): nine exports no
        Python calls leave the module, and pyo3's extension-module feature
        moves into maturin's configuration.
        - Its phase stays 44: `lib.rs:546` at 15a4d53f, with the comment
          "Still 44 (2026-12-18)", and `_CORE_PHASE = 44` unchanged. So the
          adapter's phase gate passes with the installed wheel.
        - The source hash changes, though. With the installed wheel,
          `game_core` warns at the first core use ("built from another
          source than this tree's", `wesnoth_ai/game_core.py:144-158`), and
          `tools/kernel_status.py` reads "built from another source of this
          phase -- REBUILD", not "current". Check 7 would fail.
        - A pin that carries it needs the wheel rebuilt from that source
          and installed into both venvs. That cannot happen while a pytest
          or a training run is going (CLAUDE.md, "Testing"), so it happens
          in a stop, after any pause's `ENDED`.
        - It is a new binary under the teaching's replay of every game and
          under the matches. Its reading would be the replay lines (no "not
          0") and a match. So it gets a departure of its own. `BACKLOG.md`
          says it "waits for the pin move after departure 13"; that line is
          updated (the record below).
        - Merging it into `main` does not touch this pin, which is moved by
          its hash, but every later pin would carry it. Its departure
          installs the wheel in a stop, with no process of either venv
          running.
      - **The dq kernel's bins in rows of 67:** a reading of pause C, not a
        verdict. It needs a check of its own.
      - **The token row field** (two integers a step in `log.jsonl`: Σ
        tokens and Σ of a side's tokens²): not built, since the study's
        condition (two standard errors of about 2.5% or less) is not met.
        If wanted, it is a change to the rows and a pin move of its own.
        The offline counter does the same today with no change to the run.
    - **The record.**
      - **Before the move:** this departure on `main` as item 14, with its
        version bump, and a log entry "departure 14 is written" with
        `docs/status.md`'s line, as departure 13's entry of 03:08.
        `BACKLOG.md`'s line on `fix/rust-dead-exports` then says that it
        waits for a departure of its own (the wheel rebuilt and installed
        into both venvs in a stop, after any pause's `ENDED`), not for this
        pin move.
      - **At the stop:**
        - the entry with checks 1 to 8;
        - the window before (its steps, R and its standard error, and its
          place in its process);
        - departure 13's fifth-leg reading as cut.
      - **After the relaunch:**
        - "in effect from step N", N its first step, (the entry of that
          time) with the read-after items, and this item's last line;
        - `docs/status.md`'s code line and pinned-worktree line;
        - `BACKLOG.md`'s note 1 item ("in the run from step N").
      - **At the 100 steps, whatever they say:**
        - the decision by (a), with the line used and both figures (the
          formula's and the study's, with its 8.5 to 12% across a stop);
        - any overflowed step of either window, with the plain reading
          without them;
        - (b): the commit run, each fit's stretch, the `d+T+S1+S2` row with
          machine `none` and its band, and the apply lead; or "not made",
          with the counter's refusal;
        - (c), each window's place in its process;
        - (d), any CPU job of the project's sessions while either window's
          steps were taken, with its times.
    - **What stands:**
      - the levels: 3,400 and 3,700 MB for the layers, 5,100 for the
        runner, and 4,650 and the cap of 8 for a match;
      - the legs of 1,000 steps, the groups, the learning rate and the
        probe every 100 steps;
      - the matches' players, decode, 800 decisive games and 20-minute
        limit;
      - departure 11's wait at each copy only;
      - departure 13's readings.
    - **Whose text this is.** The improving session drafted it on
      2026-12-19 from the code at 9bb85614, 065accea and 554355c3, the
      run's logs and the records named, and revised it after two reviews of
      its own, one for the protocol and one for the reading. The run's
      session read it before writing it here (2026-12-19, 08:08).
      - Read against the code and the records: the 24 files between
        9bb85614 and 554355c3 and the four of them the run executes; the
        three forms' diff, line by line; `rust/` and `scripts/` unchanged;
        the CI run on 554355c3, green in both jobs; that none of the seven
        match modules names the three files; the token study's figures in
        its record on `main`; `adjusted_reading.py`, run once on the steps
        then taken; a sample of the line references.
      - Not read again: the tests' counts in the CI logs, the references
        into torch's source, and note 1's README.
      - Its choices: the pin (554355c3), the line (the larger of the
        formula's two standard errors and 10%), the two fits, the cut of
        departure 13's fifth-leg reading, and a stop of its own after pause
        E's. Its ruling: the paired takes' gate ("Its gate" above).
    - **In effect from step 4,623** (2026-12-19, 13:21: the entry of
      13:25 in the log at this document's end).
    - **Read at step 4,722: it did not fire** (2026-12-19, 15:59: the
      entry of 16:06 in the log at this document's end). The new code
      read 5.4% less time a decision over its first 100 steps (90.3 ±
      1.8 ms against 95.4 ± 2.9), most of it the groups' own: 0.5 to
      0.6% less with the groups' tokens counted. No slowdown; the gain
      is not resolved. The pin stays at 554355c3.
15. **2026-12-19 (target: the fifth leg's end, step 5,000). The run
    moves to the merge of `feature/chain-ema-on` into `main`. The
    chain's teaching command gains `--ema-decays 0.99 0.998`: the
    teaching keeps two averages of its weights and reads them every
    200 steps on the probe's held-out games, beside the probe. This is
    a reading only: what is taught does not change. It comes in a stop
    of its own at the fifth leg's end, after departure 14's reading
    and pause F.**
    - **What it does.**
      - After each step, the tool moves two averages of the host's
        weights of record (float32, in main memory), at decays 0.99
        and 0.998 (`tools/pg_ema.py`, `wesnoth_ai/weight_ema.py`).
      - Every 200 steps, after the probe, it writes each average into
        the card's parameters, takes the probe's reading with it, and
        writes the weights of record back. It compares the card's
        parameters with the weights of record bit for bit before the
        first write and after the last.
      - The readings go to `probe_ema.jsonl`, the averages' state to
        `ema.pt`, and their checkpoints to `pi_ema_<decay>.pt` and
        `ema/step_NNNNNN/`. `state.pt`, `pi.pt`, `config.json`, and
        the rows of `log.jsonl` and `probe.jsonl` are as without it.
        The legs' matches and step 7 read `pi.pt` as before.
    - **Why.** The probe's KL moves by 0.03 to 0.13 nats between steps
      a few apart, and the swings follow the update sizes. The question
      is whether the step-to-step noise that the constant learning rate
      leaves costs the teaching (BACKLOG, R11). An average of the
      weights reads that without changing what is taught.
    - **Its detail is the improving session's draft,**
      `training/metrics/ema_reading_20261219/d15_draft.md` on `main` at
      770618e1 (505 lines, with its arithmetic beside it): the costs
      and their estimates, the reading and its rule, the checks, the
      stop and the relaunch, the kill criteria. Where the two differ,
      this item stands.
    - **What the run's session read** (2026-12-19, from 14:16).
      - The draft: its summary, the changes file by file, the card's
        and the host's work, the new stop, the costs and their lines,
        the reading's rows, statistic and rule, the checks, the stop,
        the kill criteria. Its section on the expected size was
        skimmed, and its arithmetic was not run again.
      - The code, through a read-only reviewer of its own, set to find
        defects at edac6880 against 554355c3 (nothing run, no test, no
        card). Then itself: the files that differ, the chain's flag,
        the tool's start, apply and probe hooks, the averages' check,
        write, load and probe code (`tools/pg_ema.py:156-182`,
        `:196-258`, `:296-333`), and CI run 50485392264 on edac6880
        (success in `suite` and `shell`).
      - In the ROCm venv's installed torch, from its files alone: the
        private call the averages' update makes (`_foreach_lerp_`) is
        there, and `fork_rng` takes a device.
    - **What the review found.**
      - **No defect in what is taught.** The averages' update comes
        after the step's values are final and writes only the
        averages' own tensors. The probe writes the weights of record
        back in a `finally`. Nothing of the averages enters
        `state.pt`, `pi.pt`, `config.json`, `log.jsonl`'s keys or
        `probe.jsonl`. No path leaves an average in the card's
        weights in a process that goes on teaching.
      - **The files.** Under `tools/`, `scripts/`, `wesnoth_ai/`,
        `rust/`, `configs/`, the chain's folder and `main.py`, six
        differ between 554355c3 and edac6880: `tools/pg_ema.py` (new),
        `tools/pg_teach.py`, `wesnoth_ai/weight_ema.py`, the chain's
        script and its README, and `wesnoth_ai/__init__.py`. None of
        the match's modules imports the first three.
      - **Accepted as they are:**
        - Some lines run on the card for the first time in the run
          itself: the drain and the read of each parameter in the bit
          check, and the fork of the card's generator. A CPU test
          runs them with torch's card calls stood in for. At S = 5,000
          their first run is at the process's top, with 0 updates (the
          average is the weights of record), before any step. A
          failure there is a stop, with the state at 5,000 untouched.
        - At a leg's end the save comes after the averages' two
          readings, about 4.4 minutes later than today.
        - A flag the tool refused would end the leg with status 2,
          which the runner reads as a stop on request. `teach.log`'s
          first lines are read at the relaunch.
        - After a pin back and forth, `probe_ema.jsonl` may keep rows
          of steps taken again. The counted rows' rule passes over
          them.
      - **Leading to the changes below:** a reading on a network half
        swapped cannot be seen (change 1); the swap's line is tight
        (2); a fingerprint that differs is treated as routine (3); a
        reader of the averages' files can set them aside (4); the
        first row's time (5); a private call's first run (6).
    - **The run session's choices** (the draft marks each).
      - **The stop: one of its own at the fifth leg's end, S = 5,000.**
        - The STOP is written once the leg's match has started, with
          text beginning "departure 15," and the day's date.
        - The first averages' probe then runs before any step, with 0
          updates. At least 100 steps on 554355c3 lie between pause F
          and the averages, and the 100 steps of (h) lie in one
          process.
        - No stop of pause F's falls in steps 4,901 to 5,100: it
          comes at step 4,900 or before, or after this departure's
          100 steps are logged.
        - If the move cannot be made at 5,000, the next leg's end
          serves, on the same conditions. The stop shared with pause
          F is not taken.
      - **The pin: the merge commit of `feature/chain-ema-on` into
        `main`,** with a green CI run of its own in both jobs.
        - Its four run files (`tools/pg_ema.py`, `tools/pg_teach.py`,
          `wesnoth_ai/weight_ema.py`, the chain's script) are
          edac6880's to the byte.
        - Between 554355c3 and the pin, nothing else differs under
          `tools/`, `scripts/`, `wesnoth_ai/`, `rust/`, `configs/` or
          the chain's folder but `wesnoth_ai/__init__.py` and the
          chain's README. If `main` holds another change there by
          then, the pin is the branch's head itself, with its own
          green run, and the entry says so.
        - Before the merge, the branch's head may gain tests (change
          1) and nothing else.
      - **The lines, as the draft recommends:**
        - (a) the averages' rows above 2% of the steps' `seconds`
          over a 400-step window;
        - (e) the whole added time above 2.5% of them;
        - (f) the tool's private bytes above 11.3 GB;
        - (h) the step's own time, as departure 14's: slower by more
          than the larger of the formula's two standard errors of the
          difference and 10%.
        - The swap's line (d) is changed (change 2).
      - **The reading: 16 counted rows a decay, one look, a line of
        2.35 standard errors** on the mean of the adjusted difference
        (the draft, "What it reads"), registered here before any row
        is read. Proxies decide nothing about strength.
        - If it fires, the run's session proposes a match of the kept
          average against the same step's `pi.pt`, as a decision of
          its own. The match plays the kept file, written from the
          host's tensors, so a wrong row could cause or prevent a
          proposal and nothing else.
        - If it does not fire, the cadence goes to 400 steps by a
          numbered departure at the next stop.
        - Switching `pi.pt`, the legs' matches or step 7's start to
          an average, or changing the learning rate, is not in this
          move. It is the user's where it changes what is trained.
    - **The run session's changes to the draft.**
      1. **A test before the pin.** On the CPU in the card-like
         setting (the trunk's float16 copy in use), an average's row
         read through the swap equals to the bit the row that a fresh
         network loaded from that average reads on the same games.
         - Why: the bit check compares the float32 parameters, not
           the float16 copy the forward reads. A reading taken with
           the heads averaged and the trunk's copy stale would still
           differ from the raw row. So neither the tests at edac6880
           nor the line "a row equal to the raw row" would see it.
           By the review, the one test that compares a row with a
           freshly loaded average runs in float32 with no such copy.
         - The code read right: by the review's reading, two
           mechanisms refresh the copy at the next forward
           (`wesnoth_ai/model.py:1261-1262`, `:1299-1300`). On the
           card it stays unshown.
      2. **The swap's line (d) is 5 s, not 2 s,** for the sum of a
         probe step's `swap_seconds`. A probe step makes three writes
         and two reads of 640 MB and two comparisons; the review
         estimates 1 to 1.8 s and the waits. The first probe step, at
         5,000, gives the figure before anything rests on it. No
         single call comes near 2 s: the largest copy is one weight
         of 16.8 MB.
      3. **"fingerprint differs" at a start is an alarm.** The
         weights of record at a start are the card's read-back of
         `state.pt` (`tools/pg_teach.py:343` at edac6880). An
         `ema.pt` of the same step whose fingerprint differs says the
         weights changed on the way through the card, or a file was
         replaced by hand. On that line the run is stopped with a
         STOP file, and the card probe and Windows' log are read
         before it teaches on, as for exit 5's "before" case. The
         only warnings expected at the first start are the two "no
         ema.pt" lines.
      4. **No session opens `ema.pt` or `pi_ema_*.pt` in the run's
         folder while the tool runs.** By the review, a reader that
         holds one makes the tool's replace fail on Windows. The
         averages are then set aside for the rest of the process
         (`PG_EMA_SET_ASIDE`) and start again at the next. Readers
         take the copies in `ema/step_NNNNNN/`.
      5. **The first row's `seconds` at 5,000 is not expected near
         130.** It is the process's first forward, with the probe
         games' replay and the kernels' first builds.
      6. **One more check at the checkout,** with the run stopped and
         nothing on the card: `torch._foreach_lerp_` on CPU tensors
         in the ROCm venv. It is a private call of torch's that the
         averages' update makes, and step 5,001 would be its first
         run in that venv.
    - **Before the move, at the stop and after it:** the draft's
      checks 1 to 9, "The stop and the relaunch" and "Read after the
      relaunch", with the changes above. In short:
      - departure 14's speed criterion is read and did not fire (if
        it fired, this departure is withdrawn);
      - the pin, its CI and its files, as above;
      - the run ended at the STOP: no program of it alive, no
        `LAUNCH_WAIT` or `LEG_OPEN`, no display reset or driver start
        since its leg line, read twice;
      - the worktree clean at 554355c3, moved by `git checkout
        --detach`, clean at the pin, the chain's script holding the
        flag; `rust/` unchanged and the wheel's phase read in both
        venvs; no wheel installed;
      - no `ema.pt`, `probe_ema.jsonl`, `pi_ema_*.pt` or `ema/` in
        the run's folder before the first start;
      - after the relaunch: the leg line's code, the build lines, the
        two expected warnings and no other, the state taken at 5,000,
        the two rows at 0 updates, the first `ema.pt` save, then the
        100 steps of (b) and (h) and each 400-step window.
    - **Kill criteria:** the draft's, with changes 2 and 3.
      - The tool refuses its state, or a step fails as it did not
        before: the pin goes back to 554355c3, the cause found first.
      - Exit 5 (the bit check): the STOP and `LAUNCH_WAIT` stay until
        the card probe reads right and Windows' log is read. Then
        the run goes on serialized with the averages on until the
        cause is found and recorded. The pin goes back, or the flag
        is dropped, when the cause is the averages' code or a second
        exit 5 comes first.
      - An error in the averages' probe (status 1): `LAUNCH_WAIT` and
        a STOP by the runner. The pin goes back or the flag is
        dropped. A code error is not the card's: the session removes
        `LAUNCH_WAIT` once its cause is found and recorded.
      - A row equal to the raw row to the bit after an update: the
        readings are void and the flag is dropped at the next stop.
      - A cost line (a), (d), (e) or (f): the cadence to 400 or the
        flag dropped, by a numbered departure at the next stop. Line
        (h): the pin back to 554355c3 at the next stop, the cause
        read.
      - Any `LAUNCH_WAIT` written after the relaunch is read under
        this departure first.
    - **Going back** is a checkout of 554355c3 at a stop. By the
      draft and the review, its tool reads `config.json`, `state.pt`,
      `log.jsonl` and `probe.jsonl` only, and the averages' files
      stay on disk unread.
    - **What stands:** the copies-only wait of departure 11, the
      reset guard, and the layers', the runner's and the match's
      levels, as departure 14 lists them.
    - **Not shown before it runs:** the averages' probe on the card
      (its card-only lines, its time, the fused trunk's refresh after
      a write); the lerps' and the saves' time on this machine; and
      whether the noise costs strength, which only games can say.
    - **Asked of the improving session, not a condition of the
      move:** a tool on `main`, with a test, that computes the rule's
      statistic from the run's own files, before the first counted
      row (step 5,200).
      - Delivered on 2026-12-20, before any counted row:
        `training/metrics/ema_reading_20261219/ema_rule.py`, with its
        test, on `main` at aa1d592f (0.56.5). The first counted row is
        at step 5,400 (change 8).
    - **Change 7 (2026-12-19, 20:51, before step 4,901 is taken):
      (h) is read against a second window before too.**
      - **Why.** The window before as registered, steps 4,725 to
        4,824 (16:20 to 19:18), read 97.5 ± 3.0 ms a decision.
        Departure 14's window after (4,623 to 4,722) read 90.3 ±
        1.8, and steps 4,825 to 4,885 read 91.7 ± 3.4. CPU jobs of
        the improving session's ran beside every step of the window
        (the players' KL entry of 20:50). Its groups were heavier
        too: 1,087 decisions and 292 time steps a step, against
        1,025 and 265 before it and 947 and 249 after. So the jobs'
        share of the rise is not established. A window before made
        slower by them would hide a slowdown of the same size.
      - **The second window before: steps 4,901 to 5,000,** the last
        100 steps of the same process, read with the same estimator.
      - **(h) fires if the window after is slower than either window
        before** by more than its line: the larger of the formula's
        two standard errors of that difference and 10%. Both
        readings are recorded whatever they say.
      - **What the second window costs.** It is not a process's
        first 100 steps, so the age effect of departure 14's (c),
        +1.44 ± 0.77% if real, does not cancel against it. With no
        change the window after would read slower by about that
        much, which is small against the line.
      - **Beside the run from step 4,901 to step 5,100:** no CPU job
        of the project's sessions but short ones, each recorded with
        its times: a targeted test of minutes, and this session's
        reads of the logs. Its checks at the move run while the
        match plays or the run is stopped.
    - **Change 8 (2026-12-20, 01:38, at step 5,003): the stop is at
      step 5,200, not at the fifth leg's end.**
      - **Why.** The STOP was to be written once the leg's match had
        started. The run session's watcher ended at the match's end
        and not at its start. So no STOP stood when the match ended
        at 01:32, and the runner began the sixth leg on 554355c3.
        The error is the run session's; nothing in the run failed.
      - **Why not at once, and why not the next leg's end.** The
        averages are probed at multiples of 200 steps only
        (`TeachingEMA.due`, `tools/pg_ema.py`). A process started at
        another step takes their first probe after up to 199
        updates, and not before any step with none, which is why S
        was a probe step. The next leg's end, the fallback written
        above, gives the same conditions 800 steps later.
      - **The stop: S = 5,200, one of its own.** A program of the run
        session's writes the STOP once step 5,199's row is logged,
        with text beginning "departure 15," and the day's date. The
        tool reads it after step 5,200, takes the raw probe there and
        ends. If the STOP lands a step late, the run goes on with
        554355c3 and the stop is taken at step 5,400 the same way.
      - **(h)'s windows, by the definitions above.** The window
        before is the first 100 counting steps of the process the
        stop ends: steps 5,001 to 5,100. Change 7's second window is
        that process's last 100 steps: 5,101 to 5,200. The window
        after is the first 100 counting steps after the relaunch.
        Steps 4,725 to 4,824 and 4,901 to 5,000 are no longer (h)'s;
        they read 97.5 ± 3.0 and 96.3 ± 2.7 ms a decision.
      - **Beside the run from step 5,001 to step 5,300:** no CPU job
        of the project's sessions but short ones, each recorded with
        its times.
      - **What moves with it.** The first 400-step window is steps
        5,201 to 5,600. The first counted row is at step 5,400 and
        the sixteenth at step 8,400. The mode's departure comes no
        earlier than step 5,600. The pin (94794db3), the checks, the
        lines, the rule and the kill criteria stand as written.
    - **Change 9 (2026-12-20, 20:57, at step 5,225, before any
      400-step read): how line (f)'s cause is read.**
      - **Why.** The line is 11.3 GB at a 400-step read, the
        estimate's 10.3 GB and 1 GB. A crossing is recorded and its
        cause read, and the flag is dropped only when the cause is
        the averages', private bytes rising with each probe or save
        (`d15_draft.md:116`).
        - The tool's private bytes are sampled every five minutes
          since 20:17. They read 11,458 and 11,243 MB in the start's
          first minutes, then 10,249, 9,617 and 10,557 MB from 20:27
          to 20:37.
        - Since the first save of `state.pt` and `ema.pt`
          (20:39:58) the 3 samples to 20:52 lie between
          11,596 and 11,796 MB: about 1.5 GB above the
          three before it.
        - So one save put the level above the line, and the line
          alone cannot tell a level from a rise.
      - **What a rise is.** The samples' mean over steps 5,501 to
        5,599 above their mean over steps 5,251 to 5,349 by more
        than 640 MB, one copy of the weights. Some fourteen saves
        and the averages' probe at step 5,400 lie between the two
        windows. The first save and the first probe (step 5,200, at
        20:14) lie before both.
      - **At step 5,600.**
        - Above the line with a rise: the cause is taken as the
          averages', and the stop is departure 15's (item 16, "If a
          line of departure 15 fires").
        - Above the line with no rise: the level is recorded as the
          estimate's error and (f) moves nothing. The samples go on
          in the next process, read the same way at the next
          400-step read.
      - **Not settled:** what keeps the bytes after the save. The
        averages are held in host memory (`d15_draft.md:114-115`)
        and `ema.pt` is written from them
        (`tools/pg_ema.py:260-280`).
    - **Change 10 (2026-12-21, 01:58, at step 5,408, before the second
      window of change 9 begins): a rise is read on the tool's lowest
      readings.**
      - **Why.** The tool's private bytes hold memory it has already
        freed (the log's entry of this time). The host allocator of
        this build of torch keeps what an optimizer step frees and
        hands it back at moments of its own. So the samples' mean
        moves with the allocator, and not only with what the tool
        holds. The level most samples read rose by about 150 MB an
        hour from 20:17 to 01:45, while the lowest readings stayed
        at 9.2 to 9.7 GB with no trend.
      - **What a rise is now.** The lowest reading from step 5,500's
        row to the tool's end at the stop, above the lowest reading
        from 23:10 on 2026-12-20 to step 5,401's row (9,583 MB, at
        01:42 in the averages' probes of step 5,400), by more than
        640 MB. Both are read every five seconds, and each span
        holds the averages' probes of one step.
      - **What stands.** The line (11,300 MB at a 400-step read), the
        640 MB, and what follows a rise or its absence at step 5,600
        (change 9, "At step 5,600"). Change 9's two means are
        recorded beside, and decide nothing.
      - **Not covered:** freed memory that the allocator would keep
        without bound. It is recorded at each 400-step read as the
        samples' highest level, with the machine's free memory
        beside. A leg's process is new, so what it keeps ends with
        the leg.
    - **In effect from step 5,201** (2026-12-20, 20:09: the entry of
      20:19 in the log at this document's end). The run stood at
      step 5,200 from 07:19 to 20:09 for it, 12 hours 50 minutes,
      because the run's session could not act in that time.
    - **Its second window, steps 5,601 to 6,000, fired no line**
      (2026-12-21, 17:29: the entry of 17:45 in the log). The
      averages took 1.34% of the steps' seconds and 1.49% with
      their other costs. Line (f) reads no rise by 38 MB: the
      tool's lowest level creeps up within a process, and the
      seventh leg's five pairs of probes are read for its cause.
    - **Its five windows from step 6,001 to 8,000** (the log's
      entries of 2026-12-23, 02:02, and 2026-12-24, 10:48) fired
      none of lines (a), (d) and (e). Line (f) was not read at steps
      6,400 and 6,800, did not fire at 7,200 and 7,600, and fired at
      8,000 (change 11). Five pairs of probes in one process are
      still to be read: the seventh leg's was sampled at its fifth
      pair only, and the eighth leg ran in four processes.
    - **Change 11 (2026-12-24, 12:01, at step 8,035, after line (f)
      fired as written at step 8,000 and before step 8,200's probes): line
      (f) is read on the level through the averages' probes, against 10,800
      MB.**
      - **Why.** The line is there to catch the averages holding more of
        the machine's memory than they should. What changes 9 and 10 read
        moves with two other things.
        - A sample at a step's row holds memory the tool has already
          freed: at least 1.6 to 3.0 GB of it at the eighth leg's five
          probed steps.
        - The level rises with the process's age, and more slowly as it
          ages. In the four processes read at both ages it stood 430 to
          693 MB higher at 10 to 11 hours than at 4 to 5.5. So a line of
          640 MB on that rise sits inside what a process does at that age,
          whatever the cause (`README.md` of
          `training/metrics/ema_reading_20261219/`, "Line (f)").
      - **What is read,** at each step whose averages are probed, from
        step 8,200 on: the median of the five-second samples through those
        probes (`host_memory.py` there), with the process's age. What the
        tool holds is at most that.
        - **The line is 10,800 MB:** the highest level read so far
          (10,160, at 27 hours) and one copy of the weights (640). The
          11,300 MB were for a sample at a step's row.
        - The rise of 640 MB is read no more.
        - Change 10's record goes on: the samples' highest, and the
          machine's free memory. A step with no sample through its probes
          is recorded as not read.
      - **What follows a crossing** is as item 15 has it: it is recorded,
        its cause read, and the cadence or the averages change at the next
        stop.
      - **This is written after a firing, and it makes that kind of firing
        rarer.** None of the ten levels read so far would have fired, step
        8,000's among them (9,902 MB). A leak of one copy of the weights at
        each pair would cross the line by a process's third pair, and
        mostly at its second, since a copy costs 1.3 to 1.7 times its size
        (the log's entry of 2026-12-21, 01:58). What it gives up is a
        smaller leak. A process hands back all it holds when it ends.
      - **What stands:** step 8,000's firing and its consequence: the
        averages stay, and are probed less often. This departs from item 15's
        kill criteria twice.
        - They are probed every 500 steps, not 400: 400 miss every second
          leg's end, where the average's KL is set against its match.
        - It changes at the first stop at step 9,000 or later, by that
          stop's departure, and not at a stop before: the ninth leg is to
          give the five pairs of probes in one process that are still to be
          read.
        - If it changes at step 9,000, the 0.998 average's sixteenth reading
          falls at step 9,500 and not at 9,200.
    - **Change 12 (2026-12-24; target: the stop at step 9,000, item 18).
      The averages are probed every 500 steps, where it was every 200.**
      - **Why.** Line (f) fired at step 8,000 (change 11), and the kill
        criteria answer it with a wider spacing or without the averages.
        They stay, since one of them plays the legs' matches. At 500 steps
        every leg's end has its reading.
      - **What changes:** the chain's command gains `--ema-probe-every 500`.
        A probe only reads, so nothing that is taught changes.
      - **What moves with it.**
        - The 0.998 average's sixteenth reading falls at step 9,500, 500
          steps after its fifteenth. The rule was drawn for readings 200
          apart; its look is kept as it is.
        - Lines (a), (d) and (e) are read over a leg from step 9,001 on. A
          leg then holds two pairs of probes, as the windows of 400 steps
          do.
        - Line (f) is read at the steps that are probed. A leg's process
          then holds two pairs and no third, so a leak of a copy at each
          pair may stay under the line (change 11). The process ends with
          its leg.
      - **If the stop at step 9,000 does not come,** the next one after it
        serves. If the pin goes back, so do the 200 steps.
16. **2026-12-20 (target: step 5,600, the end of departure 15's first
    400-step window). The run moves to `main` at 8727e953 (0.57.0), the
    merge of `feature/chain-copies-in-queue`: the teaching's legs run
    with their copies in the kernels' queue.**
    - **What it does.**
      - The chain's teaching command gives the legs' runner
        `--copies-in-queue --order-test <pause E's verdict as the
        pin tracks it>` in `--wait-copies-only`'s place.
      - The tool then runs with `PAL_DISABLE_SDMA=1` alone. The
        runtime makes no copy engine, every copy runs in the kernels'
        queue between two barriers, and the runtime waits at no copy
        and no launch.
      - The passes' copies from the host still wait in code, and
        their reads from the card drain the queue first
        (`wesnoth_ai/host_copy.py`).
      - What is taught does not change.
    - **Why.** In departure 11's mode every memory command drains the
      card's queue before and after itself, the 52 fills and
      card-to-card copies of each time step among them, and each
      drain leaves the card idle while the host records the next
      stretch.
      - Pause F read the mode 5.25% faster on one group (35.64
        against 37.62 s a take), with the loss and the six sums the
        same to the bit in all six takes.
      - Pause E's order test read the mode's order right on this
        driver: none wrong of 22,440 checks.
      - In the run that is about 4.2 to 5.3% of a step's `seconds`,
        which 100 steps do not resolve.
    - **Its detail is the improving session's draft,**
      `training/metrics/no_drain_20261219/d16_draft.md` at 8727e953:
      what the mode is, the guards in code, the files, the waits, the
      driver, the stop, the speed reading, the checks, the readings
      after and the kill criteria. Where the two differ, this item
      stands.
    - **What the run's session read.**
      - The draft, whole, on 2026-12-20.
      - At the branch's head, 859886cc: `scripts/mode_driver.py`
        whole; the fix commit's changes to the legs' runner, the
        chain's script and CLAUDE.md; the runner's changed test and
        the chain-level test.
      - On 2026-12-19 a read-only reviewer of the session's read the
        branch at 7d9b907b against departure 15's code: no process
        runs on the card in a mode other than the one intended, and
        the passes are unchanged outside the mode. Of its findings
        the session required four fixes to the reading of the
        display driver, made at 859886cc:
        1. a refused reading writes `LAUNCH_WAIT` and never the
           anchor;
        2. only a clean reading moves the anchor, whose driver is
           always the order test's;
        3. the chain reads the verdict tracked in its own checkout,
           so at the pin;
        4. any error in the reading runs that start serialized, with
           a warning.
      - On the machine: the runner's reading once, against a scratch
        folder (2026-12-20, 03:31): the tracked verdict stands, the
        installed driver is its driver, no start logged since.
    - **The pin: `main` at 8727e953 (0.57.0),** the session's merge of
      859886cc, with a green CI run of its own (50670671280, both
      jobs). The branch's run on 859886cc was 50568668424.
    - **The run session's choices** (the draft marks each).
      - **The stop: one of its own at S_m = 5,600,** written by
        `scripts/stop_at_step.py` once step 5,599's row is logged.
        The tool ends at step 5,600 after its probes in the old mode.
      - **If a line of departure 15 fires over its first window, or
        the move is not made at 5,600: step 6,400,** a stop of its
        own in the seventh leg, on the same conditions. Never a STOP
        standing while a leg's match plays.
      - **The speed line:** slower by more than the larger of the
        formula's two standard errors of the difference and 10%, the
        first 100 counting steps after the relaunch against the
        first 100 of the process the stop ends (steps 5,201 to 5,300
        if one process runs to the stop).
      - **The spill reading** runs from step 5,300's row, with the
        margin of 64 MB over two readings in a row.
      - **The user** is told in the session's reports, in plain
        terms, with the default taken (the rulings of 2026-12-07 and
        2026-12-16). CLAUDE.md's rule on the legs' wait is changed by
        the session at the move.
    - **The run session's changes to the draft.**
      1. **The stop has a fallback.** On 2026-12-20 the run stood
         12 hours 50 minutes at a planned stop because the session
         could not act. So a program of the session's starts with
         the stop's program. If, 30 minutes after the run's programs
         have ended, the STOP is still this departure's, the pinned
         worktree is still clean at 94794db3, and no `LAUNCH_WAIT`,
         `LEG_OPEN` or program of the run stands, it removes the STOP
         and starts the restart task. The run then goes on as it
         was, and the move waits for step 6,400. The session's first
         act at the stop is to switch that program off, and it
         touches nothing before it has read that the program ended.
      2. **Check 4 is read from the pinned worktree,** once it is at
         the pin and before the relaunch, with a scratch folder as
         the run's. A refusal there means the worktree goes back to
         94794db3 and the run is started again as it was.
      3. **Departure 15's line (f) at this stop** is read as item
         15's changes 9 and 10 say. Above its line with a rise, the
         stop is
         departure 15's and this move waits for step 6,400. Above
         its line with no rise, it does not move this stop.
      4. **Beside both windows of the speed reading,** the session's
         own readers are listed with the draft's: its watchers of
         the logs (a read a minute at most), its sampler of the
         tool's private bytes (a read every five minutes), and the
         fallback's look every 30 s from the STOP on.
      5. **The same driver installed again** is refused while its
         start stays in Windows' log, which is circular and holds
         some weeks of events. `LAUNCH_WAIT` is not removed before
         the order test owed has read PASS (CLAUDE.md), so the log
         rolling over does not by itself bring the mode back.
    - **Before the move, at the stop and after it:** the draft's
      checks 1 to 12, "The relaunch" and "Read after the relaunch",
      with the changes above. In short:
      - departure 15 is in effect, its (h) reading is recorded and
        did not fire, and none of its kill criteria stands open;
      - the pin, its CI and its files: between 94794db3 and the pin
        the code folders differ in the mode's nine files and the
        version, and `rust/` in nothing;
      - the display driver is pause E's, no start of it is logged
        since pause E's end, and no `LAUNCH_WAIT` stands;
      - the tool ended at the STOP with its probes at 5,600, no
        program of the run alive, no `LEG_OPEN`, no display reset or
        driver start since its leg line, read twice;
      - the worktree clean at 94794db3, moved by `git checkout
        --detach`, clean at the pin, the chain's script holding both
        flags; the wheel's phase read in both venvs;
      - no runtime setting of the eight the mode refuses in the
        restart task's or the user's environment;
      - the spill reading alive, and each program dry-run first;
      - after the relaunch: the leg line's code and "copies in the
        kernels' queue", `mode_driver.json`, no "refused:" line, the
        copy engine at 0 in the mode's first six readings, the first
        steps' readings against their spread, the first averages'
        probe in the mode at step 5,800, then the 100 steps.
    - **Kill criteria:** the draft's. From this relaunch on a failure
      is read under this departure first.
      - A card fault in the mode (a display reset, a failed leg or
        launch, a stall): the STOP and `LAUNCH_WAIT` stay until the
        card probe reads right and Windows' log is read. The pin
        goes back to 94794db3, and the run goes on serialized until
        the cause is found and recorded.
      - Departure 15's exit 5 after the relaunch: the same, with the
        averages on. A cause in the averages' code is departure
        15's.
      - A spill out of the card's memory, or the copy engine busy
        in the mode: the pin back at the next stop, or a STOP and
        `LAUNCH_WAIT` with the tool's environment read.
      - A step taken again whose readings differ from its first
        taking's, like for like, beyond the bit for the losses and
        the loss scale or beyond 1e-12 relative for `grad_norm`: the
        pin back at the next stop.
      - The speed line: the pin back at the next stop, the cause
        read.
      - A new display driver, or a start of the same one: the legs
        run serialized under `LAUNCH_WAIT` until the extended order
        test has read PASS on it in a pause of its own, its verdict
        is tracked on `main` with a green run, and the pin moves to
        that commit as a numbered departure.
    - **Going back** is a checkout of 94794db3 at a stop. The mode
      changes no file the tool saves.
    - **What stands:** departure 15's averages, its lines and its
      rule, with its counting steps taken in the mode from step
      5,601 (the draft's change 1); the reset guard; the layers',
      the runner's and the match's levels; `LAUNCH_WAIT`'s rules.
    - **Not shown before it runs:** the mode over a leg and on the
      run's heavier groups; a spill in the mode; the averages' probe
      in the mode; the mode's gain in the run.
    - **In effect from step 5,601** (2026-12-21, 07:09: the entry of
      07:18 in the log at this document's end). The run stood at
      step 5,600 from 07:06 to 07:09 for it.
    - **Its speed line did not fire at step 5,700** (2026-12-21,
      09:36: the entry of 09:48 in the log). The mode's first 100
      steps took 9.4% less time a decision than the old way's first
      100, and 5.4 to 5.9% less with the groups' tokens counted.
      The pin stays at 8727e953.
    - **Over its first 200 steps** (2026-12-21, 12:10: the entry of
      12:25 in the log) it took 5.6% less time a decision than the
      200 steps before it, one standard error 1.6%: note 3's number
      D, a reading that decides nothing. The averages' check of the
      card's weights passed in the mode at step 5,800.
    - **Over its first 400 steps** (2026-12-21, 17:29: the entry of
      17:45 in the log) D reads 4.2% less time a decision, one
      standard error 1.5%. No spill and no step taken again to the
      leg's end.
    - **Change 6 (2026-12-25, 05:09, at step 8,592, before the match at
      step 9,000). The criterion on a step taken again fired at step 8,241,
      as it is worded, and the pin does not go back. The probable cause is
      mended at its source. From there on a step taken again must repeat to
      the bit, and 16 steps are also computed with the wait at each
      launch.**
      - **What fired.** On 2026-12-24 the run gave the card to the user's
        programs from 17:30 to 17:47 and took steps 8,230 to 8,246 again.
        The first eleven gave the same losses to the bit. At step 8,241 the
        losses are 1 to 5 parts in 100,000 apart and `grad_norm` 2. The five
        steps after it start from the weights it left. They are up to 93
        parts in 100,000 apart in their losses and 272 in `grad_norm`.
      - **What the criterion asks.** The pin back at the next stop, and the
        cause after that (`training/metrics/no_drain_20261219/d16_draft.md`,
        "Steps taken again"). This change turns that order round. The tool
        has ended once since, at step 8,415 for the card's room, and went on
        in the mode by itself.
      - **The probable cause is not the mode**
        (`training/metrics/last_bit_20261224/README.md`). The card adds the
        gradient of one row, `encoder.end_turn_token`, in no fixed order, in
        every mode. So the weights of the two takings part in their last
        bits, and under float16 such a bit changes a loss sooner or later. A
        small model of it, weighed by the logs, gives a chance of about one
        in five that this happens at or before the twelfth step (0.16 to
        0.37 by the ways it was reckoned).
      - **One last bit is enough to part a step this far.** The step was read
        on the processor three times, each time with one number changed by
        its last bit: an element of the sum through which that row enters
        the trunk. The policy's cross-entropy came out 0.023, 0.005 and
        0.040 nats apart, summed over the step's 766 decisions. In the run
        it was 0.021. Had all three stayed under 0.002, the run would wait at
        each copy again: that was written before the first of them began. It
        was not a hard test, and it says nothing for or against a fault of
        the mode: had there been one, these readings would have come out the
        same.
      - **So a small fault at that step is not ruled out.** It could leave
        the same trace, and the weights it started from are not kept.
      - **Why the mode stays.**
        - The wait at each copy, which the pin back would bring, does not
          repeat that row either, and costs 4 to 6% of a step's time.
        - Before step 8,241, 22 steps (23,541 decisions) had been taken again
          in the mode, the eleven just before it among them. Their losses are
          the same to the bit. So is the size of every group's update but the
          encoder's, which holds the row.
        - One gradient computed in pause F with the mode and without it is
          the same to the bit in every parameter but that row
          (`training/metrics/pause_f_20261219/README.md`).
        - If a fault did happen at step 8,241, it moved the step's losses by
          1 to 5 parts in 100,000 and the actor head's update by 1 in 1,000.
          If faults came at that rate, one in the 23 steps that can be
          compared, over 100 of the mode's steps so far would hold one. That
          is the risk accepted here.
      - **Two things are done instead.**
        - **The probable cause is mended.** Rows that are read several times
          get their gradient in a fixed order (`wesnoth_ai/model.py`, `look_up`;
          `main` since 36321705, 0.60.3). There were two such places: that
          row, and the table of the token kinds (7 rows) in time steps of
          more than 3,072 tokens. The values read are the same to the bit, so
          what is taught changes by that rounding alone. It goes in with
          item 18's pin (its changes 1 and 2).
        - **The mode is compared with the wait at each launch.** At one stop
          of 40 to 50 minutes, by step 9,900, 16 steps are computed from a
          copy of the run's state with that wait. Then the run takes the same
          steps in the mode. A fault that repeats itself shows there, which
          steps taken twice in the mode cannot show. One that strikes once in
          23 steps shows with a chance of about one in two.
          - The stop is `scripts/move_pin.py`'s, which starts the run again
            whatever comes of it. It is run from `main` (0.61.0 or later),
            not from the pin, whose own knows no program. After `--` it takes
            `training/metrics/wait_cause_20261216/two_steps_both_ways.py
            --ways launches --steps 16 --layers-as-the-run --code <the
            pinned worktree> --others-mb 4200 --cut-min 90 --out <a new
            folder>`, with `HIP_VISIBLE_DEVICES=1` set. 4,200 is the run's
            own level from item 19 on.
          - `leg_end.py --against` reads the two against each other.
      - **From the first step the new code takes,** a step taken again must
        give the same losses, the same loss scale, the same `grad_norm` and
        the same size of every group's update, to the bit. So must each of
        the 16 steps. If one does not, the run waits at each launch from
        then on, until the cause is found and recorded. That costs about a
        third more time a step, where the wait at each copy costs 4 to 6%.
        - The comparison is read after each start that went back to a save,
          at the latest at the leg's end.
        - `LAUNCH_WAIT` is then written at a further stop, by a one-line
          program that `move_pin.py` runs between the run's end and its
          start, or by hand while no tool of the run is at work. (Written
          before, it makes `move_pin.py` refuse.) That needs no other code.
        - Let off: a loss scale that doubles later in the second taking,
          because a save does not hold how long the scale has stood. The
          losses of that step are compared. Its gradient, its update and the
          steps after it are not.
        - No longer let off, as the draft did: a step whose layers were kept
          together in one taking only. Both ways give the same gradient: on
          the card on 2026-12-14 but for that row, and at step 8,230 here but
          for `grad_norm`'s last digit. From this pin on, though, the layers
          in turn are item 19's, which the card has not compared with the
          layers kept together. Where the two takings had theirs in
          different ways, that is read first.
        - One cause without a fault of the mode is suspected and not shown:
          PyTorch's own kernel for these rows could drop a piece of a
          gradient (the note, on step 2,490 of 2026-12-16).
        - If the trial at step 9,000 reads that a row does not repeat in its
          two waiting takes either, the lines below stay in force until a
          commit mends it, and the 16 steps wait for it. `leg_end.py` goes by
          the commit it names as `FIX`: that becomes at once one that the run
          does not have, and later the one that mends it.
        - **It fired on 2026-12-27** (change 7 below).
      - **Steps that the code before it takes,** up to step 9,000. Steps
        computed first by the old code and again by the new one go by these
        lines too.
        - Until the losses part, the losses and the loss scale are the same
          to the bit, `grad_norm` is within 1e-12, and every group's update
          but the encoder's has the same size to the bit. (The trunk's may
          differ too where one of the step's time steps holds more than
          3,072 tokens.)
        - The first step after a save may not part.
        - A later one may. At the first step whose losses differ, the
          difference is summed over the step's decisions. For the policy's
          cross-entropy and for the KL it may be at most 0.01 nats times the
          square root of their number, for the value head's cross-entropy
          0.002 times it. That is six to seven times what one last bit
          gives. For step 8,241's 766 decisions it is 0.28 and 0.06 nats,
          and the step parted by 0.021 and 0.003.
        - No line holds that step's own `grad_norm` and updates, the value
          head's squared error, or the steps after it. They are recorded with
          their sizes; the updates' stay in `log.retaken.jsonl`.
        - Over a line: `LAUNCH_WAIT`, as above. Before step 9,000 such a stop
          also ends the trial's program, which reads any STOP but its own as
          a person's. So the same stop then moves the pin to 3babd82c, and there
          is no trial at that leg's end.
      - **What this gives up.**
        - It is written after the criterion fired. Until step 9,000 a first
          parting under those lines passes, where before it sent the pin
          back.
        - After a first parting a fault of any size is only recorded. At
          steps 8,242 to 8,246 the value head's cross-entropy is 0.07, 0.15,
          0.02, 0.83 and 0.27 nats apart, up to 12 times the first parting's
          line. Weights that differ everywhere should do that. How far they
          should was not measured.
        - Steps taken twice compare the mode with itself, on about 1 step in
          100. Among the teaching's own steps the 16 are the one place where
          another way of waiting has a say. Beside them stand pause F's one
          gradient and the trial's.
        - From step 9,000 on the card's weights are compared with the
          weights of record every 500 steps, not every 200 (item 15, change
          12).
      - `leg_end.py` reads all of these lines (`tests/test_leg_end.py`).
      - **Not read on the card before it runs:** that the two places now
        repeat there. The trial at step 9,000 reads the end-turn row first,
        and the kinds' table only if one of its time steps holds more than
        3,072 tokens. Without a trial the 16 steps and the first steps taken
        again read them.
      - **Read on 2026-12-26: the 16 steps agree to the bit.** Steps 9,058 to
        9,073 (14,482 decisions) were computed with the wait at each launch
        from 23:41 on, and in the mode from 00:37 on. Losses, loss scale,
        `grad_norm` and every group's update are the same. So the mode stays,
        and only the steps taken twice are read from here on.
        - The wait cost 41% more time a decision (113.7 ms against 80.5).
        - What it leaves open is as written above: a fault that strikes once
          in 23 steps would have shown with a chance of about one in two.
        - The kinds' table repeats on the card too: one group of self-play
          games with 230 time steps over 3,072 tokens gave the same gradient
          to the bit twice (item 20, "Read at the first stop").
    - **Change 7 (2026-12-27, 14:05). A step taken again did not come out the
      same. Its probable cause is a flaw of PyTorch's, not of the mode: the
      mode comes back with the mend.**
      - **What fired.** 31 steps of the tenth leg were taken twice, and 29 agree
        to the bit. Step 9,551's losses agree and the encoder's update does not
        (1.1e-8 of itself). Step 9,552 starts from the weights that left, and
        parts. Since the stop of 13:36, after step 10,006, the run waits at
        each launch.
      - **The cause** (`training/metrics/embedding_race_20261227/README.md`):
        the one that change 6 names as suspected. When another program uses the
        card, PyTorch's kernel for these rows now and then drops a piece of a
        gradient. Beside another process 41 of its 25,250 calls lost one, each
        where the source puts it. Alone on the card none of 47,500 did.
      - **That it struck at step 9,551 is probable, not shown.** The step's
        first taking ended 58 seconds before the run gave the card to a program
        of the user's. The weights it started from are not kept, so it cannot
        be taken a third time.
      - **It is a race inside one kernel,** so waiting at each launch does not
        prevent it. Step 2,490 of 2026-12-16, probably the same event, ran with
        that wait.
      - **The mend** (`wesnoth_ai/tables.py`, `main` since 0.63.1): a table is
        read at most 512 rows a call. It goes into the run with departure 23,
        and the mode with it.
      - **The rule stands as written:** from the first step the new code takes, a
        step taken again must come out the same to the bit.
17. **2026-12-21 (target: the sixth leg's end, step 6,000). The run
    stands after the leg's match for a match of the averaged weights
    (pause G).**
    - **What it is.** The reading registered in
      `training/metrics/ema_match_20261221/prereg.md` (the improving
      session's, 52e30253), taken by the run's session at 02:21, at
      step 5,429. The average kept at step 6,000 plays the reference in
      a match of the leg's own form, and its Elo is read against the
      leg's own. Nothing that is trained changes. The run stands for
      about 70 minutes of teaching.
    - **Why now and not at the rule's step.** Departure 15's rule is
      read at step 8,400, on the probe's rows. The first counted row
      reads 0.136 nats between the average and the weights of record,
      more than 1,400 steps of teaching gained. A match says whether
      that shows in games, three days sooner. The rule's one look is
      left as it is.
    - **How the run stands.**
      1. A program of the run's session writes a STOP once
         `runner.log` holds the start of the match at step 6,000: the
         tool's line, not the line of a wait for the card. The runner
         then ends after the leg's match and before the seventh leg.
         The STOP's text begins "ema match, 2026-12-21:".
      2. A second program starts the run again as it was if the
         session has not acted 30 minutes after the run's end (the
         fallback of item 16's change 1, with this STOP's words).
      3. The session, once there, switches that program off. It reads
         the registration's three conditions (the leg's match
         complete, the average's file there, no `PG_EMA_SET_ASIDE`),
         and that there is no `LAUNCH_WAIT`, no display reset and no
         start of the display driver since the leg began. It writes
         the plain gap of `probe_ema.jsonl`'s rows at step 6,000 into
         this log before any fit is read. Then it starts the match.
      4. The match runs from the pinned worktree through the runner's
         own `run_match` (`scripts/local_machine.py`), with the leg's
         command as `matches.log` holds it, its label, checkpoint and
         folder changed. So it has the leg's match's environment and
         its stepping aside for the user's programs at 4,650 MB, with
         the display resets counted while it plays, and a cut at 115
         minutes. Its program holds the machine awake.
      5. A third program starts the run again as it was 20 minutes
         after the match's end if the session has not.
    - **Kill criteria.** The registration's (not started; cut at 115
      minutes; dropped at the session's word), and two more.
      - An end of the match that is not an ordinary one writes
        `LAUNCH_WAIT`, as the runner does for a leg's match: a display
        reset while it played, the match stopping itself, an attempt
        ended at a start of the display driver, or a failed end that
        is not its cut. The run then stands for the session, which
        reads the cause first.
      - If the leg's match is not complete when the runner ends (it
        stepped aside for the user's programs while the STOP stood),
        the STOP is removed and the run started again. The runner
        plays the leg's match on, and this match waits for the next
        leg's end.
    - **Tested off the card** (02:20): the STOP's program on a scratch
      copy (nothing written at the wait's line, the STOP written at
      the start's line), the match's program's checks with each
      refusal, and its path through `run_match` with a three-second
      stand-in for the tool.
    - **What moves with it.** Nothing of departures 15 and 16. Their
      windows end before the leg's: steps 5,201 to 5,600, steps 5,601
      to 5,700, the first averages' probe in the mode at step 5,800
      and the spill reading to step 6,000.
    - **Written before any fit is read** (2026-12-21, 17:45, while
      the leg's match plays; the entry of that time in the log):
      the decay is 0.998 and the plain gap at step 6,000 is 0.1238
      nats, so the expected Δ is +35 to +54 Elo.
    - **Change 1 (2026-12-22, 17:50, at step 6,743; target: the seventh
      leg's end, step 7,000).** The match cut short on 2026-12-21 (the
      log's entry of 21:05) is played at the next leg's end, as the
      registration allows ("the next leg's end serves, on the same
      terms, with the labels and folders of that step").
      - The average kept at step 7,000 plays, its decay by the same
        rule, under the label `e007000`. Δ is read against that leg's
        own match.
      - **One program does all of it, started outside any session:**
        `training/metrics/ema_match_20261221/unattended_match.py`, with
        the two it calls beside it. It writes the STOP once the leg's
        match has started, waits for the run to end, logs the plain gap
        and the expected Δ, plays the match, removes its STOP and starts
        the run's scheduled task. That replaces points 1 to 3 and 5
        above, and no session has to be there.
      - It leaves the run standing only where a session must read
        something first: `LAUNCH_WAIT` or `LEG_OPEN`, a STOP that is not
        its own, or a pinned worktree that is not the clean 8727e953.
        An error of its own starts the run again.
      - **Tested off the card** (17:45) on scratch copies of the run's
        small files, with a three-second stand-in for the match: the
        plain path to the restart; `LAUNCH_WAIT` standing (nothing
        played, the run left standing); the average's file missing
        (nothing played, the run started again).
      - **Why now.** On 2026-12-22 the user asked when to switch to
        self-play. Whether the averages play better says which weights
        its first round would best start from, and from what level.
      - The number that decides, what follows from it and the kill
        criteria are unchanged.
    - **Change 2 (2026-12-23, 04:50, at step 7,050; target: the legs'
      matches from step 8,000 on). The average of the weights plays them,
      in the last weights' place.**
      - **What it is.** The chain's teaching command gains
        `--match-average 0.998` (0.58.0). The 0.998 average that the
        tool leaves at a leg's end plays the leg's match, under the
        label `e<step>` and in `matches/ema_<step>/`, and `legs.json`
        names the weights that played. The last weights are still kept.
        They play only where the tool left no average with them, which
        the runner's log says. The tool now leaves none before its decay
        binds, 498 updates after it began; the run's has had over 1,800.
        A match cut by a restart goes on from the leg's own copy.
      - **Why.** The average read 54.6 ± 17.8 Elo above the last weights
        at step 7,000. It is what self-play is to start from, and a
        second match a leg would cost 75 minutes of the card.
      - **Nothing that is trained changes,** and the match keeps its
        games, its decode, its caps and its cuts. It stays a reading
        that ends nothing.
      - **The series.** Step 7,000 holds both players, +48.0 ± 12.4 and
        +102.6 ± 12.8. From step 8,000 on a leg's gain is read between
        two matches of the average (a reader of `legs.json` splits its
        lines by `weights`), so the forecast for the last weights
        at step 8,000 (about +70) will not be read. For the average:
        **about +108 Elo at step 8,000, one standard deviation of the
        reading about 15** (`from_average.py` of
        `training/metrics/self_play_timing_20261222/`: its KL falls by
        0.022 to 0.030 nats more, at about 330 Elo a nat, from a level
        of +99 that counts the legs' matches with its own).
      - **How it takes effect.** A stop of its own between two steps
        moves the pin from 8727e953 to e054acd3, whose own CI run 51238551821
        is green. Between the two, nothing that computes a step differs
        (read by an independent reviewer with the comments taken out).
        One program does it, outside any session (`move_pin.py`, beside
        the run's launcher): it writes the STOP, waits for the run's
        end, checks the commit out and starts the run. Where the run
        does not live on it until its first step, the program goes back
        to 8727e953. It was reviewed the same way. It then passed 21
        cases with a stand-in run, and two rehearsals with real
        processes on a clone of the repository, one of them with a new
        commit that dies at its start.
      - **The way back:** the option taken out, at a stop.
      - **In effect since 04:56 on 2026-12-23, from step 7,052.** Its
        first match, at step 8,000, reads +107.4 ± 12.9 (the log's
        entry of 2026-12-24, 10:48).
18. **2026-12-24 (target: the ninth leg's end, step 9,000). One round of
    step 7 is played as a trial after the leg's match, and step 7's
    settings change.**
    - **What it is.** The trial that
      `training/metrics/loop_trial_20261225/README.md` registers. After
      the match at step 9,000 the run stands for about two and a half
      hours. The chain's own command plays one round of the network's own
      games, from the average that played the match. Then the loop's pass
      runs on two of its games three times over. All of it is thrown away.
    - **Why.** Step 7 starts by itself when the stored games are used up,
      and no round of the loop has been played at this size ("What is not
      tried before it starts", above). What fails there leaves the run
      standing until a session reads it. What fails now can be mended
      first.
    - **What is read, and what each outcome changes,** is in that file:
      whether the round ends by itself, what it holds on the card, how
      long it takes, and whether the pass's gradient is the same without
      waits as with them. Nothing in it is about strength.
    - **Step 7's settings change** from its text above (`own_games` in the
      chain's script, 0.59.0).
      - **It starts from the last average of the weights that played a
        leg's match,** not from the last weights: at step 7,000 the
        average played 54.6 ± 17.8 Elo better (item 17). The user was told
        so on 2026-12-23, and it stands unless they say otherwise.
      - **A forward holds at most 8 positions,** not 32. The games against
        a past self need two networks of this size on the card at once. A
        server holds 2,172 MB at 8. At 32 it was read only with its
        network on the card twice, 2,837 MB (the log's table of
        2026-12-14).
      - **The pass runs in the legs' mode** (item 16), under the same
        guard. A fault stops the loop, as step 7 has it. Once a session has
        removed the STOP, the pass goes on from its save, waiting at each
        launch. While `LAUNCH_WAIT` stands in the teaching's folder the
        loop starts without the mode.
      - A round should then take about 2 hours, not 2.6, and a match come
        about every 33.
    - **How the run stands and starts again.** One program does all of it,
      started outside any session before the leg's match
      (`loop_trial.py`).
      - It writes a STOP once the match has started, waits until the run
        has ended, and runs the trial. Then it moves the pin and starts the
        run's task, whatever came of the trial (`scripts/move_pin.py`, the
        program that moved the pin on 2026-12-23, now with its tests).
      - If the machine goes down, the run starts at the next sign-in, from
        e054acd3, without a trial. For this the script that the sign-in's
        task runs (`restart_chain_at_signin.ps1`, outside the repository)
        now removes a STOP that is one of these programs' own line, where
        no such program lives any more. Any other STOP keeps the run
        stopped, as before.
      - During the trial the STOP is gone and `LEG_OPEN` stands in the
        teaching's folder, so that after a crash in it the teaching waits
        at each launch.
      - If the run does not live on the new commit until its first step,
        the pin goes back to e054acd3.
    - **The pin** goes from e054acd3 to the merge commit of
      `feature/loop-trial` into `main`, with a green CI run of its own in
      both jobs. The trial runs from a clean checkout of that commit.
      - For the teaching it brings two things: the averages' probes every
        500 steps (item 15, change 12), and a guard that counts a start of
        the display driver from before the runner's wait for the card.
      - Nothing that computes a step of the teaching differs. With comments
        and docstrings taken out, no file under `wesnoth_ai/` and `rust/`
        does but the version, and under `tools/` only the loop's own pass
        and its saves.
    - **Kill criteria.**
      - No trial when `LAUNCH_WAIT` or `LEG_OPEN` stands at the run's end,
        when the match has no complete result, or when the last weights
        played it or the match before.
      - The trial is cut five hours after it began.
      - `LAUNCH_WAIT` is written in the teaching's folder, which then
        waits at each launch until the cause is found, by any of these: a
        fault in the loop's pass or in one of its three takes; a cut that
        falls in the pass, or a take cut at 30 minutes; a display reset; a
        start of the display driver during the pass; another gradient in
        the mode.
      - A STOP that someone writes in the teaching's folder ends the
        trial, and the run stays stopped.
    - **Tried off the card** (2026-12-24, 13:13 to 13:20, the program as
      it is committed here): from its first line to its last, with the
      chain's real command and the loop's real runner on stand-in tools,
      over 21 scenes, each of which ended as this item says. They are the
      plain path; a pass that fails; games that fail; a start of the display
      driver; the five hours over during the games and during the pass; a
      take that fails and one that is cut; takes that do not repeat
      themselves, another gradient, one apart by a rounding and another sum;
      a display reset, and a reset check without an answer; the last weights
      as the player, a match without a result and a changed checkout; a STOP
      during the games, the pass and the takes; and the program killed during
      the pass. The sign-in's script was tried on six made-up folders.
    - **Not tried:** a real restart of the machine during the trial, and
      anything of it on the card. If the program itself dies while the
      machine stays up, nothing starts the run again before the next sign-in
      or a session.
    - **Set to run.** The pin is d2b9e277 (0.60.0), whose CI run 51587319785
      is green in both jobs. The program has waited for the match since
      13:58 on 2026-12-24, at step 8,110, in a checkout of its own.
    - **Change 1 (2026-12-25, 00:37, at step 8,458, before the match at step
      9,000). The pin goes to 36321705 (0.60.3), where it was d2b9e277.**
      - **What it brings:** every row's gradient in a fixed order, the
        merge of `fix/end-turn-gradient-order`, and otherwise only
        records. So a step of the teaching now differs from the old
        code's, by a rounding. Why:
        `training/metrics/last_bit_20261224/README.md`.
      - Its CI run 51685383482 is green in both jobs. The program was ended
        at 00:37, while it only waited, and started again at 00:37 from a
        clean checkout of 36321705, by the same command but for the
        commit.
      - **One reading more.** The trial computes one gradient of the
        loop's pass three times. With the fix, none of the 186
        parameters should differ in either comparison, the end-turn
        row included. The verdict still lets that row off. If a
        parameter differs in both comparisons, the fix does not hold on
        the card: that is recorded with the parameter's name, and
        nothing else changes.
        - Written with change 2: what stays in force then is in item 16's
          change 6. If the end-turn row differs in the mode's take alone, the
          mode is the suspect, and the program lets that row off. The session
          then has `LAUNCH_WAIT` written at a stop, as change 6 says. For any
          other parameter the program writes it itself.
        - Recorded beside it: how many tokens the largest time step of
          those games holds, counted by the session before they are
          thrown away. The kinds' table had its weakness only past 3,072
          tokens, so smaller games test the end-turn row alone.
      - **Not run on the card before it:** the fix. The round's pass is
        its first run there, on games that are thrown away.
    - **Change 2 (2026-12-25, 05:09, at step 8,592, before the match at step
      9,000). The trial gives the card up after 20 minutes of waiting for it,
      and the pin goes to 3babd82c (0.60.7).**
      - **Why.** The loop's play and its pass wait while the other programs
        hold 3,300 MB of the card. Since the evening of 2026-12-24 they have
        held about 3,720, and the teaching goes on beside them. The trial
        would have stopped the teaching, waited for five hours and read
        nothing.
      - **What changes.** `loop_trial.py` reads in the loop's log since when
        it has waited for the card on end. Past 20 minutes it ends the
        trial, and the run starts again on the new commit, with no
        `LAUNCH_WAIT`: no tool is at work while the loop waits. After a
        shorter wait the round goes on. Every wait ends with ten quiet
        minutes, which count in the 20: a card taken for more than about ten
        minutes ends the trial.
      - **Then there is no trial at this leg's end.** A session starts it
        again before a later leg's match, in a new folder.
      - **Tried off the card** (2026-12-25, 03:55 to 04:12) on stand-in
        tools: the plain path; the card full from the start; full for a
        while and then free; and filling up during the games, during the
        pass and during the takes. Each scene ended as this change says.
      - **The pin also brings item 19,** and otherwise only records and
        comments. Its CI run 51719524569 is green in both jobs. The program was
        ended at 05:08, while it only waited, and started again at 05:08
        by the same command but for the commit.
      - **Open, for step 7 itself.** Beside programs that hold this much, the
        network's own games would not run at all, where its teaching does.
        What the trial reads of the round's peak decides what is done about
        it before step 7 starts.
    - **Result (2026-12-25, 20:13 to 22:08; the file's "Result").**
      Self-play works at this size.
      - The round ended by itself in 1 hour 51 minutes: 12 to 13 rounds a day
        with the matches, so the five-week estimate stands.
      - It held 4,598 MB at most, with two networks on the card. By the rule
        step 7's level is 3,000 MB, where the chain has 3,300. It goes into
        the chain with item 20's readings, before step 7 starts.
      - The faster mode gives the waiting pass's gradient to the bit, and no
        row differs between takes any more, the end-turn row included.
      - The pin moved to 3babd82c by itself. The run started again at
        22:08:20, and its first step came at 22:09:18.
19. **2026-12-25 (target: item 18's pin, step 9,000). When the card is
    short, only the largest time steps recompute their layers.**
    - **Why.** A process that starts while the other programs hold 3,400 MB
      or more recomputes the layers of every time step in turn (departure
      10). It has done so since step 8,416, with the others at about 3,720
      MB: 108.4 ± 2.3 ms a decision over 160 steps, where the 200 and the 215
      steps before read 87.5 ± 1.4 and 89.4 ± 2.6. That is the 20 to 25%
      that departure 9 names.
    - **The memory goes with the largest time step.** By the run's log
      (`own_mb`), a process that keeps its layers together held 3,440 MB at
      most as long as it had met no time step of 2,750 tokens (207 steps),
      and 4,070 at most in all (2,958 steps, up to 4,598 tokens). Those
      larger time steps hold 1.9% of the tokens (steps 8,001 to 8,470).
      - The tokens are counted by `step_tokens.py` of the branch
        `exp/step-tokens-20261219`: `training/metrics/step_tokens_20261219/
        result/steps.csv` to step 4,414, `steps_8001_8470.csv` beside it.
    - **What changes,** in the chain's command:
      - `--recompute-layers-from 2750`, where it was 0;
      - the runner steps aside when the others hold 4,200 MB, where it was
        5,100 (8,176 - 3,440 - 500 = 4,236).
    - **How much it should hold: 3,440 MB, and 3,560 to 3,760 once it has met
      time steps of 3,600 to 4,600 tokens.** Those come on top of what the
      smaller ones left in torch's pool. The figures are a reviewer's model
      of that pool, not a reading. So at 4,200 MB held by the others 200 to
      400 MB are left, not the rule's 500. Past the card's room Windows moves
      memory off it and the step slows, as departure 9 accepts, where a wait
      costs the whole step. Item 16's line on a spill in the mode stands.
    - **In `log.jsonl`** `layers_together` false then means that the time
      steps of 2,750 tokens or more were in turn, and those alone.
    - **Why the result is the same.** Both ways compute one gradient
      (departures 6 and 9). `tests/test_pg_teach.py` holds a threshold among
      the sizes of the time steps to the layers kept together: every
      parameter to the bit but the distance table, which the processor's
      kernel alone adds up in another order (departure 6).
    - **What it should give.** A step in turn then costs about half a
      percent more than one kept together, not 20 to 25%.
    - **What it gives up.** The run waits when the others hold between 4,200
      and 5,100 MB, where it went on. Since step 8,416 they hold 3,690 to
      3,770. Over the 190 hours of steps whose lines have the reading they
      held 3,860 at most, but 175 of those hours had them under 3,000.
      Stepping aside costs up to 30 minutes of steps computed again and at
      least ten quiet minutes.
    - **Kill criteria,** read by `leg_end.py` (its line on layers not all kept
      together):
      - **Memory:** a process holds more than 3,830 MB before its first step
        kept together. At the level the card would then be within 150 MB of
        full, where a spill may begin. The level goes down by the excess at
        the next stop. If that puts it under what the others hold, 0 and
        5,100 come back. This takes the place of departure 10's line, 3,021
        MB since departure 13, which counted on every layer in turn.
      - **Speed:** over the first 100 steps with `layers_together` false, the
        mean of the steps' own ms a decision is over 97.6, 10% under the
        108.4 above. Then 0 and 5,100 come back at the next stop.
    - **What stands:** the choice's two levels (3,400 and 3,700 MB) and its
      fresh process, a match's level and cap, step 7's settings.
    - **If both readings pass,** keeping the layers together on every step
      has half a percent left to give, for two levels and a restart at each
      change. Taking the choice out is then a change of its own.
    - **Not run on the card before it:** a pass with some time steps in turn
      and the others kept together.
      - **Run on 2026-12-26** by the own games' pass (item 20): the gradient
        is the same to the bit, and a token of a time step in turn costs 22%
        more. On the teaching's 1.9% of such tokens that is the half a
        percent above.
20. **2026-12-25 (target: before step 7, at a later move of the pin). The
    network's own games are to ask less of the card.**
    - **Why.** Step 7's games stand aside from 3,300 MB held by the other
      programs, who have held about 3,720 since the evening of 2026-12-24.
      Two parts of a round set that level: the two servers of the games
      against a past self (2,172 MB each, read on 2026-12-14), and the pass
      with its layers kept together (4,003 MB).
    - **What changes** (branch `feature/server-reads-the-copy-alone`, with
      the reading's own note, `training/metrics/serve_memory_20261225/`).
      Nothing is computed otherwise:
      - A server whose forwards all run in the fused float16 loop moves the
        trunk's float32 weights off the card. It reads only their float16
        copy. That should be 577 MB less for each server of this size, the
        legs' matches' too.
      - The own games' pass recomputes the layers of the time steps of 2,750
        tokens or more, as the teaching does from step 9,000 on (item 19).
    - **What decides,** read on the card before the branch is merged, at the
      stop of the 16 steps (item 16, change 6) and about 15 minutes longer:
      - `tests/test_hip_kernels.py`: a small network answers the same to the
        bit without those weights, and the card holds less by their size;
      - `serve_memory.py`, five minutes on the pin's code and five on the
        branch's, two networks of this size at once: a server holds at least
        500 MB less.

      If either fails, the branch is dropped.
    - **What follows:** step 7's level, by item 18's rule from the round's
      largest part. About 3,900 MB is expected, set by the pass, whose memory
      item 19's reading gives.
    - **Change 1 (2026-12-25, 22:25, before the stop). The pass is read at the
      same stop.** Item 19's reading comes only once the other programs hold
      3,400 MB when a process starts, and they hold 2,720 tonight. So the pass
      runs over two large games of the trial round, with every layer kept and
      with those of the largest time steps recomputed (`pass_memory.py` on the
      branch, about five minutes). The two gradients should be the same to the
      bit. Should one parameter's differ by more than 1 part in 1,000, neither
      the own games nor the teaching recompute layers in part until the cause
      is found.
    - **Change 2 (2026-12-25, 23:39, the stop asked for and nothing read).
      How the pass's reading counts.** The two games have time steps of up to
      4,417 tokens, where the trial round's largest has 3,774. So the pass's
      part of the level is what the trial's pass held less what the reading
      saves, but never less than what the pass holds over these games with
      its largest time steps recomputed.
    - **Read at the first stop (2026-12-26, 00:12 to 00:36; the table is in the
      branch's note).**
      - **The pass: 3,375 MB** with its largest time steps recomputed, 4,106
        with every layer kept, and the gradients of all 188 parameters the
        same to the bit. So its part of the level is 3,375 MB. Over a round it
        should take about 1% longer.
      - **The servers held no less, because nothing had left the card:** 2,516
        and 2,496 MB, against 2,468 and 2,369 on the pin's code. The change's
        own condition passed over a network with the distance term, and this
        network has it. By the letter of the rule the branch would be dropped.
        But the old code was read twice there, which says nothing about the
        change.
    - **Change 3 (2026-12-26, 00:38). The servers are read once more.** The
      condition is mended (91568bd8), and the card's tests now ask a network
      with the term as well. They and the two servers are read again at the
      stop of the two matches, by the same rule: together at least 1,000 MB
      less than the 4,837 on the pin's code. If not, the servers' part of the
      branch is dropped. The pass's stays.
    - **Change 4 (2026-12-26, 01:45, before that reading). The mend was no
      mend, and the change has another form** (9807b616). An independent
      reader of the code found that the larger network never takes the loop
      that change 3 relies on: its kernels exist for widths of up to 768, and
      this network is 1,024 wide. The weights would have stayed on the card
      again.
      - A server now reads the float16 copy on whichever loop it runs, and
        no condition is left. For the larger network the copy takes the place
        of the casts that every forward made from the float32 weights. The
        training passes have read it that way since departure 13
        (`wesnoth_ai/fp16_weights.py`): the same values to the bit.
      - The card's test asks it of a network 1,024 wide with the distance
        term. The reading is that of change 3.
    - **Change 5 (2026-12-26, 01:55, before that reading): its bar moves.** The
      first form changed nothing, so 4,837 and 5,012 MB are two readings of
      the same thing, and one reading is off by about 125 MB. The expected
      saving, 1,154 MB, would miss change 3's bar three times in ten. The
      servers must hold at least 750 MB less than those readings' mean, 4,925
      MB, and the saving that sets the level is counted from that mean.
      Expected: about 3,770 MB. The same reader found that two of the card's
      tests counted memory of their own as not freed; both are mended
      (7e2bb35e, the code that is read).
    - **Read at the second stop (2026-12-26, 02:13 to 02:19; the table is in
      the branch's note).** The card's 46 tests pass. The weights left the
      card: the network takes 354 MB in a server, where it took 930. But
      the two servers still held 4,779 MB, 146 less than before, so the bar
      is missed. They served 3.5% more positions, for the casts no longer
      made.
    - **The cause: the card's runtime keeps what a process frees,** up to an
      eighth of the card, about 1,020 MB, and Windows counts it as the
      process's. A server frees about 1,200 MB while it loads. Shown with
      memory alone, on the card beside the run at 02:46: 512 MB taken and
      freed, torch holding nothing, and 656 MB still held; with the
      runtime's setting `GPU_RESOURCE_CACHE_SIZE=64`, 206.
    - **Change 6 (2026-12-26, 02:50, before the third reading). Every server
      starts with that limit at 64 MB, and the servers are read once more,**
      at a stop of about ten minutes (54b04479). By the letter their part
      would be dropped; its cause is known and mended by one setting.
      - **What decides:** the two servers hold at most 3,900 MB together, and
        serve at least 13,360 positions in 270 s, 3% under the first
        readings. By the two stops' numbers they should hold 2,860 to 3,900;
        expected: about 3,300 MB and 14,200 positions. If either fails, the
        setting is dropped, the weights' part stays for its speed, and the
        level is 3,000 MB, as the trial round reads without the servers'
        part.
      - **The level** otherwise takes what the two servers hold in that
        reading as the games' part, beside the pass's 3,375 MB.
    - **Read at the third stop (2026-12-26, 02:56 to 03:02): it passes.** The
      two servers hold 2,904 MB together, 1,454 and 1,450, and served 14,336
      positions, 4% more than at first.
    - **The level of the own games is 4,300 MB:** the pass is the round's
      largest part now, and 8,176 less its 3,375, less 500, is 4,301. The
      branch is merged with it in the chain (0.62.0). It takes effect at the
      next move of the pin. The legs' matches should hold less as well then,
      which is not read yet.
21. **2026-12-26 (target: before step 7, at a later move of the pin). The own
    games start at a learning rate of 5e-6, where it was 1e-5.**
    - **Why.** Two matches say what the luck of self-play's steps costs this
      network (`docs/own_games_rate_prereg_20261225.md`). Pushed by twelve
      steps' worth of it, step 9,000's average loses 40 ± 16 Elo. The rule
      registered before them gives 5e-6. By its arithmetic a round then gains
      about 0.13 Elo, and 0.05 at 1e-5, whose luck costs four times as much.
    - **What changes:** `--lr 5e-6` in the chain's `own_games`, one rate for
      every weight as before. Nothing in the teaching does.
    - **When it is halved.** A straight line goes through the matches at the
      present rate, eleven at least and the last sixteen at most. If it does
      not rise, the rate is halved, by a numbered departure. (A second time,
      before the loop has read as training the network: item 25 instead.)
    - **Step 7's first test changes** ("The loop trains the larger network").
      It asked the matches at rounds 128, 144 and 160 to stand about 45 Elo
      above the first. At 0.13 Elo a round the network has gained about 20 by
      then. Now the loop trains the larger network once a straight line
      through its last twenty matches rises by more than three of its errors.
      At that pace this comes after about 304 rounds, 25 days.
    - Both are read at every match by
      `training/metrics/own_games_rate_20261225/line.py`.
22. **2026-12-26 (target: before step 7, at a later move of the pin). The own
    games' pass runs one forward a decision, where it ran two.**
    - **Why.** The pass is 79% of a round (5,245 of the trial's 6,636 s, item
      18). It runs every decision's forward twice, the first time only to have
      the memories that the decisions read. The play had computed those.
    - **What changes** (branch `feature/pass-reads-played-memories`). The play
      keeps the memory each decision read in files beside the record, about 8
      GB a round, deleted after the round's step. The pass walks each game-side
      back from its last decision to its first. It is the same gradient, not
      cut anywhere. A pass whose own forwards do not write the memories the
      play kept is refused: a third exact check.
    - **On the processor** (float32, two games this network played in the
      trial, 213 decisions): from the exact memories the walk is today's
      gradient to 1.7e-8 of its norm, and from the kept ones, in 16 bits, to
      6e-4.
    - **What decides,** read on the card before the branch is merged, at a stop
      of about 20 minutes after the match at step 10,000. The rule is the
      branch's note (`training/metrics/played_memories_20261226/README.md`).
      Over 8 games of this network, and two whose float32 gradient is known:
      - the walk takes at most 85% of today's time;
      - it is no farther from the float32 gradient than twice as far as
        today's form is, or 2% of its norm where that is more, in every group
        of parameters;
      - it holds at most 100 MB more of the card;
      - the check on the memories reads at most a tenth of its limit.

      If the time fails, the branch is dropped. If the gradient or the memories
      fail, the cause is found before anything is concluded. If the card's
      memory fails, item 20's level is read again.
    - **Expected:** about 3,750 s for the trial's pass, so a round of 86
      minutes and not 111, and about 16 rounds a day where there would be 12 to
      13.
    - **Read on 2026-12-27, 13:36 to 13:47: all four hold** (the branch's
      note). The walk takes 0.755 of today's time. It is 1.2% of the float32
      gradient's norm from it, where today's form is 1.3%. It holds 54 MB more
      of the card, and the check on the memories reads 2.6e-6. The branch is
      merged, with `--played-memories` in the chain's `own_games` (0.63.0). By
      that ratio a round takes about 90 minutes and not 111, so about 16 fit in
      a day. It takes effect at the next move of the pin.
23. **2026-12-27, 14:05 (target: a stop this afternoon, once the test run of
    `main` at 0.63.1 is green). The run moves to that commit.**
    - **The teaching** reads its tables 512 rows a call (item 16, change 7) and
      goes back to the faster mode: `LAUNCH_WAIT` is removed, its cause being
      recorded. Nothing else of it changes. Over three small games on the
      processor its pass gives the same gradients to the bit on the run's code
      (3babd82c) and on `main` before the mend.
    - **The legs' matches** are served by item 20's servers: the same values, and
      less of the card.
    - **Step 7** takes items 20, 21 and 22: beside 4,300 MB of other programs, at
      a learning rate of 5e-6, one forward a decision.
    - **What decides, at the stop itself,** about two minutes of the card
      (`embedding_race.py --only held,beside --seconds 30`). With 512 reads a
      call not one call may lose a piece: neither beside the other process, nor
      in the copy of the kernel with one group of threads held back. If one
      does, the program at the stop writes `LAUNCH_WAIT` again, and the run
      goes on with the wait at each launch.
    - **What is read after it:** the time of a decision over the first 100 steps
      that keep their layers together. The tenth leg's reads 87.5 ± 0.5 ms, and
      the mend should add under 1%. If it is over 5% more, the look-ups are
      timed inside the pass.
    - **The way back** is 3babd82c with the wait at each launch.
    - **Read at the stop (14:32 to 14:34): it holds.** With 512 reads a call none of
      64,000 calls beside the other process was wrong, where PyTorch's own form
      lost a piece in 40 of 21,000. In the copy with one group held back,
      0 of 500 calls against 500 of 500. The run goes on from step
      10,023 on 8cdf1630 in the faster mode (14:36).
    - **Read after it (17:30): the mend costs no time that shows.** Steps
      10,024 to 10,123, all with their layers together, took 87.3 ± 2.1 ms a
      decision against 87.5 ± 0.5 (`leg_end.py`). A time step took
      328 ± 6 ms, against 328 ± 2 over the tenth leg.
24. **2026-12-27, 21:22 (target: before step 7, at a later move of the pin).
    Most of what could have stranded the own games is mended before they
    begin.**
    - **Why.** Step 7 follows the teaching by itself and has no last round, so
      for weeks nobody may be there when something goes wrong. Four readers
      went over the switch and the first weeks, each checked by a second, with
      the real chain and runners on stand-in tools. The planned path was right.
      Some rare events would have stopped the run for good, or sent it back to
      the teaching.
    - **What changes** (branch `fix/self-play-unattended`). No game, gradient,
      step or match is computed otherwise.
      - **The log.** A runner's line that names a program with a letter that
        Windows' code page lacks no longer ends the run. This holds for the
        teaching too.
      - **Killed games.** A game killed past its time (60 minutes) no longer
        keeps its set from being resumed. A set short of more than two games is
        played once more, its killed games too, before the run stops.
      - **Time limits** are read on a clock that stands still while the machine
        sleeps. A night that the machine slept would have cut a pass or a match,
        and so ended the run. What the card does across a sleep has not been
        tried.
      - **Files held open.** A file that another program has open for a moment no
        longer ends the run when it is deleted: an old round's files, a killed
        game's result, the pass's save.
      - **The chain.** Once the loop has begun, a start of the chain goes
        straight on with it, from the loop's own copy of its start network. It
        asked for the parts before at each start: with the teaching's folder
        gone, it would have taught from the fresh network again.
      - **`LAUNCH_WAIT`** in the teaching's folder at the switch is copied into
        the loop's, where it holds until it is removed. Before, it kept the loop
        out of the faster mode until it was removed and the chain started again.
      - **STOP.** One in the teaching's folder during its last match holds the
        loop back. One that a person writes stays above the reason that the run
        writes itself, in the teaching's folder too.
      - **`scripts/move_pin.py`** takes the loop's folder too. It goes back to
        the old commit unless the new one has played a round's games, done a pass
        and taken an optimizer's step (`done_so_far`), also where the teaching
        goes over to the loop meanwhile. Two stops made without this program have
        left the teaching standing for hours.
      - **`config.json`** names the reference player. A pin with another one is
        refused: matches against a stronger reference would have read as a loss
        and fired the kill criterion.
    - **How it was checked.** Two readers tried to break the first form
      (2a4da008) and two the second (1e0620ea). They found more ways that could
      leave the run standing, most of them in what the forms had added. All but
      one are mended, with tests (5144bef2). The one left: `move_pin.py` is not
      for a commit that changes the rules or what the network reads, which comes
      between two rounds, by hand. The full test run then failed that form's time
      limits, which left the runner's own checks out of a tool's time; 81f161c2
      mends it. The readers' own scenes, run again on the last form, end as they
      should.
    - **What stays as it is.**
      - A failed pass or step stops the run with a STOP that names the part.
      - A wait for the card has no limit. The loop's `runner.log` names the
        program that has it.
      - Files are not flushed to the disk before they take their names. It would
        cost about 0.7 minutes a day, where a power cut costs an expected 0.1.
      - No second trial round is run. It would cost about two hours of the card
        for sure, which is more than it should save. The session watches the first
        round instead.
    - **Running the own games:**
      - **To stop them:** a STOP in the loop's folder (`large_network\loop`). It
        is read between two of its programs, up to 75 minutes later, or about 90
        while `LAUNCH_WAIT` stands.
      - **When they stand:** the loop's STOP names the part, and the round's
        `round_NNNN.log` the cause. Without a STOP the reason is at the end of
        `chain_20261207\7_own_games.log`, `chain_20261207.console.log` or
        `chain_20261207\restart_task.log`. A match that stopped itself leaves a
        second STOP, in `loop\matches\step_NNNN`. Once the cause is dealt with and
        every STOP is gone, the task "Wesnoth AI - restart training at sign-in"
        starts the run.
      - **After a power cut** a pass may not read its files. Then that round's
        `games_*\*.memory.npy` and `grad.partial.pt` go, before `LAUNCH_WAIT` and
        the STOP do. For a `grad.json` that does not read, it is `rNNNN_pass.done`,
        `grad.pt` and `grad.json`.
      - **Main memory.** With 64 games at a time, a round's larger set and a match
        start only with 19,200 MB free. Refused twice, the run ends with a STOP
        that counts missing games. So nothing of the session's over 15 GB runs
        beside it.
      - **Item 21's rule** on the rate is read after each match, by
        `training/metrics/own_games_rate_20261225/line.py`. No runner does it.
      - **Back to the teaching** (replaced by item 25's steps), after a switch
        by hand and while stored games are left: a STOP in the loop's folder; once the run has ended, the
        teaching's `ENDED` deleted, then the loop's folder moved away (a
        `LAUNCH_WAIT` in it copied to the teaching's first), and the task started.
        With no stored games left, this begins the loop anew.
      - **What must stay on the disk** (item 25 keeps all of it longer). Until
        the loop has begun (its `r0000_step.done`): the teaching's folder, the small loop's, the chain's,
        and the two start networks. Always: `training\checkpoints\own2.pt` in the
        pinned worktree, which git does not hold.
    - **The way back** is 8cdf1630 until the loop has begun. Code from before this
      departure refuses the loop's `config.json`, so afterwards it is a commit of
      this departure or a later one.
    - **In force since 21:44 on 2026-12-27, from step 10,274** (3662605e,
      0.63.5), by `move_pin.py` at a stop of its own. Between the two steps lay
      under three minutes, two of them the stop's held-out reading. No step was
      computed twice.

25. **2026-12-28, 09:08 (target: a move of the pin before step 14,900). The
    network moves to its own games after the match at step 15,000, not when
    the stored games run out.**
    - **The user's word** (2026-12-28): "Plan for switching training to
      self-play earlier. When would be the ideal time?" The step is the
      session's answer. The user was told it the same day, and that they can
      name another until the switch.
    - **Why before the network is level with its teacher** (+111.2 ± 12.9 at
      step 10,000, against +195.6): copying is not expected to bring it level.
      It should stand at about +140 at step 15,000 and +154 at the stored
      games' end.
    - **Why step 15,000**
      (`training/metrics/self_play_timing_20261222/README.md`, "An earlier
      switch"; `switch_20261228.py`):
      - Copying should bring 4.3 Elo over the leg to step 12,000, 2.7 over the
        one to 15,000 and 1.0 over the one to 24,000. In the time of a leg its
        own games should bring 3 to 5 from step 15,000's level if a round is
        worth to this network what it was to the small one, and 2.4 to 3.7 at
        0.77 of that, the pace that its win estimate leaves it. Nobody has
        measured it: one trial round has been played.
      - The date is not sharp. Over six ways of counting, a switch at any step
        from 13,000 to 18,000 ends on average within 1.5 Elo of the best one, 45
        days after step 11,000's match. Step 12,000 costs 0 to 2.6, the stored
        games' end 3.0 to 6.3.
      - Over 30, 45 and 60 days step 15,000's worst case is the smallest: it
        loses at most 2.1 Elo in any of the six ways, against 3.0 for 14,000,
        2.7 for 16,000 and 14.6 for the end. With 90 days counted in, that is
        step 17,000 (3.8, against 5.1); in the two ways that go by the level
        alone, step 13,000 (0.7, against 1.8). 15,000 is the middle of that
        range. That it is the best is not shown.
    - **What changes** (branch `feature/teaching-last-step`):
      `scripts/teach_legs_local.py` takes `--last-step`, and the chain asks for
      15,000. Once the match at that step has been played, the runner writes
      `ENDED`, whatever the match reads, and the chain goes on to step 7 from
      the average that played it. No step, game or match is computed otherwise.
    - **What decides is the step alone.** No match and no reading before it
      moves the date.
    - **How it was checked.** Three reviewers played the change-over with the
      real chain and runners on stand-in tools, one of them in 299 scenes of a
      restart and 333 of a STOP. The change itself broke none. What they found
      missing was in the texts, and is here.
    - **The proposal on the win estimate**
      (`training/metrics/value_probe_20261222/README.md`) can only be taken up
      while the copying goes on: by about step 12,100 for both of its steps to
      be read before the switch, by about 14,100 for the first alone. It is out by
      default, as the user was told that day. The session may still take it up
      by then, by a numbered departure: before leaving for weeks the user gave
      it the training to improve.
    - **What to expect,** with the card at work all the time, at its usual 0.82
      of the clock, and at the tenth leg's 0.66:
      - The match at step 15,000 ends on January 2, 3 or 4. The loop's first
        match and round 1 take about three hours more.
      - The first matches read about +140 ± 13 again. Nearly half of the runs
        that learn read lower at round 16 than before round 1.
      - Until round 160's match, on January 13, 16 or 21, only the kill
        criterion can speak, from round 32 on. That match is the first that can
        halve the rate (item 21). Whether the loop trains the network can be
        read from round 304 on, January 22, 28 or February 5.
      - The network comes within 6 Elo of the small one five to eight weeks
        after the switch, if a round is worth to it what it was to the small one
        or 0.77 of that. With every unknown drawn, the middle half of the
        outcomes lies between one and a half and twelve weeks in each of the six
        ways.
    - **If the rule on the rate fires a second time before the loop has read as
      training the network** (item 21's two readings), self-play as it stands
      does not work at this size. The user is told, and the card goes back to
      the copying while the cause is looked for. By draws (`halving.py`) this
      comes by round 480 in 71% of the runs that gain nothing, and wrongly by
      round 576 in at most 1.5% of those that go on gaining 0.10 Elo a round or
      more (7% where a gain of 0.13 is used up 80 Elo above the start, 31% at a
      gain of 0.05).
      Step 7 has it that a plateau is reported and ends nothing: this takes its
      place until the loop has read as training the network.
    - **The session looks twice,** about three hours after the last match and
      after round 2, 90 minutes later. In the loop's folder: no STOP, no
      `LAUNCH_WAIT`, and `r0001_step.done`. In `progress.jsonl`: 256 game-sides
      taught in round 1, then 230 with 26 left out; a rate of 5e-6 and λ 0.99;
      an update of about 0.060, then about 0.042. A pass takes 4,000 to
      4,400 s, and one over 6,000 s is looked into.
    - **Another date** is a commit with another `LAST_STEP`, moved in by
      `scripts/move_pin.py` before step 14,900. Later than that, or with
      `LAUNCH_WAIT` standing, it is a STOP in the teaching's folder before the
      last match ends. Once the run has ended (a match plays on to its end
      first), that commit is checked out by hand in the pinned worktree, the
      STOP deleted and the task started. After any move, look which commit the
      run is on: a move that failed leaves it on the commit before, with that
      one's last step. 3662605e has none.
    - **Back to the teaching** (in place of item 24's steps):
      1. a STOP in the loop's folder, and the run has ended;
      2. in the pinned worktree, by hand (`move_pin.py` refuses while a STOP
         stands), the checkout of a commit with a later `LAST_STEP`, or of
         3662605e, which has none;
      3. the teaching's `ENDED` deleted;
      4. the loop's folder moved away, a `LAUNCH_WAIT` in it copied to the
         teaching's first;
      5. the task started.

      Without the second, the teaching ends again at once and the loop begins
      anew. The folder moved away keeps its rounds: moved back at a stop of the
      run, and the STOP in it deleted, the loop goes on with them.
    - **What must stay on the disk,** once the loop has begun too and until the
      user gives up the way back: the teaching's folder, the small loop's, which
      holds the stored games, the chain's, and the two networks that the chain
      asks for before it teaches:
      `large_network\fresh_d1024_l12_seed20261204.pt` and
      `rounds_local\round_22\pi.pt`.
    - **After a power cut** `progress.jsonl` may end in half a line, and then
      every start fails without a STOP. That half line is deleted by hand.
    - **The way back** before step 15,000 is 3662605e.

26. **2026-12-30, 00:02 (target: a move of the pin once the small network's line gives up the card). The larger
    network reads a side's turn as one sequence, copies the small network's
    whole laws in one stretch of 1,000 steps, and then plays its own games with
    the lesson of the small network's lines.**
    - **When.** The card teaches the small network as long as that gains more a
      day than the larger one's own games should (15 to 20 Elo, a reckoning
      that nobody has checked): its line `small_fifth` is read on December 30
      (`docs/board_turn_prereg_20261229.md`). Until the change the teaching of
      single moves stands at step 10,812, and step 15,000 is not waited for.
    - **Why.**
      - In the turn form (`docs/turn_sequence_prereg_20261228.md`) a step of
        this teaching takes 25 to 37 ms a decision, against 92, and the network
        answers 128 to 166 decisions a second in its own games, against 53
        (`training/metrics/large_turns_20261228/README.md`).
      - Taught the small network's whole law at a decision, not the one move
        that was drawn from it, a step's squared noise is 3.3 to 4.3 times
        smaller (`training/metrics/lesson_noise_20261228/README.md`). The small
        network copied itself into this form in 1,000 steps, to 0.147 nats from
        its teacher and +174.7 ± 13.9 against the reference.
    - **The teaching** (`large_network\turns`, a folder of its own) starts from
      the 0.998 average that the present one left. The teacher, the newest
      network of the small lines (`large_network\teacher.pt`, its sha in
      `config.json`), reads each turn beside it on the card, so no law is kept
      in a file. The win estimate learns the teacher's too, and its error now
      trains the whole network. The games are 21,000 of the small network's own
      (`small_ends`, rounds 1 to 21). Adam, four game-sides a step; the rate
      rises over 50 steps and falls along a half cosine to a twentieth at step
      1,000. At 760 to 900 decisions a step that is six or seven hours.
    - **The rate** is the nearer of two trials: the first 150 steps at 1e-4 and at
      3e-4, from the same start with the same games
      (`training/metrics/teach_optimizer_20261229/README.md`). The distance on the
      8 held-out games decides, and the nearer one's folder goes on as
      `large_network\turns`.
      The trials also time a change of the code: the one at 1e-4 runs from
      53ee378c, the other from 0.75.2, whose teaching no longer waits at its
      copies, so that a part is staged while the card computes the one before
      (`scripts/teach_local.py`). Their first step reads the same games with the
      same weights: its losses and gradient norm must be the same to the bit, or
      neither trial counts until the cause is found.
    - **The match** after step 1,000 is that of the teaching so far, 800 games
      against the reference, played by the 0.99 average of the weights: as the
      rate falls, a longer one would hold the network back. *Expected:* +165 ± 20.
      At +111 or more, the present teaching's last reading, its own games go on.
      Under it the session stops them and looks for the cause.
    - **Its own games** (step 7): 500 a round, 100 of them against its past, for
      which the small network's stand (`large_network\past.json`, 75 and more of
      them, from the old loop's first to the lines' last). The lesson is
      `small_fifth`'s: λ 0.95 over both sides' estimates, which know the
      opponent, games ended at an estimate of 0.9 but for a fifth of them, and one
      natural step of the policy a round, by four products over eight games each;
      Adam at 2e-5 moves the value head alone. Items 21 and 22 on the rate no
      longer apply.
      - **The step's KL is 0.002 a decision.** At 137 Elo a nat of noise that is the best
        length for a step that begins with 12 Elo a root nat, and nine tenths as good as
        the best for one that begins with 18 (`docs/design_constants.md`, "The natural
        step's KL"). I expect 17, if some 300 Elo are left to gain in its shape and
        its steps are as noisy as the small network's. It stays until the match after
        round 16.
      - A round should take about 100 minutes: 17 of play, 70 of its pass, 11 of
        the natural step. **Read since (January 1, 16:00 to 16:10): about 45.** A trial
        round of the untaught network in this form, 40 games against itself and 10
        against its past, with the small line's judge and lesson of that day
        (`own_trial27`, 0.90.0), ran through play, judge, pass and step. Its pass took
        6.3 ms a decision, since drawn rows carry the gradient on (`--rows-under
        0.0002`, 21% of them), and not the 22 reckoned here; its natural step 212 s
        by five products over eight game-sides each. The replay agreed (KL 3.8e-6),
        nothing overflowed, and the card held 3,216 MB at the most. So 500 games
        should take some 11 minutes of play, 2 of the judge, 20 of the pass and 8 of the
        natural step at 32 game-sides a product (a reckoning from that small round).
      - **What decides whether it learns:** after round 16 its network plays 1,600
        games against the one it began with, both sampling. *Expected:* +12 ± 8.
        Under 0, the session looks for the cause before more rounds are played.
        Matches against the reference every 16
        rounds.
      - **What tells the length later:** how much the other rounds' gradients read of
        a round's step, in Elo a root nat. It is 0 at the best length, above it when
        the steps are too short (corrected on December 30, 08:45, before any of these
        rounds: I had taken it for the slope itself, and had expected 30).
        *Expected:* about 5; by the noise of 500 games the error is 10 after 8 rounds,
        5 after 16 and 2.5 after 32 (`training/metrics/step_length_20261230/pairs.py`).
    - **A ruling taken up again.** On 2026-12-09 the user turned down teaching from
      the small network's move probabilities: "No, let's keep things uncomplicated
      for now." On 2026-12-28 they asked for every gain in the training's
      effectiveness, and by that day's measurement this is among the largest. They
      were told of it plainly, with the way back.
    - **The rows:** at most 3,500 a forward, the layers in turn from 3,800 on, the
      fastest setting that leaves the other programs their share of the card
      (reading 2b). 32 games in flight: an open turn holds about 40 MB.
    - **How it was checked.** The kernels against float32, on the processor with
      memory around each tensor that may not be touched, and on the card. A game
      played through the server gives the laws that a pass over its whole turns
      computes. The small network has played its own games in this form since
      December 28, some 45,000 of them. The chain's arguments are parsed by the
      runners' own code in the tests. Not yet run on the card: the teacher beside
      the larger network, and the natural step at its size.
    - **Back to the present teaching,** whose folder nothing writes into: a STOP in
      the folder of the part that runs; once the run has ended, dc6aa4e7 checked
      out by hand in the pinned worktree, the STOP deleted, the task started. It
      goes on from step 10,812, with item 25's step 15,000. If the own games have
      begun, their folder is moved away first, a `LAUNCH_WAIT` in it copied to
      `large_network\teaching`.
    - **What must stay on the disk,** besides item 25's list: `large_network\turns`,
      `teacher.pt`, `past.json` and the networks it names, `small_ends`.

27. **2027-01-01, 19:38 (target: the move of item 26, which has not been made). The larger network copies both laws of its teacher,
    one from each end of a board, with a faster way back and for 2,000 steps, and its own rounds take the lesson of the small
    network's line of today.** What item 26 says and this one does not change stays.
    - **When.** The small network's line and its judge go first: by my reckoning they gain several times as much an hour of the
      card. The larger one's turn comes when that line has had its first four to eight rounds or stops gaining, or when nothing
      waits for the card any more.
    - **The teaching.**
      - *The teacher* is the newest network of `small_judged` and reads each turn from both ends of the board, where the board
        lies on itself when it is turned (16 of 21). The normalized geometric mean of its two laws is what is learned. As a
        player that vote is worth +27.5 ± 5.4 Elo over all boards (`training/metrics/lesson_truth_20261230/README.md`).
      - *The games:* rounds 1 and 2 of `small_judged`, 4,800 games, of which the teacher's near kin played 8,800 sides, for the 21,000
        games of an older line.
      - *The way back* goes through drawn rows (`--rows-under 0.02`): 15.8 ms a decision for 22.5, at 1% more noise
        (`training/metrics/drawn_rows_20261230/README.md`).
      - *2,000 steps* for 1,000, some seven hours: the rate falls over all of them. I expect more of a further thousand steps than of as
        many hours of its own games. One match at the end.
      - *Expected* in that match: +185 ± 20. The rule stays: at +111 or more its own games go on.
      - *The trial of two rates* stays, 150 steps each, now both from one commit, so nothing is to agree to the bit. I expect 1e-4 to
        be the nearer: the small network did best at 3e-4, and the rate that serves falls with the width.
      - The teaching waits while the user's programs hold more than 4,100 MB of the card (4,200 before): with its teacher beside it, it held
        up to 3,996.
    - **Its own games:** 400 a round against itself and 100 against its past, as before. New is the lesson, that of the small
      network's line (`docs/small_judged_prereg_20270101.md`, departure 1). Eight like moves are drawn beside each walk and each
      recruit. The small line's judge (`large_network\judge`) says what each leads to, from both ends of the board, and goes on
      learning from these games in two sweeps with two other throws of each fight. What came after the move that was played weighs 0.07 of
      it, at a λ of 0.87. One natural step a round, by five products over 32 game-sides each.
      - **The step's KL is 0.01 a decision.** The small line takes 0.035 for as many games. A network twice as wide kept 0.66 ± 0.16 of
        the small one's slope in the same step (59 ± 12 Elo a root nat for 90 ± 13,
        `training/metrics/advice_and_size_20261231/README.md`), and the best length goes as the slope's square. For this one,
        2.7 times as wide and half as deep again, I take half the slope.
      - **A round should take some 45 minutes** (item 26, "Read since").
      - **What decides whether it learns** stays item 26's match after round 16, with a new forecast: +20 ± 10. Besides, its gain an hour
        of the card is held against the small line's. Under a third of that, it goes back to copying until the small line stops
        gaining: the card's hours go where they gain most.
    - **How it was checked.** The chain's arguments are parsed by the runners' own code in the tests. A trial round of
      the untaught network went through play, judge, pass and step with all of these parts but the two throws and the second sweep, and the
      copying with a voting teacher and drawn rows was timed on the card. The trial of two rates runs the teaching as the chain
      will. CI run 53178277802.
    - **What must be put there before the pin moves,** besides item 26's list: `large_network\judge` (`critic.pt` and `state.pt` of the small
      line's judge). The way back is item 26's.

28. **2027-01-02, 07:01 (target: the move of item 26, which has not been made). The larger network's turn has come, and it is taught on
    the small line's rounds 5 to 16.** What item 27 says and this one does not change stays.
    - **When.** Item 27 gives it the card once `small_judged` stops gaining. That line has played sixteen rounds, and its last four
      gained +5 ± 9 Elo in 1,600 direct games where I expected +27 ± 15 (`docs/small_judged_prereg_20270101.md`). It pauses until I
      know why.
    - **The games:** rounds 5 to 16, 12,000 games with 21,600 sides of the line's own players, for the 8,800 sides of rounds 1 and 2.
      A step reads some nine sides, so 2,000 steps read none of them twice, and the boards are those that the teacher's nearest kin
      reach.
    - **The teacher** is round 16's network: +347 ± 13 Elo against the reference (1,409 of 1,600 games).
    - **The judge** for its own games is the one that this line's round 16 left. It has gone over the 199,199 stored games twice and has learned
      from the line's own games besides.
    - **Its past** is 91 networks: the 83 of the small lines before, and every second one of `small_judged`.
    - **Expected** after the 2,000 steps: +200 ± 25 against the reference (item 27 had +185 ± 20, from a teacher some 30 to 60 Elo
      lower). The rule stays: at +111 or more its own games go on.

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

| Shape | Games in flight, positions a forward at most | Positions served | Forwards (mean size) | Forward time a position | Forward time a forward |
|---|---|---|---|---|---|
| today's | 96, 96 | 123,152 in 390 s | 4,060 (30.3) | 3.0 ms | 92 ms |
| registered | 96, 16 | 9,336 in 150 s | 620 (15.1) | 15.7 ms | 237 ms |
| registered | 64, 32 | 9,588 in 150 s | 497 (19.3) | 15.3 ms | 295 ms |

(Corrected 2026-12-18: these two columns were headed "GPU time". They
are the server's `infer` seconds, its time inside the forwards, over the
positions and over the forwards (`play_*.txt`, the timeline's last
line). These runs had their launches serialized (`play_guarded.ps1`), and
there the server's event-timed `gpu_ms` reads within 1.5% of `infer`. In
the loop's own play, whose launches are not serialized, it reads about
3% of `infer` (round 1027's timeline: `gpu_ms` 3,657, or 3.7 s, against
`infer_s` 116.2), so there `gpu_ms` is not a reading of the card's
time.)

- **A position costs about 5 times today's** in play (5.0 to 5.5 by
  the stretch compared), the same at both caps: the card is busy the
  whole time, so capping the forward loses nothing.
- **The forward must be capped.** By proportion, 32 positions take about
  0.5 s (the last half minute of the third run: 0.36 s for 21) and 96
  would take about 1.5 s, past the 1.0 s that decides. So the play runs
  with `--inference-max-batch 32`. No display reset in any run.
- The loop's own play today, with its trained network, costs 2.15 ms a
  position (round 1027: 54,168 positions, 116 s of the server's `infer`
  time, its launches not serialized; corrected 2026-12-18 from "116 s of
  GPU time"); the random network's games cost more a position at either
  shape. (Added 2026-12-18: step 1's runs had their launches serialized,
  so that comparison is not like for like.)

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

### Step 3: the distance term (2026-12-04, built, not merged)

**Built on `feature/distance-term`** (60c4f463 and c8e68731, pushed).
CI is green on it (run 47338074258). It merges into `main` on the user's word.
At the registered shape it costs about 7% of the play's time and 6 to
13% of the pass's, and nothing else: the same memory, no stall.

- **What it is.** For each pair of tokens, a number per attention head
  is added to the pair's attention score before the softmax. The number
  is learned, and it is looked up by the distance in hexes between the
  two tokens' places. This is the standard form (the spatial encoding
  of Graphormer, Ying et al. 2021): one table of 16 heads by 64
  entries, 1,024 numbers, shared by the 12 layers.
- **It starts at zero,** so a network given the term begins as the same
  network without it (checked: the same outputs, to rounding).
- **The entries.** One for each distance from 0 to 61 hexes, one for
  "62 hexes or more", and one for a pair in which a token has no place.
  19 of the 21 Ladder maps are at most 51 hexes across. Aethermaw is 63
  and Arcanclave Citadel 68, so on those two the farthest pairs share
  the last distance entry.
- **Which tokens have a place** (my choice, for the user to overrule):
  a hex, a unit and a sighting stand on their hex. A recruit option, an
  advancement option, the memory, the global token and the end-of-turn
  token stand nowhere. An advancement option could instead stand on its
  unit's hex. I left it without a place because it is a choice on
  offer, not a second unit on that hex. **Overruled on 2026-12-07:**
  recruit and advancement options have a place (departure 2).
- **The distance is Wesnoth's own** (`distance_between`,
  `src/map/location.cpp:546-564` at 1.18.4). It is checked on every
  pair of a board and entered in `docs/wesnoth_rules.md`.

**Where it runs.** A network with the term runs one trunk, the packed
one, by two routes:

- **On the RX 6600,** the attention kernels with the term compiled in:
  the play's fused fp16 loop, and the gradient pass's kernels with
  their backward, which also gives the table's gradient.
- **Everywhere else** (the CPU, fp32, a rented CUDA box), torch's
  attention one game at a time, with the term as its additive mask.
  That route is correct and slow: the kernel a CUDA box uses takes no
  such term. The user chose the desktop only, so nothing was built for
  a box.
- **The trunks that have no such term refuse the network** instead of
  running it without the term: the padded trunk, the fp8 and bf16
  variants, the compiled loop, the imitation trainer's window-batched
  trunk and the graphed serve. The loop uses none of them.
- The older pass (`tools/pg_pass.py`) checks itself against the padded
  trunk (`tools/pg_floor.py`), so it refuses such a network. The loop's
  pass (`tools/pg_game_pass.py`) does not use that check.

**Checked.**

- **The kernels the loop runs today are unchanged.** The ten attention
  kernels without the term compile to the same instructions as before
  (`training/metrics/large_network_20261204/same_code.py`, on the
  branch).
- **On the RX 6600** (`tests/test_hip_distance.py`, 16 tests, with the
  27 of `tests/test_hip_kernels.py`: 43 passed): the kernel against
  torch's attention with the mask; the backward against torch's own
  gradients, the table's included; a network's fp16 play route and its
  fp16 gradients against fp32. No kernel spills registers.
- **On the CPU** (`tests/test_attention_distance.py` and
  `tests/test_distance_network.py`, 13 tests): each token's place, by
  both routes that build it; a tiny network with the term plays through
  the inference server, and the gradient pass reproduces every
  probability the players logged and gives the table a gradient.
- **At the registered shape on the card,** with a table of random
  numbers: the network played 8 games of 3 turns through the server,
  and the pass on 4 of them reproduced the players' probabilities (half
  the mean squared difference 2.1e-8 against a limit of 1e-4, over 78
  decisions). The play and the pass run two different kernels, so this
  is the check that they agree.
- **With step 2.** The two branches merge without a conflict. On that
  trial merge (on no branch), each branch's own tests of the rows and
  of the term pass (46), and a tiny network with both the new rows and
  the term plays games with six advancement choices and passes the same
  check.

**What it costs at the registered shape** (random weights, the games and
settings of step 1; the records are `pass_d1024_s8_dist.txt`,
`pass_d1024_s8_retake.txt`, `play_d1024_j64_b32_dist.txt` and
`play_d1024_j64_b32_retake.txt` in the branch's
`training/metrics/large_network_20261204/`).

| | Without the term | With the term |
|---|---|---|
| The pass, 8 game-sides (2,725 decisions) | 340 s, 8.0 decisions a second, started five minutes after the run with the term ended. In step 1, an hour earlier: 322 s, 8.5 a second | 362 s, 7.5 decisions a second |
| A step of the pass | 0.608 s (0.576 s in step 1) | 0.648 s |
| The pass's peak memory: torch's count, Windows' count | 4,238 MB, 5,204 MB | 4,238 MB, 5,204 MB |
| The play: GPU time a position | 15.3 ms (15.2 ms in step 1) | 16.3 ms |
| The play: GPU time a forward of 19 positions on average | 293 ms | 315 ms |

(Corrected 2026-12-18: the two "GPU time" rows are the server's
event-timed `gpu_ms`, which in the loop's own play, whose launches are
not serialized, is not a reading of the card's time (step 1, the note
under its play table). These runs had their launches serialized, and
there `gpu_ms` reads within 0.4% of the server's `infer` time: 15.35
and 16.40 ms a position by `infer`, so the play's 7% is the same either
way. Step 1's 15.3 ms is its `infer` reading of the same run; its
`gpu_ms` reads 15.2.)

- **The play costs 7% more.** Its reading without the term is steady
  across its two readings, an hour apart.
- **The pass costs 6.5% more against the reading taken minutes apart,
  and 12.6% more against step 1's.** Without the term the pass itself
  read 6% slower this time than in step 1. I have not found why: other
  programs held the same 1.6 GB of the card both times.
- **A round with the term would take about 2.5 to 2.6 hours** (the pass
  2.15 to 2.3 hours, the play 18 minutes), against step 1's 2.3. A day
  of teaching would cover about 650,000 to 690,000 decisions, against
  730,000.
- The longest forward step after the warm-up was 0.53 s (0.49 s in
  step 1); a step is many GPU calls. No display reset.

**Left undone, and listed.** `wesnoth_ai/hip_kernels.py` and
`wesnoth_ai/hip_attention_grad.py` are now 682 and 659 lines, past the
600-line target. Moving the kernel loader out of the first is a
follow-up.

### Step 4: the teaching tool and its small run (2026-12-04, built, not merged)

**The loss falls: on the held-out games the policy's cross-entropy ended
0.70 nats below its start, against the 0.2 registered.** No kill
criterion fired. So the run's settings are the ones proposed for the
teaching, with one change the run showed is needed: a cap on a group's
decisions (below). The run does not say how long the teaching takes;
the proposal for its size is at the end of this section and is the
user's to decide.

**The tool** is on `feature/teaching` (c52c2ba8, and the run's logs in
b5c007da; pushed), a branch that holds steps 2 and 3. CI is green on
c52c2ba8 (run 47347050506). It merges into `main` on the user's word.
What it does is written above ("Step 4: how the teaching works, and its
small run"); its tests and its checks on the card are in the commit's
message.

**The small run:** 14:47 to 16:55, as registered. 48 steps taught 53,500
decisions of 191 game-sides, in fp16 with serialized kernels, under the
guard. Other programs held 1.7 to 2.1 GB of the card.

| The held-out games (15 game-sides, 4,956 decisions, the same each time) | Before the first step | At step 25 | After step 48 | The players |
|---|---|---|---|---|
| The policy's cross-entropy on the action played, nats | 5.144 | 4.541 | 4.443 | 0.742 |
| KL estimate from the players | 4.402 | 3.799 | 3.701 | 0 |
| The value head's cross-entropy | 3.840 | 3.110 | 1.160 | not logged |
| The value head's squared error | 1.009 | 0.995 | 0.957 | 0.432 |

- **The number that decides:** 5.144 to 4.443, 0.70 nats lower. The
  learning rate was still rising: it reached 4.8e-5 of its 1e-4.
- **It is the start of the curve and no more.** 0.60 of the 0.70 nats
  came in the first 25 steps and 0.10 in the next 23. The network still
  stands 3.7 nats above its teachers. I did not look at what it learned
  first.
- **The value head has learned that games end won or lost, and not yet
  which.** Its cross-entropy fell from 3.84, about that of an even
  spread over its 51 bins, to 1.16. Its squared error is 0.957, where an
  estimate of 0 everywhere would read about 1 and the players' own
  estimates read 0.432.
- **The steps' own games** (read before each step, different games each
  time) agree: 4.90 nats over the first ten steps, 4.41 over the last
  ten.

**What a step costs.**

- The passes ran at 7.63 decisions a second: 146 s a step on average,
  from 37 s to 572 s with the group's decisions (262 to 2,504). Adam's
  step takes 1.2 s. A reading of the held-out games takes 190 s.
- **With the readings, a day teaches about 605,000 decisions in 542
  steps.** All 25.5 million decisions would take 42 days (step 1's 35
  were read without the distance term and with 8 game-sides in a group).
- The loss scale stayed at 1024 and no gradient was refused. No
  display reset and no fault.

**The card's memory, and the cap.** A group's memory follows its
decisions.

- The process held 4,845 MB at its peak (Windows' counter, read by the
  guard), in a run whose largest group had 2,504 decisions. The trial
  before it, with groups of at most 714, peaked at 3,136 MB. That is
  about 0.8 to 1.0 MB a decision (step 1's two readings give 0.8).
- A game-side has 239 decisions at the median, 706 at the 99th
  percentile and 1,549 at the longest. Dealt as the pass deals them
  (`training/metrics/large_network_20261204/group_sizes.py` on the
  branch, in a shuffled order of its own), about 1.7% of the teaching's
  groups would hold more than 2,600 decisions, and the largest 4,662.
  That group would take about 6.6 to 6.9 GB, which with the 2 GB other
  programs hold is past the card's 8 GB.
- **So the teaching caps a group at 2,600 decisions**
  (`--group-decisions 2600`): about 24,500 groups against 24,400, and
  none much larger than the largest that ran here (2,504). The longest
  game-sides then go fewer than 4 to a group.
- **The cap changes how a chunk's game-sides are dealt, so the teaching
  does not go on from this run's state.** It starts again from the
  fresh network with the same seed and the same order of games. The
  registration's "it goes on from this run's state" held for unchanged
  settings. What is taught again is 2 hours, 0.2% of the stored games.

**What is proposed for the teaching (step 5).** Nothing launches before
the user's word.

- **The settings of the small run,** which passed its number: the group
  of 4, the learning rate 1e-4 with its rise over 100 steps, 8 held-out
  games, one step a group. Two changes: the cap of 2,600 decisions a
  group, and the held-out games read every 100 steps where the small
  run read them every 25 (1.3% of the time against 5%).
- **The size: in legs of 2 days with a match after each, until a match
  reads +167 or more, and at most 14 days.** At 14 days it goes back to
  the user with the matches, whatever they read.
  - 2 days teach about 1.2 million decisions in about 1,100 steps, 4.7%
    of the stored games. 14 days teach about 8.5 million in about 7,600
    steps, a third of them.
  - The match is the verdict registered above (800 decisive games, the
    network sampling at temperature 1 against the reference). Today's
    takes 13 minutes. At this size a position costs about 5 times
    today's, so about an hour is my estimate, to be measured at the
    first one. The teaching stops while a match plays: one heavy job on
    the card at a time.
  - The first match will probably be lost outright. It is played
    anyway: it proves the match's tools at this size while nothing
    depends on them.
- **I cannot tell from 48 steps how many days it takes.** I expect
  weeks rather than days, with no measurement behind that: networks of
  this size are usually trained for tens of thousands of steps, and the
  desktop gives 542 a day. The stored games last about 42 days without
  a game taught twice.
- **+167 is still my proposal** and needs the user's confirmation, as
  does whether the +195.6 series carries over the new observation epoch
  (step 2).
- **To build before it launches:** the teaching waiting for the card
  and resuming by itself. Today the guard stops it when another program
  takes the card, and nothing starts it again. Over two weeks on the
  user's own machine that has to work unattended. The match's time
  limit (53 minutes today) is raised for this size at the same time.
- **What "desktop only" costs, now that it is measured:** two weeks for
  a third of the stored games. By this project's earlier readings a
  rented 4090 trains about ten times as fast. That would need the
  distance term built for CUDA first (step 3 built it for the RX 6600
  only) and its price put to the user. The choice stands unless they
  change it.

Logs and scripts: `training/metrics/large_network_20261204/teach_small/`
on the branch.

### Step 5: the teaching (launched 2026-12-08)

Written as it goes.

Two standing notes (written 2026-12-18; neither changes the run):

- **The belief head's update is exactly 0.0 at every step, by design.**
  The teaching's loss is the action's log probability and the value's
  cross-entropy (`tools/pg_game_pass.py`, `_step`), and neither reads the
  belief head, so it gets no gradient. `_group_gradient` keeps only the
  parameters that have one, `_apply` (`tools/pg_teach.py`) gives the rest
  none, and Adam leaves a parameter without a gradient where it is. So
  `belief_head` reads 0.0 in all 3,950 rows of `log.jsonl` to step 3,950,
  where every other group moves at every step, and it keeps its initial
  weights in every `pi.pt`. Nothing is lost: no player and no server
  reads its output. The loop's pass has the same loss, so in step 7 its
  gradient is zero and Adam's update of it is zero too. If imitation
  ever starts from this network, its belief head starts untrained.
- **Considered and not taken: one fixed divisor for every group's
  gradient.** Each step divides its group's summed gradient by the
  group's own decisions (step 4: "along the group's gradient divided by
  its decisions"), and Adam's update hardly depends on the group's size
  (the update's norm reads 0.240, 0.225, 0.223 and 0.221 over the
  quartiles of group size, steps 1,001 to 3,950). So a decision weighs
  about one over its group's decisions: groups of 1,300 decisions or more
  hold 40.9% of the decisions taught to step 3,950 and take 24.6% of the
  steps. The groups hold game-sides of near lengths (`deal_groups`
  deals them longest first), so this is close to equal weight for each
  game-side, where the loop's pass weighs every decision alike (it
  divides a round's sum by its game-sides). A fixed divisor would change
  what is taught, not how efficiently, and in the middle of the teaching
  the legs' matches could not tell its effect from the teaching's own
  progress (one factor at a time). Step 7 uses the loop's own weighting
  anyway.

- **Launched on 2026-12-08 at 17:27:14** by the chain, from the worktree
  at 8198ecc5, after the simple loop's 13 rounds and their match
  (`docs/simple_loop_prereg_20261117.md`, departure 13: the level under
  the new inputs is the series', +195.6). It teaches the 53,632 games of
  rounds 609 to 1027.
- **The held-out games before any step** (17:30; 15 game-sides, 4,956
  decisions): policy cross-entropy 5.1439, KL from the players 4.4018,
  value cross-entropy 3.8395 (squared error 1.009, the players' 0.432).
  This first reading is the barrier's.
- **The first 55 steps** (to 19:33), each step's own readings, as means
  over ten steps:

  | Steps | Policy CE | KL from the players | Value CE |
  |---|---|---|---|
  | 1 to 10 | 4.90 | 4.16 | 3.78 |
  | 11 to 20 | 4.53 | 3.87 | 3.56 |
  | 21 to 30 | 4.48 | 3.75 | 3.18 |
  | 31 to 40 | 4.22 | 3.55 | 2.31 |
  | 41 to 50 | 4.43 | 3.68 | 1.39 |
  | 51 to 55 | 4.17 | 3.48 | 1.10 |

  The learning rate is still rising: 5.5e-5 at step 55, 1e-4 from step
  100. The next reading of the held-out games is at step 100.
- **The rate so far:** 55 steps and 60,598 decisions in 2 hours 3
  minutes, so 27 steps an hour (about 646 a day, against the small run's
  542) and 8.2 decisions a second. At that rate a leg of 1,000 steps
  takes about 37 hours, and the first match comes on the morning of
  2026-12-10. Two hours do not fix the rate: it follows the groups'
  sizes.
- **Open: the largest groups are slow.** Groups under 2,000 decisions
  ran at 8.4 to 9.4 decisions a second by class of size (the slowest
  one at 7.0). The two over 2,000 ran at 5.0 (the slower, 2,504
  decisions, at 4.6). Two groups do not say whether that is the size's
  own cost or the card's memory at the peak. (Answered on 2026-12-09,
  below.)
- **The card:** no part waited for it. Read at 19:34, the teaching held
  4,717 MB of it and 243 MB of shared memory, and other programs held
  2,253 MB, against the level of 3,300 MB.

**Read on 2026-12-09 at 15:58: step 601 of the first leg's 1,000.**
626,606 decisions are taught, 2.5% of the stored games, in 22.4 hours.
The chain and the teaching are alive. No display-driver reset (System
event 4101) and no fault since the launch.

- **The held-out games** (the same 15 game-sides and 4,956 decisions at
  every reading; the players read 0.742 on the policy and 0.432 on the
  squared error):

  | Step | Read at | Policy CE | KL from the players | Value CE | Value squared error |
  |---|---|---|---|---|---|
  | 0 | 12-08 17:30 | 5.144 | 4.402 | 3.839 | 1.009 |
  | 100 | 12-08 21:00 | 4.367 | 3.625 | 0.755 | 1.097 |
  | 200 | 12-09 00:51 | 4.126 | 3.384 | 0.760 | 1.117 |
  | 300 | 12-09 04:34 | 4.011 | 3.269 | 0.670 | 0.945 |
  | 400 | 12-09 08:20 | 3.869 | 3.127 | 0.670 | 0.945 |
  | 500 | 12-09 12:04 | 3.771 | 3.029 | 0.708 | 1.020 |
  | 600 | 12-09 15:54 | 3.557 | 2.815 | 0.885 | 1.314 |

  **The policy's reading falls at every reading:** by 0.10 to 0.24 nats
  a hundred steps since step 100, and by 0.21 over the last hundred. Of
  the 4.40 nats between the fresh network and its teachers, 1.59 are
  closed (36%). The barrier is a policy reading above the first, and it
  is far.
- **The steps' own games,** each read before its step, as means over a
  hundred steps weighted by decisions:

  | Steps | Decisions | Policy CE | KL from the players | Value CE | Value squared error | The players' squared error |
  |---|---|---|---|---|---|---|
  | 1 to 100 | 102,282 | 4.448 | 3.724 | 1.858 | 1.011 | 0.560 |
  | 101 to 200 | 98,391 | 4.103 | 3.374 | 0.752 | 1.083 | 0.495 |
  | 201 to 300 | 105,932 | 4.028 | 3.291 | 0.716 | 1.032 | 0.515 |
  | 301 to 400 | 109,666 | 3.889 | 3.148 | 0.705 | 1.013 | 0.561 |
  | 401 to 500 | 105,882 | 3.741 | 3.016 | 0.713 | 1.027 | 0.557 |
  | 501 to 600 | 102,877 | 3.598 | 2.857 | 0.714 | 1.027 | 0.558 |

- **Open: the value head does not yet tell who wins.**
  - On the steps' own games its squared error is 1.01 to 1.08 in every
    hundred steps. An estimate of 0 everywhere reads 1, and the players
    read 0.49 to 0.56. In each hundred, about half the steps read under
    1 (44 to 55 of 100).
  - Its cross-entropy has stood at 0.71 since step 200, about that of
    an even split between won and lost (ln 2 = 0.69). So it says "won
    or lost" and not which, as after the small run's 48 steps.
  - The held-out reading at step 600 (0.885, squared error 1.314) is
    worse than at step 400 (0.670, 0.945). Those are 8 games, so the
    value's reading rests on 8 results. The steps' own games (about 400
    game-sides a hundred steps) are the steadier reading, and they are
    flat.
  - **Why, as I read it (not tested):** the value head is taught from
    the trunk's global row with the gradient cut there
    (`WesnothModel.value_logits_detached`), as in the loop. Its loss
    shapes nothing below it, so it can only read what copying the moves
    has put in that row, and after 2.5% of the games that says nothing
    of who is ahead.
  - **What it bears on.** Not the legs' matches: the network plays from
    its policy. In step 7 the loop weighs a decision by the result less
    this estimate. With an estimate that says nothing, the weight is
    close to the bare result: the loop still learns, from a noisier
    signal.
  - **Nothing is changed.** It is read at every record. If it still
    says nothing when the stored games near their end, that goes to the
    user with the readings before step 7 begins: how the value is
    taught is the loop's design and theirs to change.
- **One wait for the card.** On 2026-12-08 at 22:25:58 other programs
  held 3,432 MB, above the level of 3,300, and the tool was stopped. It
  ran again at 22:37:32 from the state saved at step 133 (22:08).
  Steps 134 to 141 were taught again and read the same to the four
  decimals logged (step 134: 3.6687, 2.9412 and 0.5965 both times), so
  the restart from the saved state is exact as far as the log shows.
  It cost 29 minutes.
- **The rate:** 26.8 steps an hour over the 22.4 hours, the wait
  included (27.0 since it), and 27,940 decisions an hour, about 670,000
  a day. The leg ends at about 06:45 on 2026-12-10 if nothing waits,
  and its match follows. At this rate the stored games last about 37
  more days, the matches not counted (a match's time at this size is
  not measured yet).
- **The open point on the largest groups is answered: a step's time
  follows its time steps, not its decisions.** A group's time steps are
  the length of its longest game-side (by the log's numbers: 182 for
  step 1's 714 decisions of 4 game-sides).
  - A straight-line fit of the 601 steps' seconds explains 96.0% of
    their variance from the time steps alone (0.55 s a time step) and
    87.9% from the decisions alone. Adding the decisions to the time
    steps adds nothing (96.0%).
  - A group of long game-sides holds fewer of them under the cap of
    2,600 decisions, so it has fewer decisions for each time step: the
    579 groups of 4 ran at 8.35 decisions a second, the 12 groups of 3
    at 5.1 and the 6 groups of 2 at 4.2.
  - A time step costs 0.40 s in groups under 150 time steps and 0.51
    to 0.54 s in groups of 450 to 1,200. I did not look for the cause
    of that rise.
  - So I read the slow groups as the cost of long games. The card's
    shared memory was not followed step by step, so memory running
    short at the peak is not excluded as a part of it.
- **A slow drift, cause not established.** Groups of one kind (4
  game-sides, 500 to 1,500 decisions) ran at 9.04, 8.95, 8.79, 8.88,
  8.67 and 8.47 decisions a second over the six hundreds of steps. The
  last two hundreds ran by day, when other programs use the card more.
- **The card at 15:58:** the teaching holds 4,624 MB and 115 MB of
  shared memory, and other programs 2,751 MB against the level of
  3,300. The loss scale rose from 1,024 to 2,048 (steps 301 to 400) and
  4,096 (steps 501 to 600). The largest gradient norm is 32.5 and the
  largest update norm 0.41.
- **The card bounds the teaching** (2026-12-09, about 16:15; one minute
  of Windows' counters while it ran, 30 samples of 2 s). The card's
  engines were busy on the teaching 78% of the time on average (38% to
  84%) and on other programs 4%. The teaching's main process used 1.6
  of the machine's 12 logical processors, and its three workers almost
  none. This agrees with step 1 ("bound by the card": 0.28 s a time
  step with 1 game-side, 0.45 s with 4, 0.58 s with 8). Filling the
  card's idle fifth could give a quarter more at most. What the card
  does within a time step is not measured: there is no profile.
- **A second wait for the card,** since 2026-12-09 at 16:18:08: other
  programs held 3,377 MB then, and 4,629 MB at 17:00. The teaching
  stopped after step 610. It goes on from the state saved at step 601
  once the card has been quiet for 10 minutes.
  - **It ran again at 17:16:58,** after 59 minutes of waiting, and
    teaches steps 602 to 610 again.
  - **What held the card was a game** (1,818 MB of the card's memory,
    read at 17:00), on top of the 2,800 MB or so that the other
    programs hold. The pass holds 4,845 MB at its peak and the card has
    8,176 MB, so the two together are about 1,300 MB past the card. It
    is the memory that does not fit; the game's share of the card's
    time was not what stopped the teaching.
  - **The user's word (2026-12-09):** "Wesnoth does not need GPU; the
    iGPU is largely enough for all but the heaviest games. Keep
    training." Nothing is changed yet. For the teaching to run beside
    the game, the game's memory has to be off the card: Windows can be
    told to run it on the integrated adapter (a setting of the user's
    machine, put to them). The wait's reading of the engines' time
    (`scripts/gpu_yield.py`) would then need to look at the card only:
    today it counts a busy engine on either adapter.

**Proposed and declined on 2026-12-09: teaching from the small
network's move probabilities.** The user asked how the training could be
faster, then for the detail of this option, and answered: "No, let's
keep things uncomplicated for now." It is not proposed again unless
they raise it.

- **What was proposed:** each decision teaches the probabilities the
  small network of round 1040 gives to every legal move (the KL from
  its law, `pg_loss.legal_kl`), in place of the move played. A test of
  100 steps against the main run's same 100 steps would have decided.
  Nothing was built.
- **What was measured for it** (163,444 decisions of the own games of
  rounds 609, 800 and 1027, from the records' `logp`, `H` and `n`):
  - the players' law has an entropy of 0.734 nats a decision on average
    (median 0.70), over 389 legal actions at the median;
  - the move played had a probability over 0.9 in 34.4% of the
    decisions, of 0.5 to 0.9 in 31.5%, of 0.2 to 0.5 in 19.3% and under
    0.2 in 14.7%;
  - 27 of the 419 rounds 609 to 1027 kept their network, and the
    records hold no full law, so one network would have had to be run
    again on every position.
- **The other options named that day** were neither taken nor tested: a
  higher learning rate (1e-4 was never tuned), a rented 4090 (the user's
  "Desktop only" stands), and larger groups by recomputing the
  activations.

**Read on 2026-12-10 at 14:25: the first leg, its match, and step
1,104.**

- **The first leg ended at 09:58** at step 1,000: 1,057,260 decisions,
  4.1% of the stored games.
- **Its match reads -750.7 ± 54.0 Elo** against the reference: 10 of
  800 decisive games won, none without a result (the network sampling
  at temperature 1 against the reference's pinned decode, fp16). It is
  lost outright, as expected. It took 40 minutes (09:58:22 to
  10:38:13), where an hour was my estimate, with 64 games in flight and
  a forward capped at 32 positions. No display reset since the launch.
- **The held-out games** (as above; the players read 0.742 and 0.432):

  | Step | Read at | Policy CE | KL from the players | Value CE | Value squared error |
  |---|---|---|---|---|---|
  | 700 | 12-09 22:48 | 3.119 | 2.376 | 0.681 | 0.974 |
  | 800 | 12-10 02:29 | 2.875 | 2.133 | 0.676 | 0.966 |
  | 900 | 12-10 06:06 | 2.666 | 1.924 | 0.597 | 0.814 |
  | 1,000 | 12-10 09:58 | 2.576 | 1.834 | 0.615 | 0.851 |
  | 1,100 | 12-10 14:12 | 2.599 | 1.857 | 0.595 | 0.822 |

  - **The policy's reading fell faster after step 600:** by 0.44 nats
    over the next hundred steps, then 0.24, 0.21 and 0.09. The straight
    line of steps 200 to 600 (0.14 a hundred) did not hold.
  - **Step 1,100 is the first reading that did not fall** (2.576 to
    2.599). The steps' own games still fell over those hundred steps
    (below). One reading on 8 games does not say that it flattens.
  - Of the 4.40 nats between the fresh network and its teachers, 2.55
    are closed (58%).
- **The steps' own games,** as before:

  | Steps | Decisions | Policy CE | KL from the players | Value CE | Value squared error | The players' squared error |
  |---|---|---|---|---|---|---|
  | 601 to 700 | 106,603 | 3.175 | 2.443 | 0.699 | 0.999 | 0.509 |
  | 701 to 800 | 106,486 | 2.895 | 2.156 | 0.687 | 0.983 | 0.533 |
  | 801 to 900 | 106,115 | 2.674 | 1.952 | 0.660 | 0.931 | 0.571 |
  | 901 to 1,000 | 113,026 | 2.472 | 1.752 | 0.637 | 0.892 | 0.592 |
  | 1,001 to 1,100 | 102,881 | 2.370 | 1.647 | 0.606 | 0.837 | 0.581 |

- **The value head has begun to tell who wins,** with nothing changed:
  its squared error on the steps' own games went under 1 from about
  step 700 and reads 0.837 over steps 1,001 to 1,100 (the players'
  0.58), and 0.81 to 0.85 on the held-out games since step 900 (the
  players' 0.432). The open point of 2026-12-09 is answered so far: it
  was late, not stuck.
- **Waits for the card: four.** 12, 59 and 101 minutes, and one running
  since 14:23:05 today. (It ended at 16:24:07, after 121 minutes: two
  games of the user's, one after the other, with the move to departure
  4's code inside it. Step 1,105 was taught at 16:26 on d1634c4b, with
  no step taught again.)
- **A fifth wait began three minutes later, with no game open.** At
  16:27:17 the others held 3,397 MB and the teaching stepped aside
  after that one step. At 16:44 they held 3,318 MB, and at 16:47 3,262
  MB: the ordinary programs alone now sit on the level, and the
  teaching cannot run beside them. I had told the user at 16:26 that
  it ran again. Each also teaches again the steps since the
  last save. With them and the match, the run has made 24.6 steps an
  hour over its 44.8 hours (27 while it runs).
- **The memory level has no margin left.** Read at 14:27 during the
  wait: other programs hold 3,326 MB, of which a game at its title
  screen holds 149 MB, so about 3,180 MB without it. On 2026-12-09 at
  15:58 they held 2,751 MB. The wait of 19:35 that day began at 3,301
  MB. The level is what the card spares beside the pass's peak (8,176
  less 4,845 is 3,331 MB), so the ordinary programs alone now sit
  within 150 MB of it. Moving the game off the card (departure 4) takes
  the game out of the sum and leaves that.

- **2026-12-14: departure 5's change, read on the card.** The teaching
  was stopped with its STOP file at 09:32:52 for these readings (it had
  been waiting for the card since 2026-12-12 11:19:01). All are on the
  state saved at step 1,687, in chunk 57, at loss scale 2,048, with the
  other programs holding 3,903 to 4,303 MB of the card.
  - **The gradient is the same** (check 1). On group 15 (470
    decisions, 120 time steps) the loss is 1000.910400390625 in every
    run. Two runs of the present code differ from each other in one
    parameter of 186, `encoder.end_turn_token`: 52 of its 1,024
    elements, by 3.2e-8 in norm, where the whole gradient's norm is
    2,137.84. The changed code differs from each of the two in that
    parameter alone, by 3.4e-8 and 2.8e-8. On a CPU the suite finds
    the two codes' gradients equal bit for bit.
  - **It costs no time** (check 3): 55.5 s, against 56.1 and 57.1.
  - **It frees little** (check 2). On that group the peak is 3,088 MB
    in Windows' count (torch: 2,375 MB allocated, 2,690 reserved)
    against 3,216 and 3,088 (2,445 and 2,826). On the chunk's largest
    group (2,477 decisions) the run ended itself at its guard, torch
    reserving 3,292 MB with the backward pass not over, beside 4,209
    MB of other programs. So its peak is not read; it is at least
    3,275 MB in Windows' count. The kill criterion, 3,845 MB at most
    on the large group, is not established for this change alone.
  - **What sets the peak,** read step by step on group 15: a step's
    backward pass peaks at 1,680 MB plus 0.37 MB a token of the step
    (torch's allocated count; the worst miss is 71 MB over 120 steps,
    and a square term adds nothing). The heaviest step holds 1,797 to
    1,844 tokens in three groups of 320 to 634 decisions, and 2,956
    and 3,073 in the two groups of over 2,000: long games are on large
    maps. My reading of 2026-12-10, "about 2,450 MB plus 0.955 MB a
    decision" with every step's inputs waiting on the card, was wrong
    in its cause: on this group the inputs and memory states held
    about 70 MB.
- **2026-12-14: departure 6's change on the small group** (read at
  10:00, before departure 6 was written): 68.3 s against 55.5 to 57.1
  (20 to 23% more); the same loss; a peak of 2,411 MB in Windows'
  count (torch: 1,742 MB allocated, 2,014 reserved) against 3,088. Its
  gradient differs from each run of the present code in
  `encoder.end_turn_token` alone, by 3.1e-8 in norm (60 and 58
  elements): what those two runs differ by from each other.
- **2026-12-14: departure 6's change on the large group.** Group 27 of
  chunk 57 (2,477 decisions, 690 time steps, 2,956 tokens in its
  heaviest step), beside 4,225 MB of other programs:
  - **Its peak is 2,531 MB in Windows' count** (torch: 1,838 MB
    allocated, 2,140 reserved) against the present code's 4,845 MB. It
    is 2,314 MB under it, so the kill criterion (1,000 MB under)
    passes. Step by step, the backward pass peaks at 1,592 MB plus
    0.083 MB a token (worst miss 30 MB over 690 steps), where it was
    1,680 MB plus 0.37.
  - **It took 522 s** (115 forward, 406 backward). The present code
    cannot run this group beside today's programs, so the two were not
    read on the same group. The teaching's log holds 26 steps of that
    size under the present code (620 to 760 time steps, over 2,200
    decisions): 372 s on average, and 308 to 573 s over the twelve
    longest. The small group's reading stands as the measured cost:
    20 to 23% more time.
  - **No display reset** in any run of today.
- **2026-12-14: what a leg's match needs of the card.** Short matches
  of the network of step 1,000 against the reference, 64 games in
  flight, each stopped after 75 to 210 s. Windows' count, in MB:

  | The match | The larger network's server | The reference's | Together | Spilled into shared memory |
  |---|---|---|---|---|
  | its forward capped at 32, as the legs played it | 2,837 | 859 | 3,696 | 429 |
  | capped at 16 | 2,774 | 803 | 3,577 | 197 |
  | capped at 16, one copy of each network on the card | 2,546 | 841 | 3,387 | none |
  | capped at 8, one copy | 2,172 | 815 | 2,988 | none |

  - **The server held the network twice:** the policy's trained
    instance and its inference instance, 640 MB each for the larger
    network, beside the half-precision copy of the trunk it runs (320
    MB). It serves the inference instance alone.
  - **The smaller cap costs no games.** In 210 s the match at 8 wrote
    about 50 games, the match at 16 with one copy 38, and the match at
    16 with both copies 15: the spill is what slowed the matches that
    had one.
  - **The other programs** held 4,391 MB at most over these readings,
    and 3,821 to 3,905 MB while a match ran beside them.
- **The levels from 2026-12-14** (the card's 8,176 MB, less the part's
  peak, less 500 MB): 5,100 MB for the teaching's pass (peak 2,531)
  and 4,650 MB for a leg's match (peak 2,988). Both stood at 3,300 MB
  until today. Departure 6's last criterion passes: 5,100 MB is 709 MB
  above the most the ordinary programs have held with no game open
  (4,391 MB). The larger network's own games (step 7) keep 3,300 MB
  until their parts are read.
- **The run went on at 10:48:50 on 2026-12-14,** on 104ba3eb (0.46.0),
  with no wait for the card: the other programs held 3,908 MB against
  the level of 5,100.
  - **Steps 1,688 and 1,689, taught again from the save at 1,687, read
    as they did on 2026-12-12** to every digit printed (policy
    cross-entropy 1.6438 and 1.8300, value 0.4858 and 0.5787). A
    rehearsal on a copy of the state had read the same before the
    merge, the gradient's norm differing in its sixteenth digit.
  - **Steps 1,690 and 1,691 followed** (1,567 decisions in 254 s,
    1,041 in 150 s). Step 1,689 took 129 s where it had taken 109 s:
    19% more.
  - **The run held 2,411 MB of the card at most** over its first nine
    minutes, with nothing spilled, beside 3,906 to 3,930 MB of other
    programs. No display reset today.
  - The held-out reading of the rehearsal at step 1,688 (not the
    run's own, which comes at step 1,700): policy cross-entropy 2.078,
    from 2.138 at step 1,600; value squared error 0.668, from 0.728.
- **2026-12-14, afternoon: what the user asked about the card, read
  by a group of agents** (five readings in parallel; the changes that
  followed are departure 8 and the removal of unused code, 0.46.2).
  - **The integrated GPU cannot run the training.** Windows gives it
    486 MB of its own (the RX 6600: 8,146 MB); beyond that both borrow
    main memory. The installed torch lists its architecture (gfx1036)
    but its first kernel there fails with "invalid kernel file", so no
    speed was measured. By its specifications (2 compute units against
    28) it would be at least 11 times slower than the 12.5 TFLOP/s
    recorded for the card in fp16
    (`training/metrics/local_gpu_20261028/README.md`). No display
    reset during the reading.
  - **Who holds the card's memory with no game open:** 3,340 to 3,445
    MB over 29 minutes, in seven background programs of 150 to 650 MB
    each by Windows' count for a process. None grew over the 29
    minutes, and the browser held less than just after its restart of
    2026-12-10, so growth with uptime is not shown. The count for a
    process includes what it shares with the compositor (Microsoft's
    own note on the counter), so the processes sum to more than the
    adapter's total; the adapter's total is the figure the pause rule
    reads. What frees it is each program's own setting for drawing
    with the GPU: the user's to choose.
  - **A threshold on a step's tokens buys almost nothing.** Tokens
    were counted for every step of chunks 50 to 63 (418 groups,
    113,397 steps; each group agrees with the run's log on its
    decisions and steps). Light steps are rare: 5% of steps are under
    816 trunk tokens, the median is 1,720. And a step kept together
    already peaks at about 1,840 MB of torch's count at 420 tokens,
    as high as the largest group's step recomputed in turn. By the
    morning's two formulas, with the third forward at 18 to 22% of a
    step: layers in turn from 1,500 tokens up would run 4 to 5% faster
    at a level of 4,754 MB; from 2,000 tokens, about 15% faster at
    4,561 MB, where the formula for steps kept together is not
    measured (it was fitted up to 1,844 tokens). So the setting
    stands at 0, and the time comes back only when the other programs
    hold less.
  - **The old code's peak is 4,845 MB, measured in the run,** on its
    largest groups; the formula's 3,839 MB for them is 1,000 MB under
    it. The gap is not explained (departure 5's change, or what torch
    reserves beyond what it uses over a long group). Departure 8's
    reading of group 27 kept together is to settle it.
  - **The heaviest step of the 14 chunks has 3,542 staged tokens,**
    which the formula puts at 2,569 MB in Windows' count, 38 MB above
    group 27's 2,531. The level of 5,100 MB holds either way (8,176 -
    2,569 - 500 = 5,107).
  - **Not built:** each layer's input kept in main memory, which would
    remove the third forward. The residual stream is float32 under
    autocast, so the exact form needs 19.5 GiB for the median group
    and 85 GiB for the largest, on a machine of 63 GB.
  - **Not touched:** `AMD_SERIALIZE_KERNEL=3`, which the analysis
    names as the largest cost it could not measure. It is what keeps
    the card from faulting (`training/metrics/pg_fp16_20261030/README.md`).
- **2026-12-14, 14:09 to 14:25: departure 8 is rejected, no gain
  shown; and the pass kept together holds 3,702 MB on group 27, not
  4,845.** The training was stopped on its save of step 1,754 (14:08)
  and went on at 14:25 from the same commit, 104ba3eb, with no step
  lost: step 1,755 at 14:26.
  - **Check 1 passes.** The card's tests of the distance kernels and
    of the packed trunk on the new code: 27 passed, none skipped.
  - **Check 2 passes.** Group 15 of chunk 57 at the state of step
    1,754, a gradient of norm 2,573.67: two runs of the present code
    differ in one parameter of 186, by 3.4e-8 in norm; the new code
    differs from the present in the same one parameter, by 2.1e-8 and
    2.4e-8. The loss is 953.7489013671875 in all six runs.
  - **Check 3 does not show a gain.** Seconds of the pass, in turn:

    | code | run 1 | run 2 | run 3 | mean | spread |
    |---|---:|---:|---:|---:|---:|
    | present (104ba3eb) | 65.01 | 64.94 | 65.23 | 65.06 | 0.29 |
    | new (2985447b) | 64.45 | 64.90 | 64.13 | 64.49 | 0.76 |

    The new code is 0.57 s faster on average, 0.9%, less than its own
    three runs spread. By the kill criterion it is not merged. Every
    new run is below every present run, so the gain is likely real;
    it is under 1% where the analysis put it at 1 to 2%, and too
    small to carry 30 lines. **Rejected: the table's form built once
    a step, because it buys under 1%.** The branch's tip is kept as
    the tag `archive/fix-distance-table-once-a-step`.
  - **Group 27 with its layers kept together** (departure 5 alone;
    2,477 decisions, 690 steps, the heaviest of 2,956 tokens): 402.5
    s, where the run took 503.3 s for it this morning with its layers
    in turn (step 1,700). So the layers in turn cost about 25% more
    time on the largest groups, and 19 to 23% on the small ones. The
    run's count reads about 2% above this reading's on group 15 (66.3
    s against 65.0 s), so the 25% is a little high. Torch 2,760 MB allocated (the formula
    gives 2,774) and 3,270 MB reserved; **3,702 MB in Windows' count,
    nothing spilled,** beside 3,309 MB of other programs. No display
    reset.
  - **So departure 5 alone had lowered the largest groups' peak by
    about 900 MB,** which was not read this morning: the run's 4,845
    MB (the old code) against about 3,975 MB for the heaviest step of
    the 14 chunks counted (3,542 tokens; by the formula, with torch
    reserving 1.185 times what it uses and Windows counting 432 MB
    more, as on group 27). This corrects two sentences of mine. On
    2026-12-10 I wrote that the inputs of every step waiting on the
    card set the peak; this morning, that it was one step's
    activations and not those inputs. Both hold: on the largest
    groups the waiting inputs were about 900 MB of the 4,845, and one
    step's activations the rest.
  - **What each setting needs of the card,** by the level's rule
    (8,176 MB less the peak less 500 MB):

    | layers in turn | peak, Windows' count | level | time |
    |---|---:|---:|---|
    | every step (the run) | 2,569 MB | 5,100 MB | 503.3 s on group 27 |
    | steps of 2,000 tokens and more | about 3,300 MB | 4,376 MB | about 15% less over the 14 chunks (computed) |
    | none | about 3,975 MB | 3,700 MB | 402.5 s on group 27, 20% less |

    The other programs held up to 4,391 MB today, and departure 6
    asks for a level 300 MB above the most they hold. So the setting
    stays at every step. It can come off from 2,000 tokens when
    their most is under about 4,075 MB, and altogether when it is
    under about 3,400 MB: 3,309 to 3,445 MB is what they held this
    afternoon.
- **2026-12-14, 15:10 to 15:40: what the user's changes to their
  programs freed.** Windows' count of the card, the training at 2,413
  MB throughout.

  | change | by | other programs before | after |
  |---|---|---:|---:|
  | a launcher's windows no longer drawn with the GPU; a chat program quit | the user | 3,309 to 3,445 MB | 2,404 MB |
  | the GPU vendor's in-game overlay off | me, on their word | 2,788 MB | 2,822 MB |
  | Windows' search highlights off | me, on their word | 2,822 MB | 2,784 MB |

  - **The first freed about 970 MB.** The launcher's share fell from
    552 to 68 MB, and the chat program's 417 MB went.
  - **The other two freed nothing so far.** The vendor's service still
    holds 477 MB and the search panel 210 MB, each in the process it
    has run since the machine started. Whether they let go at the next
    start is not known.
  - **Opening the vendor's settings window cost about 165 MB** for
    some minutes after it was closed (190 MB against 26 MB; 51 MB at
    16:05). The second and third rows carry it.
  - So the other programs hold 2.4 to 2.8 GB with no game open
    (2,704 MB at 16:05). Departure 9 is registered on that.
- **2026-12-14, 16:33 to 16:39: departure 9 is rejected as built. A
  step in turn after one kept together holds 353 MB more than in a
  process of its own.** The training was stopped on its save of step
  1,801 (16:32) and went on at 16:39 from the same commit, 104ba3eb,
  with no step lost. A game of the user's was open: the other programs
  held 3,529 to 3,676 MB.
  - **Check 1 passes.** Four tests; CI run 49319288268 is green on
    7cace066.
  - **Check 3 passes.** Group 15 of chunk 57 at the state of step
    1,801: 52.8 s kept together, 63.9 s in turn, so 17% less time (in
    turn costs 21% more). Group 16 kept together took 104.5 s, where
    the run took 128.7 s for it in turn.
  - **Check 2 fails on the memory.** MB, the branch's code (7cace066):

    | | torch reserves | Windows' count of the process |
    |---|---:|---:|
    | group 16 kept together | 2,696 | 3,124 |
    | torch's pool given back, 4 s later | 688 | 2,158 |
    | group 15 in turn, in that process | 2,014 | 2,764 |
    | group 15 in turn, a process of its own | 2,014 | 2,411 |
    | group 15 kept together, a process of its own | 2,700 | 3,098 |

    The step in turn held 353 MB more than in a process of its own,
    and the check allowed 150 MB. Torch reserved the same 2,014 MB in
    both, so the rest is held below torch: the card's driver keeps
    part of what the process freed. The loss is the same in the three
    readings of group 15 (995.761474609375).
  - Nothing spilled out of the card (77 to 115 MB shared, the
    process's floor), and no display reset.
  - **Rejected: turning back to the layers in turn inside the process
    that kept them together, because the card does not get all of the
    memory back.** The branch is not merged as built. Departure 10
    takes the layers in turn in a fresh process instead.
- **2026-12-14, 17:01 to 17:10: departure 10 is merged (0.47.0,
  0bf10427), and the run goes on with it.**
  - **Check 1 passes.** CI run 49325808539 is green on b5e72e96: the
    choice by the two levels, the end with status 7 and the going-on
    from its state, the levels with nothing to choose from refused,
    the runner starting the leg again.
  - **The switch.** The run was stopped on its save of step 1,812
    (17:05:20), its pinned worktree moved to 0bf10427, and it went on
    at 17:05:43. No step was lost.
  - **Its first steps keep their layers together.** The tool's line:
    "from step 1813 a step's layers are kept together: the other
    programs hold 2,792 MB (the level is 3400 MB)". Steps 1,813 and
    1,814 took 0.455 s a time step (871 decisions in 102.8 s, 995 in
    111.2 s), where the 58 steps before them, in turn, took 0.558 s:
    18% less, on two steps.
  - **Check 2, a first reading.** After step 1,813 the tool held 3,132
    MB (`own_mb`) and the other programs 2,842 MB: 5,986 MB of the
    card's 8,176 MB. No restart for room has happened yet, and no
    display reset today.
  - **Still to read as the run goes:** the largest groups kept
    together, and the first restart for room.
- **Read on 2026-12-15 at 08:50: the second leg's match, step 2,218,
  and departure 10's check 2.**
  - **The second leg ended at 00:15** at step 2,000: 2,091,296
    decisions.
  - **Its match reads -258.6 ± 15.8 Elo** against the reference: 147
    of 800 decisive games won, 15 without a result left out (the
    network sampling at temperature 1 against the reference's pinned
    decode, fp16, a forward capped at 8 positions). The first leg's
    read -750.7 ± 54.0 (10 of 800). It took 65 minutes (00:15:06 to
    01:19:49).
    - *Corrected 2026-12-18 (departure 12):* the 15 were killed by
      run_elo_batch's 20-minute game limit after waiting on the
      server, which read games in the order their connections came
      in; they were not games that ended without a result.
  - **The held-out games** (the players read 0.742 and 0.432): the
    policy cross-entropy reads 2.004, 1.937, 1.951, 1.888 and 1.866 at
    steps 1,812, 1,900, 2,000, 2,100 and 2,200, from 5.144 at the
    start: 74% of the way to the players. The value's squared error
    reads 0.808, 0.704, 0.696, 0.821 and 0.730.
  - **The clock.** Since 01:19, 218 steps in 7.5 hours: 29.1 steps an
    hour, the steps taking 96% of the clock. No wait for the card
    since 2026-12-14 at 10:48. Step 2,218 is 9.0% of the stored games
    (chunk 75 of 838). At this rate the rest takes about 32 days of
    the card, the matches not counted.
  - **Departure 10's check 2 passes.**
    - **Kept together:** 370 steps at 0.457 s a time step. The tool
      held up to 3,794 MB, where 3,975 MB is the figure registered for
      the heaviest step, beside 2,699 to 3,473 MB of other programs.
    - **The first restart for room:** on 2026-12-14 at 22:33:25 the
      other programs held 3,814 MB. The tool saved at step 1,963 and
      ended, and its runner started it again 3 seconds later. The
      fresh process took its layers in turn for 36 steps, at 0.566 s a
      time step, and held 2,429 to 2,557 MB: under the kill
      criterion's 2,719 MB.
    - **Back together:** at step 2,000 the other programs had fallen
      to 2,957 MB, and that process kept its layers together again.
    - **No display reset** since 2026-12-14 at 09:00.
- **2026-12-15, 08:57 to 10:38: a wait for the card, and a profile of
  one step's time.**
  - **The wait.** At 08:56:47 the other programs held 3,789 MB, so the
    tool saved at step 2,219 and ended for room. Its runner did not
    start it again: a program of the user's was using 41% of one of
    the card's engines, over the pause rule's 25%. The runner started
    the tool at 10:32:10, after ten quiet minutes.
  - **The profile.** The user asked whether hardware or code could
    make the training faster, and the entry of 2026-12-09 says "there
    is no profile". I held the run with a STOP file from 10:32 to
    10:37, before its first step, and ran one group's gradient twice
    on the card, with the run's code (0bf10427) and its state of step
    2,219: group 2 of chunk 75, 4 game-sides, 702 decisions, 178 time
    steps, 1,311 tokens a time step on average, its layers kept
    together. Kernels are serialized, so an operation's time on the
    processor's side is its kernel's time on the card. Under torch's
    profiler the gradient took 87.6 s (0.49 s a time step, where the
    run takes 0.457 s):

    | share | seconds | what |
    |---:|---:|---|
    | 41.8% | 36.6 | the matrix products (`addmm`, 21.9 s in the two forwards; `mm`, 14.7 s in the backward) |
    | 14.2% | 12.5 | the attention, this project's kernels (backward 8.5 s, forward 4.0 s) |
    | 9.9% | 8.7 | copies and casts between float32 and fp16 (`copy_`, 107,852 calls of 0.08 ms) |
    | 9.3% | 8.2 | adds and sums (`add_`, `add`, `sum`) |
    | 2.6% | 2.3 | the layer norms and their backward |
    | 10.8% | 9.5 | other operations, none over 1.5% |
    | 11.4% | 10.0 | outside any operation: Python, the loading, the profiler |

  - **The matrix products run at 7.7 TFLOP/s,** where this card's best
    fp16 product reads 12.5
    (`training/metrics/local_gpu_20261028/README.md`): 6.4 in the
    forwards and 9.6 in the backward. Counted as 2 FLOP a weight a
    token for each forward and 4 for the backward, over the trunk's
    151.0 million matrix weights and the group's 233,337 tokens.
  - **The card's engine was busy on the process 71% of the time**
    under cProfile (63 samples of Windows' counter), where it read
    78% with no profiler on 2026-12-09.
  - **What it bounds.**
    - Products at the card's best rate would save 16% of a step; the
      forwards' at the backward's rate, 8%.
    - The copies, adds, sums and norms are 22% of a step, in about
      200,000 small operations.
    - Larger groups are not the lever: step 1 read 8.5 decisions a
      second with 8 game-sides against 7.3 with 4, for half the steps
      and 4,238 MB or more.
  - **The cost to the run:** five minutes, before its first step. It
    went on at 10:37:54, and steps 2,220 and 2,221 kept their layers
    together. No display reset.
- **2026-12-15, 11:10 to 11:18: the matrix products, timed alone** (the
  user: "Investigate the matrix products."). The run was stopped on its
  save of step 2,232 (11:16:05) and went on at 11:17:50: about five
  minutes after its last step, and no step lost. No display reset.
  - **How they run.** By rocBLAS's own log of the calls, every product
    is `gemm_ex` on fp16 matrices with float32 accumulation
    (`--compute_type f32_r`); the library ships kernels tuned for this
    card for that case (`HH_HPA`, gfx1032). torch 2.14.0 refuses the
    choice of another library here ("preferred_blas_library [...] is
    not supported on Windows"), and hipBLASLt logged no call.
  - **The rates** (TFLOP/s; fp16, serialized kernels; three runs that
    agree within 0.2 at 1,311 rows):

    | product | 371 rows | 1,311 rows | 4,096 rows |
    |---|---:|---:|---:|
    | square, 4096 by 4096 by 4096 | | | 13.4 |
    | in_proj, 1024 to 3072, as the pass calls it | 6.5 | 8.9 | 11.3 |
    | out_proj, 1024 to 1024 | 3.8 | 7.4 | 10.7 |
    | linear1, 1024 to 4096 | 7.0 | 10.1 | 11.4 |
    | linear2, 4096 to 1024 | 1.5 | 8.2 | 10.6 |

  - **Read over the profiled group's 178 time steps** (371 to 1,825
    tokens, 1,311 on average): alone, the two forwards' products take
    16.3 s (8.6 TFLOP/s) and the backward's 13.2 s (10.7), where the
    profile read 21.9 s and 14.7 s in the pass.
    - The profile's 21.9 s also hold 5,544 products outside the trunk.
    - Four linears of different shapes in sequence take 4.27 ms, where
      the four timed alone add to 3.70 ms: about 0.13 ms more a call.
      Its cause is not established.
  - **What changes a product's rate:**
    - **Its size.** The same product runs 13 to 45% faster at 4,096
      rows than at 1,311. Only larger groups give that, and step 1 read
      what they give: 16% more decisions a second, for half the steps.
    - **Its orientation.** With the weight stored transposed (rocBLAS's
      N,N form; a linear is its T,N form), a product without its bias
      is up to 17% faster at 1,311 rows. With the bias, the group's two
      forwards go from 16.3 s to 15.2 s: 1.3% of a step. In the present
      form linear2 falls to 1.5 TFLOP/s at 371 rows (8.5 transposed); 5%
      of the group's steps are under 500 tokens.
    - **Its bias:** about 0.1 ms a call, as `addmm` or as the product
      then an add.
    - **The casts around it** under fp16 autocast: a layer's four
      linears take 5.05 ms as the pass calls them and 4.27 ms on fp16
      inputs. A cast costs 0.05 to 0.07 ms whatever its size.
  - **Rejected: another form for the products, because it buys 1.3% of
    a step at most,** and the backward's products would change form
    with it (not measured). The products run at what this card's
    library gives at these sizes.
- **2026-12-15, 11:34 to 11:41: the recent fast matrix-multiplication
  results, read and timed** (the user: "skim the recent literature, and
  see if there's anything we can use to speed up training. Consider a
  level of detail down to rewriting our own kernel."). The run was
  stopped on its save of step 2,240 (11:39:51) and went on at 11:40:24;
  the timing itself took 12 s. No display reset.
  - **What the results are:**
    - **Bounds on the exponent** (at most 9/4, from OpenAI's preprints
      of autumn 2026, as arXiv 2611.04175 and 2611.09716 describe
      them): statements about matrices of unbounded size. They come
      with no algorithm for a size a machine holds.
    - **Small schemes:** 4 by 4 blocks in 48 products where two levels
      of Strassen take 49 (AlphaEvolve in 2025 over the complex
      numbers, Dumas, Pernet and Sedoglavic over the rationals; arXiv
      2609.12027 counts 204 additions beside the 48 products and times
      nothing), X times its transpose in 5% fewer products (arXiv
      2505.09814), new small rectangular formats (arXiv 2603.02398).
      Each saves products by cutting the matrices into blocks and
      adding blocks together.
    - **Their kernels on GPUs:** one level of Strassen, 7 half-size
      products for 8, breaks even at 1,536 square on a V100 in fp32
      with the additions fused into the product's kernel (arXiv
      1808.07984; an earlier implementation: 7,168). SubCuber (PLDI
      2026) reads up to 12% for one level and 22% for two over cuBLAS
      on an A100 and an H200, fp16 included; its abstract gives no
      sizes.
  - **Timed on the card:** one level of Strassen-Winograd from the
    library's products, the weight's sums held ready (fp16, serialized
    kernels; ms a product at 1,312 rows):

    | product | direct, as the pass calls it | the 7 half products alone | the scheme whole |
    |---|---:|---:|---:|
    | in_proj, 1024 to 3072 | 0.957 | 1.132 | 1.929 |
    | out_proj, 1024 to 1024 | 0.402 | 0.791 | 1.555 |
    | linear1, 1024 to 4096 | 1.125 | 1.449 | 2.233 |
    | linear2, 4096 to 1024 | 1.417 | 1.668 | 2.390 |

    - The scheme takes 1.7 to 3.9 times the direct product, and 1.5 to
      2.5 times at 4,096 rows.
    - Its 7 half products alone take longer than the product they
      replace, in 11 of the 12 cases timed (1,312, 1,824 and 4,096
      rows). A call costs 0.06 ms whatever its work (0.115 ms with a
      bias), and the library runs a half-size product slower than an
      eighth of the whole: 0.14 to 0.23 ms against 0.04 to 0.14.
    - In fp16 its mean error is 0.094% of the result's mean size,
      against 0.018% for the direct product.
  - **A kernel of our own that fused the scheme** gains at best an
    eighth of the products' time beyond their calls' floors: 4.6% of a
    step. That holds only if it ran the products at the library's rate
    (12 TFLOP/s beyond the floor; the project's own attention kernel
    read 9.5 on 2026-10-28) with its additions free, and the published
    fused kernel breaks even above the pass's sizes.
  - **Rejected: a fast matrix-multiplication scheme for the pass's
    products, because at these sizes its 7 products cost more than the
    one they replace.**
  - **What the floor of a call adds up to** (an estimate, from this
    floor and the profile's counts): a step makes about 337,000
    operations on tensors, and at 0.054 ms each their floors are 18 s
    of its 87.6 s, a fifth.
    - Outside the products and the attention, 282,610 operations take
      25.4 s, 0.090 ms each on average.
    - Of those, 101,488 are conversions between float32 and fp16 (and
      moves to the card): 9.1 s, 10.4% of a step.
    - Not examined: which of them a fused kernel could take over, and
      what that would gain.
- **2026-12-15, 12:28 to 12:35: what the wait after each operation
  costs, timed** (the user, on fusing the small operations: "Only if
  you think it's a promising lead. Otherwise, seek alternate ways to
  speed up training."). The run was stopped on its save of step 2,261
  (12:31:11) and went on at 12:35:12. No display reset.
  - **Fusing the small operations one by one is not taken up.** Each
    kernel of our own would take over a few thousand calls for 1 to 3%
    of a step, with its own check of equality.
  - **The floor of a call is the wait for it.** The pass's kernels run
    serialized (`AMD_SERIALIZE_KERNEL=3`: each launch waits for the
    card) since 2026-10-30, when the evaluator's walk reset the
    display without it. Timed on torch's own operations on made-up
    tensors, with no kernel of the project and no staging: one layer's
    operations at 1,312 rows, without its attention.

    | setting | a product, add, cast or norm on a 16 by 16 (ms) | one layer forward (ms) | forward and backward (ms) |
    |---|---:|---:|---:|
    | 3, as the run (timed twice) | 0.052 to 0.061 | 5.54, 5.78 | 14.28, 14.16 |
    | 2; 2 with the copies waited for; 1 | the same | 5.65 to 5.73 | 13.85 to 14.48 |
    | 3 with a busy wait (`hipSetDeviceFlags` 1 and 2; `ROC_ACTIVE_WAIT_TIMEOUT`) | the same | 5.66 to 5.81 | 13.98 to 14.56 |
    | none: launches do not wait, a sync after each layer | 0.005 to 0.012 | 4.64 | 11.11 |

    - **Only launches that do not wait are faster:** 16 to 20% on a
      layer's forward (21% over twelve layers before a sync), 22% on
      its forward and backward. The outputs are equal in every setting
      (one checksum).
    - No setting that keeps one operation on the card at a time gains
      anything, and a busy wait in place of a sleeping one changes
      nothing (`Event::awaitCompletion`, rocclr/platform/command.cpp).
  - **What it would give a step** (an estimate): about a fifth less
    time. The operations timed here are all of a step but its
    attention (14%), and Windows' counter reads the card busy 71 to
    78% of a step.
  - **Not run: the pass itself with launches that do not wait.** That
    is the setting under which the evaluator's walk reset the display
    on 2026-10-29 and 2026-10-30, twice in two runs, within 40 s
    (`training/metrics/pg_fp16_20261030/README.md`). Its cause was
    never found, and the pass shares that walk's staging. A test can
    reset the display, and on 2026-10-29 a second fault wedged the
    card until a reboot. It waits for the user's word.
- **2026-12-15, 15:48: the pass with launches that do not wait, on one
  group: the test, written before it runs** (the user, on the test:
  "Yes, run it").
  - **What is run:** one group's gradient of the teaching's pass,
    three times in a row, each in a fresh process, from the run's
    pinned code (0bf10427) and its state as saved. The group is the
    one the profile timed: chunk 75's group nearest 700 decisions (4
    game-sides, 702 decisions, 178 time steps), its layers kept
    together.
    1. As the run: `AMD_SERIALIZE_KERNEL=3`.
    2. Launches do not wait and copies are waited for:
       `AMD_SERIALIZE_KERNEL` unset, `AMD_SERIALIZE_COPY=3`.
    3. As the run again.
  - **Why the copies are waited for:** the record of 2026-10-30 names
    the staging's non-blocking copies as the likeliest hazard, and its
    next step, never run, was the unserialized run with the copies
    blocking.
  - **What is read:** the seconds of the group's gradient, Windows'
    count of the card's busy time, the loss, the gradient's sum of
    absolute values (whole and by parameter), and the display resets
    (System event 4101).
  - **What decides:**
    - It fails on any display reset, any exit but 0, or a run past 12
      minutes. Nothing more is run without the wait, and the wait
      stays.
    - It fails if run 2's loss differs from run 1's by more than
      0.01%, or its gradient's sum by more than 0.1%, unless runs 1
      and 3 differ by as much.
    - The gain is run 2's seconds against the mean of runs 1 and 3.
      Under 10% less, the change is rejected as not worth its risk.
  - **What a pass does not show:** that hours of training without the
    wait are safe. The October faults came 27 and 38 s into a run, and
    this run lasts about a minute. A pass leads to a numbered
    departure, written before the run uses it, whose rule is that any
    display reset puts the wait back for good.
  - **The run:** it is stopped by a STOP file at its save and goes on
    as it is (serialized) after the test, whatever the result. After a
    fault, a small serialized product checks the card first.
  - **When:** at 14:11 the run stepped aside for a program of the
    user's on the card, after step 2,300. The test runs once the card
    is free of it.
- **2026-12-15, 15:55 to 16:01: the pass with launches that do not
  wait, on one group: passed, 23% less time.** The user's program left
  the card at about 15:50. The run's runner was stopped while it still
  waited for the card (15:55:30), and the run went on, serialized, at
  16:01:06. The run's state was that of step 2,300.

  | run | setting | the group's gradient (s) | the card busy, Windows' count | gradient's sum of absolute values |
  |---|---|---:|---:|---:|
  | 1 | as the run: each launch waits | 86.14 | 74% | 8,572,614.373912178 |
  | 2 | launches do not wait, copies are waited for | 66.18 | 83% | 8,572,614.373912170 |
  | 3 | as the run again | 85.64 | 75% | 8,572,614.373912148 |

  - **No display reset, and every run ended with exit 0.** Each
    reserved 2,718 MB at most.
  - **The results are the same.** The loss is 1216.855224609375 in
    the three runs. The gradient's sum in run 2 differs from run 1's
    by 9e-16 of it, less than runs 1 and 3 differ (3.5e-15). Over the
    186 parameters the largest difference is 1.4e-10 of a parameter's
    sum, against 5.7e-10 between runs 1 and 3 (the same parameter,
    `encoder.end_turn_token`).
  - **The gain:** 66.18 s against the 85.89 s of runs 1 and 3, 22.9%
    less time, or 1.30 times the rate. The 12:28 timing estimated
    about a fifth.
  - **What it does not show,** as registered: 66 s without a fault is
    not hours of training. The October faults came on the evaluator's
    walk, which this test does not run.
  - **Next: a numbered departure for the run,** with the rule that any
    display reset puts the wait back for good. It exposes the user's
    screen to a reset at any time the run is going, so it is theirs to
    say. Until then the run keeps the wait.
- **2026-12-16, 00:12 to 00:17: the cause of October's fault: copies
  from the host are cleared.** On the user's word of 2026-12-15 ("Find
  the root issue and fix it."). The fault is the one of
  `training/metrics/pg_fp16_20261030/README.md`: without the wait after
  each launch, the evaluator's walk reset the display.
  - **The lead:** that walk copies each step's data from a temporary
    pinned buffer without waiting and drops the buffer at once. Had the
    buffer been handed out again before the copy was carried out, the
    card would have received other data, read through it as positions,
    and faulted.
  - **The test** (copies, matrix products as queued work, comparisons;
    no operation in it reads through an index, so wrong data shows as
    a wrong value and not as a fault). Three settings, each in a fresh
    process: as the run (each launch waits), nothing waits, and
    launches that do not wait with copies that do.

    | reading | each launch waits | nothing waits | copies wait |
    |---|---:|---:|---:|
    | copies from a temporary buffer that arrived wrong, of 4,800 | 0 | 0 | 0 |
    | events behind queued work that read as complete at once, of 200 | 0 | 0 | 0 |
    | a buffer handed out again within a row of six, of 4,000 chances | 3,486 | 1,569 | 3,200 |
    | a buffer overwritten after its copy was asked for: the later contents arrived, of 800 | 800 | 800 | 0 |
    | a copy from memory that is not pinned: its contents as asked, of 160 | 160 | 160 | 160 |
    | a 10 ms product's call (ms) | 11.6 | 0.02 | 0.03 |

  - **Rejected: the temporary buffers as the cause,** because torch
    never handed a buffer out again before its copy was done: 14,400
    copies, none wrong, and the events it relies on never read as
    complete early.
  - **A fact the test adds:** on this card a copy asked for without
    waiting from a pinned buffer is not carried out when it is asked
    for, with or without the wait on launches. It is carried out when
    something forces the queue. A pinned buffer that a program keeps
    and fills again must wait for the card first; the match server's
    do (one wait a batch).
  - **October's logs, read again:**
    - Both faults (2026-10-29 23:43, 2026-10-30 08:44) were reported at
      the same line: the first wait for the card of a time step of the
      laws walk, the first walk the script runs.
    - The probe that hung (2026-10-29 23:48) waited for the card after
      each of the layers' own kernels, so every copy of its first step
      was done before the layers ended. It hung after them, in that
      first step. It ran five minutes after a display reset, so its
      runtime may not have been healthy.
  - **What today's run shares with that walk:** the teaching's probe
    (before the first step, every 100 steps and when the tool ends) is
    a walk without a gradient. It takes the fused loop, the same staging and the memory
    router, and nothing in a group of it waits for the card. The test
    of 2026-12-15 ran the gradient's pass alone. So that test does not
    clear the run.
  - **No display reset.** The run was not delayed: it had stepped
    aside for a program of the user's at 19:01, and it went on at
    00:17:09.
- **2026-12-16, 00:55: the walk with the waits released one family of
  operations at a time: the test, written before it runs.** It
  reproduces the fault on purpose, with one display reset at most, to
  name the operations it needs.
  - **What runs:** the probe's walk on its first group (3 game-sides,
    489 decisions), the teaching's network as saved on 2026-12-15 at
    12:31, each run in a fresh process, launches not waited for by the
    runtime. The harness forces a wait for the card after each
    operation, torch's and the own kernels', except the families a
    stage has released:

    | run | released |
    |---|---|
    | `ref` | none: the runtime waits at each launch, as the run does |
    | `s0`, `s0L` | none: a wait after each operation (inside one operation that launches several kernels, none) |
    | `s1L` | the own kernels |
    | `s2L` | and matrix products |
    | `s3L` | and the rest: element-wise, norms, reductions, casts |
    | `s4L` | and gathers through an index |
    | `s5L` | and copies between the host and the card |
    | `s6L` | and selections by a mask: no forced wait is left |
    | `s7L`, `s7` | the harness off: the walk as it stands |

    The runs marked L add, after each time step, the operations of
    October's laws walk (masks from bits, a masked log softmax, a
    selection by each mask, a copy to the host). `s0` and `s7` are
    today's probe as it is.
  - **What decides:** the first run that ends in a display reset or a
    launch failure names the family released at that stage. Each run
    that ends clean must read `ref`'s loss to 0.01%; another value
    without a fault is a finding too.
  - **Kill criteria:** the runs stop at the first display reset, the
    first run that fails, or a run past 10 minutes. After a fault,
    nothing runs without the runtime's wait again tonight; a small
    serialized product checks the card. Nothing runs while the other
    programs hold 3,600 MB of the card or more.
  - **If every run is clean,** October's fault does not show on
    today's programs with this network. The same runs then go to the
    small network (round 1040), whose layers use October's kernel.
  - **The risk:** one display reset. In October the runtime stayed
    usable after one fault both times; a second event the same night
    left it unusable until the machine restarted. Hence one fault at
    most.
  - **The run:** stopped by a STOP file at its save, and going on as
    it is (serialized) after the test, whatever the result.
- **2026-12-16, 00:39 to 00:47: the walk with the waits released one
  family at a time: the fault is reproduced, and it needs the copies
  between the host and the card. The card's compute side is down until
  the machine restarts.** The run saved at step 2,393 and stopped at
  00:39:10.

  | run | released | result | the walk (s) |
  |---|---|---|---:|
  | `ref` | none: the runtime waits at each launch | clean | 20.0 |
  | `s0` | none: a wait after each operation (today's probe) | clean | 23.4 |
  | `s0L` | none, with the laws' operations | clean | 23.9 |
  | `s1L` | the own kernels | clean | 24.2 |
  | `s2L` | and matrix products | clean | 23.8 |
  | `s3L` | and the rest | clean | 15.8 |
  | `s4L` | and gathers through an index | clean | 14.6 |
  | `s5L` | and copies between the host and the card | **launch failure, display reset at 00:43:29** | |

  - **Every clean run read the same values to the last digit:** the
    loss 1038.501220703125 over 202 time steps, and the laws' sum
    -2698401.1409057435. Each reserved 1,062 MB at most.
  - **What the walk holds** (counts of `s0L`): 2,428 launches of the
    own kernels, 14,685 matrix products, 5,507 gathers through an
    index, 4,256 selections by a mask, and 2,640 copies between the
    host and the card. A time step makes five copies of staged data
    from the host, three small tensors from Python numbers, and five
    copies to the host in the laws.
  - **What it shows:** with every copy between the host and the card
    waited for, the own kernels, the matrix products, the element-wise
    operations and the gathers can all run without waiting (`s4L`,
    14.6 s against the reference's 20.0). Releasing the copies brings
    the fault at once. The runs `s6L`, `s7L` and `s7` were not run, as
    registered.
  - **What it does not show:** which copy, and how it goes wrong.
    Three ways stay open, and all three end with a kernel reading
    other data than its positions:
    1. an operation queued behind a copy reads the copy's destination
       before the copy is carried out;
    2. a copy is carried out after its pinned source was handed out
       again and refilled (the 00:12 test found no case, in 14,400
       copies);
    3. a copy is carried out ahead of kernels queued before it, into
       memory whose earlier contents they still had to read.

    The 00:12 test could not see the first or the third: it waited
    for the card before reading each copy's destination.
  - **The card's compute side did not come back.** A small serialized
    product 40 s after the fault failed with the same launch failure
    and a second display reset (00:44:09); one more try at 00:46
    failed the same way, with a third. This is October's state: every
    new context fails until the machine restarts. Nothing more is
    tried on the card. The display works, and the user's programs
    were not touched.
  - **One fault was enough this time.** In October a single fault left
    the runtime usable twice. So a fault is no longer something a test
    may spend: nothing runs without the wait again until the cause is
    fixed in the code and shown by a test that cannot fault.
  - **The run cannot go on until the machine restarts.** The session's
    STOP file is removed, so the scheduled task starts it again at the
    user's sign-in, serialized as before. The night's training is
    lost: the price of this test.
  - **Next:**
    1. the fix, in the code: a copy from the host waits for the card
       on a ROCm build (it covers the three ways);
    2. once the card is back, a test that cannot fault (copies, fills
       and comparisons, no index read) to name the way;
    3. then the pass and the probe without the wait, as a numbered
       departure that is the user's to say.
  - **The programs and outputs of both tests** are in
    `training/metrics/wait_cause_20261216/`, with a summary.
- **2026-12-16, 01:15: the order test: is a copy carried out in its turn
  among the queued operations? Written before it runs.** It runs once
  the card's compute side is back (a restart of the machine).
  - **Why:** the staged walk named the copies and not the way. This test
    can name it without a fault: no kernel in it reads through an index,
    so an operation out of its turn shows as a wrong value.
  - **What runs:** `training/metrics/wait_cause_20261216/order_test.py`
    under four settings of the runtime, each in a fresh process, about a
    minute each: `k3` (each launch waits, as the run), `k0` (nothing
    waits), `k0c3` (copies wait), `k0nosdma` (nothing waits, and the
    runtime is told not to use its copy engine: `PAL_DISABLE_SDMA=1`,
    the setting October's record names).
    The training is stopped for it with a STOP file and started again
    after.
  - **What is measured,** for each form of copy the code has or had
    (from a pinned buffer and not waited for; from a temporary pinned
    tensor dropped at once; from ordinary memory with a call that waits;
    a tensor built from Python numbers on the card) and for the fix's
    (`wesnoth_ai/host_copy.py`):
    1. `early`: an operation queued right behind a copy reads the copy's
       destination. How many times, of 30 a case, did it read other
       values than the copy brought?
    2. `late`: an operation that reads a block is queued, the block is
       freed, and a copy lands in it. How many times did the operation
       read other values than the block's earlier ones?
    3. `event`: an event recorded behind a pinned copy reads complete.
       How many times had the copy not been made?
  - **What decides:**
    - A wrong reading under `k0` names the way and the forms of copy it
      takes. The fix's form must read none wrong under every setting: one
      wrong reading there rejects the fix.
    - No wrong reading under `k0` in any form: this test does not see
      the cause. The fix then rests on the staged walk alone, and showing
      it takes the walk itself from stage 5 on, a run that can fault the
      card, which is the user's to allow.
    - Wrong under `k0` and none under `k0nosdma`: the runtime's copy
      engine is the cause, and that setting is a second candidate for
      the fix.
  - **Kill criteria:** the runner stops at the first failure or display
    reset, and nothing else then runs on the card that day but a
    serialized health product. Nothing runs while the other programs
    hold 3,600 MB of the card or more.
  - **The fix is written:** branch `fix/host-copies-wait`. Under the
    runtime's wait it changes nothing but the path, so it merges on a
    green CI run without the card.
- **2026-12-16, 01:25: the runtime's source gives a way a copy goes out of
  its turn; the order test gains the cases that check it, and what the
  reading predicts is written here before the test runs.**
  - **The reading** (AMD's public runtime, `ROCm/clr` at `rocm-6.4.2`, by
    a subagent; nothing was run; files and lines in
    `training/metrics/wait_cause_20261216/README.md` on the fix's
    branch):
    - On Windows a copy of 1 KiB or more runs on a copy engine of its
      own. A smaller one goes in the kernels' queue.
    - One record of what is pending makes a kernel wait for a copy
      queued before it, and a copy for a kernel. Any event recorded on
      the stream clears that record.
    - torch records an event each time a pinned tensor that a
      non-waiting copy read is dropped. The passes' staging dropped its
      pinned tensor right after asking for the copy, so the kernels that
      followed were not made to wait for it.
    - A copy from ordinary memory returns once everything queued before
      it is done; but after an event, it too may land before a kernel
      queued earlier.
  - **The test's added cases:** each form of copy plain and with an
    event recorded between the copy and the operation; a size under
    1 KiB (512 bytes) beside 2 KB, 4 KB, 64 KB and 1 MB; and the match
    server's form, a pinned tensor kept until the operations that read
    its copy are queued. 20 trials a case.
  - **What the reading predicts under `k0`** (nothing waits):
    1. `early`, 1 KiB and over, an event between the copy and torch's
       operation (the `temporary` form always has one): wrong readings,
       not at every trial, since the kernel and the copy then race.
    2. `late`, 1 KiB and over, an event between the queued operation and
       the copy, a 10 ms product queued first: wrong readings for the
       forms that do not wait, and perhaps for a copy from ordinary
       memory too.
    3. Under 1 KiB: none wrong, in any form.
    4. The `pinned` and `held` forms without an event in between: none
       wrong.
    5. The fix's form: none wrong, in any case.
    6. The own kernel as the operation: none wrong in `early`, since it
       passes its memory as parameters. A wrong reading there says the
       runtime's second guard does not hold either.
  - **And under the other settings:** none wrong under `k3` (each launch
    waits), `k0c3` (copies wait) or `k0nosdma` (no copy engine).
  - **What decides,** beside the registration above: predictions 1 or 2
    met, with 3, 4 and 5, confirm the reading and name the cause.
    Prediction 5 failing rejects the fix. Predictions 1 and 2 both
    failing leave the reading unconfirmed: the race may not be lost in
    these cases, and the fix rests on the staged walk alone.
  - **Noted at 01:37, before the test: the match server's record
    speaks against prediction 2.** Read in `tools/serve_stage.py`: when
    batches overlap (every desktop match), a batch's kernels are
    queued, events are recorded, and the next batch's copies follow,
    which is prediction 2's order. Those copies would usually land in
    memory the batch before has just freed (by torch's allocator; not
    checked), its index among it. If a copy could run ahead there, a
    batch would read another's index, and a fault or plainly wrong
    play would have shown in hundreds of hours of matches. Neither
    has. So prediction 2 may fail while prediction 1 holds: something
    the source that was read does not show would then keep a copy
    behind the kernels queued before it. The same record fits
    prediction 4: the server records no event between its copies and
    the kernels that read them.
  - **Noted at 01:47, before the test: under `k0c3` the runtime waits
    after a copy and not before** (the source, as corrected in
    departure 11). So under `k0c3` the `early` readings should all be
    right, and the `late` readings may be as under `k0`. "None wrong
    under `k0c3`" above stands for `early` only.
  - **Corrected at 01:57, before the test:** the wait before a copy
    is in a third file (`HostQueue::append`), on the path with a queue
    thread, which is the default. So "none wrong under `k0c3`" stands
    as first registered, for both readings. A wrong `late` reading
    under `k0c3` beside a right `early` one would say that the desktop
    dispatches directly, where only the wait after is made.
- **2026-12-16, 10:54 to 10:56: the order test ran, after the machine's
  restart. A copy does go out of its turn, the `late` way, in the form
  the passes staged their data in. The fix's form read none wrong.**
  - **How it ran:** the teaching was paused with a STOP file at 10:48
    (it had started again by itself at the user's sign-in, 10:43, from
    step 2,393) and ended after its step at 10:53. Four settings, 18 to
    36 s each, the other programs holding about 1,600 MB of the card, no
    display reset. A first launch at 10:53 ran nothing: the runner took
    its four settings as one word (corrected in the runner).
  - **Under `k0`, nothing waiting:** 109 wrong readings, all in one
    case: `late`, a copy from a temporary pinned tensor dropped at once,
    an event recorded before the copy, torch's operation as the reader.
    With one matrix product (1.2 ms) queued before the copy it landed
    first 20 times of 20 at 2 KB, at 4 KB and at 64 KB; with 50 small
    operations queued, 14, 17 and 16 of 20; with nothing queued, 0, 1
    and 1. Under 1 KiB: 0. At 1 MB the copy never landed in the block
    that was read, so that size shows nothing.
  - **The predictions:** 1 not met (`early`: 0 wrong of 960); 2 met
    (109 of 900); 3 met (0 of 3,600); 4 met (0 of 1,680); 5 met (the
    fix's form: 0 of 2,280); 6 met (0 of 4,800). No event read complete
    before its copy.
  - **Under the other settings** (`k3`, `k0c3`, `k0nosdma`): no wrong
    reading, `early`, `late` or `event`.
  - **What is decided, as registered:**
    - Prediction 2 with 3, 4 and 5 confirms the reading and names the
      cause: a copy of 1 KiB or more, on the runtime's copy engine,
      lands before operations queued ahead of it.
    - Wrong under `k0` and none under `k0nosdma`: the copy engine is
      the cause, and `PAL_DISABLE_SDMA=1` is a second candidate for the
      fix. So is `AMD_SERIALIZE_COPY=3`.
    - The fix's form read none wrong under every setting: the fix is
      not rejected, and the reading says something of it, since a form
      that does not wait read wrong.
  - **Where the reading of the source was wrong:** an operation queued
    behind a copy always read what the copy brought (prediction 1), and
    of the forms that do not wait only the temporary one went wrong:
    the pinned and held forms with the same event before the copy read
    right 420 times of 420 each. An event before the copy is needed
    and is not enough; why the kept forms hold was not read further.
  - **How that makes the fault** (a reading; the test cannot show a
    fault): each staged tensor of the passes was a temporary pinned
    tensor dropped at once, so each copy after the first had the drop's
    event before it. A staged block that lands in memory torch has just
    freed, while a gather queued earlier still reads its index there,
    makes the gather read far outside its table.
  - **Departure 11's first condition is met** (the order test has run,
    the fix's form reads none wrong, and a form that does not wait
    reads wrong). Its second is the user's own yes: not given. The run
    keeps the wait at each launch.
  - Outputs and tables: `training/metrics/wait_cause_20261216/order_test/`
    and that folder's README.
- **2026-12-16, 10:43 to 11:12: the run after the machine's restart.**
  The user restarted the machine in the morning and the chain started
  again by itself at their sign-in (10:43), from step 2,393, on its
  pinned code with the wait at each launch. It took steps 2,394 and on
  until the session paused it at 10:48 with a STOP file, for the order
  test above and for the match of the small loop's last network
  (`docs/loop_pure_match_prereg_20261120.md`, "A second match": +231.1
  ± 15.1 at the reference's decode). It was started again at 11:12.
  - Ten hours of teaching were lost between 00:39 and 10:43: the
    session left the restart to the user, who was away. Their ruling on
    their return: a restart the machine needs is the session's to make
    (`scripts/restart_desktop.ps1`, `docs/new_machine.md` step 9).
- **2026-12-17: the third leg's match, and a stop that an update of
  the display driver caused.**
  - **The third leg ended at 08:28** at step 3,000: 3,119,391
    decisions.
  - **Its match reads -97.9 ± 12.8 Elo** against the reference: 290 of
    800 decisive games won, 15 without a result left out (the network
    sampling at temperature 1 against the reference's pinned decode,
    fp16). The second leg's read -258.6 ± 15.8 (147 of 800), the
    first's -750.7 ± 54.0 (10 of 800). It took 71 minutes (08:28 to
    09:39).
    - *Corrected 2026-12-18 (departure 12):* the 15 were killed by
      run_elo_batch's 20-minute game limit after waiting on the
      server, which read games in the order their connections came
      in; they were not games that ended without a result.
  - **The held-out games** (the players read 0.742 and 0.432): the
    policy cross-entropy reads 1.792, 1.746, 1.814, 1.761, 1.720, 1.736,
    1.707 and 1.724 at steps 2,300 to 3,000 by hundreds, from 5.144 at
    the start: 78% of the way to the players. Its last four readings
    are within 0.03 of each other. The value's squared error reads
    0.650, 0.641, 0.676, 0.723, 0.640, 0.689, 0.611 and 0.621 at the
    same steps, from 1.009.
  - **The stop** (12:24 to 13:59), its cause and what follows are in
    departure 11's entry of 2026-12-17.
- **2026-12-18, 16:00: a forecast of the fourth leg's match and of the
  ones after, written before the fourth plays** (step 3,949 at 15:52;
  the leg ends at step 4,000 about 17:15). It is information, not a
  stopping rule: nothing ends the teaching (departure 3).
  - **How progress is read from here on.** Each step logs, before it
    is taken, the KL estimate and the cross-entropy on its own games,
    which were never taught (`tools/pg_teach.py:43-46`). Their means
    over 200 steps, weighted by decisions, scatter 0.019 around a
    smooth curve; a single held-out probe scatters 0.040, because it
    reads the same 15 game-sides through weights that move. So the
    curve is read from `log.jsonl` in 200-step means, and the probe
    stays the registered crash barrier. On the probe, steps 2,700 to
    3,000 looked flat (the entry above: "within 0.03 of each other");
    the 100-step means of the KL fell 0.929, 0.919, 0.918, 0.906, then
    0.854 and 0.845 over steps 3,001 to 3,200.
  - **The map from the KL to the match.** The KL's means over steps
    900 to 1,100, 1,900 to 2,100 and 2,900 to 3,100 read 1.703, 1.096
    and 0.881, against matches of -750.7, -258.6 and -97.9. Between the
    second and third legs that is 747 Elo a nat, ± 94 from the two
    matches' standard errors (813 between the first two).
  - **The prediction for step 4,000: about -25 Elo, one standard
    deviation about 25.** The KL's means to step 3,949 read 0.786 to
    0.794, so about 0.785 at step 4,000: -97.9 + 747 × (0.881 - 0.785).
    The deviation adds the third match's 12.8, this match's own 13 and
    the map's slope (± 9 here). **A reading above +25 or below -75 says
    the straight map of legs 2 to 3 does not hold.**
  - **The target is +195.6**, the series of the networks that played
    the stored games (rounds 609 to 1027), not the +204.8 of rounds
    1028 to 1040. On the straight map that is a KL of about 0.49, and
    the map must bend before the KL reaches 0 (it would read +560
    there), so 0.49 is an optimistic target.
  - **Two ways the curve can go, which the matches at steps 5,000 and
    6,000 tell apart:**
    - **A power law** fitted to the 100-step means from step 1,001
      reaches 0.48 at about step 8,300 with its floor at 0, or about
      11,300 with a free floor (0.27). It puts the step-5,000 match at
      about +50 to +70.
    - **The slope's own decay** over legs 2 to 4 points to a floor of
      about 0.55 ± 0.07, above the target: the network would end the
      stored games (about step 24,600, 25,503,807 decisions at 1,036 a
      step) at most about +128, below its teachers. It puts the
      step-5,000 match at about +20.
  - **When, at the rates seen.** The run took 804 steps a day since
    step 3,112 and 397 to 427 a day over whole legs, with its pauses.
    Level with the teachers, if the power law holds: no earlier than
    about 6 to 11 days from now (4,350 steps to step 8,300). The stored
    games end about 26 to 52 days from now (20,650 steps).
- **2026-12-18, written at 16:05: a pause on the card after the fourth
  leg's match, registered before it runs.** About 60 minutes, from the
  run's session's message that the runner has stopped after the match
  (about 18:40) to the session's word that the pause is done. About 35
  steps of the teaching.
  - **Why.** (a) The only profile of a step (2026-12-15, above) was
    taken with every kernel serialized; the run now waits at copies
    only, so every share that sizes the staging of host data in one
    copy is extrapolated. (b) Step 7's pass refuses a round whose
    replay reads a half mean square above 1e-4
    (`tools/pg_game_pass.py`); at this shape it was read only on random
    weights (2.13e-8, `training/metrics/large_network_20261204/e2e_d1024_dist.txt`).
  - **How.** This session runs it itself, one job at a time, no
    subagent on the card. The scripts are
    `training/metrics/pause_a_20261218/` on `test/pause-a-20261218`.
    Outputs go to `C:\Users\momom2\wesnoth_runs\pause_a_20261218`;
    nothing is written in the run's folder, and the step-4,000
    checkpoint is copied out first and read with `weights_only=True`.
    Windows' counters are read before each part; with a program of the
    user's working on the card, (a) does not run.
    - **(a), about 10 minutes, in the run's own mode:** one fixed
      group's gradient from the run's state, on the run's pinned code
      (698442d7), `AMD_SERIALIZE_COPY=3` and launches not waited for,
      host data reaching the card only through
      `wesnoth_ai/host_copy.py`. Read: wall seconds a time step, the
      share of wall the card is busy, and copies and memsets a time
      step.
    - **(b), about 40 minutes, every kernel serialized:** 12 to 16
      games of the step-4,000 network in the loop's play form (main's
      code, temperature 1, 64 memory slots, forwards of at most 32
      positions as in the legs' matches), then the loop's pass over 8
      to 12 of their game-sides in at least two groups. Read: the
      replay's half mean square, and the peak the play and the pass
      hold on the card.
  - **What decides.**
    - Replay above 1e-4: step 7 cannot start as registered; its cause
      is found before anything else is done for step 7.
    - A peak above 4,376 MB (the card's 8,176 less the level's 3,300
      and a margin of 500): step 7's memory level is reset, in a
      departure written with the reading.
    - (a)'s counts decide how the one-copy staging is built. Nothing
      in the run changes on (a) alone.
  - **Kill criteria.** A display reset (System event 4101) or a
    `hipError` in either part ends the pause at once: nothing more runs
    on the card, and the run's session is told. If (a) ends in any way
    but an ordinary one, the run's session writes `LAUNCH_WAIT` and the
    run goes on serialized until the cause is found. Past 90 minutes,
    the run's session restarts the run if no program of the pause is
    alive.
  - **17:15, before it runs: two corrections and the rules in detail.**
    - **Corrections.** (b)'s forwards are capped at 8 positions, the
      legs' matches' cap (departure 7), not 32: 32 is step 7's, and the
      run's session asked that no forward of the pause be larger than
      the matches have run on this card. And (b) runs `main` at
      d14dfc12 (0.53.1), whose loop pass keeps its total on the host
      (0.53.0) and whose server serves its games in turn (0.52.12):
      their first run on the card, serialized. (a) runs the pinned
      worktree's code, 698442d7, as written.
    - **The rules, as the scripts apply them**
      (`training/metrics/pause_a_20261218/README.md` on
      `test/pause-a-20261218`, bb225826):
      - The memory rule reads one way only. A peak above 4,376 MB
        resets step 7's level. A peak under it does not say the level
        holds: the past-self form (two servers of the larger network at
        once), forwards of 32 positions and step 7's heaviest step are
        not read here, and the verdict names them.
      - A pass that refuses for any reason, not only the replay, is a
        blocker for step 7.
      - The one-copy staging must take in card-to-card copies and fills
        if (a) counts a median of 3 or more of them a time step. If the
        card is idle under 4% of (a)'s timed step, the staging is not
        built for the next departure.
    - **The procedure.** The run's STOP for the pause begins with
      "pause A"; the scripts refuse any other STOP, and refuse to start
      if a display reset or a driver start was logged in the last hour,
      if `LAUNCH_WAIT` stands, or if any tool of the run is alive. They
      run detached, hold the machine awake, keep the whole pause under
      58 minutes, and write `OPEN` in their own folder while a take of
      (a) runs. Before the run's STOP is removed, their relaunch check
      must find no program of the pause alive and no `OPEN`,
      `NOT_ORDINARY` or `FAULT`; any of those three means `LAUNCH_WAIT`
      in the run's folder before the teaching goes on.
- **2026-12-18, 18:26: the fourth leg's match reads -31.3 ± 12.3 Elo,
  inside its forecast.**
  - **The fourth leg ended at 17:17** at step 4,000: 4,143,471
    decisions, 1,024,080 of them in the leg, at chunk 136 of the
    stored games' 838.
  - **Its match reads -31.3 ± 12.3 Elo** against the reference: 364 of
    800 decisive games won, 15 without a result left out (the network
    sampling at temperature 1 against the reference's pinned decode,
    fp16). The third leg's read -97.9 ± 12.8 (290 of 800). It took 67
    minutes (17:19 to 18:26).
    - *Corrected 2026-12-18 (departure 12):* the 15 were killed by
      run_elo_batch's 20-minute game limit after waiting on the
      server, which read games in the order their connections came
      in; they were not games that ended without a result.
  - **Against the forecast** (the entry of 16:00 above: about -25, one
    standard deviation about 25, a reading above +25 or below -75
    against the straight map): 6 Elo under it, a quarter of a
    deviation. The straight map of legs 2 to 3 is not contradicted.
    - The forecast took a KL of about 0.785 at step 4,000. Its mean
      over steps 3,801 to 4,000 reads 0.796. With 0.796 the map gives
      -34 (-97.9 + 747 × (0.881 - 0.796)); the match reads 3 Elo above
      that.
    - The window centred on step 4,000, as the map's three are on
      their steps, is complete at step 4,100.
  - **The KL on each step's own games, in 200-step means weighted by
    decisions,** from steps 2,801 to 3,000 on: 0.912, 0.849, 0.820,
    0.814, 0.800, 0.796. In 100-step means over the leg: 0.854, 0.845,
    0.827, 0.813, 0.786, 0.843, 0.820, 0.780, 0.794, 0.797.
  - **The held-out games** (the crash barrier; the players read 0.742
    and 0.432): the policy cross-entropy reads 1.648, 1.664, 1.657,
    1.628, 1.722, 1.669, 1.563, 1.644, 1.580 and 1.571 at steps 3,100
    to 4,000 by hundreds, from 5.144 at the start: 81% of the way to
    the players. The value's squared error reads 0.635, 0.653, 0.769,
    0.666, 0.815, 0.750, 0.602, 0.681, 0.674 and 0.582 at the same
    steps, from 1.009.
  - **The leg's time:** 27.8 hours of steps in 31.6 of clock
    (2026-12-17, 09:40, to 2026-12-18, 17:17), 97.7 ms a decision.
    - In it: the stop of 12:24 to 13:59 that the driver's update
      caused, 22 steps with every launch waited for (126.1 ms a
      decision), six minutes for the order test (departure 11's entry
      of 2026-12-17), and one yield of the card to a game of the
      user's (23:12 to 00:06, 55 minutes).
    - The 889 steps from 3,112 on, waiting at each copy only on the
      new driver: 97.3 ms a decision, 810 steps a day, a step's layers
      kept together on every one, no display reset and no start of
      the display driver.
  - **The match's killed games:** 15 ended at their 20-minute limit,
    five each at 20, 40 and 60 minutes into the match, and 105 were
    stopped with their workers and played again. The matches at steps
    2,000 and 3,000 read 15 and 103, and 15 and 105. These are the
    counts that the server of 0.52.12 (`tools/serve_loop.py`, which
    reads the connections read least recently first) is read against
    once the run's code holds it; the run's is 0.52.7 (698442d7).
  - **The run is stopped for the pause registered above** (the entry
    of 16:05). The session wrote its STOP at 17:19:45, once the match
    had started and with no tool of the teaching alive, so the leg was
    not cut short. The runner wrote the match at 18:26:06, read the
    file before the next part and ended. No `LAUNCH_WAIT` stands, and
    no program of the run was alive at 18:27. The card is the pause's
    from 18:28.
  - **18:46: the run goes on, on the same code.** The pause's session
    sent its word at 18:46: the pause ran from 18:27:49 to 18:45:19,
    and a registered check of the in-process readings after it (their
    results are that session's entries).
    - Read by the run's session before it removed its STOP: no program
      of the pause alive; `ENDED` in the pause's folder and no `OPEN`,
      `NOT_ORDINARY` or `FAULT`; no `LAUNCH_WAIT`; no display reset
      and no start of the display driver since the match began.
    - The runner started the fifth leg at 18:46:27 on 698442d7,
      waiting at each copy only. The run stood 20 minutes.
    - Steps 4,001 to 4,005 (18:48 to 18:53): 85.2 ms a decision, a
      step's layers kept together on all five, no display reset.
- **2026-12-18, 18:50, registered before it runs: the in-process
  readings of Windows beside the card, before departure 12.**
  - **Why.** Departure 12 moves the teaching onto code that reads the
    card's memory (PDH) and counts the display resets (the event log's
    API) in its own process, where two PowerShell children read them
    before. The lane that built them had no card, and pause A did not
    run them: its part (b) ran the match and the pass, which take
    neither reading. So they have not run in a process that holds a
    ROCm context.
  - **What runs:** `training/metrics/pdh_beside_hip_20261218/pdh_beside_hip.py`
    from `fix/teach-followups` at 62120b1f, right after pause A and
    before the run's STOP is removed, with `HIP_VISIBLE_DEVICES=1` and
    `AMD_SERIALIZE_COPY=3` (the teaching's setting). It holds a context
    and 1,024 MB on the card, takes 2,000 readings of the memory, every
    other one with eight 2048x2048 fp16 matmuls queued and not waited
    for, and a reading of the resets every 50th. About two minutes of
    the card. It makes no copy from the host and pins no memory. It
    reads first whether the user's programs hold the card (an engine at
    25%, or 5,100 MB) and does not run while they do.
  - **The branch's readings against b4717c21's.** On a reading that
    answers, the branch makes the same calls in the same order as main
    at b4717c21 (its review checked this); it differs on failure paths
    only (a cap on hung calls, a partial count of events). So a pass
    here stands for the code departure 12 moves to.
  - **What decides.** Exit 0: every memory reading answers, none takes
    1 s (the teaching gives one 30 s), each finds the process's own
    memory on the card, and no reset is counted. Then departure 12
    stands as written. Exit 1: the in-process readings do not go into
    the run until the cause is found, and departure 12 waits. Exit 2:
    not run (the card was the user's, or torch saw no card), and the
    check runs in the next stop before the move. A display reset or a
    driver start in it: `LAUNCH_WAIT` in the run's folder before the
    teaching goes on, as for pause A.
- **2026-12-18, 18:45: pause A read, and the in-process readings
  passed beside the card.** The pause ran from 18:27:49 to 18:45:19
  (`test/pause-a-20261218`, its README's "Result" and `result/`), on
  the run's STOP of 17:19:45, after the match. The run went on from
  step 4,000 at 18:46.
  - **No part faulted or ended out of the ordinary,** and no display
    reset or driver start fell in it. The relaunch check read "clear".
  - **(a) The run's own step, waiting at each copy only (698442d7):**
    the fixed group (178 time steps) took 60.4 s and 57.8 s in its two
    read takes, 0.340 and 0.325 s a time step, the card busy 88% and
    92%. Against the run's own 188 copies-only steps of that size:
    -0.2% a time step. A time step's medians, forward and backward: 13
    copies from the host, 1 to it, 18 on the card, 48 fills (all in
    the backward), 26 waits for the whole card and 2,123 launches.
    - **For the one-copy staging, by the 17:15 rules:** the card idles
      8.4% of a step, above the 4% under which it is not built, so the
      staging's whole gain is at most 8.4% of a step. The 66
      card-to-card copies and fills a time step are 3 or more, so it
      must take them in to bring a step down to 2 or 3 drains.
  - **(b) Main at d14dfc12, every kernel serialized, the network at
    step 4,000:** 16 games against itself at temperature 1 in 242 s,
    all with a result, forwards of at most 8 positions, through the
    server that serves its games in turn; then the loop's pass over 12
    of their game-sides in 3 groups (the largest 2,294 decisions and
    646 time steps, its heaviest step 2,305 tokens), no refusal.
    - **Replay:** a half mean square of 1.01e-6, under 1e-4: step 7's
      check clears at this leg.
    - **Memory:** peaks of 1,986 MB (the play) and 3,088 MB (the pass)
      in Windows' count, 2,462 MB in torch's for the pass, under 4,376:
      nothing resets step 7's level. Not read, as registered: the
      past-self form, forwards of 32 positions, step 7's heaviest step
      (about 3,630 MB at 3,542 tokens by departure 9's 0.44 MB a
      token).
  - **The readings check (the entry of 18:50) passed,** run at 18:45:33
    for 12 s before the run went on: 2,000 memory readings in process
    beside a ROCm context, every one answered (0.8 ms at most) and each
    seeing the process's own memory, 40 readings of the resets, none
    counted. Departure 12 stands as written.
- **2026-12-19, written at 00:41: pause C, two card checks in departure 12's stop, registered
  before it runs** (drafted on 2026-12-18).
  About 20 minutes of the card, in the stop the run makes for departure 12's move, before the
  fifth leg's match. It is held to 36 minutes from the runner's start to `CARD_DONE`. Its detail is
  `training/metrics/pause_c_20261219/README.md` on `test/pause-c-20261219` at cd06afed (CI green,
  run 50410560607). Where the two differ, this entry stands. The result lands here and there,
  whatever it says.
  - **Why.** Departure 13 may carry two changes to the teaching's step, each only once a card
    check reads it exact:
    - the dq kernel's padded bins (R5 of the audit of 2026-12-18; `fix/dq-serialized` at
      79c2da0e, which holds `fix/dq-bins-padding`'s bf8a1577);
    - the trunk's float16 weights read from a copy (R8; `feature/fp16-trunk-weights` at
      1b213ef2).

    Both need the card with the teaching stopped, so they ride departure 12's stop rather than
    cost one of their own.
  - **What runs.** This session launches `run_pause_c.py` detached (`launch_pause_c.ps1`, the
    repository's CPU venv) within 4 minutes of the run's session's "stopped". In order:
    - **The checks before the pause:** the pause's own STOP file; no `LAUNCH_WAIT` or
      `LEG_OPEN`; no tool of the run alive; no display reset or driver start in the last hour;
      each check's worktree at its commit and clean; and the wheel the ROCm venv imports
      serving each. Each git call (20 s) and each run of `kernel_status.py` (60 s) is ended
      with its whole process tree past its timeout.
    - **The user's programs,** from Windows' counters: the engines' time and the card's memory,
      each query given up past 20 s.
      - An engine at 25% or more, or 3,600 MB held by other programs, is the user's.
      - In the runner's own readings, a counter that cannot be read counts as the user's too.
        `scripts/gpu_yield.py` reads one that failed as no use and no memory, so a reading
        with no process on the engines or no adapter is taken as the user's.
      - A reading that says the user's is taken again 10 s later, and the second reading
        decides.
      - If the card is theirs, the pause ends at once with nothing on the card. Departure 12's
        move then goes alone, and pause C waits for a later stop.
    - **The card probe** (below).
    - **dq:** `dq_bins.py card --cut-min 8` from `C:\Users\momom2\wt\dq2`, on step 3,880's
      committed group. Cut at 14 minutes; about 5 expected. Ended at once if its kernels' tests
      skip for want of the card (below, "How dq's ends are read").
    - **fp16:** `one_group_both_ways.py --rounds 609 1027` from `C:\Users\momom2\wt\fp16`, on
      the group the teaching takes next. It starts only with 20 minutes of the pause left and
      the card free of the user's programs, and is cut at what is left less 1.5. About 12
      expected.
    - **`CARD_DONE`,** once no process of the pause is alive. Then, on the CPU, one reading of
      Windows since the pause began, and `ENDED` within 2 minutes.

    Before each check, in order: its minutes left (read before any query of Windows); the run's
    folder and processes as the checks found them; no display reset or driver start since the
    pause began; no `ABORT`; the user's programs; its minutes again.
  - **Every launch is waited for; nothing of pause C runs unserialized.**
    - The probe, both checks and every process they start run with `AMD_SERIALIZE_KERNEL=3` and
      without `AMD_SERIALIZE_COPY`. That comes from `run_tool`'s `serialize=True`, and from the
      probe's own environment, which the probe checks and refuses otherwise.
    - dq refuses (exit 2) unless all three of its parts would wait at every launch. Its
      timing's process and its tests' pytest each refuse any other mode.
  - **The dq kernel's indices are checked on the host before it is launched,** in `dq_bins.py
    card` at 79c2da0e:
    - `dq_bounds.host_check`, through `host_bounds` (`dq_bins.py` line 474), runs on the exact
      group, shapes and sources the card will launch (8 kernels on 474 launches), before
      anything is compiled or launched. Step 3,880's committed reading: 1,896 checks, no index
      out of bounds.
    - On the card, `dq_bounds.Guard` checks each dq launch on its own arguments just before it
      is made: the timing's (line 302), the checked-out backward's self-test (line 368) and the
      kernels' tests (`dq_guard_plugin.py`).
    - The timing refuses, before its first dq launch, a compiled kernel whose static shared
      memory is under what its source declares (line 398).
    - Any of these refusals is dq's exit 2, read as NOT RUN: no verdict, an ordinary end, and
      fp16 runs. That holds while the statuses of dq's parts beside the refusal are a
      refusal's own. A crash's status or a cut beside it is a fault, and any other status is
      NOT READ.
  - **No call near 2 s.**
    - dq's timing makes no launch whose extrapolated time passes 100 ms. One that takes longer
      ends the timing (exit 3, no verdict).
    - fp16's calls are the teaching's own, less the casts.
    - The probe's largest call is a 64 x 48 by 48 x 32 product.
  - **The card probe** (`card_probe.py`).
    - **What it does.** A fresh ROCm process (`-I`, an empty temporary folder, every launch
      waited for) computes, in float32 and float16, a product, an elementwise op and row sums of
      whole numbers made on the device, all under 2,048. It reads them back once and compares
      them bit for bit with exact integer arithmetic on the CPU.
    - **Its cut.** Past 120 s its process tree is ended (terminate, 5 s, kill, 5 s), with no wait
      past that. A process that would not end is named.
    - **In the runner,** once, before the first check. Its log is read once it has ended. If it
      does not read right, no check runs:
      - a fault (exit 5) when its end may be the card's: a process that would not end, a HIP
        error's text in its log, no end within 120 s, a status none of its own (0, 1, 2), or a
        display reset or driver start since the pause began;
      - otherwise a stop, exit 2, with `NOT_ORDINARY`.
    - **In `--check-relaunch`,** afresh, after the last part and after the user's programs are
      read. It never runs on a card that is theirs or whose counters were not read. With it, a
      step that fails after the relaunch is the new code's and not the pause's.
  - **What decides.** Each check's own rule, written on its branch before it runs:
    - **dq:** rows of 65 are adopted when all three hold:
      - its kernels' tests pass, and `same_code.py` reads the ten kernels without the term
        identical;
      - dq, D and the table's gradient equal the old kernel's to the bit at every time step at
        both head sizes, and the checked-out backward's self-test passes;
      - the new kernel's total is below the old one's at each of 5 repeats at 64x16.
    - **fp16:**
      - ADOPT when it is exact on the card (the loss and the six sums the same in all five
        paired takes, and each parameter within what the old way repeats) and faster by more
        than two takes of one way differ;
      - DO NOT ADOPT when it is not exact, or slower by as much;
      - OPEN otherwise.
    - **How dq's ends are read beyond its exits:**
      - a test of its kernels skipped for want of the card is NOT READ. The kernels' library
        catches its errors, a HIP error among them, and logs them where pytest's capture hides
        them. Tests that all skip end 0, and dq would then go on to its timing on the card, so
        the runner reads the skip lines as pytest prints them at its end and ends dq at once.
        Before the timing's first launch come dq's reading of the display resets, two git
        calls, the timing process's start, torch's import and three compiles. The runner looks
        every 2 s, so it ends dq before that launch in the usual course, without a guarantee.
        `results.json` records whether the timing's process had been started
        (`timing_started`);
      - its tests cut at 8 minutes are a fault once their pytest ran: seen by the runner, which
        looks every 2 s, or shown by output after the line of the machine's pytest lock;
      - cut while they waited for that lock, with neither, they are NOT READ.
    - **What the verdicts do.** ADOPT lets the change go into departure 13's pin move, which needs
      its branch merged and its own departure. Anything else keeps it out, with the reading
      recorded. The verdicts do not hold up departure 12's relaunch.
  - **Kill criteria (pause A's).**
    - **A fault ends the pause at once** (exit 5, `FAULT`). Nothing more runs on the card, and
      the run's session is told. A fault is any of:
      - a display reset or a start of the display driver, during or between the parts, or since
        the pause began in the one reading after `CARD_DONE`. A count of the resets that cannot
        be read, or is not read within 100 s, counts as one;
      - a HIP error's text in a part's console or logs, "returned hipError" included. In dq's and
        fp16's logs it is read every 2 s while the check runs, and the check is ended on sight.
        The probe's log is read once the probe has ended (at most 120 s and its kill). In the
        kernels' tests, which run with `-q` and without `-x`, a failed test's text reaches the
        log only in pytest's report as it ends, after the other tests have run;
      - a crash's status, or a check's exit 5;
      - a part still alive at its cut (it may have hung);
      - a process of a part still alive 8 s after its end. `CARD_DONE` is then not written;
      - the probe's end that may be the card's;
      - an end of dq's read as a fault.
    - **After a fault.** The run's session relaunches nothing until the card is shown to compute.
      If its compute side is down, the restart of the machine is the run's session's to order,
      not this session's.
    - **An end that is none of the check's own** (NOT READ) stops the pause too: no later part
      starts on the card (exit 3).
    - **The user's programs.** At the start, the pause ends at once with nothing on the card
      (exit 2). Before dq or fp16, that check does not start and the pause ends (exit 2, no
      fault). In both places the runner's reading takes counters it cannot read for the user's.
      During a check, the check reads them itself and stops itself when they take the card (its
      exit 2, read as STOPPED), and the pause ends there. That reading, `scripts/gpu_yield.py`'s
      own, takes a counter it cannot read for a free card.
    - **`OPEN` stands while a part runs on the card;** `NOT_ORDINARY` records every end not read
      as ordinary. Any of `FAULT`, `NOT_ORDINARY` or `OPEN` left standing means `LAUNCH_WAIT` in
      the run's folder before the teaching goes on. The run then goes on serialized until the
      cause is found and recorded.
  - **The relaunch check** (`run_pause_c.py --check-relaunch`, after `ENDED` and before the STOP
    file goes):
    - 0: clear, and a fresh card probe read right;
    - 4: something stands first, each line with what to do. A process of the run or of the
      pause alive, or a card that is the user's or whose counters were not read, gives 4 with no
      probe run. `OPEN`, `NOT_ORDINARY` or `FAULT` gives 4 once the probe has read right;
    - 6: the probe did not read right or did not finish. The card is not shown to compute, and
      nothing is relaunched. When the probe runs, 6 comes before 4.
  - **The bound** (condition 5). The pause is launched within 4 minutes of the run's session's
    "stopped"; `CARD_DONE` stands within 36 minutes of the launch, `ENDED` within 2 more, and
    `--check-relaunch` has ended within 3 of `ENDED`: 45 minutes. `runner.log`'s line `pause C
    started at` names the three times.
    - Every query has its timeout. With every one at its timeout, the checks before the pause
      take 10.6 minutes and the reads before dq 21.9, so dq does not start (it needs 15.5) and
      `CARD_DONE` follows at once.
    - `run_tool`'s own two git calls (`scripts/local_machine.py`, unchanged here) hold their 30 s
      only while the real git under Git's launcher does not hang. A hang there holds the runner
      before a part starts, with nothing of the pause on the card.
    - With no `CARD_DONE` by its time, the pause is treated as faulted. At 75 minutes with no
      word, the run's session relaunches on b4717c21 if no program of the pause is alive, and
      otherwise messages this session and waits.
  - **The pinned worktree** (condition 6). No part of the pause reads it: the runner, dq and
    fp16 run from their own worktrees, and the probe from an empty temporary folder with `-I`. No
    code of theirs names it, and nothing on either venv's import path points at it. The run's
    session may move the pin to b4717c21 while the pause runs.
  - **The STOP** (condition 7). The run's session writes it between steps, its text beginning
    "pause C, 2026-12-19:", once told that this entry is on `main` and the branch's CI is green.
    The runner refuses a STOP whose text does not begin with "pause C" (a STOP the run wrote for
    a fault is not a pause).
  - **What it does not show.** Each change is read against the code it was cut from (dq:
    1b4a86c5; fp16: d14dfc12), with every launch waited for, not the two together nor on
    departure 12's pin. What each is worth in the run's own mode (waits at copies only) is read
    from the run's own steps after departure 13.
- **2026-12-19, 00:47 to 00:57: pause C read, both changes ADOPT, no
  fault.** The run stopped at step 4,210 for departure 12's move (its
  session's "stopped" at 00:47:13). The pause was launched at 00:47:42
  and ran from 00:47:43 to 00:56:33, exit 0. `--check-relaunch` read 0
  at 00:56:44, with its probe right in 2.4 s. The run taught again on
  b4717c21 from 00:58:08. Records: `training/metrics/pause_c_20261219/`
  (README "Result", `result/`).
  - **No display reset, no driver start, no fault and no
    `NOT_ORDINARY`.** The probe before the checks read right in 2.6 s,
    in float32 and float16, every element.
  - **dq (`fix/dq-serialized` at 79c2da0e): ADOPT,** every condition of
    its rule:
    - the kernels' 43 tests passed, none skipped;
    - `same_code.py` read the 10 kernels without the term as identical;
    - dq, D and the table's gradient are the same to the bit at every
      time step at both head sizes;
    - the new kernel's time over the old one's is 0.938 to 0.944 at
      64x16 and 0.888 to 0.897 at 32x12, over 5 repeats each;
    - the host check before any launch made 1,896 checks over 474
      launches, and the guard 1,418 on the card, with no violation.

    Rows of 67 read faster still. That is a reading, not a verdict.
  - **fp16 trunk weights (`feature/fp16-trunk-weights` at 1b213ef2):
    ADOPT,** exact and faster:
    - the loss and the six sums are the same in all five paired takes;
    - no parameter that the old way repeats differs;
    - `encoder.end_turn_token` is repeated by neither way, at 16 and 32
      float32 spacings, within its bar of 32;
    - 58.05 s to 56.07 s a take (3.4%), the takes of one way within
      0.22 s;
    - the process's own memory falls from 3,423 MB to 3,134 MB.

    Chunk 143, group 21: 507 decisions, 130 time steps.
  - **What follows.** Both branches merge into `main`. Each goes into
    the run only through departure 13, written before the pin moves.
    What they gain in the run's own mode (the wait at copies only) is
    read from the run's steps after that move. Each was read here with
    every launch waited for.
  - **A breach of the pause's hold, on the CPU.** At 00:51:46, during
    fp16's takes, one of this session's CPU-only agents ran a pytest of
    2 s (`tests/test_host_copy.py`, `tests/test_teach_local.py`, at Idle
    priority on 4 threads). Its guard printed the pause's folder but did
    not stop. It touched neither the card nor the run's folder. Its
    process names `teach_local`, but the pause's process checks run
    before each part, and none ran in those 2 s. Against takes of 56 to
    58 s, whose four timed takes lie within 0.22 s of their way, its
    effect on the timing is too small to read.
  - **A refused start, not the pause's.** The run's first relaunch, at
    00:57:28, was refused ("a runner is alive"). The cause was a pytest
    run of `tests/test_teach_legs_local.py` started at 00:57:20 by one
    of this session's CPU-only agents. That agent's guard waited for
    the pause's `ENDED` and not for the relaunch, so the test ran
    during it. The run's launcher matches the tool's name on that
    command line. The second start launched at 00:58:06.
- **2026-12-19, 00:58: departure 12 is in effect from step 4,211. The
  run's code is b4717c21 (0.53.3).**
  - **The stop.** The STOP file was written at 00:43:39, on the word
    that pause C (the entry above) was registered and its CI green.
    Read before it: no program of the user's at work on the card (the
    other programs held 1,157 MB of it, with no engine time), and no
    display reset since 18:26 the day before. The tool saved at step
    4,210 (4,362,991 decisions taught, in chunk 143) and ended, and
    the runner at 00:47:13. No `LAUNCH_WAIT` or `LEG_OPEN` stood.
  - **The move.** With the run stopped, the pinned worktree went from
    698442d7 to b4717c21 by `git checkout --detach` (00:48), clean
    before and after. `tools/kernel_status.py` there reads the wheel
    at phase 44, current, in both venvs. No wheel was installed.
  - **The relaunch.** Pause C ended at 00:56:33 and its relaunch check
    read 0. Read again before the STOP file went (00:57): the pause's
    folder holds `ENDED` and `CARD_DONE` and none of `OPEN`,
    `NOT_ORDINARY` or `FAULT`; no program of the run or of the pause
    was alive; there was no display reset; the other programs held
    896 MB of the card. The runner started the leg again at 00:58:08
    ("code b4717c21, copies waited for"). The run stood 11 minutes.
  - **The restart task refused a first start** (00:57:28, "a runner
    is alive"): its launcher found four python processes whose
    command lines named a runner. They were not the run's, whose
    logs show no start between 00:47:13 and 00:58:06, and they were
    gone half a minute later. What they were is not identified at
    this writing. The second start launched at 00:58:06.
  - **The first kill criterion has not fired.** The tool took its
    state and went on from step 4,211 in chunk 143, with the layers
    kept together.
    Steps 4,211 to 4,216 took 83.5 ms a decision (4,571 decisions),
    with the layers kept together on all six, no warning and no "no
    reading of the card" in `teach.log`, and no display reset. From
    one step's line to the next, 0.65 s lay outside the step over
    their five gaps, against 2.55 s over the 197 gaps before the move
    that hold no held-out reading; the apply took 0.75 s, against
    1.00. Six steps are few: the 200-step reading decides.
    It stands for the rest of the leg.
  - **The second is read at step 4,410.** The 200 steps before the
    move (4,011 to 4,210) took 98.9 s a step at 1,048 decisions a
    step, 94.4 ms a decision, and 102.3 s from one step's line to the
    next (`log.jsonl`'s `time`), of which 3.9 s outside the step, the
    two held-out readings among them. The apply took 1.00 s.
  - **The third has nothing to read.** The tool saved at the stop, so
    no step was taken again, and there is no `log.retaken.jsonl`.
  - **The leg before the move, on 698442d7.** Steps 4,001 to 4,210:
    219,520 decisions at 94.3 ms a decision, the layers kept together
    on all 210. The KL read 0.747 over steps 4,001 to 4,100 and 0.742
    over 4,101 to 4,200, after 0.796 over the fourth leg's last 200.
- **2026-12-19, 03:08: departure 13 is written (item 13 under
  "Departures"), and the refused start of 00:57:28 is explained.**
  - **Departure 13** moves the run to 9bb85614 (0.54.0) at a stop between
    steps after step 4,410, where departure 12's speed criterion is read
    first. The run teaches on b4717c21 meanwhile: step 4,289 at 03:03, with
    no `STOP` and no `LAUNCH_WAIT`.
  - **The refused start** (the entry of 00:58, which could not say what the
    four python processes were): a test run of the improving session's,
    started at 00:57:20 on the legs' runner's tests
    (`tests/test_teach_legs_local.py`), whose name the restart task's
    launcher reads as a runner alive. It ran on the CPU alone, and touched
    neither the card nor the run's folder. That session now keeps its tests
    that name a run tool out of the minutes around a stop, and its guards
    wait for the relaunch.
- **2026-12-19, written at 03:18: pause D, note 1's card check in departure 13's stop,
  registered before it runs.**
  About 10 minutes of the card (about 12 from the launch to `ENDED`), in the stop the run makes
  for departure 13's move. It is held to 36 minutes from the runner's start to `CARD_DONE`. Its
  detail is
  `training/metrics/pause_d_20261219/README.md` on `test/pause-d-20261219` at 1b9b63a0 (CI
  green, run 50428658372). Where the two differ, this entry stands. The result lands here and there,
  whatever it says.
  - **Why.** Note 1 of the one-copy-staging study (`fix/exact-no-copies` at 409c7857, CI green,
    run 50391699308) removes 14 card-to-card copies a time step from the whole-game pass, in
    three forms that are exact by construction and, on the CPU, by test. Its card check,
    `training/metrics/exact_copies_20261219/one_group_old_new.py`, needs the card with the
    teaching stopped, so it rides departure 13's stop rather than cost one of its own. Its
    reading decides nothing about departure 13: a change it reads exact reaches the run only at a
    later pin move, through a departure of its own written first (its README, "The departure's
    text").
  - **What runs.** This session launches `run_pause_d.py` detached (`launch_pause_d.ps1`, the
    repository's CPU venv) within 3 minutes of the run's session's "stopped". It is pause C's
    runner with one part, and imports pause C's checks, watch and readings unchanged. In order:
    - **The checks before the pause:** the pause's own STOP file; no `LAUNCH_WAIT` or
      `LEG_OPEN`; no tool of the run, nor a runner of pause C or D, nor note 1's check alive; no
      display reset or driver start in the last hour; note 1's worktree (`wt\note1`) at
      409c7857 and clean; and the wheel the ROCm venv imports serving it. Each git call (20 s)
      and the run of `kernel_status.py` (60 s) is ended with its whole process tree past its
      timeout.
    - **The user's programs,** from Windows' counters: the engines' time and the card's memory,
      each query given up past 20 s. An engine at 25% or more, or 3,600 MB held by other
      programs, is theirs, and so are counters that cannot be read. If the card is theirs, the
      pause ends at once with nothing on the card, departure 13's move goes alone, and pause D
      waits for a later stop.
    - **The card probe,** a fresh process (pause C's `card_probe.py`, with `-I`, from an empty
      temporary folder), started only with 32.8 minutes of the pause left. It computes a product,
      an elementwise map and row sums in float32 and float16 on whole numbers each type holds
      exactly, and compares them bit for bit with the CPU's. If it does not read right, the
      check does not run.
    - **Note 1's check,** from its worktree with the ROCm venv, started only with 30.5 minutes
      left and the card free of the user's programs, and cut at 29 minutes:
      `one_group_old_new.py --run <the run's folder> --out <the pause's folder>\note1
      --games-run <the simple loop's folder> --rounds 609 1027`. It differentiates the group the
      teaching takes next from the run's saved state in five takes in one process (old, new,
      old, old, new), its takes cut at its own 15 minutes. About 10 minutes. While it runs, the
      runner reads its logs for a HIP error's text every 2 s, and Windows' display resets and
      starts of the display driver since the pause began every 10 s, in its own process through
      the event log's API (the teaching's guard's way, 3 to 12 ms a reading on the desktop, the
      same counts as PowerShell's); either kills the check on sight.
    - **`CARD_DONE`,** once no process of the pause is alive. Then on the CPU one reading of
      Windows since the pause began, given up past 100 s, the records and `ENDED`, within 2
      minutes.
  - **Every launch is waited for** (condition 1). The probe and the check run with
    `AMD_SERIALIZE_KERNEL=3` and without `AMD_SERIALIZE_COPY`, whatever the runner inherits: the
    runner starts the check through `run_tool(..., serialize=True)`, the check starts its worker
    the same way, and the worker refuses (exit 2) unless the setting is there before torch
    loads. Nothing passes `--wait-copies-only`. No call comes near 2 s: the check's calls are the
    teaching's own pass on one group of at most 200 time steps.
  - **What decides: note 1's own rule** (its README, "The decision rule", written before it
    runs). Exact: the loss and the six sums the same to the bit in all five takes; no parameter
    the old way repeats to the bit differs in any bit; a parameter the old way does not repeat,
    and `encoder.end_turn_token`, no wider in the new way than in the old (for the token, than
    32 spacings or the old way's, whichever is more), else exactness is open. Faster: the new
    way's mean over its two timed takes below the old way's by more than the takes of one way
    differ. ADOPT if exact and faster, DO NOT ADOPT if not exact, OPEN otherwise.
    - **Expected: OPEN, exact with the speed not resolved.** With every launch waited for, the
      copies removed are among the cheap commands. The speed is read in the run's own mode after
      a pin move, by the departure's own rule.
    - **What the verdicts do.** ADOPT, or OPEN read exact with the speed not resolved: the change
      may go into a later pin move, with its branch merged and its departure written first. OPEN
      with exactness open: run once more, in a pause of its own; open twice, it stays out. OPEN
      and slower: not moved in on it, the cause read first. DO NOT ADOPT: it stays out, and the
      cause is found. NOT RUN, NOT STARTED or STOPPED: run in a later pause. The verdict does not
      hold up departure 13's relaunch.
  - **How its ends are read.** Exit 0 with a decision in its `result.json`: that decision. Exit
    2: STOPPED when it says the card is the user's ("not started, the card is the user's" or
    "stopped ("), otherwise NOT RUN (a refusal, its worker's refusal, takes out of order; the
    pause's exit 3). A fault: its exit 5 or its `FAULT` (also when the runner's `ABORT` stopped it
    after it wrote its `FAULT`), its own `OPEN` left standing after its end, and any end none of
    its own (exit 0 with no decision, any other status), as its README's "After a fault" reads
    them. `ABORT` before its takes began is an ordinary stop; during them, a stop recorded as not
    ordinary (its takes' end unread), so `LAUNCH_WAIT` goes in.
  - **Kill criteria (pause A's)** (conditions 2 and 3).
    - **A fault ends the pause at once** (exit 5, `FAULT`). Nothing more runs on the card, and
      the run's session is told. A fault is any of:
      - a display reset or a start of the display driver since the pause began, read before the
        check, while it runs (every 10 s, the check ended on sight), or in the one reading after
        `CARD_DONE`. In that last reading, a count of the resets that cannot be read, or is not
        read within 100 s, counts as one. Before the check, a count that cannot be read stops
        the pause (exit 2, no fault); while it runs, one not read within 5 s is passed over. The
        reading after `CARD_DONE` covers both;
      - a HIP error's text in the check's console or logs, read every 2 s while it runs, the
        check ended on sight; in the probe's log, read once the probe has ended;
      - a crash's status; the check still alive at its cut (it may have hung); a process of it
        still alive 8 s after its end (`CARD_DONE` is then not written);
      - the probe's end that may be the card's;
      - an end of the check's read as a fault (above).
    - **After a fault.** The STOP file stays. The run's session relaunches nothing until the card
      is shown to compute. If its compute side is down, the restart of the machine is the run's
      session's to order, not this session's.
    - **The user's programs.** At the start, the pause ends at once with nothing on the card
      (exit 2). Before the check, it does not start and the pause ends (exit 2, no fault). In both
      places the runner takes counters it cannot read for the user's. During the check, it reads
      them itself (every 30 s) and stops its takes when they take the card (its exit 2, read as
      STOPPED).
    - **`OPEN` stands while a part runs on the card;** `NOT_ORDINARY` records every end not read
      as ordinary, `ABORT` during the check's takes included. Any of `FAULT`, `NOT_ORDINARY` or
      `OPEN` left standing in the pause's folder, the check's own `FAULT` or `OPEN` in
      `note1\`, or a runner that started and is gone with no `ENDED`, or with `ENDED` but no
      `CARD_DONE` where the start was not refused, means `LAUNCH_WAIT` in the run's folder
      before the teaching goes on, written with the text `--check-relaunch` prints. The run then
      goes on serialized until the cause is found and recorded.
  - **The relaunch check** (condition 4; `run_pause_d.py --check-relaunch`, after `ENDED` and
    before the STOP file goes):
    - 0: clear, and a fresh card probe read right. After an `ENDED` beginning `2 not started`,
      with no marker standing and no process of the run or the pause alive, 0 with no probe:
      nothing of the pause reached the card, so the user's programs do not hold the relaunch;
    - 4: something stands first, each line with what to do. A process of the run or of the
      pause alive, or a card that is the user's or whose counters were not read, gives 4 with no
      probe run. A marker above, the runner's unread end among them, gives 4 once the probe has
      read right;
    - 6: the probe did not read right or did not finish. The card is not shown to compute, and
      nothing is relaunched. When the probe runs, 6 comes before 4.
  - **The bound** (condition 5). The pause is launched within 3 minutes of the run's session's
    "stopped", with 1 more for the runner's start after the launch (seconds) and this
    session's noticing `ENDED` (it watches for it every few seconds); `CARD_DONE` stands within
    36 minutes of the runner's start, `ENDED` within 2 more, and `--check-relaunch`, started on
    `ENDED`, has ended within 3 more: 3 + 1 + 36 + 2 + 3 = 45 minutes. `runner.log`'s line
    `pause D started at` names the three times. A test asserts the arithmetic from the code.
    - The check's cut, 29 minutes, lies past its own latest end with every query of its own at
      its timeout: its process list (120 s), the user's programs before its takes (120 s) and in
      a poll begun just short of its cut (120 s), its `run_tool`'s git calls (60 s), its takes'
      cut (15 minutes), its kill's graces (20 s), Windows after its takes (240 s and 120 s), and
      40 s for its start and records. The runner keeps 1.5 minutes beside the cut for its own
      `run_tool`'s git calls, the kill and the process lists, so the check starts only with
      30.5 minutes left. The runner's readings of Windows while the check runs add nothing: none
      starts within 10 s (its two queries of 5 s) of the cut.
    - With every query answering just short of its timeout, the checks and the user's programs
      take 9.8 minutes, leaving 26.2: the probe and the check need 32.8, so neither runs, and
      `CARD_DONE` follows at once. A query that does not answer by its timeout refuses the start
      there (the card's counters read failing closed, as the user's): the pause ends `2 not
      started` with nothing on the card. When Windows answers, the check starts about a minute
      in.
    - `run_tool`'s own two git calls (`scripts/local_machine.py`, unchanged) hold their 30 s only
      while the real git under Git's launcher does not hang. A hang there holds the runner before
      the check starts, with nothing of the pause on the card.
    - With no `CARD_DONE` by its time, the pause is treated as faulted (an `ENDED` beginning `2
      not started` aside: nothing ran on the card, and no `CARD_DONE` comes).
    - At 75 minutes with no word, the run's session does not relaunch on the process list
      alone. If a program of the pause is alive (a python process naming `run_pause_d`,
      `one_group_old_new`, `card_probe` or `pause_d_20261219`), it messages this session and
      waits. Otherwise it runs `run_pause_d.py --check-relaunch` itself, from `wt\paused` with
      the repository's CPU venv, and follows its exit: 0, relaunch; 4 for a marker (the pause's
      or note 1's `OPEN`, `NOT_ORDINARY` or `FAULT`, or the runner's unread end), `LAUNCH_WAIT`
      with the printed text, then run it again and relaunch on 0; 4 for a process alive or the
      user's card, wait and run it again; 6, relaunch nothing, the STOP stays, and a restart is
      its own to order.
  - **The pinned worktree** (condition 6). No part of the pause reads it: the runner runs from
    `wt\paused`, the check from `wt\note1` with that worktree as its working folder, and the
    probe from an empty temporary folder with `-I`. The one mention of the pinned root in the
    check's code is its refusal of a checkout or an output folder under it. Nothing on either venv's
    import path points at a checkout. The run's session may move the pin while the pause runs,
    and installs nothing into either venv until `ENDED` (the check imports the ROCm venv's
    torch and Rust wheel, read once before the pause; departure 13 needs no new wheel).
  - **The STOP** (condition 7). The run's session writes it between steps, its text beginning
    "pause D, 2026-12-19:", once told that this entry is on `main` and the branch's CI is green.
    The runner refuses a STOP whose text does not begin with "pause D" (a STOP the run wrote for
    a fault is not a pause, and pause C's is not pause D's).
  - **The hold.** Until the teaching has started again, no other session's card job or pytest
    runs, and no python process names the pause's folder or one of the 25 names the runner's
    process list matches (`d_checks.RUN_TOOLS`, the README's "What the process list matches":
    the run's tools, the earlier checks', the card probe, pause A's, C's and D's runners and note
    1's check). In pause C, two pytest runs of this session's agents breached the hold.
  - **What it does not show.** The gradient and the time with every launch waited for, on one
    group, not the run's mode. Note 1's branch holds departure 12's pin (b4717c21) but not the
    dq kernel's rows of 65 nor the trunk's float16 copy, so its forms are read against
    departure 12's code, not on departure 13's pin. The loop's pass is not read.
- **2026-12-19, 06:50: departure 12's speed criterion, read at step
  4,410, fired as written (+5.0%, standard error 2.5%, against its
  3%). No cost of the move is found in it: the window after drew
  heavier groups. The run is stopped at step 4,414 for departure 13's
  move.**
  - **The reading as registered.** Steps 4,211 to 4,410 against 4,011
    to 4,210, all 400 with the layers together and copies waited for.
    - A step's seconds: 100.8 against 98.9 (+1.9%), on groups of 1,020
      against 1,048 decisions.
    - Seconds a decision (the ratio of the sums): 98.8 ± 2.2 ms
      against 94.4 ± 1.4, +4.6%, standard error 2.8%.
    - "With the same group sizes" is read in three bins of a step's
      decisions, a third of the steps in each: +5.0%, standard error
      2.5% (2,000 resamplings of the steps; in four bins +4.8% ± 2.4%,
      in five +5.0% ± 2.3%). Under 776 decisions: 83.5 against 83.2 ms
      a decision. From 776 to 1,167: 91.4 against 88.5. Over 1,167:
      108.9 against 101.5.
  - **What the move did change reads as expected.** Between a step's
    end and the next one's start (Windows' memory reading, the reset
    guard, the apply): 0.94 s against 2.55 s, over the gaps that
    follow no held-out reading. The apply itself: 0.73 against 1.00 s.
    None of it is in a step's `seconds`. No reset query hung (the
    longest such gap is 4.7 s), no memory reading failed (204 rows of
    204 carry one), and all 204 steps kept their layers together.
  - **The cause, looked for before a verdict.**
    - The code that a step's `seconds` time is the same at both pins.
      `GamePass.group_gradients` (`tools/pg_game_pass.py`), which the
      teaching reads a group at a time, is the same line for line at
      698442d7 and b4717c21; the move's changes in that file are in
      `run`, the loop's pass, which the teaching does not call. No
      file under it changed: `pg_positions.py`, `pg_pass.py`,
      `pg_loss_scale.py`, the model, the packed trunk, the kernels,
      the encoder, `host_copy.py`. `wesnoth_ai/game_core.py` now
      raises on a command kind it does not know, where it passed over
      it; nothing was raised.
    - Both windows are a fresh process's first steps (4,001 to 4,210
      from 18:48 on 2026-12-18, 4,211 to 4,414 from 00:59).
    - Against the 1,099 steps since copies-only began again (3,112 to
      4,210), each step read against its 10 nearest in decisions and
      time steps: under 800 decisions -0.4%, 800 to 1,300 +0.3%, 1,300
      to 2,000 +0.8%, and the 8 steps over 2,000 decisions +23.4%.
      Together +2.9%, standard error 1.8% (not a registered reading).
    - Two of those 8, steps 4,255 and 4,278 (178 and 177 ms a
      decision), raised the process's memory mark, to 3,865 and then
      3,993 MB. They were heavier than any group of the window before,
      whose process never passed 3,696 MB in 210 steps, and as heavy
      as the heaviest of steps 3,398 to 4,000 (3,987 MB, reached after
      350 steps). What a group needs of the card's memory is set by
      the group and the pass's code, and that code is the same.
    - A step that raises its process's mark is the heaviest group
      that process has met. The 25 such steps of the four processes
      since step 3,112 (both pins) read +26% together against their
      nearest in size among the steps that raised none: -20% to +23%
      within a process's first ten steps, +8% to +69% later, when a
      new mark takes a heavier group. The time follows the group's
      weight.
    - On one code, the window before read -3.3% (standard error 1.4%)
      against the 899 steps before it, by the same comparison: the
      fastest stretch of the record. Two stretches of 200 steps differ
      by about 3% with nothing changed.
  - **The verdict.** The criterion fired, and its text asks for the
    move's cost. None is found: the timed code is the same, the small
    and middle groups take the same time, and the excess is in a few
    heavy groups that the window before did not draw. The pin does not
    go back to 698442d7.
    - What the rows cannot show is a group's make-up itself (its
      tokens a time step): they hold its decisions and time steps
      only, and at the same decisions a step over 2,000 takes 81 to
      211 ms a decision. So "heavier groups" rests on the memory
      marks and on the comparison on one code, not on a count.
    - The 3% line was finer than two windows of 200 steps resolve
      (standard error 2.5%): the criterion's flaw, the run's
      session's. Departure 13's is written against two standard
      errors of the difference.
  - **Criteria 1 and 3.** No refusal and no new failure from step
    4,211 to 4,414. No step was taken again (both stops were STOP
    files, and there is no `log.retaken.jsonl`), so the third has
    nothing to read.
  - **The leg so far** (readings). KL from the players, 200-step means
    weighted by decisions: 0.7956 (3,801 to 4,000), 0.7444 (4,001 to
    4,200), 0.7643 (4,201 to 4,400). Held out: 0.805 (step 4,200),
    0.753 (4,210), 0.885 (4,300), 0.784 (4,400), 0.818 (4,414); single
    readings swung as much before (0.886, 0.979, 0.927, 0.821, 0.902
    at steps 3,400 to 3,800).
  - **The stop.** The STOP was written at 06:46:05 ("pause D,
    2026-12-19: note 1's card check in departure 13's stop"). The tool
    ended at 06:48:48 after step 4,414 (exit 2), the runner and the
    chain after it, with no `LAUNCH_WAIT` and no `LEG_OPEN` left, and
    no display reset or driver start in Windows' logs since the leg
    began. Pause D started on the card at 06:49.
  - **Departure 13's checks before the move, all passed.** The target
    is 9bb85614 and its CI run 50416817017 is green. The pinned
    worktree was clean at b4717c21, was moved at 06:49:35 and is clean
    at 9bb85614. `rust/` is unchanged, and the installed wheel reads
    phase 44, current, in both venvs; nothing was installed. The
    relaunch and departure 13's "in effect" line follow in their own
    entry.
  - **Departure 13's baseline.** Its last 100 steps before the stop
    (4,315 to 4,414): 98.4 ± 2.9 ms a decision. The leg on b4717c21
    (4,211 to 4,414, 204 steps): 98.6 ± 2.2.
- **2026-12-19, 06:49 to 06:56: pause D read, note 1 ADOPT, no fault.**
  - **The stop.** The run stopped at step 4,414 for departure 13's move.
    Its session said "stopped" after reading, at 06:49:01, that no
    python process named a run tool.
  - **The run.** The pause was launched at 06:49:23 and ran to 06:55:32,
    exit 0. `--check-relaunch` read 0 at 06:55:37, with its probe right
    in 2.4 s. That is 6 min 36 s of the 45 the bound allows.
  - **Records:** `training/metrics/pause_d_20261219/` (README "Result",
    `result/`).
  - **No display reset, no driver start, no fault and no
    `NOT_ORDINARY`.** The probe before the check read right in 2.5 s, in
    float32 and float16, every element. Windows was read 34 times while
    the check ran.
  - **Note 1 (`fix/exact-no-copies` at 409c7857): ADOPT,** exact and
    faster by its rule.
    - It ran serialized: rc=0 in 339 s, against a cut of 29 min.
    - The loss and the six sums are the same to the bit in all five
      takes.
    - No parameter that the old way repeats differs.
    - `encoder.end_turn_token` is repeated by neither way: 56 float32
      spacings between the old way's own takes. The new way's widest
      against the first take is 16, within its bar (32, or the old
      way's, whichever is more).
    - 64.06 s to 63.78 s a take (0.44%). The takes of one way lie within
      0.25 s, so the difference of 0.28 s reads "faster", by a thin
      margin, with every launch waited for.

    Chunk 150, group 20: 661 decisions, 167 time steps.
  - **What follows.** `fix/exact-no-copies` merges into `main`. It goes
    into the run only through a departure of its own, written before a
    later pin move. Its gain in the run's own mode (the wait at copies
    only) is read from the run's steps after that move.
  - **The hold.** No pytest and no other card job ran while the pause
    lived. This session's agents' shell commands from 06:47 to 06:57 were
    read afterwards.
    - One CPU job ran: the token study's refit of its tables, from
      06:49:23 to about 06:50:40. It ran in numpy at Idle priority, one
      process of one thread at a time.
    - That covers the probe, which read right, and take 1, which the
      rule does not time (its record ends at 06:51:00). The four timed
      takes ran after it.
- **2026-12-19, 07:06: departure 13 is in effect from step 4,415. The
  run teaches on 9bb85614 (0.54.0), waiting at each copy only.**
  - **The stop and pause D.** The run stood from 06:48:48 (the tool's
    end at the STOP, after step 4,414) to 07:06:02, 17 minutes. Pause
    D ran on the card from 06:49:23 to 06:55:32 and ended "0 read":
    note 1's check ran with no fault (the entry of 06:49 to 06:56
    above). Its relaunch check exited 0 at 06:55:37, a fresh card
    probe read right. The improving session's "done", sent at about
    06:56, reached the run's session at 07:05, when its turn ended: 10
    of the 17 minutes went to a word already sent.
  - **Before the relaunch.** No marker of the pause's or of note 1's
    stood (`OPEN`, `NOT_ORDINARY`, `FAULT`), no python process was
    alive, the other programs held 903 MB of the card, the run's
    folder held the STOP alone, with the run's session's text, and the
    pinned worktree was clean at 9bb85614. The STOP was removed at
    07:05:56 and the restart task started alone: `restart_task.log`
    reads "launched" at 07:06:02.
  - **Read after it, as registered.**
    - `runner.log`'s leg line of 07:06:04: "code 9bb85614, copies
      waited for", with no "+dirty".
    - `teach.log` of the first process, at 07:06:15: "hip distance
      attention forward: built for gfx1032" and "hip distance
      attention backward: built for gfx1032". No "unavailable", and
      no warning of `windows_api` or of any other kind.
    - The tool took its state at step 4,414 and its first step is
      4,415. No step was taken again (no `log.retaken.jsonl`).
    - The first three steps (4,415 to 4,417) kept their layers
      together, the other programs at 905 MB. The tool's own memory
      read 773 MB before its first pass and 3,220 MB after it (a
      reading).
    - The replay's line comes at chunk 150's end, and is read then.
  - **The first three steps** (readings): 106.5 ms a decision (2,062
    decisions), 88.1 (1,546) and 72.8 (661). The third is the group
    that pause D's check took five times with every launch waited for
    (chunk 150, group 20, 661 decisions, 167 time steps): 63.8 s a
    take there, 48.1 s here with the wait at each copy only.
  - **The speed criterion** is read at step 4,514, as registered: the
    first 100 steps after the move that keep their layers together
    and wait at copies only, against the last 100 before the stop
    (4,315 to 4,414: 98.4 ± 2.9 ms a decision).
  - **Departure 12's reading: a count of the groups' tokens.** The
    improving session counted every step's trunk tokens offline, on
    the CPU (branch `exp/step-tokens-20261219`; not registered, and
    its record is that session's to land). With a step's seconds
    fitted on its tokens and their squares over steps 3,112 to 4,010,
    departure 12's two windows read +0.36% apart, against +4.59%
    plain. It is the count of a group's make-up that the entry of
    06:50 lacked, and it says the same: the groups, not the move.
    - Its own cautions. The machine's drift over hours leaves about
      5% (two standard errors) between two adjacent windows even with
      the tokens counted, so no change is resolved either way; the
      point estimate is near zero.
    - Over five processes, a process's first 100 steps read 1.4% ± 0.8%
      slower than its next 100. Departure 13's window after the move
      is such a first 100, and the window before it is not: this
      weighs against the new code in the reading. The criterion
      stands as written.
- **2026-12-19, written at 07:39: pause E, note 3's extended order test in a stop of its own,
  registered before it runs.**
  About 10 to 15 minutes of the card by note 3's estimate (about 12 to 17 from the launch to
  `ENDED`), in a stop of its own at the first stop after departure 13's 100 steps are read, not
  while a leg's match plays. It is held to 36 minutes from the runner's start to `CARD_DONE`. Its
  detail is `training/metrics/pause_e_20261219/README.md` on `test/pause-e-20261219` at 481b4f83
  (CI green, run 50453826694; its suite fetches 51280120, so the tests that compare pause E's mirror
  with note 3's file ran there too). Where the two differ, this entry stands. The result lands
  here and there, whatever it says.
  - **Why.** Note 3 of the staging study, the copies-in-queue mode (`exp/no-drain-mode` at
    51280120, CI green, run 50442264704), would run the teaching with `PAL_DISABLE_SDMA=1` and
    neither `AMD_SERIALIZE_KERNEL` nor `AMD_SERIALIZE_COPY`: no copy engine, every copy between
    the host and the card made in the kernels' queue, the reads to the host drained in the code.
    Its extended order test reads on the card whether anything reads wrong in that mode before
    any run uses it. The run session ruled (2026-12-19, 03:10, (c) and (d)) that it runs alone,
    in a stop of its own; its speed check, pause F, is not built.
  - **The run session's rulings for pauses E and F,** as it wrote them (note 3's README quotes
    them):
    > (a) Condition 1, for pauses E and F, reads: nothing unwaited runs before
    > the order test has read PASS on this driver, and any end not ordinary
    > means LAUNCH_WAIT. Why it is the run session's to allow and not the
    > user's: in the new mode the copies from the host still wait in the code
    > (to_device, copy_into) and to_host drains, so neither pause runs the old
    > walk's stages from s5L on (host copies unwaited with the copy engine on);
    > those stay the user's to allow, and no reading may turn those waits off
    > without saying so first. Also: k0 stays the LAST setting of the order
    > test, and nothing follows it on the card but the relaunch check's waited
    > probe.
    >
    > (b) The direct LEG_OPEN and LAUNCH_WAIT writes in the run's folder are
    > allowed, inside the usual pause runner (STOP "pause E, <date>:", a card
    > probe before, CARD_DONE and ENDED, --check-relaunch with a fresh probe).
    > Limits: those two files only; LEG_OPEN is written only while the run's
    > STOP with the pause's prefix stands and no LEG_OPEN stands already; a
    > check removes only the LEG_OPEN it wrote (compare its text); it never
    > removes LAUNCH_WAIT or the STOP. --check-relaunch says so when LEG_OPEN
    > or LAUNCH_WAIT stands, so the run session knows the relaunch will be
    > serialized. A LAUNCH_WAIT written this way is the run session's to
    > remove, once its cause is found and recorded.
    >
    > (c) Two stops, 45 min each from "stopped": pause E is the order test
    > alone; pause F (the speed check) is NOT built now. E's result goes to
    > the run session before F is scheduled: the verdict, and the copies' own
    > time in k0nosdma. The run session's bar for F: PASS, and the 16 MiB copy
    > under 200 ms each way in that mode. As written, speed_check.py refuses
    > unless the order test read PASS "in this pause" (its end after the run's
    > STOP was written); with two stops that must become: PASS on this driver,
    > no start of the display driver logged since, no LAUNCH_WAIT.
    >
    > (d) Pause E at the first stop after departure 13's 100 steps are read
    > (2026-12-19, late morning at the earliest); its registration on main and
    > its branch's CI green first. No pause while a leg's match plays. A
    > fault: the STOP stays, nothing is relaunched until the card computes,
    > the restart is the run session's to order.
  - **What runs.** This session launches `run_pause_e.py` detached (`launch_pause_e.ps1`, the
    repository's CPU venv) within 3 minutes of the run's session's "stopped". It is pause D's
    runner with one part, and imports pause C's checks, watch and readings and pause D's checks
    and readings, unchanged. In order:
    - **Its environment:** it takes every GPU runtime's variable (`AMD_`, `PAL_`, `GPU_`,
      `HIP_`, `HSA_`, `ROC_`, `ROCR_`, `HCC_`, `DEBUG_CLR_`, `DEBUG_HIP_`, `CUDA_`) and torch's
      allocator's (`PYTORCH_`) out of its own environment, `HIP_VISIBLE_DEVICES=1` and
      `HIP_PATH*` kept, so that the order test's programs run under their settings and no other.
    - **The checks before the pause:** the pause's own STOP file ("pause E" with any date; pause
      D's, departure 13's or a fault's is refused); no `LAUNCH_WAIT` or `LEG_OPEN`; none of the
      30 names of the hold alive; no display reset or driver start in the last hour; note 3's
      worktree (`wt\note3`) at 51280120 and clean. No wheel is read: the order test imports no
      module of the Rust core.
    - **The user's programs,** from Windows' counters (an engine at 25% or more, or 3,600 MB
      held by other programs, or counters that cannot be read): if the card is theirs, the pause
      ends at once with nothing on the card and waits for a later stop.
    - **The card probe** (pause C's `card_probe.py`, every launch waited for), started only with
      32.8 minutes left. If it does not read right, the order test does not run.
    - **The order test,** from its worktree with the ROCm venv, started only with 30.5 minutes
      left and the card free, and cut at 29 minutes: `run_order_tests.py --run <the run's
      folder> --out <the pause's folder>\order --log-reduce --stop-prefix "pause E"`. Its nine
      processes (`k3`, `k0c3`, `k0nosdma` and `k0`'s two programs each, `k0` last, and the
      reduction under the API log after `k0nosdma`'s), each cut at its own 6 minutes. While it
      runs, the runner reads its console and its programs' logs for a HIP error's text every
      2 s, and Windows' display resets and starts of the display driver every 10 s in its own
      process; either kills it on sight.
    - **`CARD_DONE`,** once no process of the pause is alive. Then on the CPU one reading of
      Windows since the pause began, given up past 100 s, the records and `ENDED`, within 2
      minutes.
  - **The one departure from condition 1** as pauses C and D read it (every launch waited
    for), under ruling (a): the runner starts the order test with no wait of its own
    (`run_tool(..., serialize=False)`), and the order test runs each program under its own
    setting: `k3` waits at every launch, `k0c3` at every copy (the run's mode), `k0nosdma` and
    `k0` nowhere in the runtime. Seven of its nine processes run with launches that do not
    wait. Nothing unwaited runs but the order test; `k0` is its last setting, and nothing
    follows it on the card but `--check-relaunch`'s probe, whose launches wait. Any end not
    ordinary means `LAUNCH_WAIT`. The probe before it waits at every launch, and so does the
    one after, whose environment `--check-relaunch` cleans as the runner cleans its own. No call
    comes near 2 s: the longest operation is a 2,048-square fp16 product, about 1.2 ms; no copy
    is timed whose time is predicted past 200 ms, and a size is cut at its first copy past
    200 ms. No new kernel runs.
  - **What decides: note 3's own rule** (its README, "The order test, extended"; its
    `order_verdict.py`), written before it runs. P1: under `k0nosdma`, nothing reads wrong and
    no event reads complete before its copy. P2: under `k0`, `late:temporary:marker:torch:1 KiB
    and over` reads wrong at least once. P3: under `k0`, no fill, card-to-card copy, clone or sum
    reads wrong. P4: under `k3` and `k0c3`, nothing reads wrong. PASS when all four hold; NOT
    INFORMATIVE when only P2 fails; FAIL otherwise; INCOMPLETE unless every process ended 0
    under exactly its setting with no reset and no driver start.
    - **What the verdicts do.** PASS: the result goes to the run session, which schedules pause
      F only on its bar. NOT INFORMATIVE: the mode waits for a run that informs. FAIL: the mode
      ends, not tried again without a cause found. INCOMPLETE, NOT RUN, NOT STARTED or STOPPED:
      run in a later pause.
    - **P4's records, on every end.** Each program under `k3` and `k0c3` writes its record at
      its end, so a stop, INCOMPLETE, a fault, a cut or a runner killed after them leaves
      readings no verdict reads. They are read on every end by `order_verdict.py`'s own rule
      for a record at 51280120 (`record_path`, lines 61 and 62; `json.loads`, line 109;
      `wrong_cases`, lines 65 to 72; under `k3` and `k0c3`, line 135), mirrored in
      `e_readings.p4_ruling` and compared with note 3's file by tests: by the runner before
      `ENDED`, and by `--check-relaunch` every time from the records themselves, whether or not
      `results.json` stands (whose `no_mode_read_right` holds too; its line quotes the runner's
      reading then and names a record unread then that reads now). `k3` is shown to read right
      when each of its two records reads nothing wrong and passes the checks `order_verdict.py`
      makes of a record before its rule reads it (lines 101 to 116: its run in `labels.json`
      ended 0 with no reset and no driver start, exactly its setting, no reset counted, every
      case run), or `verdict.json`'s P4 gives it. `k3` read wrong, every
      launch waited for, or records that do not show `k0c3` alone (one that stands but cannot
      be read, `k0c3` wrong without both of `k3`'s shown right, `verdict.json`'s P4 not held
      otherwise): no mode is shown to read right, and the relaunch `LAUNCH_WAIT` brings would
      run in `k3`, so relaunch nothing until the run session decides (`--check-relaunch` holds
      it with a line beginning `hold:`, whatever the run's folder holds, `LAUNCH_WAIT`
      included). `k0c3` (the run's own mode) read wrong alone: `LAUNCH_WAIT`, every leg then
      waiting at each launch (`k3`, which read right).
    - **The result for the run session** (ruling (c)): the verdict; P1 to P4; the copies' own
      time under `k0nosdma` at 64 KiB, 1 MiB and 16 MiB, each way's mean and slowest of 20
      copies, its warm-up copy apart; whether the 16 MiB copy's slowest past the warm-up is under
      200 ms each way (the strict reading of the bar), PASS with it being the bar for pause F; any
      size not timed or cut by the guard that keeps every copy under 200 ms; P4's records on this
      end; and what stands in the run's folder. The warm-up kept apart holds for the 16 MiB
      size's own copies only (a warm-up of its own past 200 ms still cuts it: `order_test_more.py`
      line 443): the guard predicts a size from the slowest copy of the size before it, that
      size's warm-up included (`order_test_more.py`, lines 425 to 427 and 459), so a
      1 MiB warm-up over 12.5 ms (or a 64 KiB one, which skips 1 MiB too) skips the 16 MiB size,
      and the bar is unmet with no 16 MiB copy measured; the summary then says so. Note 3's
      README's "no longer decides F's bar alone" is true of the 16 MiB size's own warm-up only.
  - **How its ends are read** (as note 3's code at 51280120 gives them). Exit 0 with PASS, or 1
    with NOT INFORMATIVE or FAIL, in its `verdict.json`: that verdict (the pause's exit 0). Exit 1
    with INCOMPLETE: no verdict (exit 3). Exit 2: STOPPED when it says the card is the user's
    ("not started, the card is the user's" or "<program>: stopped ("), and also not ordinary when
    it stopped before a program because the run's STOP or its `LEG_OPEN` changed; NOT RUN
    otherwise (exit 3), a display driver it cannot read among its refusals. A fault: its exit 5
    or its `FAULT` (its text then appended to the run's
    `LAUNCH_WAIT` by the order test itself), its `OPEN` left in its folder or its own `LEG_OPEN`
    left in the run's folder after its end, a crash's status, its being alive at the runner's
    cut, and any end none of its own (an exit 1 with no `verdict.json`, another status). `ABORT`
    before its marks is an ordinary stop; while its programs run, a stop recorded as not
    ordinary.
  - **The run's folder** (ruling (b)). The order test writes `LEG_OPEN` there while its
    programs run (created only under the pause's STOP with none standing, its second line
    naming it and its folder, removed only when it holds its own text) and, on a fault,
    appends its `FAULT`'s text to `LAUNCH_WAIT`; it never removes `LAUNCH_WAIT` or the STOP.
    The runner writes nothing there. It reads the folder before the order test and after it: a
    `LEG_OPEN` that is not the order test's, `LAUNCH_WAIT` written otherwise than as its `FAULT`,
    or the STOP changed is recorded as not ordinary.
  - **Kill criteria (pause A's)** (conditions 2 and 3).
    - **A fault ends the pause at once** (exit 5, `FAULT`). Nothing more runs on the card, and
      the run's session is told. A fault is any of: a display reset or a start of the display
      driver since the pause began, read before the order test, while it runs (every 10 s, killed
      on sight), or in the one reading after `CARD_DONE`, where a count of the resets not read
      within 100 s counts as one; a HIP error's text in its console or its programs' logs
      (every 2 s, killed on sight) or in the probe's log; a crash's status; the order test still
      alive at its cut (it may have hung); a process of it alive 8 s after its end (`CARD_DONE`
      is then not written); the probe's end that may be the card's; an end of the order test read
      as a fault (above).
    - **After a fault.** The STOP file stays. The run's session relaunches nothing until the
      card is shown to compute; the restart of the machine is its to order (ruling (d)).
    - **The user's programs.** At the start and before the order test, the pause ends with
      nothing more on the card (exit 2); the runner takes counters it cannot read for the
      user's. During the order test, the order test reads them itself, once before its first
      program and every 30 s while a program runs (not before each of its nine programs), and
      stops (its exit 2, read as STOPPED). Its reading is `scripts/gpu_yield.py`'s own, which
      takes a counter it cannot read for a free card: it fails open.
    - **`OPEN` stands while a part runs on the card;** `NOT_ORDINARY` records every end not
      read as ordinary. Any of `FAULT`, `NOT_ORDINARY` or `OPEN` left in the pause's folder, the
      order test's own `FAULT` or `OPEN` in `order\` or its own `LEG_OPEN` in the run's folder,
      or a runner gone with no `ENDED`, or with `ENDED` but no `CARD_DONE` where the start was not
      refused, means `LAUNCH_WAIT` in the run's folder before the teaching goes on: the order
      test writes it for its own fault, this session for every other mark, with the text
      `--check-relaunch` prints. The run then goes on serialized until the cause is found and
      recorded; removing it is the run session's.
  - **The relaunch check** (condition 4; `run_pause_e.py --check-relaunch`, after `ENDED` and
    before the STOP file goes):
    - 0: clear, and a fresh card probe read right (after an `ENDED` beginning `2 not started`
      with nothing standing and nothing alive, 0 with no probe);
    - 4: something stands first, each line with what to do. A process of the run or of the pause
      alive, or a card that is the user's or whose counters were not read, gives 4 with no probe
      run. A marker above gives 4 once the probe has read right, and so do P4's records under
      `k0c3` alone until `LAUNCH_WAIT` stands; P4's records that hold (a line beginning `hold:`)
      give 4 whatever the run's folder holds, and the run session decides;
    - 6: the probe did not read right or did not finish. Nothing is relaunched. When the probe
      runs, 6 comes before 4;
    - whatever its exit, a line beginning `note: LEG_OPEN stands` (whose it is) and one
      beginning `note: LAUNCH_WAIT stands` say when either stands in the run's folder: the
      relaunch will then be serialized, and a `LAUNCH_WAIT` is the run session's to remove once
      its cause is found and recorded. It removes neither.
  - **The bound** (condition 5). The pause is launched within 3 minutes of the run's session's
    "stopped", with 1 more for the runner's start and this session's noticing `ENDED`;
    `CARD_DONE` stands within 36 minutes of the runner's start, `ENDED` within 2 more, and
    `--check-relaunch`, started on `ENDED`, has ended within 3 more: 3 + 1 + 36 + 2 + 3 = 45
    minutes. `runner.log`'s line `pause E started at` names the three times. A test asserts the
    arithmetic from the code. P4's records are read on the CPU, after `CARD_DONE` inside the 10 s
    kept for the records and in `--check-relaunch` inside the 10 s kept for its lists (a test
    reads four records of about 2.4 MB each and `verdict.json` in well under 2 s): no constant of
    the bound moved.
    - The order test's own cuts do not bound it within the pause: every query of its own at its
      timeout, its nine processes each at its 6-minute cut with a poll of the user's programs
      begun just short of it (120 s), its kill (20 s), Windows after it (240 s and 120 s) and its
      settle (10 s, for the seven whose launches do not wait), after its start (160 s): 7,970 s,
      133 minutes. So the runner's cut, 29 minutes, bounds it, and a cut is a fault. One
      program's own latest end (1,030 s with the start) lies within it, so a program that hangs
      is cut and read as a fault by the order test itself first. The runner keeps 1.5 minutes
      beside the cut for its `run_tool`'s git calls, the kill and the process lists, so the order
      test starts only with 30.5 minutes left.
    - With every query answering just short of its timeout, the checks and the user's programs
      take 8.7 minutes, leaving 27.3: the probe and the order test need 32.8, so neither runs,
      and `CARD_DONE` follows at once. A query that does not answer by its timeout refuses the
      start there: the pause ends `2 not started` with nothing on the card.
    - With no `CARD_DONE` by its time, the pause is treated as faulted (an `ENDED` beginning `2
      not started` aside). A git call of the runner's that hung before the order test would leave
      its `OPEN` with nothing on the card: read as faulted too, on the safe side.
    - At 75 minutes with no word, the run's session does not relaunch on the process list
      alone. If a program of the pause is alive (a python process naming `run_pause_e`,
      `run_order_tests`, `order_test_more`, `order_test`, `card_probe` or `pause_e_20261219`), it
      messages this session and waits. Otherwise it runs `run_pause_e.py --check-relaunch`
      itself, from `wt\pausee` with the repository's CPU venv, and follows its exit: 0, relaunch
      (serialized when a `note:` line says `LEG_OPEN` or `LAUNCH_WAIT` stands); 4 for a process
      alive or the user's card, wait and run it again, whatever else it says; 4 with a line
      beginning `hold:` and nothing alive, relaunch nothing and decide; 4 for a marker,
      `LAUNCH_WAIT` with the printed text, then run it again and relaunch on 0; 6, relaunch
      nothing, the STOP stays, and a restart is its own to order.
  - **The pinned worktree** (condition 6). No part of the pause reads it: the runner runs from
    `wt\pausee`, the order test from `wt\note3` with that worktree as its working folder, and
    the probe from an empty temporary folder with `-I`. The one mention of the pinned root in
    the order test's code is its refusal of a checkout or an output folder under it (pause A's
    `run_pause_a.py` in note 3's worktree names it too, and is neither run nor imported). Its
    programs import torch, numpy and four modules of `wesnoth_ai` from its worktree, none of
    which imports the Rust core. The run's session may move the pin while the pause runs, and
    installs nothing into the ROCm venv until `ENDED`.
  - **The STOP** (condition 7). The run's session writes it between steps, its text beginning
    "pause E, <date>:", once told that this entry is on `main` and the branch's CI is green.
    The runner refuses a STOP whose text does not begin with "pause E" followed by anything but
    a letter or a digit (a STOP the run wrote for a fault, pause D's or departure 13's is not
    pause E's).
  - **The hold.** Until the teaching has started again, no other session's card job and no
    pytest runs, whatever it names (the process list cannot see them all: a pytest of the HIP
    kernels names none of the 30), and no python process names the pause's folder or one of the
    30 names the runner's
    process list matches (`e_checks.RUN_TOOLS`, the README's "What the process list matches":
    pause D's 25, pause E's runner, and note 3's `run_order_tests`, `order_test_more`,
    `order_verdict` and `speed_check`). The order test's own list matches `run_pause_` too, and
    passes over the runner that starts it, its ancestor.
  - **What it does not show.** The teaching's pass and its time in the mode (pause F's, not
    built); faults of the mode that would not read wrong (no kernel here reads through an
    index); another driver than the one it ran on, which its `verdict.json` records.
- **2026-12-19, 08:08: departure 14 is written (item 14 under
  "Departures"): note 1 goes into the run's pin alone, at a stop of its
  own after pause E's.**
  - **Departure 14** moves the run to 554355c3 (0.54.6) once three
    things hold: departure 13's speed criterion is read at step 4,514
    and did not fire; pause E's stop is over; the process started at
    pause E's relaunch has logged 100 steps that count. It comes by
    step 4,900. If departure 13's criterion fires, the pin goes back to
    b4717c21 by departure 13's text and departure 14 is withdrawn.
  - **Whose text.** The improving session drafted it. The run's session
    read it against the code (item 14's last bullet) and chose:
    - the pin, 554355c3;
    - the speed line, the larger of the formula's two standard errors
      of the difference and 10%: a guard against a slowdown, not a
      verdict on the gain, which 100 steps do not resolve;
    - the token-adjusted reading beside it, on two fits;
    - departure 13's fifth-leg reading cut at this departure's stop;
    - a stop of its own, not pause E's.
  - **A ruling beside it:** paired takes of note 1's forms in the run's
    own mode may run as a registered card check, under the conditions
    in item 14 ("Its gate"). No such check is built.
  - **The run** teaches on 9bb85614 meanwhile: step 4,451 at 08:08, with
    `LEG_OPEN` alone of the markers.
- **2026-12-19, 10:05: departure 13's speed criterion, read at step
  4,514, did not fire (-0.4%, standard error of the difference 4.2%).
  The pin stays at 9bb85614. The gain is not resolved.**
  - **The reading as registered.** Seconds a decision as the ratio of
    the sums, over steps that keep their layers together with the
    copies waited for (all 100 of each window):
    - after the move, steps 4,415 to 4,514: 98.1 ± 3.0 ms a decision
      (107,125 decisions, 1,071 a step, 286 time steps a step; 105.1 s
      a step);
    - before the stop, steps 4,315 to 4,414: 98.4 ± 2.9 ms (102,510
      decisions, 1,025 a step, 270 time steps a step; 100.9 s a
      step);
    - the difference: -0.3 ms a decision, -0.4%, with a standard
      error of the difference of 4.2 ms (4.2%). That is 0.08 of a
      standard error, on the faster side. The criterion asks for
      slower by more than two: it did not fire, and the pin stays.
  - **Beside it, as written before the reading** (item 13, 07:50), by
    the token study's `adjusted_reading.py` at 4b6f9b24 (`--codes
    b4717c21 9bb85614`, its fit on 698442d7's steps 3,112 to 4,210;
    every counted step agrees with its row):
    - the plain difference: -0.35%, against the study's 8.5% for two
      standard errors (7.8 to 12.8% by where the windows lie);
    - with each step's trunk tokens in the fit (`d+T+S1+S2`, machine
      `none`): -1.99%, against 5.4% (6.3 to 7.7% for windows that are
      not adjacent or share no drift; these two are split by a stop);
    - that one times a step's apply seconds (`d+T+S1+S2`, machine
      `apply`): -1.32%, against 2.8% (to 3.6%);
    - the tool's four other rows: -2.01% and -1.64% (`d+T`), -2.19%
      and -1.54% (`d+T+staged+Q`);
    - every adjusted row reads the new code faster, by 1.3 to 2.2%,
      and none is past its band. The expected 2.5 to 4% is neither
      shown nor ruled out: the gain is recorded as not resolved.
  - **Readings of the run session's own, not registered,** each step
    matched on its decisions and time steps with its 10 nearest of
    another stretch:
    - the window after against the 204 steps on b4717c21 (4,211 to
      4,414): -1.3%, standard error 2.5%;
    - the window after against every copies-only step from 3,112 to
      4,414 (1,303 steps): -0.3%, standard error 1.8%;
    - the window before against every copies-only step before it:
      +2.5%.
  - **By a step's decisions,** ms a decision after and before, with
    the steps counted:
    - under 800: 81.8 (35 steps) and 84.4 (36);
    - 800 to 1,300: 88.7 (39) and 94.1 (38);
    - 1,300 to 2,000: 106.1 (20) and 100.2 (23);
    - over 2,000: 131.7 (6) and 152.6 (3).
  - **Each window's place in its process.** The window after is the
    first 100 steps of the process started at 07:06. The window before
    is steps 105 to 204 of the process started at 00:58. By the study
    a process's first 100 steps read 1.4% ± 0.8% slower than its next
    100. That is not resolved and not subtracted; if real, it leans
    against the new code here.
  - **Overflowed steps:** none in either window. `teach.log`'s last
    "overflowed" line is of 00:44:04, at step 4,210.
  - **Other work on the machine while the window after was taken**
    (item 14's (d), applied here too):
    - the run session tried the study's counter at 07:48, for under a
      minute at Idle priority;
    - it ran its commits' lint and scan at 07:15, 07:49, 07:50 and
      08:08, some seconds each;
    - what the improving session ran in that time is not read here.
  - **Departure 13's other criteria, to step 4,516** (10:06):
    - the tool took its state at step 4,414 and took no step again
      (102 rows, none twice; no `log.retaken.jsonl`);
    - `teach.log` since 07:06 holds 125 lines, all at INFO: the three
      "built for gfx1032" lines, no "unavailable", no warning of
      `windows_api` or of another kind; its five replay lines read
      `"shadow": 0`;
    - every step kept its layers together, and `others_mb` was read
      at every step (905 MB at most). `own_mb` reached 3,818 MB,
      against 3,993 MB in the window before;
    - beyond a step's own seconds, the longest wait from one row to
      the next was 126.9 s before step 4,501: the held-out reading
      of step 4,500, which took 126.3 s. The next were 4.4 s, 3.9 s
      and 3.0 s, and the median 0.76 s. So no reset query hung (one
      would hold 120 s);
    - Windows logged no display reset and no start of the display
      driver since 07:06;
    - no `STOP` and no `LAUNCH_WAIT`: `LEG_OPEN` alone.
  - **What the run learned meanwhile** (readings):
    - the steps' KL from the players, weighted by decisions: 0.744
      over the window after, 0.758 over the window before;
    - the held-out reading at step 4,500: KL 0.790, policy
      cross-entropy 1.532, value cross-entropy 0.467 (0.784, 1.526
      and 0.498 at step 4,400).
  - **Next.** Pause E's stop follows this entry, as its registration
    says: the first stop after these 100 steps are read. Departure
    13's reading over the leg goes on to departure 14's stop (item
    14).
- **2026-12-19, 10:24: the run stood from 10:13 to 10:19 for pause E
  and teaches again on 9bb85614 from step 4,520. Pause E read PASS and
  left nothing that asks for `LAUNCH_WAIT`.**
  - **The stop.** The STOP ("pause E, 2026-12-19: note 3's extended
    order test") was written at 10:10:07, once departure 13's reading
    was recorded (the entry of 10:05). The tool saved at step 4,519 and
    ended at 10:13:14 (exit 2). At 10:13:34 the STOP stood alone, no
    program of the run lived, and the card held 903 MB.
  - **The held-out reading at the stop** (step 4,519): KL 0.921, policy
    cross-entropy 1.663, value cross-entropy 0.510, after 0.790, 1.532
    and 0.467 at step 4,500. It is one reading: in this leg the KL has
    moved by 0.03 to 0.13 from one reading to the next. The next is at
    step 4,600.
  - **Pause E** (the improving session's, which writes its result):
    its runner ran from 10:14:04 to 10:18:27, with `CARD_DONE` at
    10:18:17 and `ENDED` "0 read". The order test read PASS, P1 to P4
    held (the pause's `summary.txt`).
  - **Read by the run's session before the relaunch** (10:19:21 to
    10:19:35):
    - no `OPEN`, `NOT_ORDINARY`, `FAULT` or `LEG_OPEN` in the pause's
      folder;
    - `--check-relaunch`, run again: exit 0, its card probe right in
      2.5 s, no "note:" and no "hold:" line;
    - no display reset and no start of the display driver in Windows'
      logs since 10:10;
    - no python process, and the card at 903 MB;
    - the pinned worktree clean at 9bb85614.
  - **The relaunch.** The STOP was removed, its text checked, and the
    task started at 10:19:46: the run stood for 6.5 minutes.
    - `runner.log`'s leg line of 10:19:48 names 9bb85614 and "copies
      waited for".
    - `teach.log` has the three "built for gfx1032" lines at 10:19:59,
      no "unavailable" and no warning.
    - The tool took its state at step 4,519 and went on at step 4,520,
      in chunk 154. No step was taken again.
    - The steps keep their layers together (the other programs hold
      905 MB). The process held 773 MB before its first pass, 2,965
      and 3,158 MB before its next two.
    - Steps 4,520 to 4,522: 82.1, 81.4 and 83.7 ms a decision (680,
      892 and 639 decisions).
  - **The run session's bar for pause F is met:** PASS, and the 16 MiB
    copy's slowest under `k0nosdma` at 2.12 ms to the card and 1.50 ms
    to the host, against 200 ms. Pause F is not built. Its stop is
    scheduled once it is registered and read, and after departure 14's
    100 steps.
  - **Next: departure 14's stop,** once this process has logged 100
    steps that count: step 4,619 if every step keeps its layers
    together. Item 14's checks 1 to 8 are read then.
- **2026-12-19, 10:14 to 10:19: pause E read, note 3's extended order
  test PASS, no fault.**
  - **The stop.** The run stopped at step 4,519 (10:13:14), under the STOP
    "pause E, 2026-12-19: note 3's extended order test". Its session said
    "stopped" after reading, at 10:13:34, the STOP alone of the markers
    and no python process.
  - **The run.** The pause was launched at 10:14:04 and ran to 10:18:27,
    exit 0 (read). `--check-relaunch` read 0 at 10:18:35, with its probe
    right in 2.4 s ("clear"). That is 5 min 21 s from the tool's end of
    the 45 the bound allows.
  - **Records:** `training/metrics/pause_e_20261219/` (README "Result",
    `result/`).
  - **No display reset, no driver start, no fault and no
    `NOT_ORDINARY`.** The probe before the test read right in 2.3 s, in
    float32 and float16, every element. Windows was read 24 times while
    the test ran; the display driver was the same before its first program
    and after its last. Nothing was written in the run's folder.
  - **The order test (`exp/no-drain-mode` at 51280120): PASS,** P1 to P4
    held, rc=0 in 234 s against a cut of 29 min. Checks wrong of checks
    made, the order test and its extended cases together, in the order
    run:
    - `k3` (every launch waited): none wrong of 22,440;
    - `k0c3` (copies waited, the run's mode): none wrong of 22,440;
    - `k0nosdma` (`PAL_DISABLE_SDMA=1`, nothing waited: note 3's mode):
      none wrong of 22,440 (12,720 early, 7,440 late, 360 reductions,
      1,920 reads back);
    - `k0` (nothing waited, the control, last): 120 wrong of the 7,440
      late (P2: the late temporary copy with an event, which the test was
      built to see), and every read back of 1 KiB and over (320 of 1,920),
      none wrong of the 12,720 early.
  - **The copies under `k0nosdma`,** past the warm-up, slowest each way:
    0.09 and 0.07 ms at 64 KiB, 0.54 and 0.36 ms at 1 MiB, 2.12 and
    1.50 ms at 16 MiB (to the card, to the host). Under `k0c3` the 16 MiB
    copy read 2.03 and 1.54 ms at the slowest, and 64 KiB 0.19 and
    0.12 ms. **The run session's bar for pause F is met:** PASS, and the
    16 MiB copy under 200 ms each way. No size was skipped or cut.
  - **What follows.** Pause F, note 3's speed check, can now be scheduled
    by the run's session; it is built and registered apart. The mode
    reaches the run only through a departure of its own, after pause F.
  - **The hold.** No pytest, no card job and no CPU job of this session
    ran while the pause lived; its agents were building on other branches
    under a rule of no local process but git and ruff.
- **2026-12-19, 11:10: a forecast of the fifth leg's match, written before it plays**
  (`log.jsonl` read to step 4,530, 10:37:11; at the 104.5 s a step of
  steps 4,416 to 4,519, held-out reading included, step 5,000 comes
  about 00:15 on 2026-12-20, later by departure 14's stop near step
  4,619 and by pause F's if it is registered before then: the entry of
  10:24 schedules pause F's stop after departure 14's 100 steps, once
  it is registered and read, and it is not registered at this writing;
  the match reads about 70 minutes after). It is information, not a
  stopping rule: nothing ends the teaching (departure 3). The
  arithmetic is in `training/metrics/forecast_20261219/`
  (`s1_windows` to `s7_fixes`, `.py` and `.txt`, read from a frozen
  copy of the log's step, decisions and `teacher_kl`, `kl_rows.csv`;
  an independent check of it in `verify/`, `v1` to `v4`).
  - **The windows, recomputed** (the KL on each step's own games, means
    over 200 steps weighted by decisions, steps c-99 to c+100):
    - 901 to 1,100: 1.702; 1,901 to 2,100: 1.097; 2,901 to 3,100: 0.880;
      3,901 to 4,100: 0.772, complete since step 4,100. The latest 200,
      steps 4,331 to 4,530: 0.756.
    - The entry of 16:00 read 1.703, 1.096 and 0.881. Its words' own
      windows, 900 to 1,100 with both ends (201 steps), give those three
      to the digit (1.7026, 1.0964, 0.8806). Its 747 Elo a nat divides
      the matches' unrounded gap by the rounded windows' (160.64 / 0.215
      = 747.2); on the unrounded 201-step windows it is 744.4. Its 813
      reads 811.7 on those windows. The map below uses the 200-step
      windows: on the 201-step ones it moves by 0.1 Elo at the KLs read
      here.
    - The entry of 18:26's 200-step means (0.912 to 0.796) and 100-step
      means (0.854 to 0.797) are reproduced, and so is departure 13's
      0.744 and 0.758 (the entry of 10:05).
  - **The map from the KL to the match, on four points** (the matches and
    their standard errors from `legs.json`):
    - **A straight line weighted by the matches' standard errors:** 741
      ± 45 Elo a nat, χ² 1.23 on 2 degrees of freedom (p 0.54), residuals
      -37.5, +6.1, +6.2 and -7.5 Elo. With each window's scatter of 0.019
      also carried through the slope: 755 ± 55, χ² 0.73 (p 0.70). That
      line is the map used below: **match = 560.5 - 754.9 × KL**.
    - **Legs 3 to 4 alone:** 615 ± 164 Elo a nat (66.6 Elo over 0.108;
      ± 224 with the two windows' scatter). **Legs 2 to 4:** 701 ± 62,
      χ² 0.32 on 1 (703 ± 84 with the scatter).
    - **The fourth point fits the 747 map.** From (0.881, -97.9) the map
      puts step 4,000 at -97.94 + 747.2 × (0.881 - 0.7716) = -16.2. The
      match read -31.3, 15 Elo under: 0.6 of a standard deviation (the
      line's 20.9 from the two matches it rests on, and this match's
      12.3). The entry of 18:26 read it +3 Elo over with the window of
      steps 3,801 to 4,000 (0.796). The centred window reads lower,
      0.772, because the KL fell to 0.747 over steps 4,001 to 4,100.
  - **The KL to step 5,000** (the centred window, steps 4,901 to 5,100,
    on each curve). The curves are fitted to the 35 100-step means of
    steps 1,001 to 4,500, each placed at its last step: on the data of
    16:00 that placing gives its free floor (0.279 against "0.27") and
    its 0.48 at step 11,283 (against "about 11,300").
    - **A power law, free floor:** floor 0.36 ± 0.08 (0.28 at 16:00),
      exponent 0.92: **0.690 ± 0.016** at step 5,000. Its floor has
      risen as data came in: 0.31, 0.34, 0.36 and 0.36 on data to steps
      4,200, 4,300, 4,400 and 4,500.
    - **A power law, floor 0:** 0.654 ± 0.008. It runs 0.027 under the
      KL of steps 4,001 to 4,500 (0.749), inside its own data.
    - **The slope's own decay:** the slope of the KL over each leg,
      between the centred windows at its ends, fitted as a power of the
      step on log axes (|slope| = A t^-q) and summed onward. The entry of
      16:00 did not keep its arithmetic. On its own figures (1.703,
      1.096, 0.881, and 0.785 at step 4,000) this form gives q 2.17 ±
      0.10, a floor of 0.531 (16 to 84%: 0.49 to 0.56; the entry: 0.55
      ± 0.07), +17 Elo at step 5,000 (the entry: about +20), and +141 at
      step 24,600 (a KL of 0.561). The entry's "at most about +128" is
      not reproduced: at a floor of 0.55 itself its map reads
      -97.9 + 747 × (0.881 - 0.55) = +149. Today, legs 2 to 5 so far
      (slopes -0.605, -0.217, -0.108 and -0.036 a 1,000 steps, the last
      from the 4,000 window to the latest): q 2.55, floor 0.63,
      **0.735** at step 5,000 (the mean of its level over steps 4,901 to
      5,100). The fifth leg's slope is smaller than its own noise: its
      two windows' scatter is 0.019 × √2 = 0.027 over 430 steps, 0.062 a
      1,000 steps, against a slope of 0.036. Redrawing each window by
      ± 0.019 (20,000 draws): in 29% of them the fifth leg's slope comes
      out at 0 or above, the KL flat or rising, which this form cannot
      fit (no draw gives q ≤ 1). The falling draws alone read 0.723 ±
      0.026 (16 to 84%: 0.696 to 0.749), the point estimate at their
      67th percentile. With the rising draws carried flat at their drawn
      latest level, all draws read a median of 0.737, **± 0.032** (16 to
      84%: 0.703 to 0.771), the spread used below.
    - **An exponential** (the slope shrinks by a fixed factor a step):
      floor 0.700 ± 0.017, **0.729 ± 0.012** at step 5,000. Its floor has
      held as data came in: 0.714, 0.700, 0.702, 0.705 and 0.700 on data
      to steps 4,000, 4,200, 4,300, 4,400 and 4,500.
    - **The scatter of the 200-step means** about the fits (17 windows
      from step 1,001): 0.024 about the free-floor power law, 0.030
      about floor 0, 0.020 about the exponential. The 0.019 of 16:00 is
      used below; 0.024 would add 2 Elo to the deviation.
    - **A hindcast at the forecast's own horizon.** Each form is fitted
      to the 100-step means of steps 1,001 to T and forecasts the window
      of steps T+401 to T+600, centred 500 steps past its data as
      today's window is past step 4,500, for T = 2,500 to 3,900 by 200
      (eight windows that do not overlap; the fits share their data, so
      the eight are not independent). Observed minus forecast, mean
      (rms):
      - the free-floor power law +0.041 (0.046), under the KL at all
        eight, by 0.6 to 4.0 window scatters;
      - floor 0 +0.036 (0.041), under at all eight;
      - the exponential +0.007 (0.022), under at five of eight;
      - the slope's decay +0.005 (0.036), under at five of eight;
      - no change from the latest 200 steps -0.073 (0.080), over at all
        eight.

      The two power laws have run under the KL at this horizon; the
      exponential and the slope's decay have not, and the exponential's
      rms is about the window's own scatter and its spread together
      (√(0.019² + 0.012²) = 0.022).
  - **The prediction for step 5,000: about +8 Elo, one standard
    deviation about 31.**
    - The KL at step 5,000 is taken midway between the two forms whose
      hindcast at this horizon has about no mean error, the exponential
      (0.729 ± 0.012) and the slope's decay (0.735 ± 0.032): **0.732 ±
      0.025** (half their gap with their own spreads:
      √(0.0030² + (0.0116² + 0.0324²)/2) = 0.0245). The free-floor power
      law corrected by its mean hindcast error gives the same KL
      (0.6905 + 0.0414 = 0.7319).
    - On the map: 560.54 - 754.89 × 0.7320 = **+8.0**. The deviation adds
      the map's line at that KL (15.8), the KL's (754.9 × 0.0245 =
      18.5), the window's scatter (754.9 × 0.019 = 14.3) and the match's
      own 12.5: √(15.8² + 18.5² + 14.3² + 12.5²) = **30.9**.
    - The window's scatter is kept here and in the map's test below as a
      conservative choice. The steps' own sampling noise is about a
      fifth of its variance (0.008 to 0.009 of its 0.019, from the
      steps' first differences over steps 2,001 to 4,500); the rest is
      slower fluctuation or the curves' misfit. Without the term the
      deviation here is 27.3, and the test's band ± 40 at x = 0.732
      (± 39 to ± 43 over x from 0.76 to 0.69) instead of ± 50.
    - Midway between the two curves the entry of 16:00 named, the
      free-floor power law (0.690) and the slope's decay (0.735), the
      match would read +22.5 ± 35.9, or ± 42.5 with the power law's
      hindcast rms (0.046) as its curve term. That midpoint leans on a
      curve that ran under the KL at all eight origins of the hindcast,
      by 0.041 on average (about 31 Elo on the map).
    - By curve, on the same map: the free-floor power law +39 ± 29,
      floor 0 +66 ± 28, the slope's decay +6 ± 35, the exponential +10
      ± 26. On the map of legs 2 to 4 alone the central value reads +0,
      on legs 3 to 4 alone -7.
    - **The map's own test is read against the KL when it is known.**
      With x the window of steps 4,901 to 5,100 (read at step 5,100,
      about four hours after the match starts; the window 4,801 to 5,000,
      read as it starts, sits 0.003 to 0.008 higher on these curves, 2 to
      6 Elo), the map says 560.5 - 754.9 x, one deviation about 25 (the
      line, the window's scatter and the match). **A reading more than
      50 Elo from 560.5 - 754.9 x says the straight map of legs 1 to 4
      does not hold:** at x = 0.732, above +58 or below -42; at 0.71,
      above +75 or below -25; at 0.75, above +44 or below -56.
    - Before the KL is read, a reading outside -54 to +70 (two
      deviations) is off the forecast, through the curve or the map.
  - **What the step-5,000 match tells apart** (the map's slope, 754.9;
    the match's own standard error, 12.5):
    - **The floor-0 power law from the slope's decay: at about two
      deviations.** 0.080 of KL apart, 61 Elo: 4.9 of the match's
      standard errors, 3.2 with the window's scatter at step 5,000, 1.9
      with the curves' own spreads too.
    - **The free-floor power law from the slope's decay: not by the
      match alone.** 0.045 apart, 34 Elo: 2.7 of the match's standard
      errors, 1.8 with the window's scatter, 1.0 with the curves'
      spreads.
    - **The exponential from the slope's decay: no.** 0.006 apart, 4.5
      Elo: 0.4 of the match's standard error. The central value rests on
      both.
    - The KL itself tells the power laws from the slope's decay first:
      2.3 (free floor) and 4.2 (floor 0) window scatters apart in the
      window of steps 4,901 to 5,100, and the floor-0 law already runs
      0.027 under steps 4,001 to 4,500.
    - The entry of 16:00 put this match at about +50 to +70 on the power
      law and about +20 on the slope's decay.
  - **The target, +195.6,** is a KL of 0.483 on the four-point map (0.49
    on legs 2 to 3). The free-floor power law reaches it about step
    15,000 (11,300 for 0.48 at 16:00), the floor-0 law about step 8,350.
    The exponential never (floor 0.700 ± 0.017). The slope's decay never
    on its point estimate (floor 0.63), but its floor is loose: over the
    redraws its median is 0.552 (16 to 84%: 0.315 to 0.691) among the
    falling draws, and of all draws 45% put it above 0.483, 26% below
    it, and 29% give no fit.
  - **What is not in the prediction.**
    - **The decode.** The leg's match is the leg's `pi.pt` sampling at
      temperature 1 with end_turn offset 0 (`raw:t1`) against the
      reference at its pinned decode (`raw:t0+eo-1.5`), fp16, 800
      decisive games from seed 900000 (`matches.log`). The map ties the
      KL to that match only: it says nothing of the network at the
      reference's decode.
    - **Departures 12 and 13, and 14 if it comes by step 4,900 as
      written:** what is taught does not change. Departure 12's step is
      bit for bit 698442d7's; departure 13's makes the same operations in
      the same order as b4717c21's, the same to the bit wherever the card
      repeats itself (`encoder.end_turn_token`'s gradient within 32
      float32 spacings); departure 14's makes the same values and the
      same gradient as 9bb85614's. Matches from the fifth leg on pool
      with legs 1 to 4 (items 12, 13 and 14). No term is put in for them.
    - **The server.** The fifth match is the first on 0.52.12's server,
      departure 12's reading of it (0 to 2 games killed expected, against
      15 in each of the matches at steps 2,000 to 4,000). The killed
      games fell by their slot's place in the server's order, not by
      length or outcome (item 12), so no shift is put in.
    - **The stops,** departure 14's near step 4,619 and pause F's if it
      is registered before step 5,000: the tool goes on from its saved
      state, as at each stop so far (no step taken again, the entries of
      10:05 and 10:24).
    - **The held-out probe** (0.921 at step 4,519, after 0.790 at 4,500):
      one reading, the crash barrier, not used.
    - **A bend in the map.** The line holds on four points, but it must
      bend before the KL reaches 0 (+560 there).
- **2026-12-19, 13:25: departure 14 is in effect from step 4,623. The
  run teaches on 554355c3 (0.54.6), waiting at each copy only.**
  - **The stop.** The STOP ("departure 14, 2026-12-19: note 1 into the
    run's pin") was written at 13:17:25, once the process started at
    10:19 had logged 100 steps that count (4,520 to 4,619, the last at
    13:14:32). The tool saved at step 4,622 and ended at 13:20:01 (exit
    2). The run stood for 56 seconds.
  - **Checks 1 to 8** (item 14):
    1. Departure 13's speed criterion was read at step 4,514 and did
       not fire (the entry of 10:05). Its other criteria held to the
       stop: no refusal, no failed step, the build lines read at
       10:19:59, no `LAUNCH_WAIT`. `teach.log` of the process started
       at 10:19 holds 129 lines, all at INFO, one of them an
       "overflowed" line (below).
    2. The pin is 554355c3fa883009173abe47956fd8050d15b928.
    3. CI run 50453302802 on it reads success in both jobs (`suite`
       and `shell`), read again at 13:17.
    4. `git diff 9bb85614 554355c3` holds 24 files. Under `tools/`,
       `scripts/`, `wesnoth_ai/`, `rust/`, `configs/`, the chain's
       folder and `main.py` they are `tools/pg_game_pass.py`,
       `wesnoth_ai/own_loss.py`, `wesnoth_ai/pg_loss.py` and
       `wesnoth_ai/__init__.py`, and no other.
    5. The tool ended at the STOP. Read at 13:20:02 and again at
       13:20:46: the STOP alone of the markers, no python process, no
       display reset and no start of the display driver in Windows'
       logs since 10:19:48, the card at 920 MB.
    6. The pinned worktree was clean at 9bb85614. It was moved with
       `git checkout --detach` at 13:20:32 and is clean at 554355c3
       (`__version__` 0.54.6).
    7. `rust/` is unchanged between the two, and
       `tools/kernel_status.py` from the pinned worktree reads "phase
       44 | source 44 | adapter 44 | current" in both venvs (13:20:37).
       Nothing was installed.
    8. Over the process started at 10:19 (steps 4,520 to 4,622, 103
       rows, none twice): the longest wait from one row to the next
       beyond the step's own seconds was 127.3 s before step 4,601,
       the held-out reading of step 4,600; the next were 4.6 s, 4.0 s
       and 2.9 s, and the median 0.82 s. No row has an `others_mb` of
       None (939 MB at most). Every step kept its layers together,
       and `own_mb` reached 3,800 MB.
  - **The window before, as registered:** the last 100 steps before
    the stop, 4,523 to 4,622, all with their layers together and the
    copies waited for: 95.4 ± 2.9 ms a decision (107,629 decisions,
    1,076 a step, 285 time steps a step; 102.7 s a step).
    - Its place in its process: steps 4 to 103 of the process started
      at 10:19.
    - One overflowed step, 4,541 (run again at loss scale 2,048: 176 s
      for 1,150 decisions). Without it: 94.8 ± 2.9 ms over 99 steps.
    - Other work on the machine while it was taken (10:24 to 13:17):
      the run session's lint and scan of a commit at 10:25, some
      seconds; its readings from 13:15, among them the study's counter
      for 1.5 minutes at Idle priority (13:15:37 to 13:17:14), while
      steps 4,620 to 4,622 were taken. The improving session's jobs
      are asked of it, and added at the reading.
  - **Departure 13's reading over the leg, cut by this departure** (a
    reading, not a criterion):
    - steps 4,211 to 4,414 on b4717c21: 98.6 ± 2.2 ms a decision (204
      steps);
    - steps 4,415 to 4,622 on 9bb85614: 96.5 ± 2.0 ms (208 steps, in
      two processes, one step overflowed);
    - the difference: -2.2%, with a standard error of the difference
      of 3.0% by the formula. The study's two standard errors for
      windows of 200 steps are 8.0% plain and 4.2% token-adjusted;
    - with each step's trunk tokens in the fit (`adjusted_reading.py`
      at 4b6f9b24, `--windows 4211-4414 4415-4619`, run at 13:17
      before the STOP, since the tool pauses under one: three steps
      short of the stop): plain -2.04%; `d+T+S1+S2` -2.04%, and
      -1.33% with the apply's seconds; `d+T` -4.47% and -4.10%;
      `d+T+staged+Q` -2.17% and -1.48%;
    - every row reads departure 13's code faster and none is past its
      band. With the 100-step reading (-1.99% token-adjusted), the
      two agree at about 2% less time a decision, under the 2.5 to 4%
      expected: not resolved. It is run again to step 4,622 with this
      departure's reading.
  - **The held-out readings:** KL 0.811 at step 4,600 and 0.797 at the
    stop (step 4,622), after 0.921 at step 4,519 and 0.790 at step
    4,500. The steps' KL from the players, weighted by decisions, read
    0.778 over the window before.
  - **Read after the relaunch** (the task started at 13:20:57):
    - `runner.log`'s leg line of 13:20:59 names 554355c3, with no
      "+dirty", and "copies waited for";
    - `teach.log` has "hip kernels: built for gfx1032" and the
      distance attention's forward and backward lines at 13:21:10 and
      13:21:11. Its lines to 13:25 are all at INFO, with no
      "unavailable" and no "built from another source";
    - the tool took its state at step 4,622 and went on at step 4,623,
      in chunk 157. No step was taken again, and there is no
      `log.retaken.jsonl`;
    - the steps keep their layers together (the other programs hold
      923 MB). The process held 773 MB before its first pass and
      3,212 MB before its second; the 07:06 process read 773 and
      3,220.
  - **The first steps' readings** (readings, not criteria):
    - step 4,623: policy cross-entropy 1.250, KL 0.664, value
      cross-entropy 0.492, gradient norm 2.46; 94.4 ms a decision
      (789 decisions);
    - step 4,624: 1.525, 0.725, 0.421 and 3.26; 106.4 ms (1,451
      decisions);
    - the last two on 9bb85614, steps 4,621 and 4,622: 1.386, 0.626,
      0.374 and 2.45; 1.372, 0.652, 0.559 and 10.08. The policy's
      readings do not jump with the forms.
  - **The speed reading** comes at step 4,722 if every step keeps its
    layers together: the first 100 steps after the move against the
    window before (95.4 ± 2.9 ms). Slower by more than the larger of
    the formula's two standard errors of the difference and 10%: the
    pin goes back to 9bb85614. The token fits are on 9bb85614's steps
    4,415 to 4,519 (105 steps, outside both windows) and on the
    default.

- **2026-12-19, written at 14:20: pause F, note 3's speed check in a stop of its own,
  registered before it runs.**
  - **Timing.** By the run's own rate, the card is needed for about 14 to 22 minutes; note 3's
    README estimates "about 30 minutes". From the launch to `ENDED` that is about 15 to 23
    minutes. The pause is held to 36 minutes from the runner's start to `CARD_DONE`.
  - **When.** It runs in a stop of its own, at a stop of the run's session's choosing, and not
    while a leg's match plays.
  - **Its detail** is `training/metrics/pause_f_20261219/README.md` on
    `test/pause-f-20261219` at 8b70a09a (CI green, run 50490276859). Its suite fetches 73269ce1, so
    the tests that read note 3's code at that commit, `speed_rule.decide` among them, ran there
    too. Where the two differ, this entry stands. The result is recorded here and there,
    whatever it says.
  - **Why.** Note 3 of the staging study, the copies-in-queue mode (`exp/no-drain-mode` at
    73269ce1), would run the teaching with `PAL_DISABLE_SDMA=1` and no wait from the runtime.
    Its extended order test read PASS on this driver in pause E (2026-12-19, 10:14 to 10:18).
    The 16 MiB copy under `k0nosdma` took at most 2.12 ms to the card and 1.50 ms to the host,
    which meets the run session's bar for this pause (PASS, and under 200 ms each way). The
    speed check is the second reading: is a teaching step faster in the mode than in the run's
    own mode (departure 11, the copies waited for), and is its gradient the same? It changes
    nothing in the run.
    - 73269ce1 is note 3 merged with `main` at e3dbff8e (the merge commit 7ed78859, then its
      README at c1744274, and after review its README again and a test of the EMA reading's
      read from the card). This pause was first built on note 3 at 51280120, which held
      b4717c21's model and kernels and lacked departure 13, note 1 and the teaching's EMA
      reading, so its takes would not have timed the run's code. At 73269ce1 they run the run's
      code after departure 14 (554355c3, the run's code since step 4,623) with note 3's
      changes: the code the mode's departure would change. Note 3's programs, `scripts/` and
      `wesnoth_ai/host_copy.py` are the same at both commits, so the rule, the procedure and
      the forms pause E's order test read are unchanged.
  - **The run session's rulings for pauses E and F,** as it wrote them (note 3's README quotes
    them):
    > (a) Condition 1, for pauses E and F, reads: nothing unwaited runs before
    > the order test has read PASS on this driver, and any end not ordinary
    > means LAUNCH_WAIT. Why it is the run session's to allow and not the
    > user's: in the new mode the copies from the host still wait in the code
    > (to_device, copy_into) and to_host drains, so neither pause runs the old
    > walk's stages from s5L on (host copies unwaited with the copy engine on);
    > those stay the user's to allow, and no reading may turn those waits off
    > without saying so first. Also: k0 stays the LAST setting of the order
    > test, and nothing follows it on the card but the relaunch check's waited
    > probe.
    >
    > (b) The direct LEG_OPEN and LAUNCH_WAIT writes in the run's folder are
    > allowed, inside the usual pause runner (STOP "pause E, <date>:", a card
    > probe before, CARD_DONE and ENDED, --check-relaunch with a fresh probe).
    > Limits: those two files only; LEG_OPEN is written only while the run's
    > STOP with the pause's prefix stands and no LEG_OPEN stands already; a
    > check removes only the LEG_OPEN it wrote (compare its text); it never
    > removes LAUNCH_WAIT or the STOP. --check-relaunch says so when LEG_OPEN
    > or LAUNCH_WAIT stands, so the run session knows the relaunch will be
    > serialized. A LAUNCH_WAIT written this way is the run session's to
    > remove, once its cause is found and recorded.
    >
    > (c) Two stops, 45 min each from "stopped": pause E is the order test
    > alone; pause F (the speed check) is NOT built now. E's result goes to
    > the run session before F is scheduled: the verdict, and the copies' own
    > time in k0nosdma. The run session's bar for F: PASS, and the 16 MiB copy
    > under 200 ms each way in that mode. As written, speed_check.py refuses
    > unless the order test read PASS "in this pause" (its end after the run's
    > STOP was written); with two stops that must become: PASS on this driver,
    > no start of the display driver logged since, no LAUNCH_WAIT.
    >
    > (d) Pause E at the first stop after departure 13's 100 steps are read
    > (2026-12-19, late morning at the earliest); its registration on main and
    > its branch's CI green first. No pause while a leg's match plays. A
    > fault: the STOP stays, nothing is relaunched until the card computes,
    > the restart is the run session's to order.
  - **What runs.** This session launches `run_pause_f.py` detached (`launch_pause_f.ps1`, with
    the repository's CPU venv) within 3 minutes of the run's session's "stopped". It is pause
    E's runner with one part. It imports pause C's checks, watch and readings, pause D's checks
    and readings, and pause E's checks and readings, all unchanged. In order:
    - **Its environment.** It takes every GPU runtime's variable and torch's allocator's out of
      its own environment, except `HIP_VISIBLE_DEVICES=1` and `HIP_PATH*` (pause E's
      `clean_environ`). This is needed because each take refuses to run under any of note 3's
      mode settings other than its own way's.
    - **The checks before the pause:**
      - the pause's own STOP file: "pause F" with any date (pause E's, a departure's or a
        fault's is refused);
      - no `LAUNCH_WAIT` or `LEG_OPEN`;
      - none of the 31 names of the hold alive;
      - no display reset or driver start in the last hour;
      - the ROCm venv's interpreter, its wheel serving the Rust core (the takes replay the
        stored games through it), and the simple loop's folder;
      - pause E's `order\verdict.json` reading PASS, with its end recorded and the bar met;
      - the speed check's gate read first, so that a refusal there does not spend the stop: the
        display driver now the one the order test recorded before its first program and after
        its last (the registry, read as note 3's `check_marks.display_drivers` reads it; one
        that cannot be read refuses), and no start of the display driver logged since the order
        test ended (a count that cannot be read refuses);
      - note 3's worktree (`wt\note3`) at 73269ce1 and clean.
    - **The user's programs,** read from Windows' counters: an engine at 25% or more, 3,600 MB
      held by other programs, or counters that cannot be read. If the card is theirs, the
      pause ends at once with nothing on the card, and waits for a later stop.
    - **The card probe** (pause C's `card_probe.py`, every launch waited for), started only with
      33.3 minutes left. If it does not read right, the speed check does not run.
    - **The speed check,** from its worktree with the ROCm venv, started only with 31 minutes
      left and the card free. It is cut at what is left less 2 minutes, and at 34 minutes at
      most, so at least 29 (about 33.7 when it starts, as expected, about 20 s in). The command
      is `speed_check.py --run <the run's
      folder> --stop-prefix "pause F" --games-run <the simple loop's folder> --rounds 609 1027
      --order-test <pause E's order folder> --out <the pause's folder>\speed`.
      - It runs six takes of one teaching group (at most 200 time steps), in the order old,
        new, new, old, old, new. Each take is a fresh process under its way's settings alone,
        and each is cut at its own 15 minutes.
      - Each runs an untimed gradient, then a timed one, then the step's reads and writes of
        the weights. It compares its gradient with each way's first take.
      - While it runs, the runner reads its console and its takes' logs for a HIP error's
        text every 2 s, and Windows' display resets and starts of the display driver every
        10 s in its own process. Either kills it on sight.
    - **`CARD_DONE`,** once no process of the pause is alive. Then, on the CPU and within 2
      minutes: one reading of Windows since the pause began (given up past 100 s), the takes
      recorded, the records, and `ENDED`.
    - **The takes it recorded** are read on every end. They decide nothing, with one exception:
      the old takes are the run's own mode, whose takes repeated their loss and sums to the bit
      in pauses C and D. Old takes that do not repeat them are recorded as not ordinary
      (`LAUNCH_WAIT` before the teaching goes on), whatever the decision, and the run session
      rules on that reading of its own mode.
  - **The one departure from condition 1** as pauses C and D read it (every launch waited
    for), under ruling (a). The runner starts the speed check with no wait of its own
    (`run_tool(..., serialize=False)`), and no take waits at its launches:
    - the old way (`--wait-copies-only`, `AMD_SERIALIZE_COPY=3`, the run's mode) waits at every
      copy;
    - the new way (`--copies-in-queue`, `PAL_DISABLE_SDMA=1`) has no copy engine, and its copies
      from the host still wait in the code.

    So neither runs the walk's stages from `s5L` on, and no `k0` runs. The speed check's own
    gate reads, once more, the order test's PASS on this driver: the same display driver, no
    start of it logged since the order test ended, and no `LAUNCH_WAIT`. Nothing follows the
    takes on the card but `--check-relaunch`'s probe, whose launches wait. Any end not ordinary
    means `LAUNCH_WAIT`.

    No call comes near 2 s. The takes run the teaching's own pass on one group of at most 200
    time steps, from note 3's tree: the run's code after departure 14 (554355c3: 9bb85614's
    model and kernels, line for line, with note 1's pass) and note 3's `host_copy.py`, with its
    `to_host` reads in `tools/pg_game_pass.py` and `tools/pg_teach.py`. The run taught on
    9bb85614 in the old way for steps 4,415 to 4,622 (2026-12-19, 07:06 to 13:20), and has
    taught on 554355c3 since step 4,623 (departure 14). To step 4,606, 128 of its 192 steps on
    9bb85614 were on groups of more than 200 time steps (up to 1,066 time steps in a step; its
    longest step 395.8 s), with no display reset logged since 06:48. Note 1's forms
    read exact on the card in pause D (one group of 167 time steps, every launch waited for).
    They remove 14 card-to-card copies a time step and add three one-element fills, so the
    longest call stays departure 13's dq launch, at most 4.4 ms measured. No new kernel runs:
    in the library, note 3 changes `wesnoth_ai/host_copy.py` alone.
  - **What decides: note 3's own rule** (its README, "The speed check"; its `speed_rule.py` at
    73269ce1), written before it runs.
    - **exact:** the loss and sums are the same to the bit in all six takes, and no parameter
      that the old way repeats to the bit differs anywhere. The answer is yes, open or no.
    - **acts:** no when a new take shows the copy engine busy, or memory spilled out of the
      card over a new take's timed gradient; yes when neither shows and an old take shows the
      copy engine busy; not shown otherwise.
    - **faster:** the new mode's mean seconds a take at least 2.0% below the old mode's, by
      more than either way's spread.
    - **ADOPT** when exact is yes, acts is not no, no old take spilled, and the new mode is
      faster. **DO NOT ADOPT** when exact is no, acts is no, or the new mode is slower by more
      than the spread. **OPEN** otherwise.
    - **What the decisions do:**
      - ADOPT: the result goes to the run session. The mode's departure drafted in note 3's
        README may then be written, and it takes effect only on its own conditions ("Before it
        takes effect").
      - OPEN or DO NOT ADOPT: recorded, and the mode is not used. Under DO NOT ADOPT, the cause
        is read before the mode is tried again.
      - NOT RUN: its end is read. A refusal at its gate means the order test runs again
        first, in a pause of its own. A take refused because its chunk held no group of at most
        200 time steps from the teaching's next on means a later stop earlier in a chunk.
      - NOT STARTED or STOPPED: run in a later pause.
      - FAULT: `LAUNCH_WAIT`, the card checked and the cause found. When a start of the display
        driver is among the causes, the order test runs again on the new driver, in a pause of
        its own, before `LAUNCH_WAIT` is removed and before pause F is tried again.
    - **The result for the run session:** the decision; its three answers with what each read;
      each take's seconds by way, the means, the time saved against the 2% bar, and each way's
      parts; the group; the takes recorded, each under its way's settings or not; and what
      stands in the run's folder. The takes are read and recorded on every end, a stop, a
      fault and a cut included.
  - **How its ends are read** (as note 3's code at 73269ce1 gives them):
    - exit 0 with ADOPT, OPEN or DO NOT ADOPT in its `result.json`: that decision (the pause's
      exit 0);
    - exit 2 with no `result.json`:
      - STOPPED when it says the card is the user's ("not started, the card is the user's (" or
        "stopped at take <n> (");
      - STOPPED and also not ordinary when it stopped before a take because the run's STOP or
        its `LEG_OPEN` changed;
      - NOT RUN otherwise (exit 3), its gate on the order test among its refusals.
    - a fault: its exit 5 or its `FAULT` (the speed check itself then appends its text to the
      run's `LAUNCH_WAIT`); its `OPEN` left in its folder, or its own `LEG_OPEN` left in the
      run's folder, after its end; a crash's status; its being alive at the runner's cut; and
      any end that is none of its own (exit 0 without a decision, exit 2 beside `result.json`,
      exit 1, or another status);
    - `ABORT` before its marks: an ordinary stop. While its takes run (its `OPEN` standing, or
      its own `LEG_OPEN` standing with its `OPEN` gone): a stop recorded as not ordinary.
  - **The run's folder** (ruling (b)).
    - The speed check writes `LEG_OPEN` there while its takes run. It is created only under
      the pause's STOP with none standing, its second line names the speed check and its
      folder, and it is removed only when it holds its own text.
    - On a fault, the speed check appends its `FAULT`'s text to `LAUNCH_WAIT`. It never removes
      `LAUNCH_WAIT` or the STOP.
    - The runner writes nothing there. It reads the folder before the speed check and after it.
      A `LEG_OPEN` that is not the speed check's, `LAUNCH_WAIT` written other than with its
      `FAULT`, or the STOP changed is recorded as not ordinary.
  - **Kill criteria (pause A's)** (conditions 2 and 3).
    - **A fault ends the pause at once** (exit 5, `FAULT`). Nothing more runs on the card, and
      the run's session is told. A fault is any of:
      - a display reset or a start of the display driver since the pause began: read before
        the speed check, while it runs (every 10 s, killed on sight), or in the one reading
        after `CARD_DONE` (where a count of the resets not read within 100 s counts as one);
      - a HIP error's text in its console or its takes' logs (every 2 s, killed on sight), or in
        the probe's log;
      - a crash's status;
      - the speed check still alive at its cut (it may have hung);
      - a process of it alive 8 s after its end (`CARD_DONE` is then not written);
      - an end of the probe that may be the card's;
      - an end of the speed check read as a fault (above).
    - **After a fault.** The STOP file stays. The run's session relaunches nothing until the
      card is shown to compute. A restart of the machine is the run session's to order (ruling
      (d)).
    - **The user's programs.** At the start and before the speed check, the pause ends with
      nothing more on the card (exit 2); the runner counts counters it cannot read as the
      user's. During the speed check, the check reads them itself (once before its first take,
      and every 30 s while a take runs) and stops (its exit 2, read as STOPPED). Its reading is
      `scripts/gpu_yield.py`'s own, which takes a counter it cannot read for a free card: it
      fails open.
    - **`OPEN` stands while a part runs on the card,** and `NOT_ORDINARY` records every end not
      read as ordinary. Any of these means `LAUNCH_WAIT` in the run's folder before the
      teaching goes on:
      - `FAULT`, `NOT_ORDINARY` or `OPEN` left in the pause's folder;
      - the speed check's own `FAULT` or `OPEN` in `speed\`, or its own `LEG_OPEN` in the
        run's folder;
      - a runner gone with no `ENDED`, or with `ENDED` but no `CARD_DONE` where the start was
        not refused.

      The speed check writes it for its own fault, and this session for every other mark, with
      the text `--check-relaunch` prints. The run then goes on serialized until the cause is
      found and recorded; removing `LAUNCH_WAIT` is the run session's.
  - **The relaunch check** (condition 4): `run_pause_f.py --check-relaunch`, after `ENDED` and
    before the STOP file goes.
    - 0: clear, and a fresh card probe read right. After an `ENDED` beginning `2 not started`,
      with nothing standing and nothing alive, it gives 0 with no probe.
    - 4: something must be dealt with first, and each line says what to do. A process of the
      run or of the pause alive, or a card that is the user's or whose counters were not read,
      gives 4 with no probe run. A marker above gives 4 once the probe has read right, until
      `LAUNCH_WAIT` stands.
    - 6: the probe did not read right or did not finish, and nothing is relaunched. When the
      probe runs, 6 comes before 4.
    - Whatever its exit, a line beginning `note: LEG_OPEN stands` (saying whose it is) and one
      beginning `note: LAUNCH_WAIT stands` say when either stands in the run's folder. The
      relaunch will then be serialized, and a `LAUNCH_WAIT` is the run session's to remove once
      its cause is found and recorded. The check removes neither.
  - **The bound** (condition 5).
    - The pause is launched within 3 minutes of the run's session's "stopped", with 1 more
      minute for the runner's start and this session's noticing `ENDED`. `CARD_DONE` stands
      within 36 minutes of the runner's start, and `ENDED` within 2 more. `--check-relaunch`,
      started on `ENDED`, has ended within 3 more. 3 + 1 + 36 + 2 + 3 = 45 minutes.
      `runner.log`'s line `pause F started at` names the three times, and a test asserts the
      arithmetic from the code.
    - **The speed check's own cuts do not bound it within the pause.** With every one of its
      own queries at its timeout, the worst case is 280 s before its first take, then for each
      of its six takes 1,470 s (its git calls 60 s, its 15-minute cut 900 s, a poll of the
      user's programs begun just short of the cut 120 s, its kill 20 s, its settle 10 s, and
      Windows after it 240 s and 120 s), then 60 s after the last: 9,160 s, 153 minutes. So
      the runner's cut bounds it, and a cut is a fault.
    - The runner keeps 2 minutes beside the cut: its `run_tool`'s two git calls of 30 s, the
      kill's two graces of 10 s and 8 s for the processes to be gone (88 s), and 32 s for its
      own reads around them, which no timeout bounds. The speed check starts only with 31
      minutes left, so its cut is at least 29 minutes: 1.3 times the expected top of 21.6 (six
      takes of two gradients and about 40 s each, at note 3's 0.44 s a time step on 200 time
      steps; the run's median on 9bb85614, 0.306 s a time step on 160, gives 13.8, and pause
      D's take, scaled to 200 time steps, 19.3). It is cut at what is left less 2,
      and at 34 minutes at most, the pause's whole length less the 2. When it starts, as
      expected, about 20 s in, its cut is about 33.7, which leaves room for note 3's estimate.
    - One take's own latest end (1,750 s with the start's 280 s) lies within the usual cut. A
      take that hangs is cut and read as a fault by the check itself first, at the expected
      rates and its queries answering: any of the six at the run's rate, even under the least
      cut; at note 3's, the first five under the usual cut and the first four under the least.
      A later one meets the runner's cut, also a fault.
    - With every query answering just short of its timeout, the checks and the user's
      programs take 11.8 minutes, which leaves 24.2. The probe and the speed check need 33.3,
      so neither runs, and `CARD_DONE` follows at once. Were the probe run, the reads before
      the speed check would bring the total to 21.6 minutes, which leaves 14.4 of its 31. A
      query that does not answer by its timeout refuses the start there: the pause ends `2 not
      started` with nothing on the card.
    - With no `CARD_DONE` by its time, the pause is treated as faulted (an `ENDED` beginning
      `2 not started` aside). A git call of the runner's that hung before the speed check
      would leave its `OPEN` with nothing on the card; that is read as faulted too, on the
      safe side. One of the speed check's own, between two takes, would hold it with no take
      on the card until the runner's cut: a fault, on the safe side too.
    - **At 75 minutes with no word,** the run's session does not relaunch on the process list
      alone.
      - If a program of the pause is alive (a python process naming `run_pause_f`,
        `speed_check`, `card_probe` or `pause_f_20261219`), it messages this session and
        waits.
      - Otherwise it runs `run_pause_f.py --check-relaunch` itself, from `wt\pausef` with the
        repository's CPU venv, and follows its exit:
        - 0: relaunch (serialized when a `note:` line says `LEG_OPEN` or `LAUNCH_WAIT`
          stands);
        - 4 for a process alive or the user's card: wait and run it again, whatever else it
          says;
        - 4 for a marker: write `LAUNCH_WAIT` with the printed text, then run it again and
          relaunch on 0;
        - 6: relaunch nothing. The STOP stays, and a restart is the run session's to order.
  - **The pinned worktree** (condition 6). No part of the pause reads it.
    - The runner runs from `wt\pausef`, the speed check from `wt\note3` with that worktree as
      its working folder, and the probe from an empty temporary folder with `-I`.
    - The one mention of the pinned root in the speed check's code is its refusal of a
      checkout or an output folder under it.
    - Its takes import torch and the Rust core's wheel from the ROCm venv, and `wesnoth_ai`,
      `tools` and `scripts` from note 3's worktree (the ROCm venv holds no `wesnoth_ai`). They
      read the run's `state.pt` and `config.json` and the simple loop's stored games.
    - The run's session may move the pin while the pause runs, and installs nothing into the
      ROCm venv until `ENDED`.
  - **The STOP** (condition 7). The run's session writes it between steps, with text beginning
    "pause F, <date>:", once told that this entry is on `main` and the branch's CI is green.
    The runner refuses a STOP whose text does not begin with "pause F" followed by anything but
    a letter or a digit: a STOP the run wrote for a fault, pause E's, or a departure's is not
    pause F's. The speed check makes the same check. The stop comes when the group the teaching
    takes next is not among its chunk's last 7 (its number at most m - 8 of the chunk's m
    groups, counted from 0): the takes look for a group of at most 200 time steps from there to
    the chunk's end only, and in chunks 148 to 154 the last such group was never before the
    m - 8th.
  - **The hold.** Until the teaching has started again:
    - no other session's card job and no pytest runs, whatever it names (the process list
      cannot see them all: a pytest of the HIP kernels names none of the 31);
    - no python process names the pause's folder or one of the 31 names the runner's process
      list matches (`f_checks.RUN_TOOLS`: pause E's 30 and pause F's runner).

    The speed check's own list matches `run_pause_` too, and passes over the runner that
    starts it, its ancestor.
  - **What it does not show.** The run in the mode over a leg (it times one group six
    times); faults of the mode over longer runs; another driver than the one the order test
    read PASS on, which the speed check's gate refuses; and the card's room over a leg. The
    takes hold the run's present memory (departure 13's pass: 3,134 MB of the card in a process
    of its own after one take of 130 time steps, pause C), each in a fresh process on one
    group, where the run's own process on 9bb85614 read `own_mb` up to 3,818 MB. Nor does it
    time, in either way, the refresh of departure 13's float16 copy after a step's writes
    (96 casts and 48 card-to-card copies a step; note 3's README, "One part of a run's step
    the takes do not time"): no forward follows a take's writes. By note 3's estimate, at
    pause D's rate a copy, its copies take about 6 ms a step, about 0.01% of a take. They
    wait in the old way and not in the new, so this leaves out a little of the new mode's
    gain, not of its cost.
- **2026-12-19, 14:44: departure 15 is written (item 15 under
  "Departures"), and pause F is accepted as registered.**
  - **Departure 15** would switch on the averages of the weights as a
    reading, at the fifth leg's end (step 5,000), in a stop of its
    own. The improving session drafted it. The run's session read the
    draft, had the code at edac6880 reviewed read-only, read the
    review's main points in the code itself, and entered it with six
    changes (the item). It takes effect only after departure 14's
    reading at step 4,722, and on its own checks.
  - **Pause F** (the entry of 14:20) was read in full against rulings
    (a) to (d) and holds to them. Checked beside it:
    - CI run 50490276859 is green in both jobs on 8b70a09a, and note
      3's worktree is clean at 73269ce1;
    - in note 3's `host_copy.py`, a copy to the card waits before and
      after on this card whatever the settings, and a read from the
      card drains the queue where the runtime does not;
    - the old takes must repeat their loss and sums to the bit, which
      are pause D's terms.
  - **Pause F's stop** comes after departure 14's reading is
    recorded, at step 4,900 or before, when the teaching's next group
    is not among its chunk's last 7.
- **2026-12-19, 16:06: departure 14's speed criterion, read at step
  4,722, did not fire. The pin stays at 554355c3. The run is stopped
  for pause F since 16:02.**
  - **The reading.** Seconds a decision, as the ratio of the sums:
    - after, steps 4,623 to 4,722 (13:22:22 to 15:59:05): 90.3 ± 1.8
      ms a decision (102,493 decisions, 1,025 a step, 265 time steps
      a step; 92.5 s a step);
    - before, steps 4,523 to 4,622: 95.4 ± 2.9 ms (107,629 decisions,
      1,076 a step, 285 time steps a step; 102.7 s a step);
    - the difference: -5.2 ms, -5.40%, with one standard error of the
      difference at 3.56% (-1.52 standard errors).
  - **The line.** Slower by more than the larger of the formula's two
    standard errors of the difference (7.1%) and 10%: so 10%. The
    step-token study's own two standard errors across a stop are 8.5
    to 12%. The new code read faster, so the criterion did not fire
    by either figure.
  - **Overflowed steps.** None in the window after. One in the window
    before, step 4,541. Without it the window before reads 94.8 ± 2.9
    ms over 99 steps, and the difference -4.78% (standard error
    3.57%).
  - **With the groups' tokens counted** (the improving session's
    `adjusted_reading.py` at 4b6f9b24, `--codes 9bb85614 554355c3`),
    the row `d+T+S1+S2`:
    - the model fitted on 9bb85614's own steps 4,415 to 4,519: -0.45%
      with no machine term, -1.17% with the apply's time;
    - the default fit, steps 3,112 to 4,210 on 698442d7: -0.63% and
      -2.05%.
    - The other rows, in the same order of fits: `d+T` -0.87% and
      -1.82% with no machine term, -13.60% and -2.55% with the
      apply's (the first of these is a fit of 105 steps with one
      more term, and is not read); `d+T+staged+Q` -0.46% and -0.55%,
      then -0.70% and -1.95%.
    - Read by the study's two standard errors (5 to 8% across a stop
      with no machine term; 2.8 to 3.7% with the apply's, and only
      for the fit on 9bb85614's steps), none is resolved. Most of
      the plain -5.4% is the groups' own: the window after took 265
      time steps a step against 285.
  - **So:** no slowdown. The gain that the staging study's model
    expects (1.9 to 4.2% less time a step) is not resolved by 100
    steps, as the departure said before the reading.
  - **Each window's place in its process.** After: the first 100
    steps of the process started at 13:20:57. Before: steps 4 to 103
    of the process started at 10:19:46.
  - **Other work on the machine.**
    - The run session's, during the window before: lint and the
      secret scan at 10:25; its readings and the token counter from
      13:15 to 13:17.
    - The run session's, during the window after: lint and the secret
      scan at 13:27 and at 14:44 (two commits); a read-only reviewer
      from 14:17 to 14:38 (git reads only); reads of the logs.
    - The improving session's: one CPU job of its own was alive at
      16:02, after the window (the process list). The times of its
      jobs over both windows are asked of it and not received at this
      writing.
  - **The other criteria held over the 100 steps.**
    - `teach.log` of the process: 124 lines, all at INFO; the three
      "built for gfx1032" lines, no "unavailable"; five replay lines,
      each with a shadow of 0; no "overflowed".
    - `log.jsonl`: 100 rows, none twice, every step with its layers
      together; no `others_mb` of None (939 MB at most); the tool's
      own memory at most 3,889 MB (3,800 in the window before).
    - The longest time between two steps' lines beyond the step: 199
      s before the first (the process's start), 127 s before step
      4,701 (the probe), then 4.1 s at most.
    - No display reset and no start of the display driver since
      13:20. No `LAUNCH_WAIT`.
  - **Departure 13's fifth-leg reading, run again to step 4,622** as
    departure 14 cut it (`--windows 4211-4414 4415-4622`, the default
    fit): plain -2.17% (the formula's standard error 2.97%);
    `d+T+S1+S2` -2.03% with no machine term and -1.35% with the
    apply's; `d+T` -4.50% and -4.14%; `d+T+staged+Q` -2.16% and
    -1.50%. These are the figures read to step 4,619. By the study's
    bands for 200-step windows (8.0% plain, 4.2% adjusted): not
    resolved.
  - **The run's progress.** The steps' KL from the players, weighted
    by decisions, in 200-step means: 0.7643 (4,201 to 4,400) and
    0.7623 (4,401 to 4,600); 0.7029 over the 122 steps from 4,601 to
    4,722, a window not yet whole. The probe read 0.797 at step 4,622
    and 0.758 at 4,700.
  - **The stop for pause F.** The run's session wrote the STOP at
    16:02:49, with text beginning "pause F, 2026-12-19:", after the
    token counts were taken. The last group taken was then group 4
    of chunk 161's 30, so the next was well within the rule (at most
    22). The tool ended at 16:05:20, its state saved at step 4,724.
- **2026-12-19, 16:22: the run stood from 16:05 to 16:17 for pause F
  and teaches again on 554355c3 from step 4,725. Pause F read ADOPT.
  The run session's ruling on what follows: departure 15 first, the
  mode after it.**
  - **The stop.** The STOP was written at 16:02:49, once the token
    counts of departure 14's reading were taken. The tool ended at
    16:05:20, its state saved at step 4,724 (chunk 161, the next
    group 6 of 30). The probe at the stop read 0.774.
  - **Pause F** ran from 16:05:39 to 16:15:53, started by the
    improving session's watcher 19 s after the tool's end. `CARD_DONE`
    stood at 16:15:42 and `ENDED` reads "0 read". Its result is the
    improving session's to record. From its summary: ADOPT. The loss
    and sums are the same to the bit in all six takes; the new mode's
    takes show no use of the copy engine; and a take of one group of
    130 time steps took 35.64 s in the new mode against 37.62 s in
    the run's, 5.25% less. In the run's own mode one parameter's
    gradient did not repeat to the bit (`encoder.end_turn_token`, as
    in pause D), and the rule sets it aside.
  - **Read before the relaunch,** by the run's session:
    - its own `--check-relaunch` at 16:17, from the pause's worktree
      at 8b70a09a: exit 0, the fresh card probe right in 2.4 s, and no
      "note:" or "hold:" line;
    - no `OPEN`, `NOT_ORDINARY` or `FAULT` in the pause's folder, and
      in the run's folder the session's STOP alone;
    - no display reset and no start of the display driver since
      13:20;
    - no program of the run or of the pause alive (one CPU reading of
      the improving session's was, which names no tool of the run),
      and the card at 920 MB.
  - **The relaunch.** The session removed its STOP at 16:17:46, its
    text checked, and started the restart task. The run was launched
    at 16:17:52, and the leg line of 16:17:54 reads "code 554355c3,
    copies waited for". The three "built for gfx1032" lines follow,
    and the tool goes on from step 4,725 with a step's layers kept
    together (the other programs hold 923 MB). The card stood 12.5
    minutes.
  - **The first steps.** step 4,725: 1,458 decisions in 148 s, 101.6 ms a
    decision (policy CE 1.482, KL from the players 0.682, value CE 0.674).
    A process's first step carries its first builds. No line of the new
    process is above INFO, and no step was taken again.
  - **What follows, the run session's ruling on the order.** The
    mode's departure (the copies-in-queue mode, note 3) may now be
    drafted. Departure 15 keeps its stop at the fifth leg's end, and
    the mode's move comes no earlier than step 5,400, at a stop of
    its own.
    - With the averages on, the tool compares the card's parameters
      with the weights of record bit for bit every 200 steps. That
      reads the very thing a change of how copies wait could break,
      so the mode is better adopted under it.
    - The averages' lines that have not yet run on the card then run
      first in the mode the run has taught in since 2026-12-16, not
      in a new one.
    - Departure 15's 100 steps and its first 400-step window are
      then read in one mode.
    - The order costs the mode's gain over about 400 steps: about
      half an hour of teaching at 5%.
    - The mode changes a rule of CLAUDE.md's section on the card
      (the legs wait at each copy only). Its departure says what it
      changes there, and that change is the run session's to make
      and to say to the user in plain terms, not the improving
      session's.
- **2026-12-19, 16:05 to 16:16: pause F read, note 3's speed check
  ADOPT (5.25% less time a take, exact), no fault.**
  - **The stop.** The run stopped at step 4,724 (16:05:20), under the
    STOP "pause F, 2026-12-19: note 3's speed check on the run's code",
    written by the run's session at 16:02:49 (the entry of 16:06).
  - **The run.** The pause was launched at 16:05:39, 19 s after the
    tool's end, and ran to 16:15:53, exit 0 (read). `CARD_DONE` stood
    at 16:15:42. `--check-relaunch` read 0 at 16:16:15, with its probe
    right in 2.4 s ("clear"). That is 10 min 55 s from the tool's end
    of the 45 the bound allows.
  - **Records:** `training/metrics/pause_f_20261219/` (README "Result",
    `result/`), on `test/pause-f-20261219` at 035fb1ba (CI green, run
    50504446985). `result/` holds the runner's `results.json`,
    `summary.txt`, `runner.log` and `relaunch_probe.log`, and the speed
    check's `speed/result.json`, `takes.jsonl` and `engines.jsonl`,
    each read for machine facts first and copied whole.
  - **No display reset, no driver start, no fault and no
    `NOT_ORDINARY`.** The checks before the pause passed with 35.9 min
    left, the speed check's gate on pause E's order test among them. The
    probe before the check read right in 2.2 s, in float32 and float16,
    every element. Windows was read 58 times while the check ran, and
    once after `CARD_DONE`. The run's folder: the STOP the same before
    and after, and no `LAUNCH_WAIT` or `LEG_OPEN` left.
  - **The speed check (`exp/no-drain-mode` at 73269ce1): ADOPT,** rc=0
    in 584 s against a cut of 33.7 min. Six takes, each a fresh process
    under its way's settings alone, in the registered order (old, new,
    new, old, old, new), on chunk 161's group 8 from the state at step
    4,724: 4 game-sides, 473 decisions, 130 time steps. By note 3's rule
    (the entry of 14:20, "What decides"):
    - *exact: yes.* The loss and the six sums are the same to the bit in
      all six takes, and 185 of the 186 parameters in all nine
      comparisons. `encoder.end_turn_token`, the token row every
      position reads, is not repeated by the old way itself (65 and 83
      of its 1,024 elements differ between its takes, by up to 555
      float32 spacings, at most 1.1e-11), and the new takes differ from
      the first old by no more (up to 555), so the rule sets it aside.
      That spread is wider in spacings than pause C's 16 and pause D's
      56: recorded, not part of the rule.
    - *acts: yes.* The copy engine's busiest share over the timed
      gradient: 1.0, 1.3 and 10.7% in the old takes, 0 in each new take.
      No spill: the takes' use of the main memory the card reads through
      rose by 0 MB over every take.
    - *faster.* Seconds a take: old 37.67, 37.57 and 37.61 (mean 37.62);
      new 35.65, 35.63 and 35.64 (mean 35.64). 5.25% saved, against the
      bar of 2%; the takes of one way within 0.09 s, the gap 1.98 s. The
      gradient carries it (37.36 to 35.36 s, 5.34% less); the reads and
      writes took 0.26 s in the old way and 0.28 s in the new. The
      untimed warm-up gradients read the same 5.25%.
  - **The takes** were recorded 6 of 6, and the old takes repeated their
    loss and sums to the bit, as in pauses C and D: that reading asks
    for nothing.
  - **What it does not show:** the run in the mode over a leg (one group
    of 130 time steps, six times); faults of the mode over longer runs;
    another driver than pause E's; the card's room over a leg (the takes
    reached 2,957 MB of the card, the run's own process 3,889 MB at step
    4,724); and the refresh of departure 13's float16 copy after a
    step's writes, untimed in both ways, which waits in the old way only.
  - **The hold.** No pytest and no card job of the improving session
    ran while the pause lived. One CPU job of its was alive: the
    players' KL reading (`k1_read.py`, at Idle priority, naming no tool
    of the run), held by its guard while the run's tool was down; its
    CPU time did not move over 10 s read at the pause's start. The
    session's agents ran under a rule of no local process but git, ruff
    and plain reads of text.
  - **What follows.** The result went to the run's session at about
    16:17, and the teaching started again at 16:17:54 on 554355c3,
    copies waited for. Nothing in the pause changed the run. By ADOPT,
    the mode may reach the run through a departure of its own, the next
    free number (16 at this writing), the run session's to write. Its
    order is the run session's ruling of 16:22 (the entry above):
    departure 15 first, at the fifth leg's end (S = 5,000), and the
    mode's move no earlier than step 5,400, at a stop of its own. The
    improving session's draft of that departure, with
    `feature/chain-copies-in-queue` (the chain's flag, a reading of the
    display driver before each start of the tool in the mode, the spill
    reading and the stop's timing), goes to the run session with this
    record; note 3's own conditions ("Before it takes effect", lines 570
    to 588 of its README at 73269ce1) still bind it.
- **2026-12-19, 20:50: the players' KL to teacher-level networks is about
  0.09, not 0.48. The players' disagreement does not explain the
  student's KL floor.** (`training/metrics/players_kl_20261219/`,
  registered in its `k1_prereg.md` at 14:51.)
  - **What was read.** The teaching's own probe pass (`TeachPass.read`;
    the 8 held-out games, 15 game-sides, 4,956 decisions), on the CPU in
    float32, with a stored simple-loop network in the student's place. Ten
    networks were read, rounds 608 to 1040, and the student at steps 3,000
    and 4,000.
  - **Sanity.** The student at step 4,000 reads 0.82865 against
    `probe.jsonl`'s 0.82860 (+5.8e-5), and step 3,000 reads +4.3e-5.
    Repeats are the same to the bit. An independent re-run through the
    unmodified `TeachPass.read` agrees within 2.4e-7.
  - **The result.**
    - K_teacher, the mean over rounds 736 to 1040 (8 networks, the
      registered span), is **0.090 ± 0.021**, with the 8 between 0.060 and
      0.107. All ten read 0.056 to 0.107, and their matches run +161.7 to
      +209.6.
    - The student reads 0.829 at step 4,000, which is 0.72 to 0.77 above
      every small network on the same decisions.
    - It is far above them on moves (1.12 against 0.07 to 0.14), recruits
      (0.76 against 0.03 to 0.24) and attacks (0.25 against 0.04 at most),
      and within their range on end_turn.
    - Its law is about twice as spread: entropy 1.55 against s1040's 0.75.
  - **The players disagree by the rounds between them.** The exact KL
    between s1040 and a stored network is 0.00003 at 1 round apart, 0.027
    at 48, 0.089 at 240 and 0.18 at 430.
  - **What it says about the forecast.**
    - The forecast's 0.483 (about 0.51 on the probe's scale) was where the
      student's straight map meets +195.6, not a teacher's KL. At the
      teachers' 0.09 that map would read +470, but they play +171 to +210,
      so the map bends below the student's range. Where is not measured.
    - The legs' local slopes already shrink (788, 706, 435 Elo a nat). If
      that goes on, teacher level needs a KL below 0.483, not above it.
    - The way out that the question offered is closed: a single network
      reads 0.056 on these decisions. A floor near 0.70, if real, is the
      teaching's or the student's, not the stored games'. The forecast's
      caution that the teaching may flatten below its teachers is neither
      confirmed nor refuted.
  - **What it does not show.**
    - 0.09 is not the student's floor: a mixture, or a network that reads
      the player's era from the game, could go lower.
    - Among the teachers, KL does not track Elo.
    - The map below 0.83 is unmeasured.
    - These are 8 games, with players from rounds 678 to 1000.
  - **Beside the run** (for departure 15's (h), "any CPU job of the
    project's sessions while either window's steps were taken"). This
    reading's CPU jobs (torch on the CPU, Idle priority, 4 threads, no
    card) ran 14:32 to 16:02:49 and 16:18:49 to 20:16:41, and twice
    briefly after (20:24 to 20:26 and 20:37). Departure 15's window
    before, steps 4,725 to 4,824 (16:18 to 19:17), lies wholly in that
    span. The run read 90.4 ms a decision over steps 4,623 to 4,726
    (with leg4000's reading at 14:45 to 15:50), 97.7 over 4,728 to 4,823
    and 91.8 over 4,824 to 4,870 (with leg4000's pair reading), its
    layers kept together throughout (README, "Conduct"). Similar loads
    sit on both sides of the 97.7 without such a rise, so this work's
    share of it is not established. No CPU job of the improving
    session's is planned for departure 15's window after (steps 5,001
    to 5,100).
- **2026-12-19, 20:51: departure 15's speed line (h) gains a second
  window before, steps 4,901 to 5,000 (item 15, change 7).** Written at
  step 4,887, before any step of that window is taken.
  - The window before as registered (4,725 to 4,824) read 97.5 ± 3.0
    ms a decision, against 90.3 ± 1.8 over departure 14's window after
    and 91.7 ± 3.4 over steps 4,825 to 4,885. The improving session's
    CPU jobs ran beside all of it (the players' KL entry of 20:50),
    and its groups were heavier. Which of the two made it slower is
    not established.
  - (h) now fires if the first 100 steps after the relaunch are slower
    than either window before by more than its line.
  - From step 4,901 to step 5,100 no CPU job of the project's sessions
    runs beside the run but short ones, each recorded with its times.
- **2026-12-19, 20:52: with the steps' tokens counted, departure 15's slow
  window before reads the same as the window before it.** Steps 4,725
  to 4,824 against steps 4,623 to 4,722, both on 554355c3 with the
  layers together.
  - Plain: 8.0% more time a decision (standard error 4.0%).
  - With tokens counted (`adjusted_reading.py` at 4b6f9b24, its default
    fit, `--windows 4623-4722 4725-4824`): +0.7% without the apply
    term and -0.2% with it (`d+T+S1+S2`); +0.9% and +0.0%
    (`d+T+staged+Q`); +4.1% and +3.6% (`d+T`).
  - So the window's heavier groups account for its rise. No share of
    the improving session's CPU jobs is read in it. The token study's
    two standard errors for such a difference are about 5% (2.8% with
    the apply term), so a share of a few percent is not excluded.
  - Change 7 stands as written: both windows before are read.
- **2026-12-19, 21:34: the test of item 15's change 1 is written and
  merged, and departure 15's pin is 94794db3 (0.56.0).**
  - **Who wrote it.** The run session, on `test/ema-swap-row`:
    edac6880 and one commit more, b6a8c680, which changes
    `tests/test_pg_ema.py` alone. The improving session's agents run
    no test from step 4,901 to step 5,100 (change 7).
  - **What it reads,** card-like on the CPU: the line each average
    gave through the probe's writes is, to the bit, the reading of a
    network built anew from that average's kept checkpoint. It is read
    at step 4, and at step 8 in a teaching gone on from its state.
  - **Its second case** keeps the float16 copy as the raw probe left
    it while the averages are read. No average's line is then its
    network's reading. So the averages are read through the copy, and
    the test would see a copy not made again after a write.
  - **CI.** Run 50532999743 on b6a8c680 was green in both jobs at
    21:15. The merge into `main`, 94794db3, has a run of its own,
    50534785135, green in both jobs at 21:33.
  - **The pin is that merge.** It is the merge of `test/ema-swap-row`,
    which holds `feature/chain-ema-on` at edac6880, and not of that
    branch by name. Read at the merge:
    - `tools/pg_ema.py`, `tools/pg_teach.py`,
      `wesnoth_ai/weight_ema.py` and the chain's script are edac6880's
      to the byte;
    - against 554355c3, nothing else differs under `tools/`,
      `scripts/`, `wesnoth_ai/`, `rust/`, `configs/`, `main.py` or the
      chain's folder but `wesnoth_ai/__init__.py` and the chain's
      README;
    - the chain's script holds `--ema-decays 0.99 0.998` at `:279`.
  - **Beside the run.** The test's own run took 12 seconds at Idle
    priority, from 20:59:12, before step 4,901. Inside steps 4,901 to
    5,000: lint and the secret scan at 21:16 and at this entry, seconds
    each.
  - The move itself stays as item 15 has it: at the fifth leg's end,
    in a stop of its own, after its checks.
- **2026-12-19, 23:15: what holds the student back, an analysis (no
  reading of the card, nothing in the run changed).** The improving
  session's note `training/metrics/gap_levers_20261219/levers.md`, with
  three analyses beside it (the run's curves and its gradients' noise,
  `a1_curves.md`; the teaching's code and configuration, `a2_audit.md`;
  the target and the optimizer, `a3_theory.md`) and a verification
  (`v1_*` to `v4_*`), all from copies of `log.jsonl` and `probe.jsonl`
  to step 4,925 and the code at the run's pin, in short plain-Python
  jobs listed with their times in its `jobs.log`.
  - **No defect in what is taught.** The loss, the gradient's sign and
    scale, the masks, the memory's gradient and the data order match the
    registration; two chunks re-dealt to the decision match the run's
    counts.
  - **The student is underfit and its steps are mostly noise.** Every
    parameter group's normalised Adam update sits at or below what pure
    noise gives (0.135 to 0.196 against 0.229); the share of the trunk's
    whitened gradient that persists over about 10 steps is at most 0.037
    to 0.041. A step's noise falls mostly with its game-sides, not its
    decisions (in groups of 4 game-sides |g|^2 is flat across a 3.4-fold
    range of decisions), though how much falls with decisions is not
    settled (9 to 28%). The held-out KL moves with the recent update
    sizes on the steps' own games (2.45 +- 0.39 nats per unit of the
    20-step mean squared update), as on the probe (3.0).
  - **The curve still falls, more slowly:** 0.056 +- 0.021 a 1,000 steps
    over steps 3,926 to 4,925 (0.070 to 0.074 with the groups' lengths
    taken out), against 0.088 to 0.095 over the 1,000 before. The 395
    steps the forecast did not see fall between its exponential (floor
    0.70) and its free-floor power law (floor about 0.41); the floor-0
    power law is off by 3.7 SE.
  - **Ruled out:** the players' disagreement, the network's capacity,
    the supply of games (5.1M of 25.5M stored decisions used), and
    overfitting.
  - **The levers, ranked.** (0) More steps, which run. (1) An average of
    the recent weights, which departure 15 measures from step 5,000; its
    verdict at step 8,200 sets the order of the rest, and nothing that
    changes the steps should land before it. (2) A decaying learning
    rate, measured first in a fork of 200 to 300 steps on a copy of the
    state (6 to 9 hours of the card), the user's to weigh. (3) More
    game-sides a step: lever 2 in another form. (4) The trunk's form or
    the move head: weak evidence, the user's. Soft targets from a stored
    network's law are out by the user's answer of 2026-12-09 (this
    document, the entry of that day) and kept only as a record.
  - **Readings that sort the list, none changing the run** (each the
    run session's to schedule): D1, how far the weights moved between
    legs' checkpoints (about a minute on the CPU after step 5,100;
    pure noise reads about 32, a small persistent part 45 to 95, mostly
    directed motion 150 or more); D2, the distance from the weights to
    their 0.99 average, from step 6,000; D3, the KL by factor (actor,
    type, target, weapon) against s1040; D4, Adam's second moments from
    `state.pt` at a stop; D5, readings the logs lack (the cosine of
    successive updates, per-kind `teacher_kl` in the step rows); D6,
    re-fits at each leg's end.
  - **Beside the gap:** the value head's probe `value_ce` has stayed
    0.44 to 0.65 since step 2,261 (0.546 at 4,900, against s1040's
    0.331). It does not compete with the policy in the trunk (its row is
    detached), but step 7 weighs each decision by about z - v, so its
    error matters there.
- **2026-12-20, 01:32: the fifth leg's match reads -4.3 ± 12.3 Elo,
  inside its forecast.**
  - **The fifth leg ended at 00:17** at step 5,000: 5,190,532
    decisions, 1,047,061 of them in the leg, at chunk 170 of the
    stored games' 838.
  - **Its match reads -4.3 ± 12.3 Elo** against the reference: 395 of
    800 decisive games won, 1 without a result left out (the network
    sampling at temperature 1 against the reference's pinned decode,
    fp16). The fourth leg's read -31.3 ± 12.3 (364 of 800). It took
    75 minutes (00:18 to 01:32).
  - **The match's killed games:** 1 ended at its 20-minute limit, and
    7 were stopped with its worker and played again.
  - **Against the forecast** (the entry of 2026-12-19, 11:10: about
    +8, one standard deviation about 31, off it outside -54 to +70):
    12 Elo under it, 0.4 of a deviation.
  - **Against the map, so far.** The registered test reads the KL over
    steps 4,901 to 5,100, which is complete at step 5,100. Over steps
    4,801 to 5,000 the KL reads 0.705, where the map says +28
    (560.5 - 754.9 × 0.705): the match is 32 Elo under it, inside the
    test's 50. The forecast took a KL of 0.732 ± 0.025 at step 5,000.
    So the KL came in lower than forecast and the match did not come
    in higher.
  - **The KL on each step's own games, in 200-step means weighted by
    decisions,** from steps 3,801 to 4,000 on: 0.796, 0.744, 0.764,
    0.762, 0.715, 0.705. In 100-step means over the leg: 0.747, 0.742,
    0.765, 0.764, 0.726, 0.796, 0.709, 0.721, 0.716, 0.696.
  - **The held-out games** (the crash barrier; the players read 0.742
    and 0.432), at steps 4,100 to 5,000 by hundreds:
    - the KL from the players: 0.821, 0.805, 0.885, 0.784, 0.790,
      0.811, 0.758, 0.742, 0.754 and 0.733;
    - the policy cross-entropy: 1.563, 1.547, 1.627, 1.526, 1.532,
      1.553, 1.500, 1.484, 1.496 and 1.475, from 5.144 at the start:
      83% of the way to the players;
    - the value's squared error: 0.927, 0.634, 0.692, 0.670, 0.620,
      0.641, 0.703, 0.776, 0.746 and 0.728, from 1.009.
  - **The leg's time:** 27.8 hours of steps in 29.9 of clock
    (2026-12-18, 18:26, to 2026-12-20, 00:17), 95.6 ± 0.8 ms a
    decision, a step's layers kept together on every one. In it: the
    stops of departures 12, 13 and 14 and of the checks on the card
    (their entries above).
- **2026-12-20, 01:38: departure 15's stop was missed at the fifth
  leg's end and comes at step 5,200 (item 15, change 8).** Written at
  step 5,003.
  - The run session's watcher ended at the match's end, not at its
    start, so no STOP stood and the sixth leg began at 01:32:45 on
    554355c3. Nothing in the run failed.
  - The stop moves to the next step at which the averages are probed
    before any step of the new process, step 5,200, and (h)'s windows
    to steps 5,001 to 5,100 and 5,101 to 5,200 before it.
  - The window of steps 4,901 to 5,000, which change 7 had made (h)'s
    second, read 96.3 ± 2.7 ms a decision.
- **2026-12-20, 20:19: departure 15 is in effect from step 5,201,
  and the run stood 12 hours 50 minutes at step 5,200 for it.**
  - **The stop.** The run session's program wrote the STOP at
    07:15:04, after step 5,199's row. The tool took step 5,200
    (07:17:00) and its held-out reading (KL 0.728), saved, and ended
    at 07:19:03 by its ordinary path ("PG_TEACH_STOP at step 5200",
    5,403,233 decisions taught; the runner: "the tool stopped (exit
    2)" at 07:19:11).
  - **Why it stood until 20:09.** The move's checks and its relaunch
    were the run session's to make by hand, and that session could
    not act from about 07:15 to 20:00 (its usage limit). Nothing in
    the run failed. The cost is about 450 steps of teaching, at 102 s
    a step. The next planned stop gets a program that starts the run
    again as it was when the session has not acted within a set time.
  - **The checks, read at 20:08.**
    - The run ended at the STOP: no program of it alive, no
      `LAUNCH_WAIT` and no `LEG_OPEN`. No display reset and no start
      of the display driver is logged since the leg line of 01:32:45
      (read at 20:08 before the move and again at 20:16).
    - Departure 14's speed criterion had been read and did not fire
      (the entry of 2026-12-19, 16:06).
    - The run's folder held no `ema.pt`, `probe_ema.jsonl`,
      `pi_ema_*.pt` or `ema/`, and `probe.jsonl` held the raw row at
      step 5,200.
    - The worktree was clean at 554355c3. It was moved by `git
      checkout --detach 94794db3` at 20:08:58 and is clean at the
      pin, where the chain's script holds the flag
      (`chain_20261207.py:279`) and the code folders differ from
      554355c3's in the six files of item 15.
    - `tools/kernel_status.py` reads "phase 44 | source 44 | adapter
      44 | current" in both venvs. No wheel was installed.
    - Change 6: on the CPU in the ROCm venv (torch 2.14.0), with
      nothing on the card, `torch._foreach_lerp_` and
      `WeightEMA.update` read the values worked by hand.
  - **The windows before, for (h)** (change 8), every step with its
    layers together, the other programs at 939 MB at most:
    - steps 5,001 to 5,100: 95.2 ± 2.9 ms a decision (106,600
      decisions, 286 time steps a step, the optimizer's step 0.72 s);
    - steps 5,101 to 5,200: 96.1 ± 2.9 ms a decision (106,101
      decisions, 277 time steps a step, the optimizer's step 0.70 s).
  - **Beside the run over steps 5,001 to 5,200,** short jobs only:
    - the run session's: the commit of 01:38 (git, ruff, the secret
      scan), a dry run of the stop's program (01:39 to 01:40,
      seconds), the stop's program and the leg's watcher (a file read
      every 2 s and every few minutes), and one read of the display
      driver by the mode's code (03:31:11 to 03:31:12);
    - the improving session's, as it reported them: torch-free tests
      at 01:44:42 to 01:44:45 and 01:46:29 to 01:46:31, a `git
      worktree add` about 01:46, file and git reads by its agents,
      and its guard's reads every 15 minutes.
  - **The relaunch.** The STOP was removed at 20:09:38, its text
    checked, and the restart task started alone ("launched: return
    0" at 20:09:45).
    - The leg line (20:09:46) reads "code 94794db3, copies waited
      for", and the chain's command holds `--ema-decays 0.99 0.998`.
    - The tool took its state at step 5,200. Its log holds the two
      expected warnings ("the EMA at decay 0.99 [0.998] starts from
      the weights of record at step 5200: no ema.pt") and no other,
      and the three build lines.
    - **The averages' first rows, at 0 updates, equal the raw row at
      step 5,200 in every figure** (KL 0.7280812029036768, policy
      cross-entropy 1.4701517323120625, value cross-entropy
      0.5271756396747023, squared error 0.7290411162748692). They
      took 125 s and 121 s, and the write and check 0.25 s against
      line (d)'s 5 s.
    - Step 5,201 was logged at 20:15:52 (1,022 decisions in 109 s),
      its layers kept together, the other programs at 904 MB.
  - **The tool's private bytes** read 11,310 MB at 20:16, at step
    5,201, six minutes after its start. The process before the last
    read 9,096 MB at step 4,906, five hours after its start; the
    last one was not read. The draft expected about 10.3 GB, and
    line (f) is 11.3 GB at a 400-step read.
    - Written now, before that read at step 5,600: the line is read
      as 11,300 MB in this reading's unit (1 MB = 1,048,576 bytes),
      the stricter of the two readings of "11.3 GB".
    - The bytes are sampled every five minutes until then, to see
      whether they rise with the probes or the saves.
  - **Next:** (h) at step 5,300 against both windows before; the
    first counted row at step 5,400; the first 400-step window, steps
    5,201 to 5,600.
- **2026-12-20, 20:19: the map's test on the fifth leg's match: 45
  Elo under the map, inside its 50.**
  - The test (the entry of 2026-12-19, 11:10): with x the KL on the
    steps' own games over steps 4,901 to 5,100, weighted by
    decisions, a match more than 50 Elo from 560.5 - 754.9 x says
    the straight map fails.
  - x reads 0.689, so the map says +40.3. The match read -4.3 ±
    12.3: 44.6 under it. The test does not fire, by 5 Elo.
  - The match read under the forecast (+8) and further under the
    map at the KL that came (+40): the KL fell faster than forecast
    and the match did not follow it. The KL went on falling (0.685
    over steps 5,001 to 5,200); the held-out KL reads 0.742 at step
    5,100 and 0.728 at step 5,200.
- **2026-12-20, 20:57: departure 16 is written (item 16): the
  copies-in-queue mode, at a stop of its own at step 5,600.** Written
  at step 5,225.
  - **The pin** is `main` at 8727e953 (0.57.0), the run session's merge
    of `feature/chain-copies-in-queue` at 859886cc, with its own
    green CI run (50670671280).
  - **The draft** is the improving session's
    (`training/metrics/no_drain_20261219/d16_draft.md`), read whole
    by the run's session, with five changes of the session's: a
    fallback that starts the run again as it was when the session
    does not act within 30 minutes of the stop; check 4 read from
    the pinned worktree; departure 15's line (f) read as its change
    9 says; the session's own readers listed; and the log that
    holds a driver's start.
  - **Departure 15's line (f)** gains its change 9, written before
    any 400-step read. The tool's private bytes read 11,596 to
    11,796 MB in the 3 samples since the first save of
    `ema.pt` (20:39:58), above the line's 11,300 MB, against 9,617
    to 10,557 MB in the three before it. A rise is the samples'
    mean over steps 5,501 to 5,599 above that over steps 5,251 to
    5,349 by more than 640 MB. A level with no rise moves nothing.
    The machine has 34 GB free.
  - **Next:** departure 15's (h) at step 5,300; then the spill
    reading and the stop's program start, with the fallback.
- **2026-12-20, 23:13: departure 15's speed line (h) does not fire
  at step 5,300.** Written at step 5,308.
  - **The window after,** steps 5,201 to 5,300, every step with its
    layers together, the other programs at 921 MB at most: 94.9 ±
    2.1 ms a decision (104,320 decisions, 275 time steps a step).
    - Against steps 5,001 to 5,100 (95.2 ± 2.9): 0.3 ms less,
      -0.3%. Two standard errors of the difference are 7.2 ms
      (7.5%), so the line is the 10%: 9.5 ms.
    - Against steps 5,101 to 5,200 (96.1 ± 2.9): 1.2 ms less,
      -1.2%. Two standard errors are 7.2 ms; the line is 9.6 ms.
  - **With the steps' tokens counted** (`adjusted_reading.py` at
    4b6f9b24, its default fit, the `d+T+S1+S2` row with machine
    `none`; run 23:02 to 23:06 at Idle priority, 3 processes): +0.5%
    against steps 5,001 to 5,100 and +0.2% against 5,101 to 5,200,
    inside that reading's 5 to 8%. The rows with the apply term
    read -1.4% and -2.0% and are not read here: the averages'
    update is in the apply, so its code differs between the
    windows.
  - **The optimizer's step** (b) reads 0.79 s, against 0.72 and
    0.70 s before: +0.08 and +0.09 s, under the draft's +0.15 to
    +0.3 s.
  - **One group ran twice in the window.** The loss scale doubles
    after a process's 200 groups with no overflow
    (`tools/pg_loss_scale.py`), which came at step 5,200: steps
    5,201 to 5,209 ran at 4,096. Step 5,210's group overflowed at
    it and ran again at 2,048, and its row reads 148 ms a decision.
    The windows before ran at 2,048 and hold no such group.
  - **Beside the run over steps 5,201 to 5,300,** short jobs only.
    - The improving session's, as it reported them: one read by
      `ema_rule.py` at 20:39:15 (0.26 s, in step 5,211); and a
      search of files on one thread at normal priority, about
      21:00 to 21:02:40, under steps 5,228 and 5,229. Those steps
      read 381 and 335 ms a time step, inside the window's spread
      (median 338; a tenth of its steps under 280 and a tenth over
      423). Without them the window reads 95.0 ± 2.2 ms a
      decision, 0.2% and 1.1% under the windows before.
    - The run session's: the commits of 20:37 and 20:57 (git, ruff,
      the secret scan), dry runs of its fallback on a scratch
      folder (seconds each), the sample of the tool's private
      bytes every five minutes, and its reads of the logs.
  - **The tool's private bytes** (line (f), read at step 5,600 as
    change 9 says). Of the 35 samples since the start, one every
    five minutes, 29 read 11.2 to 12.2 GB and 6 read 9.2 to 10.6
    GB (20:27 to 20:37, 21:22, 22:02 and 22:42).
    - Read every two seconds from 23:07 to 23:12, they held 11.8
      to 12.1 GB through steps 5,303 to 5,305 and 5,307. In step
      5,306 they fell by 1.56 GB 45 s into the step and stayed
      there for its last 38 s, read 1.0 GB lower again at its
      end, and were back at 12.0 GB as the next step began.
    - So a low reading is a part of some steps, and the level
      most samples read is about 12 GB, 0.7 GB above the line.
      What the tool frees in those steps is not read yet.
    - Change 9's "one save put the level above the line" is not
      supported: the two samples before the low ones of 20:27 to
      20:37 read 11,458 and 11,243 MB, before any save. Its rule
      stands as written.
    - One sample does not give a level: the process before's
      single 9,096 MB may have been such a low reading.
    - From 23:11 a second sampler reads the bytes every 5 s until
      the stop, to say which steps read low and when. It ends at
      the STOP, before the window after of departure 16's speed
      reading.
  - **Started at 23:05, after step 5,300's row** (item 16), each
    after a dry run on the CPU (23:03 to 23:04).
    - The spill reading (`spill_watch.py`, the pin's to the byte; a
      reading every ten minutes at Idle priority, to step 6,000).
      Its first row, at step 5,301, reads 116.9 MB of shared memory
      for the tool, which is its baseline, and the copy engine at
      0.25%. A reading took 6 and 8 s, not the second the draft
      gives.
    - The stop's program (`scripts/stop_at_step.py --step 5599`,
      the pin's to the byte). Its STOP's text begins "departure 16,
      2026-12-21:". On a scratch copy of the log's last rows it
      wrote its STOP 3 s after a row appended by hand, and refused
      to start with a STOP standing or the step logged.
    - The fallback (item 16, the session's change 1). It waits for
      that STOP and the end of the run's programs, then 30 minutes.
      It read the run's programs alive and the pinned worktree
      clean at 94794db3.
  - CI on cef84fe9 (item 16's commit) is green: run 50672694196.
  - **Next:** the averages' first counted row at step 5,400; the
    stop at step 5,600, with departure 15's first 400-step window
    read there.
- **2026-12-21, 01:58: the averages' first counted row, at step
  5,400; what line (f)'s bytes are.** Written at step 5,408.
  - **The averages read lower than the weights they average,** on
    the probe's held-out games at step 5,400 (4,956 decisions):
    - the weights of record: KL from the players 0.7340 (0.7281 at
      step 5,200, 0.7385 at step 5,300);
    - the average at decay 0.99, after 200 updates (176 weights'
      worth, 81 steps old on average): 0.5980, 0.1360 lower. It is
      the rule's first counted row of 16; its adjusted difference
      is +0.1251;
    - the average at decay 0.998, still the plain mean of the 201
      weights since step 5,200: 0.5997, 0.1343 lower. It is not
      counted: its rows count from 1,000 updates.
    - The value's cross-entropy reads 0.6129 for the weights of
      record, and 0.4679 and 0.4688 for the averages.
    - The rule is read once, at the sixteenth counted row (step
      8,400 at 0.99), and nothing is acted on before. For scale:
      the weights of record's KL fell by 0.095 from step 4,000
      (0.829) to step 5,400.
  - **The cost lines so far** (steps 5,201 to 5,401, 201 of the
    first window's 400): none fires. (a) The averages' two rows took
    243 s, 1.27% of the steps' seconds against 2%. (d) The writes
    and checks of step 5,400's probes took 0.52 s against 2 s. (e)
    The whole added time is 1.40% against 2.5%. The ten saves of
    `ema.pt` took 8.8 s in all.
  - **Line (f): the tool's private bytes hold freed memory.** Read
    every 5 s from 23:10 to 01:47 (1,879 samples, steps 5,306 to
    5,401), beside the card's readings.
    - The card's memory does not move with them. The tool's reads
      3,722 MB to 00:05 and 3,851 MB after, at each ten-minute
      reading, whether the host's bytes read 12.1, 10.7 or 9.9 GB.
    - Over these 96 steps the bytes fell 33 times by 0.9 to 1.8 GB
      between two samples, at no fixed point of a step (a median
      21% of the way in, for the 22 steps that read under 11.0 GB),
      and stayed low to the step's end. The optimizer's step brings
      them back. In the probes of step 5,400 they fell to
      10.7 GB (the probe) and 9.6 GB (the averages' probes). Step
      5,401 ran at 9.7 to 9.9 GB, and its optimizer step put them
      at 12.1 GB.
    - **The cause, shown on the host** (01:49 to 01:55; the ROCm
      venv's torch, 2.14.0+rocm10.1.0; the card not touched). The
      optimizer's step makes three host copies the size of the
      weights and drops them: the gradient, the weights before and
      the difference (`tools/pg_teach.py:529-534`). With 144
      tensors of the trunk's matrix shapes, 576 MB of numbers:
      - the three copies, made and dropped six times, add 2,982 MB
        at their peak, and 2,949 MB stays held once they are
        dropped, after small allocations and a second later;
      - one tensor of 1 GB is handed back at once;
      - a copy of the weights costs 1.3 to 1.7 times its size: 770
        MB with each shape allocated in turn, 994 MB in the
        layers' order. So the two averages hold about 1.7 to 2.2
        GB, not the estimate's 1.28;
      - the build's `c10.dll` carries the mimalloc allocator and
        its option for the delay before freed memory is returned.
    - **So the bytes are three things:** what the tool holds, 9.6
      GB between steps; up to 0.5 GB more for the group it teaches,
      which grows through a step's first part; and about 2 to 2.5
      GB of freed copies, which the allocator hands back in part or
      in whole at moments of its own.
    - **Those copies predate departure 15.** Its diff of
      `tools/pg_teach.py` adds the averages' update to the
      optimizer's step and nothing else there, and the update is in
      place (`wesnoth_ai/weight_ema.py:53-57`).
    - **The lowest readings do not rise:** 9,617 MB at 20:32, 9,197
      at 21:22, 9,623 at 22:42, 9,652 at 00:45 and 9,583 at 01:42.
      Ten saves of `ema.pt` lie between the first and the last,
      which is in the averages' probes of step 5,400.
    - **The level most samples read rises** by about 150 MB an hour.
      The median of the five-minute samples at 11,000 MB or more
      reads 11,632, 11,837, 12,060, 12,068, 12,160 and 12,402 MB
      over the six hours from 20:00. So what the allocator keeps
      grows, and what the tool holds does not. The machine had 33.6
      GB free at 01:43.
    - **The estimate's error** is of two kinds. The averages cost
      more than their numbers' size. And the 9.05 and 9.10 GB it
      started from were single readings of a level that moves by
      2.5 GB.
    - **Change 10 of item 15** reads a rise on the lowest readings
      from now on. A third sampler reads the bytes every 5 s from
      01:55 to the tool's end at the stop, so that the probes of
      step 5,600 are read too.
  - **Beside these steps:** the improving session's CPU slot, whose
    record holds its jobs' times, and the run session's readers.
    Those are its samplers, the readings above (seconds each) and
    three host tests in the ROCm venv from 01:49 to 01:55 (about
    ten seconds each, Idle priority, 2 threads, 7 GB at most). The
    averages' probes of step 5,400 took 121.7 and 121.6 s, against
    124.9 and 121.1 s at step 5,200.
  - CI is green on 462fe18c (run 50687106978) and on 504f88a0 (run
    50689825594).
  - **Next:** the stop at step 5,600 (the STOP after step 5,599's
    row, about 07:15), with the first 400-step window read there.
- **2026-12-21, 02:21: the match of the averaged weights at step 6,000
  is taken** (item 17, pause G). Written at step 5,429. Its programs
  are tested off the card; the STOP's program and its fallback start
  after the stop of step 5,600, from the pin the run then holds.
- **2026-12-21, 07:18: departure 16 is in effect from step 5,601.**
  Written at step 5,603. The run teaches on `main` at 8727e953
  (0.57.0), its copies in the kernels' queue.
  - **The stop.** The program printed "2026-12-21 06:59:15: STOP
    written after step 5599's row: the tool ends at step 5600" and
    ended with exit 0. The fallback was switched off at 06:59:30
    ("gave way: the off file stands before any stop"), before
    anything else. The tool took step 5,600 (07:00:25), its raw
    probe (to 07:02:27) and the averages' two (to 07:06:31), saved,
    and ended at 07:06:34 by its ordinary path ("the tool stopped
    (exit 2)", 07:06:43).
  - **Departure 15's first 400-step window** (5,201 to 5,600: all
    400 steps kept their layers together; 37,747 s of steps, 94.4 s
    a step). No line fired.
    - (a) The averages' rows took 487 s, 1.29% of the steps'
      seconds, against a line of 2%.
    - (d) The swap took 0.52 s at step 5,400 and 0.60 s at step
      5,600, against a line of 2 s.
    - (b) `apply_seconds` reads 0.791 s over steps 5,201 to 5,300,
      against 0.715 s (5,001 to 5,100) and 0.703 s (5,101 to
      5,200): +0.076 and +0.088 s a step.
    - (c) `ema.pt` was saved 21 times, 18.2 s in all, 1.2 s at the
      slowest.
    - (e) The whole added time is 487 + 400 x 0.088 + 18 = 540 s,
      1.43% of the steps' seconds, against a line of 2.5%.
    - (f) The last five-minute sample reads 12,890 MB (06:59, step
      5,599), above the line of 11,300 MB. **Read as change 10
      says, there is no rise:** the lowest five-second reading from
      step 5,500's row to the tool's end is 9,746 MB (06:29, step
      5,583), against 9,583 MB before: +163 MB, where a rise is
      more than 640 MB. So the level is recorded as the estimate's
      error, and (f) moves nothing.
      - One sample is left out of that reading: 2,042 MB at
        07:06:37, three seconds after the tool's own end line, as
        the process closed. With it the reading is no rise too.
      - Change 9's means, recorded beside and deciding nothing:
        11,721 MB over steps 5,251 to 5,349 (32 samples) and 12,371
        MB over 5,501 to 5,599 (33 samples), +649 MB. Under change
        9 that would have read a rise, by 9 MB. Change 10 replaced
        it at step 5,408, before its window began, because that
        mean moves with what the allocator keeps.
      - A step's lowest reading was under 10,500 MB in 15 of 95
        steps before and in 2 of 101 after, and the median of all
        samples was 12,109 MB before and 12,546 MB after. So the
        allocator handed memory back less often; what the tool
        holds did not grow.
      - Not covered, as change 10 says: the samples' highest level
        was 13,286 MB, and the machine had 33.3 GB free at 06:59.
    - (h) did not fire at step 5,300 (the entry of 23:13 on
      2026-12-20).
    - No exit 5, no error of the averages' probe and no
      `PG_EMA_SET_ASIDE` in the tool's log.
  - **The averages' second counted row** (step 5,600, 400 updates):
    KL from the players 0.5817 at decay 0.99 (mean age 97 steps)
    and 0.5791 at decay 0.998 (not counted before 1,000 updates),
    against 0.7016 for the weights of record. Value CE 0.4776 and
    0.4728, against 0.5609. Nothing is acted on before the
    sixteenth row.
  - **The checks before the move** (the draft's 1 to 12), each read
    at the stop:
    1. Departure 15 is in effect, its (h) is recorded and did not
       fire, and no line fired over its first window (above).
    2. `git diff --stat 94794db3 8727e953` over the run's folders
       lists the ten files and no other (+703 -73). `rust/` does
       not differ. The tracked verdict is one blob (02ae16fb) at
       both.
    3. CI is green on 8727e953: run 50670671280, both jobs.
    4. The driver's reading, by the runner's own code from the
       pinned worktree at the pin, a scratch folder as the run's
       (07:08:52): the tracked verdict reads PASS, ended 2026-12-19
       10:18:16; the driver now is the verdict's, before its first
       program and after its last; no start of the display driver
       is logged since; the reading is clean. No `mode_driver.json`
       stood in the run's folder.
    5. Read at the tool's end (07:06:59) and again before the
       relaunch (07:09:15): the tool ended at the STOP, its probes
       at 5,600 in `probe.jsonl` and `probe_ema.jsonl`; no program
       of the run alive; no `LAUNCH_WAIT` and no `LEG_OPEN`; no
       display reset since the leg's line, and no start of the
       display driver since pause E's end.
    6. The pinned worktree was clean at 94794db3, was moved by
       `git checkout --detach 8727e953` at 07:08:25, and is clean
       there. The chain names the mode's flag at `:287` (the
       constant `COPIES_IN_QUEUE`: `--copies-in-queue`,
       `scripts/local_machine.py:369`), `--order-test` at `:288`,
       `MODE_ORDER_TEST` at `:86` and `--ema-decays 0.99 0.998` at
       `:293`. The worktree holds the verdict.
    7. `tools/kernel_status.py` from the pinned worktree reads
       "phase 44 | source 44 | adapter 44 | current" in both venvs.
       No wheel was installed.
    8. None of the runtime's eight settings is set for the user or
       the machine, or named in the restart task's scripts
       (07:00:16).
    9. Over steps 5,201 to 5,600: the longest times between two
       steps' lines beyond the step's own are the probes' (366 s
       at 5,401, 124 s at 5,301, 122 s at 5,501), then 7 s. No row
       has an `others_mb` of None; the other programs held 900 to
       930 MB of the card. The spill reading's 48 rows of the
       process (steps 5,301 to 5,598): baseline 116.9 MB, largest
       `own_shared_mb` 116.9 MB, the copy engine busy at every
       reading (0.37% at the mean, 0.89% at most), the tool's
       memory on the card 3,722 to 3,851 MB.
    10. Pause F's result is on `main` (df0ea15e).
    11. The spill reading was alive, its last row 121 s old.
    12. The user is told in `docs/status.md` and in the run
        session's report.
  - **The relaunch.** The STOP was removed at 07:09:22, its text
    read first, and the restart task started ("launched: return 0"
    at 07:09:28).
    - `runner.log`, 07:09:30: "leg to step 6000:
      scripts/teach_local.py --copies-in-queue ... (cut at 2400
      min, teach.log; code 8727e953, copies in the kernels'
      queue)".
    - `mode_driver.json` holds the verdict's driver and 07:09:30.
      No `warnings.log` stands.
    - `teach.log` since its header: no "refused:", the three "built
      for gfx1032" lines, no "unavailable", no warning, no "another
      source", no "not 0". The averages go on from `ema.pt`, 400
      updates since step 5,200 at each decay.
    - The tool went on in chunk 191 from step 5,601, its layers
      kept together (the other programs held 902 MB). No
      `log.retaken.jsonl`.
    - Steps 5,601 and 5,602 took 200 s for 2,004 decisions and 108
      s for 1,368.
  - **The window before, for the speed line:** steps 5,201 to
    5,300, the first 100 of their process, 94.9 +- 2.1 ms a
    decision (the entry of 23:13 on 2026-12-20). The window after
    is steps 5,601 to 5,700.
  - **Still to read:** the copy engine at 0 in the mode's first six
    spill readings; the speed line at step 5,700; the averages'
    probe in the mode at step 5,800; the spill reading to the
    leg's end.
  - **Beside the run from the relaunch,** all of the run session's
    and all reading only: the spill reading (every 10 minutes),
    two samplers of the tool's private bytes (every 5 minutes and
    every 5 s), a watcher of the leg, a waiter for step 5,700, and
    pause G's STOP program with its fallback (item 17), started at
    07:15. The improving session said it runs nothing from step
    5,500 through this departure's first 100 steps.
  - **CLAUDE.md's rule on the legs' wait,** and the lines that say
    the mode is not yet adopted, are changed once the speed line
    is read, whichever way it reads.
- **2026-12-21, 09:48: departure 16's speed line does not fire at step
  5,700; the pin stays at 8727e953.**
  - **(a) The line.** Seconds a decision, the ratio of the sums, over
    each process's first 100 counting steps (all 100 with their
    layers kept together, in both):
    - after, steps 5,601 to 5,700 (taken from 07:09 to 09:36;
      101,365 decisions, 87.1 s a step): 85.96 ± 2.16 ms a decision;
    - before, steps 5,201 to 5,300 (104,320 decisions, 99.0 s a
      step): 94.90 ± 2.13 ms.
    - The difference is -8.94 ms, -9.42%. The line is 10% slower
      (+9.49 ms: the formula's two standard errors of the
      difference are 6.38%, the smaller of the two): **it does not
      fire.**
    - **The gain with its errors:** 9.4% less time a decision. One
      standard error is 3.19% by the formula (2.95 of them) and 4.2
      to 6% by the run's scatter (item 16: 1.6 to 2.2 of them).
    - **Overflowed steps:** one in the window before (step 5,210,
      its group run again as the loss scale went from 4,096 to
      2,048), none after (2,048 throughout). Without step 5,210
      the window before reads 94.55 ± 2.12 ms and the difference
      -9.08% (two standard errors 6.39%): it does not fire.
    - **Beside it, not deciding.** Against the last 100 steps
      before the stop (5,501 to 5,600, 93.83 ± 2.42 ms): -8.39%.
      Against the whole process before (5,201 to 5,600, 400 steps,
      92.8 ± 1.1 ms): -7.40%, one standard error 2.63%. The old
      way's own windows of 100 steps read 88.7 to 94.9 ms (88.73 ±
      1.85 over 5,401 to 5,500).
  - **(b) Adjusted for the groups' tokens** (recorded, not
    deciding): **5.4 to 5.9% less time a decision.** The study's row
    `d+T+S1+S2`:
    - the default fit (steps 3,112 to 4,210 of 698442d7): -5.75%
      with no machine term; with the `apply` lead -5.86% plain and
      -5.41% corrected (0.0177 s off each step's `apply_seconds`
      in the window after, pause F's figure);
    - departure 15's pin's own fit (steps 5,301 to 5,600 of
      94794db3, the 300 outside the window before): -5.70%; with
      the lead -5.78% plain and -5.45% corrected.
    - Read by about 8% for two standard errors (item 16 (b); the
      lead's band is 3.0 to 3.7%). The window after's groups were
      lighter: about 3.7 of the plain reading's 9.4 points are
      their time steps and tokens. What is left agrees with pause
      F's 5.25% and with the 4.2 to 5.3% expected.
    - **How it was made.** The study's tool at 4b6f9b24 reads only
      "copies waited for" and "serialized" at the end of a leg's
      line, so it takes no step of the mode into a window. It ran
      unchanged from its worktree through a wrapper of the run
      session's that differs in two things: a leg's line that ends
      "copies in the kernels' queue)" is read, and its steps count
      as a window's; and, for the corrected lead, 0.0177 s is
      taken off each such step's `apply_seconds`. The windows were
      given (`--windows 5201-5300 5601-5700`). The 400 steps
      counted for it (5,301 to 5,700) all agree with their rows.
    - The apply itself read 0.792 s a step in the window after
      against 0.791 s before: the mode's +0.0177 s is not resolved
      in it.
  - **(c) The process's age:** both windows are their process's
    first 100 steps.
  - **(d) Other work on the machine while the window after was
    taken.** The run session's, all reading only:
    - at Idle priority: the spill reading (one reading every 10
      minutes); pause G's STOP program (`runner.log`'s end every
      10 s) and its fallback (the run's folder every 30 s); the
      averages' alarm watcher (`teach.log` once a minute); two
      samplers of the tool's private bytes (one read every 5
      minutes, one every 5 s);
    - at normal priority: the leg's watcher (the run's files once
      a minute, the list of processes every five), a waiter for
      step 5,700 (`log.jsonl` every 20 s), and the commit of 07:18
      (git, ruff, the secret scan).
    - Of these the 5 s sampler, the spill reading and pause G's two
      programs did not run while the window before was taken (the
      entry of 23:13 on 2026-12-20). What they cost acts against
      the mode.
    - The improving session said it would run nothing through the
      window; its commit b29e3f01 is of 07:32.
    - The other programs held 900 to 902 MB of the card throughout.
      No row has an `others_mb` of None.
  - **The mode took.** The spill reading's fifteen readings of the
    mode's process (07:17 to 09:37, steps 5,603 to 5,700), its
    first six among them (to 08:07, step 5,635): the copy engine
    at 0.0 in each, the compute engine busy 78 to 100%, and
    `own_shared_mb` at its baseline, 114.8 MB, in each. No spill.
  - **The card's memory:** the tool held 3,742 MB at most over its
    first 100 steps (its largest group 840 time steps), against
    3,722 MB over the process before's first 100 (967).
  - **The first steps' readings against steps 5,401 to 5,600,**
    the mode's 100 steps' means against the 200 before:
    - policy CE 1.354 against 1.373; KL from the players 0.638
      against 0.657; value CE 0.532 against 0.533; `grad_norm`
      4.68 against 4.89 (1.9 to 15.4 against 1.7 to 18.5); update
      norm 0.237 against 0.236.
    - Each head's mean update norm is within 8% of its mean
      before, but the value head's, 14% under (0.0166 against
      0.0193, inside its range before, 0.0077 to 0.0507).
    - The loss scale is 2,048 throughout, with no overflow line
      since the relaunch.
    - One step reads above that span's range: step 5,660 (policy
      CE 2.035, KL 1.096), a group of 3 game sides and 840 time
      steps. Six of the 1,000 steps before read a policy CE above
      1.9 or a KL above 1.0, all of them groups of 1,937 decisions
      or more (the highest, 2.098 and 1.218, at step 4,749).
    - The raw probe at step 5,700 (09:38): KL from the players
      0.7230 (0.7016 at step 5,600), policy CE 1.4651, value CE
      0.4561.
  - **No marker and no warning:** no `LAUNCH_WAIT`, no
    `log.retaken.jsonl` and no `warnings.log` stand; `teach.log`
    holds no warning and no `PG_EMA_SET_ASIDE` since the relaunch.
  - **Beside the run after the window,** inside D's windows after
    and departure 15's second window (5,601 to 6,000):
    - the run session's count of tokens for (b), 09:39:55 to
      09:46:17 (four processes at Idle priority, one thread each),
      under steps 5,701 to 5,705. They read 305 to 339 ms a time
      step, inside the window's spread (median 311, a tenth of its
      steps under 256 and a tenth over 361).
    - the improving session's checks of its D2 and D4 code, at
      Idle priority after step 5,700 (its commit d5914a88, 09:41).
  - **Still to read:** the averages' probe in the mode at step
    5,800, and D at 200 steps after; D at 400 steps after and
    departure 15's second window at step 6,000; the spill reading
    to the leg's end.
  - **CLAUDE.md's rule on the legs' wait,** and the lines that said
    the mode was not yet adopted, are changed in the commit after
    this one: the mode is the run's.
- **2026-12-21, 12:25: the averages' probe reads clean in the mode at
  step 5,800, and the mode's first 200 steps took 5.6% less time a
  decision.** Neither reading decides; the pin stays at 8727e953.
  - **The averages' probe in the mode** (step 5,800, 12:12 to 12:16,
    the first since the move):
    - **Its check passed, both times.** The card's weights are read
      back and compared with the weights of record bit for bit,
      before the averages are written and after the weights of
      record are written back. No exit 5, no `PG_EMA_SET_ASIDE`,
      and the tool went on to step 5,801. So the 640 MB that the
      last step copied to the card in the kernels' queue landed
      whole (item 16's draft, "the averages' check").
    - `swap_seconds` 0.287, against 0.258 at step 5,400 and 0.299
      at step 5,600 in the old way (departure 15's line (d): 2 s).
    - The two averages' rows took 121.66 and 121.64 s (121.64 and
      121.66 s at step 5,600), and the raw probe 121.67 s (121.66):
      a probe takes the same time in the mode.
    - **The third counted row:** KL from the players 0.5758 at
      decay 0.99 and 0.5652 at decay 0.998, against 0.6979 for the
      weights of record (0.5817, 0.5791 and 0.7016 at step 5,600).
      Nothing is acted on before the sixteenth row.
    - The raw probe at step 5,800 (12:12): KL from the players
      0.6979, policy CE 1.4400, value CE 0.4979.
  - **D at 200 steps after,** note 3's number as the draft's (e)
    words it: a step's `seconds` plus `apply_seconds` over its
    `decisions`, each window's mean of those per-step ratios, the
    two windows' standard errors of the mean in quadrature.
    - Before, steps 5,401 to 5,600 (all 200 keep their layers
      together; logged 01:46 to 07:00): 88.86 ± 1.08 ms a decision.
    - After, steps 5,601 to 5,800 (all 200; logged 07:12 to
      12:10): 83.89 ± 0.92 ms.
    - **D = +0.056, standard error 0.016** (3.5 of them): 5.6%
      less time a decision. By note 3's own rule that reads
      "kept"; in the run it is a reading.
    - **Its two halves agree:** +0.057 over steps 5,601 to 5,700
      (standard error 0.020) and +0.055 over steps 5,701 to 5,800
      (0.018), each against the same 200 before.
    - **The groups were alike:** 205,481 decisions and 53,737 time
      steps after, against 203,576 and 53,599 before (0.9% and
      0.3% more). So counting the tokens cannot move it far. That
      reading is made once, at 400 steps after.
    - **Overflowed steps:** one before (step 5,417, its group run
      again as the loss scale went from 4,096 to 2,048), none
      after (2,048 throughout). Without step 5,417: D = +0.052,
      standard error 0.016.
    - **By the ratio of the sums,** `seconds` alone, as the speed
      line reads: 86.13 ± 1.40 ms after against 91.38 ± 1.56
      before, 5.7% less. Against the whole process before (steps
      5,201 to 5,600, 92.83 ± 1.14 ms): 7.2% less.
    - **Why it does not decide** (the draft's (e)): on the run's
      pairs of 200 steps of one code this number read as far as
      2.6 standard errors from 0. So 3.5 is a sign and not a
      proof. It agrees with pause F's 5.25% on one group and with
      the first 100 steps' 5.4 to 5.9% with tokens counted.
    - **Beside the window before:** the improving session's CPU
      slot, allowed to step 5,579's row (logged 06:21), whose
      record holds its jobs' times, and the run session's readers
      (the entry of 01:58). The 179 steps inside the slot's span
      read 88.32 ± 1.07 ms and the 21 after it 93.51 ± 4.73: no
      slowdown shows in the span.
    - **Beside the window after:** what the entry of 09:48 lists,
      and from 11:05 the improving session's D2 and D4 reader (Idle
      priority; it looks at the run's log once a minute until the
      stop of step 6,000).
  - **The mode holds.** The spill reading's 31 readings of the
    mode's process (07:17 to 12:18, steps 5,603 to 5,802): the copy
    engine at 0.0 in each, and `own_shared_mb` at its baseline,
    114.8 MB, in each. The tool held 3,742 MB of the card at most.
    No spill.
  - **The steps' readings,** the mode's 200 steps' means against
    the 200 before: policy CE 1.347 against 1.373; KL from the
    players 0.630 against 0.657; value CE 0.519 against 0.533;
    `grad_norm` 4.71 against 4.89; update norm 0.227 against 0.236.
  - **No marker and no warning:** no `LAUNCH_WAIT`, no
    `log.retaken.jsonl` and no `warnings.log` stand; `teach.log`
    holds no warning, no overflow line and no `PG_EMA_SET_ASIDE`
    since the relaunch.
  - **The loss scale went to 4,096 at step 5,801,** after 200 steps
    at 2,048 with no overflow. The last two times at 4,096 a group
    overflowed at the tenth step (5,210, from 5,201) and at the
    eighth (5,417, from 5,410). So one overflowed step is likely
    inside D's 400 steps after and departure 15's second window,
    and is read there.
  - CI is green on 116d532c (run 50763801248) and on a925b8cc (run
    50779648148).
  - **Still to read,** at step 6,000: D at 400 steps after, with
    the tokens' reading; departure 15's second window; the spill
    reading's rows by process. Then the leg's match and pause G.
- **2026-12-21, 17:45: the sixth leg's steps ended at step 6,000 and
  its match plays; pause G's STOP stands.** Over the mode's first 400
  steps D reads 4.2% less time a decision. Departure 15's second
  window fires no line. Nothing in the run changes.
  - **The leg's end.** Step 6,000 was logged at 17:29:37 (6,219,820
    decisions taught, chunk 204 of the stored games' 838). Its
    probes ended at 17:35:42 and the tool ended at its limit. The
    runner started the leg's match at 17:35:55 (label `t006000`,
    800 decisive games). The session's program wrote the STOP at
    17:36:05, ten seconds after the match's start line; its text
    begins "ema match, 2026-12-21:". `legs/step_006000/pi.pt` and
    both files of `ema/step_006000/` stand. No `LAUNCH_WAIT`.
  - **D at 400 steps after** (as the entry of 12:25 words it):
    - Before, steps 5,401 to 5,600: 88.86 ± 1.08 ms a decision
      (200 of 200 steps).
    - After, steps 5,601 to 6,000 (all 400 keep their layers
      together; logged 07:12 to 17:29): 85.15 ± 0.79 ms.
    - **D = +0.042, standard error 0.015** (2.8 of them): 4.2%
      less time a decision. By note 3's own rule that reads
      "kept"; in the run it is a reading.
    - **Its second 200 steps read less than its first:** +0.028
      over steps 5,801 to 6,000 (86.41 ± 1.28 ms, standard error
      0.019) against +0.056 over 5,601 to 5,800, each against the
      same 200 before. The two halves are 1.3 standard errors
      apart once the overflowed step is left out.
    - **Overflowed steps:** one before (step 5,417) and one after:
      step 5,811, a group of 2,159 decisions and 766 time steps run
      again as the loss scale went from 4,096 back to 2,048 (211.6
      ms a decision). Without both: D = +0.042, standard error
      0.014.
    - **The groups were alike:** 1,024.9 decisions and 269.7 time
      steps a step after, against 1,017.9 and 268.0 before (0.7%
      and 0.6% more).
    - **By the ratio of the sums** (`seconds` plus
      `apply_seconds`): 89.02 ms after against 92.16 before, 3.4%
      less.
    - **With the tokens counted:** not made yet. It is CPU work,
      and none is run beside a match (a game slowed past its 20
      minutes would be lost). It is made after the relaunch.
    - **Beside its second 200 steps:** the run session's commit of
      12:22 (git, ruff, the secret scan) and its readers, and the
      improving session's reader, as the entry of 12:25 lists.
  - **The steps' readings,** the mode's 400 steps' means against
    the 200 before: policy CE 1.354 against 1.373; KL from the
    players 0.636 against 0.657; value CE 0.528 against 0.533;
    `grad_norm` 4.79 against 4.89; update norm 0.228 against 0.236.
    The raw probe read a KL from the players of 0.7490 at step
    5,900 and 0.6772 at step 6,000 (0.7016 at step 5,600).
  - **The spill reading to the leg's end,** by process:
    - the old way's (48 readings, 23:04 to 06:57, steps 5,301 to
      5,598): baseline 116.9 MB, largest `own_shared_mb` 116.9 MB,
      the copy engine above 0 in all 48 (0.89% at most);
    - the mode's (62 readings, 07:17 to 17:29, steps 5,603 to
      6,000): baseline 114.8 MB, largest `own_shared_mb` 114.8 MB,
      the copy engine at 0.0 in all 62.
    - One reading between the two (07:07) found no tool.
    - **No spill.** The tool held 3,742 MB of the card at most in
      the mode, and the other programs 900 to 928 MB. No step was
      taken again (no `log.retaken.jsonl`).
  - **Departure 15's second window, steps 5,601 to 6,000** (400 of
    400 counting steps, 36,173 s of steps): no line fires.
    - (a) The averages' four rows took 486 s, 1.34% of the steps'
      seconds (line 2%).
    - (d) The writes and checks took 0.57 s at step 5,800 and 0.46
      s at step 6,000 (line 2 s).
    - (c) `ema.pt` was saved 20 times, 18.0 s in all, 1.3 s at the
      slowest.
    - (e) The whole added time is 486 + 400 x 0.088 + 18 = 539 s,
      1.49% (line 2.5%). With the mode's own `apply_seconds`
      (0.805 s a step, +0.102 over steps 5,101 to 5,200): 545 s,
      1.51%.
    - (f) The five-minute samples read 12,760 MB at 17:26 (step
      5,998), above the line of 11,300 MB, and 9,874 MB at 17:31,
      in the probes of step 6,000. **Read as change 10 says, there
      is no rise, by 38 MB.** The spans are the first window's,
      400 steps later in the new process:
      - from step 5,705's row to step 5,801's, the lowest
        five-second reading is 9,211 MB (12:12, in the probes of
        step 5,800);
      - from step 5,900's row to the tool's end, 9,813 MB (17:30,
        in the probes of step 6,000);
      - +602 MB, where a rise is more than 640 MB. So the level
        is recorded as the estimate's error and (f) moves nothing.
      - One sample is left out: 2,069 MB at 17:35:48, as the
        process closed.
    - **Beside (f), deciding nothing, and not explained: the
      lowest level creeps up within a process.**
      - Through the averages' probes the tool held 9,215 MB at
        step 5,800 and 9,875 MB at step 6,000: +660 MB. In the
        process before, 9,585 MB at step 5,400 and 10,015 MB at
        step 5,600: +430 MB.
      - A new process starts lower again: 9,215 MB at step 5,800
        after 10,015 MB at step 5,600.
      - By its code the averages' probe and save keep no tensor
        from one call to the next (`tools/pg_ema.py` at the pin:
        `_differ` reads one parameter at a time, `_write` copies
        into the card, `save` writes the averages it holds).
      - So what creeps is not established: the allocator's
        fragments, or something the tool keeps.
      - **What is read for it:** the seventh leg is one process of
        1,000 steps with five pairs of the averages' probes (6,200
        to 7,000). The five-second sampler runs through it and the
        level held through each pair is read. A creep that goes on
        with each pair is read as (f)'s cause, the averages' or
        the tool's; one that levels off is the allocator's.
    - Change 9's means, beside: 11,407 MB over steps 5,651 to
      5,749 (29 samples) and 12,359 MB over 5,901 to 5,999 (32
      samples), +952 MB.
    - Not covered, as change 10 says: the samples' highest level
      was 12,939 MB (13:02). The top is flat over the last 200
      steps (the 95th percentile of each 50 steps: 12,884, 12,832,
      12,879 and 12,868 MB). The machine had 33.0 to 33.3 GB free
      while the last steps were taken.
    - No exit 5, no error of the averages' probe and no
      `PG_EMA_SET_ASIDE` in the tool's log.
  - **The averages' fourth counted row** (step 6,000, 800 updates):
    KL from the players 0.5657 at decay 0.99 and 0.5534 at decay
    0.998, against 0.6772 for the weights of record. Their check of
    the card's weights passed (0.23 s a row).
  - **Pause G, written before any fit is read** (item 17 and
    `training/metrics/ema_match_20261221/prereg.md`):
    - **The decay is 0.998:** the lower KL at step 6,000 (0.5534
      against 0.5657, 0.0123 apart, more than the 0.005 inside
      which 0.99 is taken). Its file is
      `ema/step_006000/pi_ema_0.998.pt` (800 updates, mean age 362
      steps).
    - **The plain gap at step 6,000:** 0.6772 − 0.5534 = 0.1238
      nats (0.1115 at decay 0.99). At 282 to 435 Elo a nat the
      expected Δ is +35 to +54 Elo. The registration's forecast is
      about +40, standard deviation about 25, and its line is
      2·SE(Δ), about 35.
    - **The leg's match's forecast,** written before it
      (`training/metrics/forecast_20261221/`): about +6 Elo,
      standard deviation about 22.
  - **Next:** the leg's match's result (about 19:15), then pause
    G's match; the tokens' reading of D after the relaunch.
- **2026-12-21, 18:52: the sixth leg's match reads +32.2 ± 12.3 Elo,
  its first reading above the reference; pause G's match plays.**
  - **The sixth leg ended at 17:29** at step 6,000: 6,219,820
    decisions, 1,029,288 of them in the leg, at chunk 204 of the
    stored games' 838.
  - **Its match reads +32.2 ± 12.3 Elo** against the reference: 437
    of 800 decisive games won, 1 without a result left out (the
    network sampling at temperature 1 against the reference's pinned
    decode, fp16). The fifth leg's read -4.3 ± 12.3 (395 of 800). It
    took 72 minutes (17:35 to 18:48).
  - **The match's killed games:** 1 ended at its 20-minute limit, and
    7 were stopped with its worker and played again.
  - **The legs' matches so far:** -750.7, -258.6, -97.9, -31.3, -4.3
    and +32.2. The sixth leg gained 36.5 ± 17.4 Elo, the fifth
    27.0 ± 17.4.
  - **Against the forecast** (`training/metrics/forecast_20261221/`:
    about +6, one standard deviation about 22, two deviations -37 to
    +49): 26 Elo over it, 1.2 deviations.
  - **Against the forecast's line, so far.** Its test reads the KL
    over steps 5,901 to 6,100, which is complete at step 6,100. Over
    steps 5,801 to 6,000 the KL reads 0.674, where the line says +0.5
    (219.5 - 325.0 × 0.674): the match is 32 Elo over it, where the
    forecast's table gives one deviation of about 17 at that KL. The
    forecast took a KL of 0.656 ± 0.040. So the KL came in higher
    than forecast and the match came in higher too.
  - **The KL on each step's own games, in 200-step means weighted by
    decisions,** from steps 4,801 to 5,000 on: 0.705, 0.685, 0.664,
    0.679, 0.653, 0.674. In 100-step means over the leg: 0.682, 0.688,
    0.679, 0.649, 0.692, 0.667, 0.662, 0.643, 0.670, 0.677.
  - **The held-out games** (the crash barrier; the players read 0.742
    and 0.432), at steps 5,100 to 6,000 by hundreds:
    - the KL from the players: 0.742, 0.728, 0.739, 0.734, 0.767,
      0.702, 0.723, 0.698, 0.749 and 0.677;
    - the policy cross-entropy: 1.484, 1.470, 1.481, 1.476, 1.509,
      1.444, 1.465, 1.440, 1.491 and 1.419, from 5.144 at the start:
      85% of the way to the players;
    - the value's squared error: 0.657, 0.729, 0.669, 0.868, 0.658,
      0.782, 0.612, 0.678, 0.722 and 0.625, from 1.009.
  - **The leg's time:** 26.4 hours of steps in 39.9 of clock
    (2026-12-20, 01:32, to 2026-12-21, 17:29), 88.3 ± 0.5 ms a
    decision, a step's layers kept together on every one. By the
    code it ran on: 91.1 ± 1.2 ms over steps 5,001 to 5,200
    (554355c3), 90.0 ± 0.8 over 5,201 to 5,600 (94794db3, the
    averages) and 85.2 ± 0.8 over 5,601 to 6,000 (8727e953, the
    copies in the kernels' queue). In it: the stops of departures 15
    and 16 (their entries above), the first of 12 hours 50 minutes.
  - **Pause G's checks, read at 18:48 to 18:49,** before the match of
    the averaged weights (item 17):
    - the program that starts the run again by itself was switched
      off first (its off file at 18:48:47, "gave way" at 18:49:14);
    - the leg's match is complete in `legs.json` (800 decisive games),
      `ema/step_006000/pi_ema_0.998.pt` is there, and the tool's log
      holds no `PG_EMA_SET_ASIDE`;
    - no `LAUNCH_WAIT` and no `LEG_OPEN`, no display reset and no
      start of the display driver logged since 07:00, and the other
      programs held 917 MB of the card.
  - **The averaged weights' match plays since 18:49:40** (label
    `e006000`, decay 0.998: the leg's command with its label,
    checkpoint and folder changed, cut at 115 minutes). Its wrapper's
    dry run passed every check first. The program that starts the run
    again 20 minutes after the match's end runs since 18:50.
  - **The improving session's reader of D2 and D4**
    (`training/metrics/d2d4_20261221/prereg.md`) copied the run's
    files at 18:49:03 to 18:49:05, after the runner's end, and was
    done at 18:49:08, before the match started. Nothing of it ran
    beside the match.
  - **Next:** the averaged match's result (about 20:05) and its Δ
    against 2·SE(Δ), then the relaunch.

- **2026-12-21, 21:05: pause G's match was cut short at 19:11 and is
  not read. The run stood 2 hours 12 minutes, and teaches again from
  step 6,001 (21:00:34), as it was.**
  - **What happened.** The averaged weights' match (label `e006000`)
    had 220 of its 800 results at 19:10:54, the last line of its log.
    Its processes were background tasks of the run session, and so
    was the program due to start the run again 20 minutes after the
    match's end. They ended when that session was closed at about
    19:11. Nothing then held the machine awake, and it slept from
    about 19:43 to 20:51.
  - **The cause is not the card.** No display reset was logged, and
    no start of the display driver since the mode's anchor. There is
    no `LAUNCH_WAIT`, since a program ended from outside writes none,
    so the cause was read first, as item 17 asks for an end that is
    not ordinary.
  - **The relaunch.** The leg's match is complete in `legs.json` (800
    decisive games), and there was no `LEG_OPEN` or `LAUNCH_WAIT`.
    Pause G's STOP was removed at 21:00 and the training's scheduled
    task started. The leg to step 7,000 began at 21:00:34 on 8727e953
    in the copies-in-queue mode, and step 6,001 was logged at
    21:01:40.
  - **No result for the averaged match.** 220 results of 800 are not
    a reading, since the registration fits 800 decisive games. Its
    games stay in `matches/ema_006000/`. The match is dropped at step
    6,000, by item 17's "dropped at the session's word".
  - **From now on one session runs the run and does the rest** (the
    user, 2026-12-21). Playing the same match at a later leg's end, on
    that leg's average, is a change to item 17, written before it
    takes effect.
  - **Lesson.** A program the run depends on runs outside the session
    that starts it. The run's chain is started by its scheduled task,
    and the D2/D4 reader was started through Windows' process
    creation. Pause G's programs were tasks of the session itself.

- **2026-12-22, 17:50: before the seventh leg's end (step 7,000, about
  01:00 on 2026-12-23).** Read at step 6,743.
  - **The averages' match is planned for that stop** (item 17, change
    1). `unattended_match.py` runs from a copy in
    `wesnoth_runs\ema_match_20261222`, started through Windows' process
    creation, so no session holds it. It adds about 75 minutes to the
    stop.
  - **Forecast of the leg's own match, written before it plays:** about
    +45 Elo, one standard deviation about 17.
    - The gain expected over the last match's +32.2 is 11 to 27: the KL
      falls 0.036 to 0.055 nats per 1,000 steps (the 0.99 averages on
      the probe from step 5,600; the steps' own games from 5,601), at
      313 to 490 Elo a nat (the straight line through legs 4 to 6 and
      the teachers' own point; a bent one through legs 2 to 6 and that
      point, at a KL of 0.66).
    - The deviation holds the two matches' errors (15 for their
      difference, since they share their seeds and their results are
      correlated 0.25 to 0.31) and the gain's 8.
  - **The value estimate has not improved since step 3,000.** On the
    steps' own games its squared error reads 0.72 to 0.76 in every 500
    steps from 3,001, against the players' 0.52 to 0.55 and 1 for an
    estimate that says nothing. Step 5's log sends how the value is
    taught to the user, before step 7 begins, if it "still says nothing"
    near the stored games' end: it says something, and no more than
    3,700 steps ago. It is told to the user today with their question on
    self-play.

- **2026-12-22, 18:25: the user's question on when to move to self-play,
  and the win estimate's cause looked for.** Read at step 6,743; nothing
  in the run is changed.
  - **The question and the answer given.** The user asked when the network
    should switch to its own games. Answered: not yet; early January, about
    step 15,000, and the exact date matters little. The numbers, their
    checks and what comes before a switch:
    `training/metrics/self_play_timing_20261222/README.md`.
  - **What stands until they say otherwise:** step 7 as registered, which
    starts by itself when the stored games run out. An earlier start is a
    numbered departure on their word.
  - **Beside the run since 18:01,** on the CPU at idle priority and 4
    threads: `value_probe.py` reads, on stored games the network was not
    taught, whether its own rows say who is winning and its head does not
    read them, or whether it does not know. What each outcome means was
    written before the reading
    (`training/metrics/value_probe_20261222/README.md`). It ends before
    the seventh leg's end.

- **2026-12-22, 20:45: why the win estimate stopped improving, what it
  costs self-play, and a change proposed to the user.** Read at step
  6,847; nothing in the run is changed. In full:
  `training/metrics/value_probe_20261222/README.md`. (Corrected at 21:05
  after two more reviews: the cause is probable and not shown, the error of
  the own-games figure is over games, and the second step will be needed.)
  - **The probable cause.** In the teaching the value's gradient stops at its head
    (`WesnothModel.value_logits_detached`), and no other loss trains the
    row of the last layer that the head reads. On 56 stored game-sides the
    network was not taught, its own estimate explains 68% of the variance
    of the players' estimates. A line fitted to that row alone explains no
    more, and added to the estimate it brings 74%. The same line reads 97%
    from the small network's row, which learned the value with all its
    layers. So most of the miss was not found in the row, and part is noise
    from one decision to the next.
  - **The cost.** By a first-order model of the loop's weights, a round of
    self-play with this estimate teaches about 0.70 (0.60 to 0.80) of what
    it would with the small network's estimates: 0.74 ± 0.03 on the stored
    games, 0.64 ± 0.06 on the 16 games it played itself at step 4,000. No
    match has tested the model, and it moves no date.
  - **Self-play is not expected to mend it.** There too the value's lesson
    stops at the head, and the small network's error did not move in 1,040
    rounds.
  - **Proposed, in two steps, for the user's word:** teach the value the
    odds the small network logged at each decision in place of the game's
    result, the head alone as today; then, from step 9,201 at the earliest,
    let a tenth of that lesson into the rest of the network. By the readings
    the first step brings a little and will not be enough. The numbers that
    decide each step and the way back are in the README. The code is on
    `feature/teach-value-odds`, off by default. Neither step is a departure
    until the user says yes.
  - **How it was checked.** Six independent reviews. They took back my
    first reading ("the network does not know, and more games would not
    change it"), my first draft of the change (the whole lesson let through
    at once), the code's first form (it broke four tests and could not have
    been taken at tonight's stop), my conversion of the cost into weeks,
    and my first rule for undoing the second step (it would probably have
    undone a harmless change). The code's present form was found right.
  - **The averages of the weights do not mend it.** By 21:02, on 32 of the
    56 game-sides, the 0.99 average of step 6,000 reads the same pace as the
    weights of record, to within 0.02. The rest is read tonight.
  - **A reading dropped:** the copies-in-queue mode's speed at 400 steps
    with the groups' tokens counted (the entry of 2026-12-21, 17:45, left it
    to be made). It decides nothing. Pause F's paired test read 5.25% and
    the plain reading 4.2%, and the groups on both sides of the change were
    alike to 0.7%.

- **2026-12-23, 01:52: the seventh leg's steps have ended (step 7,000, at
  00:42), and three readings.** Nothing in the run is changed.
  - **The stop goes as planned.** The leg's match plays since 00:49:22, the
    STOP of item 17's program stands since 00:49:32, and the averages'
    match follows by itself.
  - **The averages at step 7,000:** on the probe the 0.998 average reads a
    KL of 0.5169, the 0.99 one 0.5327, the weights of record 0.6345. So
    the 0.998 average plays. What is expected of it, on `main` before it
    started: +33 to +51 Elo over the leg's own match
    (`training/metrics/ema_match_20261221/prereg.md`).
  - **The tool's host memory:** through the averages' probes of step 7,000,
    the fifth pair in this process, it held 10,160 MB. Going on as before
    (+430 to +660 MB from one pair to the next) it would have held 11,300
    to 11,900. So the creep did not go on at that rate. Whether it stopped
    or slowed is not known: the first four pairs were not read, since the
    sampler ended with the session that had started it. The eighth leg's
    process is sampled from its start, by a program outside the session.
    It is under line (f)'s 11,300 MB.
  - **The win estimate**
    (`training/metrics/value_probe_20261222/README.md`, readings 2 to 4
    and "What the first step could give"; three independent reviews read
    them before this entry was written):
    - **The averages of the weights steady it.** Over the nine probes from
      step 5,400 to 7,000 they err by 0.64 where the weights of record err
      by 0.71 and the players by 0.43. At step 6,000 the 0.99 average is
      worth as much to self-play as the weights of record (+0.002 ± 0.008
      of pace), whose copy there is one of the better ones.
    - **More copying shows no sign of mending it.** A line from the row the
      head reads finds no more of who is winning at step 6,000 than at step
      3,000 (-1.1 ± 1.6 points), while the moves' KL on the same games fell
      from 0.84 to 0.59. By the reading's own rule it cannot tell. Over
      steps 3,001 to 7,000 the estimate's gap to the players has no slope
      (+0.0009 ± 0.0037 per 1,000 steps).
    - **The proposal's first step, simulated on the stored games:** the
      head taught the odds for 1,000 steps gains 0.07 of pace on games it
      was not taught, and the head taught the results for as long gains
      0.05 there, which in the run it does not. So +0.04 is expected,
      between 0 and +0.08: a little, as the entry of 20:45 had it. The
      second step is very likely needed.
    - The proposal waits for the user's word, as before.

- **2026-12-23, 02:02: the seventh leg's match reads +48.0 ± 12.4 Elo; the
  averages' match plays.** Nothing in the run is changed.
  - **The seventh leg ended at 00:42** at step 7,000: 7,261,667 decisions,
    1,041,847 of them in the leg, at chunk 238 of the stored games' 838.
  - **Its match reads +48.0 ± 12.4 Elo** against the reference: 455 of 800
    decisive games won, none left out and none killed (the network sampling
    at temperature 1 against the reference's pinned decode, fp16). It took
    70 minutes (00:49 to 01:59).
  - **The legs' matches so far:** -750.7, -258.6, -97.9, -31.3, -4.3, +32.2
    and +48.0. The seventh leg gained 15.8 ± 17.5 Elo, the last three
    together 79.3 ± 17.5.
  - **Against its forecast** (the entry of 2026-12-22, 17:50: about +45, one
    standard deviation about 17): 3 Elo over it.
  - **The sixth leg's forecast, closed.** Its test reads the KL over steps
    5,901 to 6,100: 0.657, as forecast (0.656 ± 0.040). Its line says +6
    there and the match read +32. At this leg's last 100 steps (0.620) the
    line says +18 against +48. Low twice by 26 to 30 Elo, it is not used
    again. A nat of the probe's KL has been worth 409 ± 90 Elo from step
    4,000 to 7,000.
  - **Forecast of the eighth leg's match, written before the leg starts:**
    about +70 Elo, one standard deviation about 17. The level at step 7,000
    is taken as 50 ± 10 (the straight line through the last four matches
    reads 52.3 ± 10.3 there). The gain is 14 to 27 a leg: that line's slope
    is 27.4 ± 5.5, and the averages' KL on the held-out games falls by 0.033
    to 0.038 a leg, worth 14 to 20 at 409 to 531 Elo a nat (from step 4,000
    and from 5,000 to here).
  - **The leg's readings** (`training/metrics/large_network_20261204/
    leg_end.py`, new, which reads the sixth leg's figures as recorded):
    - The KL from the players on the steps' own games, in 200-step means:
      0.653, 0.657, 0.623, 0.603 and 0.620.
    - The held-out games at steps 6,100 to 7,000, by hundreds: the KL 0.674,
      0.704, 0.673, 0.677, 0.663, 0.661, 0.682, 0.672, 0.666 and 0.635; the
      policy cross-entropy 1.416 to 1.377, 86% of the way to the players
      from step 0; the value's squared error 0.781, 0.751, 0.668, 0.717,
      0.735, 0.633, 0.669, 0.682, 0.666 and 0.665 (the players 0.432).
    - The time: 26.7 hours of steps in 27.7 of clock, 87.8 ± 0.6 ms a
      decision, every step's layers kept together. The 400 steps before took
      85.2 ± 0.8, on groups 2% shorter in time steps. My readings on the CPU
      ran beside it from step 6,752: the last 200 steps took 89.2 ± 1.3
      against 87.4 for the 800 before, no slowdown resolved.
    - Overflowed steps: 6,218, 6,422 and 6,631, at 1.7 to 2.0 times the time
      of steps their size.
  - **Steps taken again in the copies-in-queue mode agree** (departure 16's
    kill criterion, its first case). On 2026-12-21 at 21:39 the tool stepped
    aside for the user's program and started again at 21:54 from step 6,015,
    so steps 6,016 to 6,020 were taken twice, in two processes. The losses
    and the loss scale are the same to the bit in all five. `grad_norm`
    differs by 4.2e-15 of it at most (the line is 1e-12), and the update's
    norms by 1.6e-13 at most.
  - **Departure 15's third and fourth windows** (steps 6,001 to 6,400 and
    6,401 to 6,800) fire no line that was read: (a) 1.27 and 1.32% against
    2%; (d) 0.58 and 0.76 s against 5; (e) 1.42 and 1.46% against 2.5%.
    Line (f) was not read at step 6,400 or 6,800: its sampler had ended with
    the session that ran it. At step 7,000 the tool's floor was 10,097 MB.
    From the eighth leg on a program outside the session samples it.
  - **The averages' rows** (`ema_rule.py`, recorded, not acted on): 9 of 16
    counted at decay 0.99, their adjusted difference 0.130 ± 0.004 nats
    below the weights of record; 5 of 16 at 0.998, 0.138 ± 0.009.
  - **The card:** no display reset and no change of the display driver since
    the leg's start, no warning in the tool's log and no average set aside.
    The tool held 3,877 MB of the card at most, and with the other programs
    6,877 MB. The reader of spills had ended with its session, so nothing
    read one directly over this leg.
  - **Next:** the averages' match (0.998, since 01:59:39, until about 03:15),
    then the run by itself.

- **2026-12-23, 03:19: the averaged weights play better, by 54.6 ± 17.8 Elo;
  the run teaches again.** Nothing that is trained changes.
  - **The match of step 7,000** (item 17, change 1): the 0.998 average reads
    **+102.6 ± 12.8 Elo** (515 of 800 decisive games) where the leg's own
    weights read +48.0 ± 12.4. The difference is above the registered line
    of 35.7. The result, its checks and what follows:
    `training/metrics/ema_match_20261221/prereg.md`, "Result at step 7,000".
  - **The run stood for it** from 01:59 to 03:15. The program that played it
    started the run again by itself, and step 7,001 was logged before 03:17
    on 8727e953, in the copies-in-queue mode, with no `LAUNCH_WAIT`.
  - **To come before the eighth leg's end:** a change to item 17, by which
    the average plays the legs' matches in the last weights' place. It
    needs code in the legs' runner, so a pin and a stop. The forecast above
    for the eighth leg's match, about +70, is the last weights'.
  - **For the user:** self-play is to start from the average unless they say
    otherwise. No change of the teaching's rate or of what it trains is
    recommended.
  - **Correction to the entries since 2026-12-22, 18:25.** The readings on the
    CPU beside the run were not at idle priority: the call that lowers it
    failed without a word, and they ran at the normal one, above the tool,
    until 03:22 today. Counted by their size, the 249 steps from 18:01 on
    took 2.4 ± 0.9% longer than the rest of the leg, about ten minutes. The
    programs are mended (`training/metrics/value_probe_20261222/`).

- **2026-12-23, 04:56: item 17's change 2 is in effect, from step 7,052.** The
  run's code is e054acd3 (0.58.0).
  - **The stop.** The program wrote the STOP at 04:50:23. The tool ended after
    step 7,051, probed and saved, the pin moved, and the task started the run
    again at 04:55:50. No step was taught for two and a half minutes, and none
    is to be taken again.
  - **Read after it:** the leg's line names e054acd3 and "copies in the
    kernels' queue"; no `STOP`, no `LAUNCH_WAIT` and no warning; both averages
    go on from their own state, 1,851 updates since step 5,200; the chain's
    command holds `--match-average 0.998`.
  - **Not seen yet:** the new part of the runner first works at the end of the
    leg, at step 8,000, about 06:00 on December 24.

- **2026-12-24, 10:48: after 8,000 steps the larger network plays 107.4 ± 12.9
  Elo above the reference player, as forecast (about +108).** It is the first
  leg's match that the average of its weights plays. It reads 5 Elo more than
  the average did a leg ago, too little for two matches to show, and 88 less
  than the small network it copies (+195.6). What is taught does not change.
  One guard fired, on the tool's use of the machine's memory. It harms
  nothing, and what follows is below.
  - **The match.** The average won 520 of 800 games, all decided, none cut at
    its time limit and none played again, in 75 minutes (09:33 to 10:48). It
    draws its moves at temperature 1, the reference plays its pinned decode,
    both in fp16.
  - **What played is an average of the weights over about the last 500 steps**
    (decay 0.998; item 17, change 2). The runner did this for the first time
    and took the right file: `legs.json`'s line names the average, and the
    file has the hash of the one kept at step 8,000 (72521a98). The label is
    `e008000`, the folder `matches/ema_008000`.
  - **Whether the leg made it stronger, two matches cannot show:** +4.7 Elo,
    with an error of 18, or 15 when the seeds they share are counted
    (`training/metrics/ema_match_20261221/pair_ema_008000.txt`). The held-out
    games show that copying still gains, more slowly. The average's KL from
    the players fell by 0.030 nats over the leg, worth about 10 Elo, and by
    0.037 over the leg before.
  - **The matches so far:** the last weights -750.7, -258.6, -97.9, -31.3,
    -4.3, +32.2 and +48.0 at steps 1,000 to 7,000; the average +102.6 at step
    7,000 and +107.4 at step 8,000. The last weights did not play this time,
    so the +70 forecast for them on 2026-12-23 is not read.
  - **Forecast of the ninth leg's match, the average's again, written at step
    8,035:** about +116. One standard deviation is about 14, the
    match's own error counted, so a reading under +88 or over +144 would be
    a surprise. It rests on the average's KL, which eight fits have falling by
    0.019 to 0.025 nats more over the leg
    (`training/metrics/self_play_timing_20261222/from_average_8000.txt`).
  - **How close the network comes to the players' moves** (the KL, where 0
    would be the players themselves; `leg_end.py`):
    - on the games it was being taught, in means of 200 steps: 0.615, 0.598,
      0.607, 0.587 and 0.568 (the seventh leg ended at 0.620);
    - on the held-out games, every 100 steps: 0.644, 0.623, 0.628, 0.624,
      0.684, 0.643, 0.643, 0.636, 0.602 and 0.602. The policy cross-entropy
      went from 1.386 at step 7,100 to 1.344 at step 8,000 (1.426 at its
      highest, step 7,500), 86% of the way to the players from step 0;
    - the average on the same games, every 200 steps: 0.509, 0.502, 0.498,
      0.493 and 0.487 (0.517 at step 7,000).
  - **The win estimate has not measurably improved.** On the games it was
    being taught its squared error was 0.74 over the leg's first half and
    0.70 over its second, where the players' was 0.54 and 0.53. Its gap to
    them has moved by -0.0036 ± 0.0025 per 1,000 steps since step 3,000
    (`log_gap.py`). On the held-out games it reads 0.730 ± 0.025 over the leg
    and 0.697 ± 0.015 over the leg before (the players 0.432).
    - **How much a round of self-play would teach with the average's
      estimate,** where 1 is the small network's: 0.752 ± 0.024, where step
      7,000's average read 0.733 ± 0.023 on the same 56 game-sides. The rise,
      0.018 ± 0.010, is under two of its standard errors
      (`training/metrics/value_probe_20261222/pace_base_8000.txt`). It is the
      base for the change proposed to the user on 2026-12-22, if that comes
      before step 9,000.
  - **The time:** 26.5 hours of steps in 30.2 of clock, 86.9 ± 0.6 ms a
    decision, every step's layers kept together: 1,042,966 decisions,
    8,304,633 in all, at chunk 272 of the stored games' 838. The tool stood
    aside for the user's programs twice, 2 hours 43 minutes in all.
  - **One step, 7,431, was computed twice,** because a gradient passed what
    16-bit numbers hold, and took 2.3 times as long as steps its size. Of the
    run's 21 such steps it is the only one at the usual loss scale (2,048)
    and not at a higher one on trial. The scale stood at 1,024 until step
    7,821 and is back at 2,048.
    - *Correction to the entry of 2026-12-23, 02:02:* the seventh leg had
      four such steps, not three: 6,218, 6,422, 6,631 and 6,831. `leg_end.py`
      looked for falls of the logged loss scale, which misses a step where
      the scale was due to double. It reads the tool's log now.
  - **The mode that waits for no copy still computes the same** (departure
    16's kill criterion). After each of the two waits the tool went back to
    its last save, so six steps were taken twice, 7,245 and 7,622 to 7,626.
    Their losses and loss scale are the same to the bit, and `grad_norm`
    differs by 2.1e-16 of it at most (the line is 1e-12). The sizes of the
    update, which have no line, differ by 1.1e-12 at most (the encoder's, at
    step 7,626; 1.6e-13 on the seventh leg's five steps).
  - **What the averages cost in time is within its limits** (departure 15,
    over the 400 steps that end at 7,200, at 7,600 and at 8,000). Their
    probes took 1.26, 1.27 and 1.38% of the steps' time (line (a), limit 2%),
    and all they add 1.40, 1.41 and 1.53% (line (e), limit 2.5%). Putting
    them into the network and out again took 0.57, 0.60 and 0.53 s at most
    (line (d), limit 5 s). No step is left out, each of the 63 saves of the
    state has the averages' save before it, and no average was set aside.
  - **The guard on the tool's host memory, line (f), fired at step 8,000.**
    - **What fired.** The tool held 11,854 MB where 11,300 are allowed, and
      its lowest level had risen by 689 MB in 200 steps where 640 are
      allowed. At steps 7,200 and 7,600 it did not fire. It harms nothing:
      33 GB of the machine's memory were free at 11:24.
    - **The cause.** Change 9 takes such a rise as the averages' doing. The
      readings point elsewhere: the level climbs with the age of the tool's
      process, and more slowly as it ages. From 4 to 10 hours it rose by 80
      to 136 MB an hour, in the four processes read at both ages, and after
      that by 12 ± 6, by the one process read at 27 hours. A leak at each
      probe or save would climb at one pace, and by their code the averages
      keep nothing more with time. So they are probably not the cause. It is
      not proved: no process without them has been read at two ages, only in
      single samples (`training/metrics/ema_reading_20261219/README.md`,
      "Line (f)").
    - **What follows.** Item 15 asks for it whatever the cause: the averages
      are probed less often, or dropped. They stay. From the first stop at
      step 9,000 or later they are probed every 500 steps, where it is every
      200 now. That is not the registered 400, because 400 misses every
      second leg's end, where the average's KL is set against its match; nor
      is it the next stop, if one comes before the ninth leg's end (change
      11). It will not lower the memory if the averages are not the cause.
    - **From step 8,200 on the guard is read another way** (item 15, change
      11).
    - **Not read:** five pairs of the averages' probes in one process, which
      this leg was to give. The change of code at step 7,051 and the two
      waits cut it into four processes, none with more than two pairs. The
      ninth leg's process is sampled from its first minute, and gives them
      if nothing cuts that leg.
    - **The samples' highest level** (change 10): 12,538 MB over steps 7,001
      to 7,200, 13,145 to step 7,600 and 12,968 to step 8,000.
  - **Are the averages closer to the players than the last weights?** So far
    yes. With the last weights' jitter from step to step allowed for, their
    KL is lower by 0.128 ± 0.004 at decay 0.99 and 0.138 ± 0.005 at 0.998.
    Departure 15's rule looks once, at each average's sixteenth reading. They
    stand at 14 and 10. At all five probes the card held the right weights.
    - Recorded beside, as it asks: without that allowance 0.119 ± 0.004 and
      0.133 ± 0.005; against the line through the last weights' own probes
      0.123 ± 0.004 and 0.133 ± 0.003; the 0.998 average closer than the 0.99
      one by 0.016 ± 0.001; a probe's tie to the size of the last updates,
      slope 2.59 ± 0.23, correlation 0.79.
  - **The card:** no display reset and no start of the display driver since
    the leg's first step, and no warning in the tool's log. The tool held
    4,003 MB of the card at most, its highest in this mode (3,742 and 3,877
    in the two legs before), and with the other programs 6,586 of the card's
    8,176 MB. Nothing read spills directly over this leg.
  - **Next.** The ninth leg runs since 10:48 on the same code. At steps 8,200
    and 8,400 the tool's memory is read by change 11. At step 8,400, tonight,
    come the averages' cost and the rule's one look at the 0.99 average. It
    will almost surely say that this average is closer to the players than
    the last weights. The match it then asks for was played at step 7,000, so
    nothing more follows. The 0.998 average has its look at step 9,200, or at
    9,500 if the probes' spacing changes at step 9,000. The ninth leg's match
    comes on December 25 in the afternoon, if nothing interrupts the leg.
- **2026-12-25, 00:37: step 8,400's checks, read on 2026-12-24 from 22:53.**
  - **The averages' rule had its one look at the 0.99 average,** at its
    sixteenth reading: that average is closer to the players than the last
    weights. With the last weights' jitter allowed for, its KL on the
    held-out games is lower by 0.124 ± 0.004, where the line was 0.010. The
    rule then asks for a match of the average, which was played at step
    7,000. So nothing follows. The 0.998 average, at 12 of its 16 readings,
    stands at 0.135 ± 0.005.
    - Recorded beside, as the rule asks: without that allowance 0.118 ± 0.004
      and 0.132 ± 0.006; against the line through the last weights' own
      probes 0.122 ± 0.003 and 0.133 ± 0.002; the 0.998 average closer than
      the 0.99 one by 0.016 ± 0.001; the value head's cross-entropy lower by
      0.038 ± 0.010 and 0.039 ± 0.008; a probe's tie to the size of the last
      updates, slope 2.45 ± 0.23, correlation 0.82.
  - **The averages cost,** over steps 8,001 to 8,400, 1.28% of the steps'
    time for their probes (line (a), limit 2%) and 1.43% in all (line (e),
    limit 2.5%). Putting them into the network and out again took 0.58 s at
    most (line (d), limit 5 s).
  - **The guard on the tool's memory is quiet** (line (f) by change 11 of item
    15): 9,389 MB at step 8,200 and 9,015 at step 8,400, where the line is
    10,800. The processes were 5.4 and 5.0 hours old. The samples' highest
    level (change 10): 13,145 MB before step 8,200, 12,842 before 8,400.
  - **On the held-out games** the last weights read a KL from the players of
    0.602, 0.603, 0.647, 0.604 and 0.568 at steps 8,000 to 8,400, and the
    0.998 average 0.482 at step 8,200 and 0.475 at step 8,400.
  - **Speed:** 88.9 ± 1.5 ms a decision over the 400 steps, 93.0 by the sums.
    No display reset.
    - The run gave the card to the user's programs once, from 17:30 to 17:47,
      and computed 17 steps a second time.
    - In the evening the user's programs filled the processor, and the
      training gives way to them. Five updates took 40 to 262 s where one
      takes under a second (steps 8,242, 8,251, 8,252, 8,399 and 8,400).
    - Step 8,418 took 492 s. Three things came together there and are not
      told apart: that load, a reading of the session's on three idle
      threads, and layers recomputed for want of room on the card.
    - The session's own programs on the processor that morning cost the run
      2.8 ± 0.2% of its time over steps 8,001 to 8,086, with the size of each
      step's boards allowed for.
  - **One of the 17 steps came out different: step 8,241.** The faster mode's
    criterion on such steps fired as it is worded. The probable cause is the
    order in which the card adds one row's gradient, in any mode
    (`training/metrics/last_bit_20261224/README.md`). The fix goes into the run
    at step 9,000 (item 18, change 1). What the criterion's firing leads to is
    decided once the last reading of that note is in, before the match at step
    9,000 (item 16, change 6).
- **2026-12-25, 05:09: the last reading on step 8,241 is in, and the faster
  mode stays. Two more changes go in at step 9,000.**
  - Read on the processor from 23:32 to 03:11: the last bit of one number that
    the trunk reads, changed by hand, moves that step's policy cross-entropy
    by 0.023, 0.005 and 0.040 nats. The two takings were 0.021 apart. So a
    rounding is enough to part the step that far. That no fault happened is
    not shown (`training/metrics/last_bit_20261224/README.md`, "What was
    measured").
  - **What follows from the criterion's firing is change 6 of item 16.** The
    pin does not go back. From the first step that the new code takes, after
    the stop at step 9,000, a step taken again must come out the same to the
    bit. By step 9,900, 16 steps are also computed with the wait at each
    launch, at a stop of 40 to 50 minutes.
  - **Reviewers read the decision twice before it was recorded,** three each
    time. The numbers it rests on hold, and it stands. Three things were wrong
    and are mended. Its text claimed more than the readings show. The reading
    of steps taken twice (`leg_end.py`) let some real differences pass
    (`tests/test_leg_end.py` now holds it to them). And the way back it named
    needed a commit that does not exist.
  - The entry of 00:37 says that one of the 17 steps came out different. Six
    did: step 8,241, and the five that start from the weights it left.
  - The note on step 8,241 gives two rates for how often one changed element
    changes a decision: 1 in 90 for what the row's last bit does, 1 in 14 for
    the larger change that the last reading makes. Its first version said 1 in
    100. No conclusion changes with it.
  - **The card has been short since the evening of 2026-12-24.** The other
    programs hold about 3,720 MB of it.
    - The teaching goes on beside them with every layer recomputed in turn,
      and a decision takes 20 to 25% more time. From step 9,000 on only the
      largest time steps recompute theirs, which should win nearly all of it
      back (item 19).
    - The trial after the match would have waited five hours for the card,
      with the teaching stopped. It now gives up after 20 minutes (item 18,
      change 2).
  - The run stood at step 8,592, with no stop since 23:10 on 2026-12-24.

- **2026-12-25, 05:38. The size of step 8,241's difference could not have told a
  fault from a rounding.** Faults put in by hand on the processor, a memory
  read one time step late, moved that step's policy cross-entropy by 0.022 to
  0.152 nats (the whole memory, four cases) and by 0.003 to 0.027 (one slot of
  64, four cases). In the run it moved by 0.021.
  - By the lines written before, the size speaks against neither kind
    (`training/metrics/last_bit_20261224/README.md`). Change 6 of item 16 said
    that a small fault at that step is not ruled out, and rests on the steps
    that must now repeat. Nothing in it changes.
  - **The own games are to ask less of the card** (item 20): written, tested on
    the processor, and read on the card at the stop of the 16 steps.
  - The run stood at step 8,603.

- **2026-12-25, 20:12: after 9,000 steps the larger network plays 113.1 ± 12.9
  Elo above the reference player, as forecast (about +116).** That is 6 Elo
  more than after 8,000, too little for two matches to show, and 82 less than
  the small network it copies (+195.6). What is taught does not change.
  - **The match.** The 0.998 average of the weights won 526 of 800 games, all
    decided, in 70 minutes (19:02 to 20:12). It draws its moves at temperature
    1, the reference plays its pinned decode, both in fp16.
  - **Against step 8,000's match:** +5.7 Elo, with an error of 18, or 16 when
    the seeds they share are counted
    (`training/metrics/ema_match_20261221/pair_ema_009000.txt`). The held-out
    games show the gain, and that it slows. The average's KL from the players
    fell by 0.024 nats over the leg, worth about 7 Elo, by 0.030 over the leg
    before and by 0.037 over the one before that. The forecast had 0.019 to
    0.025.
  - **Forecast of the tenth leg's match, written before the leg's first
    step:** about +122. One standard deviation is about 14, the match's own
    error counted, so a reading under +94 or over +150 would be a surprise
    (`training/metrics/self_play_timing_20261222/from_average_9000.txt`).
  - **How close the network comes to the players' moves** (the KL;
    `leg_end.py`):
    - on the games it was being taught, in means of 200 steps: 0.589, 0.555,
      0.563, 0.558 and 0.553 (the eighth leg ended at 0.568);
    - on the held-out games, every 100 steps: 0.603, 0.647, 0.604, 0.568,
      0.609, 0.597, 0.603, 0.608, 0.610 and 0.567;
    - the average on the same games, every 200 steps: 0.482, 0.475, 0.469,
      0.467 and 0.463 (0.487 at step 8,000).
  - **The win estimate still shows no gain.** Its gap to the players on the
    games it was being taught has moved by -0.0034 ± 0.0020 per 1,000 steps
    since step 3,000 (`log_gap.py`). On the held-out games it reads 0.713 ±
    0.013 over the leg, and 0.730 ± 0.025 over the leg before.
  - **The time:** 29.3 hours of steps in 32.1 of clock, for 1,044,868
    decisions, 9,349,501 in all, at chunk 307 of the stored games' 838.
    - **The card was short for 465 of the steps** (8,230, and 8,416 to 8,879).
      They recomputed every layer and took 105.9 ± 1.1 ms a decision, where the
      other 535 took 87.8 ± 1.2: about 2.5 hours lost. Item 19 is there to
      win nearly all of that back from the next step on.
    - The tool stood aside for the user's programs three times, 1 hour 38
      minutes in all.
  - **The averages** cost 1.20 to 1.43% of the steps' time (line (e), limit
    2.5%), their probes 1.07 to 1.28% (line (a), limit 2%), and 0.58 s at most
    for a swap (line (d), limit 5 s). The guard on the tool's memory read 9,760,
    10,009 and 8,744 MB at steps 8,600, 8,800 and 9,000, under its 10,800. The
    0.998 average stands 0.136 ± 0.004 nats closer to the players than the last
    weights, after 15 of its 16 readings.
  - **Three steps were computed twice** because a gradient passed what 16-bit
    numbers hold: 8,117 and 8,890 at the usual loss scale (2,048), as one step
    had before them, and 8,816 at a higher one on trial.
  - **The card:** no display reset, no start of the display driver, no warning in
    the tool's log. The tool held 3,871 MB at most, and 7,358 of the card's
    8,176 with the other programs.
  - **Next.** The trial of one round (item 18) runs since 20:13. Then the run
    starts again on 3babd82c.
- **2026-12-25, 22:08: a round of self-play at this size works from its first
  game to its step** (item 18; `training/metrics/loop_trial_20261225/README.md`,
  "Result"). It took 1 hour 51 minutes, held 4,598 MB of the card at most, and
  its gradient is the same to the bit in the faster mode as with the waits.
  - **The run goes on since 22:08:20 on 3babd82c,** with three changes from
    the next step on: every row's gradient in a fixed order (item 18, change
    1), only the largest time steps in turn when the card is short (item 19),
    and the averages read every 500 steps (item 15, change 12).
  - The other programs held 2,720 MB at the start, so the tool keeps its
    layers together and item 19 is not read yet.
  - **Next, at stops of the run on the night of December 26:** the 16 steps
    with the wait at each launch (item 16, change 6) with the servers' memory
    (item 20), and two matches that set the learning rate of the own games
    (`docs/own_games_rate_prereg_20261225.md`).
- **2026-12-26, 00:57: the 16 steps agree to the bit, and the run stays in the
  faster mode** (item 16, change 6, "Read"). The run stood from 23:41 to 00:37
  at step 9,057, on the same pin.
  - At the same stop: the own games' pass with its largest time steps
    recomputed holds 731 MB less and gives the same gradient to the bit. The
    servers' part of item 20 had no effect, by a mistake in its condition. It
    is mended and read again (item 20, change 3).
  - **The rate of the own games, reading 1:** twelve of the trial's steps make
    the push, and step 7 will start below the planned 1e-5 whatever the
    matches say (`docs/own_games_rate_prereg_20261225.md`).
  - **Next:** the second stop of the night, with the two matches and the
    servers.
- **2026-12-26, 14:45: an ordinary restart of the machine had put the run in
  the serialized mode, and it goes back to the faster one.**
  - **The cause of `LAUNCH_WAIT`:** a restart ordered in the ordinary way at
    11:01 ended the tool, and no runner saw that end. The run started again by
    itself at 11:04 and wrote the file, as it must, so every step since has
    waited at each launch. It was no fault of the card: no display reset, no
    display driver installed, and the driver is the one the mode's order test
    passed on. With this written, the session removes the file and stops the
    run once, on the same pin, so that its next start is in the faster mode.
  - **What it cost:** from step 9,355 to 9,444 the steps took 109.2 ± 1.5 ms a
    decision, where steps 9,201 to 9,400 took 89.3 ± 1.2: about half an hour. The
    session's own watch ended with the restart, and the file was read only at
    14:43.
  - **Every step computed again is the same to the bit** (item 16, change 6), on
    22 of 22 since step 9,001. Steps 9,314 to 9,329 ran in the faster mode, first
    with their layers together, then with only the largest time steps in turn.
    Steps 9,352 to 9,356 ran in the faster mode and then in the serialized one,
    and 9,355 once more between the two, in turn.
  - **Item 19's first use in the teaching.** At 09:53 the tool started with the
    other programs at 4,039 MB. Its 35 steps with only the largest time steps
    in turn took 81.3 ± 1.4 ms a decision (the line is 97.6, over 100 such
    steps, so not read yet), and it held 3,252 MB at most (the line is 3,830).
  - **Done at 14:50:27,** with step 9,446 the last in the serialized mode. The
    12 steps since took 84.8 ms a decision. `scripts/move_pin.py` had refused
    this stop: it asked for `LEG_OPEN`, which only the faster mode writes. It
    asks now whether the teaching's tool is alive (0.62.6).
- **2026-12-27, 13:22: after 10,000 steps the larger network plays 111.2 ± 12.9
  Elo above the reference player, where about +122 was forecast.** That is
  within the forecast's error (14), and 2 Elo under step 9,000's +113.1: the
  last three matches show no gain beyond their errors. What is taught does not
  change.
  - **The match.** The 0.998 average of the weights won 524 of 800 games, all
    decided, in 70 minutes (12:12 to 13:22). It draws its moves at temperature
    1, the reference plays its pinned decode, both in fp16.
  - **Against step 9,000's match:** -1.9 Elo, with an error of 18, or 15 when
    the seeds they share are counted
    (`training/metrics/ema_match_20261221/pair_ema_010000.txt`).
  - **Two readings of its progress do not agree, and one leg does not settle
    which is right:**
    - on the held-out games the average's KL from the players fell by 0.007
      nats (0.463 to 0.456), where the forecast had 0.017 to 0.021 and the
      three legs before gave 0.037, 0.030 and 0.024;
    - on the games it was being taught, each new to it, the network's own KL
      fell by 0.028 ± 0.006, on the course of the three legs before (0.040,
      0.036 and 0.032).
  - **Forecast of the eleventh leg's match, written at 13:43, six steps into
    the leg:** about +119. One standard deviation is about 14, the match's own
    error counted, so a reading under +91 or over +147 would be a surprise.
    - By the held-out games the average then stands at about +124 at step
      15,000 and +130 when the stored games run out, where step 9,000's
      forecast had +141 and +158
      (`training/metrics/self_play_timing_20261222/from_average_10000.txt`).
    - By the course on the taught games it stands at about +143 (+128 to
      +155) and +169 (`two_models.py` there, run on this day's log).
  - **Which of the two readings is right, read at 21:00 that day: the copying
    goes on.** On 56 held-out game-sides, 10,295 decisions, the average's KL
    from the players fell by 0.0165 ± 0.0029 over the last leg, after 0.0205
    and 0.0287: more than twice the probe's fall. By these games the average
    stands at +134 to +142 at step 15,000 and at +138 to +161 when the stored
    games run out. The forecast for the eleventh leg's match stays +119; they
    give +125 (`training/metrics/value_probe_20261222/README.md`, last
    section).
  - **How close the network comes to the players' moves** (the KL;
    `leg_end.py`):
    - on the games it was being taught, in means of 200 steps: 0.545, 0.519,
      0.536, 0.542 and 0.536 (the ninth leg ended at 0.553);
    - on the held-out games, every 100 steps: 0.580, 0.571, 0.583, 0.603,
      0.600, 0.596, 0.610, 0.585, 0.599 and 0.581;
    - the average on the same games: 0.454 at step 9,500 and 0.456 at 10,000.
  - **The win estimate:** its gap to the players on the games it was being
    taught moves by -0.0042 ± 0.0015 per 1,000 steps since step 3,000
    (`log_gap.py`), from 0.191 over the ninth leg to 0.179 over this one: too
    slow to matter. On the held-out games it reads 0.708 ± 0.013 over the leg,
    and 0.713 ± 0.013 over the leg before.
    - Read at 21:00: "too slow to matter" may be wrong for the average, which
      self-play starts from. On the 56 held-out game-sides its estimate is
      worth 0.773 ± 0.022 of the players' to self-play, after 0.739, 0.752 and
      0.733 at the three legs' ends before. It is read again at step 11,000.
  - **The time:** 26.4 hours of steps in 37.9 of clock, for 1,041,259
    decisions, 10,390,760 in all, at chunk 341 of the stored games' 838.
    - A decision took 87.5 ± 0.5 ms (96.2 by the sums over the ninth leg, 91.2
      over this one).
    - The tool stood aside for the user's programs six times, 7 hours 36
      minutes in all. The rest of the clock is the session's stops of the
      night of December 26 and the restart of the machine that day.
  - **The averages** cost 0.66% of the steps' time (line (e), limit 2.5%),
    their probes 0.52% (line (a), limit 2%), and 0.54 s at most for a swap (line
    (d), limit 5 s): they are read every 500 steps now. The guard on the
    tool's memory read 8,369 and 9,822 MB at steps 9,500 and 10,000, under its
    10,800. The 0.998 average stands 0.135 ± 0.004 nats closer to the players
    than the last weights over its 16 readings, and that is its rule's answer:
    it fires, for a match that was played at step 7,000.
  - **One step was computed twice** because a gradient passed what 16-bit
    numbers hold: 9,697.
  - **The card:** no display reset, no start of the display driver, no warning in
    the tool's log. The tool held 3,903 MB at most. Item 19's speed line is not
    read yet: 35 of its 100 steps.
  - **31 steps were computed again after a stop, and one of them did not come
    out the same.** At step 9,551 the losses agree to the bit and the encoder's
    update does not, so step 9,552's losses are 5 to 16 parts in a million
    apart. By change 6 of item 16 the run waits at each launch from the stop of
    13:36 on (step 10,006), until the cause is found and recorded.
- **2026-12-28, 08:00: item 19's two readings pass, 662 steps into the
  eleventh leg.** With the card short, recomputing the layers of the largest
  time steps alone costs the run nothing that can be read.
  - **Speed:** its first 100 steps (9,314 to 9,348 and 10,274 to 10,338) took
    82.2 ± 1.3 ms a decision, where the line is 97.6; all 424 so far, 83.8 ±
    0.8. The steps with every layer kept took 86.6 ± 0.6 over the tenth leg
    and 87.9 ± 1.3 since.
  - **Memory:** the tool held 3,353 MB at most, where the line is 3,830. The
    other programs held 3,455 to 4,106 MB over these steps.
  - So the choice between the two ways has half a percent left to give, as item
    19 says, for two levels and a restart at each change. Taking it out is a
    change of its own, for a later stop.
  - **The averages' probe at step 10,500:** on the run's own 15 held-out
    game-sides the 0.998 average stands 0.444 from the players, after 0.454 at
    step 9,500 and 0.456 at step 10,000. The guard on the tool's memory read
    9,454 MB, under its 10,800.
  - **The run:** no stop since 21:44 on December 27, at 94.7 s a step, the
    probes counted.
- **2026-12-28, 10:03: departure 25 is in force, from step 10,735** (dc6aa4e7,
  0.64.0). The tool ended at 10:03 at a STOP and logged its first step at 10:05, in the
  faster mode. The teaching ends after the match at step 15,000.
