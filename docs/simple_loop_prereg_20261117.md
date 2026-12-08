# The simple loop: pre-registration (2026-11-17)

**Status: the registered verdict is in, and it is "the loop trains"**
(2026-11-19 22:56, "Results"). The run goes on. Registered before the
launch: the user ruled on ten training
mechanisms between 2026-11-12 and 2026-11-17
(`docs/training_dynamics_theory_20261111.md`, "The user's decisions"),
was shown the build's defaults, and answered "Launch training."
(2026-11-17). This document states what runs, what is measured, the
numbers that decide and the kill criteria. The result lands here whatever
it says.

The code was on `feature/simple-loop` and is in `main` since 2026-11-20
(0.34.0), merged on the user's word. The commit the run launches from is
named under "The launch".

## What runs

One round is one optimizer step, on the desktop's RX 6600
(`scripts/simple_loop_local.py`).

1. **Play.** The current network plays 128 games at temperature 1 with no
   end_turn offset, decisions logged: 102 against itself and 26 against
   one past self, drawn uniformly from a pool. The pool is the start
   network and every checkpoint a match has read. Maps and factions are
   drawn as in every match (the 21-map Ladder pool, fog, no forced
   faction). A game without a winner is kept.
2. **Pass** (`tools/pg_game_pass.py`). Over every game-side the current
   network played (230 of the 256), the gradient of

       sum_t (z − v_t) log π(a_t | h_t)  −  sum_t CE(value head, z)

   - z is the side's result: +1, −1, or 0 without a winner.
   - v_t is the value estimate logged when the decision was taken. Nothing
     is fitted, and no dice-luck or map term enters.
   - The memory's gradient is not cut: a group of game-sides runs from
     each side's first decision to its last as one graph.
   - The value head is trained on z at every decision, on the trunk's
     output detached, so only the value head (and the material
     projection) receive that gradient.
   - The gradient goes to every parameter.
3. **Step** (`tools/pg_adam_step.py`). One Adam step: β1 0.9, β2 0.999,
   ε 1e-8, no weight decay, no clipping, no schedule, one learning rate
   for every parameter. The optimizer's state is carried from round to
   round.

**The start network** is round 22's (`rounds_local\round_22\pi.pt`), the
strongest held: +114.7 ± 6.5 Elo over `own2` at the reference's decode
(departure 49 of `docs/stage_c_rounds_local_prereg_20261030.md`).

**The learning rate is 1e-5.** It is the one number expected to be tuned,
and a change is a numbered departure below.

- Where it comes from: the low end of the usual range for fine-tuning a
  transformer with Adam (a convention, not a measurement here).
- How it compares with the one step read in games. The match test's
  `full8` candidate moved every parameter by 5.888e-4 times stage C's
  per-weight-normalised direction d, whose norm is 32.69
  (`trunk_step_match_20261111\candidates\candidates.json`): a move of
  norm 0.0192, read at +52.5 ± 6.2 Elo at T=1.
  - d is the pass's mean gradient over the root of its mean squared
    window gradient, times its windows over twice its games (14,967 over
    40,000, the factor `pg_step.second_moment` leaves free). So a
    parameter's signal-to-noise ratio per window is d/0.374.
  - A round's 230 game-sides hold about 56,000 decisions, about 110 of
    those windows (508 decisions each), so its batch's ratio is √110
    times that: 28 d.
  - Where noise leads, Adam moves a parameter by the learning rate times
    its batch's ratio. A round's move along the signal is then 28 × lr ×
    |d| = 916 lr: 0.0092 at 1e-5, **0.48 of `full8`'s move**. They are
    equal at 2.1e-5.
  - Its noise part: Adam's averaged gradient (β1 0.9) leaves about 0.23
    lr on each of the 13.0 million parameters that have a gradient, a
    norm of about 830 lr, about as long as the signal's.
- What this does not cover: d was read at `own2`, under the labels of the
  time and the 16-decision cut; the whole-game gradient's noise is not
  read; and Adam's first step moves every parameter by the full learning
  rate (a norm of 0.036, 1.9 times `full8`'s, mostly noise).

## What is measured

**The reading is a match** (`scripts/match_local.py --sampled-candidate`),
before the first round, after round 6 (an early look at the learning
rate) and after every 16th round (about four a day at the measured 23
minutes a round):

- the network samples at temperature 1 with no end_turn offset, as it
  trains; the reference `own2` plays its pinned decode (`raw:t1` against
  `raw:t0+eo-1.5`);
- 800 decisive games from seed 900,000, the same seeds every time, fp16
  serving, fitted on decisive games (`tools/elo_collect.py`).

The reading starts below zero: a sampling player is weaker than a
top-choice one (415 Elo for `own2`, about 140 by round 15,
`docs/status.md`). Its change over the run is what counts.

**It is not an adoption claim.** It mixes the weights and the decode. A
candidate for the reference needs its own PURE match at the reference's
decode (CLAUDE.md, "Strength claims").

**The number that decides.** After the match at round 160 (ten matches
past the first, not counting round 6's; about 20,500 games and 2.6 days):

- **the loop trains** if the mean of the matches at rounds 128, 144 and
  160 is above the first match by more than 3 standard errors of that
  difference;
- otherwise the result is "rejected: at 1e-5 the simple loop did not gain
  in 160 rounds", and what follows is the user's to decide.

The run goes on past round 160 either way, until a kill criterion or the
user's word.

For scale, the rounds it replaces gained about +0.008 in score for each
5,000-game round at argmax (`docs/status.md`).

**Logged every round, never a verdict:** the gradient's norm and the
update's, the value head's cross-entropy and squared error, the replay's
readings, the pass's rate and peak memory, the loss scale's overflows.

## Kill criteria

1. **Two matches in a row read more than 3 standard errors below the
   first** (the difference's standard error: the two matches' in
   quadrature). The run stops and reports.
2. **An exact check fails:** the pass did not train every logged decision
   of its game-sides, or its replay of the games is not the law that
   played (half the mean squared difference of the log probabilities
   above 1e-4).
3. **A gradient is not finite.** It cannot be applied; the step refuses.
4. **A display-driver reset** during a GPU tool (the card drives the
   display).
5. **A round past 1.5 times its estimate** is inspected (the 2026-09-05
   ruling); the tools' own cuts are 45 min for a round's games, 90 for
   its pass and 120 for a match.
6. The user's word, or a STOP file in the run's directory.

**The blow-up warning stops nothing** (user, 2026-11-17: "With a warning
logged if we detect blowup, in which case, we'll revisit it."). A line
goes to `warnings.log` when a round's gradient norm is more than 10 times
the median of the rounds before it (from the sixth round on), or when a
group's gradient needed a loss scale under 1.

## Measured before the launch

The whole-game pass was run on round 22's games (played by round 21's
network, `rounds_local\round_22\play\games_s00`) before anything else was
built on it.

**A first probe, 16 games** (32 game-sides, 7,878 decisions, groups of at
most 2,048 decisions):

- peak allocated memory 1,000 MB; no overflow at the loss scale 1,024
  over chains of up to 488 steps; every gradient finite;
- a time step costs about 180 to 200 ms whether it holds 4 rows or 8, so
  the rate follows the rows a step holds: 21.5 decisions a second at 3.9
  rows a step, 41.7 at 8.3;
- the replay's mean difference read 1.1e-4 and its second-order reading
  5.8e-6 (round 22's pass over 2.45 million decisions: 6.7e-6 and
  5.7e-6). The mean's sampling error at this size is of the limit's
  order, which is departure 1 below.

**The round-sized measurement, 128 games** (256 game-sides, 66,036
decisions, 10 groups of at most 32 game-sides and 8,192 decisions;
`wesnoth_runs\simple_loop_fit\full_8192\grad.json`):

- **It fits:** 2,796 MB allocated at the peak. The card held about 5.6 GB
  in all while the largest group ran, of its 8.
- **The rate is 60.2 decisions a second:** 1,102 s for the pass, against
  85 a second under the 16-decision cut. The longest game-sides are the
  slow ones: the first group (13 game-sides of up to 995 decisions) ran
  at 32 a second, the groups of 32 game-sides at 75 to 84.
- **No overflow** at the loss scale 1,024, and every gradient finite.
- **The replay:** the mean difference −7.8e-6 and the second-order
  reading 5.8e-6, against a limit of 1e-4.
- **The value head before any training:** cross-entropy 0.394, squared
  error against the result 0.529.
- **The gradient's norm** is 52.3 for the 256 game-sides and was 153.6
  for 32: it falls as one over the root of the game-sides, as noise
  does. The longest group's norm per game-side is 586, against 118 to
  291 for the others: 5% of the game-sides carry about 23% of the
  groups' squared norms. No group is 10 times the others.

**So a round takes about 23 minutes** (3 for its games, 18.5 for its
pass, the rest for the step and the tools' starts; the games' and the
step's parts are estimates until the first rounds are timed): about 62
rounds and 8,000 games a day, where the round's size was chosen at an
estimated 17 minutes. The size stays 128, the user's number to revise.

## Departures from the defaults stated to the user

These were settled while building, before the launch.

1. **The replay identity is held on its second-order reading** (half the
   mean squared difference of the log probabilities, at most 1e-4), not
   on the mean difference. Over one round's decisions the mean's sampling
   error is of the limit's order: it read 1.1e-4 on 7,878 decisions whose
   second-order reading was 5.8e-6. The mean is still logged.
2. **No precision floor is read in a round.** The default said "read once
   per run". Round 22's stands (4.0e-6 under float16 serving), and the
   limit is not lifted by it.
3. **An early match after round 6.** The learning rate is the least
   grounded number, and a first reading after 6 rounds costs one match.
4. **A group of the pass holds at most 8,192 decisions** as well as 32
   game-sides: the bound on the card's memory.
5. **The value head trains on every decision, a game without a winner at
   z = 0,** as that game's policy weight is 0 − v_t.
6. **Both players of a past-self game sample at temperature 1.** Only the
   current network's side is trained.
7. **A match every 16 rounds, not 24.** The default said "every 24 steps
   (about four times a day)". At the measured 23 minutes a round, 16
   keeps the four a day, and the kill criterion's two matches are about 6
   hours apart.
8. **From 2026-11-20 the run plays from `main`, in the main checkout, on
   the core of phase 39** (written 2026-11-20 13:52, before the stop that
   precedes it). The user asked for the sibling folders to go and chose to
   move the run out of its worktree rather than wait for it to stop.
   - **How:** a STOP file ends the run after its current tool; the wheel
     built from `main` goes into both venvs; the launch's command starts
     again from `...\wesnoth_ai`.
   - **What changes:** the code is `main` at 0.34.1 in place of 23e4dff8,
     the loop's own files being the same; the simulator takes a removed
     unit's id out of the uncovered list (0.33.2); games are recorded as
     format 5.
   - **What does not:** the configuration (`config.json`), the learning
     rate, the pool, the markers, the run's directory.
   - **The games already played** keep their rule: a record of format 4
     rebuilds with the uncovered list it was played with.
   - **The check:** the first pass after the restart must replay its
     games within the exact check's 1e-4. If it does not, the run stops
     there and goes back to the phase-38 wheel and its own worktree,
     which are kept until the check has passed.
9. **From round 465 the policy's weight leans on the later value
   estimates: λ = 0.99, fading by the decision** (written 2026-11-23,
   before the switch). The user, 2026-11-23: "How about we continue with
   λ = 0.99?" and, shown the readings on the logged games, "Alright, do
   it." It has its own registration, with its deciding number and kill
   criteria: `docs/lambda_prereg_20261123.md`.
   - **What changes:** in the pass, the weight z − v_t becomes the sum
     over k >= 0 of 0.99^k (v_{t+k+1} − v_{t+k}), the estimate after a
     side's last decision being its result z. It is generalised advantage
     estimation with no discount and the result as the only reward; at
     λ = 1 it is z − v_t.
   - **What does not:** the value head's training on z, the learning
     rate, the optimizer's state, the games, the pool, the matches, this
     document's kill criteria, `config.json`.
   - **How:** a STOP file while the match at round 464 plays; the
     launch's command again with `--lam 0.99`.
10. **From round 545 a unit attacks only an enemy on a hex that touches
    its own, and the network reads 232 more numbers of each unit**
    (written 2026-11-25 00:30, before the switch). The user, 2026-11-24,
    on `docs/input_facts_design_20261124.md`: "Alright, remove attack
    from a distance. For the rest approved." and "Continue training after
    the network has gotten its improved visibility. [...] No special
    learning rate". It has its own registration, with its deciding
    numbers and kill criteria: `docs/input_facts_prereg_20261125.md`.
    - **What changes:** the legal actions hold no attack on an enemy the
      unit is not next to, for every player; round 544's network gains a
      projection of the new numbers, at zero, so it is the same player at
      the switch; the code is the branch `feature/input-facts` in its own
      worktree (`C:\Users\momom2\wesnoth_worktrees\input-facts`), not
      merged into `main`, on the core of phase 40; games are recorded as
      format 6 at observation epoch 12.
    - **What does not:** the learning rate and the optimizer (whose state
      carries over), λ = 0.99, the games, the pool, the matches,
      `config.json`, the run's directory, this document's kill criteria.
    - **The games already played** keep their rule: a record of format 5
      rebuilds as it was played. Its attacks ordered from a distance are
      not legal under today's masks, so the pass no longer replays a
      round before 545 (`tools/pg_positions.py`).
    - **How:** a STOP file while the match at round 544 plays; the
      branch's wheel into both venvs; round 544's checkpoint and
      optimizer state widened in place, the originals kept beside them
      as `pi.rows1.pt` and `adam.rows1.pt`; the launch's command from the
      worktree, with `--lam 0.99`.
    - **The checks:** the same network plays the match of round 544 on
      both sides of the switch, and the first pass after it must replay
      its games within the exact check's 1e-4.
11. **From round 609 the games follow four more of a player's rules and
    the weapon's score reads its target** (registered 2026-11-25 in
    `docs/audit_fixes_prereg_20261125.md`, before the switch; entered
    here after it, the same evening). The user, 2026-11-25, on
    `docs/blindspot_audit_20261125.md`: "Gap 3 absolutely needs to be
    fixed.", "Stopping moves when an enemy comes into view: Do it.", "The
    network shouldn't be told the enemy's faction from the first
    decision", and on the advancement proposal, "Otherwise, approved."
    That registration holds the deciding number and the kill criteria.
    - **What changes:** a move under fog stops where it brings an enemy
      into view; a game is set up as two Random picks, so the enemy's
      faction is narrowed by the units seen; a unit that levels up on its
      own side's turn with several types to become is the side's choice;
      round 608's network gains the weapon pointer, its keys at zero, so
      it scores as before at the switch. The first three hold for every
      player of a game. The code is the branch
      `feature/advancement-choice` in its own worktree
      (`C:\Users\momom2\wesnoth_worktrees\advancement`), not merged into
      `main` at the switch (merged on 2026-11-26, at 0.37.0 and 0.38.0),
      on the core of phase 42; games are recorded as format 8 at
      observation epoch 14.
    - **What does not:** the learning rate and the optimizer (whose state
      carries over), λ = 0.99, the number of games, the pool, the
      matches' form, `config.json`, the run's directory, this document's
      kill criteria.
    - **The games already played** keep their rules: a record of format 6
      rebuilds without the sighting stop and without the asking, which
      are fields of the record from formats 7 and 8.
    - **The matches do not chain across it:** both players' rules
      changed. The network of round 608 read +161.7 ± 13.6 before and
      +183.7 ± 14.0 after.
    - **How:** a STOP file while the match at round 608 plays; the GPU
      checks and the switch match from the branch's wheel in an overlay
      folder; the wheel into both venvs; round 608's checkpoint and
      optimizer state given the pointer in place, the originals kept
      beside them as `pi.nopointer.pt` and `adam.nopointer.pt`; the
      launch's command from the worktree, with `--lam 0.99`.
12. **From 2026-12-03 the run plays from the main checkout again**
    (written 2026-12-03 23:38, before the relaunch that makes it). The
    user stopped the run on 2026-12-01 ("Interrupt training.") and said
    "Continue training." on 2026-12-03. The move back was owed since the
    merges of 2026-11-26, at a stop.
    - **What changes:** the code is `main` at 0.38.20 in place of the
      worktree's bec71da6. Outside records, tests and the version line
      the two differ by one fix: the masks built in Python know a unit
      that waits for its advancement (`action_sampler._advance_wait`,
      0.38.18). The run's games are served the core's masks, which
      already had it. The records' `code_version` reads `main`'s from
      here.
    - **What does not:** the learning rate and the optimizer (whose
      state carries over), λ = 0.99, the games, the pool, the matches,
      `config.json`, the run's directory, the wheel in both venvs (phase
      42; `tools/kernel_status.py` reads "current" on `main`), this
      document's kill criteria.
    - **Round 997 is played across the two:** its 102 self games were
      played from the worktree on 2026-12-01; its games against a past
      self, its pass and its step run from `main`.
    - **The gate:** CI is green on `main` at 03a7862c, both tiers. The
      commit that holds this departure adds records and the version line
      to it.
    - **How:** the STOP file is deleted; the launch's command, with
      `--lam 0.99`, starts from `...\projects\wesnoth_ai`
      (`wesnoth_runs\tools\relaunch_main.ps1`), hidden window as before.
    - **The check:** the passes of round 997 and of round 998, the first
      played whole from `main`, must replay their games within the exact
      check's 1e-4. If one does not, the run stops by itself (kill
      criterion 2) and starts again from the worktree, which is kept
      with its branch until both have passed.
    - **From here a change to `main` reaches the run at its next tool.**
      Records and documents go there freely. A merge that changes the
      loop's tools or the simulator is a change to this run, so a
      numbered departure comes first.
13. **Rounds 1028 to 1040 are played with the unit rows of version 3,
    from a worktree pinned at one commit, and the run stops again after
    them** (written 2026-12-07, before the switch). The user stopped the
    run after round 1027 ("Interrupt training in the meantime.",
    2026-12-04). On 2026-12-07, asked whether the +195.6 series carries
    over the inputs' change of 0.39.0 or today's network should be
    matched under it, they answered: "Train the network a little bit to
    learn the change."
    - **"A little bit" is read as 13 rounds,** to the loop's next match
      at round 1040: about 5 hours of the card. That reading is mine,
      and the user is told it. Nothing is played after round 1040
      without their word: the chain writes a STOP file again.
    - **What changes:**
      - The code is `main` at 0.44.1: core phase 44, observation epoch
        15, records of format 9. An advancement option is shown as the
        unit it would become and marked by one more column, and a unit
        that advances gains its new type's must-have traits (0.39.0).
      - Round 1027's network and optimizer state are widened
        (`tools/widen_unit_rows.py`, 0.42.0): the added projection
        gains one column of zeros, and so do its two moments in the
        optimizer state. Where no unit waits for its side's choice the
        network computes what it computed.
      - Round 1028 is played again from its seeds. The stop of
        2026-12-04 came inside it, after its 102 games against the
        current self: they were played on the old code by the network
        before the widening, and are kept in
        `switch_rows3\round_1028_played_on_rows2`.
      - The run plays from
        `C:\Users\momom2\wesnoth_runs\worktrees\run-20261207`, a
        worktree of `main` pinned at the commit that holds this
        departure, so that a later merge into `main` does not reach it
        (departure 12's last point). The wheel in both venvs is that
        commit's (phase 44).
      - A tool does not start, and one in flight is stopped and run
        again later, while the user's programs use 25% of a GPU engine
        or hold 2,600 MB of the card's memory (`--yield-gpu 25
        --yield-gpu-mb 2600`, 0.44.0). The run had no such rule before:
        the user said when they wanted the card. On 2026-12-07 two
        programs of theirs held 4.4 GB of it at 5% of an engine. The
        2,600 MB is what leaves the larger network's pass its 5 GB. The
        25% is my choice, between browsing (single digits) and a game
        (most of an engine), with no measurement of video playback
        behind it: each stop is logged with the program's share, and
        the number is revised from that log.
    - **What does not:** the learning rate and the optimizer (its state
      carries over, widened), λ = 0.99, the games, the pool (round 1027
      is not a member), the matches' form, `config.json`, the run's
      directory, this document's kill criteria.
    - **Measured:**
      1. The switch match: the widened network on the new code, before
         any round, in the loop's form (800 decisive games), in
         `switch_rows3\match`. No match was played at round 1027, so it
         is read against the series: +195.6 ± 2.8 over the 26 matches
         of rounds 624 to 1024, one match's standard error 14.4.
      2. Every round, as before: the exact check, the norms, the value
         head's cross-entropy.
      3. The match at round 1040.
      4. The new column's weights at round 1040 (root mean square and
         largest size), beside the projection's other columns.
    - **The numbers that decide:**
      - **The gate.** The switch match below +152.4 (the series less 3
        standard errors of one match): the widening or the new code
        changed the player. No round starts and nothing is taught on
        that code until it is explained. Round 1027's own files stay
        beside the widened ones (`pi.rows2.pt`, `adam.rows2.pt`).
      - **The level under the new inputs** is the mean of the switch
        match and round 1040's, against the series, with the standard
        error of the difference, 10.56. Within 2 of them (+174.5 to
        +216.7) the series carries over: the level is +195.6 and the
        larger network's threshold stays +167. Outside, the level is
        that mean, and the threshold is it less two standard errors of
        one match (28.8), the rule that gave +167.
    - **What 13 rounds cannot show:** whether the network has learned
      to use the new column or chooses its advancements better. At 1e-5
      a step the column's weights move at most about 4e-4 in 13 steps,
      and the column is read only on advancement options. The rounds
      show that the loop runs under the new inputs, and they give the
      level its reading at the new epoch.
    - **Kill criteria:** the gate above, and the loop's own, unchanged.
    - **How:** `training/metrics/large_network_20261204/chain_20261207.py`,
      started detached from the worktree. It runs the RX 6600's kernel
      tests, sets round 1028's old games aside, keeps round 1027's
      files as `pi.rows2.pt` and `adam.rows2.pt` and widens them in
      place, plays the switch match,
      deletes the STOP file of 2026-12-04, runs the launch's command
      with `--lam 0.99 --max-rounds 1040` and the two yield flags, and
      writes a STOP file again when round 1040's match is done. The
      teaching of the larger network follows in the same chain
      (`docs/large_network_prereg_20261204.md`, step 5).
    - **Launched on 2026-12-07 at 12:37:02** from the worktree at
      45107f58 (`main` at 0.44.1, CI run 47809128673 green). The chain's
      first line: "1_kernel_tests: not started, the GPU is the user's
      (other programs hold 4,859 MB of the card's memory): waiting". No
      file of the run is changed until the card is free.
    - **Read so far (written 2026-12-08):**
      - The chain waited from 12:37 to 16:51 on 2026-12-07, while the
        user's programs held 4.9 GB of the card, rising to 6.9 GB.
      - **The RX 6600's kernel tests pass** (17:01, 43 tests in 20 s).
      - **The switch match reads +199.9 ± 14.4 Elo** (608 of 800
        decisive games, 17:02 to 17:15): above the gate of +152.4, and
        0.3 standard errors of one match from the series' +195.6. The
        widening and the new code did not change the player.
      - Rounds 1028 to 1030 (17:15 to 18:24), every pass with its exact
        check:

        | Round | Decisions | Gradient norm | Update norm | Value CE | Play | Pass |
        |---|---|---|---|---|---|---|
        | 1028 | 60,780 | 62.33 | 0.007593 | 0.3649 | 255 s | 1,285 s |
        | 1029 | 66,829 | 60.80 | 0.007721 | 0.4417 | 231 s | 1,140 s |
        | 1030 | 58,774 | 71.79 | 0.007908 | 0.3678 | 215 s | 990 s |

      - Round 1031's games were played, and its pass was stopped at
        18:34 and held back to the log's last line at 20:47 (departure
        14 says why). The machine then went down without a clean
        shutdown and started again at 21:48, which ended the chain
        (read on 2026-12-08: System event 41 with no bugcheck code and
        no power-button press, so a power cut, a freeze or a reset; the
        pass was still waiting, so no part of the run was on the card).
        The chain was started again on 2026-12-08 at 13:41, and the
        pass was stopped again at 13:44.
    - **Read on 2026-12-08, at the level of departure 14** (from
      14:00): rounds 1031 to 1040, every pass within its replay check's
      limit (a half mean square of 8.0 to 8.8 × 10⁻⁶ against 10⁻⁴). No
      part waited for the card.

      | Round | Decisions | Gradient norm | Update norm | Value CE | Play | Pass |
      |---|---|---|---|---|---|---|
      | 1031 | 57,403 | 49.09 | 0.007861 | 0.3752 | (2026-12-07) | 894 s |
      | 1032 | 57,064 | 43.82 | 0.007911 | 0.4011 | (two starts) | (two starts) |
      | 1033 | 62,050 | 47.46 | 0.007918 | 0.4138 | 232 s | 992 s |
      | 1034 | 62,577 | 45.91 | 0.007949 | 0.4032 | 234 s | 1,018 s |
      | 1035 | 59,557 | 63.35 | 0.007832 | 0.3287 | 216 s | 940 s |
      | 1036 | 60,197 | 38.58 | 0.007797 | 0.3947 | 218 s | 924 s |
      | 1037 | 65,273 | 44.52 | 0.007811 | 0.3844 | 227 s | 1,063 s |
      | 1038 | 64,754 | 44.56 | 0.007787 | 0.4041 | (two starts) | (two starts) |
      | 1039 | 60,330 | 64.50 | 0.007903 | 0.4257 | 206 s | 909 s |
      | 1040 | 57,290 | 46.79 | 0.007784 | 0.3575 | 200 s | 817 s |

      A round's line gives the time of the parts its own start ran, so
      a round split by a stop reads 0 s there. Round 1031's games were
      played the day before. Round 1032 was split by the stop of 14:34
      that moved the chain to the commit of step 7
      (`docs/large_network_prereg_20261204.md`). Round 1038 was split
      at 16:38 by the trial of the task that starts the chain again
      after a restart of the machine (`docs/status.md`): the loop was
      stopped between its pass and its step, and the task started the
      chain one second later. Nothing registered changed in either
      stop.
    - **The result (2026-12-08, 17:27): the loop runs under the new
      inputs, and the level did not move.**
      - The 13 rounds are played, and no kill criterion was met.
      - **The match at round 1040 reads +209.6 ± 14.6 Elo** (616 of 800
        decisive games, none without a result; 17:14 to 17:27).
      - **The level under the new inputs:** the two matches' mean is
        +204.8, against the series' +195.6. That is 0.9 standard errors
        of the difference (10.56) above it, inside +174.5 to +216.7, so
        the series carries over: the level is +195.6. No gain is read:
        two matches cannot tell 9 Elo from chance. The threshold this
        level was to restate no longer exists
        (`docs/large_network_prereg_20261204.md`, departure 3).
      - **The new column's weights at round 1040:** root mean square
        1.310e-4, largest 3.162e-4. The projection's other 232 columns:
        root mean square 2.414e-4, largest 9.889e-4. The column started
        at zero, and its largest weight is under the 4e-4 that 13 steps
        allow. So it receives a gradient. As registered, this does not
        say that the advancement choice is learned.
      - **The loop is stopped again:** a STOP file stands in its folder
        since 17:27. Nothing beyond round 1040 is played without the
        user's word.
14. **The card's memory level for the loop's parts goes from 2,600 MB
    to 4,000 MB** (written 2026-12-08, before it takes effect).
    - **What happened.** Round 1031's pass was stopped on 2026-12-07 at
      18:34 because other programs held 2,846 MB of the card, and it
      then waited for 2 hours 13 minutes while they held 2,626 to 2,662
      MB: 26 to 62 MB over the level. On 2026-12-08 it was stopped
      again 3 minutes after its start, at 2,682 MB. Read that day,
      those programs are the desktop's ordinary ones (the window
      manager, a browser, chat programs, a game launcher's helper) and
      a game at rest that holds 0.1 GB; none used 1% of an engine. Who
      held the memory on 2026-12-07 was not recorded: the log gives the
      sum.
    - **Why the level was wrong.** 2,600 MB is what leaves the larger
      network's pass its 5 GB, and departure 13 applied it to every
      part. The loop's pass holds far less: 1,796 MB, read on
      2026-12-08 while round 1031's pass ran.
    - **The new level** is 4,000 MB for the loop's rounds and matches.
      It leaves them 4,176 MB of the card's 8,176, over twice that
      reading. The level on the card's time (25% of an engine) is
      unchanged.
    - **What it costs if it is wrong:** a part that runs beside more
      than the card holds is pushed into shared memory and runs
      several times slower. The pass's time is in every round's line
      (990 to 1,285 s in rounds 1028 to 1030), so a slow round shows.
    - Nothing else changes. The chain is stopped between two tools and
      started again from the worktree moved to the commit that holds
      this departure.

## The launch

- **The code:** `feature/simple-loop` at 23e4dff8, not merged into
  `main` (that is the user's call). The run executes from the detached
  worktree `..\wesnoth_ai-run-simple` at that commit.
- **In place of CI** (nothing can be pushed: no GitHub credentials are
  stored on the desktop): the full suite on the desktop at 23e4dff8, both
  tiers (`pytest -m ""`): 2,262 passed, 139 skipped, none failed, in
  2,103.97 s. Ruff is clean.
- **A two-round smoke of the real tools** (`wesnoth_runs\simple_loop_smoke`:
  16 games a round, matches of 16 games): every tool ran in order. Round
  2's pass replayed the games the stepped network played (second-order
  reading 4.9e-6). The first Adam step's update norm read 0.0357, the
  0.036 worked out above.
- **The command,** from the run worktree, started detached through WMI:

      set HIP_VISIBLE_DEVICES=1
      <.venv>\python.exe -u scripts\simple_loop_local.py --out C:\Users\momom2\wesnoth_runs\simple_loop
          --start C:\Users\momom2\wesnoth_runs\rounds_local\round_22\pi.pt --lr 1e-5 --early-match 6
          --python C:\Users\momom2\venvs\wesnoth_rocm\Scripts\python.exe --tools-python <.venv>\python.exe
          --keep-awake

  The same command again resumes the run from its markers. Its console
  goes to `wesnoth_runs\simple_loop.console.log`. Since 2026-11-19 the
  WMI call also hides the console window (`ShowWindow = 0`): the visible
  one could be closed, which ends the run (Results, "The likely cause of
  both").
- **Since 2026-11-20 13:54 the run starts from the main checkout**
  (`...\projects\wesnoth_ai`, departure 8), with the same command and the
  hidden window. The worktree `..\wesnoth_ai-run-simple` is deleted. Both
  venvs (`.venv` and `venvs\wesnoth_rocm`) hold the wheel built from
  `main`, phase 39.
- **Since 2026-11-23 23:58:47 the command carries `--lam 0.99`**
  (departure 9), after `--lr 1e-5`. The runner's default is 1, so a
  restart without it would go back to λ = 1.
- **From 2026-11-25 to 2026-12-01 the run started from a worktree**
  (`wesnoth_worktrees\input-facts`, then `wesnoth_worktrees\advancement`;
  departures 10 and 11). **Since 2026-12-03 it starts from the main
  checkout again** (departure 12), with the same command:
  `wesnoth_runs\tools\relaunch_main.ps1`.
- **To stop it:** a file named STOP in `wesnoth_runs\simple_loop`.
- **Started 2026-11-17 16:33:49** (the launching `cmd.exe` is pid
  27620). The match at step 0 was playing two minutes later, 43 games
  in.

## Results

Filled in as the run goes.

**Stopped on the user's word** (2026-12-01, kill criterion 6; the user:
"Interrupt training."). A STOP file was written at 10:57:48, three
seconds after round 997's self games began. The runner logged "STOPPED:
STOP found before round 997 games (past)" at 11:00:10 and ended, with no
process left. Round 996 is the last finished round. Round 997 holds its
102 self games and its drawn past self, with no marker. The matches from
round 624 on are in `docs/audit_fixes_prereg_20261125.md`; the last,
after round 992, reads +197.6 ± 14.3. The STOP file is left in place: a
relaunch waits for the user's word.

**Relaunched from the main checkout** (2026-12-03, departure 12; the
user: "Continue training."). The departure was committed at 23:38:00
(46859341), the STOP file deleted, and the launch's command started from
`...\projects\wesnoth_ai` at 23:38:39 (the launching `cmd.exe` is pid
16656; code 46859341). Round 997 took up from its markers: the tool for
its self games returned in 11 s with the 102 games of 2026-12-01 kept,
and its games against a past self began at 23:38:50.

- **The check passed.** Round 997's pass (2026-12-03 23:55:35) replays
  its games within 8.0e-6 and round 998's (2026-12-04 00:13:30) within
  7.8e-6, against the check's 1e-4 and round 996's 7.5e-6. Round 997's
  self games were played by the worktree's code on 2026-12-01 and
  replayed by `main`'s, so the two codes compute the same law. No
  warning, no refusal, and every gradient is finite.
- **Both rounds' gradients are large, by the value head's part:** 99.2
  and 81.1 (the value head's 91.7 and 72.2), where the rounds of spans
  961 to 992 read 42 to 85 (13 to 76). The value head's cross-entropy
  on their games is 0.466 and 0.440, at the top of what a round reads
  (0.34 to 0.47 over those spans). The updates' norms are ordinary
  (0.0075). Two rounds; the rounds to the next match say whether it is
  more than two hard rounds.
- **It was two hard rounds** (read with the match after round 1008,
  2026-12-04). Rounds 999 to 1008 read 41.6 to 64.5 (the value head's
  16.9 to 51.7), and the sixteen rounds 993 to 1008 average 40.7 for the
  value head, where the sixteen before read 41.3. Round 997's 91.7 is
  the fourth largest of the 544 rounds that record it (465 to 1008).
  That match, the first played from the main checkout, reads +188.3 ±
  14.1, inside the scatter of the twenty-four before it
  (`docs/audit_fixes_prereg_20261125.md`, "Match 25").
- **The console marks a tool `+dirty` when it starts while a match's
  records are being written.** Round 1009's games against a past self
  and its pass (2026-12-04 03:43 and 03:44) read `a6a720f1+dirty`: the
  readings of match 25 had rewritten two tracked outputs under
  `training/metrics/`, committed at 03:45 with the records (bdcbf616).
  The mark means that a tracked file differs from the commit
  (`scripts/local_machine.py`, `code_version`); no code differed. It
  will recur at each match while the run plays from the main checkout.
- The worktree is no longer the fallback. Round 998's games carry
  `code_version` 0.38.21. It was removed on 2026-12-04 with the three
  other worktrees, on the user's word ("Yes, remove them"); a relaunch
  is `relaunch_main.ps1` alone.

**Stopped on the user's word** (2026-12-04, kill criterion 6; the user:
"Interrupt training in the meantime.", while six weaknesses they saw in
a self-play game are diagnosed). A STOP file was written at 10:16:33,
100 seconds after round 1028's self games began. The runner logged
"STOPPED: STOP found before round 1028 games (past)" at 10:24:50 and
ended, with no process left. Round 1027 is the last finished round
(10:14:53). Round 1028 holds its 102 self games, with no marker. Those
games took ten minutes, where round 1027's whole play took 223 s.
Beside them ran the user's own Wesnoth (open from 09:55), a one-minute
CPU test and a live game against the default AI (10:19 to 10:22); which
of them slowed the games was not separated. The last match, after
round 1024, reads +203.5 ± 14.4. The STOP file is left in place: a
relaunch waits for the user's word.

**Matches** (the sampling network against `own2` at its pinned decode,
800 decisive games each, fp16 serving):

| After round | Elo | Wins of 800 | Read |
|---|---|---|---|
| 0, the start network | +39.2 ± 12.4 | 445 | 2026-11-17 16:47 |
| 6 | +49.8 ± 12.4 | 457 | 2026-11-17 18:43 |
| 16 | +48.0 ± 12.4 | 455 | 2026-11-17 22:07 |
| 32 | +84.0 ± 12.6 | 495 | 2026-11-18 03:18 |
| 48 | +78.5 ± 12.6 | 489 | 2026-11-18 08:11 |
| 64 | +89.5 ± 12.7 | 501 | 2026-11-18 13:15 |
| 80 | +87.7 ± 12.7 | 499 | 2026-11-18 18:36 |
| 96 | +97.0 ± 12.8 | 509 | 2026-11-18 23:25 |
| 112 | +93.3 ± 12.7 | 505 | 2026-11-19 04:31 |
| 128 | +107.4 ± 12.9 | 520 | 2026-11-19 09:30 |
| 144 | +134.8 ± 13.2 | 548 | 2026-11-19 17:52 |
| 160 | +119.9 ± 13.0 | 533 | 2026-11-19 22:56 |
| 176 | +124.8 ± 13.1 | 538 | 2026-11-20 03:34 |
| 192 | +104.5 ± 12.8 | 517 | 2026-11-20 08:01 |
| 208 | +92.3 ± 12.7 | 504 | 2026-11-20 12:41 |
| 224 | +123.8 ± 13.1 | 537 | 2026-11-20 17:50 |
| 240 | +153.2 ± 13.5 | 566 | 2026-11-20 22:51 |
| 256 | +146.0 ± 13.4 | 559 | 2026-11-21 03:47 |
| 272 | +150.1 ± 13.4 | 563 | 2026-11-21 08:33 |
| 288 | +150.1 ± 13.4 | 563 | 2026-11-21 13:41 |
| 304 | +142.9 ± 13.3 | 556 | 2026-11-21 18:43 |
| 320 | +159.6 ± 13.6 | 572 | 2026-11-21 23:59 |
| 336 | +167.1 ± 13.7 | 579 | 2026-11-22 04:59 |
| 352 | +143.9 ± 13.3 | 557 | 2026-11-22 10:17 |
| 368 | +144.9 ± 13.4 | 558 | 2026-11-22 15:23 |
| 384 | +159.6 ± 13.6 | 572 | 2026-11-22 20:48 |
| 400 | +157.4 ± 13.6 | 570 | 2026-11-23 02:17 |
| 416 | +161.7 ± 13.6 | 574 | 2026-11-23 07:25 |
| 432 | +151.1 ± 13.5 | 564 | 2026-11-23 12:35 |
| 448 | +152.2 ± 13.5 | 565 | 2026-11-23 18:09 |
| 464 | +148.0 ± 13.4 | 561 | 2026-11-23 23:58 |

Round 464's is the last match at λ = 1. From round 465 the run plays at
λ = 0.99 (departure 9), and its matches from round 480 on are read in
`docs/lambda_prereg_20261123.md`.

**The verdict: the loop trains.** The matches at rounds 128, 144 and 160
average +120.7 ± 7.5 Elo. The first match read +39.2 ± 12.4. The
difference is +81.5 ± 14.5, which is 5.6 standard errors of that
difference, against the registered 3.
- The standard errors treat the four matches as independent.
- Round 160 reads 14.9 ± 18.5 under round 144: no change between the two
  is read.
- This is the registered reading and no more: the candidate samples and
  the reference plays its pinned decode, so it is not an adoption claim.
- What follows is the user's to decide. The run goes on meanwhile, as
  registered.

**Since the verdict the readings have not risen** (to round 208,
2026-11-20 12:41). None of what follows was registered.
- Rounds 176, 192 and 208 average +107.2 ± 7.4. That is −13.5 ± 10.6
  against rounds 128 to 160, and +68.0 ± 14.4 over the start.
- Each of the three reads lower than the one before. Round 208 is
  42.4 ± 18.3 under round 144, the highest reading; a comparison that
  starts at the highest reading overstates a fall.
- A line through the six matches from round 128 falls 0.29 ± 0.19 Elo a
  round. Through the twelve from round 32 it rises 0.19 ± 0.07.
- No kill criterion is met. Criterion 1 is two matches in a row more than
  3 standard errors under the first, and round 208 is 53.1 ± 17.7 over
  it.
- The gradient's norm has crept up meanwhile: its median is 70.3 over
  rounds 129 to 160, 77.7 over rounds 161 to 192 and 81.7 over rounds 193
  to 209. The update's norm went from 0.01016 to 0.01058. No warning is
  logged.

**The fall did not go on** (to round 240, 2026-11-20 22:51). Not
registered either.
- Rounds 224 and 240 read +123.8 ± 13.1 and +153.2 ± 13.5. Round 240 is
  the highest reading of the run, +114.0 ± 18.3 over the start.
- Rounds 208, 224 and 240 average +123.1 ± 7.6: +2.4 ± 10.7 against
  rounds 128 to 160, and +83.9 ± 14.5 over the start.
- A line through the eight matches from round 128 rises 0.11 ± 0.13 Elo a
  round; through the fourteen from round 32, 0.24 ± 0.05.
- So the three falling readings of rounds 176 to 208 were within what
  matches of 800 do by chance, as the block comparison said at the time.
  What the matches support is a gain that has slowed since round 128,
  not a fall and not a stall.

**The level has stepped up and held** (to round 416, 2026-11-23 07:25).
Not registered either.
- The twelve matches of rounds 240 to 416 average +153.0 ± 3.9. The seven
  of rounds 128 to 224 average +115.4 ± 4.9. The difference is +37.7 ±
  6.3, and the later block is +113.8 ± 13.0 over the start.
- A line through the nineteen matches from round 128 rises 0.18 ± 0.04
  Elo a round. Through the twelve from round 240 it rises 0.05 ± 0.07:
  within that block no rise is read.
- No match since round 240 reads under +142.9. The lowest of the twelve
  is 103.7 ± 18.2 over the start.
- The gradient's norm has a median of 70.8 over rounds 385 to 416 and the
  update's norm 0.0097. The value head's cross-entropy is 0.41, as it was
  in rounds 1 to 32 (0.40). A round takes 188 s of play and 937 s of pass
  (medians), against 194 s and 877 s in rounds 1 to 32: a game-side now
  has 256 decisions against 247.
- The run was alive in round 425 at 10:13 on 2026-11-23.

**To round 448** (2026-11-23 18:09): the readings departure 9 was
registered on. Not registered either.
- Rounds 432 and 448 read +151.1 ± 13.5 and +152.2 ± 13.5. The fourteen
  matches of rounds 240 to 448 average +152.8 ± 3.6, and a line through
  them rises 0.03 ± 0.06 Elo a round. A line through the twenty-one from
  round 128 rises 0.16 ± 0.03.
- The fourteen scatter by 7.3 Elo around their mean, where each one's
  standard error is 13.5. Every match plays the same seeds, which would
  explain it.
- Over rounds 388 to 451 the medians are 69.9 for the gradient's norm,
  0.0095 for the update's norm and 0.41 for the value head's
  cross-entropy. The value head's group holds 43% of the squared gradient
  Adam has averaged (round 451's state); it held 48% at round 76.
- No round of 388 to 451 holds a refused decision.
- The runner's log labels round 426's games against a past self and its
  pass "code 34b3a43f+dirty". The working tree then held the uncommitted
  records of 50b3547c (10:22): documents, a metrics script with its
  outputs, and at most the version string. None of the loop's tools was
  among them.
- The code of departure 9 is in `main` since 0.35.0 (`--lam`, 1 by
  default). From that merge on the run's passes record the weights' mean
  square and the gradient's norm per group of parameters, still at λ = 1.

**To round 464, the last at λ = 1** (2026-11-23 23:58). Not registered
either.
- Round 464 read +148.0 ± 13.4. The fifteen matches of rounds 240 to 464
  average +152.5 ± 3.5, scatter by 7.2 around their mean, and a line
  through them rises 0.02 ± 0.05 Elo a round. A line through the
  twenty-two from round 128 rises 0.14 ± 0.03.
- The eleven rounds whose passes record the gradient's parts (454 to 464)
  read, as medians: the policy's part 57.0, the value head's 30.4, the
  whole 68.2. The value head holds 23% of a round's squared gradient (4%
  to 39%). The 43% above is Adam's average over the whole run, not the
  present share.
- The run stopped on a STOP file after that match and started again at
  23:58:47 with `--lam 0.99`. Round 465 checked out
  (`docs/lambda_prereg_20261123.md`, Results).

**A pause for a match at the reference's decode** (2026-11-20, the
user's approval; `docs/loop_pure_match_prereg_20261120.md`). The run was
stopped from 15:13:20 to 15:26:28, between round 216's pass and its
step. Round 208's network read +152.2 ± 13.5 Elo over `own2` there,
+37.5 ± 15.0 over the start network's reading at that decode.

**The move to `main`** (departure 8, 2026-11-20).
- A STOP file was written at 13:53:11. The run ended at 13:54:12, after
  round 212's pass and before its step.
- The wheel built from `main` (phase 39, its source hash `main`'s) was
  installed in both venvs. The phase-38 packages are kept in
  `%USERPROFILE%\.cargo-target\backup-phase38`.
- The launch's command was started from the main checkout at 13:54:41,
  at 8f7b5f4c. It took up round 212's step from the markers.
- **The check passed.** Round 213 is the first played and passed on
  `main`: 230 game-sides, 56,868 decisions, the replay within 4.8e-6
  against the check's 1e-4, a gradient norm of 80.3, an update norm of
  0.01027, 2.84 GB at the pass's peak, no warning. Its pass took 1,134 s
  because its first group ran twice after a loss-scale overflow; the
  other groups ran at the usual rate.
- The stop fell between round 212's pass and its step, so no game played
  on one core was passed on the other.
- The pause was 29 seconds, with round 212's row in `progress.jsonl`
  reading 0 s for its play and its pass, which the restart did not rerun.
- The run's worktree was deleted at 14:17, once the check had passed.

- **No change is read after 16 rounds:** round 16 is +8.8 ± 17.5 over the
  start, and round 6 was +10.6 ± 17.5.
- **Rounds 32 to 64 read above the start:** +44.8 ± 17.7 at round 32,
  +39.3 ± 17.6 at round 48 and +50.3 ± 17.7 at round 64. The three
  together average +84.0 ± 7.3, which is +44.8 ± 14.3 over the start.
  That average was not registered: the verdict stays the one in "What is
  measured", read after round 160.
- **The gain goes on past round 64:** round 128 is +68.2 ± 17.8 over the
  start. A straight line through the ten matches rises 0.48 ± 0.09 Elo a
  round; through the seven from round 32 on it rises 0.24 ± 0.15. Neither
  fit was registered.
- **Round 144 is +95.6 ± 18.1 over the start,** and +27.4 ± 18.5 over
  round 128.
- **Rounds 77 to 138** (to 2026-11-19 12:22) changed nothing in the run's
  ranges below: no warning, 19 loss-scale overflows in all, the replay's
  mean difference within 3.5e-5, 19.1 minutes a round over the 138.
  Round 97 drew the current network as its past self. The update's norm
  has crept from 0.0091 (rounds 33 to 64) to 0.0102 (rounds 129 to 138).
- **The run was down from about 12:38 to 16:03:59 on 2026-11-19,** 3 h
  26 min. Its last line is round 139's pass at 12:37:43 (group 4 of 9);
  the next group never logged. The runner and its tools ended together
  with no error line, no traceback in the console log and no STOP file.
  What ended them is not established: the machine did not restart or
  sign out (up since 2026-11-12), the System and Application logs hold
  nothing between 12:30 and 12:50, and no other session was active then.
  It was found at 15:58 and relaunched with the launch's command; it
  resumed at round 139's pass, on the games already played. The verdict
  after round 160 moves to about 23:30.
- **It went down again at about 18:04 that day,** in round 145's pass
  (last line 18:04:06, group 4 of 9), the same way: every process gone, no
  error line. It was found at 18:05:47 and relaunched at 18:06:36, and
  round 145's pass was redone. The verdict moves to about 23:40.
- **The likely cause of both: the run's console window was closed.** A
  process started through WMI gets a visible console window on the
  desktop: a blank black window titled `C:\WINDOWS\SYSTEM32\cmd.exe`,
  since the run's output goes to a file. Closing that window ends every
  process attached to it, with no message, which is what the logs show.
  - Both times the user had just come back to the machine: their message
    of 12:40:40 follows the run's last line by three minutes, and a
    Command Prompt was opened from the Start menu at 18:04:17, 11 s after
    the run's last line.
  - The user, 2026-11-19 at about 21:03: "I did close a blank console."
    They did not say which of the two times, so that it explains both
    stays a reading.
  - Ruled out for 18:04: a tool call of a Claude Code session (the
    transcripts under `.claude\projects` hold none between 18:02 and
    18:05:42), a restart, and the System, Application and Defender logs,
    which hold nothing between 17:58 and 18:07.
  - The window is hidden since 18:12:40 (`ShowWindow`, on the live run).
    A relaunch passes `ProcessStartupInformation` with `ShowWindow = 0`
    to `Win32_Process.Create`: checked, such a process has no window.
- **A reading of the run's state at 12:40 that day was wrong:** "round 139
  is in its pass" was read from the log's last line, with no check that
  the process lived. A run's health is read from its processes and the
  age of its last line.
- **The first reading is above zero,** where "What is measured" expected
  it below. Sampling with no offset costs the start network 75.5 ± 14.0
  Elo (+114.7 ± 6.5 at the reference's decode against +39.2 ± 12.4), not
  the 140 read at round 15 of the rounds before.

**The first 17 rounds** (2026-11-17 16:47 to 22:29, `progress.jsonl`):

- **A round takes 18.0 minutes on average** (15.4 to 21.5), against the 23
  estimated: its games 174 to 211 s, its pass 740 to 1,075 s at a median
  of 68.5 decisions a second. The three matches took 14, 14 and 22
  minutes. At this rate round 160 falls about 2.1 days after the launch.
- **No warning and no kill criterion.** The gradient's norm reads 48 to 78
  (median 61). The loss scale overflowed three times in 17 rounds, each a
  group rerun at half the scale, never under 1. The peak allocation is
  3.2 GB. The replay's mean difference stays within 2.6e-5.
- **The update's norm fell from 0.036 to 0.0103,** as the averaged
  gradient's noise part predicts (830 lr = 0.0083 once the average has
  filled).
- **Rounds 1, 7 and 17 drew the current network as their past self** (the
  start, or the checkpoint a match had just read, which the pool holds),
  so all 256 game-sides trained. The draw is uniform over the pool, as
  registered; such a round is all self-play.

**Rounds 1 to 76** (to 2026-11-18 17:03, `progress.jsonl`):

- **76 rounds took 24 h 29 min,** 19.3 minutes each with the six matches
  counted in. At that rate round 160 falls about 20:00 on 2026-11-19.
- **No warning and no kill criterion.** The gradient's norm reads 48 to
  115 (median 64; the 115 is round 74). The loss scale overflowed 10
  times in 76 rounds. The peak allocation is 3.2 GB. The replay's mean
  difference stays within 3.3e-5.
- **The update's norm has held at 0.0088 to 0.0102** since round 18.
- **The value head's cross-entropy shows no trend:** 0.397 over rounds 1
  to 16 and 0.400 over rounds 61 to 76, with 0.031 between rounds. It is
  read on each round's new games before the step.
- **Games have not changed in length:** 247 decisions a trained side over
  rounds 1 to 16, 249 over rounds 61 to 76.
- **Round 65 also drew the current network as its past self,** after
  rounds 1, 7 and 17.

**Which weights the training moves** (read 2026-11-18 from the pooled
checkpoints and round 76's Adam state; a proxy, not a reading of
strength):

- **The memory's weights receive gradient, a small share of it.**
  `slot_memory` holds 492,288 weights, 3.2% of the network, and 0.07% of
  the squared gradient Adam has averaged. Per weight the gradient is
  2.5e-3, against 0.98e-2 to 1.43e-2 in the trunk's layers. The value
  head takes 48% of the squared gradient on 1.1% of the weights.
- **Adam moves them as far as the trunk's all the same.** After 76 rounds
  the movement per weight is 1.04e-4 in the memory, 0.82e-4 to 0.98e-4 in
  the trunk's layers and 5.2e-4 in the value head. Against the weights'
  own norm that is 0.21% for the memory's gate, 0.19% for its candidate,
  0.19% to 0.21% for a trunk layer, 0.46% for the value head and 0.084%
  for the whole network.
- **Outside the value head, that movement is the size noise alone
  gives.** 76 Adam steps at 1e-5 that cancel at random move a weight by
  about 1e-5 x sqrt(76) = 0.87e-4. Adam's step in units of the learning
  rate, |m|/sqrt(v), averages 0.157 in the memory and 0.145 to 0.189 in
  the trunk's layers, where pure noise gives 0.18 (sqrt((1 - 0.9)/(1 +
  0.9)) x sqrt(2/pi)); the value head reads 0.588. So the weights do not
  say what the memory or the trunk is learning. The matches do, for the
  network as a whole.
- **The gate's bias has not moved:** it averages -2.011 at every
  checkpoint. The gate's weights moved the 0.21% above.
- **The belief head gets no gradient,** as designed: the loop has no
  belief loss.
