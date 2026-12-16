# Three fixes from the blind-spot audit, and a fourth: pre-registration (2026-11-25)

**Status: switched. Round 609 is the first under the four changes**
(2026-11-25 22:49, from the branch `feature/advancement-choice` at
bec71da6; departure 1 below). **The GPU checks passed, and the switch
match reads +22.0 ± 19.5 against the loop's own match of the same network:
kill criterion 1 is not met** (Results). **The first four matches from
the switch read +161.7 ± 13.6 (round 624), +212.0 ± 14.6 (round 640),
+207.1 ± 14.5 (round 656) and +199.9 ± 14.4 (round 672): +195.2 ± 7.1
together, the first half of the registered comparison. The second half
reads +220.8 ± 14.8 (round 688), +218.3 ± 14.8 (round 704), +209.6 ±
14.6 (round 720) and +171.4 ± 13.8 (round 736): +205.0 ± 7.3. The
verdict: the second half less the first is +9.8 ± 10.2, so "the loop
loses strength under the new rules" is not met, and no change is read
between the halves. Rounds 609 to 736 check out.** The run goes on on
the user's word of 2026-11-27 ("After the verdict"). **At round 928
(2026-11-30) the twenty matches from the switch average +195.6 ± 3.2
and a line through them is flat: no change in strength in 300 rounds on
the new rules** ("The user's return"). The six matches since, at rounds
944 to 1024, agree (+204.7 ± 14.5, +181.4 ± 14.0, +198.7 ± 14.3, +197.6
± 14.3, +188.3 ± 14.1 and +203.5 ± 14.4; twenty-six matches at +195.6 ±
2.8, "Match 26"). The
value head is still pushed one way at the pace the learning rate allows
("The value head is still pushed one way", at the end). The fix of the
masks built in Python, `fix/inprocess-advance-mask`, is in `main` since
0.38.18 (2026-12-01, on the user's word). **The run is stopped since
2026-12-01 11:00, on the user's word ("Interrupt training."); round 996
is its last finished round and match 24 its last match.** It goes on
since 2026-12-03 23:38, on the user's word ("Continue training."), from
the main checkout (departure 12 of the loop's registration); match 25,
after round 1008, is the first played from there. Open for the user:
what to do about a loop that no longer gains.
Both branches are in `main` since 2026-11-26, merged on the user's word
("Commit, merge and push."): `feature/audit-fixes` at 0.37.0 and
`feature/advancement-choice` at 0.38.0. The user answered the question of
the switch's time with "Otherwise, approved", on a message that
recommended that evening; that reading was put back to them. It is
departure 11 of the simple loop (`docs/simple_loop_prereg_20261117.md`).

**The gate** (2026-11-25 15:17), at e2107544:
- The full suite on the desktop, both tiers, against the branch's wheel:
  2,301 passed, 139 skipped, none failed, in 959 s. Ruff is clean.
- CI is green on the same commit (run 45629475998).
- The run before it failed 7 tests in four places: two faults of the new
  code (an output built by hand has no pointer fields; the simulator set
  the stop rule after its core was built), fixed, and two fixtures of
  played games that change with the rule, re-recorded or re-sized with no
  assertion changed (commit e2107544 says how).
- The tool that gives a checkpoint the pointer was run on a copy of round
  588's checkpoint and optimizer state: it names the 3 new parameters
  after the model's others and re-indexes the encoder's moments, checked
  against the network it builds.

The user, 2026-11-25, on `docs/blindspot_audit_20261125.md`:
- "Gap 3 absolutely needs to be fixed."
- "Stopping moves when an enemy comes into view: Do it."
- "The network shouldn't be told the enemy's faction from the first
  decision, only from the first moment it sees an enemy unit (more
  precisely, it should receive information about which subset of factions
  the enemy might be, starting at all 6, then being cut if not 1 each
  time it sees a new unit [...])."

## What changes at the switch

1. **A move stops where it brings an enemy into view.** A player's move
   under fog stops on the first hex where a stop is harmless once a step
   has shown an enemy, and the unit keeps the movement it has left. This
   is what Wesnoth does for a player (`src/actions/move.cpp:548-566`,
   `576-587`, `955-957`; `src/actions/vision.cpp:281-290`, 1.18.4;
   `docs/wesnoth_rules.md` has the quotes). It holds for every player of
   a game: the network, its past selves, the reference.
2. **The enemy's faction is known as a player knows it.** A game set up
   by a random draw is a game of two Random picks. Each side's faction
   input starts at the era's six factions and is cut by each unit type
   the side sees: to two for a Mage (Loyalists or Rebels), to one for
   most. The input itself is unchanged (`wesnoth_ai/faction_posterior.py`);
   the games used to be set up as two open picks. It holds for every
   player of a game.
3. **The weapon's score reads the target.** The trained network gains a
   pointer's term, the form the target's own score has: one query per
   weapon slot from the attacker's token against one key from the target
   hex's token (`wesnoth_ai/model.py`, `weapon_target`). The key's map
   starts at zero, so the network at the switch scores as before to the
   last bit. The reference and the pool's past selves keep their own
   scores.

In the code: core phase 41, rules version 41, observation epoch 13, game
record format 7, checkpoint key `weapon_target`.

### Departure 1 (written 2026-11-25 17:30, before the switch): a fourth change joins it, if its gate passes

The user approved the audit's proposal for gap 2 the same day ("Otherwise,
approved."), and it was built on `feature/advancement-choice`, a branch cut
from `feature/audit-fixes`. **If that branch is green in CI before the
switch, the run switches to it and takes the four changes at once.** One
switch breaks the match series once, where two would break it twice. If it
is not green in time, the switch is to the three and this change waits for
a later match.

4. **The advancement is the side's choice on its own turn.** A unit that
   levels up on its own side's turn with several types to become waits
   after the fight. The side's recruit rows then hold those types, placed
   on the unit's hex, and nothing else is legal; the network picks one
   with the head that picks a recruit's type. On the enemy's turn the
   unit takes the first type listed, as Wesnoth 1.18 gives a player
   (`docs/wesnoth_rules.md`, "Who chooses an advancement, and what an
   unasked unit becomes"). It holds for every player of a game. Until now
   every such unit took the first type: 0.65 a game are now choices.

In the code it adds: core phase 42, rules version 42, observation epoch
14, game record format 8. No new head, token kind or column.

What is known of it before the run:
- The network has never scored such rows as recruits: they are types no
  side recruits. What it picks at first is whatever its recruit head gives
  them, so the first advancements are not chosen well. They are learned
  like any other decision of a game.
- Tested on a tiny network through the inference server and the pass, in
  games at 10% experience: the choices are logged, the records rebuild,
  and the pass reproduces every logged probability
  (`tests/test_advancement_choice.py`).
- The first full run of the suite on the branch found a match loop that
  asked again without end (the check for a recruit bouncing off an
  occupied hex took the choice for one); fixed and pinned before the push.

Measured in addition, at each match: how many advancements the round's
games held as choices, and the share that took a type other than the
first.

**Its gate passed** (2026-11-25 17:31), at bec71da6: CI is green on both
tiers (run 45652084128) and ruff is clean. The run before it, on a5ae4eb0,
failed 5 tests of 2,332, all of an advancement nobody is asked about: a
game under the earlier self-play's uniform draw now asks no side, a
scripted fight leaves no unit waiting, and one export test's simulator
plays without the asking (commit bec71da6; no assertion changed). The full
suite was not run again on the desktop after those fixes: the earlier run
there had slowed the training (`docs/input_facts_prereg_20261125.md`,
round 590). **So the switch is to `feature/advancement-choice`, with the
four changes.**

## What is known before the run

- **The matches do not chain across the switch.** Both players of a match
  are told less of the enemy's faction and both have their moves stopped,
  so the scale against the reference moves. How far is not known: the
  switch match reads it for the network at the switch.
- **The first two changes are not neutral at the switch.** The network has
  played every round with the enemy's faction certain from the first
  decision. It read uncertain factions in imitation only.
- **The third starts at zero.** A network given the pointer plays its
  source's games command for command
  (`tests/test_weapon_target.py`). Adam meets the two maps as parameters
  it has never stepped: the keys move by the learning rate at most at
  their first step, the queries only once the keys have moved.
- **Zero or random for the new weights** (the user asked on 2026-11-25:
  "might as well randomize the new parameters instead of setting them to
  0. If they're to 0, they will receive very little gradient and take a
  lot of time to train, won't they?").
  - A weight's gradient does not depend on the weight's own value: it is
    the input the weight multiplies times what reaches its output. Read
    from Adam's state at round 588
    (`training/metrics/input_facts_20261125/gradient_sizes.py`): the
    gradient per weight is 0.0053 (root mean square) at the projection
    that started at zero at round 544, 0.0098 at the old unit projection
    and 0.017 over the whole network. About half the old projection's,
    because the columns it reads are smaller and more often zero.
  - Adam moves a weight by about the learning rate whatever its
    gradient's size, so even that half does not slow it. The new
    projection moved as far in its first 32 rounds as the old one did in
    the loop's first 32 (`docs/input_facts_prereg_20261125.md`, "The
    yardstick").
  - The one place a zero does hold a gradient back is a product of two
    new maps: the weapon pointer's queries get none while its keys are
    zero. That is one step: the keys move at Adam's first step, and the
    queries from the second.
  - Random weights would move at the same pace, a learning rate a round.
    What they change is the start: the network would play with noise in
    every unit's token and in every weapon choice from the first game,
    and the switch match could no longer tell that noise from the rule
    changes.
  - What would make the new weights count sooner is a larger step for
    them, which is the one-learning-rate question the user set aside on
    2026-11-24.
- **Not checked against the engine by a replay:** the sighting stop is
  written from the engine's source and tested on hand-built boards. The
  replay export does not replay under fog, so a strict-sync replay cannot
  check it yet.

## What is measured

1. **The switch itself.** The network of the last round before the switch
   plays the loop's match twice: the loop's own match on the old code,
   and the same match after the switch, with the pointer at zero. D0 is
   the second less the first. It is not expected at 0: it is what the two
   rule changes do to this network against the reference.
2. **Every round,** as before: the exact check (under 1e-4), the
   gradient's and the update's norms, the value head's cross-entropy.
3. **The pointer's weights,** at each match: the keys' and the queries'
   root mean square.
4. **The matches,** unchanged in form: after every 16th round, 800
   decisive games.
5. **The attacks themselves,** once, on the network 128 rounds after the
   switch: the input audit's counts on 24 games
   (`training/metrics/input_audit_20261124/`), which read 1.0% of attacks
   by a two-weapon unit with a better weapon left unused, and 3.6% of
   attacks into a resistance of 40% or more, on round 513's network.

Only the matches decide. The rest are crash barriers and readings.

## The numbers that decide

The three changes were decided on principle; no number here undoes them.
What the numbers answer is whether the loop still trains after them.

- **After the eighth match from the switch:** the mean of matches 5 to 8
  less the mean of matches 1 to 4, with its standard error (about 9.8).
  Under −2 standard errors: "the loop loses strength under the new
  rules", and the user is told. Otherwise it is recorded as it reads.

## Kill criteria

1. **The switch costs more than can be explained:** D0 under −60 (about 3
   standard errors of the difference). The run does not resume. Each rule
   change is then switched on alone in a match of its own, to read which
   costs what, and the games are read for a fault before anything else.
2. **A round does not check out:** its exact check is over 1e-4, or the
   pass or the step refuses. The runner stops there by itself.
3. **A difference from Wesnoth is found in the sighting stop:** it is
   fixed before the run goes on (CLAUDE.md, Principle 4).
4. **The loop's own,** unchanged.

## What it does to the reading in progress

The new inputs' registration (`docs/input_facts_prereg_20261125.md`) asks
for the eight matches of rounds 560 to 672. A switch before round 672
closes it early, as the new inputs closed the lambda reading at round 544.

## The switch

1. The run stops at a round boundary (a STOP file placed during a match).
2. The branch's tests pass on the desktop and in CI.
3. Both venvs take the wheel built from the branch (phase 41).
4. The last round's `pi.pt` and `adam.pt` are kept beside their new forms
   and given the pointer (`tools/add_weapon_pointer.py`); `pool.json`
   takes the new file's hash.
5. On the GPU, in a directory of its own: one round of the real tools
   from the new checkpoint (the exact check holds); the same with the
   pointer's keys far from zero, with the logged probabilities compared
   against a recomputation with and without the pointer; Adam's state
   carried.
6. The match of measurement 1.
7. The run resumes from the branch's worktree with the launch's command.

## Results

**The loop's last match on the old code** (round 608, 2026-11-25 22:20):
+161.7 ± 13.6 (574 of 800). A STOP file placed during that match stopped
the run at the round's boundary, at 22:20:10.

**The GPU checks, from the branch's wheel read through an overlay folder
(nothing installed yet)** (22:20 to 22:49, in
`C:\Users\momom2\wesnoth_runs\audit_fixes_smoke`; the scripts are in
`C:\Users\momom2\wesnoth_runs\tools\audit_fixes_switch`):

- **One round of the real tools from round 608's network with the pointer
  at zero** (16 games, 4 of them against a past self): every tool ran in
  order, and the pass replayed the games within the exact check (6.9e-6
  against the limit of 1e-4; the run's rounds 593 to 608 read 7.0e-6 to
  8.0e-6).
- **The advancement is chosen in those games.** The smoke run's 48 games
  (its round and its two 16-game matches) hold 42 choices, 0.88 a game,
  and 28 of them (67%) took a type other than the first.
- **The server and the pass compute the pointer's term alike.** A copy of
  the network had its keys drawn from a normal law of scale 0.5, so that
  the term moves its weapon choices. It played a round on the GPU and its
  pass replayed it within the exact check (6.4e-6). On 180 of its
  attacks, the probability its player logged is the one recomputed on the
  CPU with the pointer (mean difference 0.0007 in log probability) and
  not the one without it (0.32). On 691 other decisions the two
  recomputations are the same (0.0020 from the log). This check exists
  because keys at zero hide a path that leaves the term out.
- **Adam's state carries.** The smoke round cannot show it: a run's first
  round steps from a fresh state (its update's norm reads 0.036). So a
  step was made apart with the real tools (`carried_step.cmd`): the pass
  over the smoke round's 4 games against a past self, then
  `tools/pg_adam_step.py` from round 608's optimizer state with the
  pointer's three parameters named in. It is step 609 for the old weights
  and step 1 for the keys: each of the keys' 24,576 weights moved by
  1e-5 and no query moved, as "What is known before the run" says. The
  update's norm is 0.0157, on a gradient of norm 248.6 from 4 games (a
  round of the run: 0.0068 on a gradient of 38 to 73).

**Measurement 1, the switch match: kill criterion 1 is not met.**

| Round 608's network | Elo | Wins of 800 | Read |
|---|---|---|---|
| before: the loop's match, on the old code (2a523b56) | +161.7 ± 13.6 | 574 | 2026-11-25 22:20 |
| after: with the pointer at zero, on the branch's code (bec71da6) | +183.7 ± 14.0 | 594 | 2026-11-25 22:47 |

D0 = +22.0 ± 19.5 Elo, 1.1 standard errors, where the criterion asks for
under −60. It does not say the new rules favour the network: the two
matches play the same seeds but not the same games, and the difference is
within what two matches of one player give. In the 800 games after, 561
advancements were chosen (0.70 a game, by either player), and 311 of them
(55%) took a type other than the first
(`training/metrics/audit_fixes_20261125/advance_choices_switch_match.json`).

**The switch** (2026-11-25 22:49):
- Both venvs hold the wheel of phase 42, built from the branch's source
  (`tools/kernel_status.py` reads "current" in both).
- `round_0608\pi.pt` is the checkpoint with the pointer (SHA-256
  `fdfcd59a…`); the source is kept as `pi.nopointer.pt` (`9618cc13…`) and
  the optimizer state as `adam.nopointer.pt`. Checked tensor by tensor:
  the source's weights are untouched, the keys (64 by 384) are all zero,
  and the checkpoint holds the same tensors as the network that played
  the switch match. The optimizer state names the new checkpoint, holds
  the source's moments under their new indices and none for the pointer.
- `pool.json` holds the new file's hash for round 608, with the source's
  beside it.
- The run's records carry `code_version` 0.36.2, the version `main` had
  when the branch was cut. The commit each tool ran from is in the
  runner's log.
- The run resumed at 22:49:57 from the worktree
  `C:\Users\momom2\wesnoth_worktrees\advancement`, with the launch's
  command and `--lam 0.99`; its tools log `code bec71da6`. It stood idle
  for 30 minutes.
- To go back (kill criterion 2): stop the run, copy `pi.nopointer.pt` and
  `adam.nopointer.pt` over `pi.pt` and `adam.pt` of round 608, restore
  `pool.json`'s hash, rebuild the wheel of phase 40 into both venvs from
  the worktree `input-facts`, delete the rounds after 608 and their
  markers, and start the launch's command from that worktree.

**Round 609, the first under the four changes, checks out** (2026-11-25
23:09:51). Kill criterion 2 is not met.
- **The exact check:** 7.3e-6 against the limit of 1e-4.
- **The round:** 230 game-sides, 62,540 decisions, no warning. Its games
  took 200 s and its pass 991 s (192 s and 933 s in round 608).
- **The games keep their shape**
  (`training/metrics/audit_fixes_20261125/round_games_605_to_609.json`):
  every game has a winner, the self games last 20.2 turns on average
  (18.5 to 20.9 in rounds 605 to 608), and no side's turn was ended for
  it or left unplayed.
- **The kinds of network played each other.** The round's past self was
  round 0's network, which reads the 109 columns and has no pointer. The
  current network won 22 of the 26 games.
- **Advancements chosen:** 125 in the 128 games (0.98 a game), 67 of them
  (54%) a type other than the first.
- **The value head reads the new games worse.** Its cross-entropy is
  0.511, where rounds 545 to 608 read 0.328 to 0.476 (0.398 on average
  over rounds 593 to 608). Its part of the gradient's norm is 103.9 of
  110.7, against 13.9 of 37.9 in round 608. It is the kind of thing "the
  first two changes are not neutral at the switch" announced: the head
  has never met an enemy of unknown faction in self-play. It is one
  round; whether the reading comes back is read in the next ones.
- **The pointer's first step is the one registered**
  (`pointer_weights_round_0609.json`): every one of the keys' 24,576
  weights moved, by 1e-5, and no query moved. The update's norm is
  0.0074 (0.0068 on average over rounds 593 to 608), of which the keys'
  step is 0.0016.

**Round 610** (23:34:00): the value head's cross-entropy is back at 0.385,
inside the range of the rounds before the switch, and its part of the
gradient's norm is 29.2 of 45.7. So round 609's reading is not a new
level; one Adam step cannot have mended a head, so it was that round's
games. The exact check reads 8.0e-6. The pass took 1,236 s, under the 1.5
times that asks for an inspection: its first group ran at 16.6 decisions
a second where round 609's ran at 45.6, cause not established.

### The matches from the switch

Each is the loop's own match: the round's network sampling at
temperature 1 against the reference at its pinned decode, 800 decisive
games from seed 900000, fp16 serving, on the branch's code. They are read
against each other, never against the matches before round 609.

| Match | Round | Elo | Wins of 800 | Read |
|---|---|---|---|---|
| 1 | 624 | +161.7 ± 13.6 | 574 | 2026-11-26 04:10 |
| 2 | 640 | +212.0 ± 14.6 | 618 | 2026-11-26 09:29 |
| 3 | 656 | +207.1 ± 14.5 | 614 | 2026-11-26 14:59 |
| 4 | 672 | +199.9 ± 14.4 | 608 | 2026-11-26 20:26 |
| 5 | 688 | +220.8 ± 14.8 | 625 | 2026-11-27 02:00 |
| 6 | 704 | +218.3 ± 14.8 | 623 | 2026-11-27 07:41 |
| 7 | 720 | +209.6 ± 14.6 | 616 | 2026-11-27 13:11 |
| 8 | 736 | +171.4 ± 13.8 | 583 | 2026-11-27 18:54 |
| 9, after the verdict | 752 | +183.7 ± 14.0 | 594 | 2026-11-28 00:26 |
| 10 | 768 | +195.2 ± 14.3 | 604 | 2026-11-28 06:02 |
| 11 | 784 | +205.9 ± 14.5 | 613 | 2026-11-28 11:37 |
| 12 | 800 | +178.1 ± 13.9 | 589 | 2026-11-28 17:04 |
| 13 | 816 | +191.7 ± 14.2 | 601 | 2026-11-28 22:37 |
| 14 | 832 | +183.7 ± 14.0 | 594 | 2026-11-29 04:06 |
| 15 | 848 | +192.9 ± 14.2 | 602 | 2026-11-29 09:23 |
| 16 | 864 | +190.6 ± 14.2 | 600 | 2026-11-29 14:40 |
| 17 | 880 | +199.9 ± 14.4 | 608 | 2026-11-29 20:03 |
| 18 | 896 | +195.2 ± 14.3 | 604 | 2026-11-30 01:31 |
| 19 | 912 | +186.0 ± 14.1 | 596 | 2026-11-30 06:27 |
| 20 | 928 | +208.4 ± 14.6 | 615 | 2026-11-30 11:57 |
| 21 | 944 | +204.7 ± 14.5 | 612 | 2026-11-30 17:13 |
| 22 | 960 | +181.4 ± 14.0 | 592 | 2026-11-30 22:45 |
| 23 | 976 | +198.7 ± 14.3 | 607 | 2026-12-01 04:03 |
| 24 | 992 | +197.6 ± 14.3 | 606 | 2026-12-01 09:23 |
| 25 | 1008 | +188.3 ± 14.1 | 598 | 2026-12-04 03:41 |
| 26 | 1024 | +203.5 ± 14.4 | 611 | 2026-12-04 09:08 |

Matches 11 to 20 were entered on 2026-11-30, not as they landed ("The
user's return", at the end).

**Match 2 (round 640) is the highest of the run's 42 matches, and it is
one match.** Nothing decides before round 736.

- **The two matches together read +186.9 ± 10.0,** which is the switch
  match's reading of round 608's network (+183.7 ± 14.0): +3.2 ± 17.2.
  Read that way, the first 32 rounds on the new rules show no change.
- **Match 2 against match 1 is +50.3 ± 20.0,** 2.5 standard errors with
  the games taken as independent. Seed by seed
  (`training/metrics/audit_fixes_20261125/match_pairs_0624_0640.json`)
  the two share the outcome on 602 games; of the 198 others, round 640's
  network won 121 and round 624's 77. The outcomes of a seed correlate
  0.36 here, which puts the difference's standard error at about 16.
- **It is not taken as a gain of 50 Elo in sixteen rounds.** The loop
  made about 130 Elo in its first 544 rounds, and sixteen steps cannot
  be expected to add 50. The plainer reading is one match on the low side
  and one on the high side of the same strength: the nine matches of
  rounds 480 to 608 ranged from +139.8 to +179.2 around +168. The next
  matches say which.
- **The match's games are ordinary:** 800 decided by a leader's death,
  no turn ended for a side or left unplayed, round 640's own checkpoint
  (`fd046e90…`) on the same code, seeds and reference as match 1.

**Match 3 (round 656): +207.1 ± 14.5 (614 of 800, 2026-11-26 14:59). It
stands with match 2, not between the first two.** Nothing decides before
round 736.

- **The three together read +193.6 ± 8.2,** which is +9.9 ± 16.2 over
  the switch match's reading of round 608's network (+183.7 ± 14.0). By
  that comparison no change is read yet.
- **Matches 2 and 3 agree** (−4.9 ± 20.6 between them) and average
  +209.6 ± 10.3, +25.9 ± 17.4 over the switch match: 1.5 standard
  errors. Before round 640 no match of the run had read over +184 (the
  loop's own highest was +179.2, the switch match +183.7); two in a row
  now read over +200.
- **What was written at match 2 is neither confirmed nor refuted.** "One
  match low and one high around the same strength" put the next one near
  +187; it read 20 higher, 1.1 standard errors of that difference. The
  other reading, that round 624's match was the low one and the level
  has risen, fits as well. Match 3 against match 1 is +45.4 ± 19.9;
  seed by seed they share 576 outcomes, and of the 224 others round
  656's network won 132 and round 624's 92
  (`match_pairs_0624_0656.json`; `match_pairs_0640_0656.json` holds the
  pair of rounds 640 and 656: 614 outcomes shared, correlation 0.34).
- **The match's games are ordinary:** 800 decided by a leader's death,
  no turn ended for a side or left unplayed, round 656's own checkpoint
  (`e552c020…`) on the same code, seeds and reference.

**Match 4 (round 672): +199.9 ± 14.4 (608 of 800, 2026-11-26 20:26). The
first half of the registered comparison is complete: matches 1 to 4
average +195.2 ± 7.1.** Nothing decides before round 736.

- **What the verdict will ask:** the mean of matches 5 to 8 less +195.2.
  Under −19.6 (2 standard errors as registered) is "the loop loses
  strength under the new rules".
- **Three matches in a row read about +200 or over** (+212.0, +207.1,
  +199.9): +206.4 ± 8.4 together. That is +22.7 ± 16.3 over the switch
  match's reading of round 608's network (+183.7 ± 14.0), 1.4 standard
  errors: it leans to a gain since the switch and does not establish
  one. All four matches read +11.5 ± 15.7 over the switch match.
- **The switch match is what limits that comparison.** It is one match
  of 800 games, and its standard error (14.0) is larger than that of the
  three matches together (8.4). More matches of the run will not narrow
  it; only more games of round 608's network on the new rules would.
  None is registered.
- **Match 4 against match 3 is −7.2 ± 20.4.** Seed by seed they share
  586 outcomes, correlation 0.26 (`match_pairs_0656_0672.json`).
- **The match's games are ordinary:** 800 decided by a leader's death,
  no turn ended for a side or left unplayed, round 672's own checkpoint
  (`f39934f4…`) on the same code, seeds and reference.

**Match 5 (round 688): +220.8 ± 14.8 (625 of 800, 2026-11-27 02:00), the
highest of the run's 45 matches. It is the first of the four the verdict
sets against +195.2 ± 7.1.** Nothing decides before round 736.

- **Toward the verdict:** match 5 alone is +25.6 ± 16.5 over the mean of
  matches 1 to 4. For "the loop loses strength" (under −19.6), matches 6
  to 8 would have to average under +160.5; none of the five has read
  under +161.7.
- **Since the switch** (`match_line_to_0688.json`, from `match_line.py`,
  the matches taken as independent):
  - the five matches average +200.3 ± 6.4, +16.6 ± 15.4 over the switch
    match's reading of round 608's network (+183.7 ± 14.0);
  - the four after the first average +210.0 ± 7.3, +26.3 ± 15.8 over the
    switch match, 1.7 standard errors;
  - a line through the switch match and the five rises 0.54 ± 0.21 Elo a
    round (2.5 standard errors); through the five alone, 0.69 ± 0.28.
    For scale, the loop made about 0.24 Elo a round over its first 544.
- **What that says:** the evidence of a gain since the switch is
  stronger than at match 4 and still short of 3 standard errors on any
  of these readings. The line's slope leans on match 1, the lowest; it
  was not registered, and neither was any of these comparisons.
- **Match 5 against match 4 is +20.8 ± 20.7.** Seed by seed they share
  613 outcomes, correlation 0.34 (`match_pairs_0672_0688.json`).
- **The match's games are ordinary:** 800 decided by a leader's death,
  no turn ended for a side or left unplayed, round 688's own checkpoint
  (`07c92639…`) on the same code, seeds and reference. They are a little
  shorter than the earlier matches' (17.7 turns on average, against 18.1
  to 18.8 in the four before).

**Match 6 (round 704): +218.3 ± 14.8 (623 of 800, 2026-11-27 07:41), the
second highest of the run's 46 matches, after match 5.** Nothing decides
before round 736.

- **Toward the verdict:** matches 5 and 6 average +219.5. For "the loop
  loses strength" (matches 5 to 8 more than 19.6 under +195.2), matches
  7 and 8 would have to average under +131.7; the lowest match since the
  switch read +161.7.
- **Since the switch** (`match_line_to_0704.json`, the matches taken as
  independent):
  - the six matches average +203.3 ± 5.9, +19.6 ± 15.2 over the switch
    match's reading of round 608's network (+183.7 ± 14.0);
  - the five after the first average +211.6 ± 6.5, +27.9 ± 15.5 over the
    switch match, 1.8 standard errors;
  - a line through the switch match and the six rises 0.48 ± 0.17 Elo a
    round (2.8 standard errors); through the six alone, 0.56 ± 0.21.
- **What that says:** each reading is a little firmer than at match 5
  and none reaches 3 standard errors. The comparison with the switch
  match stays limited by that one match's standard error (14.0); the
  line is the reading that the run's own matches can sharpen, and it
  leans on match 1.
- **Match 6 against match 5 is −2.5 ± 20.9.** Seed by seed they share
  612 outcomes, correlation 0.32 (`match_pairs_0688_0704.json`).
- **The match's games are ordinary:** 800 decided by a leader's death,
  no turn ended for a side or left unplayed, round 704's own checkpoint
  (`328e4030…`) on the same code, seeds and reference; 18.0 turns on
  average.

**Match 7 (round 720): +209.6 ± 14.6 (616 of 800, 2026-11-27 13:11).**
One match is left before the verdict.

- **Toward the verdict:** matches 5 to 7 average +216.2. "The loop loses
  strength" would now need match 8 under +53.8; with match 8 at the
  level of the last six, the registered difference would be about +20.
- **Since the switch** (`match_line_to_0720.json`, the matches taken as
  independent):
  - the seven matches average +204.2 ± 5.5, +20.5 ± 15.0 over the switch
    match's reading of round 608's network (+183.7 ± 14.0);
  - the six after the first average +211.3 ± 6.0, +27.6 ± 15.2 over the
    switch match, 1.8 standard errors;
  - a line through the switch match and the seven rises 0.37 ± 0.14 Elo
    a round (2.7 standard errors); through the seven alone, 0.40 ± 0.17.
- **What that says: a level since round 640, not a rise.** The six
  matches from round 640 sit between +199.9 and +220.8, and a line
  through them alone is flat: +0.07 ± 0.22 Elo a round
  (`match_line_0640_to_0720.json`). The slope of the longer lines is the
  step between the two early readings (the switch match and match 1) and
  the rest. Those two average +172.7 ± 9.8 and the six since +211.3 ±
  6.0, a difference of +38.6 ± 11.5; that split was chosen after seeing
  the matches, so its 3.4 standard errors overstate the evidence. What
  can be said: if there was a gain, it came in the first 32 rounds on
  the new rules, and the 80 rounds since show none.
- **Match 7 against match 6 is −8.7 ± 20.8.** Seed by seed they share
  605 outcomes, correlation 0.30 (`match_pairs_0704_0720.json`).
- **The match's games are ordinary:** 800 decided by a leader's death,
  no turn ended for a side or left unplayed, round 720's own checkpoint
  (`ade44719…`) on the same code, seeds and reference; 18.7 turns on
  average.

### The verdict (round 736, 2026-11-27 18:54): the loop does not lose strength under the new rules; no change is read between the two halves

Match 8 reads +171.4 ± 13.8 (583 of 800).

| | Matches | Mean |
|---|---|---|
| First half | 1 to 4 (rounds 624 to 672) | +195.2 ± 7.1 |
| Second half | 5 to 8 (rounds 688 to 736) | +205.0 ± 7.3 |
| **Second less first** | | **+9.8 ± 10.2** |

The registration asked for the second half less the first, and named one
outcome: under −2 standard errors (−19.6 with the registered 9.8) is "the
loop loses strength under the new rules". It reads +9.8, one standard
error above zero. The named outcome is not met, and the difference is
recorded as it reads: no change between the halves.

**What the eight matches say beyond the verdict** (none of it
registered; `match_line_to_0736.json`, `match_line_0640_to_0736.json`):

- **All eight average +200.1 ± 5.1,** +16.4 ± 14.9 over the switch
  match's reading of round 608's network (+183.7 ± 14.0). A gain since
  the switch is not established.
- **Match 8 is a low one, as match 1 was.** It is 38.1 ± 20.1 under
  match 7 and 39.9 ± 15.0 under the mean of the six before it (2.7
  standard errors). Seed by seed against match 7, it shares 591
  outcomes; of the 209 others, round 720's network won 121 and round
  736's 88 (`match_pairs_0720_0736.json`). Its games are ordinary: 800
  decided by a leader's death, no turn ended for a side or left
  unplayed, round 736's own checkpoint (`470f6fcb…`), 18.0 turns on
  average.
- **With it, the level since round 640 is +205.6 ± 5.5** over seven
  matches, and a line through those seven falls 0.24 ± 0.17 Elo a round
  (1.4 standard errors): not a fall read, and no longer flat. A line
  through all eight is flat (+0.09 ± 0.14).
- **Two readings written earlier do not survive it.** At match 5 a line
  through the matches rose 0.54 ± 0.21 Elo a round, and at match 7 "a
  level since round 640" stood at +211.3 ± 6.0. One match moved both.
  What eight matches of 800 games can tell apart is a difference of
  about 20 Elo between halves, and nothing finer.
- **Whether match 8 is chance or the start of a fall is for the next
  matches.** The number fixed in "After the verdict" (the matches from
  round 752 on against those of rounds 640 to 736) is the one that will
  say.

**Match 1 (round 624): nothing decides yet, and no kill criterion is
met.** Against the switch match (round 608's network on the same code,
+183.7 ± 14.0) it is −22.0 ± 19.5, 1.1 standard errors; one match is not
a reading, and the registered one is after round 736.

- **The count is the one of round 608's match on the old code (574), by
  coincidence, not by a copy**
  (`training/metrics/audit_fixes_20261125/match_pairs_0608_0624.json`).
  Seed by seed, the two matches have the same map, sides and factions on
  all 800 games, a different candidate on all 800 (round 624's network,
  `c1b40984…`, at observation epoch 14, against round 608's, `9618cc13…`,
  at epoch 12), the same outcome on 554 and the same number of turns
  on 54.
- **Two matches on the same seeds are not independent.** A seed fixes the
  map, the sides and the factions, so the two outcomes of a seed
  correlate: 0.24 between rounds 608 and 624, 0.29 between the switch
  match and round 624 (`match_pairs_switch_0624.json`). The standard
  error of a difference between two matches is then about 0.85 of the
  figure for independent games (19.5 becomes about 17), and the same
  factor holds for the registered difference of two means of four. The
  registered figure (about 9.8) stands as written; it is the wider one,
  so the criterion as registered asks for a larger drop (19.6 Elo) than
  the corrected one would (about 17).

**Rounds 609 to 624 check out** (measurement 2;
`round_checks_593_to_624.json`, from `round_checks.py`). They took 5 h 07
min, 19.2 minutes a round.

| | Rounds 593 to 608 | Round 609 | Rounds 610 to 624 | Rounds 625 to 640 |
|---|---|---|---|---|
| Exact check (limit 1e-4) | 7.4e-6 | 7.3e-6 | 7.6e-6 (7.2e-6 to 8.0e-6) | 7.8e-6 (7.4e-6 to 8.3e-6) |
| Gradient's norm | 50.0 | 110.7 | 50.9 (39.0 to 83.3) | 46.7 (39.9 to 55.2) |
| of which the value head | 35.2 | 103.9 | 34.7 (10.2 to 73.7) | 28.9 (16.8 to 40.1) |
| Update's norm | 0.0068 | 0.0074 | 0.0077 | 0.0078 |
| Value head's cross-entropy | 0.398 ± 0.008 | 0.511 | 0.406 ± 0.008 (0.351 to 0.468) | 0.403 ± 0.004 (0.371 to 0.432) |
| Decisions in the pass | 58,180 | 62,540 | 59,780 | 61,580 |
| Pass, seconds | 912 | 981 | 943 | 935 |

The last column was added with match 2 (`round_checks_609_to_640.json`);
what it shows is under "Rounds 625 to 640" below.

- **The value head reads the new games as it read the old ones.** Its
  cross-entropy over rounds 610 to 624 is 0.406 ± 0.008 against 0.398 ±
  0.008 over the sixteen rounds before the switch; round 609's 0.511
  stands alone. Its part of the gradient is unchanged on average.
- **The update is 14% larger than before the switch,** on a gradient of
  the same norm. By group, on average over rounds 610 to 624 against
  rounds 593 to 608:
  - the weapon head, 0.0016 against 0.0007: the pointer's new weights,
    which Adam moves by about the learning rate each while they are new;
  - the value head, 0.0041 against 0.0032, with its gradient's norm
    unchanged. Its step was already growing before the switch (0.0026
    over rounds 545 to 560, 0.0028 over 577 to 592). With Adam, a larger
    step on an unchanged gradient means gradients that agree more from
    round to round, or recent ones larger than the long average on the
    weights concerned (rounds 609 and 620 read 103.9 and 73.7). Which of
    the two is not established;
  - the encoder, 0.0013 against 0.0010, on a gradient of 4.0 against
    3.2 (it read 0.0014 over rounds 545 to 560, after the new inputs);
  - the trunk, 0.0060 against 0.0057.
- **The pass's time follows the decisions:** 3% longer for 3% more
  decisions (the table's seconds are the sum of the pass's groups, some
  10 s under the console's figure). Two passes ran over 1,200 s on the
  console (rounds 610 and 616), none over 1.5 times the usual.
- **No warning, no refusal:** the console holds none since the relaunch.

**The pointer's weights at round 624** (measurement 3;
`pointer_weights_round_0624.json`): the keys' root mean square is 4.4e-5
after sixteen steps, every one of the 24,576 away from zero; the queries
have moved 4.2e-5 (weights) and 5.5e-5 (bias) from the switch's. That is
the loop's ordinary pace: the new inputs' projection stood at 4.6e-5
sixteen rounds after its own switch, and the old unit projection at
4.3e-5 after the loop's first sixteen rounds.

**Advancements chosen:** 95 in round 624's 128 games (0.74 a game), 48 of
them (51%) a type other than the first
(`advance_choices_round_0624.json`); 544 in the match's 800 games (0.68 a
game, by either player), 302 of them (56%) another type than the first
(`advance_choices_match_0624.json`; the switch match read 561 and 55%).

**Rounds 625 to 640 check out** (2026-11-26 04:10 to 09:16, 19.2 minutes
a round; the table above).

- **The exact check holds** (7.4e-6 to 8.3e-6), every gradient is finite,
  and the console holds no warning.
- **The value head:** its cross-entropy is 0.403 ± 0.004, as before the
  switch (0.398 ± 0.008), and steadier from round to round (0.371 to
  0.432). Its part of the gradient is lower, 28.9 against 35, with no
  round over 40.1 where six of the sixteen rounds 593 to 608 and six of
  rounds 609 to 624 were. Its step stays at 0.0041, the level it took
  after the switch.
- **The update stays 16% over the level before the switch** (0.0078
  against 0.0068). The weapon head's step is coming down as the pointer's
  weights age (0.0012, from 0.0016 over rounds 610 to 624 and 0.0007
  before the switch); the trunk's is at 0.0063 (0.0057 before).
- **The pointer's weights at round 640**
  (`pointer_weights_round_0640.json`): the keys' root mean square is
  5.7e-5 (4.4e-5 at round 624), and the queries have moved 5.7e-5
  (weights) and 6.6e-5 (bias) from the switch's.
- **Advancements chosen:** 95 in round 640's 128 games (0.74 a game), 59
  of them (62%) a type other than the first
  (`advance_choices_round_0640.json`); 548 in the match's 800 games (0.69
  a game), 327 of them (60%) another type than the first
  (`advance_choices_match_0640.json`).

**Rounds 641 to 656 check out** (2026-11-26 09:29 to 14:46, 19.8 minutes
a round; `round_checks_609_to_656.json`).

| | Rounds 593 to 608 | Rounds 625 to 640 | Rounds 641 to 656 |
|---|---|---|---|
| Exact check (limit 1e-4) | 7.4e-6 | 7.8e-6 | 7.9e-6 (7.5e-6 to 9.0e-6) |
| Gradient's norm | 50.0 | 46.7 | 56.2 (39.8 to 86.7) |
| of which the value head | 35.2 | 28.9 | 42.1 (15.4 to 78.3) |
| Update's norm | 0.0068 | 0.0078 | 0.0076 |
| of which the value head | 0.0032 | 0.0041 | 0.0037 |
| Value head's cross-entropy | 0.398 ± 0.008 | 0.403 ± 0.004 | 0.397 ± 0.007 (0.332 to 0.442) |
| Decisions in the pass | 58,180 | 61,580 | 60,960 |
| Pass, seconds | 912 | 935 | 977 |

- **The exact check holds,** every gradient is finite, and the console
  holds no warning. Its largest reading, 9.0e-6, is the highest since the
  switch and eleven times under the limit.
- **The value head reads its games as before the switch** (0.397 ±
  0.007). Its part of the gradient is back up (42.1, with six rounds
  over 40.1 as in the rounds before round 625), so the lower level of
  rounds 625 to 640 was sixteen quiet rounds and not a change. Its step
  is at 0.0037, between the level before the switch (0.0032) and the one
  after it (0.0041).
- **The pass:** one ran 1,301 s (round 646, on 69,376 decisions, the
  most of any round since the switch), under 1.5 times the usual.
- **The pointer's weights at round 656**
  (`pointer_weights_round_0656.json`): the keys' root mean square is
  6.4e-5 (5.7e-5 at round 640), and the queries have moved 7.2e-5
  (weights) and 8.2e-5 (bias) from the switch's.
- **Advancements chosen:** 118 in round 656's 128 games (0.92 a game),
  58 of them (49%) a type other than the first
  (`advance_choices_round_0656.json`); 564 in the match's 800 games (0.71
  a game), 328 of them (58%) another type than the first
  (`advance_choices_match_0656.json`).

**Rounds 657 to 672 check out** (2026-11-26 14:59 to 20:13, 19.6 minutes
a round; `round_checks_609_to_672.json`).

| | Rounds 593 to 608 | Rounds 641 to 656 | Rounds 657 to 672 |
|---|---|---|---|
| Exact check (limit 1e-4) | 7.4e-6 | 7.9e-6 | 7.9e-6 (7.5e-6 to 8.4e-6) |
| Gradient's norm | 50.0 | 56.2 | 51.0 (39.4 to 63.4) |
| of which the value head | 35.2 | 42.1 | 34.4 (15.6 to 54.0) |
| of which the weapon head | 0.46 | 0.62 | 0.64 |
| Update's norm | 0.0068 | 0.0076 | 0.0077 |
| of which the value head | 0.0032 | 0.0037 | 0.0035 |
| of which the weapon head | 0.0007 | 0.0013 | 0.0018 |
| Value head's cross-entropy | 0.398 ± 0.008 | 0.397 ± 0.007 | 0.399 ± 0.007 (0.347 to 0.450) |
| Decisions in the pass | 58,180 | 60,960 | 60,600 |
| Pass, seconds | 912 | 977 | 961 |

- **The exact check holds,** every gradient is finite, and the console
  holds no warning.
- **The value head reads its games as before the switch** (0.399 ±
  0.007), and its step is coming back down (0.0035, from 0.0041 after
  the switch and 0.0032 before it).
- **The weapon head's group is the one that moves more.** Its gradient
  has grown since the switch (0.46 before and through round 624, then
  0.52, 0.62, 0.64), and its step with it (0.0018 over these rounds,
  0.0017 over rounds 657 to 664 and 0.0018 over 665 to 672, from 0.0013
  over the sixteen rounds before). The group holds the pointer.
- **The pointer's weights at round 672**
  (`pointer_weights_round_0672.json`): the keys' root mean square is
  8.2e-5 (6.4e-5 at round 656, 5.7e-5 at round 640), and the queries
  have moved 8.9e-5 (weights) and 1.0e-4 (bias) from the switch's. The
  keys grew more over these sixteen rounds (1.7e-5) than over the
  sixteen before (0.8e-5). Whether the weapon's choice now follows its
  target is not read from weights: the audit's counts at round 736 will
  say (measurement 5).
- **Advancements chosen:** 91 in round 672's 128 games (0.71 a game), 57
  of them (63%) a type other than the first
  (`advance_choices_round_0672.json`); 526 in the match's 800 games (0.66
  a game), 305 of them (58%) another type than the first
  (`advance_choices_match_0672.json`).

**Rounds 673 to 688 check out** (2026-11-26 20:26 to 2026-11-27 01:48,
20.1 minutes a round; `round_checks_609_to_688.json`).

| | Rounds 593 to 608 | Rounds 657 to 672 | Rounds 673 to 688 |
|---|---|---|---|
| Exact check (limit 1e-4) | 7.4e-6 | 7.9e-6 | 8.1e-6 (7.5e-6 to 8.5e-6) |
| Gradient's norm | 50.0 | 51.0 | 50.3 (38.9 to 87.2) |
| of which the value head | 35.2 | 34.4 | 33.0 (15.7 to 81.1) |
| of which the weapon head | 0.46 | 0.64 | 0.54 |
| Update's norm | 0.0068 | 0.0077 | 0.0078 (0.0075 to 0.0082) |
| of which the value head | 0.0032 | 0.0035 | 0.0037 |
| of which the weapon head | 0.0007 | 0.0018 | 0.0014 |
| Value head's cross-entropy | 0.398 ± 0.008 | 0.399 ± 0.007 | 0.391 ± 0.007 (0.322 to 0.421) |
| Decisions in the pass | 58,180 | 60,600 | 61,230 |
| Pass, seconds | 912 | 961 | 992 |

- **The exact check holds,** every gradient is finite, and the console
  holds no warning.
- **The value head reads its games as before the switch** (0.391 ±
  0.007). One round stands out, round 687: its part of the gradient is
  81.1 and the round's cross-entropy 0.322, the lowest since the switch.
  The update's norm of rounds 686 to 688 is the highest since the switch
  (0.0082), of which the value head's part is 0.0043.
- **The weapon head's group came back down** (gradient 0.54, step
  0.0014): what rounds 657 to 672 showed was not the start of a rise.
- **The pass is 3% slower for 1% more decisions.** Four passes of the
  evening ran over 1,050 s on the console (rounds 679 to 681 and 685;
  the longest 1,257 s), none over 1.5 times the usual. Cause not
  established.
- **The pointer's weights at round 688**
  (`pointer_weights_round_0688.json`): the keys' root mean square is
  9.9e-5 (8.2e-5 at round 672), and the queries have moved 1.0e-4
  (weights) and 1.1e-4 (bias) from the switch's.
- **Advancements chosen, fewer than before:** 74 in round 688's 128
  games (0.58 a game), 42 of them (57%) a type other than the first
  (`advance_choices_round_0688.json`); 464 in the match's 800 games (0.58
  a game, where the four matches before read 0.66 to 0.71), 280 of them
  (60%) another type than the first (`advance_choices_match_0688.json`).

**Rounds 689 to 704 check out, and the update keeps growing**
(2026-11-27 02:00 to 07:28, 20.4 minutes a round;
`round_checks_609_to_704.json`).

| | Rounds 593 to 608 | Rounds 673 to 688 | Rounds 689 to 704 |
|---|---|---|---|
| Exact check (limit 1e-4) | 7.4e-6 | 8.1e-6 | 8.5e-6 (8.0e-6 to 9.3e-6) |
| Gradient's norm | 50.0 | 50.3 | 50.9 (42.0 to 67.4) |
| of which the value head | 35.2 | 33.0 | 31.4 (14.8 to 55.1) |
| Update's norm | 0.0068 | 0.0078 | 0.0089 (0.0081 to 0.0094) |
| of which the value head | 0.0032 | 0.0037 | 0.0049 (0.0043 to 0.0053) |
| of which the trunk | 0.0057 | 0.0065 | 0.0070 |
| of which the memory's write | 0.0010 | 0.0010 | 0.0013 |
| Value head's cross-entropy | 0.398 ± 0.008 | 0.391 ± 0.007 | 0.400 ± 0.005 (0.354 to 0.436) |
| Decisions in the pass | 58,180 | 61,230 | 63,420 |
| Pass, seconds | 912 | 992 | 1,004 |

- **The exact check holds,** every gradient is finite, and the console
  holds no warning. The check's reading has crept up since the switch
  (7.6e-6, 7.8e-6, 7.9e-6, 7.9e-6, 8.1e-6, 8.5e-6 over the six spans of
  sixteen rounds); it is eleven times under the limit.
- **The update's norm has grown by 14% in sixteen rounds, on a gradient
  that has not.** It read 0.0076 at round 681 and 0.0092 at round 704;
  rounds 697 to 704 are the highest of the run since at least round 545. Most of it is the
  value head, whose step went from 0.0034 at round 681 to 0.0052 at
  rounds 701 to 703 while its gradient's norm fell; the trunk and the
  memory's write grew less.
  - With Adam, a step that grows on an unchanged gradient means the
    gradients of successive rounds agree more: the value head is being
    pushed the same way round after round. Toward what is not
    established.
  - The head's cross-entropy on its games has not moved (0.400 ± 0.005).
  - It is no kill criterion. It is reported to the user because the
    value estimate is their first priority.
- **The rounds are longer:** 63,420 decisions a round, 9% over the level
  before the switch, and the pass with them.
- **The pointer's weights at round 704**
  (`pointer_weights_round_0704.json`): the keys' root mean square is
  1.07e-4 (9.9e-5 at round 688), and the queries have moved 1.09e-4
  (weights) and 1.25e-4 (bias) from the switch's.
- **Advancements chosen:** 102 in round 704's 128 games (0.80 a game),
  46 of them (45%) a type other than the first
  (`advance_choices_round_0704.json`); 539 in the match's 800 games (0.67
  a game), 302 of them (56%) another type than the first
  (`advance_choices_match_0704.json`). Match 5's lower count (0.58 a
  game) did not repeat.

**Rounds 705 to 720 check out; the update has stopped growing**
(2026-11-27 07:41 to 12:58, 19.8 minutes a round;
`round_checks_609_to_720.json`).

| | Rounds 593 to 608 | Rounds 689 to 704 | Rounds 705 to 720 |
|---|---|---|---|
| Exact check (limit 1e-4) | 7.4e-6 | 8.5e-6 | 8.8e-6 (8.2e-6 to 9.4e-6) |
| Gradient's norm | 50.0 | 50.9 | 54.4 (45.8 to 62.9) |
| of which the value head | 35.2 | 31.4 | 36.6 (20.4 to 47.6) |
| Update's norm | 0.0068 | 0.0089 | 0.0092 (0.0089 to 0.0094) |
| of which the value head | 0.0032 | 0.0049 | 0.0049 (0.0043 to 0.0052) |
| of which the trunk | 0.0057 | 0.0070 | 0.0074 |
| of which the weapon head | 0.0007 | 0.0013 | 0.0018 |
| Value head's cross-entropy | 0.398 ± 0.008 | 0.400 ± 0.005 | 0.394 ± 0.005 (0.352 to 0.431) |
| Decisions in the pass | 58,180 | 63,420 | 61,470 |
| Pass, seconds | 912 | 1,004 | 972 |

- **The exact check holds,** every gradient is finite, and the console
  holds no warning. The check's reading goes on creeping up (8.8e-6
  here, 7.6e-6 over the first sixteen rounds after the switch); its
  largest reading is ten times under the limit.
- **The update's norm has levelled off** at 0.0092, 36% over the level
  before the switch: 0.0094 over rounds 705 to 708, 0.0090 over rounds
  717 to 720. The value head's step stays near 0.0050 through round 716
  and reads 0.0045 over rounds 717 to 720. Its cross-entropy has not
  moved.
- **The pointer's weights at round 720**
  (`pointer_weights_round_0720.json`): the keys' root mean square is
  1.04e-4 (1.07e-4 at round 704: no longer growing), and the queries
  have moved 1.32e-4 (weights) and 1.58e-4 (bias) from the switch's. The
  weapon head's step is back at 0.0018.
- **Advancements chosen:** 96 in round 720's 128 games (0.75 a game), 42
  of them (44%) a type other than the first
  (`advance_choices_round_0720.json`); 588 in the match's 800 games (0.74
  a game), 358 of them (61%) another type than the first
  (`advance_choices_match_0720.json`).

**Rounds 721 to 736 check out; the value head's gradient is larger**
(2026-11-27 13:11 to 18:42, 20.6 minutes a round;
`round_checks_609_to_736.json`).

| | Rounds 593 to 608 | Rounds 705 to 720 | Rounds 721 to 736 |
|---|---|---|---|
| Exact check (limit 1e-4) | 7.4e-6 | 8.8e-6 | 9.0e-6 (8.5e-6 to 9.4e-6) |
| Gradient's norm | 50.0 | 54.4 | 62.7 (48.2 to 87.4) |
| of which the value head | 35.2 | 36.6 | 46.7 (26.2 to 76.0) |
| Update's norm | 0.0068 | 0.0092 | 0.0091 (0.0089 to 0.0092) |
| of which the value head | 0.0032 | 0.0049 | 0.0041 |
| of which the trunk | 0.0057 | 0.0074 | 0.0076 |
| of which the weapon head | 0.0007 | 0.0018 | 0.0020 |
| Value head's cross-entropy | 0.398 ± 0.008 | 0.394 ± 0.005 | 0.407 ± 0.007 (0.364 to 0.472) |
| Decisions in the pass | 58,180 | 61,470 | 62,210 |
| Pass, seconds | 912 | 972 | 1,021 |

- **The exact check holds,** every gradient is finite, and the console
  holds no warning.
- **The value head's gradient is the largest of any span since the
  switch** (46.7, with nine of the sixteen rounds over 40.1 where the
  spans before held none to six), and the round's whole gradient with
  it. Its cross-entropy reads 0.407 ± 0.007, the highest of the spans
  since the switch by a hair (they read 0.391 to 0.406) and one standard
  error over the rounds before it (0.398 ± 0.008); round 731 read 0.472,
  the highest since round 609's 0.511. Its step is
  smaller than over the two spans before (0.0041 against 0.0049).
- **The update's norm stays level** at 0.0091.
- **The pointer's weights at round 736**
  (`pointer_weights_round_0736.json`): the keys' root mean square is
  1.15e-4 (1.04e-4 at round 720), and the queries have moved 1.49e-4
  (weights) and 1.76e-4 (bias) from the switch's.
- **Advancements chosen:** 111 in round 736's 128 games (0.87 a game),
  57 of them (51%) a type other than the first
  (`advance_choices_round_0736.json`); 566 in the match's 800 games (0.71
  a game), 322 of them (57%) another type than the first
  (`advance_choices_match_0736.json`).

### Measurement 5: the attacks themselves, on round 736's network (2026-11-27)

The input audit's 24 games (`training/metrics/input_audit_20261124/`:
`measure_games.py` at seeds 20261202 to 20261225, then `summarise.py`),
played with round 736's network at the loop's decode, on the CPU beside
the run. The same seeds give the same maps, factions and leaders as the
games of round 513's network, which is what the registration set it
against; the rules are the run's (the four changes), where round 513's
were the old ones.

| | Round 513's network | Round 736's network |
|---|---|---|
| Attacks | 2,637 | 2,654 |
| by a unit with two weapons or more | 2,196 | 1,994 |
| the policy's most likely weapon is beaten by another | 22 (1.0%) | 15 (0.8%) |
| the weapon used is beaten by another | 28 (1.3%) | 24 (1.2%) |
| mean probability put on a beaten weapon | 0.012 | 0.010 |
| with several enemies next to the unit, most likely weapon beaten | 3 of 308 (1.0%) | 1 of 316 (0.3%) |
| with one enemy next to it | 19 of 1,888 (1.0%) | 14 of 1,678 (0.8%) |
| Attacks into a resistance of 40% or more | 96 (3.6%) | 63 (2.4%) |
| of those, another weapon would deal 1.5 times as much | 20 of 96 | 16 of 63 |

("Beaten": another weapon deals 25% more and takes no more, or deals as
much and takes 3 less.)

- **The weapon's choice was already right in 99 attacks of 100 before
  the pointer, and still is.** The two readings the registration named
  go from 1.0% to 0.8% and from 3.6% to 2.4%. With the attacks counted
  as independent the first difference is −0.2 ± 0.3 points and the
  second −1.3 ± 0.5; they are not independent (24 games, the same
  matchups twice), so neither is read as a change.
- **The case the pointer was built for is too rare to read here.** With
  several enemies next to the unit, the best weapon differs between them
  in 68 of 316 attacks (76 of 308 before), and the most likely weapon is
  beaten in 1 (3 before).
- **So this measurement does not say whether the weapon now follows its
  target.** It says the weapon choice was not a weak point to begin
  with, which the audit's own reading of round 513 had already shown;
  the pointer was added on principle (gap 3), not on these counts.
- **The games:** 23 of 24 ended by a leader's death and one at the 40
  turns the tool allows. The summary's count of advancements (42) holds
  only the units that changed type within their fight; one that waited
  for its side's choice is not in it. Its recruit section counts a
  choice of advancement as a recruit (the options stand in the recruit
  rows), and is not read.
- The outputs are `input_audit_round_0736_summary.txt` and
  `input_audit_round_0736_games.jsonl` in
  `training/metrics/audit_fixes_20261125/`. The log itself (7.9 MB) is
  not kept.

**Departure 2 (2026-11-27): the 24 games were played from the code of a
fix that is not in `main`.** The first attempt, on `main`'s code, stopped
at its fifth game on a defect (next heading). The count above is from the
branch `fix/inprocess-advance-mask` (b3f9bb12), which differs from `main`
by that fix alone.

### A defect found on the way: a game played without the inference server stops when a unit waits for its advancement

**In `main` from 0.38.0 to 0.38.17; the run is not touched; fixed on a
branch, merged at 0.38.18 on 2026-12-01.**

- **What happened.** `measure_games.py` plays in process: its player
  builds the legality masks in Python
  (`action_sampler._build_legality_masks`). In its fifth game (seed
  20261206, turn 9) a Spearman of side 2 had made a kill, had three
  types to become, and waited for its side's choice. The simulator
  refuses every other order while a unit waits. The Python masks did not
  know the wait: on the test's waiting state they offer one attack, 42
  moves and the end of turn, and none of the options. The player ordered
  a Cavalryman's move, the simulator refused it, and the game loop
  stopped on "a mask/simulator disagreement", as it is written to.
- **Why the run never met it.** Its games are served: the masks come
  from the core (`core_masks.rs`), which offers the options alone while
  a unit waits. The run's logs hold no refusal in the 16,384 round games
  and 6,400 match games played since round 609, and every game has its
  result.
- **What it touches.** Any game played without `--shared-inference`
  since the advancement choice was merged: it stops, loudly, at the
  first such advancement (the first four of the audit's games held
  none). No recorded result came from such a game.
- **Why the branch's gate did not catch it.** The advancement's tests
  checked the core's masks and the simulator, not the masks built in
  Python on a waiting state.
- **The fix** (`fix/inprocess-advance-mask`, b3f9bb12, pushed; CI green
  on both tiers): while a unit of the side waits, the recruit rows that
  hold its options are the only legal actors, each on the unit's hex, as
  the core has it. Two tests on the waiting state: the masks and both
  enumerations, and the raw player deciding in process at six seeds.
- **Merged into `main` at 0.38.18** (2026-12-01, on the user's word:
  "Yes, merge"). `main` had changed only its records and its version
  line since the branch was cut, so the merged code is the code CI
  passed; ruff and `tests/test_advancement_choice.py` (13 tests) were
  run again on the merged tree.

### The value estimate since the switch (read 2026-11-27, not registered)

Read because the value head's step grew (above). It is the reading of
`docs/value_reliability_prereg_20261120.md`, "What was found":
`training/metrics/value_reliability_20261120/where_optimism.py` on the
decision logs of 32 rounds, no game played and no network run. v is the
estimate at a decision and z the game's result for the side that
decides, both from −1 to +1; v − z over many decisions is the estimate's
optimism. The windows before the switch are that document's.

| v − z | Rounds 433 to 464 | 497 to 528 | 609 to 640 | 641 to 672 | 673 to 704 |
|---|---|---|---|---|---|
| All decisions (± 0.003) | +0.030 | +0.032 | +0.017 | +0.032 | +0.013 |
| Self games (± 0.001) | +0.037 | +0.036 | +0.025 | +0.035 | +0.021 |
| Against a past self (± 0.022) | −0.025 | +0.002 | −0.046 | +0.012 | −0.051 |
| First decision of own turn 2 (± 0.004) | −0.013 | −0.022 | −0.063 | −0.055 | −0.086 |
| First decision of own turn 3 | −0.095 | −0.111 | −0.155 | −0.142 | −0.171 |
| First decision of own turn 4 | −0.043 | −0.061 | −0.110 | −0.086 | −0.128 |
| First decision of own turn 5 | −0.025 | −0.037 | −0.090 | −0.061 | −0.095 |
| First decision of own turn 10 | +0.048 | +0.044 | +0.020 | +0.034 | +0.013 |
| The end-turn decision (± 0.003) | +0.026 | +0.033 | +0.030 | +0.046 | +0.034 |

- **The estimate's overall optimism has not grown since the switch.** It
  reads +0.013 to +0.032, against +0.030 and +0.032 in the two windows
  before.
- **At the start of its early turns the estimate is pessimistic, and
  more so since the switch** (the second half is corrected below: it was
  falling long before the switch). At the first decision of own turn 3 it
  reads 0.17 under the results in the last window, against 0.10 and 0.11
  before the switch; the same holds at turns 2, 4 and 5, each about 0.05
  lower than before. It did not come back over the 96 rounds: the last
  window is the lowest of the three.
- **A candidate cause, not established (refuted the same day, below):**
  since the switch a side does
  not know the enemy's faction until it sees an enemy unit, which early
  turns rarely do, and the value document found that the estimate
  follows the enemy's faction. Telling this cause from another needs the
  early decisions split by whether an enemy has been seen, which this
  tool does not do.
- **Whether this is what the head's growing step is working on is not
  established either.** The early pessimism is larger in the last window
  than in the one before, so if the head is being pushed against it, it
  has not shown yet.
- The outputs are `where_609_640.json`, `where_641_672.json` and
  `where_673_704.json` in `training/metrics/value_reliability_20261120/`.

#### Corrected the same day: the pessimism is the run's, not the switch's, and not the faction's

Two things written above are wrong, and both were told to the user that
morning: that the early pessimism grew at the switch, and the candidate
cause. Two readings show it, neither registered.

**1. It grew through the whole run.** The table above set the rounds
after the switch against windows that ended 80 and 144 rounds before it.
The two windows just before the switch were then read
(`where_545_576.json`, `where_577_608.json`), and with the value
document's earlier windows they give, at the first decision of a side's
own turn (v − z, each ± 0.004):

| Rounds | Turn 2 | Turn 3 | Turn 4 | Turn 5 |
|---|---|---|---|---|
| 1 to 32 | +0.043 | +0.053 | +0.049 | +0.016 |
| 177 to 208 | +0.057 | +0.025 | +0.062 | +0.074 |
| 241 to 272 | +0.032 | −0.037 | −0.004 | −0.012 |
| 283 to 314 | +0.010 | −0.075 | −0.036 | −0.035 |
| 393 to 424 | −0.002 | −0.096 | −0.063 | −0.049 |
| 465 to 496 | −0.029 | −0.122 | −0.074 | −0.053 |
| 497 to 528 | −0.022 | −0.111 | −0.061 | −0.037 |
| 545 to 576 | −0.027 | −0.117 | −0.068 | −0.051 |
| 577 to 608 | −0.043 | −0.141 | −0.094 | −0.072 |
| 609 to 640, after the switch | −0.063 | −0.155 | −0.110 | −0.090 |
| 641 to 672 | −0.055 | −0.142 | −0.086 | −0.061 |
| 673 to 704 | −0.086 | −0.171 | −0.128 | −0.095 |

At the third turn the estimate was optimistic until about round 200 and
pessimistic from round 250; the turns around it followed, and all have
gone on falling since. The last window before the switch already read −0.141 at turn 3.
The three windows after it read −0.155, −0.142 and −0.171: a
continuation, with no step that the switch can be given.

**2. It does not follow what the side knows of the enemy's faction**
(`early_faction.py`, written for this; a third of the games of rounds
673 to 704 and of rounds 577 to 608 replayed through the simulator, 1,365
games each, no network run; `early_faction_673_704.json`,
`early_faction_577_608.json`). At the first decision of each own turn,
the positions are split by whether the enemy unit types the side has
seen name the enemy's faction. That is what the faction input knows
since the switch; before it the side was told the faction outright, and
the same split is the control.

| v − z at the turn's first decision | Share named | All | Types name the faction | They do not |
|---|---|---|---|---|
| **After the switch, rounds 673 to 704** | | | | |
| Own turn 2 | 8% | −0.085 ± 0.007 | −0.313 ± 0.047 | −0.066 ± 0.008 |
| Own turn 3 | 55% | −0.170 ± 0.007 | −0.205 ± 0.018 | −0.128 ± 0.022 |
| Own turn 4 | 95% | −0.126 ± 0.007 | −0.120 ± 0.008 | −0.254 ± 0.083 |
| Own turn 5 | 100% | −0.095 ± 0.007 | −0.096 ± 0.008 | (1 position) |
| **Before the switch, rounds 577 to 608** | | | | |
| Own turn 2 | 8% | −0.052 ± 0.007 | −0.166 ± 0.045 | −0.043 ± 0.008 |
| Own turn 3 | 54% | −0.149 ± 0.007 | −0.171 ± 0.018 | −0.123 ± 0.020 |
| Own turn 4 | 95% | −0.101 ± 0.007 | −0.101 ± 0.009 | −0.107 ± 0.085 |
| Own turn 5 | 100% | −0.084 ± 0.007 | −0.084 ± 0.007 | (none) |

- **The candidate cause is refuted.** By its fourth turn a side can name
  the enemy's faction in 95% of positions, and by its fifth in all of
  them; the pessimism is there all the same (−0.126 and −0.095). I had
  written that early turns rarely see an enemy unit. That was a guess,
  and it is wrong from the third turn on.
- **Where the two groups can be told apart, the estimate is lower where
  the faction is named, not where it is unknown** (turn 2: −0.313
  against −0.066; turn 3: −0.205 against −0.128). A side that names the
  faction that early has seen an enemy unit early. So the estimate reads
  an early sighting as worse than it turns out. That holds before the
  switch too (−0.166 against −0.043 at turn 2), on 185 positions.
- **After against before, the same turns read 0.01 to 0.03 lower**
  (−0.033 ± 0.010 at turn 2, −0.021 at turn 3, −0.025 at turn 4, −0.011
  at turn 5): the size of one window's step in the run-long fall above.

**What stands after the correction.**
- The estimate is too low at the start of a side's second to eighth
  turns, by up to 0.17 at the third, and it has been falling there for
  some 450 rounds. It is the opening of the game: by the ninth turn the
  gap is back near zero.
- Its cause is not established. It is not the switch, and not the
  enemy's faction being unknown.
- Why it may matter for training (my reading, not measured): the weight
  of a decision is built from the result and the estimates that follow
  the decision (λ = 0.99). An estimate that dips over the opening and
  comes back by the ninth turn adds the same push to every decision made
  at a given point of the opening, whatever its merit: against the
  decisions made before the bottom of the dip, for those made after it.
  What that costs in play is not measured.
- Whether the value head's larger step of rounds 689 to 704 has to do
  with it is not established.

**`main` holds the run's code since 2026-11-26** (0.37.0 and 0.38.0, on
the user's word), and CI is green on it at 0.38.1 (14657e7e, both tiers).
The run still executes from the branch's worktree.

#### 2026-12-16: the opening's low estimate is the low point of the rise within a turn

"Corrected the same day" above reads the estimate at the first decision
of a side's turn, and leaves its cause open. The same files
(`where_*.json`) also hold the estimate less the result over all the
decisions of each turn (`by_own_turn`). The two were not set side by
side. Here they are, each first decision ± 0.004 and each turn ± 0.005:

| Rounds | Turn 2: first / all | Turn 3: first / all | Turn 4: first / all | Turn 5: first / all | Turn 3: all less first | All decisions of the game | The rise over a turn |
|---|---|---|---|---|---|---|---|
| 1 to 32 | +0.043 / +0.061 | +0.053 / +0.069 | +0.049 / +0.048 | +0.016 / +0.021 | 0.016 | +0.034 | +0.011 |
| 65 to 96 | +0.069 / +0.092 | +0.079 / +0.104 | +0.087 / +0.084 | +0.056 / +0.059 | 0.024 | +0.053 | +0.002 |
| 129 to 160 | +0.064 / +0.098 | +0.049 / +0.111 | +0.073 / +0.102 | +0.053 / +0.071 | 0.062 | +0.063 | +0.018 |
| 177 to 208 | +0.057 / +0.096 | +0.025 / +0.102 | +0.062 / +0.111 | +0.074 / +0.098 | 0.078 | +0.078 | +0.002 |
| 241 to 272 | +0.032 / +0.087 | −0.037 / +0.084 | −0.004 / +0.081 | −0.012 / +0.044 | 0.120 | +0.049 | +0.034 |
| 283 to 314 | +0.010 / +0.072 | −0.075 / +0.065 | −0.036 / +0.065 | −0.035 / +0.038 | 0.140 | +0.045 | +0.040 |
| 393 to 424 | −0.002 / +0.059 | −0.096 / +0.034 | −0.063 / +0.039 | −0.049 / +0.011 | 0.130 | +0.027 | +0.024 |
| 433 to 464 | −0.013 / +0.041 | −0.095 / +0.023 | −0.043 / +0.042 | −0.025 / +0.020 | 0.118 | +0.030 | +0.006 |
| 465 to 496 | −0.029 / +0.035 | −0.122 / +0.011 | −0.074 / +0.015 | −0.053 / −0.001 | 0.133 | +0.017 | +0.014 |
| 497 to 528 | −0.022 / +0.043 | −0.111 / +0.027 | −0.061 / +0.040 | −0.037 / +0.017 | 0.138 | +0.032 | +0.019 |
| 545 to 576 | −0.027 / +0.043 | −0.117 / +0.036 | −0.068 / +0.047 | −0.051 / +0.022 | 0.153 | +0.033 | +0.037 |
| 577 to 608 | −0.043 / +0.031 | −0.141 / +0.005 | −0.094 / +0.027 | −0.072 / +0.012 | 0.147 | +0.024 | +0.048 |
| 609 to 640 | −0.063 / +0.022 | −0.155 / −0.006 | −0.110 / +0.013 | −0.090 / +0.003 | 0.149 | +0.017 | +0.045 |
| 641 to 672 | −0.055 / +0.037 | −0.142 / +0.019 | −0.086 / +0.043 | −0.061 / +0.026 | 0.161 | +0.032 | +0.045 |
| 673 to 704 | −0.086 / +0.011 | −0.171 / −0.015 | −0.128 / +0.001 | −0.095 / −0.011 | 0.156 | +0.013 | +0.053 |

- **Over all the decisions of a turn, the estimate is right within 0.02
  in the opening.** At rounds 673 to 704 it reads +0.011, −0.015, +0.001 and
  −0.011 at turns 2 to 5, where the first decision reads −0.086 to
  −0.171.
- **The difference between a turn's first decision and the whole turn
  was in place by round 250 and has moved little since.** At turn 3 it
  is 0.12 at rounds 241 to 272 and between 0.12 and 0.16 in every window
  after.
- **What fell for 450 rounds is mostly the level of the whole turn.**
  From rounds 241 to 272 to rounds 673 to 704, turn 3's first decision
  fell by 0.13 (−0.037 to −0.171): 0.10 of it is the whole turn's
  level falling (+0.084 to −0.015) and 0.04 the difference growing. The
  whole turn's level fell as the optimism over all the game's decisions
  went (the column before last). That optimism had covered the first
  decision's low reading, which showed as it went.
- **So the opening has no bias of its own.** Its low reading is the rise
  within a side's turn, which `docs/value_reliability_prereg_20261120.md`
  has ("A correction to C1": the estimate rises as a side acts, and the
  enemy's turn takes it back), read at its lowest point. The rise is
  larger in the opening than over the game: at turn 3 the turn's mean
  stands 0.16 above its first decision, where over all turns a turn's
  last decision stands 0.05 above its first (the last column).
- **For training,** the paragraph above ("Why it may matter") supposed a
  dip that lasts over the opening. There is none: the rise is taken back
  at each turn. What a rise within a turn leaves in a decision's weight
  at λ = 0.99 is in the value document ("What the rise within a turn
  means for λ": about 6% of it from the middle of a turn).
- **Still open:** why the estimate rises as a side acts. My reading, not
  measured: the head rates what is on the board (the units recruited,
  the villages taken) above what the side is about to do with its gold
  and its moves. The loss counts every decision once, so it is right
  over a turn and not at each point of it.

**One window, registered before it is read** (2026-12-16): rounds 996 to
1027, the last 32 before the inputs were widened, among the games the
larger network is taught on; `where_optimism.py` as for the windows
above. If the reading above holds, own turn 3 reads below −0.10 at its
first decision, within ± 0.03 of zero over all its decisions, and the
difference is between 0.12 and 0.17. If the whole turn reads below
−0.05, the opening has a bias of its own at the loop's end and the
reading above is wrong for it. The 13 rounds on the widened inputs
(1028 to 1040) are read beside it, with no number set: they are few.

Read on the same window, with no number set: which decisions the rise
follows and where in the turn it sits (`turn_rise.py`, new: a turn's
rise split by the kind of decision each change comes after, the change
across the enemy's turn, and the estimate less the result by a
decision's place in its turn). One round outside the window, round 900,
was read while the script was written: there the rise of turns 2 to 5
follows the side's moves, its attacks take some of it back, and
recruits carry it at turn 1 only.

**A test with the network, registered before it is run** (2026-12-16;
`second_look.py`, new). On round 900, by a decision's place in its turn,
the estimate is low at the turn's first decision and steps up right
after it, while the result's mean does not change with the place: they
are the same sides of the same games. What differs at a turn's first
decision is the memory the network reads. It wrote it at its previous
decision, which was before the enemy's turn (`wesnoth_ai/memory.py`).
The test runs the network again, on the CPU, over its own stored games,
its memory carried along as in play. At a turn's first decision, and at
its fourth as a control, it runs the same position twice more: with the
memory it has just written (a second look at the same board), and with
the game-side's initial memory (no memory).

- **The sample:** the first 24 self games, in name order, of rounds 1009
  and 1025, each run by the network that played them (the `pi.pt` of
  rounds 1008 and 1024), over a game-side's first 12 own turns.
- **A check of the method:** the estimate run again comes out as logged,
  within 0.01 at every decision. If it does not, nothing below is read.
- **The number:** at the first decisions of own turns 2 to 5, the
  estimate with no memory less the estimate as played. If the low
  reading is the memory's, it is +0.05 or more, and the same difference
  at the fourth decisions is under half of it. Under +0.02 at the first
  decisions, the memory is not what carries the low reading.
- **Read beside it:** the second look less the first.
- **Seen while the script was tried,** on two games of round 897,
  outside the sample: at the first decisions of turns 2 to 5, +0.107
  with no memory and +0.018 on a second look; at the fourth decisions,
  +0.031 and −0.005; run again less logged, 0.0003 on average and 0.002
  at most.
- **Read beside it, for the choice of action:** the KL from the action
  distribution as played to the one each of the two gives, at first and
  at fourth decisions, by its unbiased estimate (the played action's
  log probability as played less its log probability there). No number
  set. It says how far the memory moves the choice, not which choice is
  better: that takes games.

**Results (2026-12-16).**

*The registered window.*

| Rounds | Turn 2: first / all | Turn 3: first / all | Turn 4: first / all | Turn 5: first / all | Turn 3: all less first | All decisions of the game | The rise over a turn |
|---|---|---|---|---|---|---|---|
| 996 to 1027 | −0.087 / −0.005 | −0.105 / −0.022 | −0.063 / +0.009 | −0.066 / −0.004 | 0.084 | +0.010 | +0.041 |
| 1028 to 1040, widened inputs | −0.092 / −0.000 | −0.105 / −0.021 | −0.074 / −0.003 | −0.085 / −0.025 | 0.084 | −0.003 | +0.044 |

- **Own turn 3, rounds 996 to 1027:** the first decision reads −0.105 ±
  0.004 (registered: below −0.10; it holds), the whole turn −0.022 ±
  0.005 (registered: within ± 0.03; it holds, and the −0.05 that would
  have shown a bias of the opening's own is not reached), and the
  difference is 0.084 (registered: 0.12 to 0.17; **it does not hold**).
- **So the reading stands, and one statement of it was wrong:** that the
  difference "has moved little" since round 250. That was so to rounds
  673 to 704 and not after. Four more windows were read to see when (not
  registered):

| Rounds | Turn 3: first decision | Turn 3: all decisions | All less first | The rise over a turn |
|---|---|---|---|---|
| 673 to 704 | −0.171 | −0.015 | 0.156 | +0.053 |
| 737 to 768 | −0.164 | −0.011 | 0.154 | +0.064 |
| 801 to 832 | −0.158 | −0.008 | 0.150 | +0.072 |
| 865 to 896 | −0.146 | −0.011 | 0.134 | +0.055 |
| 929 to 960 | −0.143 | −0.030 | 0.113 | +0.065 |
| 996 to 1027 | −0.105 | −0.022 | 0.084 | +0.041 |
| 1028 to 1040 | −0.105 | −0.021 | 0.084 | +0.044 |

- **The first decision's low reading was lowest about round 700 and has
  been shrinking since,** the whole turn staying right. "Falling since
  about round 250", as the status had it, was out of date.
- **The widened inputs change nothing here:** rounds 1028 to 1040 read
  as the window before them.

*Where in the turn* (`turn_rise_996_1027.json`; no number was set). The
estimate less the result by a decision's place in its turn, each ± 0.004
to 0.006:

| Own turn | 1st decision | 2nd | 3rd | 4th | 5th | 6th | 7th |
|---|---|---|---|---|---|---|---|
| 2 | −0.087 | −0.041 | −0.007 | +0.008 | +0.030 | +0.041 | +0.044 |
| 3 | −0.105 | −0.052 | −0.035 | −0.026 | −0.016 | −0.005 | +0.004 |
| 4 | −0.063 | −0.002 | −0.010 | +0.005 | +0.001 | +0.011 | +0.015 |
| 5 | −0.066 | −0.003 | −0.016 | +0.006 | −0.001 | +0.011 | +0.010 |
| 6 | −0.050 | +0.003 | −0.008 | +0.010 | +0.006 | +0.011 | +0.010 |
| 7 | −0.041 | +0.008 | −0.003 | +0.008 | +0.005 | +0.008 | +0.007 |
| 8 | −0.019 | +0.026 | +0.015 | +0.024 | +0.018 | +0.021 | +0.017 |

- **From the fourth turn on, the low reading is at the turn's first
  decision alone:** the second decision is already right. At turns 2 and
  3 it comes back over about five decisions.
- **By the kind of decision** (the same file): over a turn the estimate
  rises after the side's moves (+0.114 to +0.176 a turn at turns 2 to 5,
  over 7 to 10 moves), falls after its attacks (−0.068 and −0.095 at
  turns 4 and 5), and falls across the enemy's turn (−0.120 to −0.090).
  Recruits carry it at turn 1 only (+0.075 over 5.6 recruits). Part of
  the rise late in a turn is the result's own: the decisions past a
  turn's tenth belong to sides that win more (the result's mean is flat
  over a turn's first eight decisions).

*The test with the network* (`look_1009.json`, `look_1025.json`: 48
games, 15,254 decisions run again).

- **The method's check holds:** the estimate run again differs from the
  logged one by 0.0002 on average and 0.0022 at most (registered: within
  0.01 at every decision).

| Own turns | Decision of the turn | The estimate less the result | With no memory, less as played | A second look, less the first | KL to no memory | KL to the second look | Decisions |
|---|---|---|---|---|---|---|---|
| 2 to 5 | first | −0.055 ± 0.008 | +0.105 ± 0.005 | +0.015 ± 0.001 | +0.114 ± 0.021 | +0.005 ± 0.004 | 384 |
| 2 to 5 | fourth | +0.021 ± 0.010 | +0.052 ± 0.006 | −0.005 ± 0.001 | +0.095 ± 0.029 | +0.005 ± 0.002 | 384 |
| 1 | first | −0.019 ± 0.008 | +0.000 ± 0.000 | −0.008 ± 0.002 | +0.000 ± 0.000 | +0.011 ± 0.014 | 96 |
| 1 | fourth | +0.030 ± 0.015 | +0.015 ± 0.003 | −0.005 ± 0.001 | +0.006 ± 0.020 | +0.003 ± 0.002 | 95 |
| 2 | first | −0.072 ± 0.009 | +0.102 ± 0.007 | +0.002 ± 0.001 | +0.064 ± 0.032 | −0.002 ± 0.003 | 96 |
| 2 | fourth | +0.016 ± 0.011 | +0.075 ± 0.006 | −0.001 ± 0.001 | +0.110 ± 0.040 | +0.002 ± 0.004 | 96 |
| 3 | first | −0.088 ± 0.010 | +0.127 ± 0.009 | +0.006 ± 0.001 | +0.139 ± 0.049 | +0.000 ± 0.007 | 96 |
| 3 | fourth | −0.016 ± 0.013 | +0.075 ± 0.008 | −0.002 ± 0.001 | +0.099 ± 0.065 | −0.002 ± 0.002 | 96 |
| 4 | first | −0.008 ± 0.015 | +0.089 ± 0.009 | +0.022 ± 0.002 | +0.161 ± 0.043 | +0.017 ± 0.011 | 96 |
| 4 | fourth | +0.033 ± 0.017 | +0.041 ± 0.012 | −0.007 ± 0.002 | −0.021 ± 0.077 | +0.007 ± 0.004 | 96 |
| 5 | first | −0.054 ± 0.019 | +0.103 ± 0.009 | +0.031 ± 0.002 | +0.091 ± 0.049 | +0.005 ± 0.008 | 96 |
| 5 | fourth | +0.052 ± 0.028 | +0.015 ± 0.015 | −0.009 ± 0.002 | +0.192 ± 0.052 | +0.014 ± 0.005 | 96 |
| 6 to 10 | first | −0.037 ± 0.012 | +0.085 ± 0.009 | +0.028 ± 0.002 | +0.136 ± 0.021 | +0.004 ± 0.003 | 472 |
| 6 to 10 | fourth | +0.012 ± 0.011 | +0.011 ± 0.008 | −0.006 ± 0.001 | +0.153 ± 0.025 | +0.000 ± 0.002 | 470 |
| 11 on | first | +0.013 ± 0.015 | +0.057 ± 0.011 | +0.021 ± 0.003 | +0.206 ± 0.049 | +0.011 ± 0.005 | 164 |
| 11 on | fourth | +0.048 ± 0.020 | +0.010 ± 0.010 | −0.005 ± 0.001 | +0.139 ± 0.039 | −0.000 ± 0.003 | 164 |

- **The registered number:** at the first decisions of own turns 2 to 5,
  the estimate with no memory stands +0.105 ± 0.005 above the estimate
  as played (+0.105 and +0.106 in the two rounds). Registered: +0.05 or
  more if the low reading is the memory's; **it holds.** At the fourth
  decisions the same difference is +0.052 ± 0.006, 49% of the first's,
  where under half was registered: it holds by the letter and is not
  resolved from half, so that condition is at its boundary.
- **Why the control sits at the boundary** (read after the result, not
  registered): at turns 2 and 3 the memory still lowers the fourth
  decision's estimate by 0.075 and 0.075, and from turn 6 on by 0.011 ±
  0.008, while it lowers the first decision's by 0.085 to 0.127 at every
  turn to the tenth. That is the low reading's own shape in the logs
  above: it comes back over about five decisions at turns 2 and 3, and
  in one decision from turn 4 on.
- **So the low reading at a turn's first decision is the memory's.** The
  memory the network reads there, written before the enemy's turn,
  lowers its estimate by about 0.10. Without a memory the estimate reads
  high at both places (by +0.050 at the first decision and +0.073 at the
  fourth, turns 2 to 5): the memory brings it down, to within 0.02 at
  the fourth decision and 0.06 too far at the first. "No memory" is a
  test, not a better estimate: in the self-play rounds the network meets
  an empty memory at a game's first decision only.
- **A second look restores part of it from turn 4 on, and nothing at
  turns 2 and 3:** +0.002 and +0.006 at turns 2 and 3, +0.022 and +0.031
  at turns 4 and 5, +0.028 at turns 6 to 10, where the logs' step from
  the first decision to the second is 0.05 to 0.06. So a memory written
  on the present board is part of what the second decision has, not all:
  the rest comes with the first action itself. At fourth decisions a
  second look changes the estimate by −0.005.
- **The choice of action is not particular at a turn's first decision.**
  Removing the memory moves the action distribution as far at the fourth
  decision as at the first (KL 0.114 ± 0.021 and 0.095 ± 0.029 at turns
  2 to 5, 0.136 and 0.153 at turns 6 to 10), and a second look moves it
  by 0.006 at first decisions and 0.002 at fourth, over all turns. What
  is particular at a turn's first decision is the estimate.
- **For training it costs noise, not direction.** At a decision the
  estimate is the weight's baseline (`tools/pg_game_pass.py`,
  `lambda_weights`): it is a function of the history before the action,
  so an error in it biases nothing. In the weights of the decisions
  before it, a later estimate counts for 1 − λ = 1% a decision at λ =
  0.99. The value head's own loss is what pushes against the low
  reading, and it has shrunk since round 700.
- **Still open:** why the memory read after the enemy's turn lowers the
  estimate. Not measured: whether the larger network, which has the same
  memory, does the same (its matches do not log its estimates).

### After the verdict: the run goes on (written 2026-11-27 17:50, before the match at round 736)

The user, on 2026-11-27: "Well, I'll be back in two days. Let's see it
keep training until then." So the run is not stopped at round 736. It has
no round limit (`--max-rounds` is 0), holds the machine awake
(`--keep-awake`), and a round with its games takes at most 190 MB of the
disk's 1,577 GB free.

- **What is read, as before:** each match, with its rounds' checks, in
  the table above; the value head's cross-entropy with each.
- **One number, written before its matches exist:** the mean of the
  matches from round 752 on, as many as have landed when the user is
  back (eight are expected, rounds 752 to 864), less the mean of the
  seven matches of rounds 640 to 736, with its standard error (about 7.6
  for eight against seven, the matches taken as independent). It answers
  "has the level risen since round 640?". Over 2 standard errors either
  way is said so; otherwise it is recorded as "no change read". It is a
  reading, not a kill criterion.
- **If the run stops:**
  - by a kill criterion of its own (a round that does not check out, a
    refusal): it stays stopped, and the round is recorded;
  - by dying with no message, as on 2026-11-19: it is relaunched with the
    launch's command from the same worktree, which resumes from its
    markers, and the gap is recorded. The user's words above are taken
    to cover that, and nothing else;
  - by a restart of the machine: nothing can relaunch it before the user
    signs in.
- **Nothing else changes:** no merge, no move of the run to the main
  checkout, no new measurement that needs the GPU.

#### Match 9 (round 752, 2026-11-28 00:26): +183.7 ± 14.0, the second low match in a row

594 of 800. The count is the switch match's, a coincidence again: the
checkpoint is round 752's own (`9ee420f3…`), and seed by seed it shares
595 outcomes with match 8 (`match_pairs_0736_0752.json`). Its games are
ordinary: 800 decided by a leader's death, no turn ended for a side or
left unplayed, 18.4 turns on average.

- **Against the level fixed in "After the verdict"** (the seven matches
  of rounds 640 to 736, +205.6 ± 5.5): −21.9 ± 15.1, 1.5 standard errors.
  It is the first of the matches that number will pool.
- **Matches 8 and 9 average +177.6 ± 9.8,** where the six before them
  (rounds 640 to 720) average +211.3 ± 6.0: −33.7 ± 11.5. The split was
  chosen after seeing the matches, as on 2026-11-27, so its 2.9 standard
  errors overstate the evidence; and the same caution failed the other
  way twice that day. It is recorded, not read.
- **No kill criterion is met.** The loop's criterion 1 is two matches in
  a row more than 3 standard errors under its first match (+39.2 ±
  12.4).

**Rounds 737 to 752 check out** (2026-11-27 18:54 to 2026-11-28 00:13,
19.9 minutes a round; `round_checks_721_to_752.json`).

| | Rounds 593 to 608 | Rounds 721 to 736 | Rounds 737 to 752 |
|---|---|---|---|
| Exact check (limit 1e-4) | 7.4e-6 | 9.0e-6 | 9.2e-6 (8.8e-6 to 9.7e-6) |
| Gradient's norm | 50.0 | 62.7 | 60.7 (48.8 to 95.0) |
| of which the value head | 35.2 | 46.7 | 44.6 (27.5 to 84.7) |
| Update's norm | 0.0068 | 0.0091 | 0.0094 (0.0091 to 0.0097) |
| of which the value head | 0.0032 | 0.0041 | 0.0047 |
| of which the trunk | 0.0057 | 0.0076 | 0.0076 |
| of which the weapon head | 0.0007 | 0.0020 | 0.0022 |
| Value head's cross-entropy | 0.398 ± 0.008 | 0.407 ± 0.007 | 0.395 ± 0.008 (0.359 to 0.473) |
| Decisions in the pass | 58,180 | 62,210 | 62,090 |
| Pass, seconds | 912 | 1,021 | 982 |

- **The exact check holds,** every gradient is finite, and the console
  holds no warning. The check's reading goes on creeping up (9.7e-6 at
  its largest, ten times under the limit).
- **The update's norm is at its highest** (0.0094, 39% over the level
  before the switch), and the value head's gradient stays large for a
  second span (44.6, eleven rounds of sixteen over 40.1). Its
  cross-entropy reads 0.395 ± 0.008, as before the switch.
- **The pointer's weights at round 752**
  (`pointer_weights_round_0752.json`): keys 1.31e-4 (1.15e-4 at round
  736); the queries have moved 1.64e-4 (weights) and 1.89e-4 (bias).
- **Advancements chosen:** 93 in round 752's 128 games (0.73 a game),
  57% another type than the first; 564 in the match's 800 games (0.71 a
  game), 53% another type than the first
  (`advance_choices_round_0752.json`, `advance_choices_match_0752.json`).

#### The current network against its own recent selves (read 2026-11-28, not registered)

Read because two matches came in low: a second view of strength that
costs nothing, from the run's own games. Each round plays 26 games
against one past self drawn from the pool, both sampling at temperature
1 under the round's rules (`past_self.py`, `past_self_609_to_752.json`).

| Rounds | Past self | Rounds that met one | Won by the current network |
|---|---|---|---|
| 609 to 752 | from the switch on (rounds 624 to 736), 2 to 123 rounds older | 12 | 134 of 312 (42.9% ± 2.8) |
| 609 to 752 | at most 16 rounds older | 5 | 55 of 130 (42.3% ± 4.3) |
| 609 to 752 | from before the switch | 132 | 2,043 of 3,432 (59.5% ± 0.8) |
| 465 to 608 | at most 96 rounds older | 25 | 339 of 650 (52.2% ± 2.0) |
| 1 to 544 | at most 16 rounds older | 63 | 868 of 1,638 (53.0% ± 1.2) |

- **Since the switch the current network has lost more than it has won
  against its own selves of the new rules:** 42.9% over twelve rounds,
  2.5 standard errors under one half (2.9 with the standard error taken
  over the twelve rounds, 2.4 points). Before the switch the same kind
  of game read 52 to 53%.
- **It holds against a self that is nearly the same network** (2 to 14
  rounds older: 11, 10, 10, 14 and 10 wins of 26). A network cannot lose
  that much in a few steps, so if the reading is real it is not a loss
  of strength. It would be something in how such a game is played.
- **It is not the runner's two seats.** In the self games, where one
  network plays both, the player the runner calls A wins 49.6% and 49.9%
  of the 14,688 games since the switch (50.8% before): no asymmetry
  between the two players when both are the current network.
- **What differs in a game against a past self** is that the two
  players are two checkpoints. Both sample at temperature 1 with the
  same settings and both are logged (checked on round 752's games); only
  the current one's decisions are trained on. Whether a game between two
  checkpoints treats its two players alike under the new rules is not
  established.
- **What it would mean for the matches, if real:** a match is also a
  game between two checkpoints, with the candidate as the player the
  runner calls A. A handicap on that place would lower every match since
  the switch alike and leave the differences between matches as they
  are.
- **It is twelve rounds, found by looking after two low matches.** Twice
  on 2026-11-27 a pattern of this size did not survive the next match.

**A second number, fixed before its games exist:** the share the current
network wins against past selves from round 624 on, over the rounds from
753 on only (six of rounds 737 to 752 drew one, 26 games each), against
one half, with its standard error over rounds. Under one half by
2 standard errors when the user is back: reported as "the current
network loses to its recent selves", and the cause is looked for before
any match is read further. Otherwise: "not confirmed".

#### Match 10 (round 768, 2026-11-28 06:02): +195.2 ± 14.3

604 of 800; round 768's own checkpoint (`8ceefcdb…`), 800 games decided
by a leader's death, no turn ended for a side or left unplayed, 18.2
turns on average; 606 outcomes shared with match 9
(`match_pairs_0752_0768.json`).

**The two numbers fixed before their data, so far** (both are read when
the user is back; these are running counts):

| | So far | Against |
|---|---|---|
| Matches from round 752 on | 2 matches, +189.5 ± 10.0 | rounds 640 to 736, +205.6 ± 5.5: −16.1 ± 11.4 |
| Wins against past selves from round 624 on, rounds 753 on | 52 of 104 over 4 rounds (12, 12, 13 and 15 of 26), 50.0% ± 2.7 over rounds | one half |

**Rounds 753 to 768 check out** (2026-11-28 00:26 to 05:49, 20.2 minutes
a round; `round_checks_737_to_768.json`).

| | Rounds 593 to 608 | Rounds 737 to 752 | Rounds 753 to 768 |
|---|---|---|---|
| Exact check (limit 1e-4) | 7.4e-6 | 9.2e-6 | 9.0e-6 (8.4e-6 to 9.7e-6) |
| Gradient's norm | 50.0 | 60.7 | 57.0 (45.7 to 70.7) |
| of which the value head | 35.2 | 44.6 | 39.6 (21.6 to 59.2) |
| Update's norm | 0.0068 | 0.0094 | 0.0088 (0.0083 to 0.0094) |
| of which the value head | 0.0032 | 0.0047 | 0.0040 |
| Value head's cross-entropy | 0.398 ± 0.008 | 0.395 ± 0.008 | 0.390 ± 0.006 (0.341 to 0.418) |
| Decisions in the pass | 58,180 | 62,090 | 63,160 |
| Pass, seconds | 912 | 982 | 993 |

- **The exact check holds,** every gradient is finite, and the console
  holds no warning.
- **The update's norm has come down through the span,** from 0.0094 at
  round 753 to 0.0083 at round 768, and the value head's step with it
  (0.0040).
- **The pointer's weights at round 768**
  (`pointer_weights_round_0768.json`): keys 1.50e-4 (1.31e-4 at round
  752); the queries have moved 1.85e-4 (weights) and 2.10e-4 (bias).
- **Advancements chosen:** 139 in round 768's 128 games (1.09 a game),
  54% another type than the first; 573 in the match's 800 games (0.72 a
  game), 60% another type than the first
  (`advance_choices_round_0768.json`, `advance_choices_match_0768.json`).

### The user's return (2026-11-30 11:56): the two numbers, and 160 rounds read at once

**The run went on untouched.** From round 769 to round 928 it did not
stop, warn or refuse, and every round has its 230 game-sides.

**The watching failed.** The session that records the matches was not
woken between 2026-11-28 06:05 and the user's return: the notice of the
match at round 784 reached it two days late. So the ten matches of
rounds 784 to 928 are entered here together, against the rule that
results are written as the run goes. Nothing was lost (the run keeps its
own log), and nothing had to be relaunched; had the run died in that
time, nobody would have restarted it.

**Number 1: the matches from round 752 on are 14 Elo under those of
rounds 640 to 736, at the edge of 2 standard errors**
(`match_line_0752_on.json`).

| | Matches | Mean |
|---|---|---|
| Rounds 640 to 736 | 7 | +205.6 ± 5.5 |
| Rounds 752 to 912, landed at the user's return | 11 | +191.2 ± 4.3 |
| **Difference** | | **−14.4 ± 7.0** |

- It is 2.1 standard errors, over the 2 that was to be said so: the
  level since round 752 is lower than that of rounds 640 to 736.
- The match at round 928 landed two minutes after the return (+208.4 ±
  14.6). With it the difference is −13.0 ± 6.9, 1.9 standard errors. One
  match moves the reading across the line, so it is not a firm one.
- **What the whole series says is plainer: no change in 300 rounds**
  (`match_line_0624_to_0928.json`). The twenty matches from the switch
  average +195.6 ± 3.2, and a line through them is flat: −0.01 ± 0.03
  Elo a round. The twelve from round 752 are flat too (+0.05 ± 0.08).
  The twenty scatter by 15.4 Elo around their mean, where a match's own
  standard error is 14.3 (chi-square 22.5 on 19): the scatter of one
  constant level. The high stretch of rounds 640 to 720 and the low
  matches 1 and 8 are what twenty draws from one level look like.
- Against the switch match's reading of round 608's network (+183.7 ±
  14.0) the twenty read +11.9 ± 14.4: a gain from the four fixes is not
  established, and neither is a loss.

**Number 2: the current network does not lose to its recent selves; it
does not beat them either** (`past_self_753_to_928.json`).

- Over rounds 753 to 928, 56 rounds drew a past self from round 624 on:
  the current network won 740 of 1,456 games, 50.8% ± 1.3 (standard
  error over rounds). "The current network loses to its recent selves"
  is not confirmed. The 42.9% of rounds 609 to 752 was chance, and no
  defect in how such a game is played is suspected any more.
- One half is itself a reading. Before the switch the same games read
  52 to 53%, as a loop that gains slowly would. Since round 753 the
  network is no better than its own selves of 1 to 300 rounds before on
  the new rules, which agrees with the flat matches.

**Rounds 769 to 928 check out** (`round_checks_769_to_928.json`).

| Rounds | Exact check (limit 1e-4) | Gradient's norm | of which the value head | Update's norm | of which the value head | Value head's cross-entropy |
|---|---|---|---|---|---|---|
| 593 to 608, before the switch | 7.4e-6 | 50.0 | 35.2 | 0.0068 | 0.0032 | 0.398 ± 0.008 |
| 737 to 752 | 9.2e-6 | 60.7 | 44.6 | 0.0094 | 0.0047 | 0.395 ± 0.008 |
| 769 to 784 | 8.9e-6 | 55.5 | 37.5 | 0.0083 | 0.0034 | 0.399 ± 0.006 |
| 785 to 800 | 8.9e-6 | 65.2 | 50.2 | 0.0081 | 0.0031 | 0.414 ± 0.008 |
| 801 to 816 | 8.8e-6 | 57.9 | 41.4 | 0.0079 | 0.0030 | 0.398 ± 0.007 |
| 817 to 832 | 8.7e-6 | 58.0 | 41.3 | 0.0078 | 0.0027 | 0.404 ± 0.007 |
| 833 to 848 | 8.4e-6 | 58.1 | 42.5 | 0.0076 | 0.0026 | 0.407 ± 0.007 |
| 849 to 864 | 8.2e-6 | 60.4 | 44.6 | 0.0077 | 0.0028 | 0.412 ± 0.008 |
| 865 to 880 | 8.2e-6 | 55.8 | 40.0 | 0.0074 | 0.0023 | 0.406 ± 0.008 |
| 881 to 896 | 7.9e-6 | 53.7 | 37.1 | 0.0071 | 0.0021 | 0.397 ± 0.009 |
| 897 to 912 | 7.7e-6 | 50.9 | 34.3 | 0.0072 | 0.0020 | 0.398 ± 0.007 |
| 913 to 928 | 7.9e-6 | 46.9 | 27.6 | 0.0072 | 0.0020 | 0.404 ± 0.006 |

- **The exact check holds in every round** (7.3e-6 to 9.5e-6), every
  gradient is finite, and the console holds no warning since the
  relaunch of 2026-11-25.
- **The update's growth has undone itself.** Its norm rose from 0.0068
  before the switch to 0.0094 at round 752, and has come back to 0.0072.
  The value head's step is now at 0.0020, under its level before the
  switch (0.0032). Neither the rise nor the fall is explained, and
  neither showed in the matches. (Corrected 2026-12-01: this said the
  value head's step "made most of the rise". The trunk's did, 0.0057 to
  0.0076, three fifths of the squared rise against the value head's
  quarter.)
- **The value head reads its games as it did before the switch** (0.397
  to 0.414 by span, against 0.398). Its early-turn pessimism was not
  read again.
- **One pass ran long:** round 920's took 2,168 s, 1.5 times over the
  usual, with one group at 6.3 decisions a second for 21 minutes (08:32
  to 08:53 on 2026-11-30). The rounds before and after are ordinary;
  something else had the machine or the card.
- **The pointer's weights at round 928**
  (`pointer_weights_round_0928.json`): keys 1.82e-4 (1.50e-4 at round
  768); the queries have moved 2.53e-4 (weights) and 2.94e-4 (bias).
- **The match at round 928's games are ordinary:** 800 decided by a
  leader's death, no turn ended for a side or left unplayed; 527
  advancements chosen (0.66 a game), 58% another type than the first
  (`advance_choices_match_0928.json`).

#### Match 21 (round 944, 2026-11-30 17:13): +204.7 ± 14.5

**612 of 800: the level is where it was.** This match was entered as it
landed.

- **The twenty-one matches of rounds 624 to 944** average +196.0 ± 3.1,
  and the line through them is flat (−0.003 ± 0.032 Elo a round;
  `match_line_0624_to_0944.json`). They scatter by 15.2 Elo around their
  mean, where a match's own standard error is 14.3 (chi-square 22.9 on
  20). Against the switch match they read +12.3 ± 14.3.
- **Number 1, with this match:** the thirteen matches from round 752
  average +193.5 ± 3.9, 12.1 ± 6.8 under the seven of rounds 640 to 736
  (1.8 standard errors; `match_line_0752_on.json`). It read 2.1 at the
  user's return and 1.9 with round 928: the two matches since have drawn
  it in.
- **Number 2, with these rounds:** over rounds 753 to 944 the current
  network won 822 of 1,612 games against its selves from round 624 on,
  51.0% ± 1.2 over 62 rounds (`past_self_753_to_944.json`).
- **Seed by seed against the match at round 928**
  (`match_pairs_0928_0944.json`): the same map, sides and factions on
  all 800 seeds, another checkpoint, the same outcome on 599 (514 if the
  two were independent; correlation 0.30).
- **Rounds 929 to 944 check out** (`round_checks_913_to_944.json`): the
  exact check reads 7.5e-6 to 8.8e-6, every gradient is finite, and the
  console holds no warning. The value head's cross-entropy is 0.410 ±
  0.007.
- **The update's norm is rising again:** 0.0072 at round 929, 0.0080 at
  round 944 (0.0076 over the span, against 0.0072 over rounds 913 to
  928). The trunk's step went from 0.0066 to 0.0069 between the two
  spans and the value head's from 0.0020 to 0.0025. It is unexplained,
  as the rise to round 752 and the fall after it were.
- **The pointer's weights** (`pointer_weights_round_0944.json`): keys
  1.80e-4 (1.82e-4 at round 928); the queries have moved 2.53e-4
  (weights) and 2.92e-4 (bias) from the switch, as at round 928.
- **The games are ordinary:** 800 decided by a leader's death, no turn
  ended for a side or left unplayed; 578 advancements chosen (0.72 a
  game), 58% another type than the first
  (`advance_choices_match_0944.json`). Round 944's own 128 games hold 86
  choices, 47% another type than the first
  (`advance_choices_round_0944.json`).

#### Match 22 (round 960, 2026-11-30 22:45): +181.4 ± 14.0

**592 of 800: inside the scatter of one level.** It is one standard
error under the mean of the series.

- **The twenty-two matches of rounds 624 to 960** average +195.4 ± 3.0,
  and the line through them is flat (−0.014 ± 0.030 Elo a round;
  `match_line_0624_to_0960.json`). They scatter by 15.1 Elo around their
  mean, where a match's own standard error is 14.3 (chi-square 23.9 on
  21). Against the switch match they read +11.7 ± 14.3.
- **Number 1, with this match:** the fourteen matches from round 752
  average +192.7 ± 3.8, 12.9 ± 6.7 under the seven of rounds 640 to 736
  (1.9 standard errors; `match_line_0752_on.json`).
- **Number 2, with these rounds:** over rounds 753 to 960 the current
  network won 845 of 1,664 games against its selves from round 624 on,
  50.8% ± 1.2 over 64 rounds (`past_self_753_to_960.json`).
- **Seed by seed against the match at round 944**
  (`match_pairs_0944_0960.json`): the same map, sides and factions on
  all 800 seeds, another checkpoint, the same outcome on 598 (502 if the
  two were independent; correlation 0.32).
- **Rounds 945 to 960 check out** (`round_checks_929_to_960.json`): the
  exact check reads 7.9e-6 to 8.7e-6, every gradient is finite, and the
  console holds no warning. The value head's cross-entropy is 0.404 ±
  0.007.
- **The update's norm went on rising, and the value head's step makes
  most of it:**

  | Rounds | Update's norm | Trunk's step | Value head's step | Value head's gradient |
  |---|---|---|---|---|
  | 913 to 928 | 0.0072 | 0.0066 | 0.0020 | 27.6 |
  | 929 to 944 | 0.0076 | 0.0069 | 0.0025 | 29.1 |
  | 945 to 960 | 0.0085 | 0.0071 | 0.0041 | 34.2 |

  The value head's step doubled while its gradient grew by a quarter.
  Rounds 849 to 864 had a larger gradient (44.6) and a smaller step
  (0.0028), so the gradient's size does not account for it.
- **One reading of why, not yet a comparison**
  (`adam_agreement.py`, `adam_agreement_round_0960.json`). Under Adam a
  step grows when the gradients of successive rounds point the same way.
  That is read from Adam's saved average of the last rounds' gradients
  against those rounds' own gradient norms: 0 for unrelated rounds, 1
  for rounds that all push one way.

  | Group, at round 960 | Agreement between rounds | Adam's average, against what unrelated rounds would give |
  |---|---|---|
  | Value head | +0.055 | 11.2 against 8.2 |
  | Encoder | +0.052 | 1.32 against 0.94 |
  | Trunk | +0.001 | 8.91 against 8.87 |

  The value head's rounds agree a little, the trunk's not at all. The
  run keeps Adam's state for its latest round only, so no reading
  exists from the low stretch around round 912 to set this one
  against. It is read again at each match from here; until the step
  falls back and a second reading stands beside this one, the rise
  stays unexplained.
- **The pointer's weights** (`pointer_weights_round_0960.json`): keys
  1.76e-4 (1.80e-4 at round 944); the queries have moved 2.52e-4
  (weights) and 2.92e-4 (bias) from the switch.
- **The games are ordinary:** 800 decided by a leader's death, no turn
  ended for a side or left unplayed; 576 advancements chosen (0.72 a
  game), 57% another type than the first
  (`advance_choices_match_0960.json`). Round 960's own 128 games hold
  100 choices, 59% another type than the first
  (`advance_choices_round_0960.json`).

#### Match 23 (round 976, 2026-12-01 04:03): +198.7 ± 14.3

**607 of 800: the level again.**

- **The twenty-three matches of rounds 624 to 976** average +195.5 ±
  3.0, and the line through them is flat (−0.009 ± 0.028 Elo a round;
  `match_line_0624_to_0976.json`). They scatter by 14.8 Elo around their
  mean, where a match's own standard error is 14.3 (chi-square 23.9 on
  22). Against the switch match they read +11.8 ± 14.3.
- **Number 1, with this match:** the fifteen matches from round 752
  average +193.1 ± 3.7, 12.5 ± 6.6 under the seven of rounds 640 to 736
  (1.9 standard errors; `match_line_0752_on.json`).
- **Number 2, with these rounds:** over rounds 753 to 976 the current
  network won 927 of 1,820 games against its selves from round 624 on,
  50.9% ± 1.2 over 70 rounds (`past_self_753_to_976.json`).
- **Seed by seed against the match at round 960**
  (`match_pairs_0960_0976.json`): the same map, sides and factions on
  all 800 seeds, another checkpoint, the same outcome on 613 (499 if the
  two were independent; correlation 0.38).
- **Rounds 961 to 976 check out** (`round_checks_945_to_976.json`): the
  exact check reads 7.8e-6 to 8.8e-6, every gradient is finite, and the
  console holds no warning. The value head's cross-entropy is 0.407 ±
  0.009.
- **The update's norm has turned down:** 0.0087 at round 960, 0.0077 at
  round 976 (0.0080 over the span). The value head's step fell from
  0.0047 to 0.0026 between those two rounds; the trunk's stayed at
  0.0070.
- **The pointer's weights** (`pointer_weights_round_0976.json`): keys
  1.75e-4 (1.76e-4 at round 960); the queries have moved 2.54e-4
  (weights) and 2.93e-4 (bias) from the switch.
- **The games are ordinary:** 800 decided by a leader's death, no turn
  ended for a side or left unplayed; 555 advancements chosen (0.69 a
  game), 58% another type than the first
  (`advance_choices_match_0976.json`). Round 976's own 128 games hold
  101 choices, 50% another type than the first
  (`advance_choices_round_0976.json`).

#### Match 24 (round 992, 2026-12-01 09:23): +197.6 ± 14.3

**606 of 800: the level again.**

- **The twenty-four matches of rounds 624 to 992** average +195.6 ±
  2.9, and the line through them is flat (−0.007 ± 0.026 Elo a round;
  `match_line_0624_to_0992.json`). They scatter by 14.5 Elo around their
  mean, where a match's own standard error is 14.3 (chi-square 24.0 on
  23). Against the switch match they read +11.9 ± 14.3.
- **Number 1, with this match:** the sixteen matches from round 752
  average +193.4 ± 3.6, 12.2 ± 6.5 under the seven of rounds 640 to 736
  (1.9 standard errors; `match_line_0752_on.json`). This number cannot
  settle a gap of that size: its standard error cannot fall under the
  5.5 of the seven early matches, however many matches follow.
- **Number 2, with these rounds:** over rounds 753 to 992 the current
  network won 979 of 1,950 games against its selves from round 624 on,
  50.2% ± 1.1 over 75 rounds (`past_self_753_to_992.json`). The five
  such rounds since round 976 read low together, 52 of 130 (10, 14, 10,
  8 and 10 of 26). A stretch this low has come and gone before (the
  42.9% of rounds 609 to 752).
- **By the self's age, found by looking** (the same file's six bands,
  three and three). Against a self at most 96 rounds older the current
  network won 468 of 884 (52.9% ± 1.7); against one 97 or more rounds
  older, 511 of 1,066 (47.9% ± 1.5). Neither is 2 standard errors from
  one half, and the split was made after seeing the bands. The older
  half's 47.9% is about 14 Elo under even: the sign and the size of
  number 1, on other games. It is not read as a loss. The two together
  say that the network has not gained on its selves of rounds 624 to
  880, and may have lost a little.
- **Seed by seed against the match at round 976**
  (`match_pairs_0976_0992.json`): the same map, sides and factions on
  all 800 seeds, another checkpoint, the same outcome on 581 (507 if the
  two were independent; correlation 0.25).
- **Rounds 977 to 992 check out** (`round_checks_961_to_992.json`): the
  exact check reads 7.9e-6 to 9.0e-6, every gradient is finite, and the
  console holds no warning. The value head's cross-entropy is 0.404 ±
  0.008.
- **The update's norm is 0.0078 over the span** (0.0075 to 0.0081). The
  value head's step fell again, from 0.0032 to 0.0021, its level of
  rounds 897 to 928; the trunk's is 0.0071.
- **The value head's move over these sixteen rounds is the least
  straight read so far:** 0.75, where the eight spans before read 0.89
  to 0.97 and unrelated rounds would read 0.59, at 0.52 learning rates a
  weight a round (`group_steps_value_head.json`, now nine spans). It is
  one span. It is read again at the next matches, to tell a push that
  weakens from a swing.
- **The pointer's weights** (`pointer_weights_round_0992.json`): keys
  1.73e-4 (1.75e-4 at round 976); the queries have moved 2.55e-4
  (weights) and 2.96e-4 (bias) from the switch.
- **The games are ordinary:** 800 decided by a leader's death, no turn
  ended for a side or left unplayed; 605 advancements chosen (0.76 a
  game), 60% another type than the first
  (`advance_choices_match_0992.json`). Round 992's own 128 games hold
  91 choices, 55% another type than the first
  (`advance_choices_round_0992.json`).

#### Match 25 (round 1008, 2026-12-04 03:41): +188.3 ± 14.1

**598 of 800: inside the scatter, and the first match played from the
main checkout** (the run stopped after round 996 on 2026-12-01 and went
on from round 997 on 2026-12-03; departure 12 of the loop's
registration).

- **The twenty-five matches of rounds 624 to 1008** average +195.3 ±
  2.9, and the line through them is flat (−0.010 ± 0.025 Elo a round;
  `match_line_0624_to_1008.json`). They scatter by 14.2 Elo around their
  mean, where a match's own standard error is 14.3 (chi-square 24.2 on
  24). Against the switch match they read +11.6 ± 14.3.
- **Number 1, with this match:** the seventeen matches from round 752
  average +193.1 ± 3.5, 12.5 ± 6.5 under the seven of rounds 640 to 736
  (1.9 standard errors; `match_line_0752_on.json`).
- **Number 2, with these rounds:** over rounds 753 to 1008 the current
  network won 1,081 of 2,132 games against its selves from round 624 on,
  50.7% ± 1.1 over 82 rounds (`past_self_753_to_1008.json`). The seven
  such rounds since round 992 read 102 of 182 (14, 12, 16, 16, 14, 18
  and 12 of 26): the low stretch of rounds 977 to 992 (52 of 130) has
  gone as it came.
- **By the self's age, the split of match 24:** against a self at most
  96 rounds older, 496 of 936 (53.0% ± 1.6); against one 97 or more
  rounds older, 585 of 1,196 (48.9% ± 1.4), about 8 Elo under even
  where match 24 read 14. Still no loss read, and no gain.
- **Seed by seed against the match at round 992**
  (`match_pairs_0992_1008.json`): the same map, sides and factions on
  all 800 seeds, another checkpoint, the same outcome on 592 (502 if the
  two were independent; correlation 0.30). The games of round 992's
  match carry the worktree's `code_version` (0.36.2) and these `main`'s
  (0.38.22).
- **Rounds 993 to 1008 check out** (`round_checks_977_to_1008.json`),
  four of them before the stop and twelve after: the exact check reads
  7.4e-6 to 8.4e-6, every gradient is finite, no round's record carries
  a warning, and the console holds nothing but the stop and the
  relaunch. The value head's cross-entropy is 0.402 ± 0.009.
- **The large gradients of rounds 997 and 998 did not last.** The value
  head's part read 91.7 and 72.2 there, then 51.7, 22.4, 35.4, 24.4,
  24.6, 50.1, 28.1, 22.0, 16.9 and 39.3 over rounds 999 to 1008. The
  span's mean is 40.7, where the span before read 41.3. Round 997's is
  the fourth largest of the 544 rounds that record it (465 to 1008;
  rounds 609, 567 and 791 read 103.9, 92.9 and 92.2). Two hard rounds,
  not a change.
- **The update's norm is 0.0074 over the span** (0.0073 to 0.0077). The
  value head's step is 0.0022 (0.0021 over the span before), and the
  trunk's fell from 0.0071 to 0.0068.
- **The value head moves nearly straight again:** 0.92 over these
  sixteen rounds, at 0.54 learning rates a weight a round
  (`group_steps_value_head.json`, now ten spans). The 0.75 of rounds 977
  to 992 was a swing of one span, not the push weakening.
- **The pointer's weights** (`pointer_weights_round_1008.json`): keys
  1.75e-4 (1.73e-4 at round 992); the queries have moved 2.59e-4
  (weights) and 2.99e-4 (bias) from the switch.
- **The games are ordinary:** 800 decided by a leader's death, no turn
  ended for a side or left unplayed; 579 advancements chosen (0.72 a
  game), 54% another type than the first
  (`advance_choices_match_1008.json`). Round 1008's own 128 games hold
  110 choices, 52% another type than the first
  (`advance_choices_round_1008.json`).
- **Three passes ran long:** 1,742 s at round 995, 1,294 s at round 996
  and 1,248 s at round 999, where a pass takes about 900 s. The first
  two fall in the hour before the merge of 2026-12-01 (11:00), which
  was prepared beside the run (its tests and lint); what slowed round
  999's is not known.

#### Match 26 (round 1024, 2026-12-04 09:08): +203.5 ± 14.4

**611 of 800: the level again.**

- **The twenty-six matches of rounds 624 to 1024** average +195.6 ±
  2.8, and the line through them is flat (−0.004 ± 0.023 Elo a round;
  `match_line_0624_to_1024.json`). They scatter by 14.0 Elo around their
  mean, where a match's own standard error is 14.3 (chi-square 24.6 on
  25). Against the switch match they read +11.9 ± 14.3.
- **Number 1, with this match:** the eighteen matches from round 752
  average +193.6 ± 3.4, 12.0 ± 6.4 under the seven of rounds 640 to 736
  (1.9 standard errors; `match_line_0752_on.json`).
- **Number 2, with these rounds:** over rounds 753 to 1024 the current
  network won 1,170 of 2,288 games against its selves from round 624 on,
  51.1% ± 1.0 over 88 rounds (`past_self_753_to_1024.json`). The six
  such rounds since round 1008 read 89 of 156 (16, 13, 16, 16, 12 and 16
  of 26).
- **By the self's age, the split of match 24:** against a self at most
  96 rounds older, 541 of 1,014 (53.4% ± 1.6); against one 97 or more
  rounds older, 629 of 1,274 (49.4% ± 1.4), about 4 Elo under even. It
  read 14 under at match 24 and 8 at match 25. The split's two halves
  are no nearer to saying "loss" than when it was made.
- **Seed by seed against the match at round 1008**
  (`match_pairs_1008_1024.json`): the same map, sides and factions on
  all 800 seeds, another checkpoint, the same outcome on 599 (504 if the
  two were independent; correlation 0.32).
- **Rounds 1009 to 1024 check out** (`round_checks_993_to_1024.json`):
  the exact check reads 7.7e-6 to 8.7e-6, every gradient is finite, no
  round's record carries a warning, and the console holds nothing but
  the rounds and the match.
- **The value head's cross-entropy is 0.384 ± 0.007,** the lowest of
  the twenty-six spans of sixteen rounds since the switch (the others
  read 0.390 to 0.414, 0.402 on average). One span of twenty-six must be
  the lowest, and this one is 0.006 under the next; it is not read as a
  change. The value head's gradient is at the low end too, 29.1 ± 3.8
  (the spans read 27.6 to 50.2), with one hard round, 1011 (79.7, on
  games read at 0.457).
- **The update's norm is 0.0074 over the span** (0.0071 to 0.0075). The
  value head's step is 0.0021, and the trunk's 0.0068.
- **The value head moves less straight again: 0.84** over these sixteen
  rounds, at 0.51 learning rates a weight a round
  (`group_steps_value_head.json`, now eleven spans). The last three
  spans read 0.75, 0.92 and 0.84, where the eight before read 0.89 to
  0.97: two of the three are under every one of the eight. What I wrote
  at match 25, "a swing of one span, not the push weakening", was more
  than one span could say. The push may be weakening; three spans do not
  settle it, and unrelated rounds would read 0.59.
- **The pointer's weights** (`pointer_weights_round_1024.json`): keys
  1.79e-4 (1.75e-4 at round 1008); the queries have moved 2.61e-4
  (weights) and 3.01e-4 (bias) from the switch.
- **The games are ordinary:** 800 decided by a leader's death, no turn
  ended for a side or left unplayed; 557 advancements chosen (0.70 a
  game), 57% another type than the first
  (`advance_choices_match_1024.json`). Round 1024's own 128 games hold
  147 choices, 57% another type than the first
  (`advance_choices_round_1024.json`).

### The value head is still pushed one way (read 2026-12-01, not registered)

**The value head is not at rest: at round 976 its first layer is still
moving in a nearly constant direction, at half to one learning rate a
weight a round.** This repeats on rounds 464 to 976 what
`docs/value_reliability_prereg_20261120.md` read on rounds 0 to 208
("the value head is held by the learning rate"). It was read to explain
the rises of the update's norm, flagged here since round 752. It is no
reading of strength.

**How straight a group moves over sixteen rounds** (`group_steps.py`;
`group_steps_value_head.json`, `group_steps_trunk.json`). The run keeps
a checkpoint every 16 rounds. The distance between two of them is set
against the norms of the sixteen steps between: 0 if the steps were
unrelated in direction, 1 for a straight line. Adam's averaging alone
makes sixteen steps of unrelated gradients read 0.59.

| Rounds | Value head: straightness | Value head: learning rates a weight a round | Trunk: straightness | Trunk: learning rates a weight a round |
|---|---|---|---|---|
| 593 to 608 | 0.96 | 0.77 | 0.58 | 0.15 |
| 737 to 752 | 0.97 | 1.14 | | |
| 833 to 848 | 0.95 | 0.65 | | |
| 897 to 912 | 0.92 | 0.50 | | |
| 913 to 928 | 0.92 | 0.49 | 0.59 | 0.18 |
| 929 to 944 | 0.89 | 0.61 | | |
| 945 to 960 | 0.97 | 1.00 | 0.59 | 0.19 |
| 961 to 976 | 0.94 | 0.79 | 0.59 | 0.19 |
| 977 to 992 (added with match 24) | 0.75 | 0.52 | | |
| 993 to 1008 (added with match 25) | 0.92 | 0.54 | | |
| 1009 to 1024 (added with match 26) | 0.84 | 0.51 | | |

- **The trunk moves as unrelated rounds would** (0.58 to 0.59 against
  0.59), and so does the encoder (0.60 on the last two spans).
- **The value head moves nearly straight** (0.89 to 0.97), before the
  switch as after it. Of its squared move, 96 to 99% is in its first
  layer (`value_head.0.weight`, 384 by 384). The ninth span, rounds 977
  to 992, reads lower, 0.75 ("Match 24"); the tenth, rounds 993 to 1008,
  reads 0.92 again ("Match 25"); the eleventh, rounds 1009 to 1024,
  reads 0.84 ("Match 26"). Two of the last three spans are under every
  one of the first eight, so the push may be weakening since round 976.
- **Its pace is half to one learning rate a weight a round** (root mean
  square). A weight whose gradient keeps one sign and one size moves one
  learning rate a round under Adam. The trunk's weights move 0.15 to
  0.19.
- **The update's latest rise is this pace changing.** From rounds 913
  to 928 to rounds 945 to 960 the value head's step doubled (0.0020 to
  0.0041) while the trunk's went from 0.0066 to 0.0071.
- **The rise to round 752 was mostly the trunk's.** Its step went from
  0.0057 before the switch to 0.0076 at rounds 737 to 752, and the value
  head's from 0.0032 to 0.0047: three fifths and a quarter of the
  update's squared rise (`round_checks_721_to_752.json`). The record of
  round 928 gave it to the value head, wrongly, and is corrected there.
- **Why either pace swings is not explained.**

**The direction holds across the run** (`tensor_drift.py`,
`tensor_drift_value_head_0_weight.json`), read on the first layer at
thirteen checkpoints from round 464 to round 976.

- From round 464 to round 976 the layer went 1.235, where the twelve
  moves between the checkpoints add up to 1.454: 85% of a straight line
  over 512 rounds. That is 63% of the farthest a weight goes at one
  learning rate a round, and 6.5% of the layer's norm.
- Two neighbouring spans' moves have a cosine of +0.73 to +0.96. Spans
  about 300 rounds apart still read +0.6 to +0.8, and the first span
  against the last two reads +0.31 and +0.41.
- It is not one line all the way. The lowest pair is +0.04 (rounds 801
  to 864 against 945 to 960, 100 rounds apart), so the direction swings
  between spans around a part that all of them share.
- It is not a rescaling. The layer's norm stays at 18.92 to 18.95, and a
  move's cosine with the layer itself is −0.06 to +0.09.

**A guess of mine, rejected** (`adam_agreement.py`,
`adam_agreement_round_0960.json`, `adam_agreement_round_0976.json`):
that the step's size follows how much the rounds' gradients agree. The
agreement is the mean cosine between two different rounds' gradients,
read from Adam's saved average and those rounds' gradient norms.

| Round | Value head's step | Agreement: value head | Agreement: trunk | Agreement: encoder |
|---|---|---|---|---|
| 960 | 0.0047 | +0.055 | +0.001 | +0.052 |
| 976 | 0.0026 | +0.091 | +0.000 | −0.001 |

- The agreement rose while the step fell by nearly half, so it does not
  set the step's size.
- What the two readings do show fits the table above. A round's
  gradient on the value head is mostly that round's own noise (a cosine
  of 0.05 to 0.09 with another round's), with a small part that keeps
  its direction, and Adam's step follows that part. The trunk's
  gradient has no such part.
- The reading promised "at each match" in match 22's record stops here:
  its question is answered.

**What this says, and what it does not.**
- It says the value head has not arrived where its gradient sends it,
  nearly 800 rounds after the first reading, and that the learning rate
  still sets how fast it goes.
- It does not say whether that place is fixed and far, or moves as the
  trunk and the play change. Both read the same here.
- It does not say what this costs. The policy's weight is the outcome
  less this estimate, so an estimate that lags enters every step; no
  match measures that.
- The value head's cross-entropy does not show it (0.40 throughout). A
  game's outcome is mostly not predictable from one position, so a
  small gain in the estimate does not move that number.
- The user's rulings stand and are not reopened here: one learning rate
  for the whole network (2026-11-21), and no refit of the value head
  outside the loop (2026-11-23).

### What the steps add up to, and how deterministic the policy is (read 2026-12-16, not registered)

**The policy grew steadily more deterministic from round 1 to about
round 740, and has not since. The trunk's moves over separate spans do
share a direction, small and the same through the whole run.** Both are
read from files the run left (its logs, its checkpoints every 16
rounds); neither was registered, and neither is a reading of strength.

**How deterministic the policy is** (`played_logp.py`,
`played_logp_1_1025.json`). Each decision logs the log probability the
policy gave the action it sampled. Its mean over a round's 102 self
games estimates minus the policy's mean entropy at the positions it
meets: nearer 0 is more deterministic. Every 32nd round was read; each mean is
± 0.01 to 0.02, the games as units.

| Round | All decisions | Attacks | Moves | Recruits | End of turn |
|---|---|---|---|---|---|
| 1 | −1.195 | −0.496 | −1.500 | −1.732 | −0.373 |
| 129 | −1.016 | −0.374 | −1.303 | −1.357 | −0.312 |
| 257 | −0.959 | −0.364 | −1.202 | −1.311 | −0.302 |
| 385 | −0.843 | −0.318 | −1.081 | −1.063 | −0.271 |
| 513 | −0.826 | −0.316 | −1.063 | −1.049 | −0.273 |
| 609 | −0.760 | −0.295 | −0.967 | −0.943 | −0.259 |
| 673 | −0.739 | −0.285 | −0.930 | −0.908 | −0.272 |
| 737 | −0.661 | −0.274 | −0.814 | −0.852 | −0.252 |
| 801 | −0.706 | −0.274 | −0.876 | −0.927 | −0.237 |
| 865 | −0.765 | −0.283 | −0.966 | −0.905 | −0.256 |
| 929 | −0.706 | −0.249 | −0.908 | −0.809 | −0.225 |
| 993 | −0.733 | −0.261 | −0.932 | −0.897 | −0.223 |
| 1025 | −0.736 | −0.288 | −0.931 | −0.870 | −0.241 |

- **From −1.19 at round 1 to −0.66 at round 737, and between −0.77 and
  −0.66 since.** Moves and recruits carry it (−1.50 to −0.81 and −1.73
  to −0.85).
- **The matches rose over the same stretch:** +39.2 at the start, +120.7
  at rounds 128 to 160, and +195.6 ± 2.8 with no trend over rounds 624
  to 1024 (`docs/simple_loop_prereg_20261117.md` and "Match 26" above).
  The matches play the policy as it samples, so a policy that
  concentrates on its own first choices can gain there by that alone:
  the start network read 75 Elo lower sampling than at the reference's
  decode.
  `docs/status.md` has the same of the rounds before this loop ("The
  rounds mostly sharpen the sampled policy toward its own argmax ...
  That headroom is finite").
- **Whether the choices themselves improved was not read then. It is
  since:** the match of round 1040's network at the reference's decode,
  played on 2026-12-16, reads +231.1 ± 15.1, against the start
  network's +114.7 ± 6.5 and round 208's +152.2 ± 13.5
  (`docs/loop_pure_match_prereg_20261120.md`, "A second match"). The
  loop improved the network's choices, and sampling now costs it 21.5 ±
  21.0 Elo where it cost the start network 75.5 ± 14.0. The earlier
  matches were played before the rules' change of round 609, which that
  document allows for.

**Whether separate spans' moves share a direction** (`span_cosines.py`,
`span_cosines_0_1024.json`). A group's move over a span is the
difference of its weights between two checkpoints 16 rounds apart; the
cosine between two spans' moves is read. Adam's step averages the last
rounds' gradients, so with gradients that share nothing two touching
spans still read 0.38, spans one apart 0.07, spans four apart 0.0024,
and less beyond. So the pairs four spans apart or more are read (64
rounds between them at least). The error is from leaving each span out
in turn, since the pairs share spans.

| Group | Weights | Rounds 0 to 256 | Rounds 256 to 512 | Rounds 512 to 768 | Rounds 768 to 1024 | The first quarter with the last | All pairs |
|---|---|---|---|---|---|---|---|
| Trunk | 14,198,451 | +0.024 ± 0.004 | +0.007 ± 0.002 | +0.020 ± 0.003 | +0.010 ± 0.003 | +0.011 ± 0.002 | +0.013 ± 0.001 |
| Target head (where to move, attack, recruit) | 294,912 | +0.019 ± 0.017 | +0.035 ± 0.012 | +0.048 ± 0.014 | −0.003 ± 0.013 | +0.017 ± 0.008 | +0.017 ± 0.003 |
| Weapon head | 149,380 | +0.043 ± 0.026 | +0.002 ± 0.030 | +0.047 ± 0.040 | −0.022 ± 0.040 | the group changed shape between them | +0.017 ± 0.011 |
| Memory's write | 443,136 | +0.119 ± 0.046 | −0.019 ± 0.030 | +0.014 ± 0.037 | −0.026 ± 0.018 | +0.022 ± 0.028 | +0.022 ± 0.013 |
| Value head | 167,475 | +0.818 ± 0.030 | +0.776 ± 0.040 | +0.692 ± 0.048 | +0.575 ± 0.077 | +0.198 ± 0.063 | +0.455 ± 0.033 |

- **The trunk's moves share a direction: +0.0125 ± 0.0012 over all such
  pairs,** where two unrelated directions of that size scatter by
  0.0003. It reads +0.0137 at four spans apart and +0.0108 at 32 (512
  rounds), it is above zero in each quarter, and the first quarter's
  moves share it with the last's (+0.0108 ± 0.0017): one direction for
  the whole run.
- **This corrects "The trunk moves as unrelated rounds would" above.**
  Inside one span it does: a part of about 1% of a move's square cannot
  be seen in sixteen steps. Across spans it adds up. Over the 1,024
  rounds the trunk went 1.27, where spans that share nothing would give
  0.78 (1.09 with Adam's averaging) and a straight line 6.14.
- **Derived from those:** the part that keeps its direction grows as the
  number of spans, the rest as its root. They are equal after about 154
  spans, 2,463 rounds; over this run's 1,024 rounds about 29% of the
  trunk's squared move is the part that keeps its direction and the rest
  is the rounds' own noise.
- **The constant part is the policy's training.** The value's loss does
  not reach the trunk: the pass takes the value head's loss on the
  trunk's output detached (`WesnothModel.value_logits_detached`; the
  second step of the loop in `docs/simple_loop_prereg_20261117.md`), and
  has since the loop's first round. The trunk's whole gradient is
  the policy's term, the sum of the decisions' weights times the
  gradient of the played action's log probability. The step is Adam's
  with no weight decay, so no part of a move is a pull on the weights
  themselves.
  - **Corrected the same day.** This bullet first said (0.48.5 and
    0.48.6) that the value's loss reaches the trunk, that the weights
    cannot tell whose part it is, and that two passes on the card would.
    That was wrong: I had not read the pass's loss before writing it.
    No pass is needed.
- **It is everywhere in the trunk, and it is not a change of scale**
  (`trunk_direction.py`, `trunk_direction_0_1024.json`: the pairs'
  summed dot products, split by tensor).
  - Each of the eight layers holds 8 to 19% of the shared part, where an
    even split is 12.5%. The last layer holds the most (18.5%) and moves
    the most (15.8% of the squared moves).
  - The four kinds of matrix hold it about as they move: the
    feed-forward's first matrix 24% (32% of the squared moves), its
    second 35% (31%), the attention's input matrices 30% (28%), its
    output matrix 10% (9%). Biases and norms hold under 1% together.
  - A span's move reads +0.0006 with the weights at its start (−0.003
    to +0.004 over the 64 spans), and the trunk's norm went from 182.890
    to 182.896. So the moves do not scale the weights, and the pairs'
    cosine is the same +0.0125 with that part taken out.
- **The target head's moves share a direction in the first three
  quarters (+0.019 ± 0.017, +0.035 ± 0.012, +0.048 ± 0.014) and none in
  the last (−0.003 ± 0.013),** rounds 768 to 1024, where the policy has
  stopped getting more deterministic. The last quarter is lower than the
  two before it by 2 to 3 of these errors: suggestive, not established.
- **Limits.** One run, nothing registered, and the errors are rough. The
  inputs changed at rounds 545 and 609 and λ at round 465, inside the
  second and third quarters. The encoder changed shape at the first of
  those and the weapon head at the second, so their moves across it do
  not exist. The two smallest heads (385 and 770 weights) are too small
  to read this way.

**What this says, and what it does not.**
- It says the loop's first 740 rounds concentrated the policy and that
  this has stopped. The matches have been level since round 624.
- It says a round's gradient in the trunk is mostly that round's own
  noise, with a small part that keeps its direction: the same finding as
  for the value head above, some fifty times smaller.
- It says the policy's training has pushed the trunk one small way for
  the whole run, the last quarter included (+0.0096 ± 0.0033), where
  the matches are level and the policy no longer concentrates. So it
  does not say the loop has stopped learning.
- It does not say what the constant part does to play, nor whether more
  games a round, or another weight for a decision, would change the
  share. Those are the user's to weigh, and nothing here was tried.
