# How large should self-play's steps be for the larger network?

**Status:** read on 2026-12-26: **the rate is 5e-6** ("Results").
Registered 2026-12-25, before anything below was read. Nothing
here waits for the user's word: the learning rate is "the one number
expected to be tuned, and a change is a numbered departure"
(`docs/simple_loop_prereg_20261117.md`).

## In short

The larger network's own games (step 7 of
`docs/large_network_prereg_20261204.md`) are planned at the small loop's
learning rate, 1e-5. Nobody has checked that this rate suits a network ten
times larger. If it is twice too high, weeks of self-play gain nothing. If
it is half what it should be, they gain a quarter less than they could. Step
7's own matches, one about every 33 hours with an error of 13 Elo, would
need weeks to show either. Two matches at a stop of the teaching, about 75
minutes in all, set the rate beforehand.

## The idea

- **A step is mostly luck.** Each round, 128 games push every weight one
  small step. Most of that push depends on which games happened to be
  played, and a small part is what the games teach. The small loop's
  weights moved as luck alone would move them, apart from a small common
  direction (`docs/status.md`, "What the small loop's steps add up to").
- **Lessons add up, and luck wanders.** Lessons point the same way round
  after round. Luck points somewhere else each time: after 100 rounds it has
  gone as far as 10 steps in a line, not 100. But a trained network pushed
  in a random direction plays worse.
- **So there is a best rate.** At twice the rate a round teaches twice as
  much, and its luck costs four times as much.
- **What luck costs can be read without waiting for it:** push the network
  by luck alone, and let it play.

## What is read

The trial round of 2026-12-25 (`training/metrics/loop_trial_20261225/`)
takes one self-play step from the average of the teaching's weights at step
9,000. Self-play would start from such a network. That one step is nearly
all luck, so it serves here as the push.

1. **Beside the run, on the processor (about two hours at idle priority):**
   the network with that step taken 10 times over, and with it taken back 10
   times over (`networks.py`). How far do its choices move? That is the KL
   from the network as it stands to the pushed one, per decision, on the
   first four of the teaching's eight held-out games (2,642 decisions;
   `kl.py`). The two ways are averaged.
2. **In games, at a stop of the run (about 75 minutes):** the same with the
   step taken n times over. n is chosen so that this KL is about 0.15 nats:
   n = 10·√(0.15 / the KL of reading 1), rounded, never under 5 nor over 40.
   Each of the two pushed networks plays 400 games against the reference as
   the legs' matches do, on the first and the second half of the seeds of
   step 9,000's match (`matches.py`).

   **L** is what the push costs: the Elo of the network as it stands (+113.1
   ± 12.9) minus that of the two together. Its error is about 15 Elo, since
   all play the same seeds.

**Why both ways:** what the step teaches helps one of the two and hurts the
other. Their mean leaves the cost of having been pushed.

**Why 0.15 nats:** averaging the teaching's weights took away 0.118 nats of
such luck at step 7,000 and gained 54.6 ± 17.8 Elo
(`training/metrics/ema_match_20261221/prereg.md`). That is 464 Elo a nat, so
0.15 nats should cost about 70 Elo: enough for two matches to see.

## The rule

**The rate is 3e-6 · n / √L, rounded down to one figure.** Where L comes out
under 30 Elo, two of its errors, 30 is used.

| L, Elo lost | n = 5 | n = 10 | n = 20 | n = 40 |
|---|---|---|---|---|
| 30 or less | 2e-6 | 5e-6 | 1e-5 | 2e-5 |
| 60 | 1e-6 | 3e-6 | 7e-6 | 1e-5 |
| 100 | 1e-6 | 3e-6 | 6e-6 | 1e-5 |
| 150 | 1e-6 | 2e-6 | 4e-6 | 9e-6 |

Step 7 then starts at that rate, higher or lower than 1e-5, by a numbered
departure. It stays one rate for every weight.

Where the rule comes from:

- **At the best rate, luck takes half of what a round teaches.** Then luck
  costs just as much as the network gains. (At x times 1e-5 the lessons
  bring g·x, for some g, and luck takes K·x². What is left is largest at x =
  g/2K, where it is K·x².)
- **The network should gain about 0.13 Elo a round:** what the small one
  gained between +140, where step 7 should start, and +190 (398 to 488
  rounds, `training/metrics/self_play_timing_20261222/from_average_9000.txt`).
  So the rate to look for is the one whose luck costs 0.13 Elo a round.
- **At 1e-5 a round's luck costs 1.5 · L / n²,** since n steps in a line go
  as far as the luck of n² rounds. The 1.5: an optimizer's first step moves
  every weight alike. Later ones follow the games more closely, and move
  play 1.3 to 1.9 times as much at the same length (five made-up networks,
  `first_step.py`).
- **Rounded down,** because half the best rate still keeps three quarters of
  the gain, and twice the best rate keeps none of it.

Tried on the small loop, whose luck is on record (6e-4 nats a round,
`training/metrics/players_kl_20261219/pairs.jsonl`; 0.28 Elo a round at the
price above), it gives 7e-6. That loop ran at 1e-5 and gained.

**If the rate is still too high,** the matches stand still. So when a
straight line through the last eleven matches (160 rounds, about two weeks)
does not rise, the rate is halved, by a numbered departure. This also covers
the later stages, where the gains shrink and the best rate with them.

- **Changed on 2026-12-25 at 23:50, before the matches: the line goes through
  the matches at the present rate, eleven at least and the last sixteen at
  most.** Read again at every match, a line through the last eleven alone
  halves a right rate within 480 rounds in half of all runs (`halving.py`, by
  draws). The new form does so in 8%. It catches a rate twice too high within
  320 rounds in 91% of them, where the old one did in 99%.
- **`line.py` reads it from the loop's folder,** at every match, with step 7's
  test below. Tried on the small loop's 66 matches (2026-12-26), it finds the
  test met at round 288, the first time it can be read. It would have halved
  the rate at round 480, on a slope of -0.004 ± 0.045 Elo a round. That loop
  climbed again afterwards, with λ at 0.99 since round 465. The next time is
  round 864, in the middle of its flat stretch.

**My guess** is a rate between 2e-6 and 2e-5. Two arguments disagree. Ten
times more weights make a step about three times longer, which asks for about
2e-6. But in the teaching one step carries the luck of about 60 such rounds,
and the luck of its last 5 to 25 steps together costs only 0.09 to 0.17
nats, which asks for about 1.3e-5.

## Kill criteria

- A display reset ends the matches. Each is cut at 60 minutes. If one of the
  two has fewer than 300 decisive games, its missing games are played at a
  later stop, and nothing is decided before. (After a reset, the STOP file
  in the match's folder is deleted first.)
- If one game-side holds more than half of reading 1's KL, that KL says
  little about the other games, and n is 20. (In November a step whose KL
  sat on a few game-sides cost nothing in games:
  `docs/trunk_step_match_prereg_20261111.md`.)
- If the trial takes no step, both readings wait for the next trial. The
  trial's two networks are kept until the matches are read.
- If step 7 starts before the matches are read, the rule is used with L = 70
  and the n that reading 1 gives. Without reading 1 either, 1e-5 stays.

## What it does not show

- **That the larger network gains what the small one did.** Two known
  differences work against each other: its win estimate is poorer (a round
  teaches about 0.7 as much, `training/metrics/value_probe_20261222/`), and
  most of the small one's climb was at λ = 1, where step 7 plays at the 0.99
  that should teach more. If it gains half as much, the best rate is 0.7
  times the rule's.
- **That luck's cost keeps adding up.** Self-play may pull its network back
  where luck has hurt it. The loss then levels off, and a higher rate would
  do better, with an average of the weights as the player, as in the
  teaching. Step 7's own stored networks can tell once there are some.
  - **The small loop's say that it adds up** (looked at on 2026-12-26, in
    readings of 2026-12-19 that were made for another question:
    `training/metrics/players_kl_20261219/pairs.jsonl`). Round 1040's network
    plays 0.005 nats a decision away from the one 16 rounds before it, then
    0.046 at 80 rounds, 0.062 at 176, 0.084 at 240, 0.155 at 304, 0.130 at 368
    and 0.185 at 432. (Round 736's, at 304, chooses more sharply than the
    others.) A loop that pulled its network back would show a distance that
    stops growing. So a higher rate with an average for a player has nothing
    for it there. By the rule's arithmetic an average of that loop's level stretch
    would play 11 to 25 Elo better than its last network. No match was played
    for that: 1,600 games would read it to 9.
- **That the cost grows with the square of the rate.** One size of push is
  played, and one round's luck.
- **What another rate does to the win estimate,** which learns at the same
  one.

**Step 7's own test will mostly say nothing.** It asks its matches at rounds
128, 144 and 160 to stand about 45 Elo above the first. At 0.13 Elo a round
the network has gained about 20 by then, so the test would fail more than
nine times in ten, even at the right rate.

- **So the departure that sets the rate puts another test in its place**
  (added on 2026-12-25 at 23:50): the loop trains the larger network once a
  straight line through its last twenty matches rises by more than three of
  its errors. At 0.13 Elo a round that is four of them, after 304 rounds or
  about 25 days.

## Results

| Reading | Value |
|---|---|
| 1: KL at 10 steps, one way and the other | 0.0980 and 0.0950 nats a decision, 0.0965 on average |
| n | 12 (12.47) |
| 2: the two matches, and L | +111.4 ± 18.3 and +36.6 ± 17.5 (400 games each); L = 40 ± 16 Elo |
| The rate | **5e-6** |

**Reading 1 (2026-12-25, 23:33).** 2,642 decisions each way. One game-side
holds 35% of the KL at most, so n stands as computed. The push behaves as
luck should: taken either way, it leaves the network further from the small
network's players, by about as much as it moves it (0.084 and 0.097 nats).

**What it says before the matches (written 2026-12-25, 23:39).**

- Twelve steps should then move the choices by 0.139 nats and cost about 64
  Elo at the price above. The rule would give 4e-6.
- With n = 12 the rule gives between 2e-6 (L = 150) and 6e-6 (L = 30 or
  less). So whatever the matches say, step 7 starts below the planned 1e-5.
  They choose how far below.

**Reading 2 (2026-12-26, 01:01 to 02:13).** The network pushed one way won
262 of 400 games, pushed the other way 221 of 400. Unpushed it won 526 of
the 800 they share. So the push costs **40 ± 16 Elo**, where 64 was
written down before.

- **The rate:** 3e-6 · 12 / √40 = 5.7e-6, rounded down to **5e-6**.
- **At the planned 1e-5** luck would have cost about 0.4 Elo a round. By
  the rule's own arithmetic that leaves 0.05 Elo of a round, where 5e-6
  leaves 0.13.
- **Not registered, and only a hint:** the network pushed the way its step
  goes plays 75 ± 25 Elo better than the one pushed back. So that step
  pointed uphill, by 3.1 ± 1.1 Elo a step. What the round's games teach is
  in that, and so is luck that happened to point uphill. One step cannot
  tell them apart: the small loop's matches allow up to 2 or 3 Elo a step
  of such luck.
- In force by departure 21 of `docs/large_network_prereg_20261204.md`.

The programs and the rows are in `training/metrics/own_games_rate_20261225/`
(`matches_12.csv`: every game of the two matches; `step_luck.txt`: the small
loop's matches on a step's luck).
`line.py` there reads the two rules on step 7's matches, the halving and the
test, from the loop's folder.
