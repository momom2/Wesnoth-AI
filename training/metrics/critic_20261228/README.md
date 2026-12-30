# A critic: a network that only training uses, to say who is winning

Written on 2026-12-28 before the run. Self-play's lesson weighs each decision by how the win
estimate changes after it. The players' estimates explain 43.5% of the results where the true
chance of winning would explain 60 ± 3%: the mean of both sides' estimates misses that chance by
0.166 ± 0.025 in squares (`../win_ceiling_20261228/README.md`). By the rule registered there, a
network of its own that learns the results alone is built and tested on stored games.

Why it may help the training: the estimate already moves about as little as a true chance would
(`../lesson_noise_20261228/README.md`), so what is left of the lesson's noise at λ 0.95 is mostly
the games' own luck. That noise falls with a lower λ, and what a lower λ costs is the estimate's
error: it credits a move with what the estimate thinks of the next position. A better estimate
makes a lower λ safe. By the logs' reckoning the time a given progress takes goes as one over the
pace squared, and the pace could rise up to 3.9 times with a perfect estimate at λ 0.8 (an upper
bound; my guess for a learned one is 1.3 to 1.5).

## The critic

- **What it reads** (`tools/critic.py`): each decision from its side's view with the fog off,
  so every unit, the other side's faction, its gold, income and upkeep. A network used only in
  training may see the full state (user ruling 2026-10-19). A side's turn is read as one sequence,
  as the players read it (`wesnoth_ai/turn_form.py`), and by itself: no memory of earlier turns,
  which a full view does not need.
- **What it learns** (`tools/critic_teach.py`): the result of the turn's side, by the cross-entropy
  of its value head, whose gradient reaches the whole network. The players' own value head reads
  one row that only the choice of moves has shaped.
- **It starts** as the player that began the self-play test (`near5/pi_ema.pt`, 384 wide, 8
  layers). Untaught and shown the open board it reads the twin positions as well as a player's own
  estimate does: its own part 0.185 ± 0.031 against 0.185 ± 0.027 (read on the processor before
  this was written).

## The run

One run of about an hour of the card, between two legs of the self-play test:

    python tools/critic_teach.py --start …/near5/pi_ema.pt --games simple_loop/round_0609 … round_1000 (games_self)
      --held-out simple_loop/round_1001 … round_1040 (games_self) --held-out-games 1024 --steps 1240
      --lr 1e-4 --warmup 50 --last-rate 0.05 --step-games 32 --turns 2 --probe-every 155 --copies-in-queue

- 39,680 games of the 39,984 that rounds 609 to 1000 played against themselves, each used once,
  two of its side's turns drawn alike: about 1.06 million decisions, 860 a step. Two and not more,
  because a game has one result: turns of the same game teach much the same thing.
- The rate falls along a half cosine to a twentieth. The average of the weights (0.99 a step) is
  read beside them.
- Every 155 steps both are read on two turns of each of 1,024 games of rounds 1001 to 1040.
- It stops early if a step's gradient overflows at every scale, or by a STOP file. If the held-out
  error at step 310 is over the start's, the run is stopped and begun again at a rate of 3e-5.

## What is read, and what it decides

**At the 204 twin positions** (`read_critic.py twins`), on whichever of the weights and their
average has the lower error on the held-out games:

- **Its own part at 0.110 or less** (the players' 0.166 less a third), and under the players' by
  more than two standard errors of the difference: the critic goes into self-play's lesson. The λ
  that goes with it is read on the held-out games first (below), and games decide after that.
- **Not under the players' by two standard errors:** it is not built in, and the players' estimates
  stay.
- **Between:** built in only if the second reading says that its pace, squared, over the time it
  costs is at least 1.3 times that of λ 0.95 over both sides' estimates.

**At every decision of the 4,080 games of rounds 1001 to 1040** (`read_critic.py games`, about half
an hour of the card, only if the first reading does not rule it out): its squared error against
the players'; the lesson's noise at each λ; and how much of a change of the estimate is real,
that is, still there at the end of the game, by kind of move, for the critic and for the players'
estimates.

**The λ that goes with it**, written at 21:18 with the run at step 34 of 1,240 and nothing read since its
start: the lowest one that makes up no more than today's lesson does. A lower λ credits a move with more of
what the estimate thinks, and the share of the credit that is then wrong was reckoned from the logs for the
mean of both sides' estimates (`../speed_survey_20261228/algorithm.md`, 3.8): 15% of its squares at λ 0.97,
25 ± 9% at 0.95, 34% at 0.93, 45% at 0.9. It goes as the estimate's own error, so for the critic these are
scaled by its own part over the players' 0.166. The λ is where the scaled share crosses the 25% of the
self-play test's lesson, by straight lines between the four, rounded up to a hundredth and not under 0.9:
0.92 for an own part of 0.11, 0.91 for 0.10, 0.90 for 0.09 or less. Then `read_lesson.py` has to agree: at
that λ, along the critic's own changes at attacks and at moves, the credit gives 0.85 to 1.15 times what the
plain result gives; if not, the next λ above at which it does.

**My forecast:** 0.11 ± 0.02 at the twin positions, most of the gain in the first five turns,
where the players' estimate hardly knows the factions' chances.

What it would cost in the loop: a forward over every decision, about 0.7 ms each or a fifth of a
round, and a step on a few turns of the round's games. A smaller network taught by this one could
do it for less.

## Checked before the run

On the processor: `tests/test_critic.py` (the open view shows every unit and leaves the game
alone; a step is the gradient of the mean cross-entropy; a run goes on where it stopped; the
estimates do not depend on the batches), and three steps with stored games. A stored game is
replayed in about 30 ms and a decision encoded in 0.35 ms, so three helper processes keep up with
the card.

## Results

**2026-12-28, 22:08: the critic passes the first reading and goes into self-play's lesson.**

The run took its 1,240 steps in 41 minutes (21:15 to 21:57). Its squared error on the held-out
games, where the players' own estimate has 0.4934 and the mean of both sides' 0.4844:

| step | 0 | 155 | 310 | 465 | 620 | 775 | 930 | 1085 | 1240 |
|---|---|---|---|---|---|---|---|---|---|
| the weights | 0.5063 | 0.4672 | 0.4495 | 0.4400 | 0.4502 | 0.4384 | 0.4213 | 0.4182 | 0.4222 |
| their average | 0.5063 | 0.4514 | 0.4413 | 0.4343 | 0.4275 | 0.4256 | 0.4216 | 0.4188 | 0.4199 |

The average ends lower, so it is the one that is read. At the 204 twin positions
(`twins_first.json`):

| | squared error | its own part | explains |
|---|---|---|---|
| the players' estimates, mean of both sides | 0.565 | 0.166 ± 0.025 | 43% |
| **the critic (the average)** | 0.500 | **0.100 ± 0.021** | 50% |
| the critic's last weights, not the ones that count | 0.497 | 0.098 ± 0.021 | 50% |
| the true chances | 0.400 | 0 | 60 ± 3% |

0.100 is under the 0.110 asked for, and 0.065 ± 0.022 under the players', three standard errors
where two were asked for. By a side's turns, the players' own part and the critic's: 0.227 and
0.182 in turns 1 to 5, 0.195 and 0.115 in 6 to 10, 0.131 and 0.047 in 11 to 20, 0.086 and 0.044
from 21 on. My forecast of the size held (0.11 ± 0.02); its other half did not: the first five
turns gain the least, and there the critic still explains 10% of the results where the truth
would explain 28%.

**Its λ by the rule above: 0.91** (scaled by 0.100 / 0.166, the wrong share is 20.5% at 0.93 and
27.2% at 0.90, and crosses 25% at 0.910). `read_lesson.py` has still to agree; the estimates it
reads are on the card next.

**2026-12-29, 00:20: the second reading. By its rule λ would be 0.975, where nothing is gained; the
mean of the critic's and the players' estimates does better than either alone.** (`read_critic.py games`
on the 4,080 games of rounds 1001 to 1040, 2,154,901 decisions; `read_lesson.py`, `lesson.json`.)

- **Its squared error** is 0.461 where the players' own estimate has 0.523 and the mean of both sides'
  0.511: 0.050 ± 0.004 less. By turns 1 to 5, 6 to 10, 11 to 20 and from 21 on: 0.872, 0.537, 0.258,
  0.179 against 0.949, 0.603, 0.290, 0.195.
- **It moves too much from one position to the next.** Of its changes over one decision these shares
  are still there at the end of the game: 1.03 at attacks, 0.84 at the ends of turns, **0.58 ± 0.03 at
  moves**, 0.56 at recruits. A low λ credits a move with such a change, so along its changes at moves the
  credit gives 1.28 times what the plain result gives at the λ the first reading named (0.91), and the
  first λ at which attacks and moves both lie between 0.85 and 1.15 is about 0.975. There the lesson's
  noise is twice that of the running test's.
- **What each lesson finds along 30 readable directions of the policy** (`lesson_slopes.py`, the
  survey's directions; held against the slopes of rounds 625 to 1000, from the players' estimates at λ
  0.99). The wrong part is its square less the square of what it keeps, over the latter; today's lesson
  is λ 0.95 over both sides' estimates:

| estimate, λ | keeps | wrong part | noise over today's | pace over today's | pace along a sharper law alone |
|---|---|---|---|---|---|
| both sides', 0.95 (today) | 0.84 | 18% | 1 | 1 | 1 |
| both sides', 0.93 | 0.81 | 22% | 0.73 | 1.12 ± 0.04 | 1.07 ± 0.03 |
| both sides', 0.90 | 0.77 | 37% | 0.53 | 1.25 ± 0.08 | 1.15 ± 0.07 |
| critic, 0.93 | 1.00 | 33% | 0.90 | 1.25 ± 0.15 | 1.09 ± 0.13 |
| critic, 0.90 | 1.04 | 43% | 0.67 | 1.50 ± 0.19 | 1.24 ± 0.15 |
| **mean of the two, 0.93** | 0.90 | 21% | 0.68 | **1.30 ± 0.10** | 1.19 ± 0.08 |
| **mean of the two, 0.90** | 0.90 | 28% | 0.48 | **1.54 ± 0.14** | 1.33 ± 0.11 |
| mean of the two, 0.85 | 0.92 | 41% | 0.33 | 1.91 ± 0.22 | 1.54 ± 0.16 |

  What a lesson keeps carries an error of 0.15 to 0.2 that all rows share. The mean's changes last better
  than the critic's (0.74 at moves, 0.98 at the ends of turns) and are smaller. The critic errs most in
  how it likes recruits in the middle and late game, and the mean halves that.
- **So the critic does not take the players' estimates' place: it is averaged with them.** That is a
  departure from what was written before the reading (the critic's estimates alone, λ by the rule), taken
  because the rule's λ would throw the gain away and the mean passes the same reading: 28% wrong at λ 0.9
  against 18% today and 25 ± 9% when the running test's lesson was chosen. The mean has nothing to fit.
- **It has to be read at every decision** (added on 2026-12-29, 01:25). Read at each turn's first decision
  only, with the players' changes within the turn, it would cost a quarter as much and bring nothing: at λ
  0.9 a pace of 1.19 ± 0.09 averaged with both sides' estimates and 0.96 ± 0.13 alone, where both sides'
  estimates have 1.25 without it and the mean at every decision 1.54.

## Third: what it learns from

Written on 2026-12-29 at 00:25, before the run. A critic taught by the result alone gets the noisiest
target there is: over the 4,080 games the result lies 0.46 in squares from the critic's estimate, of
which about 0.36 is luck that no estimate can know. The standard remedy blends the result with the
critic's own later estimates (Sutton's temporal differences; the value targets of PPO), and it teaches
just what is wrong here, that neighbouring positions agree. Over the game's decisions in the order
played, both sides', at λ 0.99 (about eight side's turns) the target lies 0.089 from the estimate.

- **Two runs** from the critic's average (`first/critic_ema.pt`), alike but for the target: the same
  500 steps of 32 games by 2 turns, the same turns, rate 5e-5, warm-up 25, on the 3,060 games of
  rounds 1001 to 1030, about 14 minutes each. **result**: the plain result. **blend**: λ 0.99 over the
  estimates stored by the second reading (`tools/critic_teach.py --targets --target-lam 0.99`), taught as
  a chance of winning: the head's law is one over results, and has learned that nothing lies between them.
- **Read** on the 1,020 games of rounds 1031 to 1040 at every decision, and at the 204 twin positions.
- **What decides how the loop teaches its critic:** the lower squared error on those games. **And whether
  a taught critic can carry a lower λ:** the share of its changes at moves that lasts (0.58 now) and the
  wrong part of the mean at λ 0.85 (41% now): under 28%, λ 0.85 is taken for the test in games.
- **My forecast:** the blend's error 0.01 under the result's, its changes at moves 0.7 real.

**Read on 2026-12-29 at 02:15: the blend teaches a little better, and less than I forecast.**

| critic | squared error at every decision | its own part at the twin positions | changes at moves that last | mean at λ 0.85: keeps, wrong part, pace |
|---|---|---|---|---|
| the first one | 0.4544 | 0.100 ± 0.021 | 0.59 | 0.78, 25%, 1.68 |
| 500 more steps on the result | 0.4523 | 0.093 ± 0.022 | 0.53 | 0.55, 65%, 1.19 |
| **500 more on the blend** | **0.4493** | **0.087 ± 0.021** | 0.55 | 0.66, 22%, 1.48 |

- Game by game the blend's error lies 0.0030 ± 0.0020 under the result's and 0.0052 ± 0.0015 under the
  first critic's. **So the loop teaches its critic on the blend, λ 0.99.**
- Its changes at moves are no more real than before (forecast 0.7).
- **Self-play's lesson stays at λ 0.9.** By the letter of the rule 0.85 passes, at 22% wrong. But the ten
  rounds read the first critic at 25% too, where the forty rounds had 41%: they cannot tell the two λ
  apart. And with a better step (`../natural_step_20261229/`) the noise matters less and the wrong part as
  much as before, which speaks for the higher λ.

## Fourth: should changes over fights count for less?

Read on 2026-12-29 at 12:51 from the stored games of rounds 1001 to 1040 (`credit_by_event.py`, 20 s). Not registered
before; no card, no game.

**Why ask.** Of the critic's changes from one decision to the next, 23% in squares come over fights and 45% over ends of
turns (round 18 of the small network's line). A fight's are mostly dice, and what the dice did after a
decision says nothing of the decision. The simulator knows each fight's odds, so the dice could be taken out exactly, but the critic would
have to read two or more outcomes of every fight, a decision in five. Counting the changes over later fights for half costs nothing.

| λ, over the mean with the critic's estimates | keeps | wrong part | noise over λ 0.90's |
|---|---|---|---|
| 0.90, today's lesson | 0.90 ± 0.12 | 27 ± 16% | 1.00 |
| 0.90, later fights for half | 0.94 ± 0.10 | 37 ± 17% | 0.77 |
| 0.95 | 0.92 ± 0.16 | 15 ± 20% | 1.93 |
| 0.95, later fights for half | 0.97 ± 0.14 | 22 ± 17% | 1.43 |
| 0.97 | 0.95 ± 0.21 | 12 ± 29% | 3.15 |
| 0.97, later fights for half | 1.03 ± 0.17 | 12 ± 19% | 2.28 |

**Not built.** It takes a quarter of the noise away and nothing of what the lesson keeps, but the wrong part looks larger by about as
much as the lower noise is worth: a change over a later fight also corrects what the estimate got wrong before it. By the model in
`../small_main_20261229/README.md` it is worth 0 to 5 Elo after three days, within that model's error. Taking the dice out exactly would leave
the wrong part as it is; at λ 0.95 the noise would fall to 0.7 of what it is at best, for a tenth more time a round: some 3 Elo.

**A better expectation at the decision itself** (the estimate that a credit is counted from may be anything known by then): the best
line through the critic's and the players' estimates now and before, fitted on half of the games and read on the other,
takes 2 to 5% off the noise. The plain mean is close to the best there is.

**Read again on the present lesson** (2026-12-30, 09:19, `later_changes.py`, `later_changes.txt`: 4,800 games of the small network's line, rounds 27 to 32, λ 0.95, both players' estimates
and no critic): **nothing to take.** Without the changes over the side's own later fights the credits' mean square is 1.04 times what it is, without both sides' fights
1.08 times. With these estimates a later change takes back part of an earlier one, so leaving any of them out adds noise. That holds for taking the dice out exactly too.
