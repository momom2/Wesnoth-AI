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
