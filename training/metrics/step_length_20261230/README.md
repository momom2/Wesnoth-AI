# How long a round's step may be: what the rounds' agreement says

*Written on 2026-12-30 at 08:33, while the noise match below was being played and before its result was read (commit 06962257). Its result is at the end.*

A step along a round's lesson gains a sqrt(KL) - c KL Elo: a is the slope that it begins with, c what a nat of it costs, since nearly all
of a step is noise. The best KL is (a / 2c)^2.

**Read with care (added on 2026-12-30 at 20:40): the slope of agreement is not the true slope.** Along what this line's rounds agree on, the lesson promised +43 ± 5 Elo and 1,600 games gave +1 ± 9 (`../lesson_truth_20261230/README.md`). So `a` below holds an error of the win estimates that every round shares, and a best KL
reckoned from it is too long by an unknown amount. What a nat of noise costs was measured by games and stands.

## The slope had been read too low

The gradients of a line's other rounds read a round's step (`docs/design_constants.md`, "The natural step's KL"). I had taken what they read
for a. It is less, by just what the step's length costs:

- a round after the step stands on it, and finds 2c sqrt(KL) less along it than the step began with;
- a round before it is in the network that the step was made at. That network already has the earlier step's noise in it, and the new step
  takes a part of it back. The two readings of a pair of rounds are equal.

So a pair reads **a - 2c sqrt(KL)** on either side (`simulated_line.py`, `result/simulated_line.txt`: a line of 32 steps on a known
quadratic with as many directions of noise as ours).

**It is 0 for a step of the best length.** Rounds whose steps still agree with each other take steps that are too short; rounds that
contradict each other take steps that are too long. That needs no price of noise, and costs a few products of stored gradients.

| line | rounds | KL a step | the pairs read, Elo a root nat |
|---|---|---|---|
| `small_fifth` | 1 to 32 | 0.0030 | 12.6 ± 3.8 |
| **the same without round 1's step** (`pairs.py`; 15.5 with the steps weighed like the readers, the figure used below) | 2 to 32 | 0.0030 | **15.7 ± 2.5** |
| `small_main` | 1 to 21 | 0.0020, the last four 0.011 | 16.6 ± 2.5 |
| `small_ends` | 1 to 20 | 0.0046 | 12.1 ± 8.2 |

*Round 1's step* reads -85, and its readers scatter by 180 where those of any other step scatter by 20 to 44: nearly all of it lies in the
input weights of the first layer's attention, along which a few rounds' gradients (2, 10, 11) are many times as large as the usual noise.
The error of its reading is 32, not the 6 of the others, so it says little, and the line is read without it.

**So this line's steps are too short,** whatever c is. By how much, c tells: at 182 Elo a nat the best KL is 0.0095 now, at 89 it is 0.020.

## What a nat costs at this network: a match (registered before its result)

182 ± 52 was read on networks of the old loop's level. `noise_net.py` makes one from this line: the steps of its rounds 3 to 32, half of
them turned round at random, so that what they share cancels and their noise stays; the sum made 2.36 times as long and laid on round 32's
network. Its KL is **0.510** a decision, on 14,310 decisions of round 32's games. (The 30 steps are orthogonal to each
other, and the KL is what the sum of their own would be at that length: the measure is still quadratic there.)

**The match:** that network against round 32's, 1,600 games, both sampling, seeds from 965,000: an error of 8.7 Elo, 17 Elo a nat.
**My forecast:** -68 Elo, 134 a nat, between -45 and -92: the older reading, drawn down by what the line gained in games, 0.88 ± 0.21 Elo a
round, where 182 a nat and the pairs together promise 1.40.

**What it decides,** with the older reading weighed in by the two errors: the KL of the line's steps from round 33 on, the one that gains
most over 96 rounds (`course.py`, `result/course.txt`):

| a nat costs | KL a round | Elo in 96 rounds, against 0.003 |
|---|---|---|
| under 140 | 0.010 | 114 to 140 against 86 to 100 |
| 140 to 240 | 0.006 | 109 to 112 against 100 to 107 |
| over 240 | 0.003, as now | |

0.010 is the most that is taken: the longest steps so far, the last four of `small_main`, had 0.011 to 0.012.

**What judges the longer steps:** after round 64, 1,600 games against round 32's network, both sampling. At +9 or more the line goes on with
them; under it the KL goes back to 0.003 and the cause is looked for. Read besides: the pairs of rounds 33 to 64. They must fall by 2c times the
difference of the roots, 12 at 134 Elo a nat from 0.003 to 0.010, and tell c a third time.

## Result (08:41)

The network with the noise wins 642 of 1,600: **-69.5 ± 8.9 Elo**, -67.8 ± 8.2 with the dice's luck taken out, where -68 was forecast. **A nat costs 136 ± 17 Elo at
this network,** 133 ± 16 with the dice out.

- With the older reading weighed in that is 141, or 137. The rule's border is 140, and I had not said beforehand which of the two counts. It hardly matters: at the border a KL
  of 0.006 and one of 0.010 gain the same over 96 rounds.
- **The line goes on with 0.010.** Over the 32 rounds until its next match that is worth 48 Elo by the model, 0.006 is worth 45 and 0.003 38; and the longer step tells the price
  once more.
- **Forecast for round 64 against round 32: +34 ± 9.** The model promised 38 for the first 32 rounds, and the two matches gave 28 ± 7 (dice out, both together), three quarters of it; the
  slope falls a little as the network learns.
- **The pairs of rounds 33 to 64 should read about 0,** ± 2.5: a step of 0.010 has the best length then.
- **What would change this:** the pairs measure the lesson by the lesson itself. If games show only a part of the slope that it promises, 0.8 of it by the first 32 rounds, the best KL is 0.008 and not
  0.012, and the pairs read about 6 there and not 0. A KL of 0.010 has 98% of the best gain in that case too.
- **Not done:** making the line's whole path of 32 rounds longer by hand, which its short steps would allow. By the same model it brings +3 ± 3 Elo, no more than three rounds do.

## What the price of noise is made of (read at 16:19 on December 30)

**About half of it is a flatter law, and there is little to save there.** `flatten.py` lays the noise of the match above on round 32's network once with each sign and reads every law over whole moves (30 game-sides, 5,458 decisions, on the
processor); `priced.py` prices the mean of the two laws, less the law itself, by the lesson's own weights over the line's 44 rounds.

- **The mean law is flatter, a single one is not.** At 0.56 nats the entropy is 0.655 before, 0.719 and 0.665 with the noise, and 0.906 for the mean of the two. Moves of a probability of 50 to 95% lose 15 to 26% of it on the average, those of 3 to 6% gain 80%.
- **By the lesson that alone costs 32.8 ± 3.8 Elo** of the 69.5 ± 8.9 that the match lost (λ 0.95; 32 to 34 with any λ from 0.9 to 0.99). For small noise, at 0.04 nats, it is 64 Elo a nat of the 137.
- **A step that keeps the mean law** (a move's probability times 1 + y, not times the exponential of y) would not pay this. But its single laws lose as much entropy as the noise has KL, a nat a nat, by settling on moves at random: 0.012 of 0.655 nats a round. By the same lesson a nat of entropy, given back
  by a higher temperature, costs 43 Elo (a unit of inverse temperature brings 36 ± 3 and takes 0.84 nats). So 21 of the 137 could be saved at the most, for a second pass over games that brings noise of its own. *Not built.*

## Where the price of a step lies (read on January 1 from 20:05 to 20:38, not registered)

A move is chosen in parts: a unit, a recruit or the end; which unit; attack or walk; the hex; and so on. `part_price.py` reads from 4,900 stored games
with free moves drawn beside what a nat of random change costs in each part (the lesson by `soap16`'s words, λ 0.95; the hex of a walk with the 9,600 games
of like draws besides). `part_kl.py` reads into which parts the changes of known steps go (64 game-sides, 17,025 decisions).

| part | what a nat costs there, thousandths of a result a decision | noise (0.53 nats) | the way of `small_like`'s eight rounds (0.95) | the like moves' step (0.09) | the returns' step (0.10) |
|---|---|---|---|---|---|
| a unit, a recruit or the end | 1.8 ± 0.7 | 14% | 7% | 4% | 22% |
| which unit | **0.1 ± 0.2** | 45% | 16% | 17% | 39% |
| which type to recruit | 0.7 ± 1.4 | 3% | 6% | 3% | 2% |
| attack or walk | **4.5 ± 1.5** | 2% | 1% | 2% | 1% |
| a walk's hex | 0.8 ± 0.1 | 32% | 61% | 58% | 29% |
| a recruit's hex | 2.3 ± 0.8 | 2% | 9% | 15% | 6% |

- **Which unit moves next may change at random for nothing**, and nearly half of a noisy step is just that. Attack or walk is dear, but steps hardly touch it.
- **The prices add up to what was read before:** 28 ± 7 Elo for the noise of the match above, where the mean of the two laws said 32.8 ± 3.8. The match lost 69.5 ± 8.9: the
  rest comes from changes that hang together over many decisions, which a price a decision does not see.
- **A nat costs less along the like moves' way than in noise.** Eight rounds of it gained 41 ± 9 Elo, and as much again lost 168 ± 10, so its square takes 104 ± 7 Elo at 0.95 nats: **110 ± 7
  a nat**, where `small_judged` reckons with 150. The best KL of a step is then 1.9 times as long. But near the best length a step's gain hardly changes: for a round of 500 games 7.1 in place
  of 6.6 Elo, so the line's lengths stay.
- *Not built:* a step solved with these prices in place of the plain KL. Of a like moves' step one sixth is free and a twentieth is dear, so by my reckoning it would gain a tenth at the most.

## Does noise cost as much at the reference's decode? (registered at 15:27 on December 30, before either match)

Everything above is read with both players sampling. What the network is trained for is told at the reference's decode, where the likeliest move is played. Noise may cost less there. In a player that samples, noise in a law's
logarithms moves some of the weight from the likely moves to the unlikely ones, on the average over the noise. At a KL of k that costs a law of 90 and 10% about 0.8 k of the likely move's weight, whichever way the noise
points. The likeliest move stays the likeliest unless the noise turns two moves round, and those were nearly as good as each other. If the price falls by more than the lesson's gain does, the best step is longer than the one reckoned above.

Two matches of 1,600 games, both sides at the reference's decode, while the processor makes the next line's files after round 48:

1. the network with 0.510 nats of noise against round 32's, on the seeds of the match above (-69.5 ± 8.9 by sampling);
2. round 48's network against the line's start. By sampling its gain is the +28.3 ± 8.7 of round 32 and what round 48 brings over it, played beforehand.

The steps of the 48 rounds hold 0.256 nats, nearly all of it noise. So the lesson alone gave what a match says plus 0.256 times the price of a nat at that match's decode. With r the lesson's gain at the reference's decode over that by sampling, divided by the
same ratio for the price, the best KL is r² times that by sampling. The matches tell ln r to about 0.33. **So ln r is drawn towards 0 as if it were known beforehand to 0.3, and the next line's KL is multiplied by the square that is left if
that is 1.25 or more, by 2 at the most.**

*My forecast:* -45 ± 20 and +40 ± 20, r about 1.2. A step too short by half costs a tenth of what a game can teach, so this can bring that much and no more.

**Read at 18:50 on December 30: it costs less there, and the lesson brings less too.**

| at the reference's decode, 1,600 games each | as played | dice's luck taken out | by sampling |
|---|---|---|---|
| round 32's network with 0.510 nats of noise against it without | -48.1 ± 8.8 | -53.3 ± 8.0 | -69.5 ± 8.9 |
| round 48's network against the line's start | +23.5 ± 8.7 | +19.9 ± 7.9 | +25.7 (the +28.3 and -2.6 of its two halves) |

A nat of noise costs 94 ± 17 Elo at that decode, 0.69 of the 137 by sampling. The lesson alone, with the price of the 48 steps' noise given back, gave 47.6 Elo there and 60.6 by sampling, 0.79. So r is 1.14, the square of what is left of it 1.12:
**under 1.25, so the next line's steps are not made longer.** With the dice's luck taken out r is 1.0.

## What the longer steps brought (18:27 on December 30)

**Nothing: round 48's network against round 32's reads -2.6 ± 8.7 Elo** in 1,600 games, -0.2 ± 7.8 with the dice's luck taken out, where +17 ± 10 was forecast.

- *Why the forecast was too high.* It took the slope from the pairs of rounds 33 to 48 alone, 8.2 ± 4.6. All rounds together (`pairs.py --blocks`, `result/blocks.txt`): the steps of rounds 2 to 32 read by rounds 2 to 32 15.7 ± 2.5 and by 33 to 48 15.5 ± 2.7;
  those of rounds 33 to 48 by rounds 2 to 32 11.1 ± 2.1 and by each other 8.1 ± 4.7. A pair pays for the noise of its earlier round, so these say that a step begins with 30.7, 30.5, 26.1 and 35.5 Elo a root nat: some **28.5** for a round of 1,000 games.
- *What games show of it:* 0.75 ± 0.12 in rounds 1 to 32 and 0.54 ± 0.19 in rounds 33 to 48, together **0.7 ± 0.1**.
- With both a round gains 0.76 Elo at a KL of 0.003, 0.84 at 0.0061 and 0.77 at 0.010. The best length is half of what was taken, and the two that were tried are worth the same.
- *Open:* where the other 0.3 goes. A lesson that errs in the same way every round would do this: the rounds agree on the error, and games do not pay for it.
