# The small network's line whose games decide how far each step goes

Registered on January 1, 2027, at 02:22, before any of its rounds. It follows `small_like` (`docs/small_like_prereg_20261231.md`).

## Why

- Eight rounds of `small_like` gained +41 ± 9 Elo over their start. Its lesson promises as much for the next eight steps the same way, and games say that way is used up: -40 ± 12 for another stretch of it, -168 ± 10 for twice its length.
- The lesson holds a move against others by the judge's word right after each. That word is right about a new way and keeps its promise along a way already gone; what comes after the moves tells the truth there. So a line that follows the lesson alone goes past the best point of every way.
- Most of a round of 500 games goes into starting, solving and steps too noisy to measure. A round of 2,400 games costs some 40 minutes where five rounds of 480 cost 55, and its one step is long enough for a match to tell its worth.

**The rule of this line: the judge proposes a direction, games decide how far to go along it, and what games have decided is not opened again by the lesson.**

## A round

1. 2,400 games: 2,000 against itself, 400 against past selves. Eight moves drawn beside each move played, among its like (other ways of the same unit, other recruits).
2. The judge reads the games, then learns from them.
3. The lesson: the like moves by the judge's word, and with a weight of 0.08 what came after each move (λ 0.87). The weight was 0.05 for 500 games; the more games, the more of it is signal.
4. One natural step of KL 0.15, by eight products over 48 game-sides each. It leaves out the ways that games have settled (`--settled`): the two halves of the way of `small_like`, and this line's own steps, eight ways at most, the oldest forgotten first. The win estimate learns as before.
5. A match of 800 games: the network after the step against the one before it, both sampling, seeds from 860,000 on.
6. Along a step the gain is a·t - C·t² (t = 1: the whole step), with C = 150 Elo for each nat of its KL: noise cost 137 ± 15 a nat in games, the way of `small_like` 160. So one match gives the best point, **t = 1/2 + J / 2C** (J: the match's Elo), held within 0 and 1.5. An error of 12 Elo in J moves t by a quarter, which costs 1.5 Elo. The line goes on from there.

It begins at 0.8 of the way of `small_like`'s eight rounds. Its judge is the one that the teaching running now leaves (`training/metrics/lesson_truth_20261230/README.md`, the trial of two rates, then 36,700 games of matches between today's networks). The program is `wesnoth_runs/tools/line_judged.py`, outside the repository while this is a test.

## What decides

- **After four rounds** the network against the line's start, 1,600 games, both sampling.
  - +30 or more: it goes on as it is.
  - +10 to +30: four more rounds, then +50 for all eight is the bar.
  - Under +10: it stops, and I look for the cause.
- **After eight rounds** 1,600 games against the reference, sampling against its own decode, beside the start's. At least half of the direct gain must show there, two errors allowed.
- A round whose step is worth nothing (t of 0) twice in a row stops the line.

*Expected:* +15 ± 8 a round, +45 ± 20 after four.

## Before its first round

**A trial of the program** (02:20 to 02:40 on January 1, rounds of 80 games): the first round went through from the play to the network that its match chose. The second was refused at its step: the optimizer's state named the network that the round's step had left, not the one chosen. The program now carries the chosen network's name over.
- *Its step lost its match, 14 games to 34 (-154 ± 55 Elo).* A step from 80 games is almost all noise and should cost some 10 Elo. It was not too long: on new games its KL is 0.070 where 0.05 was asked. Either 48 games misled or something in the program does harm. So the step plays 800 games against its start (seeds 2,000 to 2,799; registered at 03:12, before them). *Under -30* the line does not begin before the cause is found. *Forecast:* -8 ± 12.
  - ***Result (04:11): 424 of 800, +21 ± 12 Elo.*** The program does no harm; the 48 games misled. A match of a trial needs to be long enough to be believed, or must not be read at all.
- The second round went through with the mend (04:12): its step is taken from the network the first match chose, a quarter of its KL left out along the three settled ways.
- The line's start has its match against the reference from this trial: 1,273 of 1,600, +235.9 ± 10.8.

**Is a direct gain a gain against others?** `small_like` gained +41 ± 9 over its start and +3 ± 12 against the reference (`docs/small_like_prereg_20261231.md`, last section). This line lets direct matches decide, so it must be known what they stand for. Registered at 03:12 on January 1, before its games: the line's start (0.8 of `small_like`'s way) and that line's own start, each against two players that are neither's near kin: round 1040 of the simple loop and round 48 of `small_fifth`. 1,600 games each, all sampling, the same seeds (858,000 to 859,599). What counts is the mean over the two players of the difference, with an error of about 9.
- *+25 or more:* a direct gain stands for strength. The rounds' matches stay as registered.
- *Under +12:* it stands mostly for knowing one opponent, its former self. Then a round's match is played against the network before it and against other players in halves, and more of a round's games are played against past selves, a half in place of a sixth. That departs from the share of 80 to 20 that the user set on 2026-11-17, and it will be said to them openly.
- *Between:* the matches stay as they are, and the same is read again after four rounds.
- *Forecast:* +22 ± 12.

## Results

**Round 1** (January 1, 10:55 to 11:33; the play before it took 10 minutes). The judge read the 2,400 games from both ends of their boards in 6.5 minutes and learned from them twice in 5.2. The pass took 16.5 minutes over 977,000 decisions, the natural step 3. Its length is a KL of 0.160 a decision, read on sides that did not make it; the two ways that `small_like` has settled held 15% of the solution and were taken out.

| match of 800 games, after the step against before | Elo |
|---|---|
| the whole step | 418 won, 382 lost: +15.6 ± 12.3 |
| the point that the line goes on from (0.825 of the step) | +16 ± 10 by the registered parabola |

- **By the registered rule (+10 to +30) the long teaching runs, and its judge is read after the simple loop's early rounds.** The earlier law foretold +15, the law that the gain goes with what the judge tells squared +50 ± 25. This round speaks for the first by about six to one, which is no proof.
- *What held it back, by my reckoning.* The lesson promised 272 Elo a root nat along its own step; the match shows 99 ± 31. The steps of `small_like` promised 433 on average with a fifth of the games. If a promise is made of what is true, of what the judge holds true in all games alike and is not, and of chance that shrinks with the games, then of this one, squared, 36% was true, some 20 to 40% chance, and the rest the judge's own error. Twice the games a round would bring little more; a truer judge can bring more.
- *More teaching does make the judge truer along the one way whose truth is known.* Once the eight rounds of `small_like` were gone, a further stretch of their way cost 37 ± 9 Elo. At that point the judges promised for it: the line's own +107; after 21,000 more games +54; with the map near units alone +48; by a third of the readings +46; after the second sweep +27 ± 4. Each judge that tells more is less wrong there.

*Written at 11:36 on January 1.*

**Round 2** (January 1, 20:50 to 21:33; its games were played at 12:46 to 12:57). The first round with the judge taught on all stored games. The judge read the 2,400 games from both ends with two other throws of each fight in 7.6 minutes and learned from them twice in 6.7;
the pass took 19 minutes, the natural step 3. Its length is a KL of 0.162; the ways settled before held 33% of the solution and were taken out.

| match of 800 games, after the step against before | Elo |
|---|---|
| the whole step | 458 won, 342 lost: **+50.7 ± 12.4** |
| the point that the line goes on from (1.5 times the step, the most that is allowed) | +58 by the registered parabola |

- **The largest gain of one step so far; +17 ± 10 were expected.** The step is as long as the first round's and made from as many games in the same way; what changed is the judge, whose words now tell 2.3 times as much, squared, and the fights' luck taken out of the lesson.
  The difference of the two rounds is 35 ± 17 Elo: some of it may be luck on both sides.
- *By my reckoning* the step brings 186 ± 31 Elo a root nat (the first round's 99 ± 31), where its lesson promised 313 on its own games. Laid out as the first round's promise was, 59 ± 10% of it, squared, is true, for 36 ± 11% there.

**Changed at 06:42 on January 1: the judge is taught first, on every stored game of today's level.** 21,000 recent games made what it tells squared grow by 1.46, and the games of the simple loop had taught it about as much a game. So the law holds so far that what is told squared grows as the games learned to the power 0.71. Not yet learned are 139,800 games: the simple loop's rounds 593 to 1040, `small_turns`, `small_natural`, the first rounds of `small_main` and `small_ends`, the matches, and `small_like`. They take five hours of the card in the cheaper form, or six rounds of this line, and would double what is told squared. A round's gain goes as that (own reckoning, not shown in games), so the teaching is paid back after some seven more rounds. The older games come first and today's last, since a judge leans towards what it read last.
What the long teaching should use is tried before it, each against the control's 21,000 games: the map near units alone, steps three times as long, and the lesson on what becomes of units and villages (`training/metrics/lesson_truth_20261230/README.md`). Its second natural step and the second half of the test of whose decisions measure a step stay behind the line's first rounds.

**The first round's games are played first** (08:23 on January 1, before they were). The line's own loop plays its first round now, from the network and with the settings registered above, and stops before the judge reads it. Until the judge is ready the 2,400 games serve as the test of how it should be taught: every judge in those trials reads them, and none learns from them before the line's own first round does.

**The long teaching takes more games, each in less time** (09:27 on January 1, before it runs). Steps three times as long told no more on the fresh games and are not taken. Learning from a third of a game's readings is taken: it teaches some four fifths as much a game in half the time (`training/metrics/lesson_truth_20261230/README.md`, "A game learned from by a third of its readings"). So the 139,800 games take some two hours, not five, and the simple loop's rounds 1 to 464 go before them, 59,400 games of weaker play that no judge has learned from: 199,200 games in all, in some three hours. By the law above they would make what the judge tells squared some 1.8 times as large, if a game read by a third counts as two thirds of one, and if old and weaker games teach as much as the newer ones did. Every set's judge is kept, and `like_06` and this line's first round, which the long teaching leaves out, will show the course. The line's judge learns from its rounds in the same way.

**The first round is played out before the long teaching** (10:12 on January 1, before the judge has read it for the line). The long teaching rests on a reckoning that no game has tested: that a round gains more when its judge tells more. The judge at hand can test it now. It tells 1.3 times as much squared as the judge by which `small_like` took its steps, and read from both ends of the boards 1.3 times as much again: 1.7 times together. So the first round goes on with that judge (the one that learned the control's 21,000 games by a third of their readings, or the one of the trial of the other ends if that is taken), learns a third of the readings, and ends with its step and its match as registered above. The long teaching comes after it, still without the first round's games, which stay the test of its course; the line's second round begins with the judge that it leaves.
- *By the earlier law* (a step from n games gains 80·n/(n + 3,940) Elo, of which `small_like` had used up half) the round would gain +15, as registered. *If the gain goes with what the judge tells squared:* +45 ± 25.
- *+30 or more at the point that the match chooses:* the long teaching runs as planned. *+10 to +30:* it runs, and its judge is read after the simple loop's early rounds; if it then tells no more, those games are not worth their time and the later ones go first. *Under +10:* I look for the cause before three hours go into the teaching.

**The judge learns from each round's games at both ends of their boards** (10:38 on January 1, before it learns from the first round's). A second sweep over games that it has learned from, read from their boards' other ends, told +0.49 ± 0.11 thousandths more where +0.35 was asked (`training/metrics/lesson_truth_20261230/README.md`, "A game learned from at both ends of its board"). So in this line the judge goes over a round's games twice, as they lie and from the other ends, by a third of the readings each (`--critic-sweeps 2 --critic-readings 0.3333`). The first round's judge is the one which that trial left: what it tells is 1.6 times that of `small_like`'s squared, 2 times with both ends read, and the forecast above becomes +50 ± 25. The long teaching gets a second sweep too, after the line's first four rounds.

**The second round's games are played ahead** (12:48 on January 1; they have been played since 12:46, and no judge has read them). As with the first round's, the line's own loop plays them from the network that round 1 left, with the settings registered above, and stops before the judge reads them. Until the round goes on they tell what the present network's games teach a judge: the judge that learned the first round's 2,400 games reads them beside the one that did not. What a judge tells of the line's choices falls along the line (5.98 thousandths at the start of `small_like`, 3.22 in its last rounds, 4.17 in this line's first, by one judge at λ = 0.99), so what counts for the next rounds is its truth about the present network.

**From the second round on the fights' dice are thrown again** (12:48 on January 1, before that round's judge learns). Two other throws of each fight (`--critic-throws 2`): the judge's lesson and the policy's second lesson leave out the luck of the fights (`training/metrics/lesson_truth_20261230/README.md`, "The luck of the fights taken out of the judge's lesson"). That leaves 0.65 of the second lesson's noise, so its best weight rises from 0.08 to 0.12 (`--came-after 0.12`). The long teaching goes without them: there the same time teaches more on further games.

*The order before, for the record.* **The order of what comes before the line** (05:05 on January 1). Each of these trials costs the card an hour, as much as one and a half of the line's rounds, so the ones of least promise now wait behind its first rounds: the judge taught with steps three times as long (+0.3 ± 0.3 foreseen), its second natural step (+0.1 ± 0.2), and the second half of the test of whose decisions measure a step. Before the line stay: the judge that keeps its units' rows, the panel, and the teaching on the matches' games. The judge of the line reads each round's games from both ends of their boards (branch `feature/judge-both-ends`), which told 15% more of a walk and 10% more of a recruit for some three minutes more a round.

**The judge after the simple loop's early rounds** (read at 17:28 on January 1, written at 17:39). It has learned from the first 58 sets of the long teaching, 59,392 games of rounds 1 to 464, whose players were weaker and of other habits. What it tells of walks and recruits, in thousandths, on `like_06` and this line's second round (3,200 games that neither judge has learned from):

| | λ = 0.95 | 0.98 | **0.99** | 1, the results alone |
|---|---|---|---|---|
| `more_turned`, from which it began | 5.48 ± 0.25 | 4.79 ± 0.35 | 4.25 ± 0.46 | 3.19 ± 1.07 |
| after the early rounds | 5.24 ± 0.26 | 5.27 ± 0.36 | **5.17 ± 0.47** | 4.81 ± 1.05 |
| difference | -0.24 ± 0.21 | +0.47 ± 0.30 | **+0.92 ± 0.41** | +1.62 ± 0.95 |

So the early games were worth their time, and by the rule of 10:12 the teaching goes on in its order. At λ = 0.95 it looks no better: there the target is mostly `more_turned`'s own word a few moves on, which shares that judge's habits, and this is why the number at 0.99 decides. It gained most where the word had been quiet (+1.77 ± 0.87 in the quietest fifth of the choices) and where it had been wildest (+2.26 ± 1.14). One judge and 3,200 games: the curve over all 199,200 games says more.

**The judge after all stored games** (read at 20:44 on January 1, written at 20:48). 199,199 games in 185 sets, learned from once by a third of their readings in 3.3 hours of the card. On the 5,600 games that it has not learned from (`like_06` and this line's first two rounds), in thousandths, in brackets the share of what it says that comes true:

| | λ = 0.95 | 0.98 | **0.99** | 1, the results alone |
|---|---|---|---|---|
| `more_turned`, from which it began | 5.59 ± 0.20 | 4.97 ± 0.28 | 4.45 ± 0.37 (0.49) | 2.81 ± 0.83 (0.31) |
| after all stored games | 5.77 ± 0.20 | 6.36 ± 0.28 | **6.60 ± 0.37 (0.63)** | 6.06 ± 0.87 (0.57) |
| difference | +0.18 ± 0.19 | +1.38 ± 0.27 | **+2.15 ± 0.35** | +3.24 ± 0.86 |

- **What it tells, squared, grew 2.2 times** (1.8 were expected). On the second round's games alone, those of the present player, 2.3 times: 5.40 ± 0.55 for 3.57 ± 0.53.
- **A player that followed it from move to move would gain 64 ± 4 to 68 ± 5 Elo** (τ 0.005, λ 0.98 and 0.99; 67 ± 13 by the results), where the older judge's advice gave 51 ± 4 and 47 ± 5 (26 ± 13): `rule_worth.py`. On the second round's games 51 ± 5 for 45 ± 5.
- What the older judge said was taken back bit by bit by what came later; what this one says stands at every distance (0.53 of it at λ = 0.95, 0.63 at 0.99). The target is made from the older judge's words, so the readings at small λ favour that one.
- The line's second round and those after it use it, after it has learned from the first round's games too.

**Rounds 3 and 4** (January 1, 22:22 to 22:50), the first small ones: 500 games and one natural step each, of a KL of 0.080 and 0.078, in 15.4 and 11.9 minutes. The ways settled before held 56% and 6% of their solutions and were taken out.
(Programs of mine beside the third round's natural step made it 182 s long for the fourth's 133, and 9 of its games went on to the simulator's limit and held up the play.)

**After four rounds, against the line's start** (1,600 games, 22:50 to 22:59): **995 won, 605 lost: +86 ± 9 Elo,** where +85 ± 25 were expected. The line goes on.

- No line has gained as much: `small_like` gained 41 ± 9 in eight rounds, `small_fifth` 28 ± 9 in 32.
- The two large rounds had brought 74 ± 21 by their own matches, so the two small ones brought about 12 ± 23. I had reckoned with some 22 each. What each step is worth on games that it has not learned from is read next (`training/metrics/many_steps_20270101/moved_came.py`);
  the match after the eighth round, against the network after the fourth, decides whether small rounds gain.

**After four rounds, against two other players** (1,600 games each, 22:59 to 23:31; departure 2). The line's start had met both on the same seeds.

| opponent | the fourth round's network | the line's start | gain |
|---|---|---|---|
| round 1040 of the simple loop, both sampling | 1,085 won: +129 ± 9 | 960 won: +70 ± 9 | +59 ± 13 |
| the reference at its own decode | 1,337 won: +282 ± 12 | 1,273 won: +236 ± 11 | +46 ± 16 |

- The mean of the two gains is +53 ± 10, or 0.61 ± 0.13 of the direct gain. That is 0.6 or more, so the rule reads it as "+25 or more": a direct gain stands for strength, and the line's matches stay as registered.
- It lies right at the bar, so some four tenths of a direct gain may be knowledge of the start's own habits. Earlier lines showed some 0.4 ± 0.25 of theirs against the reference.
- +282 ± 12 is the highest level a network of this project has read against the reference.

**The fourth round's network against the second's** (1,600 games, 23:59 on January 1 to 00:09; departure 7): **819 won, 781 lost: +8 ± 9 Elo** for the two small steps together, where I had once reckoned with 44. By the rule rounds 5 to 8 learn from what came after the moves alone.

- By my reckoning such a step brings 60 ± 13 Elo a root nat. The two were longer than that pays for: on games that they had not learned from they make a KL of 0.118, where the pass had read 0.080 on its own.

**Rounds 5 to 8** (January 2, 00:17 to 01:29; departure 8): 1,000 games and one step each from what came after the moves alone, of a KL of 0.050 to 0.053, in 18.0, 17.5, 16.0 and 15.4 minutes.

**The eighth round's network against the fourth's** (1,600 games, 01:29 to 01:39): **860 won, 740 lost: +26 ± 9 Elo,** where +35 ± 20 were expected. By the rule of departure 8 the lesson stays.
- That is 6.5 ± 2.2 a round, or 63 ± 10 Elo a root nat of each step if a nat costs 150. Later rounds' gradients had promised 101 (departure 9), so some six tenths of what one judge's returns promise are true.
- By departure 9 the line goes on from 0.925 of the way of these four rounds.

**After eight rounds, against the reference** (1,600 games, 01:39 to 01:52, on the seeds of the fourth round's match; the network sampling, the reference at its own decode): **1,380 won, 220 lost: +319 ± 13 Elo.** The line's start reads +236 ± 11, the fourth round's network +282 ± 12.
- That is +83 ± 17 since the start, where the direct matches add up to +112 ± 13 (86 and 26): 0.74 ± 0.17 of the direct gain, where at least half was asked. The line's gains stand for strength.
- +319 ± 13 is the highest level a network of this project has read against the reference. Nothing is adopted: the reference is the user's to change.

**After twelve rounds, against the network that the ninth began from** (1,600 games, 03:06 to 03:17 on January 2): **836 won, 764 lost: +16 ± 9 Elo,** where +50 ± 16 were expected.
- *By departure 10's rule* (+10 to +35) both lessons stay, and the judge goes over its stored games before further rounds.
- *The forecast was too good.* It took the like moves' truth as new, but rounds 2 to 4 had learned from them under this same judge. That what one judge says is used up after some rounds is the probable cause, not shown. A reckoning that counts this, made at 02:00 after the ninth round and before the match, put the four rounds at +20 to +33.
- Four rounds of some 19 minutes gained 4 ± 2 Elo each, where the returns alone had gained 6.5 ± 2.2 in some 17 minutes. The two do not differ by more than their errors, so the drawn moves brought nothing that shows under an unchanged judge.
- *In all* the line stands 128 ± 15 Elo above its start by its direct matches (86, 26 and 16).

**Rounds 13 to 16** (January 2, 05:06 to 06:27; departure 11): 1,000 games and one step each of a KL of 0.070 to 0.071, in some 22, 19, 20 and 20 minutes.

**After sixteen rounds, against the network that the thirteenth began from** (1,600 games, 06:41 to 06:52): **812 won, 788 lost: +5 ± 9 Elo,** where +27 ± 15 were expected.
- *By departure 11's rule* the credit by part goes out again, and the line pauses until the cause is found. The code stays on its branch (`feature/near-credit`).
- *The lesson itself had promised far more.* Each round's gradient can be read along the steps of the rounds before it, whose games it has not seen. Along them it still promises 61 Elo a root nat within rounds 9 to 12 and 22 within rounds 13 to 16. At 120 Elo a nat that makes 79 and 56 Elo for the
  four rounds. The games gave 16 and 5.
- *So the cause to test first* is the judge's word on the drawn moves, which makes up most of that promise. Along the directions that many boards share it may be mostly false by now, and a step follows just these. The second time through its stored games did not change that. This is a guess until it is tested.
- *In all* the line stands 133 ± 17 Elo above its start by its direct matches.

**After sixteen rounds, against the reference** (1,600 games, 06:27 to 06:40, on the same seeds as before): **1,409 won, 191 lost: +347 ± 13 Elo,** the highest level a network of this project has read.
- That is +28 ± 18 since round 8, where the direct matches add up to +21 ± 12. Nothing is adopted: the reference is the user's to change.

## Departures

1. **Rounds of 500 games from the third on, without a match after each** (13:31 on January 1, before the second round's judge reads).
   - *Why:* one step by 2,400 games used up a quarter of what the judge told of the walks and recruits drawn, and a game of the present network teaches the judge no more than a stored one (`training/metrics/lesson_truth_20261230/README.md`, "The truth runs out along a line"). So the judge gets its truth from stored games, and a round's games are there for the player's lesson. That lesson has N / (N + 580) of what endless games would give it: 0.81 for 2,400 games in some 44 minutes, 0.46 for 500 in some 11. An hour of small rounds gains about twice as much.
   - *The second round* stays as registered: its 2,400 games are played, and a match of 800 games decides how far its step goes. It is also the first game test of the judge taught on all stored games.
   - *From the third round on:* 400 games against itself and 100 against past selves; one natural step of KL 0.035, `small_like`'s, by five products over 32 game-sides; the whole step is taken; what came after each move weighs 0.07 (its best weight goes with the games + 2,280). A step that no match has decided does not count among the settled ways.
   - *What decides stays:* after the fourth round 1,600 games against the line's start, and every four rounds after it 1,600 against the network four rounds before. The rule on two steps worth nothing needs a match after each round and falls away for the small ones.
   - *Expected:* +17 ± 10 from the second round, +5 ± 4 from each of the next two; +43 ± 15 after four.
2. **The panel waits for the fourth round and takes its network** (13:47 on January 1). One of its four matches is played: the line's start won 960 of 1,600 against round 1040 of the simple loop, +70 ± 9. The other three have not begun and would take an hour of the card.
   - *Why:* the two networks it was to compare lie some 43 Elo apart in direct play. After four rounds the line's network should lie as far above the line's start, and the start's level is known already against two players that are not its near kin: round 1040, and the reference (+235.9 ± 10.8).
   - *So:* the fourth round's network plays 1,600 games against round 1040 (sampling, the same seeds) and 1,600 against the reference at its own decode, 35 minutes in all. What counts is the mean of the two gains over the start, with an error of about 10, held against the direct gain of the same 1,600-game match that decides the line: 0.6 of it or more is read as "+25 or more" above, under 0.3 as "under +12", between as there.
3. **The small rounds' steps are longer: a KL of 0.08 in place of 0.035** (21:42 on January 1, before the third round begins).
   - *Why:* the second round's match finds the best length at one and a half times a KL of 0.16 or beyond. A step's best KL goes with the square of what a root of a nat brings, which for 500 games is some 0.76 of what it is for 2,400. If half of the second round's
     surplus was luck, and if the truth runs out after that long step as it did along `small_like`, 500 games bring 75 to 90 Elo a root nat: the best KL is then 0.06 to 0.12, and 0.08 gains some 13 Elo a round where 0.035 would gain 11. If the second round's number holds, 0.08 gains 28 for 21.
   - *The rest stays,* and so does what decides. *Expected* after four rounds: +85 ± 25 over the line's start.
4. **In the small rounds the judge learns less and the player looks further ahead** (22:05 on January 1, before the third round begins).
   - *The judge learns from a round's games once, by a tenth of their moments,* where it learned from them twice by a third. 500 games are less than a four-hundredth of what it has learned from, and its own line's games teach it no more than stored ones (13:20). By my reckoning that saves some 95 s of a round's 700. Its teaching stays with the stored games.
   - *What came after each move is taken at λ = 0.95, with a weight of 0.045,* in place of 0.87 and 0.07. The longer returns hold 1.2 times the information on what the judge does not say (`training/metrics/lesson_truth_20261230/README.md`, "Which returns show a judge what it does not know yet"). The weight is the one at which
     both lessons of a small round are as long as what they are worth, by my reckoning.
   - What decides and what is expected stay.
5. **A round's game ends after 2,000 commands, whatever the estimates say** (23:00 on January 1, before the fifth round begins; `--stop-after 2000`, branch `feature/quicker-small-rounds`). The mean of both sides' estimates then stands for its result, as in a game that ends as decided.
   - *Why.* Games that neither side can win went on to the simulator's limit of 2,000 actions a side and counted as draws: none of the first round's 2,400, 3 of the second's, 9 of the third's 500, 2 of the fourth's. They held up each small round's play, and a side that is losing can learn to hold out for a draw that no match
     counts (`training/metrics/decided_games_20261229/README.md`, "Games without an end").
   - *What it saves:* by a simulation 9% of the third round's time and 4% of the fourth's. What decides stays.
6. **The settled ways leave a step by products from a quarter of its game-sides** (23:32 on January 1, before the fifth round begins; branch `feature/quicker-small-rounds`).
   - *Why.* After the step is solved, the part of it that lies along ways whose length earlier matches have settled is taken out. That took a product with the curvature for each of the four ways, over all 32 game-sides: four of the nine products of a natural step. How far the step lies along them
     is now read from the solution's own products. Only the ways' lengths and the angles between them still need products of their own, and 8 game-sides do for those.
   - *What it saves:* by my reckoning some 40 s of a round's 700. A test holds that rough products leave little of what is settled (`tests/test_natural_step.py`). What decides stays.
7. **Rounds 5 to 8 wait for a match of the fourth round's network against the second's** (00:05 on January 2, while it is being played; none of its games has been looked at. 1,600 games, seeds from 14,000).
   - *Why.* Each small step was read on the other small round's games, from which it has not learned (`training/metrics/many_steps_20270101/moved_came.py`, Elo a side):

     | | third step | fourth step |
     |---|---|---|
     | like moves by the judge's words, on its own games | +49.8 ± 2.3 | +60.5 ± 2.6 |
     | the same on the other round's games | +11.2 ± 0.9 | +2.4 ± 0.5 |
     | by what came after the moves (λ = 0.95), on the other round's games | -6.2 ± 8.3 | -14.9 ± 16.9 |

     The fourth step keeps a twenty-fifth of its promise, by the judge's own words. So what the judge's advice has in common over many boards is learned, and a small round's lesson from the drawn moves now teaches the chances of its own 500 games. The advice itself is as good as before: a player that followed it would
     gain +73 ± 9 Elo on these two rounds' boards, +51 ± 5 on the second round's. It no longer lies in directions that many boards share. (The third step was read on games played after it, which show less than the whole step gains: the slope at its end.)
   - *What the match decides,* its Elo being m, with an error of about 9. **+15 or more:** the small steps gain all the same, and rounds 5 to 8 run as registered. **Less:** rounds 5 to 8 leave the drawn moves out and learn from what came after each move alone, by the judge's words without the fights' luck. That lesson is almost
     all chance too, but what it shows is not used up by the judge's own advice; one such step has gained 54 ± 13 Elo a root nat from 800 games. **Under -9:** besides, the line goes on from the second round's network.
   - *Expected:* m = 0 ± 12.
   - *Corrected at 00:17, before the fifth round begins: the reason above was misread, the rule stays.* The +2.4 is what the whole fourth step changes, and that holds what a step of its length costs by itself. To first order its direction still promises +21.9 ± 1.4 Elo on the third round's games, 29% of its +75.1 ± 3.4 on its own.
     So the judge's advice still has something in common over many boards; the steps were too long for what 500 games know of it. By my reckoning it can bring some 10 to 20 Elo more in all before the judge learns further, where what comes after the moves could bring several times that in many rounds. Four rounds by that alone also tell what it is worth by itself.
8. **Rounds 5 to 8 learn from what came after each move, and from nothing else** (00:11 on January 2, before the fifth round begins; by the rule of departure 7).
   - *The lesson:* every move that was played, a fight and a turn's end too, weighs the sum of the later changes of the judge's word at λ = 0.87, without the fights' luck. No moves are drawn beside it. λ is the one whose step a match has tested (+37 ± 9 Elo between its two ends, 54 ± 13 a root nat,
     from 800 games, `training/metrics/lesson_truth_20261230/README.md`); at 0.95 the returns are 1.4 times as noisy.
   - *The rounds:* 800 games against itself and 200 against past selves. Nearly all of this lesson is chance, so what a round gains goes with its games, and a round of 1,000 loses less time around them than two of 500. The step's KL is 0.05 as the pass reads it, some 0.07 on other games.
   - *The rest stays:* the whole step without a match, the settled ways, five products, the judge's one sweep by a tenth of the moments, and 1,600 games against the fourth round's network after the eighth.
   - *Expected,* by my reckoning: 54 Elo a root nat from 800 games become some 57 to 86 from 1,000, the more the better today's judge and the fights' dice left out reduce the noise. That makes +9 ± 5 a round, +35 ± 20 after four, in some 70 minutes.
   - *What decides after the eighth round:* +20 or more: the lesson stays for further rounds. +5 to +20: it stays until the judge has gone over its stored games again, then the drawn moves are tried once more beside it. Under +5: the line waits for that judge.
9. **How far the steps should go is told by the match after the eighth round** (01:15 on January 2, while the eighth round's games are played; the match has not begun).
   - *What the kept gradients of rounds 5 to 7 say:* along a round's step, where the line then stood, the later rounds' games still find a gain: 40, 30 and 48 Elo a root nat, each ± 11, 39 ± 6 together. A step that has gone its best length has nothing left there. With a cost of 150 Elo a nat the
     step pulls back by 68, so at its start it was worth 107. That makes some 17 Elo a round, and steps 1.6 times as long would be best. All this is in the words of one judge at λ = 0.87: errors that its words share from round to round look like a gain too. Only the match tells them apart.
   - *The rule,* the one by which rounds 1 and 2 found their length: with G the match's gain over the four rounds and 7.7 Elo the cost of a step of KL 0.051, t = (G / 4 + 7.7) / 15.4, here between 0.8 and 1.6. The match's error makes ± 0.14 of it. The line goes on from t times the way of
     rounds 5 to 8, and the steps of rounds 9 to 12 have a KL of 0.05 t². Under +20 the rule of departure 8 stands before this one.
   - *The rest stays,* and after the twelfth round 1,600 games against the network that the ninth began from. *Expected:* +35 to +65 from rounds 5 to 8, and as much from the next four.
10. **Rounds 9 to 12 learn from the drawn moves and from what came after each move, 1,000 games a round** (01:43 on January 2, after the match of round 8 and before round 9).
   - *The reckoning:* a step gains a·√KL − 150·KL, with a the true worth of a root nat of it. a = S / o, where S is the lesson's true part and o what the step promises on its own games. Matches give S: 155,000 Elo² a nat for the returns at λ = 0.87 (rounds 5 to 8: a = 63 ± 10 at o = 2,480), 27,000 to 38,000 for the like moves
     (`like_06`: a = 90 ± 13 at o = 300 to 425). For the line's judge and 1,000 games that makes a some 67 for the like moves (half of what the judge says of them being true) and 63 for the returns. The two steps are nearly at right angles, so together 91.
   - *It fits what was played:* rounds 3 and 4 should have gained 8 together (+8 ± 9 came), round 2 32 (+51 ± 12).
   - *The form:* eight moves are drawn beside each walk and recruit, and the returns weigh 0.09 of their face value, each lesson by its own a / o. 800 + 200 games, λ = 0.87, KL 0.05 and the whole step as before; rows go back by `--rows-under 0.0004`.
   - *Expected:* +13 ± 4 a round where rounds 5 to 8 had 6.5 ± 2.2, in some 21 minutes for 18. +50 ± 16 after the four.
   - *What decides after the twelfth round,* by 1,600 games against the network that the ninth began from: +35 or more: both lessons stay. +10 to +35: both stay, and the judge goes over its stored games before further rounds. Under +10: the drawn moves go out again, and the judge learns first.
   - *A first form of this departure,* written at 01:38 and withdrawn before any round used it, would have shortened the returns' reach to λ = 0.5. Why not is told in `training/metrics/lesson_truth_20261230/README.md`, "How far the returns should look".
11. **Rounds 13 to 16 learn from a renewed judge, and the returns are credited part by part** (04:30 on January 2, after the match of round 12 and before round 13). The rule of departure 10 asks for the judge; the rest comes from readings of stored games (`training/metrics/lesson_truth_20261230/README.md`, "Credit by nearness" and "Credit by part").
   - *The judge* goes over its 199,199 stored games a second time, from the boards' other ends, beginning with the line's own judge after round 12, and the line takes it up.
   - *The returns weigh, beside the like moves:*
     - 0.3 on where a walk goes, and there only by what its own unit does next and by what then happens within 3 hexes of where it set out (`--near-hexes 3 --near-share 0.3`);
     - 0.1 on which unit acts and whom it attacks (`--came-after 0.1`);
     - 0.03 on whether a unit, a recruit or the end is next, on attack or walk, and on the whole of a recruit (`--dear-share 0.3`).
     - It was 0.09 on everything.
   - *Why so:* a part's best weight is its truth over its noise times its price. What the like moves and the nearby returns still hold is known only roughly (2,000 to 15,000 and 20,000 to 63,000 Elo² a nat). Over that range these weights bring on average 0.8 of what the best ones would, and never less than 0.6.
   - *The length:* KL 0.07 in place of 0.05. A nat of this step costs some 117 Elo by the same prices, for 132 before, since less of it goes into the dear parts.
   - *The rest stays:* eight moves drawn beside, 800 + 200 games, λ = 0.87, the whole step.
   - *Three things change at once.* Each has its own number, read beforehand from stored games. The match tells what they bring together, not which of them brings it.
   - *Expected:* +27 ± 15 from the four rounds. In the middle of the range above the form of rounds 9 to 12 is worth 4 Elo a round, which is what they gained, and this one 7.
   - *What decides after the sixteenth round,* by 1,600 games against the network that the thirteenth began from:
     - +15 or more: this form stays, and the line goes on with it;
     - less: no more than rounds 5 to 12 gained in the older forms under the older judge. Then the credit by part goes out again, and the cause is looked for before the line goes on.
   - At round 16 the loop also plays its 1,600 games against the reference. Round 8 read +319 ± 13 there.
12. **Rounds 17 to 20 learn from the returns alone again, as rounds 5 to 8 did** (09:30 on January 2, before round 17). The cause that departure 11 asks for is read from stored games (`training/metrics/lesson_truth_20261230/README.md`, "Which of the two lessons still holds").
   - *What was read:* the lesson of rounds 9 to 12 taken apart into the drawn moves' part and the returns' part, and what the returns of the other rounds say along each.
     - Along the drawn moves' steps they say −11 ± 4 Elo a root nat, where the judge's word on the moves drawn in other rounds goes on promising 63 ± 5.
     - Along the returns' own steps they say 37 ± 2, the same in every round from 5 to 13.
   - *So the drawn moves go out.* They took more than half of each step's length since round 9. Everything else is as in rounds 6 to 8: 800 + 200 games, every weight the return at λ = 0.87, KL 0.05, `--rows-under 0.002`, the judge learning from a tenth of each round's readings.
   - *Expected:* +25 ± 9 from the four rounds, what rounds 5 to 8 gained (+26 ± 9).
   - *What decides after the twentieth round,* by 1,600 games against the network that the seventeenth began from (seeds 888,000):
     - +15 or more: the line learns from the returns alone from then on;
     - less: the returns' lesson has run out as well, and the line ends unless a new lesson is found.
   - The larger network's teaching begins after that match, whatever it says (`docs/large_network_prereg_20261204.md`, item 28). If the line goes on, it does so at a later pause of that run.
   - **The reason given above is withdrawn** (10:28 on January 2, during round 19): the −11 ± 4 came from a wrong calculation (the README's section says how). The rounds go on as registered: they tell what the returns alone still bring, which every other form is held against. Whether the drawn moves come back is for "Is the mixed step solved?" in the same README.
   - **Result (11:07 on January 2): +45 ± 9 Elo over round 16's network** (902 to 698, 3 others, seeds 888,000), where +25 ± 9 was expected and +15 was the bar. By the rule the line learns from the returns alone from now on.
     - *The line had not used up its lesson.* The returns alone have brought +71 ± 13 in eight rounds (5 to 8 and 17 to 20), the two forms with the drawn moves +21 ± 13 in the eight between.
     - *And the rounds are shorter:* 17 to 21 minutes, where rounds 9 to 16 took 19 to 33.
     - *In all* the line stands 178 ± 19 Elo above its start by its direct matches (86, 26, 16, 5 and 45).
13. **Rounds 21 to 24 follow in the same way, and the larger network waits** (11:16 on January 2, before round 21).
   - *Why at once:* item 27 of the larger network's registration gives it the card when this line stops gaining, and I had taken rounds 13 to 16 for that. Rounds 17 to 20 are the line's best since its first four. So the last point of departure 12 (the teaching begins after the match, whatever it says) is taken back. The larger network gains by it too: the stronger its teacher, the higher it begins.
   - *Before round 21* the card reads "Is the mixed step solved?" (`training/metrics/lesson_truth_20261230/README.md`), some 50 minutes. Its first start at 11:07 failed before it read anything: the loader did not know the games that the products go over. If the drawn moves are to come back, that is a departure of its own.
   - *Expected:* +30 ± 12.
   - *What decides after the 24th round,* by 1,600 games against round 20's network (seeds 890,000): +15 or more: four rounds more; less: the line pauses, and its newest network teaches the larger one.
14. **A match decides which lesson rounds 21 to 24 learn from** (12:03 on January 2, with two of the four rounds of "Is the mixed step solved?" read, before the other two and before round 21).
   - *What the two rounds say* (10 and 12; the returns of the other rounds along each step, Elo a root nat): the mixed step as it was taken 18 and 3, the returns' own step 25 and 22, the mixed step solved again with a metric told by drawn signs and ten products 37 and 30. So the mixed step was badly solved, and solved well it reads half as much again as the returns' own from the same games.
   - *Why the reading does not decide alone:* its bars are in another measure than its readings. I reckoned the bars (47 and 37) with the KL that the pass reads of its steps, on the sides of past selves; the test brings every step to its KL on the next player's own games, where the same steps are about twice as long (`training/metrics/natural_step_20261229/README.md`, "But the past selves' decisions are not the network's"). In the test's measure the bars are some 32 and 25, and the returns' own steps read 24 there. Games are the better witness anyway.
   - *The match:* round 8's network moved by the four rounds' steps (9 to 12) of both lessons, against the same network moved by the four steps of the returns alone, each step at a KL of 0.05 and with the settled ways taken out, as the line does it. 1,600 games, both sampling, seeds from 16,000. The mixed step has the best form that a pass can make by the four rounds' reading, the cheapest within 3 of the best (`wesnoth_runs/tools/both_or_returns.py`).
   - **What decides:** *+5 Elo or more:* rounds 21 to 24 learn from both lessons in that form, eight moves drawn beside and the returns at 0.09, as in rounds 9 to 12; *less:* from the returns alone, as departure 13 has it. Rounds of both kinds have taken 19 minutes; the better solve costs some two more, which +5 pays for.
   - *Expected:* +15 ± 15. By the matches of rounds 5 to 16 a step has been worth 1.6 to 3.1 times what this reading says of it, the low readings more than the high ones. So four steps of the returns alone should bring some 25, the better mixed ones 35 to 50.
   - The rule after the 24th round stays: +15 or more over round 20's network, seeds from 890,000.
   - **Result (12:52 on January 2): +8 ± 9 Elo for both lessons** (819 to 781, seeds from 16,000; +11 ± 8 with the dice's luck taken out). That is over the bar of +5, so rounds 21 to 24 learn from both lessons. The form is the one that read best over the four rounds (34 against 28 for the returns alone): a metric told by drawn signs, ten products, the settled ways taken out (branch `feature/metric-by-signs`, 54581f08). The leg began at 12:52.
     - *It is the better guess, not a proof:* the lead is no larger than the match's error.
