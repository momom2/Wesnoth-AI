# The small network's next line: like moves held against each other by the better judge (registered on December 31, 2026, at 21:22)

**Why.** One step of the small network by this lesson gains 90 ± 13 Elo a root nat: moved forward and back along it, it won 940 of 1,600 games against itself, +61 ± 9 Elo
(`../training/metrics/advice_and_size_20261231/README.md`). The lines before had no such lesson: `small_quick` ended +5 ± 9 Elo from where it began after eleven rounds, some of whose lessons were false. The
network twice as wide gained less by the same lesson (59 ± 12) and costs 1.7 times as much a round, so the small one plays. A wider one can be grown from it whenever it stops.

| | |
|---|---|
| start | `pi_0006` of `small_quick`: some +224 over the reference when both sample |
| lesson | the judge's word right after each of eight moves drawn from the like of the one played (another walk of that unit, another recruit), each against their mean; λ 0; fights and ends weigh nothing (0.84.0) |
| judge | the mean of its weights after 32,000 stored games more than the last line's judge had seen, the last 16,000 by SOAP's steps (`wesnoth_runs/long_20261231/soap`, chosen at 21:41, before the line began, when it had won its trial); in the line it reads each round's games, then learns from them by Adam at 3e-5 |
| a round | 400 games against itself, 100 against past selves (the 79 of `pools/in_turns` and the line's own); each part starts while the one before it runs |
| step | the natural step at a KL of 0.035 a decision, ten products over 32 game-sides each (0.85.0) |
| win estimate | eight sweeps a round at λ 0.95, Adam at 2.8e-5, as before |

Folder `wesnoth_runs/small_like`, code at a11c21dd (its checks are green).

**The step's length.** A step gains a·√KL − c·KL with c = 137 Elo a nat, at best at a KL of (a / 274)². The test's step learned from 1,600 game-sides, a round has 900: by what the test's halves promised each
other its a is 0.86 times that, 77, and the best KL 0.079. But steps of successive rounds share a way, which is used up as it is walked; for an a of 55 the best is 0.040. Steps come out some 1.2 times as long as asked, so
**0.035 is asked**: at an a of 77 it gains +10 Elo a round, at 55 +5.5, and it loses only below 28.

## What decides

1. **Round 1, before I leave the line alone:** the replay's KL is under its limit of 1e-4, 15 to 40% of the rows go on, the natural step reads its KL within a tenth, the judge's part ends well. If not, the line stops until
   the cause is found.
2. **After round 8:** its network against the start, 1,600 games, both sampling. *Forecast:* +35 ± 20. (My forecasts for the last line were +70 and read -15 and +14.) At +20 or more the line goes on. Under that it
   stops, and the cause is looked for along its own way first, as before.
3. **After every eighth round from then on:** the new network against the one eight rounds before, in the same way. When two such matches in a row read under +5 the line ends.
4. **After rounds 16 and 32:** 1,600 games against the reference, sampling against its own decode, as in the lines before. At least half of what the direct matches add up to should show there, two errors allowed. If not, the line
   gains against itself only, and the past selves' share is looked at first.

## What is read besides

- The time of a round, by part. *Forecast:* 11 minutes.
- What each round's step promises on the next round's games, and what share of it the matches keep.
- What twice the game-sides in the products would bring, on the line's own gradients, at a pause.

The judge's long teaching goes on in the pauses between the legs. A judge that has learned more takes its place in the line by a numbered departure.

## Departures

1. **A second lesson: what came after each move** (written at 22:45 on December 31, before it takes effect). The move played weighs, beside the judge's word on the moves like it, 0.05 of what the judge's words change by over the decisions that follow, by λ 0.87 (`--lam 0.87 --came-after 0.05`,
   branch `feature/what-came-after`). So fights, the ends of turns and which unit acts are taught too. A step from it alone gained +37 ± 9 Elo in a match of its own, going another way than the like moves' step (`../training/metrics/lesson_truth_20261230/README.md`, "What came after each move, as a second lesson", where the 0.05 comes from).
   *Expected:* a step gains 1.27 times as much as by the like moves alone. The line's first rounds learn by the like moves alone, as registered; this enters at the first round after its code is checked and merged.
2. **The judge learns by SOAP's steps in the line too** (written at 22:45, with the same change of the code): matrices at 1e-4 along the axes of their gradients, the rest at 3e-5. It had told 5.5 thousandths of a move's worth for Adam's 5.1 after the same games.

## A test of the steps' length (registered at 00:25 on January 1, before round 8's end)

*What was seen.* After seven rounds each round's gradient promises as much along the steps already taken (81 Elo a root nat by the judge's word, mean of 21 pairs of rounds) as along the steps still to come (82). One round apart it is 94 and 101, six rounds apart 54 and 61. A step that has the length that suits it leaves little to be had along it. By the 137 Elo that a nat of noise has cost here, a step of 0.035 nats, about three quarters of it noise, should take some 40 off. So either the steps are far too short, or the lesson does not see what they cost. The judge's word cannot tell the two apart. Games can.

*What is run.* The network twice as far along the line's way, `pi_0006` + 2 × (round 8's network − `pi_0006`) in the policy's tensors, against round 8's network: 1,600 games, both sampling, right after the match of round 8 against the start.

*What decides.* X is what round 8's network gains over the start, Y what the farther one gains over round 8's. A parabola through the two has its top at the length f = (3X − Y) / (2 (X − Y)) of the way walked. The KL asked of a round is then multiplied by f², by at least a half and at most four, as a numbered departure. At Y of +17 or more the line goes on from the farther network, and three times the way is tried as well.

*Expected.* By the known cost of noise Y = −22 ± 20 and f about 1.1, so nothing changes. If the steps are far too short, Y is above 0.

## Results

**The start** (22:07 to 22:22 on December 31): `pi_0006` reads **+233 ± 11 Elo** against the reference, sampling against its own decode (1,269 of 1,600 games). So the line begins at the level at which the small network has stood since December 29 (+219 to +236).

Its first round waited for a match on a second lesson (departure 1), and began at 22:45.

**Rounds 1 to 4** (22:45 to 23:32, 644 to 722 s each; from round 3 on with both lessons and SOAP's steps for the judge, departures 1 and 2). Every condition on a round's step held:

| round | game-sides, decisions | play, judge, pass (s) | replay KL | rows going on | the step's KL, read on other games | first-order gain claimed at that length |
|---|---|---|---|---|---|---|
| 1 | 900, 185,511 | 156, 193, 369 | 2.3e-5 | 0.255 | 0.0348 | 0.198 |
| 2 | 900, 186,951 | 141, 190, 369 | 2.1e-5 | 0.256 | 0.0350 | 0.198 |
| 3 | 900, 191,261 | 152, 190, 364 | under 1e-5 | 0.350 | 0.0339 | 0.251 |
| 4 | 900, 172,478 | 126, 173, 342 | 1.2e-5 | 0.345 | 0.0350 | 0.275 |

The steps of two rounds have a cosine of 0.09 to 0.18. One round's gradient along another's step promises 66 to 140 Elo a root nat, 103 on average; that is the judge's own word, of which a half came true at the like moves' step.

**Rounds 5 to 8** (643 to 778 s each). The conditions held again:

| round | game-sides, decisions | play, judge, pass (s) | replay KL | rows going on | the step's KL, read on other games | first-order gain claimed at that length |
|---|---|---|---|---|---|---|
| 5 | 900, 183,804 | 136, 181, 387 | under 1e-5 | 0.355 | 0.0349 | 0.221 |
| 6 | 900, 181,150 | 132, 179, 349 | under 1e-5 | 0.347 | 0.0324 | 0.178 |
| 7 | 900, 185,295 | 139, 184, 453 | 2.2e-5 | 0.360 | 0.0350 | 0.269 |
| 8 | 900, 199,513 | 145, 192, 389 | under 1e-5 | 0.362 | 0.0348 | 0.265 |

In round 7 a reading of mine on the processor ran beside the pass and cost it 90 s.

**The match after round 8** (00:33 to 00:42 on January 1): its network wins 893 of 1,600 games against the start, **+41 ± 9 Elo**. That is over the +20 asked for, and near the forecast of +35 ± 20: **the line goes on**. It is the first line of the small network to gain in games since December 30. Eight rounds took 91 minutes of the card.

**The match of the doubled way** (00:41 to 00:51): start + 2 (round 8 - start) wins 440 of 1,600 games against round 8's network (1,160 lost, 6 without a result), **-168 ± 10 Elo**. The steps are not too short. By the parabola through the two matches the best point lies at 0.70 of the way (about +51 over the start, against round 8's +41), so by the rule the KL asked a round is halved, to 0.0175 (**departure 3**, from round 9 on).

What the farther network does: it makes 11.2 walks in an own turn of turns 1 to 6, round 8's 8.8 in the same games, the start 7.7; and it recruits less later on (0.83 a turn against 1.11 in turns 7 to 12). The line has learned to move more of its units before it ends a turn. That was worth something, and twice as much of it is harmful.

## Is the lesson blind along the line's own way? (registered on January 1 at 01:02, before its matches)

After eight rounds the lesson promises as much along steps taken as at the start: round 8's gradient promises +107 Elo for another stretch of the whole way (+51 along the first four rounds' part, +56 along the last four's, its own step left out). The parabola says about -63 there, a curve of the third degree -37. If games agree with the parabola, every further round adds to a habit that is already overdone: that would explain why each line of the small network gained at first and then stood still.

*Measured:* four networks around round 8's, each half a part forward or back along the way of rounds 1 to 4 and along that of rounds 5 to 8 (`tools/way_parts.py`, outside the repository). Forward along both against back along both, 800 games; forward along the first and back along the second against the reverse, 800 games. Every game tells of both parts: the slope along each is known to ± 9 Elo a whole part, their sum to ± 12. All sample.

*What decides.* The sum of the two slopes S:
- S of +50 or more (half the promise): the lesson still holds along the way. The line goes on from round 8's network at half the KL.
- S under +25: the lesson is blind there. The line then goes on from the best point that all four matches give, and **what games have told, the lesson may not overrule**: each natural step is made conjugate to the measured parts of the way (its component along them, in the metric of the KL, is taken out), so that only what is new moves the network.
- In between: round 8's network, half the KL, and the same test again after round 16.

*Expected:* S = -50 ± 30.

**Result** (01:14 to 01:24). Forward along both parts wins 354 of 800 games against back along both, **-40 ± 12 Elo**; forward along the first and back along the second against the reverse 394 of 800, -5 ± 12. So a further stretch of the first four rounds' part is worth -22 ± 9, of the last four's -18 ± 9, where the lesson promised +51 and +56. **The lesson is blind along the line's own way.** At the start it was right there: the matches give the whole way a slope of +83 to +145 Elo at its beginning, and round 1's lesson said +133.

- *What it means.* The lesson does not notice when enough of a habit is enough. A line that only follows it goes on along the same way past its best point, and what it adds there costs what it had gained. That is a cause, found in games, for a level that stays the same round after round.
- *Why the judge cannot tell.* The 147 Elo between promise and truth are, spread over a game-side's 215 decisions, a thousandth of the chance to win at each, always to the same side. In games of a network against itself both sides have the habit, so the results say nothing of it. By my reckoning 900 game-sides tell the slope along one given direction to ± 230 Elo a root nat by their results, a match of 1,600 games along that direction to ± 11.
- *The best point.* A curve of the third degree goes through all three matches and has its top at 0.83 of the way, the parabola at 0.70. At 0.8 they promise +3 and +8 Elo over round 8's network, and a third less of the steps' noise.

### The judge does see it, a turn later (read on January 1, 01:24 to 02:20; not registered)

On each round's 400 games: what another stretch of the way gone so far is worth, in Elo for the whole of it, by four words. *Like:* the drawn moves compared by the judge's word right after each, the line's lesson. *Right after:* the same word, over the moves played. *Returns:* the judge's later words, each decision further on counting λ times the one before (0.95: some 20 decisions). *Games:* the parabola through the three matches.

| before round | like | right after | returns, λ 0.87 | returns, λ 0.95 | games |
|---|---|---|---|---|---|
| 1, along the whole way to come | +157 ± 5 | +223 ± 10 | +170 ± 17 | +154 ± 26 | +145 |
| 2 | +20 ± 1 | +26 ± 2 | +22 ± 4 | +23 ± 6 | +15 |
| 3 | +38 ± 1 | +52 ± 3 | +33 ± 7 | +24 ± 12 | +23 |
| 4 | +46 ± 2 | +59 ± 4 | +28 ± 9 | +9 ± 15 | +25 |
| 5 | +58 ± 2 | +78 ± 5 | +29 ± 11 | +15 ± 18 | +21 |
| 6 | +72 ± 3 | +100 ± 6 | +46 ± 13 | +20 ± 21 | +9 |
| 7 | +83 ± 4 | +124 ± 8 | +62 ± 14 | +10 ± 26 | -8 |
| 8 | +91 ± 4 | +139 ± 10 | +63 ± 20 | +27 ± 34 | -33 |

The lesson's promise grows with every step taken, by some 14 Elo each, as if nothing had been used up. What came after the moves stopped growing at the third round. At round 8 the word right after a move says +139, two decisions on +86 ± 18, at the turn's end +48 ± 26, when the own side moves again +11 ± 52, and one round of turns later -72 ± 78.

- *So the word right after a move is what errs, not the judge's sight.* It holds what such a move was worth before; the words that follow take it back. A judge free of that would not change its mind on average. Its own teaching tells it so, but learns it slowly.
- *Why there.* The line walks where the judge's word is highest, so it gathers just those of its errors that point up. They are small move by move, and all to one side.
- *What follows from it.* A way once gone must be judged by what comes after, by matches or by returns. 400 games tell a slope by returns to ± 47 Elo a root nat, a match of 800 games tells it to ± 16: for a round of 500 games a match is the cheaper of the two.

## Rounds 9 to 16: departures 3 and 4 (registered on January 1 at 01:25, before they ran)

3. The KL asked a round is **0.0175** in place of 0.035 (the rule of the test of the steps' length).
4. The rounds begin at **0.8 of the way** from the start to round 8's network (`further_20270101/x0.8.pt`), and each natural step **leaves out what lies along the two parts of the way** (`--settled`, by two more products with the policy's Fisher matrix a round): there the games have judged. They run in a folder of their own, `small_like_b`, rounds 1 to 8, with round 8's judge, which goes on learning. To the 79 past selves come the networks of rounds 2, 4, 6 and 8.

*What decides.* Its last network against its first, 1,600 games, both sampling. Then forward against back along the new way as above, in two halves of it, 800 games each.
- **+10 or more:** the lesson has new things to teach once the old are settled. The line goes on by such stretches: eight rounds, the matches along their way, the best point, the way settled.
- **Under +10:** this judge has given what it has to give. The line waits for a better one.

*Expected:* **+24 ± 15**. In rounds 5 to 8 what was new beside the first four rounds' way had, by the matches, a slope of some 125 Elo a root nat at its beginning; a stretch of 0.2 nat then gains some +24.

Without the two departures I would expect a loss: the same habit again, from its best point on.

**Put aside at 02:22, before they ran.** All the evidence of the first eight rounds lies in their way, so from the same judge a further stretch beside it has only what 4,000 new games tell better: +11 by my reckoning, not +24. The judge is taught first, and the line then goes on in larger rounds, the length of whose steps is set by games: `docs/small_judged_prereg_20270101.md`.

## Against the reference (read on January 1 at 02:35)

The network at 0.8 of the way won 1,273 of 1,600 against the reference, sampling against its own decode: **+235.9 ± 10.8 Elo**, where the line's start has +233.3 ± 10.7 on the same seeds. **The gain of +41 ± 9 in direct play does not show there: +3 ± 12.** All of it would be 2.7 errors away, half of it 1.5.

It is not the first time. Gains in direct play beside those against the reference, on the same seeds each:

| line | direct | against the reference |
|---|---|---|
| `small_main` | +42 ± 8 | about 0 |
| `small_fifth`, rounds 0 to 32 | +28 ± 9 | +35 ± 13 |
| `small_fifth`, rounds 32 to 48 | -3 ± 9 | -7 |
| `small_quick` | +5 ± 9 | +14 |
| `small_like`, to 0.8 of its way | some +43 | +3 ± 12 |

Together some 0.4 ± 0.25 of a direct gain shows against the reference. `docs/small_judged_prereg_20270101.md` ("Before its first round") asks two other players.
