# The small network's own games in the turn form: was it noise that held its level?

*Registered on 2026-12-28 at 19:10, before it runs.*

**The question.** From round 624 to round 1,024 the small network's matches stood level, at
+195.1 ± 2.8 Elo against the reference. The reading of 2026-12-28 finds the likely cause in
the noise of its steps: at that level a round's lesson brings as much as the step's noise
takes away (`../training/metrics/speed_survey_20261228/algorithm.md`, 5). If so, a lesson with
less noise lifts the level. If the network's size is what held it, nothing rises.

One match speaks against it. By the same balance an average of the weights over rounds 736 to
1,024 should have played about 14 Elo above round 1,040's network, since averaging takes the
steps' noise out; it read 20.8 ± 12.3 under it (`../training/metrics/small_average_20261228`).
An average of networks may lose for a reason of its own, but the answer is open.

**Why before the larger network's own games.** They will run on this pass, this server and
this lesson for weeks, and at their pace a match shows nothing in the first ones. The small
network plays and learns from as many games in about a seventh of the time, so a defect or a
wrong setting shows here within a day. And the larger network is taught from the small one's
laws: a stronger small network is a better teacher.

**What the user said of the small loop.** They stopped it at round 1,040, for the larger
network to have the card. It stays stopped and its folder is not touched. This is a test, in a
folder of its own and with an end. They are told of it.

**What runs.** `scripts/simple_loop_local.py` in `wesnoth_runs\small_turns`, from the averaged
network of the third test (`turn_sequence_prereg_20261228.md`), which reads +174.7 ± 13.9. As
in the small loop: a fifth of the games against a past self of this loop, one step of Adam a
round, matches of 800 decisive games by sampling against the reference, always from the same
seeds. What differs:

- The network reads a side's turn as one sequence.
- **The lesson:** λ 0.95 over the mean of both sides' win estimates, in place of λ 0.99 over the
  side's own. On the small loop's 1,040 rounds that is worth 1.83 ± 0.09 times as much signal
  over noise, by the logs and along 30 directions of the policy (`algorithm.md`, 3.8). Over the
  whole network its noise is confirmed (0.21 of today's, in squares); its signal cannot be read
  from stored games (`../training/metrics/lesson_weight_20261228/README.md`). A quarter of its
  push, in squares, goes astray where the win estimate is wrong. So this test is also what
  decides about the lesson.
- **A round is 256 games** (204 against itself, 52 against a past self) and its step is 1.41e-5
  long, where they were 128 and 1e-5. Twice the games halve the squared noise of a round's
  gradient, which Adam divides by its size: with the step √2 longer, 256 games move the network
  as far along the lesson and as far astray as two rounds of 128 do. What changes is the time
  that is the same for each round (three starts of programs and the last long games), which is
  spent half as often. The user left the 128 open to revision.
- The two sets of a round's games are played at the same time.
- The optimizer's state is new, as the larger network's will be. The survey's balance puts the
  cost of its first steps at about 4 Elo, once.

**How long.** 128 rounds (32,768 games, as many as 256 rounds of the small loop), a
match before round 1 and after every 8th: about 19 hours of the card, at a stop of the
larger network's teaching, which starts again by itself when this ends, whatever the end.
The rounds run in legs, and short readings for the larger network may go between two legs. A
change to the code that alters nothing but the time may enter between two legs; it is noted
under the results. Anything else is a departure, written before it takes effect.

**How a match is read.** As always, and besides with the luck of its dice and its seeds taken
out (`../training/metrics/turn_selfplay_20261228/level.py`): on the small loop's 27 matches of
rounds 624 to 1,040 that reading has the same mean (+197.0 against +196.4) and its error is 11.3
where the plain one's is 14.3. The old level by it is +197.0 ± 2.7.

**What decides** is the mean of the last four matches, dice and seeds taken out. Its error is
about 7, a network's own scatter from match to match (8 Elo) included.

- By the survey's balance it should read about +223 if the new lesson is worth 1.83 times
  the old one, and +190 if it is worth no more.
- **At +212 or more,** two errors of the difference above the old level, it was noise and not
  size that held it. Its last network then teaches the larger one, and the larger network's own
  games take this lesson. Whether the small network goes on as the main line, on what the test
  shows it gains in a day, is decided then, in a document of its own.
- **Under +212** nothing is shown about the level. The larger network's own games keep this
  lesson as long as the matches here have not fallen below their first one, and the better of
  the last network and round 1,040's, in a match between the two, is the teacher.
- **It ends early** if two matches in a row read more than three standard errors under the
  first, or if one of the tools' own barriers fires. Then something in the new pass, server or
  lesson is wrong at the scale of games, and the larger network's own games wait until it is
  found.

**What is read besides,** each round: the replay's check of the logged probabilities, the
memories' gap, the policy's mean log probability (`algorithm.md`, 5.1: it stopped rising when
the level did), the step's length, and the seconds of the play and of the pass. At each match: what a weighted
draw of the turns would be worth on these rounds (`../training/metrics/turn_draw_20261228`: 1.25
to 1.28 by the rehearsal, under the 1.3 at which it would be used). After the end: the pace that
fits all the matches on the balance's curve.

## Results

It runs since 2026-12-28, 19:59, on the code of 0.67.0 (7a801a15, CI run 52358698361).

**The matches.** "Corrected" is the reading with the dice and the seeds taken out
(`training/metrics/turn_selfplay_20261228/level.py`), the one that decides.

| after round | as played | corrected |
|---|---|---|
| 0 | +180.3 ± 14.0 (591 of 800) | +190.3 ± 11.4 |
| 8 | +204.7 ± 14.5 (612 of 800) | +200.6 ± 11.3 |
| 16 | +191.7 ± 14.2 (601 of 800) | +187.3 ± 11.3 |
| 24 | +188.3 ± 14.1 (598 of 800) | +195.0 ± 11.3 |
| 32 | +183.7 ± 14.0 (594 of 800) | +194.1 ± 11.5 |

The third test's match of the same network read +174.7 ± 13.9 and +184.6 ± 11.6, so the start is at
about +187 ± 8 corrected, where the old small network's level is +197.0 ± 2.7. Rounds 8 to 32 read
+194.2 ± 5.7 together. The forecast has +194 for these four at the pace that the logs give this lesson, and
+185 at the old one: on its course so far, and nothing shown yet.

**It has sharpened, not climbed** (read on 2026-12-29 at 04:46). At its own games' positions the law's
entropy fell steadily from 0.849 ± 0.008 nats a decision in round 1 to 0.706 ± 0.006 in round 32; the
network it was copied from plays at 0.702 ± 0.006. What the 24 first rounds moved the network by still
reads +27 ± 5 Elo to first order along the gradients of rounds 25 to 32
(`training/metrics/natural_step_20261229/after.py`), where the matches show +7 ± 10. Part of what these
rounds learned is to undo the copy's blur.

**It pauses after round 32** (2026-12-29, 04:47) for a line of its own with another optimizer's step from
the same network (`docs/natural_step_prereg_20261229.md`), whose result says whether it goes on.

**The rounds.** A round takes 7 to 8 minutes, as reckoned: rounds 2 to 8 played for 128 to 153 s and
learned for 273 to 311 s, from 460 game-sides and 115,000 to 122,000 decisions each (round 1 from
512 sides, since its past self was the network itself). Our programs hold at most 4,014 MB of the card in a match and
3,675 MB in a round, of the 5,076 they may. The pass finds the players' log probabilities again to
a KL under 1.5e-5 in either direction.

**The draw of turns stays out of this test.** Read again after round 8 with the real times and the
logs of rounds 5 and 8, it is worth 1.29 at half the rows, just under the 1.3 set for it
(`training/metrics/turn_draw_20261228/README.md`). It would change the test's noise a round halfway
through, for about four hours of the card saved.
