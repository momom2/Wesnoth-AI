# The small network's next line: a better step, and games that end once they are decided

*Registered on 2026-12-29 at 07:53, before it runs. At 07:54, before its first game, a round became 500 games and
not 512: the loop's seeds hold no more.*

**The question.** The small network stood level at +195.1 ± 2.8 Elo for 400 rounds of the old loop. Does it
rise when its games are used better? It is the running test's question
(`turn_selfplay_prereg_20261228.md`), whose Adam steps gained nothing in 32 rounds that games can show
(-2.8 ± 10.9 against the network they started from). This line takes that test's place and its bar.

**Why the small network.** By the measured costs a game teaches it as much as it teaches the larger one, at
a seventh to a tenth of the card's time. Whatever it gains the larger network is then taught, from its whole laws.
The larger one's teaching waits meanwhile, at step 10,801.

**What runs.** `scripts/simple_loop_local.py` in `wesnoth_runs\small_main`, from the long step's network (`natural_step_20261229\long_32\step_00800.pt`, 871 of 1,600 games against round 40's of the natural line, +30.9 ± 8.7), on the code of
`exp/exact-step` at dd222b42 (CI run 52462801426, green). As in the running test: a fifth of the games against a past
self, λ 0.95 over the mean of both sides' win estimates, matches of 800 games by sampling against the
reference on the same seeds. Five things differ from it. The user's rule is one factor at a time; these go in
together, because each has its own number already and no match could tell them apart in a day:

| what | its number before it runs | what would take it out |
|---|---|---|
| **The natural step in Adam's place**, a KL of 0.002 a round, as rounds 33 to 40 had 0.001 for half the games (`natural_step_prereg_20261229.md`) | one long step along 400 level rounds: +20.9 ± 8.7 Elo in 1,600 games, where Adam gained nothing; 1.5 to 3.9 times Adam's progress for its noise | rule 2 below |
| **Two products with the policy's own curvature correct the step**, 8 games each, and 8 others read its KL before it is taken (`../training/metrics/natural_step_20261229/README.md`) | half as much again for the same KL along the past evidence; +6.0 ± 2.5 Elo a root nat on 16 for a single round, by a reading chosen after the fact; about 45 s a round | rule 3 below |
| **The step shortens** as one over the round, from the 80th on (`--natural-kl-until 80`) | what noise costs, 253 ± 89 Elo a nat, against a gain that shrinks as the level rises; by the arithmetic the best length falls so | the gradients of successive rounds, read against the last steps: if they still agree with them, the steps are too short |
| **Games end once both sides' estimates have called them at 0.9**, a fifth of them played on | on stored games 0.958 ± 0.026 of the lesson for 0.65 of the decisions; wrong in 2.3 ± 0.2% of the games (`../training/metrics/decided_games_20261229/`) | the loop's warning: the games that are played on contradict the call more often than the estimate allows |
| **A round is 500 games** (100 against a past self), with twice the KL, and a match every 16th round | the same steps for the same games, with a tenth less time, since three programs start half as often | nothing: it changes the time only |

**How long.** Until the evening of December 30, about 200 rounds, whose last network then teaches the larger one
(departure 26 of `large_network_prereg_20261204.md`). If it still rises then, it goes on after the change-over
where the card allows.

**What decides.**

1. **The question:** the last network plays 3,200 games against the reference, by sampling: the 800 seeds of all
   the matches and 2,400 new ones (from 990,000). At **+212 or more** the small network was held by noise and not by its
   size. Under it nothing is shown.
2. **The line itself:** after round 64, 1,600 games against its start, both sampling, seeds from 980,000,
   standard error about 8.5. The arithmetic promises 14 to 24 by then. **Under 0 the line stops and the cause is
   looked for;** from 0 to +9, 1,600 games more, seeds from 985,000, and it stops under +6 for the 3,200 together.
3. **The products:** after round 64 each round's step with one product and with two is read by the gradients of the
   rounds up to 16 before and after it. The second stays if it gains more for the same KL, by two standard errors at
   least. If not, it goes.
4. **It ends early** by the loop's own rule (two matches in a row more than three standard errors under the
   first) or if a tool's barrier fires.

**My forecast.** By the balance of `../training/metrics/speed_survey_20261228/algorithm.md` with the price of noise as
read, the gain over the start after n games is 40 · ln(1 + n / n0). One product gives n0 as 36,000 games if games show
all that the gradients promise and 73,000 if they show two thirds; two products take a third off, and a start that has
used up the past evidence adds two thirds. So +14 to +24 after 64 rounds and +33 to +51 after 200, a level of
**+225 to +265 at the end**. The wrong part of the lesson would hold it at about +284 by its measure: when matches near
+260, λ rises or the training-only estimator comes in (`../training/metrics/critic_20261228/`), as a numbered departure.

**Changes on the way** are numbered departures, written before they take effect.

**What is read besides:** each round's KL, stretch and rate, the share of the games ended and what the ones
played on say of the call, and the products of successive rounds' gradients. And how much of a gain is only a
sharper law: the policy's entropy, and 800 games of the last network at the reference's decode, where the likeliest
move is played and a sharper law gains nothing (round 1,040's network: +231.1 ± 15.1 there, +209.6 ± 14.6 by sampling).

## Departures

1. **The training-only estimator comes in after round 8 and not near +260** (written on 2026-12-29 at 09:00, at round 6, for the
   end of round 16; moved forward to round 8's at 09:15, before it took effect).
   - **What.** After round 8 the critic (`../training/metrics/critic_20261228/`) learns on, from the one taught on blended
     targets: the 25,268 games played by its rules that it has not seen (this line's 8 rounds, the running test's but the 204
     games its error is read on, the natural line's, and those of rounds 609 to 1040 against past selves), each once, two turns a
     game, on the plain result: 789 steps, rate 1e-4 falling to a twentieth, half an hour of the card. From round 9 on it reads
     each round's games before the learning pass, and then learns from them itself, 16 steps. The lesson becomes λ 0.90 over the mean of its
     estimates and both sides'.
   - **Why now.** I had put it off because a lower λ makes up more: 28% of the lesson's square at 0.90 against 18% now. That tells at the
     end of a line. At its start the noise tells: a round's step gains as the square of the pace, and the pace at λ 0.90 with the critic is
     1.54 ± 0.14 times today's. So a round should gain up to 2.4 times as much, for about a quarter more time.
     By the model of `algorithm.md`, 5.2, the critic as it stands gains 5 to 7 Elo within the first day, one half as wrong 11 to 12.
   - **Why at round 8.** The steps so far have a slope of 16.5 ± 5.5 Elo a root nat by the gradients of the rounds before them. At a KL
     of 0.002, with noise at 253 Elo a nat, that is 0.2 Elo a round, and half as much again of a slope is 0.5: eight rounds more of the
     old lesson would cost more than they tell.
   - **It stays in if** its teaching lowers its squared error on two turns of each of the 1,020 games of rounds 1031 to 1040, which it
     does not learn from, the same turns before and after. If not, the line goes on as it was.
   - **What takes it out again.** After round 24 the steps of rounds 9 to 24 are read by the gradients of the old lesson: this line's
     rounds 1 to 8, the natural line's and the running test's last eleven. So are the steps of rounds 1 to 8 and the natural line's, each
     by the others' gradients (13.7 ± 4.1 now). At the same KL the new steps should have half as much slope again, with an error of
     about 3 in 20. If they have less than the old ones, the old lesson comes back.
   - **λ rises again,** to 0.93 and then 0.95, once the products between the rounds' gradients have fallen to half of what they are at its start,
     or the matches near +260.
   - Rules 1 to 4 stay as they are.
   - **The condition was not met (09:42), so the critic stayed out** and round 9 was played with the old lesson. On the turns of
     rounds 1031 to 1040 the average of its weights, which is what reads a round's games, has a squared error of 0.4173 after the
     teaching and 0.4149 before it. It rose to 0.4255 within 200 steps and came down again as the rate fell.

2. **The critic is read on this line's own games, and comes in if it is better there** (written on 2026-12-29 at 10:01, in round 10,
   before any of them is read but four short ones on which the program was tried).
   - **Why departure 1's condition did not answer its question.** The critic was to come in because, as it stands, it knows more than
     the players do. Whether 789 more steps make it better still is another question, and the condition put the first behind the
     second. It also read the wrong games: those of the old loop's last ten rounds, whose like the 500 steps before had taught it on,
     while the new steps went over other networks' games. What counts is the games that this line plays.
   - **The reading** (`../training/metrics/small_main_20261229/critic_choice.py`, some minutes of the card between two rounds). A fifth of
     a round's games is played to its real end whatever the estimates say: 100 a round. On these the critic from before the teaching
     estimates every decision of all rounds so far, none of which it has seen, and the one from after it those of round 9 on.
   - **What decides.** The one with the lower squared error on the rounds from 9 on is taken. It comes in if on the games that it has
     not seen its squared error lies at least 0.03 under that of the mean of both sides' estimates: about half of its lead on the old
     loop's last ten rounds, 0.4493 against 0.5059. If not, it stays out until a better one is taught.
   - Everything else is as in departure 1, with the rounds counted from its coming in: λ 0.90 over the mean of its estimates and both
     sides', 16 steps on each round's games after it has read them, and after 16 such rounds the reading that takes it out again if
     its rounds' steps have less slope by the old lesson's gradients than the steps before them.
   - **It came in, from round 11 on** (10:08; 5.8 minutes of the card). On the 1,000 games of rounds 1 to 10 that were played to
     their end the critic from before the teaching has a squared error of 0.4482 and both sides' mean 0.5249: 0.0768 ± 0.0085 less,
     more than on the old loop's games. On the 200 of rounds 9 and 10 the one from after it lies 0.0005 ± 0.0060 under it: they are
     the same, and by the rule the later one is taken.

3. **A second step along what past rounds told, on top of round 17's** (written on 2026-12-29 at 10:12, in round 11).
   - **Why.** The step that this line began with went along one direction: the solution for the sum of all past evidence, made from
     24 products. By this line's own gradients the span of those products still holds a slope of 111 Elo a root nat, were it known
     (0.0515 ± 0.0101 in squares, from the products between rounds 1 to 5). So do the step tool's solutions for each part of
     the evidence, each ± 9: the old loop's, in four parts from round 16 on, +17, +6, +21 and +36, the running test's rounds 1 to 16
     and 22 to 32 +26 and +30, and the natural line's, which had no part in the first long step, +48. A round's own step has about 15.
   - **What** (`../training/metrics/small_main_20261229/span_step.py`, some 12 minutes of the card between round 17's pass and its step).
     The span is those 24 directions and the seven parts' solutions. This line's rounds 1 to 17, none of which had a part in making
     it, say the slope along each. The policy's Fisher matrix over the span comes from products over the same 16 games for all of
     them, so it is a covariance as it stands. The step is the best by both: the slopes shrunk by the share of their square that the
     rounds agree on, times 0.9 over 253 Elo a nat. Its KL is read on 24 other games, and its length set to the KL it was made for.
   - **Forecast:** a KL of about 0.03 and +8 to +10 Elo, against some 0.5 a round. Under +3 expected it is not taken.
   - **What tells whether it was right.** The best step leaves no slope along itself. The slope that rounds 18 to 33 read there, plus
     the price of its KL, is what it brought, to about 1.5 Elo. If that is under 0 there is no other step of this kind. Else the
     same span is weighed again after round 48 by the rounds after this step, which also takes back what was too much.

4. *(The draw is given up since: it made the memory's part of the gradient count thousands of times in rare games, `board_turn_prereg_20261229.md`, departure 1.)* **1,000 games a round, and the learning pass takes a weighted draw of their turns, from round 18 on** (written on 2026-12-29 at
   10:24, in round 12).
   - **Why.** Both buy more lesson for the time and leave its mean alone. A round of 500 games takes 594 s with the critic, some 110 s
     of them for starting, filling and draining the programs, which twice the games do not need twice. And a third of the turns hold
     little of the lesson: with seven tenths of the trunk's work the noise of round 11's gradient would be 1.06 times what it is
     (`tools/turn_draw.py`, `../training/metrics/turn_draw_20261228/README.md`; six tenths 1.14, a half 1.28). A turn is drawn with a
     chance in proportion to the size of its lesson over the root of its cost, one tenth at the least, and counts one over its chance.
     The memory's gradient stops in each draw at a turn that was left out, and the turns drawn count for that too, so over the draws its
     mean is still the whole game's (the whole-game lesson of 2026-11-17).
   - **What changes with it.** 200 of the 1,000 games are against a past self, as before a fifth. The step's KL is 0.004 a round, for
     twice the evidence, and falls as one over the round from the 48th on (the same number of games as the 80th before). The critic
     learns 32 steps a round. Matches stay at every 16th round, now 16,000 games apart. Rounds in the rules count as 500 games: rule 2
     and 3's "after round 64" is after round 40.
   - **Forecast:** 1,000 games in about 970 s instead of 1,190, at 1.06 times the noise: 15% more lesson by the hour.
   - **The check on the card** (`../training/metrics/small_main_20261229/draw_check.py`, in the stop of departure 3). The new code takes the
     pass over round 17's games once more with a draw. In the step tool's metric the two gradients may lie apart by a third to three times
     (and 0.02) of what the draw's own noise says, with less than a tenth of the whole one along it. If they do not, both changes stay out.
     **Changed at 11:36, in round 17, before it ran:** the two may lie apart by 0.005 to 0.2 of the whole gradient's square. What the draw's
     record says of its own noise counts the weights alone, and one turn whose move was all but forced can treble it and tell nothing:
     by the logs of rounds 11 to 15 the first rule would have refused a sound draw 4 times in 100. A review of the new code found
     that, and no error in the lesson.
   - **What takes it out again:** 1,000 games in more than 1,100 s on the average of rounds 19 to 24.

5. **What the noise of the steps costs is measured again, and sets how long they are from round 18 on** (written on 2026-12-29 at 10:30,
   in round 12, before the matches).
   - **Why.** A step's best length goes as one over the square of what a nat of its noise costs. Two matches said 253 ± 89 Elo
     (`../training/metrics/natural_step_20261229/README.md`), for noise through the step tool's metric alone. The gradients around
     the rounds' own steps say much less: the 8 steps of the natural line and the first 11 of this one have a slope of 12.7 ± 3.3 Elo a
     root nat by the gradients taken before them and 10.8 ± 3.4 by those taken after, where 253 would have taken 23 off. As a price that
     is 26 ± 59, against 288 ± 48 along the long step that the line began with. At 253 the steps of the old lesson were too long to
     gain anything, and at 80 they are three to five times too short.
   - **What.** `../training/metrics/small_main_20261229/noise_of_steps.py`: the steps of rounds 1 to 12 with signs that let what they share
     cancel, scaled to a KL of 0.2, the noise that 100 rounds add up; round 12's network plus and minus it, 800 games each against
     round 12's network, both sampling, seeds from 920,000 and 925,000. A quarter of an hour of the card.
   - **Forecast:** at 253 Elo a nat the two lose 50 Elo on average, at 80 they lose 16; the two together err by about 8.
   - **What it decides.** The price is this reading and the earlier one together, each by its error. The step's KL from round 18 on is
     (0.9 a / 2 price)², with a the slope of a round's own step by the other rounds' gradients as they stand at round 17 (for the lesson
     with the critic the old steps' slope times 1.54, together with what its own steps then show), and 1.9 times that for 1,000 games
     with the draw. It stays between 0.001 and 0.01 for 500 games. This takes the place of departure 4's 0.004.
   - **Result** (10:33 to 10:49). Round 12's network plus the noise won 384 of 800 games against round 12's own, -13.9 ± 12.3 Elo, and minus
     it 371, -25.2 ± 12.3; with the luck of the dice taken out -11.5 ± 11.0 and -22.7 ± 11.2, together **-17.1 ± 7.9**.
   - **The noise was shorter than asked:** a KL of 0.116 and not 0.2, on 24 games of round 13, read at its full length and from a fifth of it
     alike. By the step tool's metric the twelve steps are independent of each other (their products average 0.0015 of their squares),
     so it is their lengths that were read too long. The loop reads a step on games of the round that made it, and a step leans
     towards what its own games happened to show. Round 12's step has a KL of 0.0018 on six game-sides of the round after, 0.0015 on six
     that a past self played, and 0.0042 on six of its own; six are few, but it is the same way round.
   - **So a nat of noise costs 182 ± 52 Elo,** counted on games that the step has not seen: 147 ± 68 by these two matches and 233 ± 82 by
     the earlier two, whose networks read 0.099 so.
   - **The step's KL from round 18 on: 0.0114 for 1,000 games** on games that it has not seen (departure 6), 0.0060 for 500. At
     round 15 the steps of the old lesson have a slope of 15.3 ± 2.1 Elo a root nat as the loop counted, by the gradients of all other
     rounds, and the first four of the lesson with the critic 24.4 ± 4.5; the rule makes that 23.9, and 31.4 on fresh games. Until now a
     round's step had about 0.0012 so. Expected of a round of 1,000 games: +2 Elo, where two of 500 now give 1.5.

6. **The step is solved, and its length read, on game-sides that its gradient has nothing from, from round 18 on** (written on 2026-12-29 at
   11:17, in round 15).
   - **Why.** The products with the Fisher matrix and the reading of the KL took games of the round itself. There a step looks longer than
     it is (1.7 times, above), by how much depends on the size of the round, and a product says again what the few games it is taken
     over had said in the gradient, some 60 times as loud as among all the round's.
   - **What.** The 200 games against a past self have a side that the lesson leaves out: positions of the same kind, met by a slightly
     older network. The two products and the reading take 16 of those each (`tools/pg_game_pass.py`). It costs nothing.
   - **Read at the stop of round 17** (`../training/metrics/small_main_20261229/products_where.py`, two minutes): the step for round 17's gradient, with
     products over its own games and over the past selves' sides; how much of the gradient each takes for its length, on 64
     game-sides of round 16, which neither has seen. Forecast: the second 3 to 10% more. If it takes less by more than 2%,
     the cause is looked for.

7. **The steps of rounds 1 to 17 are lengthened to what the price asks, in the same stop** (written on 2026-12-29 at 11:19, in round 16).
   - **Why.** By departure 5's rule a round's step should have had a KL of 0.0043 with the old lesson and 0.0104 with the critic's, as the
     loop read them, and all had 0.002. A step taken too short is not lost: by the gradients of the rounds after it, it still has the
     slope that it had by those before (15.9 ± 2.7 against 14.4 ± 3.3 Elo a root nat for the old lesson's).
   - **What** (`../training/metrics/small_main_20261229/lengthen.py`). To round 17's step are added 0.46 of each step of rounds 1 to 10 and
     1.28 of each of rounds 11 to 17. The line then stands where it would have stood with the right length from the start. No games, no
     time of the card.
   - **Forecast:** +2.7 Elo, for a KL of 0.016 on fresh games.
   - The KL of the whole step of round 17, with this and departure 3's in it, is read on round 16's games. Nothing hangs on it but
     that it adds up.

8. **Departures 3 and 7 are weighed together, as one step** (written on 2026-12-29 at 12:15, the line standing before round 17's step).
   - **Why.** It did not add up. The whole step has a KL of 0.148 on round 16's games, where its parts, had they nothing in common,
     would have had 0.095 (0.076, 0.016 and 0.002). They go the same way for a good part: both follow the gradients of rounds 1 to 17,
     each as if the other were not there, so the same evidence was counted twice. The step was not taken: the program that runs the
     card's jobs had ended on a file name that was there already, and the older run had the card for six minutes.
   - **What** (`../training/metrics/small_main_20261229/span_step.py`, `--own`; `lengthen.py` goes). The sum of the steps of rounds 1 to 10 and
     that of rounds 11 to 17 are two more directions of departure 3's span. A round whose own step is in such a sum reads the others'
     steps alone, for as many rounds. The shrinking, the price (182 Elo a nat, as departure 3's step already had it) and the KL are
     then settled once for all of it, on round 17's own gradient put back as its pass left it.
   - **Forecast:** a KL of 0.09 to 0.10 and +16 to +18 Elo, where departure 3's directions alone gave 0.076 and +14.0.
   - What tells whether it was right is what departure 3 says.

9. **λ rises to 0.93 after round 21, if the critic's lesson holds** (written on 2026-12-29 at 12:51, in round 20). Departure 1 had λ wait
   until the signal has fallen by half, or the matches near +260.
   - **Why sooner.** What λ 0.90 gets wrong is the estimate's error, which pushes the same way round after round, while the noise of the
     rounds averages out. A model of the line (`training/metrics/small_main_20261229/README.md`, "λ over the days") finds λ 0.93 from now
     on as good as 0.90 after a day and a half and 2 to 4 Elo better after three days to two weeks. If the wrong part is twice as large as it was read
     (27 ± 16% of the lesson's square), the difference is 4 to 14 Elo. Those are the model's figures, not games'.
   - **What.** At the stop after round 21, which the reading of new parts needs anyway, the steps with the critic's lesson are read as
     departure 2 says. If they have at least the old lesson's slope, rounds from 22 on go at λ 0.93. Its noise is 1.40 times λ 0.90's in
     squares and it keeps as much, so a step's best KL falls by 1.40: 0.0081 a round of 1,000 games for 0.0114.
   - **What undoes it:** nothing but the line's own rules; the products between the rounds' gradients are read on as before. λ goes on to
     0.95 at round 48, or before if the products have halved or the matches near +260.

10. **Four products a round instead of two, from round 22 on** (written on 2026-12-29 at 12:58, in round 20).
   - **Why.** At the stop at round 17 the solution of round 17's gradient with four products over past selves' sides had a slope 18% larger in squares
     than with two, for the same KL on other games, and that is what a step's gain goes with. Two more products take about 17 s of a round's 970: a
     product over 8 games' worth of sides takes 9. Along evidence of many rounds more products bring more still
     (`training/metrics/natural_step_20261229/README.md`: 137, 174 and 193 Elo a root nat with two, three and six), and what a line's steps add up to is
     such evidence.
   - **What.** `--natural-products 4`. The best KL goes with the slope's square: 0.0095 for departure 9's 0.0081.
   - **What takes it out again:** rule 3, read after round 40 for one, two and four products: more than two stay if four are not worse than two by the
     slopes that other rounds' gradients read.

11. **Is what the critic's rounds agree on true? Games say it** (written on 2026-12-29 at 13:31, the line standing after round 21's pass, before
   any of these games).
   - **The reading of departure 2, with rounds 11 to 21.** By the old lesson's gradients the critic's steps have a slope of +14.4 ± 3.2 Elo a root
     nat and its own steps +16.6 ± 2.5. Half as much again was expected, and by the rule less than the old ones means that the old
     lesson comes back. I do not follow the rule yet, for a reason that does not depend on the outcome: four of the eleven steps were taken
     after the second long step, which had spent part of what the older gradients still read. The seven before it have +16.3 ± 4.0.
   - **What is worse than that figure.** By each other the critic's steps have +36.4 ± 2.7. Two of its rounds share 211 ± 30 thousand Elo² a
     nat of signal, one of its and one of the old lesson's 78 ± 17, two of the old one's 98 ± 24. The stored games had promised 124 : 101 : 100.
     Either the critic's lesson finds what the old one misses, or more than half of what its rounds share is the critic's own error, which adds up
     over the rounds like a gain. Within the span of the second long step the two agree: a step made from either's rounds has 103 ± 14 and 111 ± 12 by
     the other's. So that step stands, and what is in doubt lies outside it.
   - **The steps are too long either way.** A KL of 0.0114 a round was reckoned from the slope by all gradients at round 16. By the critic's own
     rounds after the long step 0.006 would be right, by the old lesson's 0.001.
   - **What** (`../training/metrics/small_main_20261229/along_rounds.py`). The direction is the sum of the gradients of rounds 11 to 21, each by its noise,
     solved as their steps were. Round 20's network moved forward along it by a KL of 0.1 plays the same one moved back by as much: 1,600 games, both
     sampling, seeds from 930,000, read with the luck of the dice and the seeds taken out. The price of a step's KL falls out of the difference D, which is
     twice the slope times the root of the KL.
   - **What they say beforehand,** at 0.9 of first order: the critic's rounds after the long step +53 ± 7 (a slope of 94 ± 12), the old lesson's
     +20 to +28 (43 ± 10). **My forecast: +32 ± 9.**
   - **What decides** (`lesson_by_match.py` in that folder). q is the slope that games show over 0.9 times the 94. Of what the critic's rounds share, 1/(0.9 q) - 1 of the
     kept part's square is then wrong, and the true signal follows too. The model of departure 9 with these two in the place of its own guesses gives every lesson's Elo after three
     days, and the one with the most is taken, in the critic's form or the old one's: at D under +33 λ 0.95 with the critic, under +43 λ 0.93, above
     it λ 0.90, where 0.93 is as good within 1 Elo. The KL of a round's step is what the model takes for it: 0.0011 at +32, 0.0028 at +44, 0.005 at +50.
   - **The step itself:** if D is at least +19, the network goes along the direction by its best KL, the square of the slope shown over twice the price of 182, 0.1 at the most,
     together with round 21's step at its new length: 3 Elo at +32, 9 at +50.
   - At +5 or less the line stops, and the cause is looked for.
   - **Two corrections, written at 13:47, with the games running and none of them read.** (1) The card reads the KL of the two networks at 0.146 and
     0.132, not 0.1. The slope is D over 0.745, the sum of their roots, and what they say beforehand becomes +63 ± 8 for the critic's rounds, +29 ± 7 for the
     old lesson's and +38 ± 10 for me. (2) The model gave a round without the critic the time of one with it. It is a quarter shorter, 730 s against 970. With that the
     best lesson without the critic lies within 3 Elo of the best one with it after three days, at every D up to +55. **So the critic stays only if
     the model puts its best lesson more than 3 Elo ahead after three days.** Otherwise departure 2's rule stands: both sides' estimates come back, at the λ that the model
     likes best for them, and a round has one part less.

12. **The line stands, and why the lesson was wrong is read** (written on 2026-12-29 at 14:11; the match of departure 11 is under "Results").
   - **Did the 20 rounds gain anything?** The match of rule 2 is played now: round 20's network against the line's start, both sampling, 1,600 games, seeds from
     935,000 (those from 980,000 stay for later). It started at 14:06 and has not been read. My forecast: 0 ± 12. The two matches against the reference say -18 ± 18 after 16 rounds.
   - **Where does the lesson go wrong?** Along a direction the lesson's slope is the mean over game-sides of the sum of w_t l_t, where l_t is how much the log-probability of the move made grows
     along it, and w_t adds up the changes of the estimate after the move, each times 0.90 for every decision in between. With 1 in the place of 0.90 the slope has no error of the estimates in it, only noise.
     So the stored games of rounds 18 to 21 are read once with each round's own network moved forward and once with it moved back, along what the other rounds share, and the slope falls apart
     by how much later a change came, by the estimate that is used, by the kind of the move, and by whether the game was ended or played out
     (`../training/metrics/small_main_20261229/along_decisions.py`). The match says what it has to come to: -22 ± 11 Elo a root nat, where the lesson claims +94 ± 12.
   - **What decides.** The next line takes a lesson that these games do not contradict: the smallest λ whose slope lies within two standard errors of the whole result's; full games if those that were
     ended carry the error; no critic if the critic's changes carry it.

13. **The line goes on, with both sides at one end of the board, in a folder of its own** (written on 2026-12-29 at 14:34, before the reading of departure 12). The 20 rounds
   did gain: +42 Elo in direct games (under "Results"), so rule 2 is met and nothing speaks for standing still. The match of departure 11 says that the *sum* of the rounds is not to be taken again on top of their steps, not that a round's own step loses.
   What follows is registered in `board_turn_prereg_20261229.md`; this line ends with round 21's step.

## Results

**The start** (December 29, 07:54). Against the reference by sampling: 632 of 800, **+229.8 ± 15.1**, and +229.0 ± 12.9 with the
luck of the dice and the seeds taken out. The networks of the running test's rounds 8 to 32 read +194.2 ± 5.7 so, and the
long step played 30.9 ± 8.7 above round 40's. The small network has not stood this high before.

**Round 1** (08:02 to 08:11), the first with decided games on the card: 350 of 500 games ended early, and all 89 decided games that
were played on went as called. The step has a KL of 0.00204 on games that gave it nothing, for 0.002 asked, and the second product
adds 23% to what the first promises. Play 148 s, pass 396 s of which the products and their reading 29, step 6 s.

**The match after round 16** (11:28 to 11:36). Against the reference by sampling: 616 of 800, **+209.6 ± 14.6**, and +211.1 ± 12.1
with the luck of the dice and the seeds taken out. That is 18 ± 18 under the start, for 16 steps from which some +8 were expected:
the match tells neither from the other, and no rule asks for anything.

**The stop at round 17** (11:46 to 12:17).
- *The draw* (departure 4) is right. The learning pass over round 17's games took 224 s with it and 316 s without. The two gradients lie apart
  by 0.110 of the whole one's square, by the draw's own record 0.132, and by -0.0025 along it. I had forecast 0.06: the draw adds 11% to a
  round's noise, not 6%. So 1,000 games and the draw came in with round 18.
- *Products over past selves' sides* (departure 6): by 64 game-sides of round 16 the solution then takes 3.4% more of the gradient for its
  length with two products and 6.5% more with four: at the low end of what was forecast. Four products take 18% more than two.
- *The second long step* (departures 3, 7 and 8). Departure 3's directions alone gave a KL of 0.076 and +14.0 Elo expected. With the sums of the
  rounds' own steps among them: 27 directions that hold a slope of 133 Elo a root nat, of whose square the 17 rounds tell 0.89; a step made
  without a round has a slope of 123 ± 8 by that round. The step taken adds 0.30 of the steps of rounds 1 to 10 and 1.05 of those of rounds
  11 to 17. Its KL is 0.095 on games of its own, and with round 17's own step in it 0.094 on round 16's. **+17.3 Elo expected**, by first
  order and the price of noise alone; no game has shown it.

**The match of departure 11** (13:42 to 13:54). Forward 765 of 1,600: -15.2 ± 8.7 Elo, and **-16.5 ± 7.9** with the luck of the dice and the seeds taken out. The critic's
rounds had said +63 ± 8, the old lesson's +29 ± 7, I +38 ± 10. The slope that games show is -22 ± 11 Elo a root nat. By the rule the line stops here: round 21's step is not taken,
and round 20's network is its last.
- *The sign is right.* The forward network lies along round 21's own gradient (+369 Elo at first order, the other one -369), and `along_rounds.py make` run again writes the same files.
- *What the forward network does.* It does a tenth less in a turn: 7.72 moves against 8.58, 2.89 attacks against 3.05, 1.28 recruits against 1.36, each many standard errors apart.
- *No lesson praises ending the turn as such.* Over 3,000 games of rounds 11 to 21 a higher weight of the turn's end is worth -0.7 ± 1.0 Elo by the critic's lesson at 0.90 (a root nat
  is 17.5 such units), and +6.9 ± 3.9 by the whole result. So the smaller turns come with the direction and are not what the lesson was after.

**Round 20's network against the line's start** (14:06 to 14:17). 901 of 1,600, both sampling: +44.1 ± 8.8 Elo, and **+42.1 ± 7.8** with the luck of the dice and the seeds taken out. I had
expected 0 ± 12, from the two matches against the reference (-18 ± 18 after 16 rounds) and from the match of departure 11. What the steps had promised by first order and the price of a nat:
the second long step +17, rounds 1 to 16 some +8, rounds 18 to 20 some +5, by the critic's rounds' own reading. So the steps gain at least what they claim.
- *What that says about departure 11.* The line had gone 0.31 root nats along that direction, by its steps and the second long one, before the match was played there. At 364 Elo a root nat for every root nat
  gone, a slope of 90 at the start is one of -22 at the end: just what the match shows. The lesson's rounds read +94 along it after all those steps as before them. So the lesson finds
  the direction and does not see that it has been walked. This is a reckoning, not yet shown; the reading by decision comes next.
- *A match thrown away.* Round 20's network against the reference (14:26 to 14:31, 792 of 800) was set up wrongly by me: the reference sampled too, which it is not made for. It is played again at the reference's own decode.

**The reading of departure 12** (14:31 to 14:48; rounds 18 to 21, 3,200 games, each round along what the *other* rounds of 11 to 21 share). **The critic's lesson strays, and by lag it shows how: a move raises the critic's estimate at once, and the next
twenty to forty decisions take it back.** Elo a root nat along that direction, where games say -22 ± 11:

| estimates | λ 0.80 | 0.90 | 0.95 | 0.97 | 0.99 | the whole result |
|---|---|---|---|---|---|---|
| both sides' | 47 ± 9 | 24 ± 12 | 4 ± 17 | -8 ± 22 | -14 ± 37 | 12 ± 69 |
| the critic's | 195 ± 10 | 141 ± 14 | 90 ± 18 | 59 ± 23 | 22 ± 37 | 24 ± 66 |
| their mean (the line's) | 121 ± 9 | **83 ± 12** | 47 ± 16 | 25 ± 21 | 4 ± 36 | 18 ± 66 |

| the estimate's change, so many own decisions after the move | 0 | 1-3 | 4-9 | 10-19 | 20-39 | 40-79 | 80 on |
|---|---|---|---|---|---|---|---|
| both sides' | 104 ± 6 | -72 ± 10 | -38 ± 14 | 22 ± 17 | -56 ± 23 | 23 ± 31 | 30 ± 49 |
| the critic's | 296 ± 7 | -109 ± 12 | -104 ± 16 | -20 ± 19 | -77 ± 26 | 9 ± 34 | 29 ± 47 |

- *It is the moves of units* (70 ± 9 of the 83), in every part of the game, and in games ended as decided (73 ± 13) as in those played out (98 ± 28): ending games does not carry the error.
- *By the rule:* no critic; both sides' estimates at λ 0.95, the smallest that games do not contradict (0.90 is 2.8 standard errors off); decided games stay ended.
- *Why the rounds agreed.* The policy goes where the critic is wrong, each round's critic is nearly the last one's, and so every round finds the same errors. A lower squared error (0.448 against 0.525) did not mean a better lesson: what counts is that the errors
  do not go with what the policy can change. That is what this reading measures, and what the stored games' reading of the critic (on rounds before any step along its lesson) could not see.
- *The critic also buys less than was thought.* At 0.95 the slope's noise is ± 16 with it and ± 17 without it, for a third more time a round.

**Round 20's network against other players** (14:48 to 15:41; 800 games a match, the levels with the luck of the dice and of the maps taken out). **The 20 rounds' gain holds within the network's family and not against the reference.**

| against | the line's start | round 20's network | on the same seeds |
|---|---|---|---|
| the start itself, both sampling (1,600 games) | 0 | +42.1 ± 7.8 | |
| round 1040's network, both sampling | -2.0 ± 11.2 | +51.9 ± 11.2 | +8.1 ± 2.3 points of the games |
| the same at the reference's decode | -3.3 ± 11.3 | +27.1 ± 11.4 | +4.6 ± 2.2 |
| the reference at its own decode | +229.0 ± 12.9 | +198.4 ± 12.1 | **-3.6 ± 1.8** (after round 16 -2.0 ± 1.8) |

- Against the reference 42 Elo would be worth some 4 points more, not 3.6 less. A sharp opponent is not the reason, since round 1040's network at the same decode loses more too. It is the reference's own way to play, which it has from human games.
- **The old loop's gains did carry over.** Its scores against its own past selves say nearly what the matches against the reference say of the same rounds: rounds 101 to 300 against 33 to 100 +37 ± 9 Elo in direct games and +37 by the reference, 301 to 600 against 101 to 300
  +44 ± 6 and +35, 801 to 1040 against 101 to 300 +84 ± 10 and +70 (`training/metrics/small_main_20261229/other_players.py past`, 27,040 games).
- *The probable cause, not shown:* the opponents. That loop drew its past selves from all of its snapshots, back to the first network. Each of the turn form's three lines began in a new folder with an empty pool, which I overlooked: the fifth of their games that was meant for a past self went against
  the line's own start or a late copy of it, and nothing in 60 rounds showed the network another way to play.
- *What else it may be:* the noise of the steps costs against everyone (0.16 nats, some 29 Elo) where their gain need not count against everyone; the critic's false lesson of rounds 11 to 21. The games ended as decided are not enough: of those played out the side that was ahead lost 1.9 ± 0.5% in rounds 1 to 10
  and 2.7 ± 0.4% in rounds 11 to 21.
- *What follows:* the line that goes on has the whole past as opponents, in half of its games, and is judged against the reference (`docs/board_turn_prereg_20261229.md`, "Changed before the first round").

**The quick win** (read 16:10 to 16:18, `training/metrics/small_main_20261229/where_won.py`). **Round 20's network goes for the quick kill. That beats its equals, and against the reference it gives away long games that the start would have won.**

| of all games, % | reference: round 0 | 16 | 20 | 21 (1,600 games) | round 1040's: round 0 | 20 |
|---|---|---|---|---|---|---|
| won by turn 12 | 25.6 ± 1.5 | 26.6 ± 1.6 | **33.8 ± 1.7** | 32.6 ± 1.2 | 9.5 ± 1.0 | 15.6 ± 1.3 |
| won later | 53.3 ± 1.8 | 50.4 ± 1.8 | 41.6 ± 1.7 | 43.4 ± 1.2 | 39.6 ± 1.7 | 41.6 ± 1.7 |
| lost by turn 18 | 8.5 ± 1.0 | 9.3 ± 1.0 | 9.0 ± 1.0 | 9.0 ± 0.7 | 24.4 ± 1.5 | 22.8 ± 1.5 |
| lost later | 12.5 ± 1.2 | 13.8 ± 1.2 | 15.6 ± 1.3 | 15.1 ± 0.9 | 26.5 ± 1.6 | 20.0 ± 1.4 |

- Until turn 9 the networks stand alike against the reference, in material, units, gold and villages. What differs comes after: eight points more of the games are won by turn 12 and twelve fewer later, and where the attack does not end the game it goes worse, with the lead gone at turn 16 (a log ratio of the material of
  -0.01, the start's +0.13).
- *How I read it, not shown:* among equals a gamble at even odds costs nothing, so self-play cannot teach a favourite to take the sure win. Opponents of other strengths can, and the oldest of the whole past lose 60 to 80% of their games against such a network.
- *Where it came from:* between rounds 16 and 20, so with the second long step (round 17) and the critic's lesson, which overrates a move at once. In the same rounds the network came to move less: from turn 7 on 9.3 ± 0.1 moves a turn in even positions (rounds 19 to 21) after 9.9 ± 0.1 (14 to 16) and 10.2 ± 0.1
  (1 to 3), and 8.9 ± 0.2 after 10.6 and 10.5 ± 0.3 where its own estimate is over 0.9 (`moves_by_value.py`).
- The next line's matches against the reference are read in the same way: do the long games come back?
