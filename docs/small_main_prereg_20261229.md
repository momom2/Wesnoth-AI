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

None yet.

## Results

**The start** (December 29, 07:54). Against the reference by sampling: 632 of 800, **+229.8 ± 15.1**, and +229.0 ± 12.9 with the
luck of the dice and the seeds taken out. The networks of the running test's rounds 8 to 32 read +194.2 ± 5.7 so, and the
long step played 30.9 ± 8.7 above round 40's. The small network has not stood this high before.

**Round 1** (08:02 to 08:11), the first with decided games on the card: 350 of 500 games ended early, and all 89 decided games that
were played on went as called. The step has a KL of 0.00204 on games that gave it nothing, for 0.002 asked, and the second product
adds 23% to what the first promises. Play 148 s, pass 396 s of which the products and their reading 29, step 6 s.
