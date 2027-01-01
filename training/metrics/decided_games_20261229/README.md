# Ending self-play games once they are decided (2026-12-29)

**A third of a self-play game is played after both players' win estimates
agree on who has won, and it carries 4% of the lesson.** A round's time goes
with its decisions, in the play and in the pass. So a game that ends there
brings about 1.5 times the progress a decision, and 1.4 times when one game in
five is played out all the same.

Read on stored games only. A test in games decides
(`tools/decided_games.py`, `--stop-decided`, off by default).

## How much comes after the verdict

The verdict falls with the first decision at which the mean of both sides'
latest estimates passes the threshold (`share.py`). On the self-play test's
rounds 1 to 24, 4,896 games of the network against itself, 523 decisions each:

| threshold | games that pass it | decisions after it | verdict wrong | the claim, at most |
|---|---|---|---|---|
| 0.8 | 94% | 46% | 6.1 ± 0.4% | 10% |
| 0.85 | 92% | 40% | 4.0 ± 0.3% | 7.5% |
| **0.9** | **88%** | **33%** | **2.3 ± 0.2%** | **5%** |
| 0.95 | 84% | 26% | 1.3 ± 0.2% | 2.5% |
| 0.98 | 78% | 18% | 0.6 ± 0.1% | 1% |

- The 1,248 games against past selves read the same (33.5% after 0.9, wrong in
  2.2 ± 0.5%), and so did the old loop's 4,080 games of rounds 1001 to 1040
  (33%, 2.1%).
- The estimates are less sure than they are right: past 0.9 they claim up to
  5% of errors and make 2.3%.
- The longest games shorten too, which sets when a round's play ends: the 99th
  percentile of a game's length goes from 1,325 decisions to 1,003 at 0.9.

## What the lesson loses

`lesson.py` reads the lesson of the old loop's rounds 1001 to 1040 along 30
readable directions of the policy
(`../speed_survey_20261228/algorithm.md`, 3.7), against the lesson of the whole
games. The estimate at the stop stands for the result. "Pace squared" counts
like rounds: 1.5 is what 1.5 times the rounds would bring.

| threshold | decisions left | lesson kept | noise | pace squared a decision |
|---|---|---|---|---|
| 0.98 | 80% | 1.00 ± 0.00 | 0.98 | 1.27 ± 0.01 |
| 0.95 | 73% | 0.99 ± 0.01 | 0.96 | 1.39 ± 0.04 |
| **0.9** | **65%** | **0.96 ± 0.03** | **0.92** | **1.55 ± 0.08** |
| 0.85 | 59% | 0.90 ± 0.04 | 0.86 | 1.60 ± 0.13 |
| 0.8 | 53% | 0.83 ± 0.05 | 0.79 | 1.65 ± 0.21 |
| 0.7 | 43% | 0.71 ± 0.07 | 0.64 | 1.88 ± 0.37 |

- These are for the running test's lesson (both sides' estimates, λ 0.95).
  With the critic in it and λ 0.9 they are the same within 0.03 down to 0.85.
- Along the twelve directions of a sharper law alone, 0.93 is kept at 0.9 and
  the pace squared is 1.45 ± 0.09.
- 0.9 is where the gain has nearly come in and the loss is still small.

## The form chosen

- **The estimate stands for the result,** in the credit and as what the value
  head is taught (a chance of winning), as the value of the last state does for
  an episode cut short.
- **One game in five is played out,** a set's first ones. Where every game
  ended at the verdict, an estimate that is sure and wrong would teach itself.
  The games played out correct it, whatever their share; they teach how a won
  game is finished; and they show how often the verdict is wrong. The loop
  warns when that is more than the estimates claim.
- **No weights make up for the games cut.** Weighing the games played out five
  times over would keep the endgame's share of the lesson exactly, at the price
  of the noise that the change is there to remove.
- **No match ends this way,** and the collector refuses games that did.
- With a fifth played out, 72% of the decisions remain, and the pace squared a
  decision is 1.39 at 0.9.

Others end games too. ELF OpenGo resigns at a threshold set for 5% of wrong
verdicts and refers to AlphaGo Zero for it
([paper](https://arxiv.org/abs/1902.04522)). KataGo plays every game out, but
once one side's chances have been under 5% for five turns it searches less and
records such positions less often, down to one in ten
([paper](https://arxiv.org/abs/1902.10565)). Both were read through an
automatic summary of the papers.

## What this does not show

- That the endgame's play stays as good with a fifth of its games. The matches
  show it: they are played out.
- That 30 directions stand for the whole network.
- That the estimates stay honest over a hundred rounds of such games. The
  warning is there for that.

## Games without an end (January 1, 2027, 22:55)

A game that neither side can win goes on to the simulator's limit of 2,000
actions a side and counts as a draw. Along the line `small_judged` there are
more and more of them:

| round | games | over 2,000 decisions | at the limit | their decisions past 2,000, of all |
|---|---|---|---|---|
| 1 | 2,400 | 0.1% | none | 0.04% |
| 2 | 2,400 | 0.7% | not counted | 0.9% |
| 3 | 500 | 4.0% | 9 | 7.4% |
| 4 | 500 | 1.4% | 2 | 2.6% |

- **They hold up a small round.** The last games end long after the others: in
  round 3 half the games had ended after 88 s, 95% after 171 s, the last one
  after 227 s. By a simulation of games that share the server's rate (fitted to
  both rounds' ends) a limit of 2,000 commands shortens the play by 45 s and
  19 s, and the whole round by 9% and 4%.
- **The draw is not part of the game.** A side that would lose can learn to hold
  out until the limit, which pays 0 in place of -1 in training and nothing in
  the matches, where such games do not count. That the line does so is not
  shown; the count above is why it is looked at.

So with `--stop-after N` a training game ends once it has N commands, whatever
the estimates say, and their mean stands for its result, as for a decided game:
a cut by time is no end of the episode, and the value of the state it was cut at
takes the result's place ([Time limits in reinforcement
learning](https://arxiv.org/abs/1712.00378), from memory). A game set aside to
be played out ends there too. Matches are played as before.

`result/` holds what the two programs printed.
