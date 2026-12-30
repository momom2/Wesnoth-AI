# Where in a game the lesson is clearest, and whether it leans to a kind of action

2026-12-29. Read from 26,660 stored games of the turn form's four lines (`small_turns`, `small_natural`, `small_main`, `small_ends`), the
network against itself, at the lesson in use (λ 0.95 over both sides' estimates). `by_state.py`; `result/four_lines.txt`.

**The question.** A decision's lesson could count more in states where it is clear and less where it is mostly luck, as measurements
of unequal error are averaged. That would teach more per game and cost nothing, if the ratio of signal to noise differed.

**It does not.** Along the one direction whose signal is large enough to be split (a sharper law, 15 standard errors), the signal grows
with the turn, with the openness of the game and with the size of the weights just as its noise does: over five bins of what the
weights' square is foretold to be, from 0.005 to 0.073, signal over noise stays within 0.93 to 1.27 of the whole's. The best weights by
the turn, by the estimate or by what both foretell are worth no more games (0.99 to 1.01 times), by the law's entropy 1.04 times. So
every decision goes on counting alike.

**The lesson leans to no kind of action.** Ending the turn, attacking and recruiting are worth by the lesson what they are worth by the
results themselves, which have no lean: apart by +0.1 ± 1.3, -0.7 ± 1.8 and -2.3 ± 1.4 Elo a unit of the kind's logit. Of a sharper
law's worth the lesson keeps 68 ± 13%.

A nat of change is worth more where the weights are large (1.73 times the whole's in the top fifth, 0.18 in the lowest). If it also
costs more there in the same measure, the natural step as it is spends its length rightly (read below).

## What noise costs, by state (2026-12-30)

A step is mostly noise, and its length is counted alike at every decision. `noise_cost.py` asks what a nat of noise costs where it
falls, by the lesson's own credits (`result/noise_cost.txt`: 23,200 games of `small_fifth`, rounds 1 to 29). It sees a decision's own
effect alone, all later ones being played as before.

| | whole | turn 1 | 2 | 3 | 4-5 | 6-8 | 9-12 | 13-17 | 18 on |
|---|---|---|---|---|---|---|---|---|---|
| Elo a nat | 61 ± 6 | 100 ± 17 | 145 ± 15 | 104 ± 17 | 69 ± 14 | 67 ± 14 | 35 ± 15 | 27 ± 17 | 26 ± 19 |
| share of the KL | 1 | 0.04 | 0.06 | 0.08 | 0.18 | 0.22 | 0.20 | 0.13 | 0.09 |

- **By the win estimate the cost goes with the weights' square,** as was thought: 76 ± 10 near an even game, 9 ± 7 past an estimate of 0.8.
  **By the turn it falls:** the first three turns cost the most, though their weights are the smallest.
- **The first reading said more than there is.** On rounds 1 to 16 alone the turns from the ninth on read 15 ± 13. Rounds 17 to 29, read
  after them, say 48 ± 14, and turn 2 there costs 95 ± 22 where it had read 184 ± 19.
- **Games say 182 ± 52** for the noise of real steps (`docs/small_main_prereg_20261229.md`). Kept at 68% as above, a decision's own
  effect makes about 89 of it. The rest, if it is real (1.8 standard errors), would be what a leaning costs that goes on from one decision to
  the next, which no reading of single decisions sees.
- **Nothing changes in the step.** The first three turns' KL counted twice and that from the ninth on by half would make a round worth 0.90
  to 1.26 times as many games by these figures, whatever is assumed of that rest and of where the lesson's signal lies; the best weights of
  all, were everything known, 1.04 to 1.27. That takes the turns for separate parts of the network; its weights serve every turn, so there is
  less to win. A test on the card (the line's 32 gradients solved again, and two matches with either way's noise, some 50 minutes) would
  read it to ± 0.13. It was written and not run.
