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
costs more there in the same measure, which is likely and was not measured, the natural step as it is spends its length rightly.
