# Learning from a weighted draw of the turns

Registered on 2026-12-28 before it runs (`docs/work_plan_20261228.md`, D). About ten
minutes of the card, at a stop of the run.

**The question.** Once a side's turn is read as one sequence, a round of the larger
network's own games should be about one part play and five parts learning. The pass
learns from every turn alike, though a decision whose weight is near zero teaches
next to nothing. It can take a turn with a chance p and count it 1 / p times
instead. On average that is the same lesson, at a part of the cost and with a
little more noise. How much more?

**The reading** (`read_turns.py`). The small network in the turn form, over the
self-play games of rounds 1033 to 1040, five games a round, both sides. Per turn and
per weight of the lesson (λ = 1, 0.99, 0.97 and 0.95, the last two over both sides'
estimates), the squared size of the turn's own gradient, in the optimizer's metric.
From these, for each share of the rows, how much a draw raises the noise of a
round's sum, in squares, by four rules for the chances: the same for all; in
proportion to the size of the turn's weights over the root of its rows; the same
with each weight counted less where the move was likely, since a likely move's
gradient is small; and the turn's own size, which no rule can know beforehand and
none can beat. No turn's chance is under 1 in 20. The memory's gradient is cut at a
turn that is not drawn: the reading says how large that part is.

**What decides.** A round's lesson for its time is 1 / (noise × (play + share ×
learning)), with play and learning as the larger network's readings give them
(`../large_turns_20261228`). The draw is used, for the weight of the lesson chosen by
`../lesson_weight_20261228`, while it is worth at least 1.3 times what learning from
every turn is, by a rule that uses only what the play logged. Else every turn stays.

**On whose games** (added the same day at 15:28, before the reading runs). A draw is
worth more the sharper the player is: a move that was nearly certain teaches nothing.
By the logs alone, taking sum w² (1 - π)² for a turn's squared gradient, with the
learning five times the play, λ = 0.95 over both estimates and no chance under 1 in 10:

| share of the rows | 0.6 | 0.5 | 0.4 | 0.3 |
|---|---|---|---|---|
| the small network's games (rounds 1033, 1036, 1039): noise | 1.05 | 1.12 | 1.29 | 1.63 |
| what the draw is worth | 1.43 | 1.53 | 1.55 | 1.47 |
| the larger network's at step 9,000: noise | 1.22 | 1.42 | 1.74 | 2.31 |
| what the draw is worth | 1.23 | 1.21 | 1.15 | 1.04 |

So the larger network would gain little from it at first, and more as it sharpens. The
reading on the card says how well the logs stand in for the gradients. The draw is
then decided on the larger network's own rounds, from their logs, and looked at again
at each of its matches.

## Results

(To be written as they come.)
