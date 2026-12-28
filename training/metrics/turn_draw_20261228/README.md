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
(`../large_turns_20261228`). The best share is built into the pass, for the weight of
the lesson chosen by `../lesson_weight_20261228`, if it is worth at least 1.3 times
what learning from every turn is, by a rule that uses only what the play logged. Else
every turn stays.

## Results

(To be written as they come.)
