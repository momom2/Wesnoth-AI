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

**The logs stand in well for the gradients** (2026-12-28, 18:46 to 18:54, from 451406e2;
`result/result.json`): 1,673 turns of 80 game-sides. How much a draw raises the noise of
the lesson at λ = 0.95 over both sides' estimates, in squares:

| share of the rows drawn | 0.7 | 0.5 | 0.4 | 0.3 | 0.2 |
|---|---|---|---|---|---|
| every turn alike | 1.45 | 2.04 | 2.56 | 3.41 | 5.12 |
| by the turn's weights | 1.02 | 1.15 | 1.34 | 1.72 | 2.58 |
| the same, a likely move counted less (the rule the code has) | 1.01 | 1.13 | 1.30 | 1.65 | 2.47 |
| by the gradient's own size, which no rule can know | 1.01 | 1.10 | 1.24 | 1.54 | 2.26 |

The logs alone had said 1.12, 1.29 and 1.63 at 0.5, 0.4 and 0.3. At λ = 0.97 the rule
reads the same within 0.02, at 0.99 1.13, 1.33 and 1.73. The turns of a game-side add up
as if independent (their sum's square is 0.99 of the sum of their squares), which the
reckoning takes for granted. The memory's part of the gradient, which a draw cuts at
every turn left out, is 1.0% of its square.

**Not used for now** (19:15). On the 200 games the small network played against itself in
the turn form in the rehearsal's second round, by the logs, the noise at 0.6, 0.5 and 0.4
is 1.05, 1.14 and 1.32. With a round's play and fixed time at 150 to 170 s and its pass at
280 to 290, the draw is worth 1.25 to 1.28 at best, at half the rows: under the 1.3 set
above. A faster play or a sharper network raises it, so the test of self-play
(`docs/turn_selfplay_prereg_20261228.md`) reads it again at its matches, on its own
rounds' logs and times. The code waits on the branch `exp/turn-draw`.

**Read again on that test's rounds 5 and 8** (21:19): the noise at 0.6, 0.5 and 0.4 of the rows is
1.05, 1.13 and 1.30. A round plays and waits for about 153 s and learns for 290, so the draw is worth
1.27, 1.29 and 1.23. It is not taken up in that test. Two things that are being built lower its
worth: faster kernels (1.23 with a pass a quarter shorter) and a critic that reads every decision
before the pass (about 97 s a round, which the draw does not shorten: 1.19). It is weighed again
with the settings of the next run.

**What it did to the memory's gradient** (2026-12-29, 19:10). The draw was taken up at a share of
0.7 in the small network's line (`docs/small_main_prereg_20261229.md`, departure 4) and given up
the same day. This reading had taken the memory's part as cut at every turn left out. The code
that was built multiplied it by the weights of the turns it passes instead, so as to keep its
mean. The mean is right, and the noise is not bounded: over a run of drawn turns the weights
multiply (`chain_weights.py`, `result/chains_small_ends.txt`). Without a draw each pair of a turn
that writes and a later one that learns counts once. Under it the mean square of what they count
was 22 to 450 in most rounds and 4,870 in round 11, where one pair counted 17,000 times. The
check of the drawn pass against the whole one, before it was taken up, was over a single round
and did not meet such a game. A draw that is to keep the memory's part must take whole
game-sides, or cut it as the reading did and say so.

**Reckoned once more, for whole games ended once decided** (2026-12-30, 09:19, `draw_worth.py`, `draw_worth.txt`: 2,400 games of the small network's line, rounds 30 to 32, whose round takes 395 s
besides 530 s of learning). A draw of the turns that cuts the memory's part would be worth at most 1.16, at 0.6 of the rows (noise 1.12, time 0.77); one of whole game-sides, which
keeps that part, less than nothing at any share (0.96 at 0.8). The turns that a draw used to leave out are the ones after a game is decided, and those are no longer played. Not taken up.
