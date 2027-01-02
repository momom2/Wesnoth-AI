# Many small steps up the gain that a judge promises (registered on January 1, 2027, at 21:18, before its first step)

## The question

The judge taught on all stored games tells well which walk or recruit is better. A player that followed it from move to move would gain 51 ± 5 to 73 ± 5 Elo, by stored games (`docs/small_judged_prereg_20270101.md`, "The judge after all stored games"). The
network that learns from it takes up much less: the first round's step, from 2,400 games, brought 15.6 ± 12.3. That step is one natural step: the gradient over all the round's games, turned by the inverse of the policy's curvature, which
holds the network for linear around where it stands. By my reckoning such a step reaches about a fifth of the advice, however many games it is made from (`training/metrics/advice_and_size_20261231/README.md`).

**Does the small network take up more of the advice from the same games, in the same time of the card, when it learns from them in many small steps?**

## What the steps climb

Over the decisions of the stored games, with π₀ the law of the network that played and π the learner's:

    maximize   β · Σᵢ (ρᵢ − 1)(qᵢ − mean q) / 8   −   KL(π₀ ‖ π)

The sum goes over a decision's nine like draws, the move played and the eight drawn beside it; ρᵢ = π/π₀ of a draw, qᵢ the judge's word on the board right after it. The sum is what the change is worth at that decision by the judge, with the chance of each
move in the change exact. β = share × 347.4 × decisions a side / cost turns the whole into the expected gain in Elo: a share of 0.56 of what the judge says comes true (on the second round's games at λ = 0.99), a nat of KL a decision costs 150 Elo (the
number that the line reckons with). So the steps end at their best length by themselves. That a move was drawn pushes it nowhere, and a decision without like draws only holds the law where it was.

This is the objective of trust-region policy optimization with a penalty for its bound (https://arxiv.org/abs/1502.05477, https://arxiv.org/abs/1707.06347), with the advantage summed over several actions of each state in place of the one played
(https://arxiv.org/abs/1709.00503). Several passes over a round's data were dropped in December, when the lesson was what came after each move: mostly noise, which a second pass learns by heart. The judge's word on a drawn move has no such noise.

## The test

1. **The teaching.** The network that played the line's second round learns from that round's 2,400 games, by the words of `whole` on the boards as they lie: one pass, four games a step, Adam at 1e-5 that falls to a twentieth by the end. 24 games are held out. Program:
   `training/metrics/many_steps_20270101/teach_tilted.py`, over `tools/pg_teach.py`. The round's own natural step is the control: made from the same games in about the same time of the card, with the words read from both ends and the second lesson (what
   came after each move) besides.
2. **The exam.** 800 games of the line's first round, from which neither the learner nor the second round's step nor the judge has learned. For each of the two networks: what its change is worth by the judge's words, J, and its KL over 64 game-sides; then the expected gain at the
   best length, G = (0.56 J)² / (4 · 150 · KL).
3. **The match.** If the learner's G is at least 1.25 times the control's: 1,600 games of the learner against the network with which the line goes on after its second round, both sampling.

## What decides

- **G at least 1.25 times the control's, and the match at 0 Elo or better:** the line's rounds learn in many small steps, by a departure of its own that says from how many games and at which point of the line.
- **G that high, but the match lost by more than its error (under −9):** the promise does not come true. The steps stay out until the cause is found.
- **Between:** 1,600 more games.
- **G under 1.25 times:** the natural step stays. If the learner's curve on the held-out games still rises steeply at the end, more games may be tried once: that is the one thing that many small steps do and a single one cannot.

*If the first rate is off,* which the held-out curve shows (a KL over 0.3, or a gain that has not begun to level off), one more run at a third or at three times the rate takes its place, and the better of the two on the held-out games goes to the exam.

**Expected:** 1.25 ± 0.35 times. In the regime where the network is as good as linear, both ways find the same thing; what the small steps can add is that the network's inner features move towards the lesson.

**Cost:** 26 minutes for the teaching, 8 for the exam, 11 for the match.

## The exam, read on January 1 from 22:22 to 22:36 (the match is still to be played)

**The teaching** took 546 of its 590 steps in 38 minutes (4.2 s a step, where I had reckoned with 2.6, so I ended it before its time limit did). On the 24 games held out it levelled off: by the judge's words +12.0 Elo after 50 steps, +29.6 after 300, +31.4 after 546, at a
KL of 0.044. So neither a second rate nor more games are tried.

**The exam's number cannot be read as it was registered.** Its 800 games were played by the network before the line's first round, and the change was taken over the chance that the network after that round gives a move. A move that this one has all but given up then counts a thousandfold: the natural step
came out at -9,035 ± 3,542 Elo. So the change of a move's chance is now taken over the chance at which the move was drawn, each ratio at most 5 (`moved_to.py` reads the chances, `moved_came.py` the worth, both in `training/metrics/many_steps_20270101/`).

What the two changes are worth, in Elo a side:

| | the round's natural step | many small steps |
|---|---|---|
| its KL, over 64 game-sides | 0.228 | 0.041 |
| like moves by the judge's words, to first order | +46.3 ± 2.7 (97 a root of a nat) | +36.2 ± 1.2 (180) |
| every move played, by what came after it, λ 0.95 | +35.4 ± 6.8 (74 ± 14) | +8.8 ± 3.7 (44 ± 19) |
| the same, λ 0.98 | +48.7 ± 10.8 (102 ± 23) | +10.4 ± 5.6 (52 ± 28) |
| the same, λ 0.99 | +55.6 ± 15.3 (117 ± 32) | +12.2 ± 7.7 (61 ± 38) |
| the same, by the results alone | +102 ± 43 | +27 ± 21 |

- **The two readings disagree.** By the judge's words the small steps' G is 3.4 times the natural step's; by what came after the moves it is a quarter to a third of it. What came is the better witness: for the natural step it says what the round's own match said (+50.7 ± 12.4).
- By the rule's wording a G that high calls for the match, so it is played: 1,600 games against the network with which the line went on, at the end of tonight's queue. *Expected:* -30 ± 15 Elo.
- *What the small steps took up is the part of the advice that is least true.* Their walks are worth +16.5 ± 1.5 Elo by the judge's word right after each, and nothing by what came later (+3 ± 7 by the older judge's words at λ = 0.99, -14 ± 8 by its own). On average over all moves the judge's advice comes true by 0.56.
  As I take it (not shown): Adam moves along what many states share, and there the judge's errors are shared too; the natural step spreads its length over many directions, and what came after each move, its second lesson, corrects it.

**The match (January 2, 11:19): -31 ± 9 Elo** (728 to 872, 16 others, seeds from 12,000), where -30 ± 15 was expected from what came after the moves and the judge's words had promised three times the natural step's gain. It is lost by more than its error, so **the small steps stay out**, and the cause is the one read above: they take up the part of the advice that is least true.

- *What it says of the yardsticks:* a step's own judge is no witness for it. What came after the moves on games played later told the sign and the size of both steps' matches.
