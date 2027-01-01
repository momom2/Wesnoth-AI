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
   `teach_tilted.py` (a scratch program over `tools/pg_teach.py`; it lands with the result). The round's own natural step is the control: made from the same games in about the same time of the card, with the words read from both ends and the second lesson (what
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
