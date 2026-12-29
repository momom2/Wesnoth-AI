# How noisy self-play's lesson is, read on stored games (2026-12-28)

Each decision of a game teaches with a weight: how much the win estimate rose
after it, later changes counting for λ each (0.99 a decision), and the game's
result at the end. These readings ask how much of that weight is luck, and what
would make it less. They run on the processor, from the small loop's stored
games (rounds 609 to 1040) and the 128 games of the larger network's trial
round. Nothing here trained a network. The programs are beside this file.

"Noise" is the mean of the squared weight, each decision counted by how open its
choice was: far from any gain, the lesson's squared size is almost all noise.

| question | reading | program |
|---|---|---|
| The noise by λ (small network) | 0.540 at 1.0, 0.158 at 0.99, 0.069 at 0.97, 0.048 at 0.95, 0.030 at 0.9. The larger network's trial round: 0.160 at 0.99 | `two_sided.py` |
| Does the other side's win estimate help? | Taking the average of both sides' logged estimates cuts the squared weight by 17% on the larger network's games, and by a few percent on the small one's, whose estimates agree better. At λ 0.95 it is 45% and 15% | `large_average.py`, `two_sided.py` |
| Where does the win estimate change? | Ends of turn 37% of the squared changes, moves 41%, attacks 17%, recruits 5% | `td_shares.py` |
| How much of a change is real? (does it hold until the game's end) | attacks 0.81 ± 0.03, moves 0.64 ± 0.02, recruits 0.60 ± 0.04, ends of turn 0.64 ± 0.01 | `td_truth.py` |
| Teaching from part of the decisions, drawn by the size of their lesson: how much noisier? (809,558 decisions) | half 1.003 times, 35% 1.04, 25% 1.18, 20% 1.36, 15% 1.73, 10% 2.56 | `subsample.py` |
| The same on the larger network's own games (52,138 decisions), whose choices are more open | half 1.04 times, 35% 1.21, 25% 1.57, 15% 2.57 | `subsample.py`, `subsample_turns.py` |
| Leaving out whole turns, when the turn is the unit | Small network: half of the cost 1.12 times the noise, 35% 1.45. Larger network: 70% 1.10, half 1.42. A turn nearly always holds some decision that matters | `subsample_turns.py` |
| Is the simple size (weight times surprise) the true one? | It follows the true size of the gradient at 0.99 (correlation of the logarithms, 1,623 decisions). At a quarter of the decisions the true size would give 1.15 times the noise where the simple one gives 1.25 | `grad_parts.py`, `data/grad_parts.jsonl.gz` |
| How much of the lesson passes through the memory? | 0.6% of the squared gradient | the same |
| Copying: the move that was played, or the teacher's whole law? | The whole law cuts the squared gradient at the outputs by 3.3 to 4.3 times on each of ten game-sides, the larger network's average at step 10,000 against the small network | `soft_noise.py`, `data/soft_noise.jsonl.gz` |
| A median in place of the mean as the baseline | nothing at λ 0.99 | `median_base.py` |
| How does the estimate move over a game? (all 1,040 rounds, games against itself) | The mean of both sides' estimates moves almost as a true chance would: its squared change over k of a side's decisions grows by 0.0030 a decision at any k from 12 to 120, about 0.8 over a game, and 0.0045 in the first. One side's own estimate moves 0.012 in one decision, and about 0.05 of its squared change over many is error that comes and goes | `structure.py` |
| Another shape of the weight, at λ 0.95 with both estimates? (pace by the survey's reading, 1.83 ± 0.09 as it is) | Nothing to gain: cut off at 0.05, 0.1, 0.2 and 0.4 it reads 1.45, 1.59, 1.76 and 1.87; its root 1.75; times (1 - v²) 1.94 | the survey's `slopes4.py` |
| Should credit fade by turns and not by decisions, or by some other rule of the distance? (2026-12-29, rounds 1,001 to 1,040, 30 directions of the policy) | **No.** A decision's own change of the estimate holds 0.40 ± 0.03 of the signal at a twentieth of the lesson's noise, and points wrong by far more than it keeps; the next decision's 0.13 ± 0.02; the first two switches of turn 0.26 and 0.31, each ± 0.15; nothing after them can be read. Full credit within the turn and 0.3 to 0.7 of it at a switch has 0.69 to 0.79 of today's pace. The best weights over 18 distances have 1.13 times it at the same wrong part on the games they were fitted on, and 0.6 to 0.75 on others. So only a better estimate helps | `credit_bins.py`, `data/credit_bins.txt` |

## What follows

- **For self-play** (`docs/work_plan_20261228.md`, D): both sides' estimates
  first, since it costs a few lines; then λ, whose gain in noise is large and
  whose bias is known from the third and fourth rows: a third of each change of
  the win estimate is taken back later, so a low λ teaches a real but smaller
  and slightly wrong lesson.
- **A part of the decisions** carries most of the lesson, so the backward pass
  can leave the others out, by a rule that is unbiased (each kept decision
  divided by its chance of being kept). For the larger network that part is about
  35 to 50%, not the quarter that the small one's games allow: at 35% a round
  would teach about 1.6 times more an hour (its pass a third as long, 21% more
  noise).
- **Leaving out whole turns** gives little: where a turn is computed at once,
  almost all of them are worth their backward pass.
- **For copying** (B): the played move is one draw from a law that the teacher's
  network can write down whole.

## What these readings are not

Proxies, as CLAUDE.md has them: they can turn a method down cheaply, and only
games can take one up. The noise is that of the squared weight, not of the whole
gradient over a round, whose directions add up differently.
