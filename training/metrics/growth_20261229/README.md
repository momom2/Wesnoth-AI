# Growing the network: a wider one that plays exactly as it does

Written on 2026-12-29. **Built and checked; its first trial is registered at the end.**

**Why.** The larger network starts from random weights and copies the small one's stored games. After 10,500 steps, eleven days of
the card, it is 0.57 nats a decision from its teacher and plays some 85 Elo under it. A network can instead be widened in place:
it then starts at the small one's full strength and goes on in self-play from there. That is what the runs that grew while they
trained did (KataGo, https://arxiv.org/abs/1902.10565; OpenAI Five, https://arxiv.org/abs/1912.06680). On 2026-12-04 the user chose
"taught on current games" over growing. The figures since are why it is looked at again; the taught network stays as it is.

**How** (`tools/grow_network.py`, after Net2Net, https://arxiv.org/abs/1511.05641). Every number between the layers, every attention
head and every hidden unit is held T times. A weight reads one of its input's T copies, drawn at random, and the weights to the
other copies are 0. Layer norms see T copies of the same numbers, whose mean and variance are one's. So the outputs are the
source's to the rounding, and no two copies have the same gradient. The project's earlier widening (removed in 981d9e1f) was
approximate.

**Checked:**

- `tests/test_grow_network.py`: scores, win estimates and written memories of a tiny network and of the same grown 2 and 3 times,
  over two turns with the memory carried between them, with and without the distance term; the copies' gradients differ by more than a
  tenth of their size; weights that were 0 have a gradient.
- The running line's network after round 3 against itself grown twice as wide (768 wide, 24 heads, 3072 hidden, 61.9 million
  parameters), over a real game's 626 decisions on the processor: no log probability apart by more than 1e-4, a KL under 1e-8.
- The trunk's kernels at 768 and 3072: right on the processor to float16's rounding (2e-4), then built and tested on the card.

**What it costs on the card** (128 games by the loop's own player, then its learning pass over 96 of them; the small network's
figures are the running line's round 4):

| | 384 wide, 15.8 million | 768 wide, 61.9 million |
|---|---|---|
| decisions played a second, 96 games at once | about 1,200 | about 600 |
| decisions learned from a second | 580 to 635 | 192 to 207 |
| the card's memory at the most, learning | 1,560 MB | 5,470 MB, or 3,080 with half as much at once, at the same speed |
| a round of 500 games, by these | 8 min | 19 to 20 min |

**When it pays, by arithmetic and not yet by a reading.** At the start the two networks have the same outputs at every unit, so a
weight that was 0 has the gradient of the one beside it. What is new is that a unit's copies are read by different units, and can
part. That gives at the most as many new directions as the small network has. A round's step gains as the square of the gradient's
signal over its noise (`../speed_survey_20261228/algorithm.md`, 5.2), signal and noise being its two parts in the policy's own
metric. Were the new directions e times as rich in signal as the old ones and as noisy, a game would teach the wider network
(1 + e)² / 2 times as much. Since a game costs it 2.4 times as long, it learns as fast by the hour only at e = 1.2: when it sees more
beyond the small network than the small one sees itself. That is not so while the small one still learns. It comes when the
small one's own signal has faded.

So the small network's line goes on. **The wider one is looked at when the products between the line's gradients, which are its
signal, have fallen to a third of what they are now,** or when its matches stand still. Then both networks' gradients are taken
over the same games: that reading gives e, and says by its blocks whether wider hidden layers alone would do.

## Does a wider network learn more from the same games? (registered on 2026-12-31 at 10:46, before its games)

**Why now.** The small network stands still by three lessons: the players' own estimates (`small_fifth`, level from its round 16 on), the judge's words and the finished turns (`small_quick`, whose round 6 stands at +5 ± 9 Elo against its start). Three lessons and one level speak for the network's size.

**The trial.** Round 6's network of `small_quick` is grown twice as wide: 768 wide, 47.8 million parameters (what the narrowing took out stays out), and it plays the same. It takes one natural step from the same 1,300 games by the same completed words as the small one did
(`../lesson_truth_20261230/README.md`, "A word completed by what the rest of the turn adds", trial 2: **+14 ± 9 Elo**). The network moved forward plays the network moved back, 1,600 games, a KL of 0.10 each way as the pass measures it, seeds from 840,000.

- *+50 or more:* it was the width that the lesson lacked. The wide network goes on as the line.
- *0 to 50:* one step from so few games cannot tell, since a wider network's step holds more noise too. The wide line starts all the same, under a registration of its own, and is judged by its games.
- *Under 0:* neither network goes on by this lesson before the judge is a better one.

**Read beside it, for both networks:** the games are dealt in two halves, each with its own natural step. What one half's gradient promises along the other's step is the lesson's signal, free of its noise. So e (above) is read as it was meant to be.

*Forecast:* +30 ± 25; the signal, squared, 1.5 to 2 times the small one's.

**Amended at 11:46, before any of its games: the step is solved with twice the products.** The pass's own solution for the whole gradient promises 158 Elo a root nat of its own gain, and each half's solution promises more for its half,
213 and 299, though the halves agree well (one's gradient promises 124 and 140 along the other's step). Solved exactly, the whole would promise some 225 by these numbers. So ten products over 16 game-sides each are too few for this network:
their own noise bounds the step (`../natural_step_20261229/README.md`, "What counts is how many game-sides the products see in all"), and it has more directions than the small one, whose step promised 208 as it was played. The solution of a
sum is the sum of the solutions, so the step that is played is the sum of the two halves' own, brought to the same KL by the pass's own reading. Everything else stays as registered.

**Result** (13:10, 1,600 games in 19 min): 803 to 797, **+1 ± 9 Elo**, where the step promised 154 Elo a root nat on its own decisions in new games, some +95 for this match. My forecast was +30.

- *By the rule* (0 to 50) one step cannot tell, and the wide line starts under a registration of its own. It waits for a better judge: the same day's match with the judge's word itself (`../lesson_truth_20261230/README.md`, "Does the judge's word on a single move hold in games?") brought 0.29 of what it promised, and says that the judge comes first.
- **Width was not what the lesson lacked.** The two halves of the games agree on more in the wide network: the lesson's signal, squared, is some 34,000 (Elo a root nat, squared) where the small one's is some 19,500. But what they agree on did not hold in games, in either network.
- *How it was made:* `halves_pass.py` (the pass over two halves of the games, each with its natural step), `sum_step.py` (the sum of the two solutions, brought to one KL), `read_halves.py`. The pass took 2,770 s for 2,500 game-sides, 535,000 decisions, against 919 s for the small network, and 4.2 GB of the card.
