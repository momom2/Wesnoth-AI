# Which optimizer copies a teacher in the fewest decisions

Registered on 2026-12-29 at 21:20, before it ran on the card (`docs/work_plan_20261228.md`, A; the larger network's
departure 26).

**Why.** The larger network's teaching in the turn form will hold the card for days: a decision costs it 25 to 37 ms. It
steps with Adam at 1e-4, as its first 10,800 steps did. For transformers that learn from nothing, Muon is reported to need
about half of Adam's compute ([arXiv 2502.16982](https://arxiv.org/abs/2502.16982)); the same authors saw no clear gain from
it on a network that Adam had trained. In self-play it was no better here (`docs/status.md`), where a step is mostly noise.
Copying whole laws has three to four times less noise than copying single moves (`../lesson_noise_20261228`).

**What runs** (`teach_optimizer.py`). The small network stands in for the larger one: round 1040's weights with the upper
four of the eight layers made new, 2.9 nats a decision from what they were. It is taught round 1040's whole laws in the turn
form, hexes within 5 of a changed unit read again, on the games of rounds 1028 to 1040: 300 steps of four game-sides,
rate falling along a cosine to a twentieth. Four arms, the same games in the same order: Adam and Muon, each at 1e-4 and
3e-4. Muon takes the trunk's matrices, with steps scaled to the size of Adam's, and Adam the rest.

**What decides.** The distance from the teacher's laws on 16 held-out game-sides after step 300. An arm at 0.95 of the
distance of Adam at 1e-4 or less is tried on the larger network itself: the first 150 steps of its teaching are taken both
ways from the same start, and the nearer one goes on. If none is, the teaching keeps Adam at 1e-4.

**What to expect.** Muon at 1e-4: 0.85 to 0.95. Whether a higher rate alone does as much is what the arms at 3e-4 are for.

It takes a little over an hour of the card. It is a reading of how fast the copying goes, and says nothing about strength.

## Result

**Read from 22:31 to 23:27 on 2026-12-29: a higher rate, not another optimizer.** The distance from the teacher's laws on the
16 held-out game-sides, in nats a decision, by the weights (`result.json` has their average too, which orders the arms alike):

| arm | step 50 | 100 | 150 | 200 | 250 | **300** | of Adam at 1e-4 |
|---|---|---|---|---|---|---|---|
| Adam, 1e-4 | 1.344 | 1.051 | 0.957 | 0.914 | 0.888 | **0.873** | 1 |
| **Adam, 3e-4** | 1.187 | 0.997 | 0.898 | 0.821 | 0.776 | **0.755** | **0.86** |
| Muon, 1e-4 | 1.902 | 1.386 | 1.168 | 1.069 | 1.030 | **1.017** | 1.17 |
| Muon, 3e-4 | 1.507 | 1.051 | 0.903 | 0.832 | 0.795 | **0.779** | 0.89 |

- My forecast for Muon at 1e-4 (0.85 to 0.95) was wrong: it copies more slowly than Adam at the same rate, and at 3e-4 it is
  no better than Adam there.
- Both arms at 3e-4 pass the rule's 0.95. They differ by the rate, and Adam is the nearer and the one that is there, so Adam at
  3e-4 is what is tried on the larger network against 1e-4, over its first 150 steps from the same start. A network 2.7 times
  as wide may want the lower rate: by the usual scaling (a hidden matrix's rate goes as one over the width) its counterpart of
  3e-4 is 1.1e-4.
- Muon is dropped.

## SOAP (registered on January 1, 2027, at 09:32, before it ran)

**Why.** The judge learned more from the same games by SOAP than by Adam, 5.5 thousandths of a move's worth told for 5.1 (`../lesson_truth_20261230/README.md`, "The judge's teaching rings", item 3). There most of a step is noise. In copying
whole laws little of it is, and what slows the copy is that some directions are steep and others flat, which is what SOAP mends. The larger network's teaching by whole laws takes six to seven hours of the card, so an optimizer that
needs half the steps saves three of them or ends nearer to its teacher.

**What runs.** Two arms more, `soap-1e-4` and `soap-3e-4`: the same start, games, order, steps and falling rate. SOAP turns the matrices with a side 384 long; the vectors and the embeddings' tables that have none learn by Adam at the same rate. Its
first 16 steps are Adam's, its axes come after 8 and are made anew every 8 (in the judge's teaching 64, 32 and 16).

**What decides.** As before, the distance on the 16 held-out game-sides after step 300. At 0.95 of Adam's 0.755 or less, 0.717, the better arm is built for the larger network and tried there in the first 150 steps in the place of Adam at 1e-4,
beside Adam at 3e-4. Over that the copying stays with Adam.

**What to expect.** 0.70 ± 0.06 for the better arm.

**Read on January 1 at 15:14: SOAP copies more slowly than Adam, and is not built for the larger network.** The distance on the held-out game-sides, in nats a decision, by the weights that learn:

| after step | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|
| Adam 1e-4 | 1.344 | 1.051 | 0.957 | 0.914 | 0.888 | 0.873 |
| Adam 3e-4 | 1.187 | 0.997 | 0.898 | 0.821 | 0.776 | **0.755** |
| SOAP 1e-4 | 1.526 | 1.179 | 1.053 | 0.986 | 0.967 | 0.958 |
| SOAP 3e-4 | 1.237 | 0.988 | 0.889 | 0.836 | 0.813 | 0.795 |

The forecast was 0.70 ± 0.06. SOAP at 3e-4 is level with Adam's until step 150 and behind it from then on. So what it mends in the judge's lesson, a gradient that is mostly noise, is not what slows a copy. Adam at 3e-4 stays the arm that is tried beside 1e-4.
