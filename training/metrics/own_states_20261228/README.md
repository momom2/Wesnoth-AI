# How far the larger network is from its teacher on its own games

Registered on 2026-12-28 before it runs (`docs/work_plan_20261228.md`, E). About ten
minutes of the card, at a stop of the run, and a few of the processor.

**The question.** The larger network has learned from the small one's games only. A
copy learned on its teacher's games can be close there and far in the positions its
own play leads to, which it has never seen the teacher answer. There is a sign of
it: at about the same distance on the small network's games, the plain turn form,
which began as the teacher itself, plays 52 Elo under it
(`docs/turn_sequence_prereg_20261228.md`), and the larger network, which began from
nothing, about 100 (`../value_probe_20261222`). If its own games are where it is far,
the teacher's answers there are worth more to it than more of the teacher's games.

**The reading** (`read_states.py`). The larger network's average at step 9,000, the
player of the 128 trial games of 2026-12-25, and the small network of round 1040.
Both read the same 64 game-sides of those games, and the same 64 of the small
network's own of round 1040, which the larger one was not taught from: at every
decision the whole law over the legal actions, each network with its own memory along
the game (`tools/turn_laws.py`). Per decision the KL from the teacher's law to the
copy's, both ways round, with the errors over the games drawn again.

**What decides.** The mean KL on the copy's own games over that on the teacher's, the
turns weighed alike. At 1.25 or more, and two standard errors above 1: the teacher's
law on the larger network's own games, with a weight that fades, is built as the way
from copying to its own games. Under 1.1: the stored games say all there is to copy,
and that step is worth its cost only where the stored games run out. In between it is
built if nothing with a larger measured gain is waiting.

## Results

**1.17 ± 0.07 times as far on its own games: in between** (2026-12-28; the laws from 451406e2,
19:04 to 19:16, read on the processor at 19:17; `result/result.json`). KL from the teacher's law
to the copy's, nats a decision, the errors over 56 games drawn again:

| | on its own games (15,968 decisions) | on the teacher's (15,325) |
|---|---|---|
| all, the turns weighed alike | 0.467 ± 0.027 | 0.400 ± 0.011 |
| turns 1 to 5 | 0.391 ± 0.019 | 0.347 ± 0.014 |
| 6 to 10 | 0.442 ± 0.026 | 0.413 ± 0.014 |
| 11 to 20 | 0.483 ± 0.022 | 0.408 ± 0.014 |
| 21 and later | 0.62 ± 0.10 | 0.443 ± 0.029 |
| of the choice of the unit | 0.227 ± 0.016 | 0.172 ± 0.006 |
| of the choice of the target | 0.224 ± 0.013 | 0.211 ± 0.006 |
| of the win estimate | 0.108 ± 0.007 | 0.100 ± 0.005 |

The gap grows with the turns, as positions drift away from those the small network reaches. It
is too small to be why a copy at a like distance plays 50 Elo worse, and it is under the 1.25 at
which the teacher's law on the copy's own games would be built at once. By the rule it is built
if nothing with a larger measured gain waits, and more does: copying whole laws instead of moves
played comes first.

Besides: on both sets the copy at step 9,000 is far less sure than its teacher, 1.16 to 1.19
nats of entropy a decision against 0.70 to 0.73. Copying the moves played leaves that to the
last; copying the laws shows it at every decision.
