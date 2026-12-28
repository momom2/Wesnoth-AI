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

(To be written as they come.)
