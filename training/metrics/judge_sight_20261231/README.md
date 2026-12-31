# What the judge does not see of a walk (December 31, 2026)

The judge (`tools/critic.py`) tells who is winning on the board right after a move. Its word on where a unit should go is about half true, and its
own later words, 5 to 20 decisions on, are four fifths true (`../lesson_truth_20261230/README.md`, "How far ahead must a return look"). So something
decides the worth of a walk that shows on later boards and that the judge does not read off the board in front of it. Its rows tell it each unit's
hitpoints, weapons, movement costs and chance to be hit. They do not tell it which enemies can reach a unit. That would have to be worked out from places,
terrain, movement costs and zones of control.

## Do its misses go with plain facts of the board? (registered at 18:33 on December 31, before any of the numbers was read)

- **What is read.** Every walk played in the 4,900 games that all judges are read on, where other walks of the same unit were drawn beside it. The move
  played is one of these draws at random. `facts.py` replays each board that the drawn walks lead to and works out 24 facts of it with the rules' own
  code: what can strike the unit, the rest of its side and its leader there, what it can strike, villages, distances. A fact's difference is its
  value on the board of the move played less the mean over the draws. It tells nothing of the position itself.
- **Against what.** The miss of the present judge (the mean of its weights after 32,000 games, `long_20261231/a16_read`): the return at λ 0.95 after
  the move, less its word right after it. With nothing amiss the misses go with no difference of facts.
- **What is told.** `misses.py`: for each fact alone, the miss's slope on it and how many errors it lies from 0 (over games). For all facts together, a
  least-squares fit on four fifths of the games, read on the last fifth, five times over: how many thousandths of a result the word on a walk tells
  ("told", `../lesson_truth_20261230/set_apart.py`), as it is and with the fit added.
- **What decides.** If the fit adds at least 1.5 thousandths and three of its errors, facts of this kind become inputs of the judge, and a judge taught
  with them is tried on the card. Otherwise its blindness is not of this kind and nothing is built. The other λ (0.87, 0.97) are told beside it.
- *Forecast:* +1 ± 1 thousandths. The strikes on the unit itself are the fact I expect to stand out.
- This reading costs no time on the card. What a network may be shown is another question: no outcome of a fight is worked out for it (the user's
  ruling of 2026-11-24), so the damage and gold among the facts are there to ask with, not to build.

*Result (18:47): no. Its misses do not go with these facts, and nothing is built.* 462,692 walks in the 4,900 games. The word sets the walks of a unit 11.1
thousandths apart, and 0.56 of that comes true; the like match (`../lesson_truth_20261230/README.md`) kept 0.61 ± 0.11 of what it was promised.

| λ | told by the word | by the 24 facts alone | by both | the facts add |
|---|---|---|---|---|
| 0.95 | 6.20 | 1.42 | 6.24 | +0.04 ± 0.08 |
| 0.87 | 6.75 | 1.13 | 6.75 | +0.00 ± 0.03 |
| 0.97 | 5.96 | 1.54 | 6.03 | +0.06 ± 0.12 |

- *The strikes on the unit itself, which I had expected to stand out, do not:* the miss's slope is +0.0 ± 0.2 thousandths for one deviation, and the word counts them (-0.40).
- *What does stand out* (slope of the miss for one deviation, λ 0.95): own villages that the enemy can reach, -1.29 at 5.7 errors, where the word says -0.07; and enemies next to the
  unit, -0.80 at 3.6 errors, where the word says +0.81. The judge overlooks a village left open, and it likes contact more than contact is worth. Both are small beside what it tells already.
- The next largest lies 2 errors off, about what the largest of the 22 others should.
- *So none of these is a simple thing that the judge lacks.* What it misses is not a matter of these inputs, one by one and added up. Facts that count only together were not asked for.

*Four judges on the same walks* (18:50, not registered; `together.py` in the scratch folder; target: the mean of all four judges' returns at λ 0.95, so that none is favoured; 817,051
walks, those counted too whose draws were all alike):

| judge | told of a unit's walks | true | told of which recruit |
|---|---|---|---|
| the first (`judge_new`) | 2.91 | 0.37 | 5.98 |
| after 16,000 more games, its last weights | 3.64 | 0.44 | 6.87 |
| after 32,000 more, the mean of its weights | 4.06 | 0.49 | 6.90 |
| that one after 2,000 games of the lesson on moves | 4.04 | 0.63 | 7.14 |
| the mean of the four words | 3.84 | 0.52 | 7.13 |

More games do teach it to tell walks apart: +0.73 thousandths from 16,000 recent games, +0.42 ± 0.10 from 16,000 old ones and the mean together. Judges of one line average to nothing new.
