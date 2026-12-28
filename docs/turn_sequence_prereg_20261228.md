# A side's turn read as one sequence: the test on the small network

Registered on 2026-12-28, before anything of it ran on the card. The code is on
`exp/turn-sequence` and merges only if the test passes; this document stays on
`main` either way, with the result.

## The question

The network reads the whole board again at every decision: about 450 rows, of
which almost nothing changed since the decision before. A side takes about 14
decisions a turn, so the same board is read 14 times.

Read a turn as one sequence instead. The board enters once, at the turn's first
decision, and each later decision adds what is new. That is about 79 rows a
decision in place of 448 (counted over 6,784 decisions of 12 stored games of
round 1040). The arithmetic of training on a game, and of playing one, falls by
about five times.

It is another network, because a row computed at the turn's start knows the
board as it stood then. **Does it play as well?** Only games can say.

## The form

- **The first decision of a turn** is today's network, layer for layer. A
  turn-form network starts from the weights of one that reads each decision
  alone, and at that decision gives the same outputs.
- **Each later decision** adds every unit, recruit and sighting row, the global
  row and the end_turn row as they stand now, and the hexes that are new to the
  observation, whose own row changed, or that lie next to a unit that changed,
  came or went. Fights and zones of control reach the next hex, so these are
  the hexes whose meaning changed. A new row takes the place of the old one:
  the rows in force are always the observation, value for value.
- **The attention is causal.** A row reads the rows in force when it entered,
  and nothing after. So a player can keep what it computed and add a few rows a
  decision, and a pass over the whole turn computes the same thing in one go.
- **The memory** is read at the turn's start and written once, after the turn's
  last decision, by reading the memory's rows again with everything in force.
  Today it is written at every decision.
- One table more: a learned vector for a row's age (entered with the first
  decision, with a later one, or in the closing block), zero at the start.

It is a decoder's usual form (causal attention, kept keys and values), with rows
that can also leave. Nothing in it knows Wesnoth except which hexes are read
again.

## The test

1. **The teacher** is round 1040's network of the simple loop, at every decision
   of the 1,326 games its rounds 1028 to 1040 played against themselves (2,652
   game-sides, about 690,000 decisions). Its whole law over the legal actions
   is written down, and the law of its win estimate (`tools/turn_laws.py`).
2. **The student** is the same network in the turn form, started from the same
   weights. Its loss at a decision is the KL from the teacher's law to its own,
   and the same for the win estimate (`tools/turn_teach.py`). One Adam step for
   4 game-sides, 1,000 steps, the learning rate 1e-4 falling along a half
   cosine to 5e-6. An average of the weights of decay 0.99 is kept beside them.
   32 game-sides are held out.
3. **The match**: 800 games of the student's average against the reference,
   sampling from its law as the self-play does.

## What decides

| reading | passes | fails |
|---|---|---|
| **1. The held-out KL** from the teacher's law, at the end | under 0.05 nats | over 0.15 and no longer falling |
| **2. The match** against the reference; round 1040's network reads +209.6 ± 14.6 at the same procedure | +170 or more | under +130 |
| **3. The time** of a teaching step a decision, against the simple loop's pass on the same network | at most half | more than half |

Two scales for the first one. Rounds 1024 and 1040, equal in strength, are 0.0055
nats apart on held-out games, and an average of 19 networks of rounds 736 to
1024 is 0.04 from round 1040. The larger network's average, about 100 Elo below
its teacher, stands at 0.37.

Between the bounds: a KL of 0.05 to 0.15 goes to the match all the same, and
its size by the decision's place in the turn says what the form lacks. A match
between +130 and +170 is followed by one longer teaching, not by a verdict.

**Stopped at once:** a loss that is not finite; a display reset; a step whose
gradient the card does not repeat.

**The cost:** about two and a half hours of the card, with the run stopped: 25
minutes for the laws, about an hour for the teaching, 25 minutes for the match,
and the kernels' own checks before.

## If it passes

The larger network is taught in this form from its averaged weights, by the same
program and the same kind of targets, and its self-play is built on it: a
numbered departure of `docs/large_network_prereg_20261204.md`. If it fails, the
present form stays, and the plan's other levers go on
(`docs/work_plan_20261228.md`).

## Before the test

On the processor, checked in `tests/test_turn_form.py`:

- the rows in force at each decision are its observation;
- a turn's first decision gives today's network's outputs;
- with every hex read again, each decision does (at one layer);
- a decision's outputs do not depend on what comes after it;
- a game played through the server gives the probabilities and win estimates
  that a pass over its whole turns computes;
- the KL of the whole laws is that of the enumerated legal actions.

Untaught, the form is far from today's network: on one held-out game the mean KL
from today's law is 1.45 nats, 0.01 at a turn's first decision and 2.3 from its
tenth to its nineteenth. Reading the hexes again up to two and three hexes away
brings the mean to 0.99 and 0.76, for 90 and 102 rows a decision. The teaching
has to close that gap; the untaught numbers only say where it starts.

## Results

(To be written as they come.)
