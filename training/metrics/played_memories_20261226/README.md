# The own games' pass with one forward a decision (2026-12-26)

**The question.** The pass over the network's own games runs every decision's
forward twice. The first time is only to have the memories the decisions
read, and the play had already computed them. With `--played-memories`
(`tools/pg_game_pass.py`) the play keeps them, and the pass walks each
game-side back from its last decision to its first, one forward a decision.
Does that give the same gradient on the card, and how much time does it save?

**Expected.** One more forward of the trunk is 22 to 24% of the pass, 28 to
30% with what comes with it (the trial round of 2026-12-25 and the reading of
the layers in turn, `serve_memory_20261225`). On that round the pass would
take about 3,750 s in place of 5,245, and the round 86 minutes in place of
111.

## In float32, on the processor

`reference.py`, two short games the larger network played itself in the trial
round, 213 decisions of four game-sides (`reference.txt`). How far the walk's
gradient is from today's form's, in units of its norm:

| the memories the walk reads | the whole | the worst group of parameters |
|---|---:|---|
| exactly those today's form reads | 1.7e-8 | 2.5e-7, the encoder; seven of the ten to the bit |
| the 16-bit rows the play keeps | 6.0e-4 | 2.7e-3, the memory's slots |

So the walk is the same computation, and the 16-bit rows change its result by
6 parts in 10,000. It took 474 s where today's form took 618. (The code was
c708abb7's, whose `memory_gap` was a side's mean. The check has held every
single decision since.)

## On the card: the rule, written before it is read

`read_walk.py`, at a stop of the teaching, about 20 minutes. The average kept
after step 9,000 plays 8 games against itself by the loop's own command, the
memories kept. The loop's own pass goes over them in both forms, then over
the two short games above, whose float32 gradient is known.

The option is taken if all four hold:

1. **Time.** Over the 8 games' groups the walk takes at most 85% of the
   seconds.
2. **Gradient.** Over the short games the walk is no farther from the float32
   gradient than twice as far as today's form is, or 2% of its norm where that
   is more: for the whole and for every group of parameters. Over the 8 games
   the two forms are at most 5% of the norm apart.
3. **The card's memory.** The walk holds at most 100 MB more than today's
   form.
4. **The memories.** The pass's exact checks hold, and the memory gap of every
   game-side reads at most 0.001, a tenth of the limit that stops a pass.

**If the time fails,** the change is dropped: it is not worth its parts.
**If the gradient or the memories fail,** nothing is concluded until the cause
is found. **If the card's memory fails,** the level of the own games' play
(item 20 of `docs/large_network_prereg_20261204.md`) is read again with it.

What the kept memories cost the play is read, not judged. They travel to the
server and back with every decision, 262 KB each way, so a batch of eight
copies 2.1 MB to the card and as much back. The servers make copies of that
size already: a batch of 32 positions is 1.1 MB to the card and one of 96 is
2.8 (the trial round's positions). A state that came back wrong would show in
the pass's check of the memories. In the workers' main memory a game's states
wait until it ends, about 4 GB for the 64 games played at once. Twenty rounds
of the loop will say the play's cost better than eight games.

## Read on the card (2026-12-27, 13:36 to 13:47): all four hold

`result.json`. The option is taken.

| | today's form | the walk | the rule |
|---|---:|---:|---|
| seconds over the 8 games (3,202 decisions, four groups) | 273.0 | 206.1 | 0.755 of the time, 0.85 at most |
| from the float32 gradient, the whole | 1.34% | 1.23% | 2.7% at most |
| the same, the worst group (the trunk) | 1.65% | 1.51% | 3.3% at most |
| the two forms apart over the 8 games | | 0.9% | 5% at most |
| the card's memory the pass held, in MB | 3,198 | 3,252 | 100 more at most |
| the largest memory gap of a game-side | | 2.6e-6 | 0.001 at most |

- The four groups took 0.76, 0.76, 0.75 and 0.75 of the time, so the saving
  does not hang on one of them.
- By that ratio the trial round's pass would take 3,960 s in place of 5,245,
  and its round about 90 minutes in place of 111, where 86 were expected.
- The 8 games were played in 85 s with their memories kept. There is nothing
  to compare that with yet: the loop's first rounds will say what it costs.
