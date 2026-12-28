# The larger network in the turn form, on the card

Registered on 2026-12-28 before any of it ran (`docs/work_plan_20261228.md`, A;
the larger network's departure 26). The network is the average that its teaching
left at step 10,795, made to read a side's turn as one sequence, the hexes within
5 of a changed unit again. It has not been taught in that form: these readings are
of time, memory and arithmetic, not of play. All at a stop of the run.

1. **The kernels that read a turn's rows by lists** (`wesnoth_ai/turn_attention.py`,
   `Blocks`): `tools/check_turn_kernels.py` and the card's part of
   `tests/test_turn_attention.py`, each launch waited for, about four minutes.
   *Decides:* they serve if every error is inside its bound and none spills a
   register. *Expected:* on turns shaped like the games', less than half the time
   of the kernels that compute every pair of a segment.
2. **A teaching step** (`read_card.py`, about ten minutes): the gradient of round
   1040's whole laws over three groups of four real game-sides, by how many rows a
   forward of turns holds and from how many it takes its layers in turn. *Read:*
   the time a decision, the memory at its highest, and how far each setting's
   gradient is from the first's (float16 rounds each setting otherwise). The first
   setting is taken again at the end: the same bits, which the faster mode's rule
   asks of a step taken again (departure 16). *Decides:* `TURN_ROWS` and
   `IN_TURN_FROM` in `../large_network_20261204/chain_20261207.py`: the fastest
   setting whose highest memory leaves the other programs 4,200 MB of the card's
   8,176, the level at which the teaching stands aside. *Expected:* 24 to 32 ms a
   decision, where a decision read alone takes 92; gradients within 1% of each other.
3. **The servers of its own games** (`../serve_memory_20261225/serve_memory.py
   --turns 5 --forward-cap 0`, five minutes each): 32 games in flight of the network
   against itself, on one server, then 26 between two networks, as in a round's games
   against a past self. *Decides:* `TURN_JOBS` and the level `OWN_MB`. They stay as
   they are if each set's servers hold 3,375 MB together at most, the part that the
   level of 4,300 MB leaves the round; else fewer games are in flight. *Expected:*
   2,000 to 2,600 MB for the one server, about 3,200 for the two, and three to five
   times the 53 positions a second of the present form (`../serve_memory_20261225`:
   14,336 in 270 s, on two servers).
4. **One group's gradient under the profiler,** each launch waited for
   (`read_card.py --profile`): where the time goes, for the speed work after this.
   Decides nothing.

## Results

**1. The kernels by lists: they serve** (2026-12-28, 16:05 to 16:07, from ca41a16c;
`result/lists.txt`). None spills: at most 250 vector registers and no scratch memory. The
largest relative error is 5.9e-4 (bound 1e-2), the largest absolute one over whole turns
1.0e-3 (bound 2e-2); decision by decision the answers are the same bits. The 100 tests of
`tests/test_turn_attention.py` and its neighbours pass on the card. The time, on turns
where 24% of a segment's pairs count, as a share of the kernels that compute every pair:

| | forward | backward |
|---|---|---|
| 12 heads of 32, no distance term (the small network), 3 turns | 0.42 (0.78 ms) | 0.44 (3.31 ms) |
| the same, 5 turns | 0.42 (1.22 ms) | 0.40 (5.04 ms) |
| 16 heads of 64, with the distance term (the larger network), 3 turns | 0.36 (3.53 ms) | 0.31 (16.06 ms) |
| the same, 5 turns | 0.37 (5.85 ms) | 0.30 (27.02 ms) |

Under half, as expected. They compute 1.11 to 1.43 times the pairs that count.

**2. A teaching step: 25 to 37 ms a decision, against 92** (16:14 to 16:28, from 451406e2;
`result/larger.json`). Three groups of round 1040's whole laws, of 1,207, 686 and 924
decisions, 127, 137 and 167 rows a decision. The first group's time holds a repeat in all
settings but one: its gradient overflowed float16 at the loss scale of 1,024 a pass starts
from, and ran again at 512 (at 12,000 rows the third group's did). A run meets that once,
since each pass goes on from the scale the last one ended at.

| rows a forward | layers in turn from | highest memory, MB | ms a decision, groups 2 and 3 | gradient apart from the first setting's |
|---|---|---|---|---|
| 2,500 | 2,750 | 3,056 | 27.1, 35.8 | taken again: the same bits, all three groups |
| 4,000 | 2,750 | 3,408 | 29.2, 37.1 | 0.5 to 0.7% |
| 4,000 | 4,500 | 4,232 | 25.1, 33.0 | the same bits as at 2,750 |
| 6,000 | 2,750 | 3,672 | 30.2, 37.6 | 0.5 to 0.7% |
| 6,000 | 4,500 | 4,594 | 27.7, 33.7 | the same bits as at 2,750 |
| 12,000 | 2,750 | 4,554 | 29.7, (73.4 with its repeat) | 0.5 to 0.7% |

A row costs 0.18 to 0.22 ms in every setting: a longer forward does not go faster, a layer's
rows computed twice cost about a tenth. By the rule the setting is the fastest that leaves
the other programs 4,200 MB, so at most 3,976 at the highest: 2,500 rows a forward, no
layers in turn (2,750 is above every forward but a lone long turn's). Reading 2b asks for
3,000 and 3,500 rows without the layers in turn before the choice is made. The untaught
form is 0.80 nats a decision from round 1040's laws, where the small network's was 0.49.

**2b. 3,500 rows a forward, layers in turn from 3,800** (18:56 to 19:04, from 8ef72f8a;
`result/larger_more.json`). The same three groups:

| rows a forward | layers in turn from | highest memory, MB | ms a decision, groups 2 and 3 |
|---|---|---|---|
| 2,500 | 2,750 | 3,158 | 26.9, 35.9; taken again 26.9, 36.7 and the same bits |
| 3,000 | 3,300 | 3,440 | 26.6, 35.3 |
| 3,500 | 3,800 | 3,602 | 25.9, 34.9 |

So the rule's choice is `TURN_ROWS = 3500` and `IN_TURN_FROM = 3800`: the fastest under
3,976 MB. The code of that afternoon, whose turns are read once each and whose heads score
only what is asked, takes this network's step no faster than the morning's (26.9 against
27.1): its time is in the trunk.

**4. Where a step's time goes** (18:55, from 451406e2; `result/profile.json`; each launch
waited for, 686 decisions, 93,982 rows, 23.7 s in operations): matrix products 12.4 s, 53%;
the turns' attention 4.7 s, 20% (backward 3.1, forward 1.6); the small operations 6.5 s, 28%:
copies 1.2, sums and additions 1.7, layer norms 0.7, the ReLU both ways 0.5, and many below
0.3. The products run at about 9 Tflop/s, half of the card's peak at half precision
(17.9), the wait at each launch included.

**3. The servers: two and a half times the present form's rate, and too much memory for two**
(16:31 to 16:41, from 451406e2, `../serve_memory_20261225/serve_memory.py`, 270 s of play each).

| | decisions | a second | decisions a batch | the servers hold, MB | rows in their tables at the end |
|---|---|---|---|---|---|
| 32 games of the network against itself, one server | 38,602 | 143 | 15.4 | 3,074 | 28,800 |
| 26 games between two networks, two servers | 17,736 + 17,506 | 131 | 6.4 | 2,182 + 2,154 | 23,400 each |

The present form's two servers answered 53 a second. The rate is below the three to five
times expected, and the two servers hold 4,336 MB together, over the 3,375 the level leaves
a round: by the rule fewer games would be in flight. The tables are what grew: that code
kept each game's rows in blocks of a fixed size, 900 rows a game at the end where a game has
417 in use on average. Its successor keeps a row anywhere in the table (0855a032), merges a
closing turn's memory into the next batch (38242902) and launches a batch while the last is
on the card (e43cddd6). So nothing is set from this reading: 3b takes both halves again
with that code.

**3b. The same with the code of the self-play test: it fits, by 19 MB** (19:16 to 19:26, from
8f265afe, 270 s of play each; `result/servers.json`).

| | decisions | a second | decisions a batch | the servers hold, MB |
|---|---|---|---|---|
| 32 games of the network against itself, one server | 44,820 | 166 | 10.7 | 2,201 |
| 26 games between two networks, two servers | 17,511 + 17,172 | 128 | 4.3 | 1,685 + 1,671 |

One server answers a sixth more than this afternoon and holds 873 MB less. Two answer as many as
before: their batches are small, and a decision then takes the card 7.8 ms, where it takes 6.0 in
batches of 10.7. They hold 3,356 MB together, 980 less, under the 3,375 of the rule. **So the
settings stay: 32 games in flight, the level 4,300 MB.** The margin is thin, and a round plays for
longer than 270 s: the first rounds' own readings of the memory say whether it holds.
