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

(To be written as they come.)
