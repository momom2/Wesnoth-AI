# A network ten times larger: pre-registration (2026-12-04)

**Status: registered. Nothing is built and nothing has run.** Each step's
result lands here whatever it says, and each later step's deciding number
is written here before that step launches.

## Why

- The simple loop has not gained measurably in about 400 rounds: 26
  matches of rounds 624 to 1024 average +195.6 ± 2.8 Elo against the
  reference, with a slope of −0.4 ± 2.3 Elo per 100 rounds
  (`docs/simple_loop_prereg_20261117.md`, "Results").
- The user watched a self-play game, named six weaknesses, and ruled on
  their diagnosis (`docs/status.md`, "The user's rulings on the
  diagnosis"; readings in `training/metrics/play_diagnosis_20261204/`):
  nothing for the first four, two changes of what the network is shown,
  and: "For the rest, I guess it's time to upscale the network. Let's try
  to 10x the number of parameters."

## What is built

Four parts. The loop itself is not changed: one learning rate, the
result as the only reward, the memory as designed.

1. **An advancement option is shown as the unit it would become, and
   marked** (the user's ruling on the fifth weakness).
   - Today, while a unit waits for its side's choice, each option is a
     fresh unit of the new type: no traits, the type's cost, nothing that
     marks it as an advancement (`rust/wesnoth_core/src/lib.rs`, the
     note on phase 42).
   - To be: the row of the waiting unit after the core's own advancement
     to that type, so it carries the unit's traits and those the new
     type adds (a Dark Sorcerer that becomes a Lich gains undead), with
     one new column that says "an advancement option, not a unit on the
     board". The unit row's version becomes 3.
   - It is what a player sees. Wesnoth's dialog shows, for each option,
     a copy of the unit advanced to it: `previews.push_back(
     get_advanced_unit(u, advance))` (`src/actions/advancement.cpp:71`
     at 1.18.4), where `get_advanced_unit` (lines 312-329) clones the
     unit, calls `advance_to`, heals it fully and clears poison and slow.
2. **The attention gets a learned term for the hex distance between two
   tokens** (the user's choice for the sixth weakness: "Yes, add
   distance").
   - Today the network has no relation between places: a token's column
     and row enter as two learned embeddings, and nothing says which
     hexes touch (`docs/blindspot_audit_20261125.md`).
   - To be: for each pair of tokens that both stand on the board, a
     learned number per attention head, looked up by their distance in
     hexes, added to that pair's attention score. Tokens without a place
     get their own entry. This is the standard relative-position term.
   - No token per possible attack and no worked-out fight (the rulings
     of 2026-11-24 stand).
3. **The shape:** 1024 wide, 12 layers, 16 heads, feed-forward 4096.
   Its layers hold 151.0M weights against 14.2M today (384 wide, 8
   layers, 12 heads, feed-forward 1536), 10.7 times. Today's whole
   network counts 15,427,182 parameters; the new one's count is read
   when it is built.
4. **The start: a fresh network taught on today's games** (the user's
   choice: "Taught on current games").
   - It learns from the stored games of rounds 609 to 1027, the rounds
     played under today's rules (about 26 million decisions): the action
     played, and the game's result for the value head, as in the loop.
   - The games are read again from their records with the new inputs, so
     the new network never sees the old rows.
   - Today's network qualifies as a teacher: its matches against the
     reference read +195.6 ± 2.8, the last +203.5 ± 14.4 (611 of 800
     decisive games).

**It trains on the desktop only** (the user's choice: "Desktop only").
No money is spent.

**Three things change at once** (the size, the distance term, the
advancement rows), on the user's choices. The taught network's match
cannot tell their effects apart.

## The order, and the first step

1. Measure what the desktop can do with the shape (below).
2. The advancement rows, in the Rust core and the encoder, with tests.
3. The distance term, in the model and in the RX 6600's attention
   kernels, with tests.
4. The teaching tool, and a small teaching run that shows the loss
   falls.
5. The teaching.
6. A match of the taught network.
7. The loop, relaunched with it on the user's word.

**Step 1: what the desktop can do.** A network of the shape with random
weights, and today's inputs, goes through the loop's own tools on stored
games: the games' serving (`tools/run_elo_batch.py`) and the gradient
pass (`tools/pg_game_pass.py`), in fp16 with serialized kernels.

- **Measured:** the longest single GPU call, the memory the pass holds at
  its peak, decisions a second in play, and positions a second in the
  pass.
- **How:** sizes are raised in steps (today's shape, then 768 wide, then
  the full shape; one game-side in a group before more), and each step is
  read before the next.
- **The numbers that decide:**
  - A single GPU call over 1.0 s: the grouping or the shape changes
    before anything trains. The card drives the display, and a stall past
    2 s resets its driver.
  - The pass of one game-side does not fit in the card's 8 GB: a
    whole-game gradient cannot run on the desktop at this shape. That
    goes back to the user before anything else is built, since "Desktop
    only" was chosen with it unknown.
  - Otherwise the measured rates replace the estimate given to the user
    (about 3.5 hours a round, by proportion to the size; today 22
    minutes).
- **Kill criteria:** a display-driver reset (System event 4101) or a HIP
  fault ends the measurement at once, and it is reported. The user asking
  for the GPU ends it.

## What decides for the network itself

Written before each step launches. Registered now:

- **The teaching's loss on held-out games is a crash barrier, never a
  verdict.**
- **The taught network is read by the loop's own match:** it samples at
  temperature 1 against the reference at its pinned decode, 800 decisive
  games (`scripts/match_local.py --sampled-candidate`), the form of the
  +195.6 series. Proposed, for the user to confirm before the teaching
  launches: at +167 or more (the series' mean less two standard errors of
  one match) it has reached its teacher and the loop may start from it;
  below, it is taught further before any loop.
- **Whether the size helps is read from the loop's matches** against the
  flat +195.6 ± 2.8. The number of matches and the level that decide are
  written here before the loop launches, with the measured round time.

## Results

None yet.
