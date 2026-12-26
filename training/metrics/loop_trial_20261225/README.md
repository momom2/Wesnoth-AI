# One round of self-play at the larger network's size, as a trial

**Registered on 2026-12-24, before it ran.** The departure is item 18 of
`docs/large_network_prereg_20261204.md`. It ran at the ninth leg's end (step
9,000, the evening of 2026-12-25), after the leg's match, while the teaching
stood. Its games and its network are thrown away once
`docs/own_games_rate_prereg_20261225.md` has read the network.

**Result: self-play works at this size.** The round ended by itself in 1
hour 51 minutes, fits on the card, and computes the same gradient to the bit
in the faster mode ("Result", below).

## Why

- Step 7 of that registration has the larger network play its own games once
  the stored ones are used up. It says what was not tried: no round of the
  loop has been played at this size. If the first one fails, the run stops
  until a session reads it.
- On 2026-12-18 (`../pause_a_20261218/README.md`) 16 games and a pass over 6
  of them ran at this size. Not read then: two networks of this size on the
  card at once, which a fifth of each round's games need; the whole runner;
  how long a round takes.
- What the trial finds can then be mended before self-play starts, whether
  that is at the stored games' end or earlier.

## What runs

`loop_trial.py`, started before the leg's match and outside any session:

1. A STOP once the leg's match has started, so that the legs' runner ends
   after it.
2. **One round of the simple loop,** by the chain's own command for step 7
   (`own_games` in `../large_network_20261204/chain_20261207.py`), in a
   folder of its own: 102 games against itself, 26 against a past self, the
   pass, one Adam step.
   - It starts from the network that played the leg's match (the 0.998
     average of the weights at step 9,000).
   - The past self is the average of step 8,000. In a real first round it
     would be the start network itself, and one network would be on the card.
   - The loop's match before round 1 is left out: the leg's match has just
     read the same network the same way.
3. **The loop's pass three more times on two games of that round:** waiting
   for the card at each launch, in the faster mode (no wait at a copy or a
   launch), and waiting at each launch again.
4. The pin moves to the commit the trial ran from, and the run starts again,
   whatever came of 2 and 3 (`scripts/move_pin.py`).

It steps aside for the user's programs as the run does. A STOP that someone
writes in the teaching's folder while it runs ends it, and the run stays
stopped.

**If the machine goes down,** the run starts by itself at the next sign-in,
from the commit it had, and there is no trial.

- During the leg's match, the program's STOP still stands. The script that
  the sign-in runs removes it, since the program that wrote it is gone, and
  the match goes on from its games.
- During the trial, no STOP stands, but `LEG_OPEN` does, as while a leg's
  launches do not wait. The teaching then waits at each launch until the
  cause is found.

## What is read, and what each outcome changes

1. **Does the round end by itself?** Every logged decision trained, the
   replay within its limit, a finite step, exit 0. If not, the cause is found
   and mended before step 7 starts.
2. **Does it fit on the card?** The most the loop's programs hold on the card
   at once, read every five seconds. The own games' level (how much the
   user's programs may hold before the loop steps aside) becomes 8,176 less
   that peak less 500 MB, rounded down to 100.
   - Expected: about 4,350 MB with two networks at once, so the 3,300 MB of
     today stand.
   - Under 3,000 MB the loop would stand aside for what is usually open on
     the machine (2,600 to 2,800 MB). The past self's games then need another
     form before step 7 starts.
   - A part in which the card holds within 150 MB of its 8,176 may have
     spilled into main memory: its peak is then a floor, and is said to be
     one.
3. **How long does a round take,** its waits for the user's programs left
   out? Expected: about 2 hours, 0.4 of them the games. At 2.4 hours or less
   a day holds 10 rounds and the estimate of five weeks to catch up with the
   small network stands (`../self_play_timing_20261222/README.md`). Over it,
   the estimate is written again.
4. **Is the faster mode's gradient the one the pass gives when it waits at
   each launch?** The mode's order test and the teaching's steps say yes; the
   loop's own pass was never compared.
   - **SAME:** the pass's sums are the same to the bit, and so is every
     parameter's gradient. Two kinds are let off, up to a thousandth of
     their size: those the two waiting takes do not repeat either, and the
     one row the card is known not to repeat (`encoder.end_turn_token`;
     `../pause_f_20261219/README.md`).
   - **OTHER:** anything else. The program writes `LAUNCH_WAIT` in the
     teaching's folder, which runs in the same mode, and both wait at each
     launch until the cause is found. `result.json` holds the two waiting
     takes' own difference too: where they do not repeat each other, the
     cause is not the mode.
5. **Read, deciding nothing:** the gradient's norm by group, the step's size,
   the win estimate's error on the round's games.
6. **Does every row's gradient repeat on the card?** (Added on 2026-12-25,
   when 36321705 came into the commit the trial runs from; item 18, change 1.)
   That merge gives the row of question 4 a fixed order (`../last_bit_20261224/
   README.md`). So the lists of parameters that differ (`compared` in
   `result.json`) should both be empty. The verdict of question 4 stays as it
   is.

**Nothing here is about strength.** One round moves a network too little for
a match to show.

## What it costs, and when it is cut

- About two and a half hours of the teaching (some 95 steps).
- Five hours by the clock at most: the round is then cut and the run starts
  again.
- Twenty minutes of waiting for the card on end cut it too (added on
  2026-12-25, 04:12).
  - The loop waits where the other programs hold 3,300 MB of the card, the
    teaching only where they hold 5,100 (4,200 from item 19 on). That night
    they held 3,723 MB: the trial would have waited its five hours, and the
    teaching would have stood for them.
  - A wait ends with ten quiet minutes, which count in the twenty. So a card
    taken for more than about ten minutes ends the trial.
  - This cut writes no `LAUNCH_WAIT`: no tool is at work while the loop
    waits. During the takes it shows in the program's log as an error
    (`ToolStopped`), and `result.json` then has no `takes`.
  - A session starts the trial again before a later leg's match, in a new
    folder.
- A display reset or a fault of the pass ends the trial as it would end the
  loop.
- After a start of the display driver the round goes on, its pass waiting at
  each launch. The three takes are then left out, and the round's time does
  not answer question 3.
- A reset, a fault and such a start write `LAUNCH_WAIT` for the teaching. So
  does a cut at five hours that falls in the round's pass, and a take of the
  pass that fails or is cut (after 30 minutes, where some 3 are expected).
- If the leg's match has no complete result, or the average did not play it,
  there is no trial at this leg's end: the run starts again at once.

## Result (2026-12-25, 20:13 to 22:08)

The answers to the six questions, in their order. The numbers are in
`result/result.json`.

1. **The round ended by itself,** with exit 0: 128 games, all decided, and
   one step. All 57,666 decisions of the 230 game-sides that learn were
   trained (the 26 of the past self are not), and the replay stood 7e-8 nats
   from the logged choices.
2. **It fits on the card. The own games' level becomes 3,000 MB,** where it
   was 3,300. The most held at once was 4,598 MB, with the two networks of
   the games against the past self. The pass held 3,774 and the games against
   itself 2,389. The other programs held 2,706 to 2,732, and nothing waited.
   - 8,176 - 4,598 - 500 = 3,078, just above the line under which the games
     would need another form. Item 20's change should take about 1,150 MB off
     the two servers.
   - The level goes into the chain with that item's readings, before step 7
     starts. (Read on 2026-12-26: 4,300 MB,
     `training/metrics/serve_memory_20261225/README.md`.)
3. **It took 1 hour 51 minutes:** 23 for the games, 87 for the pass (11.1
   decisions a second). With a match every 16 rounds that makes 12 to 13
   rounds a day. The estimate of five weeks was made for 10 to 12, so it
   stands.
4. **The faster mode's gradient is the waiting one's: SAME.** The sums and
   all 188 parameters agree to the bit. The takes needed 94, 71 and 95
   seconds.
5. **Read, deciding nothing:**

   | | this round | the small loop's rounds 1,028 to 1,040, mean |
   |---|---|---|
   | gradient norm | 76.4 | 52.6 |
   | of it the win estimate's head, the trunk | 74.6, 16.3 | 33.9, 38.0 |
   | the win estimate's error (cross-entropy) on the round's games | 0.451 | 0.389 (0.329 to 0.442) |

   The step is 0.121 long, a fresh optimizer's first: 154.5 of the 160
   million weights moved by the rate, 1e-5.
6. **Every row's gradient repeats.** No parameter differs in either
   comparison, the end-turn row included, which did not repeat before
   36321705. The other place that did not repeat needs a time step of more
   than 3,072 tokens. The two games' largest had 2,135, so it is not tested
   here.

Then the pin moved to 3babd82c, and the run started again at 22:08:20. Its
first step was logged at 22:09:18.

## Files

| File | What it is |
|---|---|
| `loop_trial.py` | the whole trial, from the STOP to the run's restart |
| `result/` | written after it: `result.json`, the loop's `runner.log` and `progress.jsonl` |
