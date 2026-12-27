# A departure, in draft: the value's head is taught the odds

**Not in effect.** It is step 1 of the proposal in `README.md` and waits for
the user's word. On their yes, the session that owns the run copies it into
`docs/large_network_prereg_20261204.md` as its next item, with the date, the step
and the pin, before the stop. Written on 2026-12-23.

## What changes

- The chain's own list of the teaching's arguments gains `--value-odds`
  (branch `feature/teach-value-odds-on`: that line, the test that follows
  the list down to the tool, and the option's code).
- The value's head then learns, at each decision, the odds the player logged
  there, not the game's result. The gradient stops at the head, as today.
- What teaches the moves is the same to the bit
  (`tests/test_pg_value_lesson.py`).
- **What the log says from then on:** each step's row holds `value_odds:
  true`. Its `value_ce` is against the odds and does not compare with the
  rows before. Its `value_se` stays the error against the results, and so do
  the probe's and the averages' readings.

## The stop

- **When:** a stop of its own. Never while a leg's match plays, and not
  within 100 steps of a leg's end.
- **The pin:** `main` at the merge of that branch, with a green CI run of
  its own. Read what differs from e054acd3, the run's code since step 7,052,
  on the day. On 2026-12-23 the code folders between 8727e953 and it differ in
  the option's files (`tools/pg_teach.py`, `tools/pg_game_pass.py`,
  `wesnoth_ai/model.py`, `wesnoth_ai/pg_loss.py`), their tests, comments in
  three runners and the version, and in what item 17's change 2 brings (the
  average plays the legs' matches). Read again on the day.
- **Before it:** the chain's test at the pin passes in CI. It hands the
  chain's real list to the tool's real parser, so an argument the tool would
  refuse is found there. In the run, a refused argument would end the tool
  with exit 2, which reads as an ordinary stop.
- **The fallback:** the stop, the checkout and the start are one program's
  work, outside any session (`move_pin.py`, beside the run's tools). It puts
  the old pin back where the new one takes no step.
- **After it:** the first step's row names the lesson. The first 20 steps'
  time a decision stands within the spread of the 200 before.

## The number that decides, and the way back

As in the README's proposal, step 1: the pace of the 0.998 average of the
weights kept at a leg's end, on the first 56 game-sides. The forecast, the
line, the second look and the undoing are written there.

- **Its base is read before the stop** and written into the departure: the
  0.998 average kept at the last leg's end before it. Step 10,000's, read
  on 2026-12-27, is **0.773 ± 0.022** (`pace_base_10000.txt`). It is the base
  if the stop comes before step 11,000.
- **Kill criteria.** The head's lesson does not touch the moves, so any of
  these is a bug. The pin goes back at once and the cause is read:
  - the 0.99 average's KL on the probe rises by more than 0.02 from one
    reading to the next (it fell at each of the thirteen from step 5,400 to
    8,000, by 0.0003 to 0.016, 200 steps apart; from step 9,001 on they are
    500 apart);
  - a step's row in the log does not hold `value_odds: true`.

  Otherwise the run's own guards stand.
- **Going back** is a checkout of the pin before it at a stop. The option is
  in the log's rows and in no state the tool saves, so the state goes on as
  it is.
- **What stands:** departure 15's averages and its rule (its statistic is the
  moves' KL), departure 16's mode, the levels of the card, `LAUNCH_WAIT`'s
  rules.

## Not shown before it runs

- The lesson on the card. The tests are on the CPU.
- The gain in the run, where the rows move under the head (the README's
  "What the first step could give" says what the simulation leaves out).
