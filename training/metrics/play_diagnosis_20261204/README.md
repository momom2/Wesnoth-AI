# Readings behind the diagnosis of 2026-12-04

The user watched a self-play game of the simple loop's network after round
1024 and listed six weaknesses ("The run is stopped since 2026-12-04", in
`docs/status.md` until 2026-12-16 and since in
`docs/archive/status_one_paragraph_20261216.md`). These readings were taken to check, for each, whether a
training incentive or a missing input may be behind it. They read the
stored games of rounds 1026 and 1027 and the checkpoint of round 1024;
nothing was trained and nothing was changed. All on the CPU, after the run
had stopped.

| File | What it holds |
|---|---|
| `sampled_play_and_weights.py`, `..._round_1027.json`, `.txt` | Round 1027's 102 self games (204 game-sides, 54,168 decisions): the law's entropy, the probability of the action sampled and the shares under 10% and 2%, by kind of action; the training weight at λ = 0.99 and the result less the estimate, by kind; the estimate against the result by the difference in villages. Errors here treat decisions as independent |
| `weights_by_part_and_calibration.py`, `..._round_1027.json`, `.txt` | The same games with errors clustered by game: the weights by kind and part of the game (turns 1 to 3, 4 to 8, 9 on), the estimate's change to the side's next decision, the estimate against the result by its own size, and by the village lead inside each band |
| `advancement_choices.py`, `..._rounds_1026_1027.txt`, `..._rounds_1028_1040.txt` | The 183 advancement choices of the 204 self games of rounds 1026 and 1027, and (read 2026-12-18) the 1,031 of the 1,326 self games of rounds 1028 to 1040, the first rounds played with the options shown as the units they would become: the law's entropy against a uniform pick |
| `advancement_scores.py`, `..._round_1024.txt` | Round 1024's network on eight stored positions where a unit waits to advance: each option's type row, actor logit and probability, and how far apart the options' input tokens are (the memory starts empty here, unlike in the game) |

## What they read

- **Sampled play.** The mean probability of the action sampled is 0.64;
  8.0% of the actions played had under 10% and 2.1% under 2%. Moves that
  take no village and recruits are the loosest (11.0% and 11.5% under 10%),
  attacks and end of turn the tightest (2.8% and 1.4%). A game-side makes
  about 265 decisions, so about 21 of its actions are ones the network gave
  under 10%.
- **The estimate is right for its size.** Where it reads +0.39 on average
  the result is +0.44 ± 0.06; +0.92, +0.94 ± 0.02; −0.39, −0.38 ± 0.06;
  −0.88, −0.91 ± 0.03.
- **It does not overrate a village lead.** Toward the side with two or more
  villages more, the result less the estimate is +0.046 ± 0.035 over every
  position and +0.078 ± 0.076 where the estimate is under 0.6 either way.
- **It rises as a side acts and falls back when the turn passes.** To the
  side's next decision the estimate changes by +0.027 ± 0.002 after a move
  that takes a village, +0.005 ± 0.001 after another move, +0.006 ± 0.002
  after a recruit, −0.012 ± 0.001 after an attack and −0.048 ± 0.005 after
  the end of the turn (−0.13 ± 0.01 in turns 1 to 3).
- **The weights by kind of action** (λ = 0.99): a move that takes a village
  +0.025 ± 0.004, another move +0.004 ± 0.003, an attack −0.005 ± 0.005, a
  recruit +0.002 ± 0.005, the end of the turn −0.016 ± 0.003, an
  advancement +0.076 ± 0.035. A mean by kind mixes what the action did with
  where it was available, so it does not by itself show a push toward an
  action.
- **An advancement is counted once it has happened.** The estimate rises by
  +0.066 ± 0.014 from the decision where a unit waits to advance to the
  next.
- **The advancement choice is a uniform pick.** With two options the law's
  entropy is 0.68 (a uniform pick: 0.69) over 128 choices, with three 1.10
  (1.10) over 55; the types taken split 60 and 68, and 16, 19 and 20.
- **The options are told apart in the input and not in the score.** Each
  option has its own type row and its tokens differ by 26 to 31 (their
  norms are about 40), while the actor logits of the options are −10.0 to
  −11.7 and differ by 0.01 to 0.21 within a choice.

## A later reading (2026-12-18)

- **The advancement choice is still a uniform pick with the new rows.**
  Rounds 1028 to 1040 were played with each option shown as the unit it
  would become (unit rows of version 3, 0.39.0), by the networks of round
  1027 (widened) to round 1039. Over their 765 choices between two types
  the law's entropy is 0.68 (a uniform pick: 0.69), over 266 among three
  1.09 (1.10); the types taken split 359 and 406, and 95, 82 and 89. It
  reads whether the options' scores moved apart, not whether the choice
  is learned: at 1e-5 a step the new column's weights move by at most
  about 4e-4 in 13 steps, and 12 steps are behind these games
  (`docs/simple_loop_prereg_20261117.md`, departure 13). Read with

      python training/metrics/play_diagnosis_20261204/advancement_choices.py \
          <simple_loop>/round_1028/games_self ... <simple_loop>/round_1040/games_self

  (the thirteen folders in order), on the CPU at Idle priority, a few
  seconds. Run over rounds 1026 and 1027's folders it reproduces
  `advancement_choices_rounds_1026_1027.txt` exactly.
