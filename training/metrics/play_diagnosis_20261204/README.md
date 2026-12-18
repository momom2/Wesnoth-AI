# Readings behind the diagnosis of 2026-12-04

The user watched a self-play game of the simple loop's network after round
1024 and listed six weaknesses ("The run is stopped since 2026-12-04", in
`docs/status.md` until 2026-12-16 and since in
`docs/archive/status_one_paragraph_20261216.md`). These readings were taken to check, for each, whether a
training incentive or a missing input may be behind it. They read the
stored games of rounds 1026 and 1027 and the checkpoint of round 1024,
after the run had stopped; and, read on 2026-12-18, the self games of
rounds 1028 to 1040 and the networks saved at rounds 0 to 1039 ("A later
reading", "The order of the options"). Nothing was trained and nothing was
changed. All on the CPU.

| File | What it holds |
|---|---|
| `sampled_play_and_weights.py`, `..._round_1027.json`, `.txt` | Round 1027's 102 self games (204 game-sides, 54,168 decisions): the law's entropy, the probability of the action sampled and the shares under 10% and 2%, by kind of action; the training weight at λ = 0.99 and the result less the estimate, by kind; the estimate against the result by the difference in villages. Errors here treat decisions as independent |
| `weights_by_part_and_calibration.py`, `..._round_1027.json`, `.txt` | The same games with errors clustered by game: the weights by kind and part of the game (turns 1 to 3, 4 to 8, 9 on), the estimate's change to the side's next decision, the estimate against the result by its own size, and by the village lead inside each band |
| `advancement_choices.py`, `..._rounds_1026_1027.txt`, `..._rounds_1028_1040.txt`, `advancement_choices_by_round_1028_1040.txt` | The 183 advancement choices of the 204 self games of rounds 1026 and 1027, and (read 2026-12-18) the 1,031 of the 1,326 self games of rounds 1028 to 1040, the first rounds played with the options shown as the units they would become, pooled and round by round: the law's entropy against a uniform pick |
| `advancement_order_test.py`, `.txt` | (2026-12-18) The twelve near-certain advancement choices of rounds 1026 to 1040 and the other choices of their game-sides, replayed with the memory through the saved network nearest each player: the law with the options listed the other way round at the source (the encoding checked to be the original with its option rows reversed), with the options' type ids swapped, from the initial memory, and with each unit's token taken out in turn; the same positions read by networks saved from round 0 to round 1039; every choice of rounds 1026 to 1040 by unit line; four game-sides each of rounds 1028 and 1040 read by the networks that played them |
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
  −11.7 and differ by 0.01 to 0.21 within a choice. (These eight positions
  are near-uniform choices; at a few others the scores are far apart,
  "The order of the options" below.)

## A later reading (2026-12-18)

- **The advancement choice is still a uniform pick with the new rows.**
  Rounds 1028 to 1040 were played with each option shown as the unit it
  would become (unit rows of version 3, 0.39.0), by the networks of round
  1027 (widened) to round 1039. Over their 765 choices between two types
  the law's entropy is 0.68 (a uniform pick: 0.69), over 266 among three
  1.09 (1.10); the types taken split 359 and 406, and 95, 82 and 89.
- **Round by round it reads the same**
  (`advancement_choices_by_round_1028_1040.txt`). In each round's games
  the mean entropy is 0.67 to 0.69 over the choices between two types (38
  to 79 a round) and 1.04 to 1.10 over those among three (15 to 35):
  0.69 and 1.10 in round 1028's games, played before any step on the new
  rows, and 0.69 and 1.07 in round 1040's, after 12.
- **What it does not show: whether the loop is slowly learning a
  preference** (at 1e-5 a step the new column's weights move by at most
  about 4e-4 in 13 steps, `docs/simple_loop_prereg_20261117.md`,
  departure 13), or whether one type would win more games. It does show
  that none has been learned yet: the choice is near uniform after 419
  rounds with it on the old rows (rounds 1026 and 1027 above) and after
  0 to 12 steps on the new, and its few sure choices favour a type the
  loop's starting network already favoured (next section).
- **Twelve choices are near-certain, and all twelve favour the type listed
  last.** Of the 1,214 choices of rounds 1026 to 1040, 12 have an entropy
  under 0.35 nats (2 in rounds 1026 and 1027, 10 after). They are not an
  effect of the order (next section).

Read with

    python training/metrics/play_diagnosis_20261204/advancement_choices.py \
        <simple_loop>/round_1028/games_self ... <simple_loop>/round_1040/games_self

(the thirteen folders in order; one folder for one round's line), on the
CPU at Idle priority, a few seconds. Run over rounds 1026 and 1027's
folders it reproduces `advancement_choices_rounds_1026_1027.txt` exactly.

## The order of the options (2026-12-18)

- **A choice follows the option's type, never its place in the list.**
  The twelve near-certain choices and the ten others of their game-sides
  were replayed, the memory carried as the player carried it, through the
  saved network nearest each player (1 to 6 steps from it; none of the
  players' own networks is saved). The replayed laws match the logged ones
  (the near-certain entropies within 0.02 nats; 0.0035 to 0.020 nats a
  decision between the logged and replayed log probabilities, against
  0.0010 to 0.0025 for the networks that played rounds 1028 and 1040).
  Then each position was rebuilt with the options listed the other way
  round at the source: the waiting unit's pick-advance list reversed, so
  the core builds the option rows, the masks and the choice's index in
  that order. The script checks, at every choice, that the encoding and
  the masks so built are the original's with the option rows reversed,
  field by field, and nothing else changed. Every type kept its
  probability, to 8e-7 at most over the 22 choices (and 6e-7 over the
  ten choices of four game-sides each of rounds 1028 and 1040, read by
  their own networks). Nothing carries an option's place:
  - an option is a recruit-stream token, the sum of its type's, its
    side's, its hex's and its row's embeddings
    (`wesnoth_ai/encoder.py:1246-1252`, called for the options at
    `:1393-1394` on the staged path the replay takes; `encode_from_raw`
    builds the same sum for one state at `:1102-1108`);
  - every option token gets the same kind vector, in the padded trunk the
    replay on the CPU runs (`wesnoth_ai/model.py:646-652`) as in the
    packed one (`:852`), and the layers are a plain
    `nn.TransformerEncoder` (`:161-174`), which has no position term;
  - each option's row is built from its own copy of the position
    (`rust/wesnoth_core/src/core_parity.rs:362-388`).

  So the law is a function of the set of options whatever the network's
  weights: no training could make it prefer a place in the list.
- **The type's embedding carries the preference.** With the type ids
  swapped between the options and the rest of the rows left in place, the
  preference moves with the type id in 11 of the 12 (in the twelfth, a
  Spearman's at round 1031, it stays mostly with the rest of the
  Javelineer's row). The memory does not make it: from the initial memory
  the same type is favoured in all 12, at 0.785 to 1.000.
- **The board sets how large it is.** One unit line in one game reads
  near-uniform at one choice and near-certain at another: side 2's Elvish
  Fighters in `game_s1028_s1028b_s1_101029000` give the Hero 0.52 at
  command 579 and 0.999 at 633. The two Fighters' option rows differ only
  in the unit's own traits, hit points and experience and its hex's
  defence, and they stand elsewhere on a later board; the options' scores
  go from −10.26 and −10.19 to −2.89 and +4.00. There no single unit
  makes the gap: taking each unit's token out of the position in turn
  moves it by 2.5 nats at most of its 6.9 (the waiting Fighter's own
  token). Only the token goes: the other units' rows still carry what
  that unit does to them (the lines of their attack windows that face it,
  for one), so this reads the token's part, not the unit's. What on the board sets
  the gap differs from choice to choice:
  - At five of the 12 one token holds 74% of it or more: an own Swordsman
    next to the round-1031 Spearman (without it the gap is 0.2 nats, not
    3.5), an own Spearman next to the round-1032 one (0.2, not 3.6), a
    petrified Giant Scorpion 28 hexes from the round-1033 Saurian Augur
    (1.0, not 5.7), an enemy Drake Burner two hexes from the round-1033
    Skeleton, and the round-1036 Red Mage's own token. The Scorpion is
    one of the statues of side 3 on Thousand Stings Garrison
    (`wesnoth_src/data/multiplayer/scenarios/2p_Thousand_Stings_Garrison.cfg:83-101`,
    petrified by its `UNIT_PETRIFY` macro at `:5-17`; this one is `:166`,
    at 28,19 in Wesnoth's coordinates), which the network reads as
    scenery, not as the enemy's.
  - At six no one token holds more than 37% of it.
  - At the twelfth (round 1027's Fighter) the six largest changes all
    widen it.
  - At three of the 12 one token, taken out, widens the gap by more than
    the whole gap: four do it at round 1027's Fighter (the largest the
    waiting Fighter's own token, by 4.5 nats on a gap of 2.9), two at
    round 1033's Skeleton (the same statue by 2.9 on 2.1, an own Walking
    Corpse by 2.5) and one at round 1036's Red Mage (an own Spearman, 4.1
    on 2.9). There the board pulls both ways, each pull larger than the
    gap that is left.

  Units of an option's own type move it by 1.2 nats at most, but for that
  Swordsman.
- **The favoured type is already favoured at round 0, and the loop made
  it surer at most of the 12, mostly before the choice was trained.**
  Read from the initial memory, the loop's start (round 0, the network
  `config.json`'s `start_sha256` names) favours the same type at all 12
  positions: the last-listed type at 0.67 to 1.00 at eleven, and at 0.53
  among three types at the twelfth. In rounds 0 to 608 a unit that
  levelled up took the first type listed, so the choice itself was not
  trained, yet the probability rose then at most of them: the round-1032
  Spearman's from 0.71 to 0.96 by round 608, the round-1026 Skeleton's
  from 0.84 to 0.93, the round-1034 Fighter's from 0.87 to 0.96, the
  round-1030 Skeleton's from 0.73 to 0.83. Those rises came from the
  training of other decisions: an option's token shares its type
  embedding, its row projection and the trunk with the units' and the
  recruits' (`wesnoth_ai/encoder.py:1246-1252`), and the value head
  trains on the trunk's output detached
  (`docs/simple_loop_prereg_20261117.md`, step 2), so in those rounds
  only the policy's training on the side's other decisions moved them.
  The round-1031 Spearman's rose mostly after the choice came in (0.63 at
  round 608, 0.85 at round 800), and the rows of version 3 took round
  1033's Saurian Augur from 0.77 to 1.00 at the widening, before any step
  on them. A few stayed about where they began (the round-1033 Skeleton's
  0.98 to 0.97, the round-1037 Fighter's 1.00) or wandered back (the
  round-1036 Red Mage's 0.93, 0.81 at round 912, 0.95 at round 1039).
- **And the network does not favour the last-listed type in general.** By
  unit line over the 1,214 choices, the mean probability of the second of
  two types is 0.482 for the Saurian Augur (331 choices), 0.529 for the
  Elvish Fighter (320), 0.471 for the Elvish Archer (38), 0.529 for the
  Ghost (34), 0.535 for the Mage (11), and 0.496 to 0.507 for the
  Skeleton, the Wolf Rider, the Goblin Spearman, the Drake Clasher and the
  Drake Burner (11 to 58 each). The twelve near-certain choices fall in
  five unit lines, each line's for one type: five Elvish Fighters for the
  Hero, three Skeletons for the Deathblade, two Spearmen for the
  Javelineer, a Saurian Augur for the Soothsayer and a Red Mage for the
  Silver Mage. That all twelve favour the last-listed type is about a
  1-in-48 chance counted by unit line, and about 1e-4 counted by choice.
  The lines' means do not show one favourite a line (the Skeleton's
  0.500 over 58 choices against its three sure Deathblades; the Saurian
  Augur's 0.482, toward the first-listed Oracle, against its one sure
  Soothsayer), so the right figure lies between the two. Either way the
  order is not the cause: the law is a function of the set of options
  (above). The last-listed pattern is chance, or some property of those
  types.

Why the network favours those five types where it does is not found. It
is a property of its scores, present at the loop's start and sharpened
since mostly through the training of other decisions, and not of the
encoding or the masks; nothing here calls for a change to either. Read
with

    python training/metrics/play_diagnosis_20261204/advancement_order_test.py <simple_loop> --only near
    python training/metrics/play_diagnosis_20261204/advancement_order_test.py <simple_loop> --only history
    python training/metrics/play_diagnosis_20261204/advancement_order_test.py <simple_loop> --only lines
    python training/metrics/play_diagnosis_20261204/advancement_order_test.py <simple_loop> --only exact

(`advancement_order_test.txt` holds the four outputs in that order, the
last with `--exact-sides 4`, its default), on the CPU at Idle priority with
4 threads beside the larger network's teaching: about 10 minutes each for
`near` and `exact`, 1 or 2 for the other two.
