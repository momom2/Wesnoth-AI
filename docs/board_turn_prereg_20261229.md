# Both sides play the board from the same end (registered 2026-12-29)

## The question

The encoder takes the side to move as its frame for what is ours and what is theirs, but not for where things are: the rows carry the
map's own coordinates, and the network reads them through one table for the columns and one for the rows. Most boards for two look
the same from either end. Turned by half a circle, or mirrored, the board comes to lie on itself with one start on the other. So
the first side and the second play the same game from two ends, and nothing tells the network so. Programs for other board games lay the board
for the player to move (AlphaZero: "The board is oriented to the perspective of the current player", https://arxiv.org/abs/1712.01815).

`wesnoth_ai/board_turn.py` finds the turn or the mirror by the terrain alone. **16 of the pool's 21 boards have one** (66% to 100% of
their hexes fall on one of the same terrain; on 14 the second side's start falls on the first's hex, on two beside it). The
other five have none (at most 60%).

## What was read first (2026-12-29, 13:58 to 14:06)

`../training/metrics/board_turn_20261229/two_ways.py`, on round 20's network of the small network's line and the second side's decisions in
four games of each board, as they lie and laid as the first side sees them:

- **It plays the two ends differently:** a KL of 1.23 nats a decision on the 16 boards (11,937 decisions), more than the entropy of its laws
  (0.7). Naming the side to move as side 1 changes little (0.006), on the board as it lies and on the board turned alike.
- **It learns them apart:** the gradient of the same move at the same position from the two ends has an overlap of **0.11** in the metric
  of the steps (1: the same lesson; the renamed side alone: 0.97). So nearly all that a game teaches about one end is lost on the other.

| board | decisions | KL, turned |
|---|---|---|
| Arcanclave Citadel | 1475 | 3.02 |
| Howling Ghost Badlands | 533 | 1.42 |
| thousand stings garrison | 424 | 1.38 |
| Tombs of Kesorak | 641 | 1.19 |
| Aethermaw | 429 | 1.13 |
| Clearing Gushes | 1182 | 1.10 |
| Hellhole | 783 | 1.08 |
| The Freelands | 828 | 1.08 |
| Sablestone Delta | 353 | 1.02 |
| The Walls of Pyrennis | 724 | 0.97 |
| Basilisk | 649 | 0.89 |
| Weldyn Channel | 848 | 0.83 |
| Hamlets | 721 | 0.83 |
| Swamp of Dread | 595 | 0.82 |
| Den of Onis | 921 | 0.69 |
| Fallenstar Lake | 831 | 0.69 |

Part of the KL is no fault: which of several units moves first is a convention, and the two ends may keep different ones.

## What is done

The checkpoint's `unit_row_version` 4: the second side's rows (hexes, units, recruits, sightings) carry the places they have on the board
laid as the first side sees it. Everything else stays, and so do the weights: the network then plays the second side as it plays the first. Distances and neighbours do not
change under a turn, legality and actions go by row, and the five boards without a turn are seen as before. Older checkpoints read what they read.

## What it should bring

On the 16 boards both sides' decisions then teach one policy. The signal a nat is the same and the noise falls to about (1 + 0.11)/2 of what it was,
over the whole pool to two thirds. In the balance model of the survey that counts like 1.5 times the rounds, some 15 Elo over a run, without a second of
the card's time. The larger network gains the same way, in its teaching too.

## What decides

1. **The same weights in the new view against themselves in the old,** both sampling, 1,600 games, seeds from 945,000 (written at 14:06, before it runs). Nothing has been learnt for it, so I
   expect 0 ± 8. Under -25 the network is not taken over as it is. Over that the small network's line goes on in the new view.
2. The line itself, registered below before it starts.

## The match of the same weights in the two views (14:17 to 14:26)

The new view 761 of 1,600: -17.0 ± 8.7 Elo, and **-16.1 ± 7.9** with the luck of the dice and the seeds taken out. That is over -25: the line goes on in the new view.
As the first side the two are the same player. On the boards that are turned the first side won 333 of 601 games against the old view's second side (+38 ± 14 for moving first) and 385 of 628 against the new
view's (+80 ± 14): **the way the network has learnt for the second side is worth 42 ± 20 Elo more there than its way for the first side played from the other end.** The input that names the side to move is there for the
network to learn such a difference; so far it hardly uses it.

## The line in the new view (registered at 14:34, before its first round)

- **Start:** round 20's network of the small network's line with round 21's step, a KL of 0.0114, in the new view. Folder `small_ends`, code of `exp/board-turn` once its CI is green, leg program `small_ends_leg.py`.
- **Settings** (changed at 14:49, before the start, by the reading of departure 12 of `small_main_prereg_20261229.md`: the critic's lesson strays): both sides' estimates at λ 0.95, no critic. 1,000 games a round of which 200 against a past self, a draw of 0.7 of
  the turns' work, games ended at an estimate of 0.9 but for a fifth, a natural step with four products, its metric begun from the last 40 rounds' gradients. **A KL of 0.0055 a round**: this lesson's steps had 16.6 ± 2.5 Elo a root nat with 500 games in the old view; twice the
  games with the draw make it 22, half as much signal again 27, and (27/364)² is 0.0055, for 1.0 Elo a round of some 710 s. It loses little if the slope is 22 or 36.
- **What decides**
  1. *Do the two ends teach each other?* After round 10: what a step gains a root nat by the other rounds' gradients. Without a gain from the view I expect 22 ± 4, with it 27 ± 4. Ten rounds may not tell; the signal that two rounds share is read again at round 20.
  2. *Does it gain?* After round 20: 1,600 games against its start, both sampling, seeds from 980,000. My forecast is +20 ± 9. Under 0 the line stops and the cause is looked for; from 0 to +9 1,600 more are played from 985,000, and it stops under +6 for the 3,200.
  3. A match against the reference every 16 rounds, 800 games. Two in a row more than three standard errors under the first end the line.
  4. The evening of December 30: the last network plays 3,200 games against the reference by sampling and 800 at the reference's decode, the bar of +212 as registered for the small network.
- **What is not controlled for:** no line goes on beside it in the old view. The comparison is with that line's own rounds.

### Changed before the first round (15:47; the line was started at 15:42 with the match of its start)

Round 20's network gained 42 ± 8 Elo against its start and nothing against the reference (`docs/small_main_prereg_20261229.md`, "Round 20's network against other players"). The old loop, whose opponents were its whole past, had no such gap. So:

- **The opponents are the network's whole past, in half of the games.** The pool begins with 74 networks: the simple loop's own pool from its first network to round 1008, and the snapshots of the turn form's lines. One of them, drawn uniformly, plays 500 of a round's 1,000 games. Rounds 1024 and 1040 and
  the reference stay out: they are matched against. This departs from the user's fifth (2026-11-17, "Let's for a 80/20 mix of present/past play"), because what failed is the very thing past selves are there for; it costs a sixth of the learner's sides. The reference is a little less of a stranger than it was:
  the first networks of the pool have most of its weights.
- **A KL of 0.0045 a round,** not 0.0055: 1,500 learner's sides a round in place of 1,800 make the slope that I expect with the view's gain 24.6 Elo a root nat.
- **1,600 games in each match against the reference,** not 800, since these decide now. The first 800 have the seeds of the earlier matches.
- **What decides,** in place of 2 and 3:
  2. *Does it gain in direct play?* After round 20, as registered. A gain there is needed and no longer enough.
  3. *Does the gain carry over?* The matches after rounds 16, 32 and 48 against the one at the start, on the same seeds (± 1.2 points of the games, about 12 Elo). A gain of 0.7 Elo a round that carries over as the old loop's did would read about +10, +20 and +30. If the network is ahead of its start by
     more than 20 Elo in direct play and not above its first match against the reference after round 48, the line stops and the opponents were not the cause. Two matches in a row more than three standard errors under the first still end it.
- **What is not controlled for:** against the last line three things change at once, the view, the opponents and the critic. If the gain carries over, the matches do not say which did it. The view has its own reading (1), the critic had its own (departure 12).
- *Tried first:* the simple loop's networks of rounds 0, 560 and 624 play beside this one from the same code (16 games each: 14, 8 and 7 won).

### Departure 1 (written at 19:10, before round 17's pass): the pass learns from every turn again

- **What was wrong, my doing.** The pass learned from a weighted draw of about 0.7 of the turns, each drawn turn counting one over its chance (`docs/small_main_prereg_20261229.md`, departure 4). What a turn hands back to earlier ones through the memory was multiplied by the same weights,
  turn after turn, so that it is right on average. Along a run of drawn turns the weights multiply. In most games the run is soon cut; in a rare one it counts thousands of times. In round 11 one game-side's part counted 17,000 times over 18 turns.
- **How it shows** (`training/metrics/turn_draw_20261228/chain_weights.py`, `result/chains_small_ends.txt`). Over rounds 1 to 15 the size of the gradient in the memory's write follows the root mean square of these products, made again from each round's own draw: 0.93 is the correlation of their logarithms, 0.86 for
  the memory's first state. In round 11 the trunk's gradient was 16.0, against 6.5 to 7.2 in the quiet rounds.
- **What it cost.** The gradient's size in the step's own metric, alike from round to round if only the usual noise is in it, read 1.3 to 1.6 in ten of the 15 rounds and 2.0, 2.2, 4.1, 2.1 and 2.9 in rounds 9, 10, 11, 13 and 14. A step has a fixed length, so what is noise in it is missing from the lesson: by these
  numbers the steps were worth 0.76 of what they could have been, in rounds 9 to 15 0.59.
- **The change:** `--turn-share 1` from round 17's pass on. Nothing else. The draw saved a seventh of a round's time for a ninth more noise in the turns' own part, so it was worth about 5%; that is not worth a second estimator for the memory's part.
- **What I expect:** the gradient's size in the metric at 1.1 to 1.3 in every round, the memory's write at 0.1 to 0.2, a pass of 480 to 530 s in place of 360 to 400 s, a round of 14 to 15 minutes. If the size still jumps, something else does it, and that is looked for before round 32.
- The match after round 16 is of a network whose 16 steps all had this noise. The rules stay as they are.

### Departure 2 (written at 19:31, before round 18's pass): in games against a past self the estimates know the opponent

- **What was wrong.** At λ = 0.95 a decision's lesson is how the win estimates change over the next twenty or so decisions of its side. The estimates are taught mostly on games between equals and know nothing of the opponent. In the 7,500 games of rounds 1 to 15 against past selves the network won 65%, and where the
  estimates called a game even it won 0.18 more often than they say in its first four turns, 0.12 in turns 5 to 7 and 0.04 to 0.07 later; against itself they are right there within 0.04 (`training/metrics/opponent_edge_20261229/`). So an even gamble cost nothing by the lesson, although it throws a favourite's
  chances away. The past selves are half of the games because a favourite has to learn to take the sure win ("The quick win", `docs/small_main_prereg_20261229.md`), and that is what their lesson left out. The old loop learned at λ = 1 and 0.99, where the results themselves reach most decisions.
- **The change:** `--opponent-edge` (branch `exp/board-turn`, 99fbfb95). From a round's games against its past self the pass reads one number, by how much the network is the better one, in log-odds at the game's start; exp(-t / 9) of it is left at turn t. The estimates of those games are moved by it, and nothing in games
  against itself. In the games of rounds 1 to 15 it takes the log loss of the estimates from 0.526 to 0.477 a game, read by the half of the games that did not fit it.
- **What it does to the lesson there:** the weights' mean square falls by 11%, their mean from +0.034 to -0.010, and over a lost game they sum to -25 to -27 in place of -18 to -20, over a won one to +11 to +12 in place of +19 to +20.
- *The user's word:* on 2026-11-17 the estimate lost a coefficient that was fitted in every round. This is a number read in every round again, for another purpose: it says who the opponent is. A value head that is told the opponent would learn it by itself; it comes in this one's place if the reading holds.
- **What I expect:** the share of all games against the reference won by turn 12 stays or falls (31.5% after round 16), the later wins rise (45.5%), and the match after round 32 reads about 25 Elo over the start's in place of 20.
- *Not told apart:* this comes one round after departure 1. Each has a reading of its own (the gradient's size in the metric; the estimates' error against past selves), but the matches read both together.

## Results

- **The start's match** (15:42 to 15:56): round 21's network in the new view wins 1,215 of 1,600 games against the reference, **+199.5 ± 10.2 Elo**, 32.6 ± 1.2% of all games by turn 12 (`training/metrics/small_main_20261229/where_won.py`).
- *A false start, mine:* round 1 failed after its games, at 16:00: the gradients that its metric begins from lay in their folder without their readings. Laid beside them, the line went on at 16:01 from the games played.
- **After round 16** (19:30): 1,233 of 1,600 against the reference, **+210.4 ± 10.3 Elo**; on the start's seeds +1.1 ± 1.2 points, about 11 ± 12 Elo, where +10 was expected. Of all games 31.5 ± 1.2% are won by turn 12 (32.6 at the start), 32.5 in turns 13 to 18 (29.8), 13.0 later (13.6); lost after turn 18 13.9 (15.1). The
  drift to the quick kill has stopped; whether it turns, one match cannot say.
- **The two departures are in.** Round 17's pass learned from every turn: 492 s, the memory write's gradient 0.12 (0.25 to 2.20 in the five rounds before), the gradient's
  size in the metric 1.48. Round 18's knew its opponent (an edge of 1.30 in log-odds): memory write 0.13, the weights' mean square 0.0431 against 0.0471, the size 1.65. The size was to be 1.1 to 1.3; it is as in the quiet rounds before, 1.26 to 1.65, so what the
  draw cost was its bad rounds (2.0 to 4.1 in five of rounds 9 to 14) and little in the others.
- *Rule 1, too early:* by the gradients of the other rounds a step of rounds 1 to 15 gains 9 ± 13 Elo a root nat (17 before, 25 expected). It is read again after round 20.
- **After round 20** (20:44): 797 of 1,600 against its start, both sampling, **-1.3 ± 8.7 Elo**, and +0.7 ± 7.9 with the luck of the dice taken out; +20 ± 9 was the forecast. **Rule 2: under 0 the line stops and the cause is looked for.** It stopped at 20:59, after
  round 21's step.
- *Rule 1, after 20 rounds:* by the gradients of the other rounds a step gains **12.1 ± 8.3 Elo a root nat**, where 24.6 was expected. The two agree: at 12 a step of a KL of 0.0045 gains 0.8 Elo, and at 182 Elo a nat its noise costs 0.8.

### The cause, as far as it is known

- *Two flaws of the lesson*, mended from rounds 17 and 18 on (departures 1 and 2). The draw of the turns took about a quarter of the steps' worth, by the gradient's size in the metric; the estimates that took a past self for an equal bent the lesson in a third of the learner's sides, by how much is not known.
- *Half of the games against past selves:* a sixth fewer sides that learn, and a third of those did not play an equal.
- *The view:* the same weights play 16 ± 8 Elo worse in the new view, and nothing here shows that they learn faster in it.
- *Steps too long for what the lesson told.* At 12 the best KL is 0.0011, at 20 it is 0.0030.
- *Chance:* had the slope been 20, the line would have gained 10, 1.3 standard errors above what the games said.

None of these is shown to be the cause.

## The same weights in the old view (registered at 21:05, before its first game)

What this line changed is taken back where nothing speaks for it, and what was mended stays. If the lesson as it is now teaches, it should show here.

- **Start:** the same weights as this line's, in the old view (round 21's network of `small_main_prereg_20261229.md`). Folder `small_fifth`, code 99fbfb95 as before, leg program `line_leg.py`.
- **Settings:** the lesson as mended: both sides' estimates at λ 0.95, no critic, every turn, the opponent's edge in games against a past self. 1,000 games a round, **200 against a past self, the user's fifth again**, drawn from the whole past (75 networks). Games end at an estimate of 0.9 but for a fifth. A
  natural step with four products, its metric begun from the same 40 gradients, and **a KL of 0.003**: between slopes of 12 and 24 Elo a root nat it loses at most 0.1 Elo a round against the best length.
- **What decides.** After round 32: 1,600 games against its start, both sampling, seeds from 955,000. With a slope of 20 ± 5 it gains 0.55 ± 0.27 Elo a round: **my forecast is +18 ± 9.**
  - *At +9 or more* the lesson teaches: the line goes on as long as the card is not needed elsewhere, and the larger network's own games begin with these settings, in the old view.
  - *Under +9* the small network's lines end. At its level a day's games tell it too little, and the card goes to the larger network.
- **Read besides:** 1,600 games against the reference at the start and after rounds 16 and 32; a step's slope by the other rounds' gradients.
- The larger network does not wait for this. Its change to the new form is prepared from December 30 on, and that evening decides how it goes on, as registered.
- *Before it on the card:* what new parts of the network would bring (`new_parts_prereg_20261229.md`), over the kept rounds 17 to 21 of the older line, with the lesson as mended in place of the critic's and every turn in place of the draw. It took 20 minutes a round and nothing passed, so this line begins as registered. Its rounds' games and memories are kept (on the disk, by the leg program) for a second reading of one part.
- **As it goes** (begun on December 29 at 23:27; what follows decides nothing before round 32):
  - *After round 16 (03:50 on December 30):* **+223.5 ± 10.5** against the reference (1,254 of 1,600), where its start has +199.5 ± 10.2 on the same seeds (1,215). With the dice's luck taken out +230.1 ± 9.5 and +201.4 ± 8.9: a gain of 29 ± 13.
  - Sixteen rounds in 3 h 56, 14.7 minutes each: 1,800 game-sides and 304,000 to 330,000 decisions a round, every step between 0.0029 and 0.0031 nats, no game failed.
  - ***After round 32 (08:07 to 08:24 on December 30): the lesson teaches.*** Round 32's network against the line's start, 1,600 games, both sampling: 865 won, **+28.3 ± 8.7 Elo**, and
    +25.8 ± 7.9 with the dice's luck taken out. The bar was +9, my forecast +18 ± 9. **So the line goes on, and the larger network's own games begin with these settings.**
  - Against the reference 1,266 of 1,600, **+231.3 ± 10.7**, where the start has +199.5 ± 10.2 on the same seeds; dice out +235.9 ± 9.5 and +201.4 ± 8.9, a gain of 34.5 ± 13.0. It is the first line in the
    turn form whose gain within the family shows against the reference too.
  - *The steps, read by the other rounds' gradients:* 15.7 ± 2.5 Elo a root nat without round 1's, whose reading of -85 has an error of 32. That is less than a step begins with, by what its length costs, so
    the steps are too short (`training/metrics/step_length_20261230/README.md`).
- **Departure 1 of this line (08:45 on December 30, before round 33): steps of a KL of 0.010, not 0.003.** Nothing else changes. A network with nothing added but the noise of this line's own steps
  loses 69.5 ± 8.9 Elo at a KL of 0.51, so a nat costs 137 ± 15 with the older reading, and the best length now is about 0.012. *What decides:* after round 64, 1,600 games against round 32's network, both
  sampling; at +9 or more it goes on so, under it the KL goes back to 0.003 and the cause is looked for. *My forecast:* +34 ± 9, and the pairs of rounds 33 to 64 at 0 ± 2.5.
- **Departure 2 of this line (14:20 on December 30, in round 39): it ends after round 48, and `small_quick` goes on from its network** (`small_quick_prereg_20261230.md`), where a game should cost some 40% less of the card's time. So the match after
  round 64 falls away. *What judges the longer steps in its place:* 1,600 games of round 48's network against round 32's, both sampling, seeds from 995,000. *My forecast:* +17 ± 10. At 0 or more the next line's steps have the length
  that the rounds' gradients tell; under 0 half that KL, and the cause is looked for. Read besides: the pairs of rounds 33 to 48, at 0 ± 5, and the match against the reference after round 48.
  - ***After round 48 (17:40 to 18:27): the longer steps brought nothing.*** Round 48's network against round 32's, 1,600 games, both sampling: 794 won, **-2.6 ± 8.7 Elo**, and -0.2 ± 7.8 with the dice's
    luck taken out, where +17 ± 10 was forecast. Against the reference 1,255 of 1,600, **+224.1 ± 10.6**; dice out +221.7 ± 9.3, after +230.1 and +235.9 ± 9.5 at rounds 16 and 32: level since round 16.
    - *By the rule of departure 2* the next line's steps have half the KL that these rounds' gradients tell: 0.0108 (`small_quick_prereg_20261230.md`, "What the line before said").
    - *The pairs of rounds 33 to 48:* 8.2 ± 4.6 Elo a root nat, where 0 ± 5 was expected.
    - *The cause, as far as it is known: the forecast was too high, for it rested on few readers.* The steps of rounds 33 to 48 read by the gradients of rounds 2 to 32 have 11.1 ± 2.1. All 47 rounds together put the slope that a step of
      1,000 games begins with at 28.5 Elo a root nat, not at 35, and the two matches of this line show 0.7 ± 0.1 of what the gradients promise, not 0.8. So reckoned a round gains 0.76 Elo at a KL of 0.003, 0.84 at 0.006 and 0.77 at 0.010: the
      two lengths are worth the same, and sixteen rounds should have brought 12. The match lies 1.6 of its errors under that.
    - *What chance does not have to explain:* the part of 0.3 that games never show. A lesson that is wrong in the same way in every round would look like this, and it would end in a level. The estimates that the credits
      are counted from are the first suspect; they are being read (`../training/metrics/step_length_20261230/README.md`, "What the longer steps brought").

## The laid view was faulty (found on January 1 at 02:53)

Unit row version 4 laid the places of the rows and left one thing as it was: the attack window's lines, which tell each unit's fights by the six hexes around it (columns 143 to 340). On a turned board a fight toward the north must stand under the south. So in every reading above a unit of the second side stood beside an enemy and was told of the fight in another direction.

- *What this touches:* the KL of 1.23 nats between the two ends, the overlap of 0.11, the match that the same weights lost in the new view (-16 ± 8 Elo), and `small_ends`, which was trained and stopped in that view. They are readings of a faulty view. They do not say what a right one would bring.
- ***It made no difference to how the network plays*** (read at 03:47 and 04:01 on January 1, below): the KL is the same with the lines laid and without, 1.980 and 1.979, and what it learns on the two laid boards is the same, an overlap of 0.997. So December's readings are as good as right ones, and `small_ends` was not held back by this.
- *What is right from now on:* unit row version 5 (`feature/one-end`, `wesnoth_ai/board_turn.py`): the places and the lines. Version 4 is read by nothing.

**The measure again** (registered at 03:12 on January 1, before its run; `wesnoth_runs/tools/two_ends.py`): today's small network, six game-sides of each of the 16 boards, both sides' decisions; the KL a decision from its laws as the board lies to those on the laid board, and the overlap of what it learns at the two ends, with the directions laid and without.
- *Forecast:* a KL of 0.9 ± 0.2 in place of 1.2, an overlap of 0.2 ± 0.1.
- *What follows.* With an overlap c a round that plays every turn from one end has up to √(2 / (1 + c)) the slope of a round that learns both ends apart: 1.3 at 0.2. Under 0.5 the way goes on: a match of the same weights in the two views, 1,600 games, then a natural step of a round's games in the new view against its start. At 0.5 or more it ends here for the player.
- ***Result: an overlap of 0.115 ± 0.003 and a KL of 1.98 nats a decision*** (21,627 decisions; 0.8 on Fallenstar Lake to 4.7 on Arcanclave Citadel). The overlap is where December's was, the KL twice my forecast. The network plays the two ends of a board as if they were two boards, and what a game teaches at one end is nearly all lost to the other. So the way goes on.

**A step in the new view** (registered at 03:22 on January 1, before the measure above and before its games; it runs only if the overlap is under 0.5). The test of size once more (`../training/metrics/advice_and_size_20261231/README.md`), with the same start, judge, code and seeds. Its control is the small network in the view as the board lies.
- 800 games of today's network in the new view against itself; the same judge, given the new view and not taught in it; the lesson of the like moves; the natural steps of the two halves of the games added up; then the network moved forward along the step against the network moved back, a KL of 0.1 each way, 1,600 games.
- *The control:* each half's step promises 154 and 151 Elo a root nat by the other half's lesson, and forward against back read +61.4 ± 8.8.
- And the same weights in the two views against each other, 1,600 games, seeds 4,000 to 5,599.
- *What decides:* the small network's next line plays in the new view if each of these holds: the halves promise each other 175 or more on average; forward against back reads +52 or more; the change of view costs the same weights less than 20 Elo.
- *Forecast:* 200 ± 20 a root nat, +80 ± 13, and -6 ± 9 for the change.
- ***Result: the step gains no more in the new view, so the player keeps the view as the board lies.*** The halves promise each other 153 and 143 Elo a root nat (04:35), where the old view has 154 and 151 and the bar was 175. Forward against back won 896 of 1,600, **+42 ± 9** (04:44), where the control won +61 ± 9 and the bar was +52. The match of the same weights in the two views was not played: the rule had fallen.
  - *What I had wrong.* I took the small overlap between a board and the same board turned for proof that a game teaches one end only. It is the overlap of one decision with itself. What a round teaches is what carries over from one game to another, and that seems to be what carries from one end to the other as well. What belongs to one board and one place is learned apart at the two ends, but 800 games do not teach it.
  - *For next time:* before a view is changed for the sake of more signal, ask in the old view whether the games of one side promise as much for the other side's as for their own. That takes the gradients of two halves and no game.

**Both ends vote** (registered at 04:22 on January 1, before its games; `wesnoth_runs/tools/votes.py`). If the network has learned the two ends apart, it holds two opinions on every decision, and where they differ much of each is the noise of its own learning. AlphaGo and KataGo read a board in several of its symmetries and average for that reason ([AlphaGo Zero](https://www.nature.com/articles/nature24270), [KataGo](https://arxiv.org/abs/1902.10565)). Here one network reads each decision twice, as the board lies and from the other end, each reading with its own memory; the player samples from the normalized geometric mean of the two laws. On a board without another end it is the network itself. No game is needed for it, and what it gains can be taught to one reading.
- *Looked at before:* over 250 decisions of four games the vote's law has an entropy of 0.70 nats where one reading has 0.65, and lies 0.63 nats from a reading. So it is no sharper, and far from both.
- *The match:* today's network voting against itself as it is, both sampling, 1,600 games, seeds 6,000 to 7,599.
- *What decides.* **+30 or more:** the vote is the teacher of a network that sees every board from one end: of the small one first, on games already stored, whose student then plays 1,600 games against its start; and of the larger one at its change-over. *Under +15:* it is dropped. *Between:* 1,600 games more.
- *Forecast:* +35 ± 25. If a distance of 0.63 nats were all noise, taking it out would be worth some 90 Elo (a nat costs about 150); how much of it is noise is not known.
- ***The first set: +26.5 ± 8.7 Elo*** (04:59; 861 of 1,600). On the 16 boards that have another end the vote won 658 of 1,195, +35.3 ± 10.1; on the five others, where both sides are the same player, 203 of 405. Its law lies 0.48 nats from a reading there, with an entropy of 0.644 nats for 0.633. So it falls between the bars.
  - *The second set,* registered at 05:05 before its games: seeds 7,600 to 9,199, and of these only the games on boards with another end, some 1,200: elsewhere the vote changes nothing, so those games would add their dice alone. The gain over all boards is then read as the gain on such boards times their share of the pool, 16 of 21.
  - *What it decides.* For the small network the vote is not followed up whatever comes: teaching a student its law takes an hour and a half of the card and loses some 20 Elo in the copy, so +26 does not pay. For the larger network at its change-over it costs one more reading by the small teacher beside each step: **both sets together +18 or more over all boards: its teacher votes.** Less: it reads each board as it lies.
- ***The second set: +36.8 ± 9.8 Elo on boards with another end*** (read at 16:01 on January 1; 697 of 1,261). Both sets together: 1,355 of 2,456 on such boards, +36.1 ± 7.1, which is **+27.5 ± 5.4 over all boards. So the larger network's teacher votes** (`tools/pg_teach.py --teachers-both-ends`, 0.98.0); it goes into the change-over's numbered departure. What it costs there is one more reading by the small teacher beside each step.
