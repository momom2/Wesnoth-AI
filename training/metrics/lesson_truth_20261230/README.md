# Is the lesson true where its rounds agree?

Registered on 2026-12-30 at 19:05, before the match and before the reading by lag.

**Answer (19:45 to 20:30 that evening): no.** Along the direction that its rounds agree on, the lesson promised +43 ± 5 Elo between the two networks of the match, and 1,600 games gave **+1 ± 9**. And of a loss whose size games
had told, it sees **two fifths**. The false promise comes from the win estimates, whose head hardly learns: one step a round. A head taught by many steps on its own later estimates makes a quarter of that promise and still sees three
quarters as much of the known loss.

**Why it is asked.** The line `small_fifth` stands level since its round 16 against the reference, and since its round 32 against itself (`../../../docs/board_turn_prereg_20261229.md`). Its rounds' gradients do not say so:

- *What they agree on.* The sum of the natural gradients of rounds 2 to 40 is one direction. The gradients of rounds 41 to 48, which had no part in it, read **91 ± 9 Elo a root nat** along it (52 to 120, all eight above 0), at networks that had gone 0.42 root nats that way already.
- *What games show.* If a nat costs 137 Elo, that slope at the end means one of about 206 at the start, and a gain of some 60 Elo by round 40 and 74 by round 48. Matches give 26 ± 11 (+25.8 ± 7.9 and -0.2 ± 7.8, the dice's luck taken out). Put so that games and price
  agree, the slope that is left at round 48 is about 0 ± 20.

So either the network can still go on along that direction and gain, or the rounds agree on an error. The critic's lesson had failed in this way (`../../../docs/small_main_prereg_20261229.md`, "The reading of departure 12"): the policy goes where the estimate is wrong, and the estimate
learns too slowly to follow.

**What had been read before this was written:**

- *By simple directions of the policy* (more attacks, recruits, ends of turns, a sharper law; by the time of the game and by who is ahead), over all 48 rounds' 38,400 games: along what the other rounds tell at λ 0.95, a round reads 59 ± 6 Elo a root nat at 0.95, 50 ± 12 at 0.99 and 33 ± 20 by the plain result.
  Undecided. Ending the turn is worth -7 ± 5 at 0.95 and -37 ± 17 by the result.
- *Whether the estimates' next changes can be foreseen* (rounds 33 to 48, both sides' mean): after a change of 1 the rest of the game takes back 0.07; 0.35 after a recruit, 0.10 after the end of a turn, nothing after moves and attacks. In the first three turns 0.19.
- *The head that reads the estimate* learns by one step of Adam a round. Its gradients of neighbouring rounds agree to 0.78 and 0.83 (their cosine), so it is far from having learned what the games tell. Taught by the two rounds before through three passes over their decisions, it reads round 43 with a squared error of 0.6125 in place of
  0.6343 (both sides' mean 0.6000 for 0.6132; a constant's is 0.896).

## The match

Round 48's network moved forward along that direction against the same network moved back along it, each by a KL of 0.06 a decision: 0.49 root nats between them. 1,600 games, both sampling, seeds from 802,000. The price of the way is the same on both sides and drops out.

- *If the lesson is right:* +45 ± 5 Elo (less or more as the KL that is measured differs from the one reckoned; the prediction is scaled by it before the match is read).
- *If what games have shown so far goes on:* 0 ± 10.
- *My forecast:* +15 ± 15.
- **Changed at 19:18, before the match:** the reading by lag has measured the direction's KL on round 41's games, 1.76 times what I had reckoned from the gradients. So the lesson's 91 ± 9 are 69 ± 7 Elo a root nat, and to keep the match as telling as registered the two networks go **0.10** each way, 0.63 root nats
  apart. The lesson then promises **+43 ± 5**; 0.7 of that is +30, 0.35 of it +15.

**What it decides,** with an error of 8.7 Elo:
- *At 0.7 of the lesson's prediction or more:* the lesson is right here. `small_quick` starts as registered, and a long step along the direction is tried first.
- *Under 0.35 of it:* the rounds agree on an error. The lesson is mended before the card spends days on it; the line's first rounds may run meanwhile, for its machinery and for the recorder.
- *Between:* 1,600 games more.

**Result (19:34 to 19:45): 802 wins and 798 losses, +1 ± 9 Elo** (+0.7 ± 7.9 with the luck of the dice and of the seeds taken out). Along the direction a root nat is worth +1 ± 14 Elo at round 48's network. So by the rule the rounds agree on an error, and the lesson is
mended before the card spends days on it.

## The reading by lag

Over rounds 41 to 48 (800 games against itself each) every decision's probability by the network moved along the direction, at a KL of about 0.0025. With ρ = p'/p - 1, whose mean is 0 in every state, the sum of ρ times a credit is what that credit says of the direction. So any estimate and
any λ can be read, and the later changes of the estimate by how long after the decision they come. The errors expected for the eight rounds: ± 9 at λ 0.95, ± 18 at 0.99, ± 33 by the result. Read for the estimates as they were, and for those of a head taught by the rounds before.

- *An error of the estimates shows* as a gain at once that later decisions take back.
- *What it can decide:* which credit says of the direction what the match says. A new credit is then tried on its own direction by its own match, since every lesson looks right along what it has not been told by.

**Result** (rounds 41 to 48, 6,400 games, 2.32 million decisions, a KL of 0.0046; `result/lag_served.txt`, `lag_taught.txt`, `first_change.txt`). In Elo a root nat along the direction:

| credit | λ 0.8 | 0.9 | 0.95, the lesson's | 0.97 | 0.99 | the plain result |
|---|---|---|---|---|---|---|
| the estimates as they were | +74 ± 7 | +67 ± 10 | **+60 ± 14** | +58 ± 18 | +62 ± 28 | +69 ± 49 |

- *By lag:* +86 ± 4 at the change over the move itself, -22 ± 8 over the next three decisions of its side, and nothing readable later (-9 ± 13, -32 ± 17, +48 ± 21, -7 ± 31). So the whole promise is made at once, and what takes it back lies spread over the rest of the game, where the noise hides it: by the match it must be some
  -85 ± 14 in all.
- *Where it is made:* +63 at moves, +19 at recruits, +4 at the ends of turns, nothing at attacks. By the side's own estimate alone, without the other side's, moves promise twice as much.
- *What the direction does:* it hardly changes how often each kind of action is played. It is about which unit goes where.
- **The registered way to teach the head** (from the rounds before, on the bare result, three passes) takes 39 ± 3 of the 86 at once and 16 ± 7 of the 58 at λ 0.95.

## Two directions whose worth games have told

One direction is not enough to judge an estimate by: one that says nothing of anything reads 0 along a false direction too. So a second one was made whose worth is known and large (written before it was read, 20:00).

- **The false one** is the match's: worth +1 ± 14 Elo a root nat at rounds 41 to 48.
- **The known loss.** Round 32's network with 0.51 nats of the steps' own noise had lost 70 ± 9 Elo to round 32's (`../step_length_20261230/README.md`; 137 ± 15 Elo a nat over all such matches). So for the noised network a small step back is worth 2·137·√0.51 = **+196 ± 21 Elo a root nat**. It played itself 1,600 games
  (seeds from 804,000), and every decision's probability a tenth of the way back was read as above.

  *That worth is reckoned, not measured:* it takes a loss that grows evenly with the KL, and only the 70 Elo at 0.51 nats were ever played. Were the first little noise the dearest, the slope there would be flatter: 98 for a loss that grows with the root. **A match tells** (registered on December 31 at 01:02, before it is played):
  the noised network moved by a KL of 0.10 back towards round 32's against the same moved as far on, 1,600 games, both sampling, seeds from 816,000. An even loss gives +124 ± 9 Elo, one that grows with the root +62. It says whether a judge that reads +96 to +120 sees half of the loss or nearly all of it, and what a nat costs a short step.
  *Result (01:26 to 01:34):* 1,023 to 577, **+99 ± 9 Elo, 157 ± 14 a root nat:** in between, as a loss that grows with the KL to the power 0.8 ± 0.1. So a judge that reads +96 without drawn moves, and +95 to +105 with them, sees some two thirds of the loss, not half.

An estimate is then taught on one half of the games and read on the other, both ways round. All heads read what the served one reads, the trunk's global row, brought to mean 0 and spread 1 (`result/heads_false.txt`, `heads_harm.txt`):

| win estimate | squared error | the credits' mean square | false direction at λ 0.95 (games: +1 ± 14) | known loss at λ 0.95 (games: +196 ± 21) | false, at once | loss, at once |
|---|---|---|---|---|---|---|
| served in the play | 0.630 | 0.0452 | +60 ± 13 | +80 ± 26 | +86 ± 3 | +14 ± 7 |
| a new head, taught the bare results | 0.593 | 0.0437 | +37 ± 12 | +73 ± 25 | +49 ± 4 | +32 ± 7 |
| ... then its own λ-returns at 0.99, 8 times over | 0.583 | 0.0407 | +23 ± 12 | +64 ± 25 | +26 ± 4 | +44 ± 6 |
| **... at 0.95, 8 times over** | 0.598 | 0.0349 | **+17 ± 11** | **+61 ± 23** | +24 ± 3 | +29 ± 5 |
| ... at 0.9, 8 times over | 0.612 | 0.0325 | +15 ± 11 | +57 ± 22 | +21 ± 3 | +24 ± 4 |

- **Taught on its own later estimates** (a decision's λ-return: the mean of both sides' estimates plus its credit, the value target of PPO) **the head loses 43 ± 6 of the 60 false ones and 19 ± 10 of the 80 true ones.** Its credits have three quarters of the noise. By the plain result, which has no
  estimate's error in it, the known loss reads +201 ± 103: the reading itself is right.
- **The larger flaw stands: at λ 0.95 the lesson sees 0.3 to 0.4 of a real loss, with any of these heads.** What a move costs shows in the estimates only much later, when the lesson has stopped counting. A direction's true worth goes into a step by that share, so a round teaches a sixth to a tenth of what
  it would with an estimate that saw all of it at the same noise.
- *What a warm start costs:* a head that goes on from the served one in the rows' own units keeps most of the error (+43 ± 17 where a new one has +32 ± 17, on half the games): the rows' columns differ in size a hundredfold, and Adam's steps do not. In units of their spread it learns as a new one does.

- **How the head is taught hardly matters beyond that** (`result/heads_ways.txt`, 23 ways: other widths, depths, rates, sweeps, starts, returns, its own side's games alone). At λ 0.95 they see +44 to +73 of the known loss and +10 to +49 along the false direction; those taught on their own returns +46 to +65 and +10 to +24. Every one of them reads the same row of the trunk, which no win
  estimate has ever shaped: that row is the limit. More games help it a little (the squared error on a new round falls from 0.605 to 0.581 as it learns from seven rounds in place of one).

**In the form it will run in** (`wesnoth_ai/value_teaching.py`: each round's games teach the head that has played them, 8 times over at λ 0.95, and the next round is read with it; from round 41's served head on, read on rounds 42 to 48): error 0.606 for 0.631, the credits' mean square 0.0355 for 0.0449, along the false
direction **+20 ± 13 for +59 ± 16** (`result/heads_by_round.txt`, beside five other settings).

`directions.py` reads any win estimate along both directions: the players' own, a head taught by the loop's code (`--heads 8:0.95:5e-4`), a network of its own (`--critic FOLDER`, also by what it said before and right after each decision).

## What follows

1. The loop teaches its estimate so (`--value-sweeps 8 --value-lam 0.95`, branch `feature/taught-estimate`). It was one step of Adam a round.
2. **A lesson's rounds agreeing is no proof that it is right.** What was read of other rounds' gradients (the best step, the products, the weights by kind) holds the false part too. The proof is a match forward against back along what the rounds agree on, and the known loss.
3. *Is the false part why the line stands still?* Probably, not shown. The network had gone 0.7 root nats along the direction, about where games say its worth ends, and the lesson sent it on.
4. **The share of a real loss that the estimate sees is now the largest lever known:** a separate network that judges, taught through all its layers, is read along both directions next.

## A network that judges

Written on December 30 between 21:00 and 21:20, the readings of the two older networks first, the test of a new one before any of its teaching.

**Two networks of their own that only say who is winning,** taught in December's first test of the idea (`../critic_20261228/README.md`: they see the whole board, read every decision, and learned mostly from bare results, on games of the older lines), read along both directions (`result/judges_loss.txt`, `judges_false.txt`; the false one on
rounds 41, 43, 45 and 47):

| win estimate | squared error on rounds 41 to 47 | known loss (games: +196 ± 21), λ 0 | 0.5 | 0.8 | 0.95 | what a game teaches along it, λ 0.5 | at λ 0.95 | false direction (games: +1 ± 14), λ 0 | 0.5 | 0.8 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| served in the play | 0.609 | +14 ± 7 | +38 ± 8 | +50 ± 13 | +80 ± 24 | 4.9 | 3.4 | +90 ± 5 | +84 ± 6 | +76 ± 9 | +45 ± 18 |
| `blend` | 0.556 | +96 ± 8 | +94 ± 9 | +85 ± 14 | +91 ± 26 | 22.8 | 3.7 | -65 ± 6 | -55 ± 7 | -42 ± 10 | -35 ± 19 |
| `more` | 0.548 | +103 ± 8 | +106 ± 9 | +92 ± 13 | +90 ± 25 | **30.1** | 3.7 | -78 ± 6 | -61 ± 6 | -44 ± 10 | -31 ± 18 |

"What a game teaches" is the share of the loss that is seen, squared, over the credits' mean square: a round's gain at its best step goes as it.

- **They see half of a real loss, and at once,** where the players' own estimate sees it only through what comes much later. So the lesson can stop counting early, where the noise is a fifth: at λ 0.5 a game would teach some 9 times as much along such a direction as today's lesson does at 0.95.
- **They are wrong about the false direction too, the other way round.** They learned from games of older networks, and hold what the players have changed since for mistakes. The served head, one step a round, holds it for progress. Games say it is neither.
- *Part of the loss that they see may be the same thing:* the noised network strays from the play that they know. So the known loss alone does not prove a judge either, and a judge must keep up with the players.

**The test: a judge that learns from the current games** (`tools/critic.py`, branch `feature/value-network`). It starts from `more` and learns by temporal differences from every decision of both sides: the λ-return at 0.95 over its own later estimates, a step of Adam every 16 games, each game read before it is learned from.

1. *The rate:* rounds 33 and 34 of `small_fifth`, 1,000 games each, at 3e-5 and at 1e-4. The one with the smaller squared error on round 34 goes on.
2. *Then* rounds 35 to 40, the known loss's 1,600 games (read only), and rounds 41 to 48, each read before it is learned from, as a round of self-play would have it.

**What decides whether it goes into the loop,** at the λ among 0, 0.5, 0.8 and 0.9 at which a game teaches most along the known loss:
- *the false direction* on rounds 41 to 48 within ± 25 Elo a root nat (0 is right, `more` stands at -61 and the served head at +84 at λ 0.5);
- *the known loss* worth at least 10 (three times today's 3.4).
- *My forecast:* the false direction -20 ± 15, the loss worth 20 ± 8.
- If the false direction stays wrong and the loss is seen, a judge that learns faster is tried (a higher rate, or two sweeps) before the idea is given up. If the loss is no longer seen, what the older ones saw was mostly strangeness, and the idea goes.

*What it costs:* on the card it reads 3,080 and learns from 1,880 decisions a second (its way back over drawn rows, `--rows-under 0.01`), about a third of a round's time on top.

**Its proof is games:** in the loop, `small_quick` with the judge's lesson against its start after round 8, registered there before it runs.

### What it read

**The rate: 3e-5** (21:32 to 21:47). On round 34, read before it is learned from, its squared error is 0.542 and that of the one at 1e-4 0.548, +0.006 ± 0.003 on the same games; the players' own is 0.642. At 1e-4 it went off at first (0.607 on round 33, against 0.555).

**The way back over drawn rows** costs next to nothing: at `--rows-under 0.01` 12% of the rows go on, and the draw adds 0.65% to the noise of a step's gradient (`result/judge_speed.txt`).

**It learns from the current games, and says more of their results than the players do:** over rounds 34 to 40, each read before it is learned from, its squared error is 0.51 to 0.54 where the players' own estimate has 0.62 to 0.64, 14 to 18% less.

**The known loss, after round 40** (22:11, `result/judge_after40_loss.txt`; games say +196 ± 21):

| credits along a side's own decisions | λ 0 | 0.5 | 0.8 | 0.9 | 0.95 |
|---|---|---|---|---|---|
| what it sees | **+120 ± 7** | +118 ± 8 | +108 ± 12 | +103 ± 17 | +104 ± 24 |
| the credits' mean square | 0.0058 | 0.0073 | 0.0145 | 0.0262 | 0.0490 |
| what a game teaches along it (at least 10 is asked) | **65** | 49 | 21 | 10.5 | 5.8 |

It sees more of the loss than the judge that it started from (+103 ± 8 at λ 0), with a quarter less noise. Today's lesson (the players' estimates at λ 0.95) stands at 3.4.

**The false direction, rounds 41 to 48** (22:39, `result/judge_false.txt`: 6,400 games; games say +1 ± 14):

| credits along a side's own decisions | λ 0 | 0.5 | 0.8 | 0.9 | 0.95 |
|---|---|---|---|---|---|
| the judge | -21 ± 3 | **-12 ± 4** | -4 ± 6 | +2 ± 9 | +9 ± 12 |
| `more`, which it started from (rounds 41, 43, 45, 47) | -78 ± 6 | -61 ± 6 | -44 ± 10 | | -31 ± 18 |
| the players' estimates, today's lesson at 0.95 | +86 ± 3 | +80 ± 4 | +74 ± 7 | +67 ± 10 | +60 ± 14 |

**The first test is passed.** At λ 0, where a game teaches most along the loss, the false direction reads -21 where 25 either way are allowed, and the loss is worth 65 where 10 are asked. A judge that held the players' newer habits for mistakes has unlearned three quarters of that in eight to sixteen rounds of
their games; what is left falls as λ rises. Its squared error on rounds 41 to 48 is 0.50 to 0.53, 16 to 20% below the players' own.

### A reading once the turn is over

Found and written on December 30 at 22:00, while the test above ran (`turn_ends.py`, `result/turn_ends.txt`, the judge `more` on the known loss's games).

- **The judge's estimate jumps where the turn passes,** by ±0.21 (mean square 0.044, against 0.004 at the other decisions). No action makes that jump. The judge reads each turn from the view of the side that moves, and its two views of one board disagree. The
  disagreement stays with a side for some turns: the jumps one end apart go against each other (-0.46), those two apart go together (+0.42).
- **They are nearly half of the credits' noise** at λ 0. A lesson that counts along a side's own decisions gives them to the end of the turn, and in part to the decisions before it.
- *What it would be worth to be without them:* at λ 0.5 a game would teach 72 along the known loss in place of 30; of that, 41 comes from counting each change of both sides' decisions by itself.

So the judge reads the board once more when a turn is over, from the view of the side that played it, with nothing left for its units to do (branch `feature/judge-closes-turns`). A decision's credit is then what the judge says right after it less what it said before
it, both in one view, plus λ times less at each step the same for the later ones, both sides' in the order played.

*Two independent readers went over the code before it is used* (22:15 to 22:20). The places, signs, returns, the opponent's edge and the teaching step were found right. The reading at a turn's end hid which units had stayed put: such a unit rests and heals 2 at its next turn, and its whole moves are the
only sign of it. It keeps them now, and the attack alone is gone. (That was a fault: a turn ended early read as one that still goes on. Mended in 0.81.5, "What a turn ended early is worth".) A judge cut off between its saving and its estimates' would have read the same games again, knowing their results; now a round's judge that was not finished begins again.

*The test above stands as it is written,* with credits along a side's own decisions. The new form is read along the known loss before it goes into the loop.

**Fewer rows** (written at 22:10, before the test). Of the 1,633 rows of a turn that the judge reads, 897 are hexes within 5 of a change, read again at each decision (counted on 8 games of `small_quick`'s round 1). The policy needs them to choose a target; the judge is asked for one number. With
those within 1 alone a turn has 909 rows. *The test:* the judge as it stands after round 48 goes over `small_quick`'s round 1 in both forms, in the same order, and reads the known loss after it. The cheaper form is taken if its squared error on those 2,000 games is no more than 0.005 higher and
it sees at least nine tenths as much of the loss at λ 0.5.

### Is it sight, or only strangeness?

Written at 22:05 on December 30, before the reading. The network that played the known loss's games strays from the play that any judge has learned from, and a judge may call strange boards bad. In the loop it will know the kind of game that it judges. So the judge as it stands
after round 40, with the reading at the end of a turn, learns from those 1,600 games themselves, each read before it is learned from.

- *If it is sight,* it sees as much of the loss in the last 800 games, whose kind it knows by then, as in the first ones. If it is strangeness, less and less.
- *What decides:* in the last 800 games a game teaches at least 10 along the loss, at the best λ up to 0.9. Under that the judge does not go into the loop, whatever the test above says.
- *My forecast:* it sees +80 ± 20 of the 196 there at λ 0.5, worth some 35.

**What it read** (22:48, `sight.py`, `result/sight.txt`; each decision weighed by what the judge says before and after it, both sides', with the reading at the turn's end):

| the loss's games, in the order that it learned from them | squared error (the players' own) | what it sees of the 196, λ 0 | 0.5 | 0.8 |
|---|---|---|---|---|
| the first 400 | 0.571 (0.658) | +127 ± 11 | +112 ± 12 | +99 ± 16 |
| the second | 0.523 (0.640) | +148 ± 11 | +149 ± 12 | +153 ± 18 |
| the third | 0.532 (0.655) | +98 ± 9 | +87 ± 10 | +79 ± 14 |
| the fourth | 0.500 (0.632) | +95 ± 9 | +91 ± 11 | +80 ± 16 |
| **the last 800, which decide** | | **+96 ± 6** | **+89 ± 7** | +80 ± 11 |
| what a game teaches there (at least 10 is asked) | | 108 | 72 | 29 |

**The second test is passed: most of it is sight.** A judge that knows the kind of game sees half of the loss right after the move, where the players' estimate sees 14 of 196. A third of what it saw in the first 800 games was strangeness, and it stopped falling after them. Along a side's own decisions alone, without the reading at
the turn's end, the last 800 games are worth 45 at λ 0 and 35 at λ 0.5.

**The reading at the turn's end does what was reckoned:** the credits' mean square is 0.0022 at λ 0 and 0.0029 at λ 0.5 (0.0023 and 0.0030 by the reckoning), against 0.0050 and 0.0065 along a side's own decisions.

**So the judge goes into the loop, at λ 0.5:** there it keeps two thirds of what a game teaches at λ 0, with little more than half of its prejudice (-12 in place of -21 along the false direction). Its proof is games: `docs/small_quick_prereg_20261230.md`, departure 2.

**In games it gains** (23:36): `small_quick`'s round 2 is the first whose moves it weighed. Its network moved forward against back along that one round's step, by a KL of 0.10 each way, won 953 of 1,600 games: +67 ± 9 Elo, 106 ± 14 a root nat, where the old lesson's 39 rounds together had read +1 ± 14.

### Fewer rows for the judge: taken

Two judges learned from `small_quick`'s round 1 from the same start, reading the hexes again within 5 of a change and within 1 (23:51, `result/judge_near1_loss.txt`):

| hexes read again | squared error on the round | the loss at λ 0 / 0.5 / 0.8 | a game's worth there | to learn from 2,000 games |
|---|---|---|---|---|
| within 5 | 0.5501 | +100 ± 5 / +102 ± 6 / +102 ± 8 | 117 / 93 / 46 | 438 s |
| within 1 | 0.5508 (+0.0007 ± 0.0003 on the same games) | +98 ± 5 / +96 ± 5 / +93 ± 8 | 124 / 89 / 42 | 310 s |

The rule asked for an error at most 0.005 higher and +92 of the loss at λ 0.5: **within 1 is taken**, from `small_quick`'s round 3 on.

### Moves that were considered and not played

**The idea.** A decision teaches by one drawn move, the one played, and by one throw of the dice. But the judge can say what it thinks of any board, and the simulator can make the board that another move leads to. So let the player draw a few more moves from the same law, that are not
played, and let the judge read where each leads. The decision's gradient is then the mean over all the draws of (what the judge says after it, less the mean of what it says after all of them) times the gradient of its log probability. That is right on average, whatever the judge says,
and a move gains nothing by having been drawn. It is a policy gradient over several actions (https://arxiv.org/abs/2210.13011, https://arxiv.org/abs/1910.09093), no search: the player plays its own law.

**The reading** (`not_played.py`, 23:36 to 23:43, `result/not_played.txt`): the known loss's games, 800 of them, one decision of each turn, eight moves more at each, read by the judge that had learned up to round 40. *The rule, written before it ran:* go on if (reading / error)² at
least doubles against the played move alone.

| moves drawn beside the one played | the loss, by the move's own change | (reading / error)² | mean square of a decision's share | boards more a decision |
|---|---|---|---|---|
| none | +64 ± 27 | 5.9 | 18.7 | 0 |
| 1 | +84 ± 24 | 12.5 | 13.9 | 0.32 |
| 2 | +95 ± 17 | 30 | 8.0 | 0.55 |
| 4 | +95 ± 15 | 41 | 5.5 | 0.92 |
| 8 | +105 ± 13 | 70 | 3.9 | 1.49 |

**It passes by far.** The noise falls to a third with four moves and to a fifth with eight, and the reading stays what the judge says on average (the rise from +64 is within the error of the first line). Few boards are needed: where all draws are the same move, at 40 to 48% of the
decisions, there is nothing to weigh, and the dice of a fight that is chosen anyway fall out of the lesson altogether (two thirds of the spread stood at fights).

**It is built into the loop** (`--beside`, 0.81.0): the play writes the drawn moves, the judge reads their boards right behind the decision's own and learns nothing from them, the pass weighs all the draws of a decision against their mean. A match forward against back along a round's step then tries it, as it did
the judge's lesson (`../../../docs/small_quick_prereg_20261230.md`, departure 5).

**Which moves to take** (simulated on the read laws). Weighing each distinct drawn move by its exact chance is no better than counting how often it was drawn. Taking every move likelier than 1/k for certain, and drawing only among the rarer ones, saves some 10% of the boards for the same
noise. So plain draws from the law it is: the player logs them, nothing else has to be known, and the weights of a decision sum to nought by themselves.

**Which credit** (λ). What the judge says before a decision lies 0.045 (rms) from the mean of what it says after the drawn moves, and these lie only 0.031 from each other. So a later change would add more noise than the draws leave: with them the lesson is taken at λ 0.

**What a board costs** (one processor thread): to make a drawn move takes 1.06 ms by the simulator's whole step and 0.18 by the way built for it (`WesnothSim.led_to`, which leaves out what only a game keeps up). To that come 0.53 ms for the judge's view of the board and 0.48 for the rows that changed.
The boards are the same: 5,294 of 5,294 over twelve games with random legal moves, 149 of 149 choices of an advancement, 7,003 of 7,003 in a trial before.

### Noise, agreement and truth

(`shared.py`, first at 00:34 on December 31, over rounds 2 to 5 at 01:12.) Along its own step a round's gradient reads its whole length, noise and all. Along another round's step it reads only what the two rounds share. And the match forward against back says what is true. In Elo a root nat of KL:

| lesson | along its own step | along another round's step | the shared part's length | the noise's square, in the shared part's |
|---|---|---|---|---|
| the players' estimates at λ 0.95 (`small_fifth`, rounds 41 to 44, 1,000 games each) | 7,097 | +24 | 414 | 293 times |
| the judge's at λ 0.5 (`small_quick`, rounds 2 to 5, 2,000 games each) | 689 | +195 | 367 | 2.5 times |

- **The judge's rounds agree.** For the same games its noise is some sixty times smaller. (That the old rounds agreed on something false is what the match at the top of this page showed.)
- **Half of what they agree on is true.** Games gave 106 ± 14 along round 2's step, which is the shared part's direction only to 367 / 689. So the shared part alone would gain about 200 where it promises 367. The rest is what the judge gets wrong the same way each time.
- **What the drawn moves can still bring:** with a sixth of the noise a round's step would gain about 170 in place of 106. After that the noise is no longer the limit, but what the judge sees and how often it is right.
- **Rounds could then be smaller.** By the same numbers 500 games a round would gain most an hour.

### Is the judge's word on a single move true?

(00:58 on December 31; `true_share.py` does the same for a round of the loop.) Given the board, the move played is one draw from the player's law like those drawn beside it. So the games' results tell, without any other network, how the true worth of a move goes with what the judge says of it: the result less
the judge's word before the move, times its word on the move played less its mean word on the others. Held against the spread of its own words this is the slope of the truth on them: 1 where a move is worth what the judge says.

- **On the known loss's games it is 1.06 ± 0.22** (800 games, one decision of each turn, eight moves beside; 0.84 ± 0.22 without the word before). The judge neither exaggerates nor understates what a single move does, on average.
- *That does not make its lesson right.* A network moves along what many decisions have in common, and there half of the judge's word is true for the loop's own step (above), while of the known loss it saw half. What a step picks is where the judge errs the same way many times.
- **It compares judges:** on a round of 2,000 games with moves drawn at every decision the slope is known within some 4%, and between two judges of the same games closer still.

**Looked at and dropped:** the pass over whole turns drawn by their credits (noise times time gains 6% at best); throwing the dice of the drawn fights more often (63% of the credits' squares, but 5% of the noise along the known loss, since fights are chosen where the player is nearly sure).

### What a turn ended early is worth

Found at 02:05 on December 31, after `small_quick`'s rounds 2 to 5 had gained +13 ± 9 Elo in place of +60, and going on along their way had lost 63 ± 9 (`docs/small_quick_prereg_20261230.md`, "What stopped the gain"). That way is one habit above all: fewer moves a turn, 8 to 9% after four rounds.

**A test of a judge's word that needs no direction and no card** (`by_chance.py`, `result/by_chance.txt`): the game's result less the judge's word right after an action is 0 on average for a true judge, whatever was played. Over the 2.5 million decisions of rounds 2 to 5, in thousandths of the result, from the side that acts:

| the turn was ended where the player gave that a chance of | how often a game | the judge's credit | the other side's view of that board, less its own | the result less its word |
|---|---|---|---|---|
| under 0.2 | 0.5 | +1 | -11 to -19 | -20 ± 23, -21 ± 23, -36 ± 17 |
| 0.2 to 0.6 | 1.7 | +2 | -6 to -9 | -12 ± 11, -20 ± 9 |
| 0.6 to 0.8 | 1.7 | +2 | -9 | -19 ± 7 |
| 0.8 to 0.95 | 3.3 | +2 | -5 | -16 ± 5 |
| over 0.95 | 20.4 | +2 | -3 | -1 ± 1 |

- **A turn that is ended early costs some 16 thousandths of the result, and the judge calls it slightly good.** One skipped move after the other adds up: the way's 12 fewer moves a game and side are worth its 63 Elo at 15 thousandths each.
- *Moves are judged right* at every chance (-4 to 0, ± 1 to 3). *Attacks* are rated some 6 too low and *recruits* some 5 to 10 too high, much the same at every chance: that moves no choice among attacks or among recruits.
- **The likely cause is how I had the judge read a turn that is over:** a unit that had stayed put kept its whole moves there, as the only sign that it will rest. Where a turn is ended early many have, so the board looks like one of a turn that still goes on, with fresh units, and is rated so. The other side's view of the same board
  sees some two fifths of the loss at once.

**The mend** (branch `fix/turn-over-view`): on a board whose turn is over no unit of that side has moves left. That some of them will rest is then not told: 2 hit points, for those that nobody attacks.

**Its tests, registered at 02:13, before their readings:**
1. *The same judge* (as it stood after round 4) reads round 5's games with either view. In the old one the other side's view lies 5 to 18 lower after early ends. *My forecast:* in the new one the word after an early end falls by some 7, the usual ends' by less than 2.
2. *It learns again from rounds 2 to 5 in the new view.* Taken if the result less its word after ends of a chance under 0.95, all together, comes from -18 ± 4 to within ± 9, and the squared error is no more than 0.003 higher.
3. **Along the way of rounds 2 to 5** (a third direction of known worth, -100 ± 14 Elo a root nat at round 5's network): on round 6's games, still to be played, the old judge should promise some +200, *and the mended one must read under 0* before it weighs a round. If it does not, the view was not the whole cause, and what else the
   judge misses there comes first.
4. *The known loss* must still read at least +86, nine tenths of what the old one sees.

**Read (02:18): 1. passed, and by far more than I expected.** The same judge on the 45,407 ends of turns of round 5's games, in thousandths of the result:

| the end's chance | the word after it, new view less old | the other side's view less it: old, new | the result less it: old, new |
|---|---|---|---|
| under 0.95 (11,733) | **-22.7 ± 0.6** | -28 ± 2, **-5 ± 2** | -17 ± 6, **+6 ± 6** |
| over 0.95 (33,674) | -14.2 ± 0.4 | -17 ± 1, -2 ± 1 | -12 ± 2, +2 ± 2 |

(Forecast: some -7 and less than -2.) So the old view held every finished turn for better than it was, and the ones ended early most. In the new one the judge's word is right for both, before it has learned anything in it, and its two views of one board agree within 5 thousandths. *The usual ends are now credited with -17:* the word before them is still
the old one's, and only the teaching brings that down (test 2).

**2. passed, just (02:41).** Taught again over rounds 2 to 5 from where the line's own judge began, but in the new view (`result/by_chance_mended.txt`; the old judge's: `result/by_chance.txt`):

| ends of turns of a chance under 0.95 (46,181) | the old view | the new one |
|---|---|---|
| the judge's credit | +1.6 ± 0.3 | **-8.4 ± 0.3** |
| the other side's view of that board, less its own | -7.2 ± 1.0 | +0.7 ± 0.9 |
| the result less its word | -17.6 ± 3.1 | **-8.9 ± 3.1** |

The bar was ± 9. The squared error is the same (0.5093 for 0.5096 over the four rounds). So half of what the judge missed was the view; now both sides' views of such a board agree, and lie 9 ± 3 too high together. *Whether that matters is not told by this reading:* it may be the position as a whole that is overrated where a player is about to end its turn early, before the end as after it,
and a lesson by λ 0 only weighs the moves of one position against each other. `within.py` reads that, on games with drawn moves.

*A number put right at 02:54, before either judge was read along the way* (`moved.py`): round 5's network moved by what I had taken for a KL of 0.005 along it changes its moves on round 6's games by 0.0082 a decision. The way's length had been reckoned from the four steps' own metrics, each at the network it started from. So match 1 moved the network not by 0.10 but by
some 0.16 nats each way, and **the way's worth at round 5's network is -78 ± 11 Elo a root nat** (not -100 ± 14). With it a nat along the way costs some 140 Elo, as a nat of noise does (137 ± 15); at round 1's network the way was worth some +116.

**3. failed (03:16).** On round 6's 1,600 games the way of rounds 2 to 5, worth -78 ± 11 Elo a root nat by its match, is promised +148 ± 5 by the line's judge and **+115 ± 6 by the mended one** (`line_way.py`, at λ 0; asked: under 0). The view was a part of the fault, not all of it. No round is weighed by this judge.

### The judge takes back most of what it says of a move before the turn is over

Round 6 was played with eight more moves drawn at each decision, all of them read. So for the first time the judge's word on a *choice* can be held against what comes later: x = its word after the move played less its mean word after the others drawn, at 382,567 decisions. If the word is true, nothing that comes later can be told from x.
What is told from it, as a share of x (`taken_back.py`; the mended judge; the line's own reads the same within the errors):

| the choice played | size of x (rms, thousandths) | the judge's own words over the rest of the turn | at the pass of the turn | the result, all of it |
|---|---|---|---|---|
| a move | 18.1 | **-0.74 ± 0.02** | +0.01 ± 0.02 | **-0.82 ± 0.09** |
| an attack | 52.7 | -0.08 ± 0.02 | +0.04 ± 0.02 | -0.03 ± 0.09 |
| a recruit | 17.2 | -0.50 ± 0.04 | -0.06 ± 0.05 | -0.91 ± 0.29 |
| an end of turn | 25.3 | 0 | **-0.80 ± 0.07** | -1.39 ± 0.37 |

- **Of its word on a move a fifth is true.** The judge itself says so a few decisions later, and the results agree with that later word: once the turn is over nothing more is taken back (turns +1 to +6: -0.07 ± 0.05).
- *What it is:* most of it is about whom to move now, not where to (rms 38 and 8 thousandths against the draws of other units and of the same one; taken back 47 ± 1% and 32 ± 4%). A turn's moves mostly commute. A good move raises the judge's word when it is made; but it would have been made later in the turn anyway, and the word before it did not count on that.
- *Along the way of rounds 2 to 5* the judge says +115 ± 6 at once, -102 ± 12 over the rest of the turn, -18 ± 15 at the pass: -5 ± 18 in all.
- It is no matter of the moves drawn: at a decision the mean word after all nine draws lies off the word before it by 28 thousandths (rms), more than the choice among them moves it. The judge learns through a turn what it could have known at its start.
- **Earlier readings agree with this and were misread.** "The word on single moves is true on average, 1.06 ± 0.22" was read on 800 games of another line, at one decision a turn, over all kinds together, where the attacks, whose word is true, probably weigh most. The error along a pooled direction was looked for in early ends only.

**The likely cause is how the judge is taught:** towards λ-returns of λ 0.95 a decision, whose spread is some 0.2 of the result, where what matters inside a turn is 0.01 to 0.04. The theory is known: differences of value between positions whose futures soon meet are learned by short returns with an error that depends on when they meet, and by long ones with that of the whole game (Cheikhi and Russo 2023, https://arxiv.org/abs/2301.13289).

**4. passed by its letter, and no better for it (03:17).** Along the known loss, worth 157 ± 14 Elo a root nat, the mended judge says +125 ± 5 at once (asked: 86), takes 52 ± 11 back over the rest of the turn, and stands at **+81 ± 18 once the turn is over**: half of the loss is seen. (The line's judge: +100 ± 5 at once, 0 ± 13 over the rest.)

*Next, queued at 03:12, before the reading along the way:* the same teaching over rounds 2 to 5 from the same start (`near1`) with returns of λ 0 and of λ 0.5, nothing else changed, read on 400 of round 6's games. *What is asked:* the share of a move's word that is taken back within the turn falls by half or more (from 0.74 to under 0.37), and the squared error of its word against the results stays within 0.005 of the present judge's on the same games. The one that does goes on to the way of rounds 2 to 5 and to the known loss.

**Shorter returns make it worse** (stopped after one round each, 03:24 and 03:30, by the bar on the squared error). On round 2 the squared error was 0.496 with λ 0.95, 0.515 with 0.5 and 0.545 with 0. After that round the λ 0.5 judge takes 0.89 ± 0.04 of a move's word back in the turn and 3.6 times an end's word at the pass. Two positions a move apart look nearly the same to the network: a step
towards its own next word moves the level of both, and hardly their difference; with nothing but short returns the level has no anchor. (Probable, not shown. Something else differed too: the threshold for the rows to go back over stayed at 0.01, and with the smaller gradients of short returns only 7 to 8% of the rows were kept.)

**What it takes back is not in what its value head reads** (`lstd.py` in the session's scratch, 03:41). A linear correction in the head's input and its hidden layer (769 numbers), solved exactly by least-squares temporal differences over round 5 (682,212 readings) for five traces, read on 400 games of round 6: 0.83 to 0.86 of a move's word is still taken back (0.88 before), the squared error 0.520 to 0.523 (0.522).

**What it misses is what is still to be done in the turn** (03:43, 187,370 moves of round 6). The later changes of its word in the turn, told from two things at once: from its word on the move made, -0.29 ± 0.01; **from its mean word on the moves of other units that were drawn at the same decision, +0.68 ± 0.02**. The results say the same: -0.32 ± 0.07 and +0.69 ± 0.10. So the others' moves
come later all the same, and its word on the board did not count on them. With one or two decisions left in the turn its word on the move made holds (+0.09 ± 0.09). It judges a board as it stands, as a chess program's evaluation does, which is therefore asked at quiet positions only.

**A completed word** (03:46, `second.py` in the scratch): to its word on each drawn move is added what its later words in the turn and at the pass are on average, told from that word, from the mean word on the other units' draws, and a constant, by kind of move: twelve numbers fitted on the moves played of one half of round 6's games and read on the other half.

| | the word as it is | the completed word |
|---|---|---|
| a move: size of x, share still taken back, true length (thousandths) | 18.1, -0.73 ± 0.02, 4.9 ± 0.4 | 8.1, -0.51 ± 0.06, 4.0 ± 0.5 |
| all kinds | 23.0, -0.44 ± 0.02, 13.0 ± 0.4 | 16.4, -0.13 ± 0.03, 14.2 ± 0.4 |
| **along the way of rounds 2 to 5** (true: -78 ± 11 Elo a root nat) | +127 ± 5 | **+42 ± 3** |

Two thirds of the false promise go, and next to nothing of the true part.

### Every choice judged on the finished turn (registered at 04:03 on December 31, before any of it was read)

The judge's word holds once a turn is over. So the choices of a decision are compared there: for each move drawn and not played, the turn as it was played is taken again with that move made first. The recorded orders follow it as far as they are still possible: a unit goes on if it still stands where it stood, as far on its way as the rules let it; a fight is fought by the same two units
with the same dice, as is a drawn fight that comes later in the turn as it was played; a drawn recruit takes the place of the turn's next one. The judge reads the board on which the turn then ends, as over. A drawn end of the turn is the board as it stands, over. The move played has the word on the turn as it was. All these boards differ from each other by the one exchange,
and are read behind the finished turn's own. Put through this unchanged, a turn ends on its own board (4,445 of 4,451 orders of six games; six fights after which a unit chose what it becomes).

*What this leaves out:* what the policy would have done otherwise after the exchanged move. The move played has a turn that was made to go with it, the others do not; which of the draws is the one played is itself a draw, so this adds noise, and favours no move but by how much its own follow-up matters.

*Asked of the mended judge* (`judge_new`, before it learned from round 6), with all the moves of a decision weighed against each other as the pass does:

1. along the way of rounds 2 to 5, worth -78 ± 11 Elo a root nat: at most +20 (its word right after the moves: +115 ± 6; by the moves played once the turn is over: -5 ± 18);
2. along the known loss, 157 ± 14, on 800 new games with drawn moves: at least +60;
3. along round 2's own step, +106 ± 14 at round 1's network, on 800 new games: at least +40;
4. for moves, what the results tell from its word: nothing beyond two errors.

If all four hold, round 6 learns from it by departure 7 of the line.

*A flaw found at 04:16, before any of the directions was read* (`bonus` in the session's scratch). The turn as it was played reads better than the same turn with a drawn move exchanged by **12.9 ± 0.3 thousandths** on average (against a drawn move of the same unit 17.4 ± 0.4, of another unit 14.3 ± 0.3; against the same fight with other dice 3.0 ± 0.4), where moves drawn from one law should
read the same on average. It is the fit of the later moves to the one that was made. The registration's "adds noise, and favours no move" is wrong where a drawn move is the one played: it shares the gain of the turn that fits it, the more often the likelier it is. All the draws weighed against each other would so push every law to be sharper.

*What cancels it:* only the pairs of the move played with each drawn one. That one is played and the other drawn is as likely as the reverse, so on average the gain falls out but for half the difference of the two moves' own; the drawn moves are not weighed against each other. Where the end of the turn was drawn, its board is exact, and so is that of the move played; where the end was played,
the drawn move's turn lacks all that would have followed it. So of these two orders only the first counts, twice. The weights: a drawn move (S_j - S_0) / 2M, the move played the rest, so that they sum to nought.

*Test 4 failed by its letter:* the results tell +0.19 ± 0.07 more of a move than its word (asked: within two errors). It says less than it was to say: its x holds the gain above.

**So tests 1 to 3 are read with both weighings, and the pairs' one decides** (written at 04:17).

**Read (04:21 to 04:47):** Elo a root nat along the three directions of known worth, 800 games each. The word right after each move is what rounds 2 to 5 learned from, asked of the same judge on the same games.

| direction, and its worth by games | right after the move, pairs | at the turn's end, all draws | at the turn's end, **pairs** | asked |
|---|---|---|---|---|
| 1. the way of rounds 2 to 5 (-78 ± 11) | +136 ± 6 | +35 ± 4 | **+24 ± 5** | at most +20 |
| 2. the known loss (157 ± 14) | +131 ± 6 | +78 ± 5 | **+71 ± 5** | at least +60 |
| 3. round 2's own step (+106 ± 14; put right below: +83 ± 11) | +243 ± 8 | +105 ± 4 | **+95 ± 6** | at least +40 |

Tests 2 and 3 are passed, 1 is failed by less than its error. Of the 214 that the way was promised too much, 112 stood in moves that are made later anyway: whom to move +83 falls to +5, with an attack +16 to -3, with a recruit +45 to +24, where to go +27 to +19.
Its word on a move is not taken back any more (0.00 ± 0.02 until the turn has passed on round 6's games, where it was -0.74; -0.21 ± 0.02 and -0.10 ± 0.02 on the other two sets). Some 100 Elo a root nat of the way's harm and some 85 of the known loss's stay unseen: words that say too little of what they see, or things that this judge does not see at all.

**A second way to read the finished turn (registered at 04:56, before it was read).** At the 47,651 passes of the turn in round 6's games, the judge's word by the side that has just ended its turn and its word by the side that begins differ by 114 thousandths (rms), on one and the same board but for healing and income. The results take the side of the one that begins: told from the difference, they
lie 0.81 ± 0.04 of the way to it (0.82 ± 0.05 and 0.81 ± 0.06 on the other two sets), and its squared error is 0.538, not 0.546. So the exchanged turns are handed on, and read as the other side finds them, behind the board that it did find. *What decides:* how far the pairs' readings lie from the three worths, added up: 102 + 86 + 11 = 199 as read above. The second way is taken if its sum is
smaller. *My forecast:* 170 ± 40.

**Read (05:06 to 05:13): the first way stays.** Pairs, the second way: the way +24 ± 5, the known loss +72 ± 5, round 2's step +57 ± 6; misses of 102 + 85 + 49 = 236. A better word on the board as it is does not make a better word on the difference that a move makes. In both ways the results tell more of a move than its word (+0.16 ± 0.07 and +0.24 ± 0.08 of it on round 6's games).

**What is missed is missed in its word on the finished turn itself.** By the moves played alone, which need no exchanged turn (the word on the board that the turn ended on less the word before the decision), the first way says +29 ± 18 along the way, +89 ± 17 along the known loss and +129 ± 18 along round 2's step, as the pairs do within their errors.

**Longer returns (registered at 05:15, as the teaching began and before any of it was read).** The judge is taught towards returns of λ 0.95 a decision, which is 0.50 a turn of 13 decisions: what pays off three or four turns later reaches it through its own words only, and those begin too small. Shorter returns made it worse. So the same teaching again (from the judge that the line began with, over rounds 2 to 5, the
same 500 steps) at λ 0.99, 0.87 a turn. *(Put off at 05:55, after the first of its four rounds: the line has the card.)* *What decides:* the three misses added up, read as above on the same games. The longer returns are taken if they bring 199 down by 30 or more, and the squared error on round 6's games up by no more than 0.01. *My forecast:* down by 25 ± 40.

**In games it gains (05:46 to 05:55 on December 31).** Round 6 of `small_quick` learned by it as a test (its departure 7), the judge going on from the one read above, eight moves drawn beside each one played, 2,000 games. The network that played them, moved forward against back along that round's own step by a KL of 0.10 each way as the pass measures it, reads **1,067 to 533, +121 ± 9 Elo** (what that is a root nat: below); the step
of the old lesson, taken at the same network's round 5, read -8 ± 9 Elo. Of what the lesson promised along its step two fifths are true, where of the old one's 690 a sixth was in round 2 and nothing in round 5. In the code since 0.83.0 (`tools/finished_turns.py`, `pg_loss.weights_beside`).

*To read a judge along a direction of known worth:* `moved_beside.py` writes how the log probabilities of all the moves of a decision change along it (on the card, 6 minutes for 800 games), `tools/critic.py` its words on the finished turns (4 minutes), and `finished.py` puts the two together by the pass's own weights (no card).

**A unit put right (06:03 on December 31).** The pass measures its step's KL on decisions that the gradient has nothing from, and those are the past selves' in the games against them. On the network's own decisions its steps are longer: round 2's has a KL of 0.0177 where 0.0108 was asked (`moved_beside.py`, 800 new games), so that a root nat of its own decisions gained 83 ± 11 Elo, not 106 ± 14. Round 6's, meant to go 0.10 forward in the match, went 0.177 ± 0.007 (`moved.py`, 400 games). *Corrected at 06:07:* that is on games
that the step was learned from, where a step looks longer than it is (1.7 times, read on December 29: `docs/small_main_prereg_20261229.md`, departure 6). So round 6's gain a root nat lies between 144 and the 189 that I first wrote; 400 new games of the same network will tell. The new lesson's word on round 2's step, +95 ± 6, is so much the nearer to it, and the old one's, +243, the further. The matches stand, and so does what was decided by them.

*What round 6's step does:* 28% of its KL is in the turn's end, which is 7% of the moves: where the network ended its turn it did so with a chance of 0.905, and does with 0.749 after the way forward. It undoes the habit of rounds 2 to 5. Whose decisions the step should be measured on is tested in `../natural_step_20261229/README.md`.

### What an exchange is worth when the turn goes on by itself (registered at 06:43 on December 31, before any of it was read)

**Few pairs hold most of the lesson's weight.** On round 6's games, 1% of the decisions hold 58% of the square of all weights, and the pairs whose two boards differ by more than 0.3 of the result, 0.8% of them, hold 44%. Every exchanged turn was replayed beside the turn as it was played, and what became of its later orders was counted (800 games of each set; along a direction in Elo a root nat, all pairs together +24 ± 5, +69 ± 5 and +95 ± 6):

| pairs in which | of the pairs | of the weights' square | difference, mean and rms, thousandths | the way of rounds 2 to 5 (-78) | the known loss (157) | round 2's step (83) |
|---|---|---|---|---|---|---|
| **a later fight of another unit cannot take place any more** | 6 to 7% | **32 to 41%** | -78 to -94, 148 to 167 | -4.0 ± 1.8 | -0.3 ± 2.3 | +0.4 ± 1.9 |
| one takes place with another outcome | 3 to 4% | 8 to 10% | -45 to -56, 104 to 119 | +1.8 ± 1.0 | +4.1 ± 1.4 | +4.8 ± 1.1 |
| only other walks or recruits are lost or cut short | 8 to 9% | 13 to 14% | -29 to -35, 82 to 95 | +3.0 ± 1.4 | +18.8 ± 2.1 | +7.3 ± 1.8 |
| nothing of the other units' is broken | 80% | 30 to 42% | -6 to -9, 39 to 50 | +44.2 ± 2.7 | +39.7 ± 3.2 | +69.6 ± 3.4 |
| the turn's end was drawn | 1 to 2% | 3 to 5% | -1 to -8, 36 to 53 | -20.8 ± 2.9 | +7.2 ± 1.3 | +12.9 ± 3.3 |

A drawn move that spoils a later attack of the turn as it was played is blamed for a plan that was never its own. On average the pair the other way round makes up for it, but each one is a large number that says next to nothing. How much of a difference is true cannot be told from these tables.

**The test.** 12,000 pairs of the 800 games of round 2's step (more of the large differences, each with the chance that it had to be drawn): the network that played them decides the rest of the turn itself, once after each of the two moves, with new dice, and the judge reads the boards on which it ends (`followed.py`). The difference of its two words is on average what the choice was worth to that player, whatever the recorded turn went on to do.

*What is read:* for a way φ of weighing the pairs in the place of the difference D, its signal against its noise, (Σ c²φθ)² / Σ c²φ², over the same for D, where θ is the difference read after the turns played on and c the pair's part in its decision. That is how much φ gains on a gradient whose noise is that of single pairs.

*The ways, fixed before looking:* 1. no pair that loses a later fight of another unit; 2. large differences shrunk, D/(1 + |D|/d), d fitted on one half of the games and read on the other; 3. both; 4. a mixture with the judge's word right after the move, (1 - λ)W + λD, λ fitted and read in the same way, alone and with 2.

*What decides:* the simplest way within a tenth of the best is taken if it reads 1.3 or more on the halves it was not fitted on, and if its three misses along the known directions add up to no more than 215 (now 202, with 83 for the third). It then goes into the line by a departure, whose match has the last word. *My forecast:* 1.3, 1.8, 1.9, and 2.0 for 4 with 2.

*Tried before it was queued* (14 pairs, on the processor): the network gives the moves that were played the chances that the record has, to 0.005 in the logarithm, and the judge says of the turns as they were played what it said before.

**The network goes on by itself (read at 07:20): next to nothing of an exchanged turn's difference is true.** 24,000 turns were played on (396,765 decisions, 8 minutes) and read. Of the difference D that the lesson works with, **0.053 ± 0.025** proves true, and of the judge's word right after the move, W, which the lesson before it took, 0.30 ± 0.11.

| pairs | share of D's square | of D is true | of W |
|---|---|---|---|
| D over 0.3 of the result | 0.42 | +0.04 ± 0.03 | +0.98 ± 0.29 |
| 0.1 to 0.3 | 0.40 | +0.04 ± 0.04 | +0.42 ± 0.10 |
| 0.03 to 0.1 | 0.15 | +0.05 ± 0.08 | +0.17 ± 0.15 |
| under 0.03 | 0.03 | +0.36 ± 0.21 | +0.27 ± 0.16 |
| a later fight of another unit is lost | 0.42 | 0.00 ± 0.03 | |
| the moved unit's own later order is lost | 0.24 | -0.02 ± 0.06 | |
| nothing is broken | 0.09 | **+0.34 ± 0.07** | |

- **The recorded turn fits the move that was made.** Against the network's own way on, the turn after a drawn move reads 14.3 ± 0.6 thousandths too low, and 72 ± 10 where an attack was played and a walk of the same unit drawn. The pair the other way round takes that out of the mean, but leaves a large number on each pair, and halves what a move owes to its own follow-up: a walk up to an enemy is
  credited half of the attack that comes after it nine times in ten. So the lesson teaches to attack less, and rounds 7 to 11 did (`docs/small_quick_prereg_20261230.md`).
- **The registered comparison decides nothing.** Its yardstick, D's own signal, turned out two errors large, so every ratio to it is open (1.2 to 10, with errors of the same size). No weighing is taken from it. The forecasts of 1.3 to 2.0 were of a D that is mostly true.

**With the same luck (07:37 to 08:25).** Played on twice independently, the two ends differ by 98 thousandths (rms, weighed as in the lesson), nearly all of it luck. `coupled.py` lets the recorded turn be one of the two and plays the other with its luck: every unit has a clock that goes at the rate of its chance to act and keeps what is left on it, and does what it did there unless
its law has changed; fights and recruits that both have get the same dice. Each order is still a draw from the network's own law. The difference comes down to 54 thousandths, on average -0.2 ± 0.7 (D: -14.1 ± 0.6): no fit to the recorded turn is left. The two ways of playing on are independent readings of one truth, so their product tells its size:

- **A choice between two of the network's own draws is worth 25 to 30 thousandths of the result** (rms; its square 600 ± 175 and 900 ± 315), 24 for a unit's own two moves, 29 for two recruits.
- Of the word right after a move, 0.28 ± 0.05 is true: **0.44 ± 0.06 where one unit's two moves are compared, 0.10 ± 0.07 where two units' are.** What another unit would do anyway is credited to whoever does it first.

**The way of rounds 7 to 11 is a fourth direction of known worth: 24 ± 5 Elo a root nat** (903 to 697 forward against back; 0.94 and 0.78 nats on 400 new games). On 800 new games of round 6's network the finished turns promise +188 ± 7 there, the moves played alone, which need no exchange, +78 ± 20, and the results +303 ± 126. So two faults stand one behind the other: **the exchange adds some
110, and the judge's word on the turn's end itself some 54 ± 21** (along the other three: +107 ± 21, -68 ± 22, +46 ± 21).

### Is the judge's first word truer when a turn is taught by its own end? (registered on December 31, 08:42, before its reading)

**Why.** The word right after a move would be the best lesson: eight drawn moves can be weighed at every decision, and none of them carries the luck of the turn's rest. But it credits a move in full that would mostly have been made later in the turn anyway. To learn that, the judge has to tell differences of 25 thousandths, and what it is taught by, the
returns over whole turns, swings by several hundred. On the board on which the same turn ends its own word swings by some 60.

**The new teaching.** Every reading of a turn is taught the judge's own word on the board on which that turn ended. That word counts as much as all of its turn's decisions together, and it is taught the return over the turns that follow (the opening word of the next turn, and a share of 0.88 of what the return says from there on). A game's last turn is
taught the result. The old teaching is `tools/critic.py`'s with λ 0.95 a decision.

**The comparison.** Both teachings start from the judge that all of these readings used, and go once over the same 2,500 games (rounds 7 to 11 of `small_quick`), with the same rate and 16 games a step. Then each reads the boards right after the moves of round 2's step, and its word on the 12,000 pairs is held against the three playings on together.
Of the present judge's word 0.298 ± 0.052 is true there (one unit's moves 0.51 ± 0.10, two units' 0.22 ± 0.05), and it tells 0.15 ± 0.05 of the truth's square.

*What decides:* the new teaching is taken if its word tells at least 1.3 times as much of the truth's square as the old teaching's, and its squared error on the 800 games is at most 0.01 higher. *Forecast:* two units' share from 0.22 to 0.4, and 1.5 times as much of the truth. *If it does not:* the old teaching stays, and the word at the turn's end is
looked at first.

*Tried before:* a first run took its steps inside a game, over some 2,000 readings each. The walk goes from the last turn to the first, so each step learned from one stage of the games alone, and the squared error rose from 0.53 to 0.90 within 500 games. It was ended; steps are over whole games again.

**Result: the old teaching stays.** On the pairs of known worth, after the same 2,500 games:

| | the judge as it was | the old teaching | the new one |
|---|---|---|---|
| true of its word | 0.298 ± 0.052 | 0.236 ± 0.050 | 0.240 ± 0.044 |
| told of the truth's square | 0.146 | 0.103 | 0.096 |
| squared error on the 800 games | 0.4931 | 0.5082 | 0.5091 |
| true, one unit's moves | 0.51 ± 0.10 | 0.51 ± 0.10 | 0.49 ± 0.10 |
| true, two units' moves | 0.22 ± 0.05 | 0.16 ± 0.04 | 0.16 ± 0.04 |

- The two taught judges' words correlate 0.96: 160 steps by the end of the turn say nothing that 160 steps by the returns do not.
- What the judge misses of its turn's later moves (0.73 ± 0.03 of the other draws' sum) shrank under both, to 0.57 ± 0.02 and 0.60 ± 0.02.
- Both judges read these games worse than the one they started from. That one had learned from the rounds next to them; rounds 7 to 11 were played further on.

### A word completed by what the rest of the turn adds (registered on December 31, 09:07, before any game of its trials)

**The idea.** The judge need not learn to look ahead, for the turns that were played show what follows. Nine moves are drawn at a decision and one of them is played: one of the nine at random. So which one it was is an experiment, and what the judge's word still changes by before the turn is over tells how much of its first word on a move stays. Least squares over all moves
played, on nine numbers, each taken less its mean over the decision's nine draws (which leaves everything out that lies in the position):

| what is told, per unit of | step2's games | the known loss' | round 6's | round 6's network, new games |
|---|---|---|---|---|
| a walk's word above the decision's mean | -0.56 ± 0.04 | -0.50 ± 0.05 | -0.54 ± 0.03 | -0.64 ± 0.04 |
| the same summed over its unit's draws, sign turned | +1.00 ± 0.13 | +1.10 ± 0.15 | +0.96 ± 0.11 | +0.84 ± 0.15 |
| a recruit's word | -0.39 ± 0.06 | -0.43 ± 0.05 | -0.39 ± 0.05 | -0.34 ± 0.08 |
| all recruits' sum, sign turned | +1.21 ± 0.35 | +0.59 ± 0.32 | +1.03 ± 0.26 | +1.55 ± 0.38 |
| a fight's word | +0.06 ± 0.04 | +0.02 ± 0.04 | -0.05 ± 0.04 | +0.03 ± 0.03 |
| its unit's sum, sign turned | +1.44 ± 0.33 | +1.75 ± 0.35 | +1.11 ± 0.25 | +1.77 ± 0.31 |

(And how much more or less follows on a fight, a recruit and an end than on a walk: 0.010 of the result at most.) So half of what a walk promises is taken back, what a unit can do anyway is taken off all of its moves, and a fight's outcome stays. The word of every draw is completed by these numbers.

**What is known of it already.**
- *On the pairs of known worth* its differences are half as large (16 thousandths rms for 34) and **0.71 ± 0.12 of them is true, where 0.30 ± 0.05 of the word's was**: 0.94 ± 0.13 for a unit's own two walks, 0.96 ± 0.16 for two recruits, 0.63 ± 0.17 where a fight is among them. It tells 0.19 of the truth's square, the word 0.15.
- *Along the directions of known worth* (Elo a root nat):

| direction | true | the word | the finished turn | **the completed word** |
|---|---|---|---|---|
| way of rounds 2 to 5 | -78 ± 11 | +140 ± 6 | +24 ± 5 | +30 ± 2 |
| known loss | 157 ± 14 | +131 ± 6 | +70 ± 5 | +42 ± 2 |
| round 2's step | 83 ± 11 | +241 ± 7 | +95 ± 6 | +83 ± 3 |
| **way of rounds 7 to 11** | **24 ± 5** | +81 ± 5 | **+188 ± 7** | **+18 ± 2** |

Its misses add up to 229, the finished turn's to 365, the word's to 459. What it cannot mend is the judge's word on the turn's end.

**Two trials in games.** Each takes one step by it and plays the network moved forward against the network moved back, 1,600 games, KL 0.10 each way as the pass measures it.
1. *Round 5's network, round 6's games* (seeds from 834,000): the same games and the same place as the finished turns' trial, which read +121 ± 9, and the old word's, which read -8 ± 9. The completed word takes the finished turns' place if it reads **+105 or more** (the difference has an error of 12, and it needs no exchange of orders). Under +60 it is rejected; between, the
second trial decides.
2. *Round 6's network, 1,300 of its games* (rounds 7's and the 800 played since; seeds from 836,000), where five rounds of finished turns gained nothing. If it reads **+50 or more**, the line goes on from round 6's network by it.

*Forecasts:* +110 ± 30 and +70 ± 30.

**Read: rejected.** *Trial 1* (09:37): 1,030 to 570, **+103 ± 9**, two short of what would have settled it, so the second decides. *Trial 2* (10:14): 833 to 767, **+14 ± 9**, where +50 was asked. The words of both trials were made by `completed.py`. The branch that puts them into the loop (`feature/completed-words`, 336996a5, its CI green) is not merged; the finished turns stay in `main`, and no line
learns by them either.

- *It is mostly the word made smaller.* Along the four directions it says 0.21, 0.32, 0.34 and 0.22 of what the word says. That alone brings the sum of the misses down, and a step of a set length does not feel it. What such a step feels is the direction: the cosine between what is promised and what is true, over the four, is 0.51 for the word, 0.49 for the finished
  turn and 0.60 for the completed word. The sum of the misses was the wrong yardstick.
- *The two steps' gradients agree with each other* (`cross.py`): each promises +97 and +98 Elo a root nat along the other's step, where it promises 192 and 208 along its own. So half of what a step promises itself is its own noise at 3,600 and 2,500 game-sides; at the 900 of a round of 500 games it was seven eighths.

### Did the first of the five rounds still gain? (registered on December 31, 09:12, before its games)

Rounds 7 to 11 together are worth 24 ± 5 Elo a root nat, round 6's step alone some 144. Two matches take round 7's own step and round 11's, each at the network it was made for, forward against back at KL 0.10 each way (1,600 games each, ± 9 Elo, some ± 11 a root nat).
- *Round 7's at 60 a root nat or more and round 11's under 30:* the first steps gained and the later ones walked past the best point. Then steps must be shorter, or be checked by games as they are taken.
- *Round 7's at 30 or less:* the lesson was false at round 6's network already, and what round 6's step gained was there to be had once.
- *Both at 60 or more:* each step gains at its own place and they do not add up; then what a step costs is looked at first.

**Read (09:47): the second case.** Round 7's own step: 789 to 811, **-5 ± 9 Elo**. Round 11's is not played: whatever it read, the case stands.

### Where round 6's gain came from (read on December 31, 10:20 to 10:33; not registered)

**It was a repair.** The move played is one of the nine drawn at a decision, at random. So what an end of the turn is truly worth against a walk drawn at the same decision can be read off what came after (`kinds_worth.py`), in thousandths of the result:

| told by | the network after round 5 | after round 6 |
|---|---|---|
| the judge's first word | -12.5 ± 0.7 | -20.4 ± 0.9 |
| its word on the turn's end | **-7.0 ± 0.6** | -1.1 ± 0.7 |
| the next side's first word | **-11.9 ± 1.8** | -3.4 ± 2.0 |
| its word a turn later | -11.4 ± 2.7 | -3.3 ± 3.0 |
| two turns later | -6.4 ± 3.5 | -3.2 ± 3.9 |

After round 5 the network ended its turns too early; after round 6 it does not, and fights and recruits are worth about as much as walks. The matches at round 5's network show the same: the side that won made more moves a turn (turns 1 to 6, 7 to 12, later). At round 6's network it no longer does.

| match | at the network after | forward | back | Elo |
|---|---|---|---|---|
| way of rounds 2 to 5 | round 5 | 7.1, 8.3, 8.1 | 8.2, 9.7, 9.2 | -63 ± 9 |
| round 6's step by the finished turns | round 5 | 7.6, 9.2, 8.8 | 7.5, 8.3, 7.4 | +121 ± 9 |
| the same games' step by the completed word | round 5 | 8.3, 9.9, 9.4 | 6.9, 8.0, 7.1 | +103 ± 9 |
| the completed word's second trial | round 6 | 7.8, 9.4, 9.0 | 7.6, 9.0, 8.6 | +14 ± 9 |
| round 7's own step | round 6 | 7.4, 8.7, 8.5 | 7.8, 9.6, 9.3 | -5 ± 9 |
| way of rounds 7 to 11 | round 6 | 7.4, 8.6, 8.6 | 8.3, 10.3, 9.7 | +45 ± 9 |

So the likely course: until round 6 the judge read a turn that was ended early as one that still went on, and praised its board ("The mend", above). Rounds 2 to 5 learned to end turns by that, and round 6, the first by the mended view, took it back. Both trials at round 5's network measured this repair, and it could be had once.

**The line as a whole has gained nothing: round 6's network against its start 812 to 788, +5 ± 9 Elo** (10:25 to 10:33, seeds from 838,000).

### What else was read of the judge (December 31, 09:00 to 10:40; not registered)

- **What it cannot tell is which of two units to move.** On the 12,000 pairs, by the next side's first words (a better witness than the closing ones): two walks of two units are 43% of the weight and differ by 32 thousandths (rms), and the word tells 3% of the square; of a unit's own two walks it tells 21%, of two recruits 35%. Among the moves that are no fights a word tells 3.5
  ± 0.4 thousandths of the truth and a completed one 4.2 ± 0.3, where the truth is some 20.
- *Its word on a turn's end is its weakest.* The next side's first word, on the same board, differs from it by 0.11 (rms) and tells the result better (squared error 0.594 for 0.605 on round 7's games, and so on all four sets). The nine numbers told by that word come out the same.
- *A board read afresh in mid-turn is judged no better* than one that it has followed move by move (0.649 for 0.645).
- *What its value head reads tells no more than the word does:* a linear reading of the 384 numbers, about the decision's mean, on games left out, 11 to 12.6 thousandths where the nine numbers alone have 12.7.
- *The nine numbers hold to the end of the game:* of a walk's word 0.55 is taken back by the turn's end, 0.65 ± 0.07 six turns on, 0.62 ± 0.11 by the result.
- *More draws a decision do not pay:* only 0.15 to 0.23 of the lesson's variance comes from which moves were drawn. The rest is which positions the games held.
- *Taught by the differences themselves* (the word on the move played less the mean over the draws, against what the turn's end lies above that mean; direct advantage estimation, https://arxiv.org/abs/2109.06093), 800 games at 1e-4: its words shrink from 15 to 7 thousandths and tell less, 1.4 to 2.3 for 3.2. Such differences are a fifth of the target's noise, so this wants
  far more games. Dropped.
- *The mean of its weights over the last hundred steps* says the same as the weights themselves (correlation 0.990).
- *Every KL here is a decision's,* and a side has some 215 of them in a game.

### Does the judge's word on a single move hold in games? (registered on December 31, 11:15, before any of its games)

How true a word on one move is was read so far by the judge's own later words, on pairs of moves, and by games only along whole directions of the network. A match can ask it of single positions. Side A is round 6's network with a choice: at each decision it draws nine moves from its law, as the play for the lesson does; the judge reads the board after each; the
words are completed by the nine numbers of `completed.py`; and one of the nine is taken with a chance of its share of the draws times exp(word / 0.005). A fight's board is read after twelve throws of dice of their own, six to choose by and six to promise by. Side B is the same network as it plays. Both sample. 1,600 games, ± 9 Elo, seeds from 842,000 (`tilted.py`;
its words agree with those the pass learned from to 0.004 to 0.007 on a stored game).

*It is an instrument and no player.* The judge sees through the fog, so a part of what it gains may be sight that a side does not have.

*What it decides.* The program adds up what its choices promise, so gain by promise is the word's truth at single positions.
- *+50 or more:* the word is good enough there. What is missing is a network that can take it up: a wider one, taught longer on many judged draws.
- *Under +20:* the word fails in games, whatever the pairs said. Then the judge comes first: it must learn more from a game than its result.
- *Between:* neither alone; the judge first where the gain is under a third of the promise.

*Forecast:* +70 ± 30, at a promise of +100 to +130 (on the 800 stored games such a choice promises +102 at 0.01 and +153 at 0.003, at a KL of 0.05 and 0.18 a decision; on the pairs 0.71 to 0.78 of the word was true).

**Result** (12:49, 1,600 games in 30 min): 873 to 727, **+32 ± 9 Elo at a promise of +110** (fights +22, moves +52, recruits +21, ends +15). It tilted 162 choices a game, at a KL of 0.145 each. So 0.29 ± 0.08 of the promise came true, and by the rule the judge comes first. The forecast was too high.

### How true each part of a word is, by what came of it in the games (read on December 31, 12:50 to 13:16; not registered)

**The reading** (`by_truth.py`, no card needed). The move that was played is one of the nine drawn, at random. So its word less the mean word of the draws, times what came later less the word before the move, is on average the word times what the move was worth: the judge's error about the position drops out. The share that is true is that
product over the word's square. Read on 4,900 games that this judge never learned from, at the 924,712 moves where no fight was among the draws (a stored fight's word holds the dice it was thrown with). "Told" is the share times the word's size, in thousandths of the result; what choices are worth is some 20 to 25.

| part of the first word | rms, thousandths | of its squares | true by this turn's end | 1 turn later | 2 to 6 turns | 6 to 12 turns | the game's end | told by 2 to 6 turns |
|---|---|---|---|---|---|---|---|---|
| the word | 16.0 | 1.00 | 0.30 ± 0.01 | 0.30 ± 0.02 | 0.19 ± 0.03 | 0.16 ± 0.04 | 0.18 ± 0.06 | 3.1 ± 0.4 |
| **which walk of its unit** | 7.1 | 0.20 | 0.61 ± 0.02 | 0.57 ± 0.04 | **0.49 ± 0.06** | 0.53 ± 0.08 | 0.57 ± 0.12 | 3.5 ± 0.4 |
| **which recruit** | 4.0 | 0.06 | 0.69 ± 0.03 | 0.66 ± 0.06 | **0.61 ± 0.08** | 0.52 ± 0.12 | 0.63 ± 0.23 | 2.4 ± 0.3 |
| which unit walks | 11.7 | 0.54 | 0.16 ± 0.02 | 0.18 ± 0.03 | **0.05 ± 0.04** | 0.02 ± 0.05 | 0.03 ± 0.08 | 0.6 ± 0.4 |
| recruit or not | 4.6 | 0.08 | 0.20 ± 0.03 | 0.15 ± 0.06 | 0.12 ± 0.08 | 0.15 ± 0.11 | 0.23 ± 0.20 | 0.5 ± 0.4 |
| end the turn or not | 5.3 | 0.11 | 0.31 ± 0.02 | 0.27 ± 0.05 | 0.16 ± 0.07 | 0.02 ± 0.11 | -0.03 ± 0.17 | 0.9 ± 0.4 |

| the completed word | 5.5 | 1.00 | 0.90 ± 0.03 | 0.89 ± 0.05 | **0.70 ± 0.07** | 0.58 ± 0.10 | 0.66 ± 0.16 | 3.9 ± 0.4 |
|---|---|---|---|---|---|---|---|---|
| which walk of its unit | 3.1 | 0.32 | 1.41 ± 0.05 | 1.27 ± 0.10 | 1.13 ± 0.13 | 1.19 ± 0.18 | 1.33 ± 0.28 | 3.5 ± 0.4 |
| which recruit | 2.5 | 0.20 | 1.11 ± 0.05 | 1.05 ± 0.09 | 0.96 ± 0.13 | 0.84 ± 0.19 | 1.06 ± 0.37 | 2.4 ± 0.3 |
| which unit walks | 1.9 | 0.12 | 0.85 ± 0.12 | 0.85 ± 0.18 | 0.32 ± 0.25 | 0.09 ± 0.32 | 0.03 ± 0.48 | 0.6 ± 0.5 |
| recruit or not | 1.1 | 0.04 | 0.80 ± 0.13 | 0.59 ± 0.24 | 0.53 ± 0.34 | 0.75 ± 0.48 | 1.76 ± 0.82 | 0.6 ± 0.4 |
| end the turn or not | 3.1 | 0.31 | 0.29 ± 0.03 | 0.46 ± 0.08 | 0.28 ± 0.13 | -0.04 ± 0.18 | -0.19 ± 0.29 | 0.9 ± 0.4 |

- **The judge knows where a unit should go and what to recruit, about half as well as it says, and that holds to the end of the game.** Which unit should walk now it does not know: more than half of the word's square says so, and nothing comes of it. That is as it should be, for the other units can still move after this one; only the judge does not know it. When to stop
  recruiting or to end the turn it hardly knows either.
- *It was not the turn's own end that misled.* For the two parts that are true, the word at this turn's end says the same as those six or twelve turns later. For the others it says more than ever comes.
- *The luck of the later choices is no part of the noise:* taking each later choice's own word out of what came changes its size by 1 to 2%.

**What the match should have brought.** Each stored move also tells what taking one of its nine draws by the tilt would gain there: nine times its chance, less one, times what came. At the decisions without a fight that is **+67 ± 10 Elo** by the words two to six turns later, +68 ± 14 six to twelve turns later and +102 ± 24 by the results, at a promise of +84.
The match brought +32 ± 9 with everything. So either the choices with a fight among them cost what the others gained, or choices that are right one at a time do not add up when all are taken.

### Do the choices with a fight among them undo the rest? (registered on December 31 at 13:18, before any of its games)

The same match on the same 1,600 seeds, but a fight keeps its share at every decision: only the other moves are chosen among by the judge's word (`tilted.py` without `--fights`).

- *+50 or more:* what a fight is worth is what the judge gets wrong. Its lesson leaves the choice of fights alone until a judge knows better.
- *+40 or less:* right choices do not add up. Where a player follows the judge at every step it comes to boards that the judge has not seen played, and the judge must learn from games of such a player.
- *Between:* both are looked at.

*Forecast:* +55 ± 15.

### Is the judge good enough to say only where a unit goes? (registered on December 31 at 14:02, before any of its games)

**Why.** The judge knows where a unit should go, and which recruit to take, about half rightly; which unit should act now, hardly at all (the table above). That second question also matters less: another unit can still act later in the turn. So here the player draws its own move from its law, which settles the unit, and the judge may only put
another walk of that unit in its place, or another recruit in the place of a recruit. Fights and ends of the turn stay as drawn.

**The other moves drawn for the same unit** (13:51, 800 new games of `pi_0006`, `drawn_beside` on the branch `feature/like-moves`): 0.45 of the walks have another walk of their unit beside them, against 0.39 when the eight draws are free, and the judge's word on where the walk goes is 8.3 thousandths in size against 6.7, as true as before (0.44 ± 0.13
and 0.46 ± 0.13 by the words two to six turns later).

**The match** (`tilted.py --choose like --moves 8`): the same 1,600 seeds as the two tilt matches, from 842,000. The judge reads the boards after the eight likeliest walks of the unit (or recruits) and after the drawn one; each is taken with a chance of its share of the law times exp(half its word / 0.005): the half is the true share. Short tries
promise some 0.003 a choice, and 130 choices a game: about +140 Elo.

- *+60 or more:* what the judge knows adds up over a game. The next line learns by this comparison alone, from moves drawn for the same unit.
- *Under +30:* it does not add up even here. Then the judge has to learn from games of a player that follows it, since what it says of boards that the present player hardly reaches is not true enough.
- *Between:* the log decides (below).
- *Forecast:* +65 ± 25.

**The log** (read by `kept_gain.py`). Both this match and the one without the fights keep the judge's word before every choice of the player that follows it. In plain games these words rise and fall by nothing on average. If the promised gain is real, they rise by it over a game and stay up; if not, they fall back, and the log says where: later in the same turn, over the
other side's turn, or only at the end.

**Result** (played 14:36 to 14:59): 917 to 683, **+51 ± 9 Elo** of +84 promised (moves +70, recruits +15): 0.61 ± 0.11 of it. On the same seeds that is 19 ± 10 more than with every choice left to the judge. The judge chose 138 times a game, at a KL of 0.078 a decision. It lies between the two bars, so the log decides:

| the judged side's turns | promised | the judge's words over its turns: judged games, plain games | over the other side's turns: judged, plain | kept |
|---|---|---|---|---|
| 1 to 4 | +24 | +25 ± 2, +12 ± 1 | -9 ± 3, 0 ± 2 | **+5 ± 4** |
| 5 to 8 | +27 | +16 ± 3, -9 ± 2 | -1 ± 4, +3 ± 3 | **+21 ± 5** |
| 9 to 12 | +15 | +6 ± 2, 0 ± 2 | +1 ± 3, +2 ± 3 | +6 ± 5 |
| 13 to 18 | +11 | +5 ± 2, -3 ± 2 | +2 ± 3, +1 ± 3 | +9 ± 5 |
| later | +8 | +5 ± 2, -5 ± 3 | +3 ± 3, +4 ± 4 | +9 ± 5 |

(Elo, the sum over a game's turns; "kept" is what the judged games have more than 3,200 sides of plain games of the same network.)

**What the judge says of where a unit goes adds up over a game, but for the opening.** From the fifth turn on the judged side keeps 45 ± 10 of the 61 it was promised. In the first four turns it keeps 5 ± 4 of 24: half is taken back within the same turn, the rest over the enemy's. Why is not known: by later words, of both sides' turns, that judge's words on walks are as true in the opening (0.44 ± 0.11 in a side's turns 1 and 2, 0.46 ± 0.09 in 3 and 4) as in turns 5 to 8 (0.49 ± 0.08). So the next line learns by this comparison, with a judge that has learned from more games, and the match without the fights is not played: every choice that it would add is one that the judge says wrongly (the table of parts, above).

### The judge goes on over 36,000 games that it has never seen (begun on December 31 at 13:10; the rule written at 13:18, when the squared errors of its first three rounds were known and nothing else)

It has learned from some 26,000 games of these lines. The first 32 rounds of `small_fifth` (1,000 games each) it has never seen, nor the rounds 8 to 11 of `small_quick` (500 each). It goes over them in this order, every setting as before (3e-5, λ 0.95, a step every 16 games). The judge as it stands after 16 rounds is kept.

*Read* on the 4,900 games above, which neither has learned from: the squared error against the results, and what the completed word tells by the words two to six turns later (3.9 ± 0.4 thousandths now), both as differences on the same games.
- *Taken as the judge* if it tells more by two standard errors of the difference, or if its squared error is lower by 0.005 or more and it tells no less.
- *Forecast:* 0.02 ± 0.01 lower in squared error (0.518 on the fixed set now), 0.5 ± 0.4 more told.

**Result** (read at 14:22, the judge after the first 16 rounds, `truer.py`): **taken.**

| on 4,900 games that neither learned from | the present judge | after 16,000 more games | difference |
|---|---|---|---|
| squared error against the results | 0.5216 | 0.5198 | -0.0017 ± 0.0024 |
| its completed word tells, thousandths | 3.60 ± 0.41 | 4.28 ± 0.42 | **+0.68 ± 0.18** |
| its word as it is | 2.87 ± 0.43 | 3.16 ± 0.43 | +0.28 ± 0.19 |
| which walk of its unit | 3.4, 0.47 ± 0.06 of it true | 4.0, 0.53 ± 0.06 | |
| which recruit | 2.0, 0.51 ± 0.08 | 2.5, 0.56 ± 0.07 | |
| which unit walks; recruit or not; end or not | 0.6, 0.5, 0.8 | 0.3, 0.4, 1.1 | |

What came later is the mean of the two judges' words here, so some of the gain may be the new judge agreeing with itself; by the games' ends it is +0.69 ± 0.44. A step's promise goes by the square of what is told: some 1.4 times as much. My forecast of the squared error was far off. It fell by 0.008 on the games of earlier networks, whose like the judge had now seen
more of, and not at all on today's network's own (+0.001 ± 0.003 on 3,300 games). So the squared error says little about how well a judge tells moves apart.

### The judge learns what each move changed (registered on December 31 at 13:24, before its run)

**Why.** Which unit walks now, whether to recruit and whether to end the turn make up 73% of the square of the judge's word on a move, and hardly any of it comes true (the table above). The judge is taught who is winning on each board. Its error there is ten times what a move is worth, and it is much the same before a move and after it, as is the luck of
the game that follows. So the judge also learns the *change*: its estimate on the board after a decision less that on the board before it, against what came later less its estimate before. The level of the position drops out. For choosing a move only the order of the boards counts, and learning their levels alone can spoil it (Weaver and Baxter,
https://arxiv.org/abs/2512.08855, who set it beside Bertsekas's differential training). It needs no drawn moves, so every stored game can teach it, and nothing is fitted beside the network.

**How.** For each decision whose turn goes on or is read as over: ((G - v) - (w' - w))², where w and w' are the estimates before and after, v is w held still and G the λ-return from the board after, at λ 0.9. Their sum has the weight 16 beside the cross-entropy's sum: one over twice the square of what such changes scatter by, about 0.18. A reading of 512 games
before the run says how long the two gradients are; if one is more than twice the other the weight is set to make them alike.

**The run.** The same 16 rounds of `small_fifth` in the same order, from the same judge, as the plain lesson above.

**What decides,** on games that neither has learned from, by the words two to six turns later, at the decisions with no fight among the draws:
- *Taken* if its word as it is tells at least what the plainly taught judge's completed word tells, less one standard error of the difference: then the nine numbers of `completed.py` fall away. Or if its completed word tells more by two standard errors.
- *Not taken* if its squared error against the results is worse by more than 0.005.
- *Forecast:* the false parts shrink to a third of their size, and the word as it is tells some 4 thousandths.

**The weight stayed 16** (14:24): on 192 games the gradient of the results' lesson was 0.131 long, that of the changes at this weight 0.183.

**It broke the judge** (stopped at 14:36, after five of the 16 rounds). In the first 320 games its squared error went from 0.56 to 0.66, then to 1.02, and it stayed at 0.89 with a word near 0 on every board: the players' own estimates stand at 0.65 there, the plainly taught judge at 0.57. There is nothing to read of it.

*Probably the lesson itself is at fault, in how it was built.* The difference (G - v) - (w' - w) is the miss of the board *after* the decision, G - v'. The lesson moves the later board's estimate towards G, and the earlier one's by as much *away* from it. A board in the middle of a turn is the later one of one decision and the
earlier one of the next, so on average the two pushes cancel. The first board of a turn is only ever an earlier one: whatever the judge has wrong about it, it learns more of. Whatever weighs more at a turn's start than at its end (all that hangs on the moves the units have left) then grows by itself, unless the results' lesson holds it
down, whose pull on a board is some 24 times weaker at this weight. So the level of a position does *not* drop out, as I had written.

*The mend* takes the changes from one side's turn to the other's as well: a turn's first board is pulled by its own miss, and the board that closed the turn before is held against it. Then no direction grows by itself, whatever the network shares between boards (the sum of the pushes along any direction f is half of the first f squared, the last
squared and all the squared steps between them: never less than nothing). But the push on a board is then its next change alone, less a tenth of what comes later: nearly the lesson of the shortest returns, which had made the judge worse (above, "Shorter returns make it worse"), though there without the results' lesson beside it.

*To show the cause* (`CHANGES_CHAIN`, registered at 14:48): the mended lesson over the first two of the 16 rounds. If the squared error on the second round, read before it is learned from, stays within 0.01 of the plainly taught judge's on the same games (0.547), the missing pull was the cause. The mended lesson goes on over all 16 rounds only
if on that round what came of a move, told from its own change, comes nearer to one for one than with the plain lesson by more than two standard errors.

**The mend did not help, so the cause is another one, or not this one alone** (14:59 to 15:04). The mended lesson broke the judge in the same place: squared error 0.82 after 160 games, 1.14 after 320, then 0.89 to the end of the first round and through the second. The gradient overflowed at a loss scale eight times lower than the plain lesson's, so the steps may simply have been far too long for what Adam expected from its earlier ones (not shown). It is not looked into further: put right, this lesson is nearly that of the shortest returns. **Not taken.**

### The judge learns what becomes of every unit (registered on December 31 at 13:43, before its run)

*Put off at 18:52 on December 31, before its run:* what the judge misses on a unit's walks does not go with the strikes on it or the hitpoints they would take
(`../judge_sight_20261231/README.md`), so a lesson on hitpoints is not where I now expect its word on moves to gain. The card goes to a test of size and to the long teaching first.

**Why.** Where a unit goes is what the judge knows best, and even there it knows only some 13% of what the walks are worth (their truth's square). A walk is good or bad by what the enemy does to the unit and what the unit does to the enemy in the next turns. The judge is told one result a game, and has to find that in it. KataGo's networks learned
faster by a good part once they also said who would own each point of the board at the end (https://arxiv.org/abs/1902.10565): the parts of a board tell what one result cannot.

**How.** One linear layer more, on each unit's own row at every reading of the game as it was played: its hitpoints as a share of the most it can have when the next side's turn begins, and 2, 4 and 8 side-turns from now, 0 if it is dead by then. In 40 games 1.6, 5, 13 and 26% of the units read were dead by then. The game itself tells this.
Training alone uses the layer. The judge's word stays who wins, and is taught by results alone: no unit is worth anything beforehand. The lesson's weight is set once, after the first set, so that its gradient of the network is as long as that of the results.

**The run.** The same 16 rounds in the same order from the same judge as the two before it, 3e-5, everything else as there; the new layer alone learns at 1e-3.

**What decides,** on the same 4,900 games, against the plainly taught judge:
- *Taken* if its completed word tells more by two standard errors of the difference (by the words two to six turns later), or if its squared error is lower by 0.005 or more and it tells no less.
- *Forecast:* the completed word tells 4.6 in place of some 4.2 thousandths; the squared error 0.005 lower.

If both this and the changes are taken, the judge learns by both from then on, over the rest of the stored games: 118,000 more of the small network's own that it has never seen, 74,000 of them the simple loop's last 576 rounds. They open as they are.

**Taken up again on January 1, for units and villages** (registered at 06:42, before its run). That the judge's misses do not go with plain facts of the board speaks against showing it more facts. It does not speak against a lesson that shapes what its layers compute, which one result a game does slowly. In KataGo's own comparison the targets for who will own each point and for the score were worth a factor of 1.65 in learning (https://arxiv.org/abs/1902.10565).

*How* (`tools/critic.py --parts SHARE`, branch `feature/judge-learns-parts`): one linear layer on the rows of the units and the villages says how the board will stand when the side-turns 1, 2, 4 and 8 from now begin: a unit's hitpoints as a share of its most (0 if it is dead), and whose each village is. What lies beyond a game's end is not asked. For every reading the cross-entropies are averaged over its turn's units and the four distances, the same over its villages, and the two sums join the results' own with the weight SHARE. Training alone uses the layer. The judge's word stays who wins, taught by results alone.

*What the rows know already* (twelve games of `like_06`, the judge before the 21,000 recent games, hexes within 1): a linear layer fitted to them explains 0.63, 0.48, 0.30 and 0.16 of the units' variance 1, 2, 4 and 8 side-turns ahead, and 0.87, 0.75, 0.56 and 0.40 of the villages'. With that layer the lesson's gradient of the network is 1.07 long where the results' is 0.79 (weight 1), at a cosine of 0.055: it asks for something else. The optimizer divides by the whole gradient's size, so a strong second lesson slows the first. *SHARE is 0.5*, two thirds of the results' length.

*The run:* the control's 21,000 games from the same judge in the same order, in the form and at the rate that the two trials before it leave, then the same 4,800 games. *Taken* if it tells more of the walks by two standard errors of the difference and no less of the recruits, by the mean of both judges' later words (λ 0.95). *Forecast:* +0.1 ± 0.4 thousandths on the walks. If it is taken the judge goes on with this lesson in the long teaching and in the line.

**Not taken** (read at 10:02 on January 1, over the 7,200 games and against `more_third`, by the one number as 0.92.2 set it: two standard errors more were asked). Thousandths of the game's result that the words tell:

| | the results alone | with units and villages | difference |
|---|---|---|---|
| walks (766,714) | 4.63 | 4.56 | -0.08 ± 0.15 |
| recruits (105,159) | 7.53 | 7.54 | 0.00 ± 0.18 |
| both | 5.00 | 4.93 | **-0.07 ± 0.13** |

The lesson itself was learned (its cross-entropy fell from 0.76 to 0.44 in the 21 sets), a set took a sixth longer, and the squared error on the results stayed where it was. So knowing what becomes of a board's parts is not what the judge lacks. KataGo's gain from such targets came in networks that began with nothing; this one began with what some 80,000 games had taught it. The code stays on its branch (`feature/judge-learns-parts`), unmerged.

### The judge learns at a rate that falls (registered on December 31 at 14:48, before its run)

**Why.** The rate of 3e-5 was chosen by the squared error after 1,000 games, where 1e-4 stood 0.006 worse after a rough start without a warm-up. Since then two things were learned: the squared error says little about how well a judge tells moves apart, and the average of the judge's weights over 100 steps reads no better than the last
ones, so its steps may well be too short rather than too noisy. The usual course of a rate rises quickly, and falls to nearly nothing so that the last steps average the noise out. The judge has 136,000 games before it, so what its rate is worth counts.

**The run.** The plain lesson over the same 16 rounds in the same order from the same judge; only the rate differs: from 2e-6 up to 1e-4 over 50 steps, then down half a cosine to 5e-6 at step 1,008, the last one (`rate.py`, RATE=1e-4,50,1008,0.05,1633).

**What decides,** on the same 4,900 games, against the plainly taught judge at 3e-5:
- *Taken* if its completed word tells more by two standard errors of the difference, or if its squared error is lower by 0.005 or more and it tells no less. Then the long teaching follows such a course over its whole length.
- *Forecast:* +0.3 ± 0.4 thousandths told, the squared error 0.003 lower.

### The same board, read by both sides (read on December 31 from 15:14 to 15:26, not registered; the trial registered at 15:26, before its run)

**Put right at 15:52 on the same day: what this section describes is the moment at which the judge's teaching was stopped, and nothing that it has learned. The judge before it shows none of it. The next section says why, and the lesson was stopped after 8 of its 16 rounds.** (The judged match was played with the judge before it, so its loss in the opening has another cause.)

**What was read** (`swing.py`; the judge after 16,000 more games, the 4,900 games that it has not learned from). How much of its word on a move comes true, by what it says at the end of each following turn, by the side whose turn it was, and at the beginning of the next one, by the other side:

| which walk of its unit | this turn ends | the other side begins | and ends | the own side begins | and ends | the other begins | and ends | the own begins | and ends |
|---|---|---|---|---|---|---|---|---|---|
| all turns | **0.68** ± 0.02 | **0.23** ± 0.04 | 0.21 ± 0.05 | **0.61** ± 0.05 | 0.53 ± 0.05 | **0.18** ± 0.06 | 0.19 ± 0.06 | **0.54** ± 0.06 | 0.55 ± 0.06 |
| a side's turns 3 and 4 | **0.54** ± 0.04 | **-0.38** ± 0.07 | -0.44 ± 0.09 | **0.54** ± 0.07 | 0.45 ± 0.09 | **-0.35** ± 0.11 | -0.31 ± 0.13 | **0.55** ± 0.13 | 0.65 ± 0.14 |

It goes on like that for as long as was read, and for recruits and for which unit moves as well. **What a move was worth cannot swing with the side that reads the board.** The jumps lie where a turn passes: the board on which one side ends its turn is the one on which the other begins, but for healing and income, and no die is thrown between the two. Within a turn the words hold.
So the judge likes the walks of the side by whose eyes it reads, or thinks too little of the other side's. This is a fault of its own and no luck. Some 37% of all that its word changes by along a game, in squares, happens at these passings, where nothing happens.

- The truth lies between: by as many words of the one side as of the other 0.35 ± 0.05 of the word on a unit's walk comes true, by the game's end 0.39 ± 0.12. In a side's turns 3 and 4 it is 0.05 ± 0.10, in the others 0.37 to 0.47. That is where the judged match lost what it was promised.
- "2 to 6 turns later" in the tables above are ends of the own side's turns only, so they flatter every word a little. `by_truth.py` and `truer.py` now also hold a word against the ends of the next six turns, three of each side ("1 to 6"). By that the judge after 16,000 more games tells 3.71 thousandths where the one before told 2.88 (+0.83 ± 0.17), more than by the old measure (+0.68 ± 0.18).
- **The rules of the two trials that wait (the units' fates, the falling rate) are read by "1 to 6" too.** This is written before either has begun.

**Why the plain lesson leaves it.** A turn's last reading is one of some fourteen, and it is taught its return, which holds the next side's first word to a twentieth and else the luck of the turns that follow. An estimate should be held to the next one the harder, the less happens between them (Ueno and others 2011, "Generalized TD learning", https://jmlr.org/papers/v12/ueno11a.html, derive the weights with the least error). At the passing of a turn nothing happens.

**The lesson** (`tools/critic.py --joint 1`, branch `feature/joint-lesson`): the word on the board on which a turn ends is taught the next turn's first word, by the same cross-entropy, and counts as much as all decisions of its turn together. The first word is the teacher since it is the better one: on round 6's games the results lay 0.81 ± 0.04 of the way towards it.
Everything else is the plain lesson, and it learns nothing that holds a game's luck.

**The trial:** as the others, from the judge of 1,633 steps over the same 16 rounds in the same order, λ 0.95 and 3e-5; read on the same 4,900 games against the plainly taught judge.

- *Taken* if its completed word tells more by two standard errors of the difference ("1 to 6"), or if its squared error is lower by 0.005 or more and it tells no less. Then the long teaching goes on with it, together with the other lessons that are taken.
- *Forecast:* 4.5 thousandths told in place of 3.7, the two words on the same board 0.06 apart in place of 0.11 (rms), the squared error 0.003 lower. The swing gone to less than half.
- *If the swing goes and it tells no more:* what is wrong with its words on moves lies elsewhere, and the lesson is dropped.

### The judge's teaching rings, and its last step freezes the swing (found on December 31 from 15:36 to 15:47; its two runs registered at 15:52, before either began)

**What was seen.** By the judge after 16,000 more games each reader finds its own side better by 0.045 than it is, on average over all boards where a turn passes. The judge before it says the same to both on the same games (round 6's):

| judge | closing word, for the side that has moved | next first word, for the same side | results | the two words apart (rms) |
|---|---|---|---|---|
| of 1,633 steps | -0.002 | -0.001 | -0.003 | 0.119 |
| of 2,641 steps | **+0.045** | **-0.044** | -0.003 | **0.159** |

- It is not the games: over each of the 16 rounds that it learned from, the judge read both words rightly before each step (means within 0.003 of the results). When it was finished it read five of the very last games with the same leaning, +0.030 and -0.058.
- It is not the drawn moves: without them it says the same (four games on the processor).

**Step by step** (the games' order rebuilt, 16 games a step, 1,008 steps): the leaning is nothing on average and swings around it by 0.013 to 0.025 in every round (chance would give 0.005 to 0.007), up to 0.058. From one step to the ones after it, it correlates by +0.42, -0.39, **-0.76**, -0.41, +0.28, **+0.65**: a swing of 6.5 steps, 81% of its power at periods of 5 to 8. This is how a step with momentum moves along a direction that is much stiffer than the others: what all boards have in common is moved by all weights at once, so each step overshoots, and the next ones bring it back. The noise of 16 games keeps it going.

**So every judge that was read here is one moment of a swing.** The one of 1,633 steps was stopped at a calm one, the one of 2,641 near a top.
- The to-and-fro of the word on a walk (the section above) belongs to that moment too: the earlier judge's words come true by 0.61, 0.52, 0.57, 0.62, 0.48, 0.45, ... at the ends and beginnings of the following turns, over both sides 0.52 ± 0.05 (recruits 0.63 ± 0.06).
- Comparisons between judges hold this luck as well: that of the longer teaching, of the lesson on what a move changed, and the choice of 3e-5 over 1e-4 on December 30. (By its period the rate times this direction's stiffness is 8.3; with momentum 0.9 a swing grows without end from 38 on. At 1e-4 it would be 28, and a direction half again as stiff would be past the end.)

**The remedy is old: the running mean of the weights** (Polyak and Juditsky 1992). Over 100 steps a swing of 6.5 steps vanishes. It had been tried on the earlier judge and dropped, since the mean said the same of moves (correlation 0.990): it had stopped at a calm moment. Its squared error was the smaller one even so (0.4897 for 0.4931), and its leaning gone.

**Registered** (`wesnoth_runs/tools/averaged.py`: means with decays 0.99, 0.995 and 0.998 beside the plain teaching, which they do not touch):

1. *The plain lesson goes on* from the judge of 2,641 steps over the next 16,384 stored games that it has not seen (rounds 465 to 592 of the simple loop, the oldest of the 136,468). It is the first part of the long teaching. The mean of decay 0.99 is read on the 4,900 games.
   *Forecast:* the leaning under 0.01, the two words 0.115 apart, no to-and-fro (own and other eyes within 0.15 of each other), 4.6 ± 0.3 thousandths told ("1 to 6") for 3.71, the squared error 0.514 for 0.5198. **If the to-and-fro stays in the mean, this explanation is wrong.**
   *Result (17:12): the swing is gone from the mean, so the explanation holds.* Its words on which walk come true by 0.73, 0.66, 0.64, 0.62, 0.60, 0.64, 0.64, 0.60, 0.65, 0.69, 0.65 and 0.62 at the ends and beginnings of the next six turns: no more to-and-fro between the two sides' eyes. The leaning is +0.010 to +0.017 at the next side's first word (0.045 before), nothing at the closing word; the two words lie 0.111 apart.
   It tells **4.30 thousandths for 3.63** ("1 to 6", completed; +0.67 ± 0.16), as it is 3.38 for 2.59 (+0.79 ± 0.17), and its promises along the known directions lie 112 off the truth for 130 (`known_ways.py`). *But its squared error did not fall:* 0.5222 for 0.5198 (+0.0023 ± 0.0022): lower on the games of matches and of new plays, higher on rounds 6 and 7 of `small_quick`. The 16,384 games are the oldest of all, played by much earlier networks, and a judge that learns at a fixed rate leans towards what it read last (as I take it; not shown). So the long teaching must end on the games of today's network.
   **Taken:** a judge is the running mean (0.99) of the weights that learn, in the teaching and in the loop (0.84.0).
2. *The units' fates beside the result*, from the same judge over the same games, with the same means. It takes the place of the trial registered at 13:43, which had not begun. *Taken* if its mean tells more than the plain lesson's by two standard errors of the difference, or if its squared error is lower by 0.005 or more and it tells no less.

3. *A step that is as long in every direction* (registered at 16:17, before its run; `wesnoth_runs/tools/soap.py`): SOAP in Adam's place (https://arxiv.org/abs/2409.11321), from the same judge over the same games, with the same means. Adam divides each weight's gradient by its own size, and in every weight that size comes from the one direction that all boards share (the first axis holds 0.65 of a matrix's squares), so what tells boards apart is learned by small steps, and the rate cannot rise because of the swing. SOAP does the same along the axes in which each matrix's gradients vary. Its first 64 steps are Adam's; then the matrices learn at 1e-4, the rest at 3e-5 as before.
   On a made-up problem of this kind (one pass, 16 games a step, noise as large as the truth) the mean of its weights left 0.05 of the differences between boards untold where Adam's best rate left 0.09, with a strong common part; with a weaker one the two were alike.
   *Taken* by the same rule as 2. *Forecast:* 0.3 ± 0.4 thousandths more than the plain lesson.
   **Result (21:38 on December 31): taken.** Over the 4,900 games the mean of its weights tells 5.49 ± 0.42 thousandths of the result of a move by its completed word where the mean of Adam's tells 5.07: **+0.42 ± 0.12**. Its word as it is tells 0.36 ± 0.12 more, and which walk a unit should take 5.2 where Adam's judge has 4.8. The squared error is the same (0.5231 for 0.5222). A step costs a fifth more, all of it the new axes: 13 s on the processor after every 16 steps.
   Along the six directions of known worth its word comes only a little nearer to the truth: 101 Elo off for 110, a cosine of 0.56 for 0.55. So it tells more of single moves, and what the small network can take up of that errs as before.
   The recent games are taught by it from here on (`wesnoth_runs/long_20261231/soap`), unless the whole natural step registered below does better.
   *In `main` since 0.86.0* (`wesnoth_ai/soap_after_adam.py`, `tools/critic.py`, whose `--turned-lr` is the matrices' rate). On the same gradients its weights are the trial program's to 1e-7. The new axes come from numpy there: 9 ms a matrix, where the ROCm build's own routine on the processor took 90 to 500, which
   was all of the fifth that a step cost more.

4. *Steps three times as long* (registered on December 31 at 23:13, before its run). What a judge can learn is not used up: on 60 million stored boards a difference of a hundredth between sibling boards stands far above the noise of the results, yet the words tell a fifth of what choices are worth. So what bounds it is how fast it learns, not how much
   there is to learn from (as I take it; not shown). Where Adam rang at a higher rate, SOAP's steps are of one length along every axis and the mean takes out the swings that are left. So the first part of the long teaching, 21,000 recent games (`small_ends` 20 to 22, `small_fifth` 17 to 32, `small_quick` 8 to 11), is learned twice from the same judge: at 1e-4 for the matrices
   (`long_20261231/more`) and at 3e-4 (`long_20261231/more3`, `--turned-lr 3e-4`).
   *Read* on 4,800 games of today's network with eight like moves drawn at each decision, which neither has learned from (`like_06` and rounds 1 to 8 of `small_like`): what each tells of which walk and which recruit, held against the mean of both judges' later words (λ 0.95).
   *Taken* if it tells more of the walks by two standard errors of the difference, and no less of the recruits. *Forecast:* +0.3 ± 0.3 thousandths.
   *A cheap look first* (registered on January 1 at 00:45, before it ran). What SOAP's stretch of 16,384 games changed in the judge is carried on by itself: start + 2 and start + 3 times the change, no game learned from. If the steps are too short, the farther judges tell more. Beside them the mean over 500 steps in place of 100 (`avg_0.998.pt`). All four read 2,300 games that none has learned from (`like_06`, rounds 1 to 3 of `small_like`; `judge_further_20270101/read`), told against the mean of the four judges' later words, λ 0.95. *What decides:* a judge that tells more of a unit's walks than today's by two standard errors, and no less of the recruits, enters the line; and if it is one of the farther ones, the trial above goes to 3e-4 against 1e-3 in place of 1e-4 against 3e-4. *Expected:* +0.3 ± 0.3 thousandths for twice the change.
   **Result** (01:14): the farther, the less. On 251,646 walks today's judge tells 8.44 thousandths, twice the change 1.21 ± 0.31 less, three times 4.50 ± 0.52 less, the mean over 500 steps 0.23 ± 0.13 less. On 38,232 recruits 12.42; +0.12 ± 0.63, -2.28 ± 1.04, -0.50 ± 0.24. The judge stays, and the trial keeps its two rates.
   **Put right at 01:50: the two farther judges tell nothing of the rate.** The judge the stretch began from was the weights of a last step, with the swing of that moment in them (item 1; judges are means since 0.84.0). What the stretch changed holds that swing's removal too, and twice the change puts it in again the other way round. Only the longer mean's reading stands, and the trial of the two rates is the test.

   *Its place and its form* (registered at 06:42 on January 1, before its run). It comes before the line after all, because the long teaching now comes before the line too (`docs/small_judged_prereg_20270101.md`), and what its steps are worth counts for all of that. It is run in the form that the trial of the map near units leaves: if that form is taken, with `--hexes-near 1` and held against the judge taught so at 1e-4 (`long_20261231/more_hexes`); if not, as registered. The rule and the forecast stay.
   *What speaks for longer steps* (read at 05:36, not registered). Of the control's movement from one set of 1,000 games to the next, the part that goes the same way as the movement 8, 12 and 16 sets later is 0.08, 0.07 and 0.07: a steady drift under the noise. Over its 21 sets the judge went 8.7 in squared length where steps without a common way would have made 4.1.

   **Result** (08:23 on January 1): **by the rule, not shown.** The games were learned in 44.0 minutes for 45.2. Of 498,140 walks the judge taught at 3e-4 tells 5.39 thousandths for 5.16, +0.22 ± 0.15: one and a half standard errors where the rule asks for two. Of 71,533 recruits it tells 8.64 for 7.80, +0.84 ± 0.26. The other readings point the same way: more of what its words set apart is true (0.61 for 0.54 of the walks, 0.85 for 0.72 of the recruits), and along the way of `small_like`'s eight rounds it promises +109 ± 5 for +133 ± 5 at the start, where games said +76 to +145, and +21 ± 4 for +48 ± 4 at the end, where games said about -35.

   *Fresh games decide* (registered on January 1 at 08:23, before they were played). The rule looks at walks alone, and a round's step is made from walks and recruits together. So from here on a judge's form is decided by **one number: what its words tell of all the choices that moves were drawn for,** walks and recruits in one sum. On the 4,800 games read so far it is 5.84 for 5.53, +0.31 ± 0.13. I chose that number after I had seen them, so they cannot decide. The line `small_judged` begins with a round of 2,400 games of its starting network (2,000 against itself, 400 against past selves, eight like moves drawn at each decision). It is played now, while its judge is still being taught, and both judges read it; none learns from it before. *Taken* if on these games alone the higher rate tells more by one standard error or more. (If the gain is what the other games show, 1.7 of them are expected; without any gain this happens one time in six.) The games cost nothing: the line needs them as they are.

   The same games join the test of the two trials to come, what becomes of every unit and the other end of the board. Both are decided by the one number too, over all 7,200 games: the first is taken if it tells more by two standard errors; the second if it tells at least 0.35 thousandths more, a third of what the 21,000 games added when they were new, and two standard errors more than nothing.

   **Result on the fresh games** (08:48 on January 1): **not taken; the rate stays at 1e-4.** Of their 302,200 choices the judge taught at 3e-4 tells 4.48 thousandths for 4.41, +0.07 ± 0.20, where one standard error was asked: +0.80 ± 0.39 on the 33,626 recruits and -0.03 ± 0.22 on the 268,574 walks. Over all 7,200 games it is +0.23 ± 0.11: +0.83 ± 0.21 on the recruits and +0.14 ± 0.12 on the walks. So longer steps tell more of what to recruit, and of where to go hardly anything.

The trial of a falling rate is not run: the mean does what it was for.

### The judge's own lesson knows its errors, and it hardly learns them (read on December 31 from 16:19 to 16:23, not registered; a trial registered at 16:28, before its run)

Matches have told what five directions in the small network's weights are worth. The judge's words on the moves drawn in stored games promise something along each. So do the returns that the judge itself is taught by, after the very moves that were played: they are far noisier, but no word on a move enters them. All in Elo a root nat, over 400 to 1,600 games each:

| direction | truly (matches) | the judge's word on the moves played | after 16,000 more games | the returns it is taught (λ 0.95) |
|---|---|---|---|---|
| the way of rounds 2 to 5 | -78 ± 11 | +125 ± 8 | +109 ± 9 | **+27 ± 25** |
| the known loss | 157 ± 14 | +128 ± 8 | +116 ± 8 | **+123 ± 24** |
| round 2's step | 83 ± 11 | +239 ± 10 | +222 ± 10 | **+131 ± 26** |
| the way of rounds 7 to 11 | 24 ± 5 | +90 ± 7 | +45 ± 8 | **+17 ± 26** |
| the completed word's second step | 22 ± 14 | +165 ± 11 | +184 ± 11 | **-6 ± 29** |

- **The returns come near the truth where the word is far off:** on the same moves they differ from the word by -98 ± 25, -5 ± 22, -108 ± 26, -72 ± 26 and -171 ± 28. In 400 to 1,600 games. So what is wrong stands plainly in the judge's lesson.
- **It learns next to nothing of it.** After 16,000 more games the same differences are -87, +3, -82, -31 and -163. By all the draws, the promise of "which unit walks now" went from 90 to 89, 56 to 44, 90 to 81, 16 to -4 and 47 to 43, though hardly any of it is true.
- `known_ways.py` reads all of this. By the words on all the moves drawn the judge's promise lies 139 off the truth (the root of the mean square over the five), after 16,000 more games 130.
- *Why, as I see it (not shown):* two boards that differ by one move are nearly the same board. What sets them apart is a small part of what the judge reads, and its slope is drowned in what all boards share. So a plain lesson, which only ever sees the board after the move that was played, learns it last. More games of it are a slow way: at this pace some 100,000 to take away two thirds.

So the judge is to be taught the difference itself. **The trial** (`wesnoth_runs/tools/moves_lesson.py`): beside the plain lesson, whatever a return teaches the board after the move that was played, the boards of all moves drawn at that decision are pushed the other way, each by its share. The level that they have in common drops out, and what is left is the regression of what
a move is worth, over the mean of the policy's own draws, on what came of the one that was played (direct advantage estimation, https://arxiv.org/abs/2109.06093, here on the boards after the moves). Nothing is fitted beside the network, and no other judge's words are used. Its gradient is made as long as the plain lesson's, measured on the first four steps. It is not the lesson of what a move changed (above), which held a
board against the one before it.

*Over* rounds 8 to 11 of `small_quick` (2,000 games with eight drawn moves, which no judge has learned from), from the judge that the first part of the long teaching leaves; the mean of its weights (decay 0.95, since the run has 125 steps) read on the 4,900 games.
- *What decides:* the misses along the five directions, promise less truth. The lesson does what it is for if the root of their mean square falls by a fifth or more against the judge it began from, and the word as it is tells no less ("1 to 6").
- *It is out* if the squared error against the results is worse by more than 0.003.
- *Forecast:* the misses fall by a quarter; the word as it is tells 0.3 thousandths more.

(After the registration, on one game on the processor: the plain lesson's gradient is 138 times as long as the part that sets the moves apart. The trial's first start was ended after two minutes, before it had learned from a set: its weight had been measured through drawn rows, whose threshold is made for the plain lesson, so that their noise was measured, and came out at 13. Measured over every row it is some 70. The trial began again at 17:16, in `moves_20261231/b`. As Adam's scales see them, its steps are some three times as long as the plain lesson's.)

*Result (17:55): out, by a hair on each count.* Over the five directions the promises lie 90 off the truth for 112: 19% less, where a fifth was asked. The squared error is 0.5255 for 0.5222 (+0.0033 ± 0.0023, 0.003 allowed), nearly all of it on the games of round 2's step (+0.0125) and of the known loss (+0.0070). The word tells 0.2 ± 0.2 thousandths more ("1 to 6"), as it is and completed.

*What it learned is mostly to say less* (`set_apart.py`, 17:51 to 18:00). It sets the moves of a decision 17.5 thousandths apart for 21.7, every part smaller by about a fifth. By the old judge's returns on these games 73% of that is true for 58%, but it points at the better move no better than before: told +0.10 ± 0.08 of 12.7 thousandths, and of which walk a unit takes -0.22 ± 0.08. A policy's step of a set length does not feel the size of the words. So the registered measure was ill chosen, since a word that is only smaller misses less. The cosine between promises and truths over the five directions does not see the size: 0.55 before, 0.57 after. `known_ways.py` tells it from now on, and it is what later trials are read by.

*How far ahead must a return look to see what the word does not?* (18:00, not registered) The same reader, the mean judge's words, the six directions, returns of other lambdas after the moves that were played:

| after the move played | off the truth (root mean square) | of it the games' noise | cosine with the truth |
|---|---|---|---|
| the word itself | 110 | 9 | 0.53 |
| returns, λ 0: the word one decision later | 94 | 12 | 0.50 |
| λ 0.5 | 74 | 13 | 0.63 |
| λ 0.8 | 56 | 17 | 0.76 |
| λ 0.87 | 50 | 20 | 0.79 |
| λ 0.92 | 47 | 24 | 0.81 |
| λ 0.95 | 48 | 29 | 0.81 |
| λ 0.97 | 53 | 36 | 0.77 |
| λ 0.99 | 72 | 60 | 0.66 |
| λ 1: the game's result | 162 | 152 | 0.68 |

What the judge does not see on the board right after a move shows in its own words some five to twenty decisions later. All four judges' returns read alike from λ 0.8 on. The one direction that stays far off is the way of rounds 2 to 5 (+90 at λ 0.95).

*One whole step in place of 125 small ones* (registered on December 31 at 17:50, before its run; four of the five sets of the trial above were read by then: there the small steps set moves apart better, by 32.2 ± 2.4 millionths of a squared result a decision as the old judge's returns tell it, and their squared errors were worse on three of the four). The judge stands still while the same lesson's gradient is summed over the same 2,000 games, but for 96 that are kept aside. Then one step is solved from it by 20 products with the lesson's own curvature plus that of the judge's words, as the policy's natural step is (`wesnoth_runs/tools/solve_moves.py`): so a change that sets moves apart as the returns ask is charged for whatever else it does to the words. The games are dealt into two halves, each with a solution of its own; what one half's promises on the other half's games is true of new games, and it sets the step's length.
- *What decides:* the share of its promise that is true. Under 0.1, 2,000 games hold too little for this network, and more games are the remedy, not another way of stepping. Otherwise the judge that the step makes is read on the 4,900 games. *Taken* in the small steps' place if it gains as much on moves there, with a squared error no worse than 0.003 above the judge it began from.
- *Forecast:* 0.3 of the promise is true; it gains half of what the small steps gained; the squared error does not move by more than 0.001.

*Result (18:21): out by the rule, and the run does not show why.* After 20 products a half's step promises 0.178 and 0.091 on its own games and -0.049 on the other half's: nothing of it is taken, and the judge stands where it stood. On the way there:

| products | a half's step promises on its own games | on the other half's |
|---|---|---|
| 2 | 0.021 and 0.003 | 0.007 |
| 4 | 0.045 and 0.008 | 0.018 |
| 6 | 0.063 and 0.016 | 0.026 |
| 8 | 0.080 and 0.045 | 0.005 |
| 10 | 0.092 and 0.041 | 0.023 |
| 14 | 0.230 and 0.069 | -0.053 |
| 20 | 0.178 and 0.091 | -0.049 |

Up to six products the halves agree on four fifths or more of what they promise (0.026 against 0.032, the root of the two own promises' product). From the eighth on the solution fits the noise of its products, 16 games each, and the agreement is lost. So the rule's reading, that 2,000 games hold too little, is not shown by this run: its solver was too noisy for 20 products, as the policy's was (natural_step_20261229). What the first products found was not looked at. Most likely it is again that every word on a move is too large, since 0.57 of the words that set moves apart came true. *Not run again:* the gradient was not kept, and another run would first have to tell a smaller word from a truer one.

*A note on SOAP's run, made before its result:* its start was mended at 16:47. The scales of its new axes begin with Adam's own squares turned into them, with the weight of eight steps. Before that the first steps in the input tables were up to a thousand times too long, as a look at the sizes on real gradients showed. The units' lesson measures its weight over every row since 18:08, not over drawn ones. Neither had run on the card before its change.

*One natural step of the judge on its own lesson* (registered at 21:26 on December 31, before its run; `wesnoth_runs/tools/solve_judge.py`). The players' gradients of many rounds agreed on a direction that Adam's steps hardly took, and one natural step along it gained. The judge may stand as it did: its lesson holds what its word misses, and small steps hardly bring it in. So the judge stands still while its plain lesson's gradient is summed over 4,000 recent stored games that it has not seen (`small_fifth`, rounds 29 to 32), in two halves, and one step is solved from it by up to 16 products with the curvature of its own words, each over 64 other games (rounds 17 and 18). Four times as many as in the whole solve above, which was lost in its products' noise. The number of products and the length of the step are taken where a half's solution promises most on the other half's games.
- *What decides,* on the 4,900 games, against the judge that it begins from (SOAP's, if that is taken): what its completed word tells by the ends of the next one to six turns. At +0.4 thousandths or more (two errors) the judge learns the rest of the recent games by such steps. From +0.2 to +0.4 a second step on 4,000 other games decides. Under that the small steps stay. The squared error may be higher by 0.005 at most.
- *Forecast:* +0.3 ± 0.3.

*Result (21:54): out, far too long.* The halves' solutions promised each other more with every product up to the fourteenth, and that solution was taken, at 0.94 of its own length, for a promise of 0.0088 nats a reading. On 96 games kept aside the cross-entropy rises by 0.052 ± 0.009 at that length, and the
squared error from 0.440 to 0.486, where the rule allows 0.005. At half the length the cross-entropy rises by 0.004 ± 0.002 and the squared error stands at 0.438. So the 4,900 games were not read.
- *Why:* the length was taken from the products, and a solution leans to where the products' noise reads the curvature too low. By the three lengths read on the games kept aside the true curvature along the solution is some five to nine times what the products said, and the best length about a sixth, for some 0.0015 nats. The
players' natural step does not have this fault: its pass reads the KL that its step really makes, on games of its own, and brings it to the length asked.
- *A second trial* (`solve_judge2.py`, registered at 22:13, before its run): the same games, eight products over 128 games each in place of sixteen over 64; for each solution the KL that it really makes is read on 64 new games, which gives its best length, and the solution whose promise is best at that length is taken. 256 games
are kept aside. *What decides:* the same as above. *Forecast:* +0.1 ± 0.2.

*The order of the long teaching* was changed at 19:01 on December 31, before any of it: the 62,740 recent games come first (`small_quick` 8 to 11, `small_fifth` 17 to 32, `small_ends` and others), since recent games had taught it more than old ones.
*Changed again* on January 1 at 02:22: after the first 21,000 games come 36,700 games of matches between today's small networks (`small_main_read`, December 30 to January 1), both sides sampling, in place of the 41,740 games of older lines. They are the nearest games to today's play that no judge has learned from, and their two sides differ a little, so that their results speak of the difference. A match's record keeps the commands and no decision log; `wesnoth_runs/tools/match_games.py` writes one for the judge. Left out: the match of the doubled way, whose one side plays far worse throughout.

*Leaving out turns does not pay* (16:16 to 16:21): the lessons of two halves of one game's turns, as Adam's steps see them, are alike by 0.21 ± 0.12 only (seven games), so half of a game's turns teach 0.6 of what all of them do.

### A step from the true parts alone (registered on December 31 at 13:43, before its pass)

The completed word's second trial brought +14 ± 9 Elo. Its square lies by 0.31 on whether to end the turn, by 0.12 on which unit walks: parts of which little or nothing came true. What a network takes up of a lesson is what holds over many boards, and a leaning towards ending turns is just that. So here the lesson holds two parts only, as the
judge says them: which walk of its unit, and which recruit (`own_words.py`). What the draws of one unit share cancels: it teaches where a unit goes, not which unit acts now.

Everything else as in the second trial: `pi_0006`, the same 1,300 games, the present judge's words, a KL of 0.05 asked, 0.10 each way in the match, 1,600 games (seeds from 844,000).

- *+40 or more:* the next line learns by these parts alone.
- *Under +15:* no better than the completed word. What is true at single boards does not carry over to others in this network, and only a truer judge or more room can help.
- *Between:* the line's lesson is chosen by what the judges' readings say.
- *Forecast:* +28 ± 12.

**Result** (played 15:19 to 15:28): 829 to 771, **+13 ± 9 Elo**, under +15. So it is no better than the completed word's step (+14 ± 9). A root nat along it is worth 21 ± 14 Elo. The judged player, whose judge makes the same choices one board at a time, has some 183.

*Of the promise, half was fitted noise* (put right on December 31 at 17:18; at first the 238 stood here against the 21). On the games that the step was made from the two parts promise 238 a root nat. On 400 games of round 6 that it was not made from they promise 115 ± 5 along it, the judge's whole word 150 ± 6, and the returns that the judge is taught by 19 ± 30. So 0.18 ± 0.12 of what the judge truly says along this step came true. The completed word's second step alike: 208 on its own games, 76 ± 4 on others, truly 22 ± 14.

**What a network takes up of a lesson is what holds over many boards, and there the judge is least true.** At single boards 0.35 to 0.6 of its word on a walk comes true, along this step a fifth. What it says wrongly in the same way on every board is just what a network learns best. Which errors these are is not known. The next step from a judge's word waits for a truer judge.

### What came after each move, as a second lesson (read on December 31 at 22:07; its match registered at 22:13, before its games)

**Why.** The like moves teach where a unit goes and what is recruited, and nothing else: a fight, the end of a turn and which unit moves next weigh nothing in that lesson. What the judge says some eight decisions later (its returns at λ 0.87) says something on every decision. It is nearly true, by the six ways whose worth
matches have told (a cosine of 0.79 with it, and 50 Elo a root nat off it), but noisy: it holds all the dice in between.

**What was read.** The 800 games of `pi_0006` with like draws, in two halves, a natural step from each half by each lesson (`wesnoth_runs/tools/halves_pass.py`, `returns_pass.py`), and what one half's games promise along the other half's step, in Elo a root nat:

| | along the like moves' step | along the returns' step |
|---|---|---|
| the like moves say | 154, 151 | 30, 33 |
| the returns say | 134, 114 | 81, 90 |

- The two steps go different ways. Along the like moves' step the returns say about what its match said (90 ± 13).
- A half has 800 game-sides. The returns' noise is so large that twice the games promise 1.4 times as much: some 120 along the step of all 1,600.
- *What this does not show:* the halves have the same judge, and what it misses in the same way in both looks like signal here. Only games tell.

**The test.** The step of all 1,600 game-sides by the returns alone (the sum of its halves', λ 0.87, every decision), the network moved forward and back along it by a KL of 0.10 each, 1,600 games between the two (seeds from 850,000), as the like moves' step was tested (+61 ± 9 Elo).
- *+30 or more:* the line `small_like` learns by both lessons from its first round on, each weighed by what its step is truly worth. Its first round waits for this (paused at 22:10, before any game of it).
- *Under +10:* the returns stay out, and the line starts as it is registered.
- *Between:* 1,600 more games of the same match decide, at +20.
- *Forecast:* +35 ± 25.

**Result (played 22:24 to 22:33): 885 to 715, +37 ± 9 Elo. Taken.** On games that no product saw the step really makes a KL of 0.059 where 0.050 was asked, so the two networks stood 0.69 root nats apart, and a root nat along this step is worth 54 ± 13 Elo, where the like moves' step is worth 90 ± 13. Of the 120 that the halves promised,
0.45 ± 0.10 came true, about as much as of the like moves' promise (0.53 ± 0.08).
- The two steps are nearly at right angles, so together they should gain (90² + 54²) / 90² = 1.36 times what the like moves gain alone, from 1,600 game-sides. From the 900 of a round in `small_like` it is some 1.27 times, since the returns are the noisier of the two.
- *How much each weighs:* a step along two such directions gains most when each is as long as its worth a root nat. The returns' own solution is 10.5 times as long as the like moves', nearly all of it noise, so they enter the pass with 0.057 of their face value at 1,600 game-sides, and with 0.045 at 900.
- *A walk's hex stays in the returns' lesson* (read at 22:45, not registered; `returns_split.py`). The like moves teach where a unit goes with far less noise, so the same reading was made with that part of each walk and recruit left out of the returns' own. It has 0.45 of the noise and 0.49 of the signal: some 88 Elo a root nat
  promised at 1,600 game-sides in place of 120. What came after a move says as much of where the unit went as of everything else together.
- *The dice of the later fights stay in it* (23:02, `shares.py` in the session's scratch). Fights hold half of the squared changes of the judge's word, and later fights 0.45 of the credits' squares at λ 0.87. Taken out by reading several throws of every fight they would leave some 0.6 of the noise, and a round would gain a tenth more for a tenth more time.

### A board read from both ends (read on January 1 from 02:40 to 02:53, not registered; its trial registered at 03:12, before its run)

16 of the 21 boards lie on themselves when they are turned or mirrored, one start on the other (`docs/board_turn_prereg_20261229.md`). The judge reads a board as it lies, so it learns such a board twice, once from each end.

**What was read** (`wesnoth_runs/tools/other_end.py`): SOAP's judge, the one that `small_like` began with, over 2,300 games that it has not learned from (`like_06`, the line's rounds 1 to 3). Every position of the 16 boards laid for the other end: the rows' places, and the six directions of each unit's fights. Told of a move, in thousandths, by the mean later word of both readings:

| read | which walk | its true share | which recruit | its true share |
|---|---|---|---|---|
| as the board lies | 5.06 | 0.52 | 8.38 | 0.78 |
| from the other end | 5.54 | | 8.61 | |
| the second side's turns alone laid anew (all from the first side's end) | 5.36 | | 7.96 | |
| the first side's turns alone (all from the second's) | 5.25 | | 9.04 | |
| **the mean of both ends** | **5.83** (+0.77 ± 0.17) | 0.65 | **9.20** (+0.82 ± 0.35) | 0.90 |

- *The two readings of one board differ by 0.105 (rms)*, and their words on the walks of a unit agree by 0.65 only, on recruits by 0.71. That is error, and the mean takes half of it out. By my reckoning from the course of its learning so far that is worth some 30% more games of teaching, for twice the reading.
- *Checked before:* six stored games, five of them on a board with a turn (four boards, none with a mirror): laid twice each position is itself again, no two rows lie on one place, and all 8,448 lines of a fight point at an enemy.

**The trial: the judge taught from one end only.** Every turn of the second side laid for the first side's end, in teaching and in reading. Then a game teaches the same board twice over, where now it teaches two halves. It learns the 21,000 games that the judge of the two rates' trial is learning now (section above), from the same start, in the same order, at its rate of 1e-4. That judge is the control.
- *What decides:* what each tells of the walks and the recruits of 4,800 games (`like_06`, the line's eight rounds), each reading as it was taught, by the mean of their later words (λ 0.95). *Taken* if it tells more of the walks by two standard errors of the difference, and no less of the recruits by two. Then the judge is taught and reads so from then on.
- *Forecast:* +0.5 ± 0.3 thousandths on the walks.
- *Read besides:* the control's mean of both ends, and the new judge's. The mean costs a reading more for each game. If one end is not taken, the mean of both is what the line's judge reads by.

*In the program since 0.90.0:* `tools/critic.py --both-ends` and the loop's `--critic-both-ends`. The boards are laid on the device, so that a
game is sent and staged once (`wesnoth_ai/board_turn.py`). On three games its words are this trial's to 0.0004.

### A unit read again only when something near it changed

Within a turn the judge reads every unit and every recruit again at every decision, and almost none of them has changed. Its word is read from the global row alone, so a unit's row may count until the unit itself, or one within 2 hexes of it, changes; the recruits' rows until one of them does. Going further, all turns of one side can be read as one sequence, whose board is carried from one turn to the next ("side"), and hexes that leave the observation can stay as they were last read ("board"). Today's judge, not taught in any of these forms, over 800 games with their drawn moves (`wesnoth_runs/tools/kept_rows.py`; the times on 128 games at hand):

| The judge reads | rows a game | ms a game | squared error |
|---|---|---|---|
| every unit at every decision (as taught) | 47,100 | 154 | 0.525 |
| a unit again when something near it changed | 27,600 | 95 | 0.528 |
| and a side's turns as one sequence | 24,100 | 113 | |
| and hexes stay as last read | 17,400 | 98 | 0.590 |

- *Long sequences do not pay.* They hold fewer rows, but the attention has to go through the keys that count no more, and a row costs 5.2 µs in place of 3.2. Keeping the units within a turn is what pays: 37% less time in reading, and in learning (without drawn moves) 30% fewer rows.
- *What it costs in sight, untaught:* held against the present way's own later words (λ 0.95) the walks are told by 3.75 thousandths for 5.23, held against the new way's own by 4.29 for 4.83, the recruits by 3.1 for 5.4. The judge has never seen a board in this form.
- *A trap in this measure.* Held against its own later words the last form tells the walks by 22 thousandths, twice what there is to tell. A hex that stays as it was last read changes every later word too, so an artefact counts there as foresight. Whoever changes how a judge reads holds it against the words of one that reads the old way.

**Registered at 04:16, before its teaching:** the same teaching as the control's (21,000 games, start, order and rate) in this form (`tools/critic.py --units-near 2`, branch `feature/judge-keeps-units`), then the 4,800 games read by both. *What decides:* a third less time is half as many games more in the same hours, and told squared grows as the games to the power 0.71, so the form is worth 15% of what is told. It is taken if, held against the mean of both judges' later words and also against the control's alone, it tells of the walks no more than 0.5 thousandths less than the control and of the recruits no more than 0.9 less. *Forecast:* -0.1 ± 0.3 on the walks, -0.2 ± 0.5 on the recruits, and a set of 1,000 games in 110 to 120 s where the control took 160.

**Result** (06:04): out. On 498,140 walks the control tells 5.38 thousandths, the judge that keeps its units 0.58 ± 0.13 less; on 71,533 recruits 7.98, and 0.72 ± 0.31 less. By the control's later words alone it is 0.68 ± 0.13 and 0.91 ± 0.31 less. The forecast of the sight was wrong, that of the time right (117 s a set). In a round the loss outweighs the time: what is told squared falls by a fifth, and a round is a tenth shorter. Probably a row that is not read again knows the board only as it was when it was read, and the global row alone has to put the change together (not shown). The branch stays unmerged.

*What the 21,000 recent games gave the control* (`like_06` and rounds 1 to 3, by the mean of all three judges' later words): 5.95 thousandths of the walks for 4.93 before them (+1.02 ± 0.24), 8.55 of the recruits for 7.33 (+1.22 ± 0.60). Told squared grew by 1.46, where the games to the power 0.71 say 1.3 to 1.4. So more teaching still pays, and the matches' games come next.

*Along the way that `small_like` went* (read at 06:29, not registered), whose worth matches have told: for the whole way from its start, +76 to +145 Elo by them, the line's lesson promises +138 ± 5 by the judge after these games (+165 ± 6 before them). For the same stretch once more from round 8 on, about -35 to -40 by matches, it promises +54 ± 4 where the line's own judge had promised +107. What came after the moves (λ 0.87) says +16 ± 21 there. So more games also take half of the false promise away, and what is left of it is nearly all in where units walk.

### The map near units alone

With its units kept the judge reads some 23,100 rows in a game without drawn moves (twelve games of `like_06`), and 17,300 of them are hexes: 335 on each turn's first board, of which 160 lie within 2 hexes of a unit, and 5,600 read again later. Most of the map tells nothing about a move. So of the hexes it may read the villages, the keeps, the castles and those near a unit, and no others. The judge just taught with its units kept (`long_20261231/more_kept`), untaught in this, on sixteen games (on the processor, without drawn moves):

| hexes within … of a unit | rows a game | squared error | words off by (rms) |
|---|---|---|---|
| every hex | 28,500 | 0.460 | |
| 4 | 27,500 | 0.479 | 0.047 |
| 3 | 26,000 | 0.478 | 0.052 |
| 2 | 23,300 | 0.479 | 0.064 |
| 1 | 19,000 | 0.479 | 0.081 |

Leaving out the few farthest costs as much as leaving out all but the nearest, so what is lost is not what those hexes say. A network may use rows that say little to keep things of its own (reported of vision transformers, [arXiv 2309.16588](https://arxiv.org/abs/2309.16588); high-norm tokens over background patches; here it is a guess), and a teaching would give that back. Without the constant memory rows (64 a turn) the words are off by 0.096: not tried further.

**Registered at 05:57, before its teaching:** the control's teaching once more, with units kept within 2 and the hexes within 1 (`tools/critic.py --units-near 2 --hexes-near 1`, branch `feature/hexes-near`), then the same 4,800 games. *What decides:* the rule for the kept units, against the control that reads everything: no more than 0.5 thousandths less of the walks and 0.9 of the recruits, by the mean of both judges' later words and by the control's alone. *Forecast:* -0.2 ± 0.3 and -0.3 ± 0.5, and a set of 1,000 games in 70 to 85 s.

**Changed at 06:04, in its first sets:** the kept units are out, so a judge in both forms would fall with them. That teaching is stopped, and the map is tried alone: every unit at every decision, the hexes within 1, by the same rule. *Forecast:* as before for the sight; a set in 100 to 125 s.

**Result** (07:05): taken. On 498,140 walks the control tells 5.42 thousandths, the judge that reads the map near units alone 0.06 ± 0.10 less; on 71,533 recruits 8.01, and 0.06 ± 0.13 more. By the control's later words alone it is 0.08 ± 0.10 less and 0.08 ± 0.13 more. Its squared error was 0.0017 higher after the first 1,000 games and level with the control's over the last seven sets. A set of 1,000 games takes 129 s for the control's 164, and reading a game with its drawn moves 114 ms for 151. So the far hexes' use as places to keep things, if it was that, is given back by a teaching. Along `small_like`'s known way its lesson promises +133 ± 5 at the start and +48 ± 4 at round 8, as the control's does.

*In `main` since 0.91.0* (`tools/critic.py --hexes-near RADIUS`; the checkpoint keeps the radius, so a judge goes on as it was taught). A judge taught so must be read by 0.91.0 or later: an older program would show it every hex without a word.

### A game learned from at both ends of its board (registered on January 1 at 07:50, before it ran)

What limits a line now is what its judge sees: a round's gain goes as what it tells, squared, and that has grown as the games it learned from to the power 0.71. New games are dear (0.27 s of the card to play one, 0.13 to learn from it) and the stored ones will be used up after one long teaching.

16 of the 21 boards lie on themselves when they are turned or mirrored. A position read from the other end is another true position with the same result, and the judge reads it as something nearly new: the mean of its two words tells 15% more of a walk and 10% more of a recruit than one of them ("A board read from both ends"), so the two err apart. AlphaGo Zero learned from every position in its eight lays ([Silver et al. 2017](https://www.nature.com/articles/nature24270)). Against it: the small network's own step gained no more in a view that has one end only (+42 ± 9 where the old view gained +61 ± 9), so for the policy a game at one end taught the other already.

*The run.* The judge that the trials before it leave (the map near units alone, its rate, with or without the lesson on units and villages) goes over the control's 21,000 games a second time, now from the other ends of their boards; the games of the five boards that have no other end come a second time as they lie (`tools/critic.py --both-ends --sweeps 2`, whose second sweep this is; branch `feature/judge-learns-other-end`). Some 45 minutes. Then it reads the same 4,800 games, as the boards lie.

*What is measured:* what it tells of the walks and recruits more than before this sweep, by the mean of both judges' later words (λ 0.95). The same 21,000 games, when they were new, added 1.02 ± 0.24 thousandths to the walks and 1.22 ± 0.60 to the recruits.

*What decides:* a third of that on the walks, +0.34, and two standard errors above 0: then it pays at least as much an hour of the card as new games do, and the judge learns from every game at both ends from there on: a line's rounds with two sweeps, the stored games a second time once they have all been learned from as they lie. Less: one sweep stays, and the stored games are gone over once. The judge goes on from this sweep unless it tells less than before.

*Forecast:* +0.5 ± 0.35.

*Changed before it ran* (08:37 and 08:23): the sweep makes a third of the readings, others than the first did, as the judge it starts from (`more_third`) learned from a third; the test is the 7,200 games, and the number that decides is that of all the moves, +0.35 and two standard errors.

**Taken** (read at 10:38 on January 1; 19.5 minutes of the card). Thousandths of the game's result that the words tell:

| | one sweep | and one from the other ends | difference |
|---|---|---|---|
| walks (766,714) | 4.67 | 5.17 | +0.50 ± 0.12 |
| recruits (105,159) | 7.56 | 7.90 | +0.34 ± 0.20 |
| both | 5.04 | **5.53** | **+0.49 ± 0.11** |

On the newest games alone, the line's first round, +0.56 ± 0.17. What it tells is a fifth more when squared. The same games had added some 0.85 when they were new and read by a third, so a game's second visit teaches about six tenths of its first, and costs no play. From here on the judge learns from every game at both ends: a line's rounds with two sweeps (`--critic-sweeps 2`), and the stored games a second time once the long teaching has gone over them as they lie.

### A game learned from by a third of its readings (registered on January 1 at 08:37, before it ran)

The judge learns from the board before every decision of a game and after every turn, some 450 readings. Two in a row differ by one move, and they are taught nearly the same: a return looks some 20 decisions ahead, so what it holds of chance is 0.95 correlated from one decision to the next. Where a unit stands or whose a village is stays so for many decisions, and what a game tells of its worth does not grow with the number of readings in between. (For noise of that correlation the mean over a stretch is as exact from every third reading as from all.) What lasts for a decision or two would be learned from fewer examples. And each reading costs a row for every unit. By the rows, on 20 games in the form with the map near units and without the recruits that stay as they are:

| readings made | a game | rows a game | of all |
|---|---|---|---|
| all | 452 | 24,868 | 1 |
| a half | 227 | 16,540 | 0.67 |
| **a third** | **151** | **13,503** | **0.54** |
| a quarter | 114 | 11,938 | 0.48 |
| an eighth | 63 | 9,419 | 0.38 |

*The run* (`tools/critic.py --readings 0.3333`, branch `feature/judge-some-readings`): the control's 21,000 games again, from the same judge and in the same steps of 16 games, each game by a third of its readings, drawn at random, one a turn at least. Over the moments between two readings the later one's estimate stands for theirs in the returns. Then the judge reads the 4,800 games and the line's first 2,400 whole. It learns at the rate that the fresh games choose (above), and is held against the judge taught so from all the readings.

*What decides:* by the one number over walks and recruits those 21,000 games taught the control 1.20 ± 0.24 thousandths, and 1.44 ± 0.32 at three times the rate (on the 2,300 games that the judge before them has read too). The third is *taken* if it tells at most 0.36 less than the control over all 7,200 games, a quarter of that. Then an hour teaches at least a third more, and the long teaching goes on so. *Forecast:* -0.1 ± 0.2.

**Result** (09:27): **taken.** The 21,000 games were learned in 19.3 minutes, where the control took 45.2 (about 41 with today's rows). Over the 7,200 games (871,873 choices) the judge tells 5.09 thousandths for 5.36, -0.27 ± 0.07, where 0.36 less was allowed: -0.26 ± 0.07 on the walks, -0.18 ± 0.19 on the recruits. So a third of the readings teaches about four fifths of what all of them do, for half the time. My reckoning by the noise alone promised nearly nothing lost; the difference is real, so neighbouring readings do hold something of their own. The forecast was missed by less than its error.

From here on the judge learns so: the two trials left are made with a third of the readings, and each is held against the judge of this one.

### The judge's attention knows distances (registered on January 1 at 09:57, before it ran)

**Why.** What a move is worth hangs on who stands how near to whom. The judge has each row's place only as a vector of its column and one of its line, and must learn from games what makes two places near. The larger network has the distance itself: a number for each head and each distance in hexes, added to the attention's scores (`wesnoth_ai/attention_distance.py`; the user's choice of 2026-12-04). In 10,000 steps it has learned to use it: a unit's row attends to its neighbours' by up to 0.65 more, to its own hex's by 0.3 less. In chess, how a transformer is told where two squares stand to each other counts for about as much as its size ([arXiv 2409.12272](https://arxiv.org/abs/2409.12272)).

**What runs.** The judge that the trials start from, with that table of 12 heads by 64 distances at zero (`judge_distance_20270101/start`: on a game it says the same words to the bit), learns from the control's 21,000 games by a third of their readings, and reads the 7,200 test games. The table learns at a rate of its own, 0.003: at the 0.00003 of the other single numbers it could not get anywhere in 1,300 steps. The kernels for heads of 32 with the term pass their checks on the processor. Out: `more_distance`, held against `more_third`.

**What decides.** The one number, over the 7,200 games: taken if it tells at least 0.2 thousandths more than the control, by two standard errors. The term makes a reading some 10% dearer (to be seen), and 0.2 is what 10% more games are worth by the law. If taken, the long teaching begins from it, and the reading from both ends is made to work with it first. *Forecast:* +0.25 ± 0.3.

**Result: the judge is not told distances** (11:46 on January 1). It tells +0.16 ± 0.06 thousandths more of the 7,200 games' choices (walks 4.77 → 4.94, recruits 7.40 → 7.47; both 5.10 → 5.26) where 0.2 was asked. The gain is real, and it is what its price buys anyway: a set took 59.3 s to learn in place of 54.9, and 8 to 10% more games teach as much. The judge stays without the table, which keeps the reading from both ends as it is. The table did learn something: its entries stand at 0.12 (rms), the largest at 0.55.

### The luck of the fights taken out of the judge's lesson (registered on January 1 at 11:28, before it ran)

**Why.** The judge learns to say what its own later words make of a board, and those words jump where dice are thrown. On 800 games of `like_06`, by the words of `more_turned`, the fights hold 41% of the word's squared changes, walks 25%, recruits 4%, the ends of turns 3%, and the passing from one side's turn to the other's 27%, where no die falls. Without the fights' changes half of what a target (λ = 0.95) misses the word by, in squares, would be gone.

**The simulator can say what was luck.** It throws the dice of a fight N times more, by its own odds, and the judge reads the boards that they lead to. The fight's luck is how far its word on the board that came lies off the mean over all N + 1 throws. Every throw is as likely as the one that came, so the luck is nought on average whatever the judge's word is worth, and a target without it is as true as before. Backgammon programs judge positions so, and AIVAT does it for poker ([arXiv 1612.06915](https://arxiv.org/abs/1612.06915)).

**Measured** on twelve games with 1,084 fights, four other throws each: the word changes at a fight by 0.061 (rms); the throws spread it by 0.053; the board that came is worth 0.0008 ± 0.0018 more to the side that fights than the throws' mean, so nothing leans. Of what the targets miss the word by, in squares, this is left:

| other throws | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| λ = 0.95 (the judge's targets) | 0.73 to 0.77 | 0.65 | 0.63 | 0.62 |
| λ = 0.87 (the policy's second lesson) | 0.74 to 0.78 | 0.66 to 0.69 | 0.63 to 0.65 | 0.62 to 0.65 |

With four, a game should teach about as much as 1.6 games do now. Throwing again only where the throws disagree on who lives (a third of the fights, 58% of the spread) leaves 0.78 at a third of the cost: the same for the time, and less for a game, so all fights are thrown. A game has some 130 fights, and four other throws lead to 2.2 other boards each; with the boards that came where a third of the readings skips them, a game grows from 12,900 rows to 25,500, all of the new ones without a way back.

**An earlier word of the user's.** On November 12 they asked of seven columns on luck that the network was given: "Do we need it? Isn't it supposed to be learned by the network rather than corrected by hand?" Nothing here is fitted or set by hand, and the players see nothing of it: the dice are the simulator's and the words the judge's own. It makes the same lesson quieter.

**What runs** (`tools/critic.py --throws 4`): the judge that the trials start from (`soap_on`) learns from the control's 21,000 games by a third of their readings, and reads the 7,200 test games as the others do, without other throws. Out: `more_thrown`, held against `more_third`.

**What decides.** The one number, over the 7,200 games: taken if it tells at least 0.15 thousandths more than the control, whose error will be about 0.12. That it does no harm follows from how it is made, so it need not clear two errors; 0.15 is half of what the law promises. *Forecast:* +0.30 ± 0.12. If taken, the long teaching and the line's rounds use it, and the policy's second lesson takes the judge's word right after a fight as the mean over its throws.

**Taken where games are dear, not in the long teaching** (read at 12:46 on January 1, by the number that the next section registers). Told thousandths of walks and recruits together on the 7,200 test games, with the difference from the control:

| the judge | λ = 0.95 | 0.98 | 0.99 | the results (λ = 1) |
|---|---|---|---|---|
| `more_third`, the control | 5.23 | 4.65 | 4.20 | 2.83 ± 0.78 |
| `more_thrown`, without the fights' luck | 5.42 (+0.19 ± 0.06) | 4.92 (+0.27 ± 0.08) | **4.53 (+0.32 ± 0.11)** | 3.33 (+0.51 ± 0.24) |

At λ = 0.99 walks go from 3.70 to 3.99 and recruits from 7.70 to 8.30. Asked were +0.15, foreseen +0.30 ± 0.12.

- *What it costs.* The 21,000 games took 31.3 minutes in place of 19.2, 1.63 times as long: I had reckoned 1.4 to 1.57.
- *What it is worth.* What a judge tells, squared, goes as the games that it learned to the power 0.71. By that a game taught without the luck teaches as much as 1.24 games, not the 1.6 that the targets' noise promised. A second sweep from the boards' other ends makes 1.7 games of one in twice the time.
- *So where the card's time is what runs out, other games and the second sweep come first.* The long teaching goes over its 199,200 stored games without other throws. This departs from what is registered above, before it runs.
- *Where the games themselves are dear it pays.* A game of the line's own rounds costs about a second of the card to play, read and learn from, and two other throws of its fights (which leave 0.65 of the noise where four leave 0.62) about a twentieth of that in the judge's two sweeps together. The line takes them from its second round on (`--critic-throws 2`).

### The number that decides is held against what really came (registered on January 1 at 12:05, before the next judge is read)

**What was wrong with it.** The one number so far holds what a judge tells of drawn moves against the later words of the compared judges, λ = 0.95: some 20 decisions, a turn and a half. A judge that is wrong about a board in the same way now and a turn later is right by that measure. Held against targets that look further ahead, less and less of what the judges tell comes true: 0.64 of it at λ = 0.95, 0.53 at 0.99, 0.37 ± 0.08 by the games' results alone (the best judge, `more_turned`). Two other measurements say the same: of pairs of boards played on, 0.30 ± 0.05 came true, and of the first round's promise along its own step 0.36 ± 0.11.

**The results can now be read with half of their noise.** `more_turned` has read the 7,200 test games with four other throws of every fight (`more_turned_thrown_read`, 16 minutes). Each choice's target is the sum of the changes of its word from that choice on, without the fights' luck, each later change counting for λ times the one before it. At λ = 1 that is the game's result less the luck of all later fights and less the word before the choice: no judge's habit is in it, whoever is compared. `results_told.py` works it out. Told thousandths of walks and recruits together, each with its difference from `more_hexes` unless another is named (errors over games):

| the judge, and how it learned the same 21,000 games | λ = 0.95 | 0.98 | 0.99 | the results (λ = 1) |
|---|---|---|---|---|
| `more_hexes`: every reading | 5.48 | 5.00 | 4.60 | 3.35 ± 0.77 |
| `more_third`: a third of the readings | 5.23 (−0.25 ± 0.06) | 4.65 (−0.35 ± 0.08) | 4.20 (−0.40 ± 0.10) | 2.83 (−0.52 ± 0.25) |
| `more_distance`: the same with the table of distances | 5.32 | 4.81 | 4.41 | 3.05 (+0.23 ± 0.22 over `more_third`) |
| `more_parts`: the same with the lesson on units and villages | 5.06 | 4.51 | 4.02 | 2.35 (−0.48 ± 0.46 over `more_third`) |
| `more_turned`: a third, then a third from the other ends | 6.11 (+0.63 ± 0.09) | 5.53 (+0.53 ± 0.14) | 5.07 (+0.46 ± 0.18) | 3.56 (+0.21 ± 0.41) |
| `more_hexes3`: every reading, steps three times as long | 5.60 (+0.12 ± 0.09) | 5.34 (+0.34 ± 0.13) | 5.08 (+0.48 ± 0.18) | 3.98 (+0.63 ± 0.39) |

- **The longer steps were dropped by the old number and are the best by the results.** They told "no more" at λ = 0.95, and the further ahead one looks the more they tell. Along the one way whose truth is known they were the least wrong too (+21 promised where −37 ± 9 came; their twin +48). A judge learns mostly from its own later words, so what a result says travels back through the game a turn and a half at a visit, and longer steps carry it faster. That is a reading of the numbers, not shown.
- What a lesson can gain goes as what is truly told, squared. So the other ends' sweep, the third of the readings and the verdicts on distances and parts stand as they were; only the verdict on the steps' length falls.

**From now on the number that decides** is what a judge tells of the test games' walks and recruits at λ = 0.99 by these targets, whose paired errors are 0.1 to 0.2; the results alone (λ = 1) must not speak against it by two of their errors. It holds for `more_thrown` too, whose teaching began at 12:02 and which has not been read: the bar stays at +0.15 over `more_third`.

**Next trials**, each against the one before it, on the same 21,000 games from the same start: steps three times as long (3e-4) with a third of the readings and the throws; then targets that look further ahead (λ = 0.98), which the throws make affordable: on twelve games a target without the fights' luck misses the word by 0.019 in squares at λ = 0.98, where it is 0.014 today at 0.95. Each is taken if it tells more by the new number; neither costs more time.

*Changed at 12:48, before either runs:* the long teaching will not throw the dice again (the result in the section before this one), so the longer steps are tried as it would take them, by a third of the readings without other throws, against `more_third` (out: `more_third3`). If they are taken, a second sweep from the other ends at the same rate follows, against `more_turned`. The longer view (λ = 0.98) needs the throws and is held against `more_thrown`, at that judge's rate.

*Changed at 13:30, before it runs:* the longer view is tried without other throws too, against `more_third`, or against `more_third3` at that judge's rate if the longer steps are taken (out: `more_far`). The throws leave the same 0.65 of the returns' noise at every λ, so whether a longer view pays does not hang on them, and the long teaching goes without. Why it may help, by a model of my own: if the error of a habit fades over some 70 decisions, one visit sees 21% of it at λ = 0.95 and 41% at 0.98, with 2.5 times the noise in squares, as if each game taught 1.5 times as much. *Forecast:* +0.5 ± 0.4.

*Dropped at 13:45, before it ran:* the words at hand say that it would lose. The false part of a word is what the later words take back, and told by λ shows when (five of the test sets, `more_third` and `more_turned` against the target's words, `taken_back_by.py`):

| λ | 0 | 0.5 | 0.8 | 0.9 | 0.95 | 0.98 | 0.99 | 1 (results) |
|---|---|---|---|---|---|---|---|---|
| share of `more_third`'s words that stands | 0.74 | 0.70 | 0.65 | 0.59 | 0.53 | 0.45 | 0.40 | 0.20 ± 0.10 |
| of `more_turned`'s | 0.81 | 0.77 | 0.72 | 0.67 | 0.62 | 0.55 | 0.50 | 0.27 ± 0.10 |

Laid out by horizon, about 0.17 of a word is taken back over some 16 decisions, 0.1 to 0.16 over some 32, and 0.16 to 0.22 only over hundreds. The changes of a word are white noise, 0.0016 in squares at each decision. Against that noise a return sees the false part with this share of what the best filter could: λ = 0.8 0.53, 0.87 0.63, 0.9 0.67, 0.93 0.69, **0.95 0.68**, 0.97 0.62, **0.98 0.53**, 0.99 0.38; no mixture of two horizons tried comes above 0.70. My model above saw only the slow part. Once the fast part is learned a longer view pays more, so the same table is to be read again on the long teaching's judges.

**Longer steps by a third of the readings: read at 13:53.** 21,000 games in 19 minutes, told of the 7,200 test games:

| | λ = 0.95 | 0.98 | **0.99** | 1 (results) |
|---|---|---|---|---|
| `more_third`, 1e-4 | 5.23 ± 0.19 | 4.65 ± 0.27 | 4.20 ± 0.35 | 2.83 ± 0.78 |
| `more_third3`, 3e-4 | 5.18 (-0.05 ± 0.11) | 4.78 (+0.13 ± 0.15) | **4.39 (+0.19 ± 0.20)** | 2.61 (-0.22 ± 0.44) |

Recruits gain (+1.19 ± 0.43 at 0.99), walks do not (+0.02 ± 0.22). By all readings the same steps had told +0.48 ± 0.18 more (`more_hexes3` over `more_hexes`): the fewer readings a step has, the less a long one brings. By the letter of the rule they are taken, for they tell more at 0.99 and the results do not speak against them; the difference is within its error, though. A rate is a matter of how far the teaching still has to go, so the long teaching takes 3e-4 for its first two thirds and ends at 1e-4. No second sweep at the higher rate is tried by itself.

**A word that takes in the units** (registered at 13:30, before it runs). The judge's word is read from one row, which gathers the board by attention: what a single unit adds reaches it through averages over the whole board. The value heads of AlphaZero and KataGo read every point of theirs. With `--units-say` (branch `feature/units-in-the-word`) a layer from a row to the value's atoms is also read at the row of each unit, and added up over the units that stand on the board of the reading. It begins at nought, so the judge begins as it was. The same 21,000 games from the same start, against the judge of the same rate and λ without it (out: `more_units`). It is taken if it tells more at λ = 0.99 than its extra time would bring by further games (what is told squared goes as the games to the power 0.71), by at least one of its own paired errors, and the results alone do not speak against it by two. *Forecast:* +0.3 ± 0.4.

*Read at 14:36: not taken.* On the 7,200 test games it tells 4.28 ± 0.35 thousandths at λ = 0.99 where the control tells 4.20, **+0.08 ± 0.09** (walks +0.03 ± 0.10, recruits +0.38 ± 0.17; by the results +0.08 ± 0.20). Its time, 56.5 s a set for 54.9, would bring +0.04 by further games. The layer learned little: its numbers stay a thousandth of the size of those the value is read by. What the judge lacks is not a way for the units' rows to reach its word. The branch is not merged.

**The form of the long teaching is settled with this** (14:36): the map near units, a third of the readings, λ = 0.95, the fights as they fell, steps of 3e-4 over the first 144,000 of the 199,200 games and of 1e-4 over the rest. It begins from `more_turned` without its unused hidden neurons.

**The map near units alone, by the new number** (read at 12:15). On the 4,800 games that the judge of the whole map has read too, the near map tells 0.17 ± 0.07 thousandths less at λ = 0.95, 0.27 ± 0.11 at 0.98 and 0.37 ± 0.14 less of 5.19 at 0.99; over the line's rounds 4 to 8 it is 0.59 ± 0.21 less of 3.98, all of it in walks. A set took 164 s with the whole map for 129 s, and 27% more games raise what a judge tells by some 9%, the whole map by 8%. So the near map has won nothing and lost nothing. It stays.

### A lesson that trusts quiet readings more (registered on January 1 at 15:18, before its trial was read)

**What was seen.** The judge learns from its own later words, and how far these stray from a word is very unequal: in the mean square 0.002 where the word had hardly moved of late, and 0.04 where it had swung (the first and the last tenth of the readings by the unrest before them). Before the armies meet a word hardly moves for a whole turn; in a melee every fight swings it. The cross-entropy treats all readings alike. Of unequal measurements the best mean weighs each by the inverse of its variance (Aitken 1936), and the likelihood of a normal law around the word, whose variance is learned beside it (Nix and Weigend 1994), does the same. In the terms of the cross-entropy a reading then weighs (1 − word²) over the variance of its return.

**A yardstick from stored words** (`lesson_worth.py`). Where a better judge corrects an older one's words by c, the older one's own lesson holds of that correction the sum over a game's readings of (return − word) · c. How sure this sum is, its mean squared over its variance from game to game, goes with the number of games; so two ways of building the lesson can be held against each other without teaching anyone. 93% of the squares of what a judge corrects are common to a whole side's turn and tell no move from another. So only that part of c is taken that the better judge corrects in the changes which walks and recruits make within a turn, which is what the exam asks for. Two pairs of judges, 5,200 games:

| in times the games | `more_third` corrected by `more_turned` | `more_turned` corrected by `more_hexes3` |
|---|---|---|
| a third of the readings (by its trial 0.53) | 0.51 ± 0.03 | 0.60 ± 0.02 |
| the fights' luck left out (by its trial 1.24) | | 1.17 ± 0.02 |
| λ = 0.8 / 0.9 / 0.98 | 1.28 / 1.09 / 0.91 | 1.03 / 1.00 / 1.00 |
| readings by their return's variance, within 1/3 and 3 of the usual weight | 1.80 ± 0.07 | 1.79 ± 0.04 |
| within 1/5 and 5 | **1.92 ± 0.09** | **2.05 ± 0.07** |
| within 1/30 and 30 | 1.92 ± 0.10 | 2.09 ± 0.08 |
| the root of that weight | 1.56 ± 0.04 | 1.55 ± 0.03 |
| the inverse variance without 1 − word² | 0.55 ± 0.12 | 0.55 ± 0.22 |
| the single changes by their own variance | 1.71 ± 0.08 | 1.86 ± 0.07 |
| both, each by its root | 1.94 ± 0.07 | 2.10 ± 0.07 |

It gives the two trials whose outcome is known, and of all the weights the one that theory names is the best. (The variance was told here from tables of the word, its unrest before and the time.) A weight may know of the state alone: if it knew which move was made, the moves that pay would weigh other than those that do not.

**What is built** (branch `feature/judge-weighs-noise`, `wesnoth_ai/doubt.py`, `tools/critic.py --doubt`). A linear layer over the row that the word is read from tells the logarithm of its return's variance. It learns by that likelihood beside the judge, and nothing of it reaches the network. On 120 games, 90 to learn from and 30 to be judged on, it told the variance as well as the tables (a loss of −1.98 for −1.98). Nothing is set by hand but the bounds of 1/5 and 5. It costs no time.

**The trial.** `more_doubt` is `more_third` with `--doubt`: the same start, the same 21,000 games, a third of the readings. By the yardstick it learns as from 1.9 times the games, which by the law of the told squares (games to the 0.71) makes 5.2 thousandths of 4.20 at λ = 0.99.

**What decides.** What it tells of walks and recruits on the ten sets at λ = 0.99 against `more_third`: more by two errors of that difference or more, with the results alone not against it by two of theirs, and the long teaching goes on with it, and the line's judge too. The long teaching stands still after its first 4,096 games until this is read.

**Read on January 1 at 15:47: it brings nothing and is not taken.** `more_doubt` tells 4.18 thousandths at λ = 0.99 where `more_third` tells 4.20 (-0.02 ± 0.13), 5.09 for 5.23 at 0.95 (-0.14 ± 0.07), and by the results alone -0.10 ± 0.30. Its layer had learned what it should: by its own books the weighted lesson was worth 1.5 times the plain one over the last seven sets.

**Why not.** `results_told.py` now also splits the choices by how far the fixed judge's word had swung of late, into fifths:

| | quietest fifth | second | third | fourth | wildest fifth |
|---|---|---|---|---|---|
| a reading's mean weight, by the yardstick's tables | 2.4 | 1.1 | 0.7 | 0.4 | 0.25 |
| `more_third` tells, λ = 0.99 | 2.10 | 2.33 | 3.57 | 4.58 | 6.73 |
| with the weights | -0.09 ± 0.23 | +0.35 ± 0.21 | -0.22 ± 0.25 | +0.15 ± 0.27 | -0.20 ± 0.34 |
| after a second sweep from the other ends (`more_turned`) | -0.14 ± 0.28 | +0.40 ± 0.31 | +0.96 ± 0.37 | +1.62 ± 0.34 | +0.93 ± 0.42 |

The yardstick takes what a judge has to correct for one single thing, which a quiet position teaches as well as a wild one. Then the quiet readings make up for the wild ones' noise. They do not: the steps are kept at their length, so the quietest fifth was learned at some four times the pace and the wildest at 0.4 times, and neither tells more or less for it. Within a fifth the readings weigh about alike, so its lesson is as sure as it was. What the judge learns in quiet positions does not help it in the melees, and half of what it tells (in squares) lies in the wildest fifth, a twentieth in the quietest.

So the yardstick holds for ways that treat all states alike, as its two known trials do, and not for those that move weight from one kind of state to another. The same trap is known from networks that learn a mean and its variance at once: the noisy places are starved (https://arxiv.org/abs/2203.09168); in reinforcement learning weights by the targets' variance are reported to help (https://arxiv.org/abs/2201.01666). The code stays on its branch. The long teaching goes on in its registered form.

### The same words, used in other ways, tell no more (read on January 1 at 15:55, not registered)

Ten sets of games, `more_turned`'s words of the drawn walks and recruits, each fit on nine sets and read on the tenth. What the judge says of a move comes true in the same proportion whatever its size, the spread of its decision's moves, how often the move was drawn or who is ahead: 0.64 of it at λ = 0.95 and 0.53 at 0.99. Curves, scalings by the spread and weights by how often a move was drawn add between -0.22 and +0.02 thousandths to the 5.01 that it tells at 0.99. Only the kind matters a little: 0.48 of a word on a walk comes true and 0.84 of one on a recruit, worth +0.11 ± 0.09. Not followed.

*What went wrong on the way:* uses that do not take a decision's mean away promised +1.3 to +1.5 thousandths. A policy's lesson has to take it away, since what a whole decision is worth says nothing of which move to choose.

**What a trial can tell.** With 21 sets of 1,000 games to learn from and 7,200 to read, a trial knows what a judge tells to ±0.12 or 0.13 of some 4.2 thousandths: a change worth 1.5 to 2 times the games shows, a smaller one does not. So smaller ones are taken only where they change no result. Fewer draws do not make the reading cheaper: of eight draws a decision 2.4 boards differ and are read, and the first three draws already hold 95% of them, the first two 82%.

### Turns that begin decided (read on January 1 from 17:07 to 17:28, not registered; its trial registered at 17:38, before it ran, and read at 18:10)

**Where does more teaching make the judge tell more?** `more_turned` is `more_third` after a second sweep over the same games. On the ten test sets (7,200 games, 871,873 choices) the sides' turns are put in order by how sure of the winner the judge was as they began, by its own words of an earlier reading at a third of the moments. Each column leaves out the turns that began surer than its figure; rows are what the card has to read, 180 a turn and 48 a reading:

| left out: turns that began surer than | 0.87 | 0.78 | 0.66 | 0.54 | 0.41 | 0.30 |
|---|---|---|---|---|---|---|
| of the rows | 0.20 | 0.30 | 0.40 | 0.50 | 0.60 | 0.70 |
| of what `more_turned` tells (squares, λ = 0.95) | 0.00 | 0.04 | 0.11 | 0.24 | 0.38 | 0.50 |
| of what the second sweep added to it, λ = 0.95 | -0.01 | 0.04 | 0.10 | 0.19 | 0.31 | 0.42 |
| the same at λ = 0.99 | -0.01 | 0.05 | 0.10 | 0.15 | 0.23 | 0.36 |

Where a game is nearly decided no single choice counts for much, and half of the card's time goes there. Other signs known before a turn were tried:

- *how restless the judge's word had been* (the running mean of its changes' sizes): as good (the quietest half holds 0.18 and 0.16 of the added part, for 0.19 and 0.15), but it takes a running mean where the other takes one word. Both together are hardly better than sureness alone (0.19 of the worth in the surest half for 0.21).
- *the players' own logged estimates:* too poor a judge of who is ahead. By a player's first estimate in its turn the surest 30% hold 0.15 of what was added, and the surest half 0.32.
- the turn's number, the fights of the two turns before: nothing.

**Built** (`tools/critic.py --sure S`, branch `feature/judge-unsure-turns`): a turn is left out of what the judge learns from where its last word before the turn was surer than S, by what an earlier sweep or reading left in its folder. The choice sees a turn's past alone, so what came of a turn does not say whether it is learned from; and in the returns of the other turns the earlier words stand where nothing is read again. Prioritized replay (https://arxiv.org/abs/1511.05952) also puts the learning where the estimate moves, but chooses by the error itself, which needs weights against the bias that this brings.

**The trial.** `more_third` goes on over the same 21,000 games from their boards' other ends, as `more_turned` did, but learns from no turn that began surer than 0.5. On 150 games of `small_fifth` that leaves 0.50 of the rows and 0.51 of the readings. It is read on the same 7,200 games. The number that decides, told thousandths of walks and recruits at λ = 0.99, against `more_turned` (+0.86 ± 0.17 over `more_third`): by the table it should lose 0.15 ± 0.12.

- *-0.35 or better,* so 60% of what the sweep adds for half of its time, and the results alone do not speak against it by two of their errors: every further sweep over stored games is made so.
- *under that:* out.

Besides, not deciding: whether its words on decided boards drift away from the results, since it learns nothing there any more.

**Read at 18:10 on January 1: taken** (0.100.0). Told of walks and recruits together on the same 7,200 games, in thousandths:

| judge | λ = 0.95 | 0.98 | 0.99 | 1, the results alone |
|---|---|---|---|---|
| `more_third`, one sweep | 5.23 ± 0.19 | 4.65 ± 0.27 | 4.20 ± 0.35 | 2.83 ± 0.78 |
| `more_turned`, a second one over every turn | 6.11 ± 0.20 | 5.53 ± 0.27 | 5.07 ± 0.35 | 3.56 ± 0.79 |
| `more_sure`, a second one without the turns that began surer than 0.5 | 5.85 ± 0.20 | 5.28 ± 0.28 | 4.78 ± 0.35 | 3.07 ± 0.78 |
| its difference from `more_turned` | -0.26 ± 0.08 | -0.25 ± 0.11 | **-0.28 ± 0.14** | -0.48 ± 0.30 |

- The shorter sweep brings two thirds of what the whole one does (+0.58 for +0.86), in 9.4 minutes for 19.5. I had expected -0.15 ± 0.12: the turns left out hold 15 to 19% of the gain, and leaving them out cost a third of it. What a judge learns on decided boards serves it on the others too. In squares, which go as the number of games does, it is 0.65 of the gain in half of the time: some 1.3 times as much an hour, and not the 1.6 that the table above promised.
- **Its words on decided boards do drift.** Where it had been surer than 0.5 it is now less sure, by 0.054 on average and by 0.068 between 0.7 and 0.87. Its squared error against the results is the same there (-0.0003 ± 0.0007), because it had been surer than they bear out by 0.035. One such sweep does no harm; several in a row would. So after one a judge goes over all the turns again, or a reading shows first that the drift has stopped.
- The loop's judge has the same setting (`--critic-sure`); no line uses it yet.

### Longer steps along weak directions (read on January 1 from 18:33 to 18:57, not registered)

A second sweep over the same games teaches the judge almost as much as new games would. So it may be its steps that hold it back, not its games. SOAP divides a direction's gradient by the root of its variance, where a full natural step would divide by the variance: along directions in which the gradients are weak it goes too slowly for that. Whether longer steps there would pay was asked of the judges kept along the teachings.

*The signal is there.* Along the optimizer's own axes, the moves of sets that lie six or more apart point the same way more than chance allows. Per step that signal, squared and in units of the gradients' variance, is 1 to 2 in ten thousand over `more_third`, about the same for directions whose gradients differ in size by a factor of a hundred. If the directions were independent of each other, a step that is longer along the weak ones would then gain several times as much.

*They are not.* `more_turned` was moved on by once and three times its own move from `soap_on`, and back by once, along the directions of one size of gradient at a time. Its cross-entropy against its own returns on 600 games of `small_like` that it has not learned from, in 1e-5 nats (`wesnoth_runs/tools/judge_bins.py`):

| root of the gradients' variance | directions | the move taken back | made twice | made four times | best, in units of the move |
|---|---|---|---|---|---|
| under 1e-6 | 7.6M | -6 ± 6 | +8 ± 7 | +24 ± 15 | taken back |
| 1e-6 to 3e-6 | 2.8M | +2 ± 9 | +24 ± 15 | +187 ± 37 | -0.4 |
| 3e-6 to 1e-5 | 2.5M | +89 ± 8 | +87 ± 10 | +1,052 ± 47 | 0.0 |
| 1e-5 to 3e-5 | 1.2M | +140 ± 11 | +77 ± 11 | +1,038 ± 48 | +0.1 |
| 3e-5 to 1e-4 | 0.5M | +206 ± 16 | +158 ± 17 | +1,846 ± 75 | +0.1 |
| over 1e-4 | 0.15M | +770 ± 36 | +675 ± 34 | +6,510 ± 227 | 0.0 |
| all together | | +2,444 ± 90 | +3,170 ± 118 | +29,277 ± 816 | -0.1 |

- **Longer steps along the weak directions would do harm,** so the exponent of the optimizer stays. Along the weakest ones the judge has gone too far already, at hardly any cost. What it has learned lies along the strong ones. The squared errors against the results say the same.
- The moves along different groups add to each other's cost: taken back together they cost twice what they cost one by one.
- The returns hold the judge's own later words, which favours where it stands; the results alone are too noisy to place the best point.
- *So the second natural step of the judge (registered above at 22:13 on December 31) is not run.* The first found some 0.0015 nats a reading in 4,000 games at its best length. The two sweeps of small steps brought 0.024 over 42,000, which is 0.0023 for 4,000.

*Nor does it learn its games by heart.* In the second sweep its squared error, read before it learns from a game again, is lower than in the first by 0.0074 ± 0.0013 on games that it has seen once; on the test games it fell by about as much (by 0.002 to 0.010 on five sets).

### A game gone over a third time (registered on January 1 at 18:59, before its run)

After the second sweep over the stored games the judge can go over them again, or learn from new games. A further sweep costs 0.06 s a game, a new game of the present player 0.31, one of a light player some 0.14 (`docs/light_player_prereg_20270101.md`). `more_turned` goes on over the same 21,000 games, from the ends of the first sweep but at other moments, over all turns, with the same settings. It is read on the same 7,200 games.

*What decides:* what it tells at λ = 0.99 beside `more_turned`'s 5.07.
- *+0.25 or more* (some half of what as many new games would bring): the stored games get a third whole sweep before the judge learns from new games played for it alone.
- *+0.10 to +0.25:* by turns.
- *Under +0.10:* new games come first.

*Expected:* +0.30 ± 0.15, since it does not learn them by heart. The exam's error is some 0.14.

**Result (read on January 2, written down at 10:29): +0.35 ± 0.15 at λ = 0.99, so a third whole sweep comes before new games.** Of the 7,200 games' walks and recruits `more_thrice` tells

| λ | 0.95 | 0.98 | 0.99 | 1 (the results alone) |
|---|---|---|---|---|
| after two sweeps (`more_turned`) | 6.11 | 5.53 | 5.07 ± 0.35 | 3.56 ± 0.79 |
| after three (`more_thrice`) | 6.16 | 5.76 | 5.42 ± 0.36 | 4.35 ± 0.79 |
| difference | +0.05 ± 0.08 | +0.23 ± 0.12 | **+0.35 ± 0.15** | +0.79 ± 0.35 |

- It gains on both kinds of choice: recruits +0.91 ± 0.35, walks +0.26 ± 0.17.
- *It does not learn the games by heart:* what it gains shows most in the results of games it has never seen, and not in the near changes of the word.
- For the judge that has read all stored games (`whole`) the second sweep is done and its exam is queued.

### What the judge changes its mind by (read on January 1 at 12:28, not registered)

`more_turned` on the 7,200 test games, the luck of the fights told apart (`reacts.py`). Where a change of its word is right, nothing more comes after it on average. The table says what does come, as a share of the change, by the games' results and by targets that look less far:

| the change | a game | its size (rms) | what comes later, λ = 0.95 | by the results |
|---|---|---|---|---|
| a fight is begun, before its dice | 82 | 0.043 | +0.06 ± 0.01 | +0.11 ± 0.03 |
| the dice of a fight | 82 | 0.050 | +0.04 ± 0.01 | **-0.02 ± 0.02** |
| a walk | 268 | 0.029 | -0.08 ± 0.01 | -0.14 ± 0.02 |
| a recruit | 41 | 0.032 | +0.10 ± 0.01 | **+0.33 ± 0.06** |
| a side ends its turn (the word on the finished turn less the one before) | 29 | 0.029 | -0.61 ± 0.02 | **-1.23 ± 0.09** |
| the next side's first word on that board | 29 | 0.092 | -0.17 ± 0.00 | -0.13 ± 0.02 |

- **What the dice bring is judged rightly:** chance throws them, so this is as clean a test as there is, and a unit lost or saved moves the word by what it is worth in the results. Recruits are held for a third too little.
- **The word on a finished turn is no better than the one before its end:** whatever changes there is undone. The next side's first word, on the same board but for healing and income, is right by seven eighths.
- These jumps do not touch what it says of moves: of its word on a walk 0.67 ± 0.03 holds when the turn ends, 0.62 ± 0.03 at the next side's first word, 0.45 to 0.5 from two turns later on. A third is gone within the turn itself.

Three thoughts that this gave, measured on the same words and not built:

1. *One value for the board on which a turn passes,* the mean of its two readings, in the judge's targets. They would lie nearer to the results by 0.0007 in squares of 0.3311 at λ = 0.95, a twentieth of their noise.
2. *The jumps in the policy's second lesson.* It leaves them out already. Half of each in its place is no better along the six directions of known worth (a cosine of 0.76 for 0.75, with the same noise).
3. *A weight for each kind of move and stage of the game.* Of its word on walks 0.25 ± 0.11 is true in a side's first two turns and 0.51 to 0.56 later; on recruits 0.51 ± 0.09, then 1.0 to 1.3. The best eight weights would raise what it tells from 5.53 to 5.76 thousandths (λ = 0.98): a table beside the network for 4%.

### The truth runs out along a line, and its own games bring it back no faster than older ones (read at 13:20 on January 1)

**What one judge tells of the players along their lines.** `more_turned` has learned none of these games. Told thousandths of walks and recruits at λ = 0.99, the share of its words that came true, and the same by the games' results alone:

| the games of | told | true | by the results |
|---|---|---|---|
| `small_like`, its start and rounds 1 and 2 | 6.56 ± 0.70 | 0.66 | 6.30 ± 1.59 |
| rounds 3 to 5 | 4.86 ± 0.79 | 0.49 | 2.60 ± 1.71 |
| rounds 6 to 8 | 3.67 ± 0.76 | 0.40 | 2.90 ± 1.76 |
| `small_judged`, round 1 (from 0.8 of that way) | 4.77 ± 0.60 | 0.51 | 2.25 ± 1.32 |
| its round 2, after one step | 3.57 ± 0.53 | 0.42 | 1.53 ± 1.23 |

Its words stay as large (told over true goes from 9.9 to 8.5) and less of them comes true. The player follows the judge's advice: what was right in it becomes its habit and is no more news, and what was wrong stays in the words. One step, by 2,400 games, used up a quarter of what was told.

**Do the present network's own games teach the judge what it lacks?** The second round's 2,400 games, which none of these judges has learned, at λ = 0.95, 0.98 and 0.99:

| the judge | λ = 0.95 | 0.98 | 0.99 |
|---|---|---|---|
| `soap_on`, from which the next began | 3.79 ± 0.29 | 3.35 | 2.99 ± 0.55 |
| `more_turned`: 21,000 games of December 28 to 31 besides, two sweeps | 5.12 (+1.32 ± 0.20) | 4.29 (+0.94 ± 0.30) | 3.57 (+0.58 ± 0.41) |
| the line's own after round 1: that round's 2,400 games besides, two sweeps | 5.06 (-0.05 ± 0.10 over `more_turned`) | 4.38 (+0.09 ± 0.15) | 3.74 (+0.18 ± 0.21) |

No. A thousand of the older games taught 0.063 ± 0.010 thousandths at λ = 0.95, a thousand of the line's own -0.02 ± 0.04; at 0.99 it is 0.03 ± 0.02 against 0.07 ± 0.09. A game of the present network, which takes 0.25 s to play, is worth no more to the judge than an older one from the disk. So the stored games come first, and no games are played for the judge alone while there are stored ones that it has not read.

**Taking the followed advice off the new does not help either.** If what the line's own judge said of a move has been followed, the rest of a better judge's word might be the truer part. The best mixture of the two words, its coefficients from the other half of the games, tells +0.06 ± 0.12 more than the better word alone over rounds 1 to 3, -0.70 ± 0.69 over rounds 4 to 6 and +0.07 ± 0.36 over rounds 7 and 8, and it does not subtract the older word (+0.13, -0.07 and +0.12 of it). Not built.

### What following a judge is worth, from stored games (read on January 1 from 19:58 to 20:08, not registered)

At a decision the move played and the eight drawn beside it are nine draws of one law: any of them might as well have been the one played. So
what a rule gains that picks one of the nine by a judge's words can be read without playing a game: it is the mean of (9 × the rule's chance of
the move played − 1) × what came after that move (`rule_worth.py`). The rule here is the one of the judged player's match, a chance in
proportion to exp(half the word / τ); what came after is taken as in `results_told.py`, with the fights' luck out. Elo over one side's 64 choices
a game, on the 9,600 games of `like06`, `l01` to `l08`, `j01` and `j02`, by `more_turned`:

| τ | λ 0.95 | 0.98 | 0.99 | the results alone | nats a choice |
|---|---|---|---|---|---|
| 0.01 | +39 ± 1 | +35 ± 2 | +31 ± 2 | +19 ± 6 | 0.07 |
| 0.005 | +56 ± 2 | +49 ± 3 | **+44 ± 4** | +26 ± 9 | 0.16 |
| 0.0025 | +69 ± 2 | +61 ± 4 | +55 ± 5 | +29 ± 13 | 0.32 |
| 0.00125 | +76 ± 3 | +66 ± 5 | +59 ± 6 | +25 ± 17 | 0.50 |
| always the best word | +81 ± 4 | +70 ± 6 | +60 ± 8 | +5 ± 21 | 1.00 |

- **It agrees with the match that was played.** For the judge of December 31's match (`judge_new`) and its network's own 800 games it gives +38 ± 10
  at λ = 0.98 and +40 ± 14 at 0.99; the match gave +51 ± 9. `more_turned` is worth +72 ± 10 on the same games, nearly twice as much.
- **On the line's newest games the same judge is worth less**: +45 ± 5 (0.98) on `j02`. What it can tell has been used up in part.
- Trusting the words harder than τ = 0.0025 gains nothing that can be seen. Weighing the play's own preference besides, by how often a move came up
  among the nine, changes the gain by 2 Elo at most.

### Which returns show a judge what it does not know yet (read on January 1 at 21:53, not registered)

The long-taught judge `whole` learned on from `more_turned`. What it says of a walk or recruit beyond the older judge, d, is 72% of its word, squared. The older judge could have learned d from its own returns, so they can be asked how well they show it
(`missing_by.py`, 5,600 games that neither has learned from; the fights' dice thrown four times more and their luck taken out, but for the last column). Information: what is shown over its error, squared, which twice the games double.

| λ | shown, thousandths | share of d | information | with the dice as they fell |
|---|---|---|---|---|
| 0 | 0.94 ± 0.10 | 0.11 | 90 | 38 |
| 0.8 | 1.80 ± 0.13 | 0.20 | 203 | 94 |
| 0.87 | 2.22 ± 0.14 | 0.25 | 242 | 118 |
| 0.93 | 2.92 ± 0.17 | 0.33 | 284 | 145 |
| **0.95** | 3.32 ± 0.19 | 0.37 | **291** | 153 |
| 0.97 | 3.94 ± 0.24 | 0.44 | 280 | 155 |
| 0.99 | 5.00 ± 0.36 | 0.56 | 193 | 118 |
| 1 (the results) | 5.38 ± 0.89 | 0.60 | 37 | 26 |

- **The judge's λ of 0.95 stays:** nothing between 0.93 and 0.98 shows clearly more. d was learned by that λ, which favours it a little.
- **The player's second lesson, what came after each move, is better taken at 0.95 than at 0.87:** 1.2 times the information of what the judge does not say, from the same games. The line does so from its third round on (departure 4 of `docs/small_judged_prereg_20270101.md`).
- Other throws of the dice double the information of a game, and yet they were worth only 1.24 times the games to the judge itself, whose steps were as long as without them. A judge that learns from them should take longer steps; to be tried where games are dear.
- *`whole`'s own words* are taken back by its later ones much less than the older judge's were (at λ = 0.95 0.20 of them for 0.38), while the results still take back 0.45 ± 0.09 for 0.69 ± 0.11. What is false in them now shows only over hundreds of decisions.

### What the returns' noise is made of (read on January 2 from 00:52 to 00:53, not registered)

From round 5 on `small_judged` learns from what came after each move, by the judge's words with the fights' luck taken out. The squared size of these returns is the lesson's noise. Could it be made quieter without more games? Read on
the games of rounds 3 and 4, where eight more moves were drawn beside each walk and recruit:

- **The played move's own part is nothing.** What the judge says right after the move, less what it says after the drawn ones, has a square of 0.5 to 0.7% of the returns' at λ = 0.87. So the drawn moves, which tell this part nearly
  without noise, cannot quieten the returns.
- **The drawn moves' mean word as the baseline,** in place of the word before the move, leaves 0.92 of the square at λ = 0.87 and 0.97 at 0.95. Reading the drawn moves' boards takes a tenth of a round's time. Not taken.
- **The judge's earlier words say nothing more.** A least-squares baseline from the words on the 1 to 16 boards before this one, fitted on round 3 and read on round 4, leaves 1.000 of the square at every λ from 0 to 0.95. Its words
  are a fair game to their own past.

So the noise is what the rest of the turn and the next turns bring. Fewer of them (a lower λ) are quieter and hold more of the judge's own errors; otherwise only more games help, a judge that knows more, or a better guess of
where the true gradient lies.

## Does the judge learn more from a game if it also learns what the players did? (December 31)

**Why.** A game's result tells the judge one thing about some 350 boards; the move that was made tells one thing about each. What a board is worth hangs on what the players will do on it, and networks for board games that also
learn such targets need fewer games (KataGo, https://arxiv.org/abs/1902.10565). So the judge as it stood before round 2 (1,133 steps) went over the games of rounds 2 to 5 once more, with every setting as before, and its own policy
heads learned each move on the same trunk: -log p of a move weighs 0.2 beside a reading's cross-entropy (`tools/critic.py --moves`, branch `feature/judge-knows-moves`, 17ed91d4). At that weight the two gradients in the trunk are about
equally long. *This was not registered beforehand.* The rule was set after the squared errors were known and before the words on moves were read: it is taken only if those tell more by two standard errors.

| the judge | squared error on 1,600 games that none learned from | true part of its word on a move, 12,000 pairs played on | the truth told, all draws (thousandths) | among draws that are no fights |
|---|---|---|---|---|
| before round 2 | 0.537 | 0.24 ± 0.05 | 9.98 | 3.46 |
| after rounds 2 to 5, the result alone | **0.518** | **0.30 ± 0.05** | **10.70** | **3.76** |
| after rounds 2 to 5, with the moves | 0.527 | 0.27 ± 0.06 | 9.67 | 3.40 |

(The last two columns are means over the closing words of all three judges as the truth; each has an error of some ± 0.5 and ± 0.4, most of it shared.)

**Not taken.** With the moves it is worse at the result over each round's games before it learned from them, by 0.010, 0.009, 0.008 and 0.015 ± 0.002, its words on moves tell no more, and a round takes 1.5 times as long. The moves were
still being learned at the end (-log p 1.36 in round 2's games, then 1.18, 1.13 and 1.04; the players' own is 0.66), so a much longer teaching might still gain by them; 8,000 games do not. The branch stays unmerged.

**What the first two lines say:** 8,000 more games made the judge's words tell some 7% more. It still learns, slowly.

### How far the returns should look (read on January 2 from 01:28 to 01:43, not registered): λ stays at 0.87

In a round nearly all of a step is chance, so what it gains goes as the true part of the lesson, squared, over its noise; what is false in the lesson hardly counts beside the noise. The noise is read on rounds 5 to 8 of `small_judged`. The true part was first read along the six directions whose worth matches have told
(`true_part.py`; sum of promise times truth, over the truths' squares):

| λ | the returns' mean square | true part by `soap16`'s words | by `judge_new`'s |
|---|---|---|---|
| 0 | 0.00086 | 0.80 ± 0.10 | 1.00 ± 0.12 |
| 0.5 | 0.00115 | 0.78 ± 0.09 | 0.86 ± 0.10 |
| 0.7 | 0.00171 | 0.77 ± 0.09 | 0.80 ± 0.10 |
| 0.87 | 0.00366 | 0.73 ± 0.10 | 0.74 ± 0.10 |
| 0.95 | 0.00927 | 0.68 ± 0.13 | 0.74 ± 0.13 |

- **That would make λ = 0.5 worth 3.6 to 4.3 times 0.87, and it is wrong.** The six directions came from lessons that followed the judge's word at once, so short returns shine along them. Matches of steps say how much truth each lesson holds in all: (worth of a root nat) x (what the step promises on its own games) is
  155,000 to 170,000 Elo² a nat for the returns at 0.87 (two matches) and 27,000 to 38,000 for the like moves. Along the six directions the like moves are 0.36 of the judge's word at once, which puts that whole word at some 75,000 to 105,000: half of what the returns hold at 0.87.
- *With half the truth* λ = 0 is worth 0.8 to 1.6 times 0.87, and by what a later judge knew and an earlier one did not (the table under "Which returns show a judge what it does not know yet") 0.8 times. Between 0 and 0.92 λ makes little difference. Around 0.7 no reckoning puts it below 0.87, and some above: to be tried once, when a
  match can tell.
- **What the word changes by at a move is mostly drift.** On 800 games with eight free draws a decision (`fresh_06`, `judge_new`; no fights) the change's mean square is 0.00097: 0.00026 is the choice among the draws, 0.00069 the mean of the draws less the word before the move, which a perfect judge would not have.
  The drift is true: later words and the result do not take it back (+0.06 ± 0.10 of it by the result), where they take back 0.92 ± 0.13 of the choice's part. It is what a side still has to do in its turn, on which the word does not count (above, "What it misses is what is still to be done in the turn").
- *The mean of freely drawn moves as the returns' baseline* would leave 0.84 of their noise at λ = 0.87 (eight draws; 0.85 with four), the mean of like moves 0.92. Not taken: reading other draws costs about what it brings, and the like moves' mean brings a round some 4%.

### Credit by nearness (read on January 2 from 02:05 to 03:21; the exam's rule written at 03:23, before it is read)

**Whose later events say how good a walk was?** `whose_later.py` splits what comes after a move by whom it concerns. 288,719 walks with like draws (`like06`, rounds 3 and 4 of `small_judged`), the words of `more_turned` with the fights' luck out. The advice is the word right after the walk less the mean over its like draws, with a mean square of 79 millionths. Each row gives how much of it those later events take back, and in brackets their own mean square, the noise:

| later events | λ = 0.87 | λ = 0.95 | λ = 0.98 |
|---|---|---|---|
| all | −0.348 ± 0.022 (2,859) | −0.448 ± 0.034 (7,986) | −0.519 ± 0.051 (21,807) |
| the same unit, this turn | −0.231 ± 0.011 (273) | −0.261 ± 0.012 (341) | −0.273 ± 0.012 (371) |
| the same unit, later turns | −0.005 (1) | −0.031 ± 0.004 (51) | −0.067 ± 0.009 (328) |
| others within 3 hexes of its start | −0.086 ± 0.008 (388) | −0.103 ± 0.013 (961) | −0.113 ± 0.020 (2,276) |
| others near its goal only | −0.009 ± 0.006 (149) | −0.011 (464) | −0.008 (1,213) |
| ends of turns | −0.018 ± 0.004 (276) | −0.034 ± 0.008 (794) | −0.043 ± 0.014 (2,409) |
| others farther away | +0.005 ± 0.011 (1,175) | +0.001 ± 0.021 (4,478) | +0.002 ± 0.036 (13,353) |

- *What is wrong in the judge's advice* is put right by what the same unit does next, and a little by others near its start. What happens farther away puts nothing right and is 40 to 60% of the noise.
- *What the judge does not know at all* is another matter. With the words of `whole` beside them the same returns also tell by whose events the further knowledge of that better judge shows. Of 0.203 ± 0.027 in all at λ = 0.87 the same unit shows 0.081 ± 0.014, others near the start 0.033 ± 0.010, near the goal 0.021 ± 0.007, **farther away 0.040 ± 0.013**, the result 0.015 ± 0.008. At λ = 0.95 farther events show 0.092 ± 0.023 of 0.322, at 0.98 0.155 ± 0.039 of 0.436. So far events do tell something, and a credit that leaves them out loses a fifth to a third of what the judge has yet to learn.
- *For recruits* far events count in both senses (14 hexes and more: −0.069 ± 0.024 of −0.169 ± 0.042).

**What it could bring** (a reckoning, not a measurement). With the near events alone the later part of a walk's credit has 3.5 times less noise, and for what is not yet known it carries some 1.2 times as much information. That part is one of several in a round's lesson, so a round's squared worth would rise by 5 to 10%: under half an Elo a round. A weight for each row of the table would carry twice the information and needs eight fitted numbers, which is not worth having.

**What is built:** `--near-hexes 3 --near-share` in the pass and the loop, on the branch `feature/near-credit` (off by default). The choice of the hex, given which unit walks, is weighed by the returns of near events; every other part of the decision keeps the whole return.
- It touches Principle 3. It adds no reward and no rule of play; it leaves out of a credit what the choice can hardly influence, as λ does in time.

**The exam.** The way that rounds 5 to 8 went by the returns alone (`way58`) is added to the networks that played rounds 3 and 4, and the change of every decision's law is read on those 1,000 games, which the way has never seen, apart for each part of the law and for each row of the table.
- *The rule:* the credit by nearness goes into the line's next rounds if, for where a walk goes at λ = 0.87, the events it leaves out (near the goal alone, farther away, ends, the result) promise nothing or less along that way, and those it keeps promise more than nothing by two of their errors. Otherwise its branch stays out.
- *Expected:* the events left out hold some 5 to 10% of what the way promises, with an error as large. So it more likely stays out.
- *What else it is read for,* without a rule: in which part of a decision the returns' truth lies, held against where the noise and its price lie (`training/metrics/step_length_20261230/README.md`).

**Read at 03:31: the rule is met, and the credit by nearness goes into the line's next rounds.** For where a walk goes at λ = 0.87 the events it leaves out promise −15 ± 12 Elo along the way, those it keeps +38 ± 5 (the words of `more_turned`, rounds 3 and 4).
- *A flaw of this exam:* along the whole way a few rare moves, whose chances change by factors of a hundred, carry most of its error, and the way's promise as a whole read +9 ± 45. So the networks were set a tenth of the way ahead and read again, with the changes cut at 1.5 along the whole way (`moved_parts.py`, `parts_told.py`; 03:39 to 04:30). That gives +32 ± 5 in all.
- *The finer reading says the same:* for where a walk goes near events promise +11 ± 2 by the words of `more_turned` and +16 ± 2 by those of `whole`, the others −1 ± 2 and +1 ± 2. Along the way of rounds 9 to 12: +11 ± 2 and +13 ± 2, the others −2 ± 2 and −4 ± 3.
- **Only what comes after the walk counts there** (04:30). Nearly half of a nearby return was the walk's own change of the word, and most of that is what the word changes by wherever the unit walks. That part says nothing of where to: by the exact ratio of chances it promises +3 ± 1 and −1 ± 1 along the one way, +1 ± 2 twice along the other. How good the walk itself was is what the moves drawn beside already tell, with some nine times less noise. So where they were drawn the pass leaves the walk's own change out of the nearby return.
  - *The noise,* each walk weighed by how open its hex was, rounds 3 and 4, in millionths: the whole return 2,174 and 2,937 (`more_turned`), 2,717 and 3,868 (`whole`); the nearby one with its own change 828 and 1,159, 1,079 and 1,551; what comes later alone 494 and 708, 770 and 1,144. So the lesson on where a walk goes gets 3.4 to 4.4 times less noise.
  - *What is left still promises something:* +3 ± 2 and +6 ± 2 along the way of rounds 5 to 8, which learned from what came alone. Along the way of rounds 9 to 12, which the judge's word on the drawn moves led, it takes some back: −1 ± 2 and −6 ± 2.
- Which unit walks is not like that: near events promise +28 ± 2, all others −15 ± 3. It keeps the whole return.
- *The idea is known:* Factored Policy Gradients (https://arxiv.org/abs/2102.10362) weigh each component of an action only by the rewards it can influence, and name the trade that a sparser picture of who influences what makes: less noise for some bias.

### Credit by part (read on January 2 from 03:31 to 04:30, not registered)

**Verdict (January 2, 06:52): not kept.** Rounds 13 to 16 of `small_judged` took the weights reckoned below and gained 5 ± 9 Elo, where 27 ± 15 were expected (`docs/small_judged_prereg_20270101.md`). What follows is the reading that led to them.

A move is chosen in parts: a unit, a recruit or the end; which unit; attack or walk; the hex. `parts_told.py` reads what a way promises in each, by returns at λ = 0.87 on 1,800 game-sides that it has never seen. The cost is the price of a nat in each part (`training/metrics/step_length_20261230/README.md`) times the part's share of a step by the returns.

| part | share of a returns' step | share of what it costs | share of what rounds 5 to 8 promise, words of `more_turned` | of `whole` |
|---|---|---|---|---|
| a unit, a recruit or the end | 22% | 33 to 46% | 0.18 ± 0.06 | 0.18 ± 0.05 |
| which unit | 39% | 5 to 23% | 0.48 ± 0.07 | 0.32 ± 0.07 |
| attack or walk | 1% | 3 to 5% | 0.00 ± 0.02 | 0.01 ± 0.02 |
| a walk's hex | 29% | 27 to 28% | 0.32 ± 0.07 | 0.45 ± 0.07 |
| what and where to recruit | 8% | 12 to 18% | 0.00 ± 0.04 | 0.02 ± 0.04 |

- *The costs have two values* because the prices a decision add up to 40% of what random change really costs in matches. The first takes the rest to be spread evenly over the nats, the second by the prices.
- **Three parts take 48 to 69% of the cost and hold a fifth of the promise:** whether a unit, a recruit or the end; attack or walk; what and where to recruit. With 0.3 of their weight the returns' lesson would be worth 1.3 to 2 times as much, squared (a reckoning).
- *Which unit moves next* costs next to nothing, and its promise is doubtful. λ counts within a turn, so to do first what raises the word looks like a gain even if the turn ends the same. With the rest of the turn counted in full it promises +4 ± 9 and +7 ± 12, and along the way of rounds 9 to 12 it is negative. It keeps its weight, since changes there cost nothing.
- *How it is read:* by the change of the chance itself over the chance, not of its logarithm, whose second order gives away a little wherever the word rises by itself. Cut at 3, or not at all, the first part keeps 0.17 to 0.22 of the promise.
- *It sets steps, not aims.* Each part's gradient keeps its sign, and where it is zero it stays zero: a step size for each part, measured.
- **Built:** `--dear-share SHARE` in the pass and the loop (off by default), beside `--near-hexes` and `--near-share`. Both go into rounds 13 to 16 (`docs/small_judged_prereg_20270101.md`, departure 11).

### Which of the two lessons still holds (read on January 2 from 08:22 to 09:32, not registered)

**Withdrawn (10:28 on January 2): the numbers along the drawn moves' steps are wrong, and so is what follows from them.** The drawn moves' step was got by taking the returns' step from the mixed one. That is right only if the step is a linear function of the gradient, and it is not:
- *The test that should have come first:* in an exact solution the returns' gradient along the drawn moves' step equals the drawn moves' gradient along the returns' step. Within rounds 9 to 12 the first reads −84,000 to −411,000 Elo² a nat, the second +131,000 to +188,000. So each mixed step holds only 0.3 to 0.7 of the returns' step that it should, and the difference holds the rest of it with a wrong sign. That alone makes other rounds' returns read below nought along it.
- *What does not rest on the subtraction:* gradients are linear. The drawn moves' gradient reads +5 ± 1 Elo a root nat along the returns' steps of other rounds, so the judge's word still holds something there. And other rounds' returns read 17 ± 3 along the mixed steps as they were taken, against 37 ± 2 along the returns' own.
- *So the open question is another:* why the mixed steps hold so little of what both of their lessons say. They may be badly solved. "Is the mixed step solved?" below is the test.
- *The last two points of the record below* (the returns have not weakened; they are all but blind to the harm of noise) do not rest on the subtraction, and stand.
- `lessons_apart.py` now prints that test first, and takes no difference of steps.

What was written at 09:32, for the record:

**The judge's word on the drawn moves no longer holds along the steps that it makes; the returns hold as they did.** Rounds 9 to 12 learned from a sum: the judge's word on eight drawn moves, and 0.09 times the return of the move that was played. A pass with the returns alone over the same games (`returns_rounds.py`) leaves the first by subtraction, and the steps come apart in the same way. Then each round's gradient is read along the steps that *other* rounds made (`lessons_apart.py`). In Elo a root nat:

| what other rounds say | along the drawn moves' steps (rounds 9 to 12) | along the returns' steps (rounds 5 to 13) |
|---|---|---|
| the returns, λ = 0.87 | **−11 ± 4** | 37 ± 2 |
| the judge's word on the drawn moves | 63 ± 5 | 5 ± 1 |

- **The judge takes its own word back.** A return at λ = 0.87 is the change of its word at the move and over some eight decisions after it. Along these steps what comes after takes back all that the word promised at the move, and a little more.
- **Matches say the same, less sharply.** With a nat of noise at 137 Elo, rounds 5 to 8 (+26 ± 9) give the returns' steps 59 ± 10 Elo a root nat, and rounds 9 to 12 (+16 ± 9) give the mixed ones 48 ± 10. That leaves 21 ± 16 for the drawn moves' part.
- **What to learn from now:** by these truths and the energies of both parts the best mixture is worth 60 Elo a root nat, and the returns alone 59. So the drawn moves go out (`docs/small_judged_prereg_20270101.md`, departure 12). They had taken more than half of each step's length.
- **The returns' lesson has not weakened** from round 5 to round 13: 38 ± 2 read before a step was taken, 35 ± 2 after.
- **What does not fit yet.** A step of 0.05 nats is nearly all noise, and noise costs 137 ± 15 Elo a nat in matches. So the true slope along a step falls by 2 · 137 · √0.05 = 61 once the step is taken. The returns see it fall by 3 ± 3. At λ = 0.87 they are all but blind to the harm that noise does, so they cannot tell how far to go. It is also a test with a known answer for other reaches: a return that sees more of this harm sees more of the truth.

### Is the mixed step solved? (registered on January 2 at 10:28, before it ran)

**The suspicion.** A round's natural step starts from a metric that the pass's own groups tell, and five products with the policy's curvature mend it. The groups' gradients tell the policy's metric only if every part of a decision is weighed alike. In the mixed lesson the drawn moves weigh on where a unit goes and on what is recruited and on nothing else, so the metric reads the rest of the policy far too soft, and five products may not mend that.

**The test,** some 35 minutes of the card after round 20 (`wesnoth_runs/tools/solved_apart.py`). For rounds 9 to 12 three gradients: the drawn moves' alone (the mixed less 0.09 of the returns', which is exact), the returns' alone, and the mixed one.
- *Each is solved again* by ten products over 32 game-sides that its gradient has not seen, from a metric that the returns' gradients of the other rounds tell. The steps after 3, 5, 8 and 10 products are kept, the best step within all thirty directions, and the sum of the two lessons solved apart.
- *The mixed one a second time* (added at 10:39, before the run), as a pass can do it by itself: its metric is told by eight groups of the round's own games whose credits are drawn signs in place of the lesson's. Such gradients have the policy's own curvature as their covariance, whatever the lesson weighs.
- *Every step is brought to a KL of 0.05* on other games, and the returns' gradients of the other eight rounds are read along it, in Elo a root nat. The mixed steps as taken read 17 there, the returns' own 37.

**What decides:** the best form of the mixed step, as the mean of the four rounds.
- *47 or more* (a round worth 1.6 of one by the returns alone): the line's next rounds learn from both lessons, as a departure of its own, by the cheapest form that a pass can make within 3 of the best.
- *Under 37:* the drawn moves go out, as departure 12 has it.
- *Between:* both again only if the match after round 20 reads under +15.

**Expected:** 45 ± 10. By the gradients alone an exact solution would read some 54.

*The bars are in another measure than the readings* (noted at 12:08, with rounds 10 and 12 read): 47 and 37 are reckoned with the KL that the pass reads of its step on past selves' sides, where the same step is about half as long as on the player's own games, on which this test measures. In its measure they are some 32 and 25. So a match decides in place of the bars: the four rounds' steps of both lessons against the four steps of the returns alone (`docs/small_judged_prereg_20270101.md`, departure 14).

**Read at 12:37 on January 2, before the match.** Every step at a KL of 0.05 on the next player's own games; the returns of the other rounds (5 to 13) along it, Elo a root nat, the mean of rounds 9 to 12. "Less the ways" leaves out the directions whose length matches have settled, as the line does.

| step | all of it | less the ways |
|---|---|---|
| mixed, as the rounds took it (five products, the lesson's own groups tell the metric) | | 10.1 ± 3.1 |
| mixed, metric told by the other rounds' returns, 5 and 10 products | 19.2 ± 1.8, 26.7 ± 2.0 | 23.5 ± 1.6 (10) |
| **mixed, metric told by drawn signs, 5 and 10 products** | 29.7 ± 4.2, **37.1 ± 2.5** | 25.0 ± 4.5, **33.8 ± 2.5** |
| mixed, within all forty directions of the round | 35.8 ± 2.2 | |
| the drawn moves alone, 10 products | 18.2 ± 2.6 | |
| the returns alone, as the line solves them | | 27.8 ± 2.5 |
| the returns alone, metric told by the other rounds' returns, 5 and 10 products | 20.6 ± 1.1, 21.5 ± 1.5 | |

- **The mixed step was badly solved, as suspected.** From the same gradients and games the better solve reads more than three times what the rounds took. Most of it comes from a metric that does not depend on what the lesson weighs (10 to 25 with five products, less the ways), the rest from ten products in place of five (25 to 34).
- *It reads 1.2 times the returns' own step,* not the 1.5 that I had reckoned for an exact solution.
- *More directions bring no more:* within all forty the step reads the same. An entry of the products' matrix errs by some 0.3 of its size over 32 game-sides, and with many directions that noise is solved for as well. For the same reason an earlier round's directions do not help a later round's solve (`recycle.py`: round 12 by its own ten 39, with round 10's ten added 14).
- *The returns are solved better by their own groups' metric than by the other one.* As I take it: their gradient is nearly all noise, and the metric that its own groups tell is that noise's own.
- *What weight the returns should have* beside the drawn moves: about what they have. Half a returns' step more would read 1.08 times as much at the best.
- By the bars in the test's own measure (32 and 25) both lessons would come back; the match decides.

**The match (12:52): +8 ± 9 Elo for the mixed steps of rounds 9 to 12 solved well, over the four steps of the returns alone** (819 to 781; +11 ± 8 with the dice's luck taken out). Both lessons come back for rounds 21 to 24.

### Does a metric carried over from round to round solve the step better? (registered on January 2 at 12:56, before it runs)

**Why.** Eight groups under drawn signs tell the metric of the mixed step; the returns' own step has 48 groups to tell its metric. Each group is one sample of it, so eight tell it roughly. More of them cost the pass a tenth of its time for every five. But the policy changes little from one round to the next, so the samples of the last rounds are as good as new ones, and keeping a running mean of them is what the method's authors do (K-FAC, Martens and Grosse 2015, from memory).

**The test** (`wesnoth_runs/tools/carried.py`, some 25 minutes of the card after round 24): the mixed gradients of rounds 9 to 12 again, with products over the very game-sides of the test above, from one metric told by eight groups of each of the four rounds, 32 in all.

**What decides,** read as above, less the ways:
- *ten products read at least 3 more than the 33.8 with a round's own eight groups:* the pass keeps its metric from round to round, such that some four rounds count;
- *five products read at least 33:* five are enough from then on, which saves a minute a round;
- *neither:* the metric stays as it is.

**Expected:** 37 ± 4 with ten products, 30 ± 5 with five.

*Read besides, deciding nothing* (added at 13:07, before it runs; some 8 minutes more): the returns alone solved from the same metric, with five and ten products. Above, their own step read 27.8 and the solutions from another metric 21; but that other metric had been told by eight gradients, their own by 48 groups, so the number of samples may be the whole difference.

### Which parts of a decision gained, and which only cost? (registered on January 2 at 13:43, before it runs)

A step by the returns is nearly all chance, and its gain and its cost need not lie in the same parts of a decision. By readings of stored games ("Credit by part") whether a unit, a recruit or the end comes next, attack or walk, and the
recruits take 48 to 69% of what such a step costs and hold a fifth of what it promises. By that reckoning a round would bring 1.3 to 2 times as much with 0.3 of their weight. The line tried that only in steps that were badly solved (rounds 13 to 16). And the
readings see neither what changes cost that hang together over many decisions, more than half of the price of noise, nor the results themselves. Two matches can tell it from results alone.

*How one match compares several parts.* A law over moves is the product of its parts' laws, and both networks read every decision. In each game a coin is thrown for each of four groups of parts: one side takes that group's laws from the second
network, the other side takes them from the first. A logistic fit of the results on the coins gives each group's worth, each to ±9 Elo in 1,600 games (read back right from made-up matches). Where parts bring something only together, half
of it goes to each, so the four add up to the whole way.

1. *The way:* round 20's network against the line's start. By the direct matches the whole way is worth +178 ± 19.
2. *The noise:* round 20's network against itself with the steps of rounds 5 to 8 and 17 to 20 laid on it once more, half of them turned round (what they share cancels) and 1.25 times as long.

| group of parts | nats a decision in match 2 | nats of all 20 rounds' steps, over those |
|---|---|---|
| a unit, a recruit or the end | 0.11 | 1.4 |
| which unit | 0.14 | 2.3 |
| where a walk goes, whom to attack | 0.26 | 5.4 |
| attack or walk, what and where to recruit | 0.06 | 2.5 |

(Read on 1,200 decisions of six games' first turns, on the processor; the rounds with drawn moves by a like sum of rounds 9 to 16's steps. The steps' lengths are those that their passes told.)

*What is reckoned.* Say a group's change over the way is worth n, and its noise costs c in match 2 and r·c over the 20 rounds (r is the table's last column). Then the lesson's true part was worth n + r·c, and the weight that would have been best for
the group is (n + r·c) / (2·r·c).

*What decides:* a group whose best weight is at most 0.6 of the weight of the other three together, by more than the error of that ratio, gets this smaller weight in the returns' lesson from the next leg on, 0.3 at the least. If there is none,
the returns keep their whole weight in every part, and this question is closed.

*Expected:* about 0 for the first group, +30 for which unit, +130 for the hexes, +20 for the rest; the noise −25, −10, −40 and −10.

### Does a walk learn more from what happens near it, in a step that is well solved? (registered on January 2 at 13:48, before it runs)

The credit by nearness was tried in rounds 13 to 16 only, in steps that the solver had spoiled, and it went out with them. The readings behind it stand ("Credit by nearness"): for where a walk goes, all that the returns promise comes from what
its own unit does next and from what happens within 3 hexes of its start, and those events hold 2.5 times less noise than the whole return. With such a credit the best weight of this part is some 3.3 times what it has now. By my reckoning a step
would then read 1.3 times as much a root nat, so a round would bring 1.7 times as much.

*The test:* rounds 17 to 20 learned from the returns alone. Their passes are made once more from the same games with `--near-hexes 3 --near-share 3.3`, everything else as it was; the other parts of a decision keep the whole return. Then what the
returns of the other twelve stored rounds (5 to 13 and 17 to 20, without the step's own) say along each step, old and new, at the KL of 0.05 that it really makes on games of the next player. Those returns are whole ones, so they favour neither.

*What decides:* 3 Elo a root nat or more over the steps as taken, in the mean of the four rounds: the returns' lesson takes this credit from the next leg on. Less: it is closed for good.

*Expected:* +7 ± 3, over some 20.
