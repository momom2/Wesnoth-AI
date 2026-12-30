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

**In the form it will run in** (`wesnoth_ai/value_teaching.py`: each round's games teach the head that has played them, 8 times over at λ 0.95, and the next round is read with it; from round 41's served head on, read on rounds 42 to 48): error 0.606 for 0.631, the credits' mean square 0.0355 for 0.0449, along the false
direction **+20 ± 13 for +59 ± 16**.

## What follows

1. The loop teaches its estimate so (`--value-sweeps 8 --value-lam 0.95`, branch `feature/taught-estimate`). It was one step of Adam a round.
2. **A lesson's rounds agreeing is no proof that it is right.** What was read of other rounds' gradients (the best step, the products, the weights by kind) holds the false part too. The proof is a match forward against back along what the rounds agree on, and the known loss.
3. *Is the false part why the line stands still?* Probably, not shown. The network had gone 0.7 root nats along the direction, about where games say its worth ends, and the lesson sent it on.
4. **The share of a real loss that the estimate sees is now the largest lever known:** a separate network that judges, taught through all its layers, is read along both directions next.
