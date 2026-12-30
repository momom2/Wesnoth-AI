# Is the lesson true where its rounds agree?

Registered on 2026-12-30 at 19:05, before the match and before the reading by lag.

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

## The reading by lag

Over rounds 41 to 48 (800 games against itself each) every decision's probability by the network moved along the direction, at a KL of about 0.0025. With ρ = p'/p - 1, whose mean is 0 in every state, the sum of ρ times a credit is what that credit says of the direction. So any estimate and
any λ can be read, and the later changes of the estimate by how long after the decision they come. The errors expected for the eight rounds: ± 9 at λ 0.95, ± 18 at 0.99, ± 33 by the result. Read for the estimates as they were, and for those of a head taught by the rounds before.

- *An error of the estimates shows* as a gain at once that later decisions take back.
- *What it can decide:* which credit says of the direction what the match says. A new credit is then tried on its own direction by its own match, since every lesson looks right along what it has not been told by.
