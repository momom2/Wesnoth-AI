# The small network's next line: the same lesson in cheaper rounds (registered 2026-12-30)

**Status: standing after round 11 since 06:52 on December 31. Five rounds by the finished turns gained nothing (-15 ± 9 Elo): a seventh of what the lesson promised was true. The lesson is being worked on before any further round.**

The small network goes on learning from its own games (`board_turn_prereg_20261229.md`, "The same weights in the old view") as long as a day of it brings more than the larger network's start would lose by
waiting. This line does not change what a game is meant to teach. It changes what a round costs:

| | the line before | this one | what it saves |
|---|---|---|---|
| the network | 1,536 hidden neurons in every layer | those that are ever on, about 62% of them (`tools/narrow_network.py`) | the pass 1.16 and the server 1.14 times as fast |
| the learning pass's way back | over every row | over drawn rows (`--rows-under 0.008`, `../training/metrics/drawn_rows_20261230/README.md`) | the pass 1.75 times as fast, for 1.5% more noise |
| games a round | 1,000, 200 of them against past selves | 2,000, 400 of them against past selves | the start-up, the natural step and the last games, once in place of twice |
| the past selves | 65 of the 78 read every decision afresh | all of them read a turn once: those 65 put in the turn form untaught | 45 s of the card for a thousand games, in most rounds |
| games played out after the verdict | one in five | one in ten: as many in a round as before | 5% of the decisions, in the play and in the pass |

- **The past selves in the turn form** choose 0.2 to 0.4 nats a decision away from what they were, which makes them some 25 to 55 Elo weaker. They stand for other ways to play, and four of five games are not against
  them.
- **Games played out.** Read on stored games, where every game ends at the verdict a decision brings 1.55 times the pace squared of whole games, and 1.39 with a fifth played out
  (`../training/metrics/decided_games_20261229/README.md`): a tenth lies between, near 1.47.
- **What stays:** the lesson (λ 0.95 over both sides' estimates, the opponent's edge in games against past selves), games ended at an estimate of 0.9, four products in the natural step, whose metric is told
  by the pass's own groups, past selves drawn from the whole past. *Matches against the reference* come after rounds 16 and 32 and then every 32 rounds (every 16 until now): each takes as long as a round and decides nothing here.

**The step's length.** A step gains a·√KL − c·KL, and the best KL is (a / 2c)². With twice the games the gradient's noise halves, so a² doubles, and with it the best KL and its gain: a game teaches as much as
before. a is told by the line before: what the gradients of its rounds 33 to 48 read of each other's steps, plus 2c·√0.010 (`../training/metrics/step_length_20261230/README.md`), times the 0.8 that games have shown of it. With
c = 137 the KL is 2·(0.8·a / 274)²; if those readings are 0, as they are for steps of the best length, that is **0.0128, and 0.012 is taken.** Two matches at the reference's decode can make it longer, up to twice as long
(`../training/metrics/step_length_20261230/README.md`, "Does noise cost as much at the reference's decode?").

**The win estimate's rate.** The head that reads the estimate learns apart from the natural step, by one step of Adam a round at the loop's `--lr`. The same games in half as many rounds would teach it half as many steps, each from a
gradient with 1/√2 of the noise. At √2 times the rate it learns as much from a game and wanders as much as before: 2.8e-5 in place of 2e-5.

**Start:** the network of `small_fifth` after round 48, narrowed. Folder `small_quick`; code: branch `exp/kinds-quick`, main at 0.77.0 and beside it the recorder of the gradient's parts, which changes nothing in the training;
leg program `line_next.py`.

## What the line before is asked first

It stops after round 48 (its departure 2), 16 rounds after its steps became longer. 1,600 games of round 48's network against round 32's, both sampling, say whether those rounds brought something: *forecast* +17 ± 10. *At 0 or
more* this line starts from round 48's network with steps as above. *Under 0* its steps begin at half that KL, and the cause is looked for.

**What the line before said** (18:27 to 18:50 on December 30): **a KL of 0.0108.**

- Round 48's network against round 32's: -2.6 ± 8.7 Elo. So the steps begin at half the KL that the gradients tell. These read 8.2 of the steps of rounds 33 to 48, so a = 8.2 + 27.4 = 35.6 and the KL is 2·(0.8·35.6 / 274)² = 0.0216, half of it 0.0108.
- By all 48 rounds together a is nearer to 28.5 and the share that games show 0.7. The best KL for 2,000 games is then 0.009 to 0.012 anyway, so the half costs nothing.
- The two matches at the reference's decode do not make the steps longer: a nat of noise costs 94 there and 137 by sampling, and the lesson gains less there in the same measure
  (`../training/metrics/step_length_20261230/README.md`).
- *My forecast for rule 2 with these numbers:* +26 ± 9 in place of +30 ± 11. The bar stays at +9.
- **Four products over 8 games** stay as they are (`../training/metrics/natural_step_20261229/README.md`, "Are four products enough?").
- **The start network's hidden neurons stand in another order,** so that kernels which skip those that are off find less to do
  (`../training/metrics/products_on_20261230/README.md`). It plays as `small_fifth`'s round 48 does: a KL of 1e-9 from the narrowed network over 555 decisions.

## What decides

1. **The first round, before the second one starts:** the pass replays the play within its limits, the share of the rows that go on lies between 0.2 and 0.45, and the step reads a KL within a tenth of what is asked. If not, the
   line stops and the cause is looked for.
2. **After round 16** (32,000 games): 1,600 games against its start, both sampling. The line before gained 28 ± 9 Elo over its first 32,000 games. *My forecast:* +30 ± 11. *At +9 or more* it goes on; under that it stops, and the
   changes that touch the lesson at all are taken back one at a time: the drawn rows, the doubled round, the games played out.
3. **Afterwards, once a day:** 1,600 games against the network of a day before. The line goes on while a day brings 20 Elo or more. Under that the larger network takes the card, with this line's newest network as its teacher
   (`large_network_prereg_20261204.md`, item 26).

## What is read besides

- **The time of a round, by part.** *Forecast:* 1,050 s for 2,000 games, against 912 s for 1,000 before (and 1,100 s with the recorder). Rounds 1 and 2 play 96 games of a set at once, rounds 3 and 4 play 192: fewer and larger
  batches should save the card some 8% of the play. The quicker one stays.
- **The recorder** runs in the rounds that `weights_by_kind_prereg_20261230.md` asks for (its departure 2), if a form is still open after round 48.
- The steps by the other rounds' gradients: 0 ± 2.5 Elo a root nat if their length is right.
- The matches against the reference.

## Departures

**1 (written at 20:40 on December 30, before any step of the line): the win estimate is taught by many steps a round, and the recorder stays off.** The lesson that this line was to go on with is false where its rounds agree: two networks that it held 43 ± 5 Elo apart read +1 ± 9 in 1,600 games
(`../training/metrics/lesson_truth_20261230/README.md`). So the line begins with the mended one:

- *What changes:* the head that reads the win estimate learns at the end of each round's pass, eight times over the decisions of the round's games against itself, on its own later estimates (`--value-sweeps 8 --value-lam 0.95`; one step of Adam at `--lr` before). The policy's lesson stays at λ 0.95 over both sides' estimates.
- *What it is expected to bring:* three quarters of the false promise go and three quarters of what the lesson saw of a known loss stay, with a quarter less noise in the credits. So a round teaches about as much that is true as before, and it no longer leads away.
- *The recorder of the gradient's parts* (`weights_by_kind_prereg_20261230.md`) is off: what it reads is how far rounds agree, and that holds the false part. It also ended the first pass: a very small forward drew no row at all, which the recorder did not expect. The fault was mine and not the card's, so `LAUNCH_WAIT` was
  removed.
- *The code* is main's from the version that has both this teaching and the products that skip neurons that are off, not `exp/kinds-quick`.
- *Round 1's games stay.* They were played before the change, by the start network, whose estimate had been taught the old way; round 1's own lesson is therefore still the old one, and the head learns from its games for round 2.
- *The rules stand,* counted from round 1. Rule 2 compares with the start, so with the line before only by size.

**2 (written at 22:49 on December 30, before round 2 began): from round 2 on a judge weighs the moves.** Both of its registered tests are passed (`../training/metrics/lesson_truth_20261230/README.md`, "A network that judges"): it reads the false direction at -12 ± 4 Elo a root nat (25 either way were
allowed; games say +1 ± 14, today's lesson +60) and still sees 89 ± 7 of a known loss of 196 once it has learned from that loss's own games.

- *What changes:* a network of its own (`tools/critic.py`), which the player never reads, sees the whole board and says before and after every decision of both sides who is winning. A decision is weighed by what changed with it, and each later change counts half as much as the one before it (`--critic … --lam 0.5`; until
  now 0.95 over the players' own estimates). The judge reads a game before it learns from it, and goes on from round to round. It starts from the one that has learned from `small_fifth`'s rounds 33 to 48 and from this line's round 1.
- *What stays:* the step's length for now (a KL of 0.0108), the games, and the head's own teaching, whose estimate still ends decided games.
- *The first test in games, after round 2:* the network that played round 2's games is moved forward and back along that round's step, by a KL of 0.10 each way, and the two play 1,600 games, both sampling. The difference over 0.63 is **a, what a step gains for a root nat,** within ± 14 Elo. The lesson until now had an a of
  some 28 by its own gradients, and games read +1 ± 14 along what its rounds shared. *My forecast for the judge's:* +95 ± 25.
  - *At 50 or more* the rounds from 3 on take steps of half the best KL, 0.5·(a / 274)², and of 0.05 at most (0.017 for an a of 50, 0.033 for 70, 0.05 from 87 on). That brings nine tenths of the best step's gain.
  - *From 20 to 50* the judge stays and so does the KL of 0.0108. It is read again along the sum of rounds 2 to 5.
  - *Under 20* the judge's lesson is no better than the old one: the line stops, and the cause is looked for before another round.
- *The second, after round 9:* 1,600 games against round 1's network, both sampling. *My forecast* is reckoned from a before those games are played. Under half of it the judge's errors have grown along the way, as the old estimate's did, and the line stops until they are mended.
- *Rule 2* (after round 16, against the start) stands with its bar of +9.

**3 (written at 23:37 on December 30, before round 3 began): longer steps, by departure 2's rule, and a finer draw of the rows.**

- *The step:* round 2's lesson gains 106 ± 14 Elo a root nat (Results), so the rule gives 0.5·(106 / 274)² = 0.075, and its cap holds: **a KL of 0.05 a round** (`--natural-kl 0.05`, until now 0.0108). By the reckoning such a step brings 106·√0.05 - 137·0.05 = +17 Elo.
- *The rows drawn in the pass:* `--rows-under 0.0018`, until now 0.008. The threshold is in the units of the loss, and the judge's credits are 4.4 times smaller than the old ones: in round 2 only 15% of the rows went on, where the draw would add some 15% to the lesson's noise. At 0.0018 a third should go
  on again, with some 2% of noise, for about 90 s more a round.
- *An early reading after round 5:* 1,600 games of its network against round 1's, both sampling. If the slope stayed as it is, the four rounds would bring +60 (9.5 + 3 · 17). *My forecast:* +45 ± 20. Under +20 the line stops there and the cause is looked for: most likely the policy would then be climbing the judge's errors.
- *The match after round 9* (departure 2): the reckoning is +128, *my forecast* +85 ± 35. Under +45 the line stops.

**4 (written at 23:52 on December 30, before round 3 began): the judge reads the hexes again within 1 of a change, not within 5.** The rule for it stood in `../training/metrics/lesson_truth_20261230/README.md` ("Fewer rows") before the reading, and it is met: the squared error is 0.0007 higher
where 0.005 were allowed, and it sees +96 ± 5 of the known loss where +92 were asked. A round's judge should take some 130 s less. Nothing else changes: the network and its optimizer go on from round 2 (`turn_form` in its `critic.pt`).

**5 (written at 00:35 on December 31, while round 4 ran; before round 6 begins): from round 6 on the judge also weighs eight moves that were drawn and not played, and both lessons are tried on the same games.** It begins once the code's checks are green and a small trial round went through; else rounds 6 to 9 go on as they were.

- *What changes:* at each decision the play draws eight more moves from the same law and logs them (`--beside 8`); the judge reads where each leads; the pass weighs all nine, each against the mean of them all, by what the judge says right after it and nothing later (`--lam 0`). The judge's boards are made by
  ten processes (`--pass-workers 10`). The threshold of the drawn rows is set by the trial, so that a third of the rows goes on.
- *Why:* the noise falls to a fifth, the reading of the known loss stays (`../training/metrics/lesson_truth_20261230/README.md`, "Moves that were considered and not played"), for some 10% more time a round.
- *The test:* round 6's games go through the pass twice, with the drawn moves (this is the step that the line takes) and, as until now, without them at λ 0.5. The network that played them is moved forward and back along each of the two steps by a KL of 0.10 each way, and each pair plays 1,600 games, both sampling:
  a within ± 14 Elo a root nat for each. *My forecast:* 100 ± 25 for the lesson until now, 165 ± 35 for the new one ("Noise, agreement and truth" there).
- *The rule:* the new lesson stays if its a is the higher of the two. If not, the line goes back to the old one and the cause is looked for before another round.
- *The trial went through* (01:11 to 01:15: 40 games, a match, the judge, the pass and the step, from the branch's code with green checks). At a threshold of 0.0018 it keeps 22% of the rows, and a third should go on at **`--rows-under 0.0007`**.
- *Amended at 01:07 on December 31, before round 6 began, to save the card 25 minutes:* the new lesson's match comes first. At an a of 135 or more it stays, and the old lesson's pass and match are not made: that one read 106 ± 14 after round 2. Under 135 both are made as written above. Round 6's games are kept
  without the drawn moves for it.
- *The step's length after it* follows from the a of the lesson that stays, by departure 2's rule: 0.5·(a / 274)². Its cap rises to 0.10, once the match after round 5 has shown that such steps add up (at +20 or more).
- *The match after round 9* is no longer against round 1's network but against round 5's, so that it reads the new lesson alone. Its forecast is reckoned from a before it is played; under half of the reckoning the line stops.

**6 (written at 02:16 on December 31, before round 6 begins): round 6's games are played, and nothing is learned from them yet.** They are the test bed of the mended judge (`../training/metrics/lesson_truth_20261230/README.md`, "What a turn ended early is worth", test 3): the line's newest network plays them as in the rounds before, with departure 5's
eight more moves drawn at each decision, and the line stops again before its own judge reads them. With which judge, which lesson and which step round 6 goes on, and from which network, is departure 7's, once the tests are read.

**7 (written at 05:15 on December 31, before round 6's judge, pass and step): round 6 learns by the finished turns, as a test in games.** The judge does not count on the moves still to come in a turn, so each choice is now judged on the board that the turn ends on, every drawn move against the one played (`../training/metrics/lesson_truth_20261230/README.md`, "Every choice judged on the finished
turn").

- *Its own tests do not all allow it, by their letter.* Along the known loss and round 2's step it reads +71 and +95 Elo a root nat where 60 and 40 were asked. Along the way of rounds 2 to 5, which loses 78, it says +24 ± 5 (the old lesson +136) where at most 20 was asked, and the results tell a little more of a move than its word. It is tried all the same, for one round, since no reading of a
  judge says whether what it misses outweighs what it sees, and games do.
- *What changes:* the code of `feature/finished-turns` (9257770c, its checks green); `--lam 0 --beside 8 --rows-under 0.0008 --natural-products 10`; the judge goes on from the one that was taught in the mended view over rounds 2 to 5, in the place of round 5's. The network is round 5's, the games are the ones played already, the step a KL of 0.05 as before.
- *The test:* the network that played round 6's games moved forward and back along that round's own step by a KL of 0.10 each way (the way really moved is read), 1,600 games between the two, both sampling, seeds from 824,000: a, the gain a root nat, within ± 14. The old lesson's step read -13 ± 14 there. *My forecast:* 100 ± 60.
- *The rule:* at an a of 45 or more, three errors above nothing, the lesson stays and the line goes on from round 6's network, in rounds of 500 games of which 100 against past selves, each part started while the one before runs; the KL a round by departure 2's rule from a, at most 0.05. Its next match is registered then. Under 45 the lesson is rejected as it stands, the line waits, and
  the judge is worked on.
- **Read (05:46 to 05:55): 1,067 to 533, +121 ± 9 Elo.** The old lesson's step at the same network read -8 ± 9. The lesson stays. *Put right at 06:03:* over the 0.63 asked this would be an a of 189 ± 14, but on the network's own decisions the way was longer: a KL of 0.177 ± 0.007 forward, not 0.10, on the games that the step was learned from, less on new ones (being read). So a lies between 144 and 189, far over the bar either way (`training/metrics/lesson_truth_20261230/README.md`, "A unit put right").

**8 (written at 05:55 on December 31, before round 7 began): the line goes on by the finished turns, in rounds of 500 games.** Rounds 7 to 11: 400 games against itself and 100 against a past self (`--games 500 --past-games 100`), each part started while the one before runs, everything else as in departure 7. The step stays at a KL of 0.05, the cap: departure 2's rule would allow more.

- *Why smaller rounds:* with eight moves drawn beside each one played, most of a lesson's noise is gone, so games are worth less and steps more. Reckoned from a = 189 with 2,000 games, a round of 500 has an a of some 137 and gains 24 Elo in some 11 minutes, one of 2,000 gains 35 in 34. (*Put right at 06:03:* from the least that a may be, 144, and with steps of a KL of some 0.09 on the network's own decisions, 19 Elo and 31.)
- *The match after round 11:* its network against round 6's, 1,600 games, both sampling, seeds from 826,000. If every step were fresh, five of them would bring +120; but steps of successive rounds share a way, which is used up as it is walked. *My forecast:* +70 ± 30. *The rule:* at +35 or more the line goes on to round 16, where rule 2's match and the one against the reference stand. Under +35 it
  stops, and the cause is looked for along its own way first, as after round 5.

## Results

- **The start network reads +219 ± 11 against the reference** (1,247 of 1,600 games, 19:59 on December 30), narrowed and put in the new order; before that it read +224 ± 11.
- **2,000 games took 485 s to play** (round 1, 19:59 to 20:07, 96 games of a set at once).
- **Round 1 keeps rule 1** (its pass 21:18 to 21:29): the replay's KL is 1.9e-5 of the 1e-4 allowed, 33% of the rows went on, the step reads a KL of 0.0106 for the 0.0108 asked, no gradient overflowed.
- **The round took 1,163 s:** 485 s of play, 673 s of pass (566 s for its 635,828 decisions, 65 s for the natural step, 3.5 s to teach the head), 5 s for the step. The forecast was 1,050 s.
- The head's squared error on the games that it learned from went from 0.671 to 0.624.
- **Round 2, the first that a judge weighed** (22:58 to 23:28): 468 s of play, 492 s of the judge (it reads the games' results with a squared error of 0.497, the players' own estimates with 0.598), 655 s of pass, 27 minutes in all. The credits' mean square is 0.0024, a twentieth of round 1's 0.0463.
  - *Its step failed at first:* the pass's file held one number of a kind that the step's strict loader refuses (the credits' mean square, a numpy number). The gradient was whole. The file was written again with a plain number, all its 278 tensors the same to the bit, and the step taken at 23:27. The code is mended on `fix/critic-weights-plain`.
- **The judge's lesson gains in games** (23:28 to 23:36): the network that played round 2's games, moved forward by a KL of 0.10 along that round's step, beat the one moved back 953 to 647, **+67 ± 9 Elo: 106 ± 14 Elo a root nat.** The forecast was +95 ± 25; the old lesson read +1 ± 14 along the sum of 39 rounds.
- **Round 3 keeps rule 1** (23:53 to 00:19): the replay's KL is 3.1e-5 of the 1e-4 allowed, 27% of the rows went on, the step reads a KL of 0.0512 for the 0.05 asked, no gradient overflowed. 484 s of play, 341 s of the judge (492 before departure 4; its squared error 0.506 against the players' 0.597), 693 s of
  pass: 25 minutes.
- **Rounds 2 and 3 agree:** each one's gradient reads +188 and +215 Elo a root nat along the other's step, a quarter of what it reads along its own (`../training/metrics/lesson_truth_20261230/README.md`, "Noise, agreement and truth").
- **Rounds 4 and 5 keep rule 1** (00:19 to 00:45 and to 01:11): the replay's KL is 2.1e-5 and 2.3e-5, 27 and 28% of the rows went on, the steps read a KL of 0.0500 and 0.0504, no gradient overflowed. 478 and 456 s of play, 342 and 352 s of the judge (its squared error 0.510 and 0.525, the players' 0.597 and
  0.614), 732 and 753 s of pass: 26 minutes each. Round 4's natural step took 103 s in place of 52, since a test of mine used the processor at the time.
- **The early reading after round 5 (01:34 to 01:43): +13 ± 9 Elo** for round 5's network over round 1's (830 of 1,600 games). Reckoned were +60, forecast +45 ± 20, asked +20. **By departure 3's rule the line stops here** (`STOP` written at 01:44); round 6 and departure 5 wait.
  - *What the reckoning left out:* it took every round's step for a fresh one. But the steps share a way (their cosines are 0.21 to 0.40), so the four of them went 0.288 nats, where their own lengths add up to 0.161. Along a shared way a gain is used up as it is made, and the cost grows with the square of its length.
    With a cost of 137 Elo a nat, +13 means a slope of 98 Elo a root nat at the way's start, close to the 106 that games read after round 2.
  - *What stays odd:* the lessons do not notice. Along the other rounds' steps each round's gradient still says +277, +305, +255 and +231 Elo a root nat.
- **Rounds 7 to 11 keep rule 1** (05:56 to 06:53): the steps read a KL of 0.0503, 0.0496, 0.0518, 0.0495 and one within a tenth of 0.05 again, 26 to 27% of the rows went on, the replay's KL is at most 3.6e-5, no gradient overflowed. A round of 500 games takes 11.4 minutes (2.4 of play, 2.7 of the judge, 5.8 of the pass with its natural step), each part started while the
  one before runs; the card held 4.5 GB of ours at most.
- **The match after round 11 (06:53 to 07:01): 766 to 834, -15 ± 9 Elo** for round 11's network over round 6's. The forecast was +70 ± 30, the bar +35. **By departure 8's rule the line stops here** (`STOP` stands since 06:52).
- **Along its own way (07:11 to 07:19):** round 6's network moved by the sum of the five steps, which is round 11's, against the same moved back by as much: 903 to 697, **+45 ± 9 Elo.** So the way is right in its sign and gains 23 ± 5, and its length costs 38 ± 10.
  - *What was wrong is the promise.* Along these five steps the other rounds' gradients promise 27, 31, 30, 32 and 27 Elo, 147 in all, and a seventh of it is true (0.15 ± 0.03).
  - *And the way is far longer than the pass measured it.* On the round after's games each step has a KL of 0.072, 0.071, 0.077 and 0.078 where 0.05 was asked and read (400 games each), and the five together 0.94 forward and 0.78 back (400 new games of round 6's network) where the pass's own measure adds up to 0.37: what the steps share is what the measure does not see. So a root nat gained 24 ± 5 Elo, a nat cost 41 ± 10, and the best length of such a way would have been some 0.09 nats, for 4 Elo.
  - *What the way is:* round 11's network attacks less, 0.93 times a turn for 1.21 in the first six turns and 3.24 for 3.75 in the next six, and moves less from the seventh turn on (8.8 for 9.7).
  - Where the promise goes wrong is being read (`../training/metrics/lesson_truth_20261230/README.md`, "What an exchange is worth when the turn goes on by itself").
- **The line is at its end: round 6's network, its best, against its start 812 to 788, +5 ± 9 Elo** (10:25 to 10:33, 1,600 games, both sampling, seeds from 838,000). Round 6's +121 was the repair of what rounds 2 to 5 had spoiled, turns ended too early, and round 7's own step reads -5 ± 9
  (`../training/metrics/lesson_truth_20261230/README.md`, "Where round 6's gain came from"). By the sense of rule 3 the small network's training stops here. Whether a wider network learns what this one cannot is on trial (`../training/metrics/growth_20261229/README.md`, its last section).

### What stopped the gain: three matches (registered at 01:47 on December 31, before the first began)

1,600 games each, both sampling, networks and seeds as named.

1. **The way itself** (seeds from 818,000): round 5's network moved on by a KL of 0.10 along the sum of rounds 2 to 5's steps, against the same moved back. If the way is used up, a cost of 137 Elo a nat leaves -49 Elo a root nat there, which is -31 Elo in this match, and a cost of 240 leaves -105, which is -66.
   *My forecast:* -25 ± 25.
2. **Round 5's own step** (from 820,000): the network that played its games moved forward and back along it by a KL of 0.10 each way, as after round 2 (+67 ± 9). With the shared part used up at 137 a nat, 65 of the 106 Elo a root nat are left: +41. *My forecast:* +40 ± 20.
3. **What a step costs** (from 822,000): the network of match 2 that was moved forward against the one it was moved from. Half of match 2 less this is what 0.10 nats cost: 14 Elo at 137 a nat. *My forecast:* 20 ± 12.

**What follows:**
- *Match 1 at -20 or under:* the way is used up and the lesson still says "on": it repeats what its judge has wrong. Then the judge is what to mend, and a judge is held against this way too before the line goes on.
- *Match 1 at +20 or more:* the way still gains, so the steps' noise costs more than I took, and match 3 says how much. Then the lesson with less noise (departure 5) comes next, with the step's length by the cost found.
- *In between:* both count, and the numbers say how much each.

**Results (01:54 to 02:12):**
1. *The way itself:* 657 to 943, **-63 ± 9 Elo for going on, -100 ± 14 a root nat** (forecast -25 ± 25). With the +13 ± 9 of the four rounds together, a cost of some 220 Elo a nat along it, and its best point some 40% of the way back, about +10 Elo above round 5's network.
2. *Round 5's own step:* 781 to 819, **-8 ± 9 Elo, -13 ± 14 a root nat** (forecast +40 ± 20), where round 2's had +106 ± 14.
3. *What a step costs* is put off: the first two decide.

**So it is the judge** (match 1 is far under -20): its lesson was right at round 2 and is not at round 5, and it says "on" along a way that loses. **What the way is:** round 5's network makes 8 to 9% fewer moves a turn than round 1's (7.6 for 8.3 in the first six turns, 8.8 for 9.6 in the next six), with as many attacks,
and the network moved on by another 0.10 nats 14% fewer than the one moved back. It ends its turns sooner. **And the judge does not see what that costs:** `../training/metrics/lesson_truth_20261230/README.md`, "What a turn ended early is worth". The mend and its tests stand there.
