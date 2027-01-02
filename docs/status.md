# Project status

The project's current state. CLAUDE.md holds only instructions and points
here. Update this file on `main` when a result lands. When a block is
superseded, move it verbatim to `docs/archive/` and index it there.
Earlier status logs: `docs/archive/claude_md_20261109.md` (CLAUDE.md's
"Current status", 2026-10-08 to 2026-10-21) and the files listed in
`docs/archive/README.md`.

Last updated 2026-12-31.

## Now (2026-12-31)

The sections below are the record, oldest first within each. This is
where things stand.

- **The user is away** for days or weeks since 2026-12-28. The session works
  alone on the training's effectiveness and speed and on better algorithms
  for self-play (their words: CLAUDE.md, "Rulings in force"). The order of the
  work, what each piece should bring and the test that tells:
  `docs/work_plan_20261228.md`. What it rests on: five readings of where the
  time goes and what a step of self-play learns
  (`training/metrics/speed_survey_20261228/`), measurements of how
  noisy the lesson is (`training/metrics/lesson_noise_20261228/`) and a summary
  of the literature (`docs/literature_20261228.md`).

- **A network that reads a side's turn once** (2026-12-28; the "turn form";
  `docs/turn_sequence_prereg_20261228.md`; in `main` since 0.66.0, not in the
  run yet). It reads the board at the turn's start and after each decision only
  what changed, with the hexes within 5 of a changed unit, where the present
  form computes the whole board again at every decision.
  - **It passes its test, narrowly:** the small network taught in this form for
    1,000 steps from the whole laws of round 1,040's reads **+174.7 ± 13.9 Elo**
    (586 of 800; the bar was +170), 35 ± 17 under the network it copies on the
    same seeds. A learning step takes 4.5 ms a decision in place of about 15.
  - **For the larger network** a teaching step takes 25 to 37 ms a decision in
    place of 92, and its servers answer 128 to 166 decisions a second in place
    of 53 (`training/metrics/large_turns_20261228/README.md`). The pass over its own
    games took 6.3 ms a decision in a trial round of 2027-01-01, so that a round of 500
    games should take some 45 minutes instead of 100 (departure 26). On the small network,
    Adam at three times the rate copies whole laws faster than at today's 1e-4, and
    faster than Muon at either rate (0.75, 0.87 and at best 0.78 nats after 300 steps,
    `training/metrics/teach_optimizer_20261229/README.md`). Its teacher reads each turn
    beside it since 0.72.0, from the same staged rows, so the newest small network can
    teach it and no file of laws is written before; not tried on the card yet.
  - **Self-play ran end to end in it on the card:** two rounds of 20 games and
    two of 256, in 9 and 11 minutes, and the replay's checks held. Since then the
    server, the learning pass and the start of a set of games are faster
    (0.67.0, `training/metrics/turn_speed_20261228/README.md`), and the
    attention has kernels of its own, which take 29 to 43% less time at the
    larger network's shape (0.68.0). So has the rest of its layers since 0.69.0:
    the learning pass takes 18% less time over the same games, a server's batch
    20 to 26% less (`training/metrics/compiled_trunk_20261228/README.md`).
  - **Its first line of self-play** (2026-12-28, 19:59, 32 rounds;
    `docs/turn_selfplay_prereg_20261228.md`): was it noise or size that held the
    small network at +195? Its matches after rounds 8 to 32 read +194 ± 6
    together with the luck of the dice taken out, and round 32's network wins 395
    of 800 games against the one it started from: no gain. What came of it is the
    next item.

- **What the small network's games try next** (2026-12-29). Each piece was read
  on stored games first; games decide. **What of it proved itself is in `main`
  since 0.73.0** (`scripts/simple_loop_local.py`): the natural step (its metric is told
  by the pass's own groups since 0.74.0, by no earlier round, and its products cost half as much since 0.85.0; where the lesson weighs
  moves beside, by eight groups under credits of a drawn sign since 0.104.0), games that end
  once they are decided, win estimates that know the opponent, and earlier networks
  as past selves from the first round on (`--past-from`). The rest is out: the
  critic in the lesson, the draw of the turns, the board seen from one end; its code
  is at commit fc44b637.
  - **A step that carries less noise.** The old small loop stood level for 400
    rounds, yet its gradients agreed on a direction that Adam's steps hardly
    took. One long natural-gradient step along them plays **+20.9 ± 8.7 Elo**
    against round 1,040's network (848 of 1,600 games), where Adam had gained
    nothing from them (`training/metrics/natural_step_20261229/`). Networks
    moved by nothing but such steps' noise lose 182 ± 52 Elo a nat of it (four
    matches of 800 games; 133 ± 16 at the level of the last line below), which sets how long a step may be. It took Adam's place for eight rounds
    from round 32's network (`docs/natural_step_prereg_20261229.md`), and is now
    corrected by products with the policy's own curvature. Solved so along all that the
    old loop's and the test's gradients told, one step more plays **+30.9 ± 8.7 Elo** against
    the network it was made from (871 of 1,600 games).
  - **The small network's next line, 2026-12-29, 07:53 to 13:21**
    (`docs/small_main_prereg_20261229.md`): 21 rounds of 500 and then 1,000 games,
    that step each round, games that end once they are decided, and since round 11
    the win estimate below. **It gained within the family and not against the
    reference:** +42 ± 8 Elo against its start and as much against round 1,040's
    network, but +198 ± 12 against the reference where its start has +229 ± 13. The old
    loop's direct gains had shown there almost in full. The probable cause: that
    loop played its past selves back to the first network, this one only its own start.
  - **The next line, 2026-12-29, 15:42 to 20:59** (`docs/board_turn_prereg_20261229.md`):
    21 rounds from there with its whole past as opponents, 74 networks, in half of the
    games, and both sides reading the board from the same end. After round 16 it read
    +210 ± 10 against the reference, its start +200 ± 10. **After round 20 it had gained
    nothing against its start** (-1.3 ± 8.7 Elo in 1,600 games), so it stopped by its rule.
    Two flaws of the lesson, both mine, were mended on the way: the pass learned
    from a draw of the turns, which made the memory's part of the gradient count thousands
    of times in rare games, and the win estimates took a past self for an equal.
  - **The mended lesson teaches** (the line `small_fifth`, since that evening; same document,
    "The same weights in the old view"): the same start in the old view, which plays 16 ± 8 Elo
    better so, and the user's fifth of games against the past. **After 32 rounds, 8 h 40, its network
    beats its start by +28 ± 9 Elo** (865 of 1,600; the bar was +9) **and reads +231 ± 11
    against the reference,** by sampling, where the start has +199 ± 10: with the dice's luck
    taken out a gain of 35 ± 13. So the small network goes on, and the larger one's own games will
    begin with this lesson.
  - **Its steps were too short** (`training/metrics/step_length_20261230/README.md`). The rounds' gradients
    still agree with each other's steps, and they would not at the best length. A network
    moved by nothing but the noise of the line's own steps loses 69.5 ± 8.9 Elo at a KL of 0.51, so the
    best KL a round is about 0.012 now. From round 33 on it is 0.010 in place of 0.003,
    worth about a quarter more Elo a round, I reckoned. **It brought nothing: round 48's network against round 32's
    reads -3 ± 9 Elo** in 1,600 games, and +224 ± 11 against the reference, level since round 16. Read over all 48 rounds the
    slope is smaller than I had taken it to be, and both lengths are worth the same.
  - **The lesson was false where its rounds agreed** (2026-12-30, `training/metrics/lesson_truth_20261230/README.md`). Two networks,
    moved forward and back along the sum of the line's own steps, should have been 43 ± 5 Elo apart by the lesson and
    read **+1 ± 9** in 1,600 games. The win estimates promise that gain, and their head hardly learned: one step a round. Taught
    by many steps on its own later estimates (`--value-sweeps`, 0.79.0) it makes a quarter of the false promise. That is
    probably why the line stood still; it is not shown yet. **And of a loss whose size games had told, the lesson sees two fifths:** what a move costs shows
    in the estimates too late. **A judge, a network of its own that only says who is winning and learns from the current games**
    (`tools/critic.py`), sees some two thirds of it right after the move: by that measure a game teaches some twenty times as much. It reads
    the false direction at -12 ± 4 Elo a root nat, where games say +1 ± 14 and the lesson said +60. **And its lesson gains in
    games:** the network moved forward against back along the first round's step that it weighed reads +67 ± 9 Elo, 83 ± 11 a
    root nat. By that the line below takes steps of a KL of 0.05 from round 3 on (its departure 3). **The judge can also weigh
    moves that were drawn and not played** (`--beside`, 0.81.0), which cuts the lesson's noise to a fifth where it was read; since round 6
    of the line below it does so on finished turns.
  - **The next line, `small_quick`, starts from round 48's network** (`docs/small_quick_prereg_20261230.md`), with the
    win estimate taught by many steps a round (its departure 1). Its rounds of 2,000 games should cost some 40% less
    a game, by the three savings below, a tenth of the games played out in place of a fifth, and one start-up for
    twice the games. Its steps had a KL of 0.0108, half of what the last rounds' gradients told, by the rule for a
    match under 0, and of 0.05 from round 3 on. **It stopped after round 5** (2026-12-31, 01:44) by its own rule: the four
    rounds that the judge weighed gained +13 ± 9 Elo where +60 were reckoned and +20 asked. The reckoning took each step
    for a fresh one, but the steps share a way. **Going on along it loses 63 ± 9 Elo:** the network had learned to
    end its turns sooner, and the judge does not see what a turn ended early costs, most likely since it read such a
    board as one whose units are still fresh ("What stopped the gain" there; mended in 0.81.5). **That was a part of it only:** of what the judge
    says of a move against the others drawn, it takes three quarters back before the turn is over, and the results agree
    (`training/metrics/lesson_truth_20261230/README.md`, "The judge takes back most of what it says of a move"). It praises a
    good move for being made now, which would have been made later in the turn. **So every choice is now judged on the finished
    turn** (0.83.0; out again since 0.84.0): for each move that was drawn and not played the turn is taken again with that move
    made first, and the judge reads the boards on which the turns end. **In games this lesson gains far more:** the network
    moved forward against back along round 6's step reads **+121 ± 9 Elo**, where the old lesson's step at the
    same network read -8 ± 9. **But the five rounds after it, of 500 games each, gained nothing: -15 ± 9 Elo** (2026-12-31, 07:01),
    and the line stands again, by its own rule. Their way is right in its sign, +45 ± 9 forward against back, but a seventh of what the
    lesson promised along it is true, and it was far longer than the pass measured. Two faults are read. *The turn that was
    recorded fits the move that was made:* where the network itself plays on after either move, a twentieth of what the exchanged
    turn says of a pair is true. *And the judge's word on the turn's end* is some 50 Elo a root nat too high along that way.
    What a choice is worth, 25 to 30 thousandths of the result, is known now, and an instrument reads it (`coupled.py` there).
    **All in all the line gained nothing: round 6's network against its start reads +5 ± 9 Elo** (2026-12-31, 10:33). The +121 was a
    repair: rounds 2 to 5 had taught the network to end its turns too early, and round 6 took that back ("Where round 6's gain
    came from" there). Three lessons in a row left the small network at one level, some +220 against the reference when both sample.
    Two teachings of the judge and a word completed by what the rest of the turn adds were tried and are not taken (+103 ± 9 in
    the last one's first trial, the same repair, and +14 ± 9 in its second). What the judge cannot tell is which of two units to move.
  - **A network twice as wide gains nothing by the same lesson either** (2026-12-31, 13:10, `training/metrics/growth_20261229/README.md`,
    its last section). Grown from the small one, it plays the same; moved forward against back along the step that it took from the
    same games it reads +1 ± 9 Elo.
  - **So the judge comes first.** A player that chooses among its own nine drawn moves by the judge's word on each beats the same
    network by +32 ± 9 Elo where the words promised +110 (2026-12-31, 12:49, `training/metrics/lesson_truth_20261230/README.md`, "Does
    the judge's word on a single move hold in games?"). Read against what came of 925,000 moves, the judge knows where a unit should
    go and what to recruit, half as well as it says; which unit should walk now it does not know, and more than half of its word says so.
    Left to choose only where a unit goes and what is recruited, it beats the same network by **+51 ± 9 Elo** of +84 (15:26).
    So the loop's lesson is that comparison alone since 0.84.0: the moves drawn beside a walk are the same unit's walks, beside a
    recruit other recruits, and the judge's word right after each weighs them. The line `small_like` is the first to use it.
  - **The judge is the running mean of the network that learns** (0.84.0, `tools/critic.py --average`; 2026-12-31, "The judge's teaching
    rings" there). A step moves what all boards have in common too far and the next ones bring it back, a swing of 6.5 steps, and a
    judge taken after its last step is one moment of it. The mean has no swing. After 32,000 more stored games it tells 4.4
    thousandths of the result of a move for the 3.1 of the first judge, of some 25 that a choice is worth.
  - **Its own lesson knows its errors and it hardly learns them** (2026-12-31, "The judge's own lesson knows its errors" there). Along
    six directions in the small network's weights whose worth matches have told, the returns that teach the judge come near the truth
    where its word promises far too much. A lesson on what sets the moves drawn at a decision apart is out: 2,000 games of it made the
    judge say less and tell no more (17:55), and one whole step of it, solved with its curvature, was lost in its solver's noise (18:21).
  - **SOAP's steps teach the judge more than Adam's** (2026-12-31, 21:38, there): steps that are as long in every direction in which the
    gradients vary. After the same 16,000 games it tells 5.5 thousandths of the result of a move for 5.1 (+0.42 ± 0.12). In `main`
    since 0.86.0 (`wesnoth_ai/soap_after_adam.py`): every new teaching of a judge learns by it.
  - **What it misses on a unit's walks goes with no plain fact of the board** (2026-12-31, 18:47,
    `training/metrics/judge_sight_20261231/README.md`): not with the enemies that can strike the unit, villages, support or distances, over
    463,000 walks. So it gets no new inputs. What teaches it to tell walks apart is more games, recent ones above all: 2.9, 3.6 and 4.1
    thousandths after each 16,000 more.
  - **One step by this lesson and the better judge gains, and the small network gains more by it than one twice as wide** (2026-12-31, 21:19,
    `training/metrics/advice_and_size_20261231/README.md`). From the same 800 games, moved forward against back along its step, the
    small network reads **+61 ± 9 Elo** and the wide one +42 ± 9. Half of what the judge's words promised the small one came true, where
    the afternoon's step, by an earlier judge, had kept a fifth. So the small network is not full, as I had supposed.
  - **What came after each move teaches it too, and another way** (2026-12-31, 22:33, `training/metrics/lesson_truth_20261230/README.md`,
    "What came after each move, as a second lesson"). The like moves teach nothing of fights, of the end of a turn or of which unit acts. A step
    from the judge's later words alone reads **+37 ± 9 Elo**. Both lessons go into one pass since 0.87.0 (`--came-after SHARE` beside
    `--beside`), and should gain 1.27 times what the like moves gain alone.
  - **The next line of its games** learns by these: `docs/small_like_prereg_20261231.md` (folder `small_like`, registered 2026-12-31, 21:22,
    begun at 22:45 from +233 ± 11). Its first eight rounds, 91 minutes, gained **+41 ± 9 Elo** over its start in 1,600 games, the
    first line of the small network to gain in games since December 30. A wider network can be grown from it whenever it stops.
  - **The lesson does not see when enough is enough** (2027-01-01, the same document). Twice the way of those eight rounds loses
    168 ± 10 Elo, and at the eighth round's network a further stretch of it is worth -40 ± 12, where the lesson promises +107. A line
    that follows it alone goes past the best point of each way and gives back what it gains.
    `tools/pg_game_pass.py --settled WAY.pt ...` (0.89.0, the loop takes it too) leaves such a way out of each natural step once
    games have told how far to go along it.
    What comes after the moves tells it: the returns along the way stop growing at the third round, where the word right after each move goes on promising. The line goes on in larger rounds, each of whose steps a match measures (`docs/small_judged_prereg_20270101.md`): the first, of 2,400 games, gained +15.6 ± 12.3. That one step used up a quarter of what the judge tells, and the round's own games did not teach it more than stored ones do. The judge has since learned from 199,200 stored games and tells 2.2 times as much (squared): following it from move to move would be worth some 65 Elo. **The second round, the first with that judge, gained +50.7 ± 12.4 in one step**, the largest gain of a step so far. From the third on the rounds are of 500 games, without a match after each.
    Against the reference the line's network reads +235.9 ± 10.8 where its start reads +233.3 ± 10.7: the gain in direct play does not show there (+3 ± 12), and two other players are asked before the next line begins (January 1).
  - **The line `small_judged` reads +347 ± 13 against the reference after sixteen rounds** (1,409 of 1,600 games, 2027-01-02, 06:40;
    `docs/small_judged_prereg_20270101.md`): the highest level of the record. Its start reads +236 ± 11. Nothing is adopted: the reference is
    the user's to change.
    - In direct matches it gained 86 ± 9 in rounds 1 to 4 (two of 2,400 games, the second with the judge taught on all stored games, and two of
      500) and 26 ± 9 in rounds 5 to 8. Three quarters of that show against the reference.
    - **Rounds 9 to 12 gained 16 ± 9** (2027-01-02, 03:17), where +50 ± 16 were expected. Probably one judge's word on the drawn moves is used
      up after some rounds.
    - **Rounds 13 to 16 gained 5 ± 9** (2027-01-02, 07:04), where +27 ± 15 were expected, though the judge had gone over its stored games again and the returns
      were credited part by part. That credit goes out.
    - **Rounds 17 to 20 gained 45 ± 9** (2027-01-02, 11:07) by what came after each move alone, as rounds 5 to 8 learned, in 17 to 21 minutes
      each. So that lesson brought 71 ± 13 in eight rounds, and the ones with drawn moves 21 ± 13 in the eight between. The line stands 178 ± 19 above
      its start in direct matches and goes on. Why the drawn moves brought so little is under test: their steps look badly solved
      (`training/metrics/lesson_truth_20261230/README.md`, "Is the mixed step solved?").
    - **Rounds 21 to 24 learn from both lessons again, solved better** (since 2027-01-02, 12:52; departure 14). The mixed step of rounds 9 to 16 was
      badly solved: its metric was told by groups of a lesson that weighs only some parts of a decision. Told by credits of a drawn sign, and with ten
      products in place of five, the same gradients read 34 Elo a root nat where they read 10; the returns alone read 28. Four such steps against
      four by the returns alone: +8 ± 9 in 1,600 games (`training/metrics/lesson_truth_20261230/README.md`, "Is the mixed step solved?").
    - **The larger network waits** until four rounds of this line bring less than +15: then the line's newest network teaches it
      (`docs/small_judged_prereg_20270101.md`, departure 13).
    - Rounds 5 to 8 learned from what came after each move alone, 1,000 games and some 17 minutes each. From round 9 on the moves drawn beside
      the one played teach too. Twice as much a round was reckoned for the two lessons together, and did not come.
  - **A board has two ends, and each reading of it knows something of its own** (2027-01-01). 16 of the 21 boards lie on themselves when
    turned or mirrored. The small network plays the same board quite differently from its other end (1.98 nats a decision between its two laws).
    - One view for both ends teaches it no more than the two do: +42 ± 9 Elo by a step that gains +61 ± 9 in the old view, so its view
      stays (`docs/board_turn_prereg_20261229.md`).
    - The judge that reads each board from both ends and takes the mean tells 15% more of a walk and 10% more of a recruit
      (`training/metrics/lesson_truth_20261230/README.md`, "A board read from both ends"). In the program since 0.90.0 (`tools/critic.py
      --both-ends`, the loop's `--critic-both-ends`); the line `small_judged` takes it from its start.
    - The player that reads each decision from both ends and plays what the two readings agree on gains +36.1 ± 7.1 Elo on boards that have
      another end, +27.5 ± 5.4 over all boards (two sets, 2,861 games). So the larger network will learn from the small one voting this way
      (`tools/pg_teach.py --teachers-both-ends`, 0.98.0); the small network itself does not take it up, since teaching it the vote loses
      about as much as the vote gains.
  - **More games still make the judge see more** (2027-01-01, `training/metrics/lesson_truth_20261230/README.md`, "A unit read again only when
    something near it changed"). 21,000 recent games added a fifth to what it tells of a move. Read in a cheaper way it sees less: with
    a unit read again only when something near it changed, a set takes a quarter less time and it tells 11% less, so that form is out.
    The map read near units alone costs it nothing (-0.06 ± 0.10 thousandths of a walk's worth, +0.06 ± 0.13 of a recruit's) and
    takes a fifth less time: taken (0.91.0, `--hexes-near 1`). Its forwards are filled with turns whatever games they are of,
    which takes another 6% off its learning (0.92.0, `training/metrics/turn_speed_20261228/README.md`). A side's recruits are
    read once and a turn's end has no row: 10% less again, and 14% less in reading (0.93.0). A second lesson on what becomes of
    units and villages teaches it no more (-0.07 ± 0.13). Of a
    game it now learns from a third of its readings, drawn at random: four fifths of what all of them teach, in less than half
    the time (`--readings`, 0.94.0). A second sweep over the same games, read from their boards' other ends, makes it tell a tenth
    more of a move (+0.49 ± 0.11): taken (`--both-ends --sweeps 2`, 0.94.0).
  - **What decides between judges is held against what came of the games** (2027-01-01, 12:05, the same document, "The number that
    decides is held against what really came"). Held against the judges' own later words, a habit that they share counts as
    sight. By the truer number steps three times as long are among the best, and are tried again.
  - **The judge's lesson can leave out the luck of the fights** (2027-01-01, 12:46, 0.95.0, there). The simulator throws each fight's
    dice some times more, the judge reads the boards they lead to, and its lesson leaves out how far the board that came lies off
    their mean (`tools/critic.py --throws N`, the loop's `--critic-throws N`). It tells 8% more of a move (+0.32 ± 0.11 thousandths)
    for 1.63 times the time. So the line's own rounds take it, where a game costs much more than its lesson, and the long teaching
    on stored games does not.
  - **The judge's optimizer no longer holds the card up** (2027-01-01, 0.96.0, `training/metrics/turn_speed_20261228/README.md`). It
    looks for the axes of its matrices four at a time: 0.20 s in place of 1.47 s, every 16 steps. And its last layer computes only the
    rows that its word comes from (0.99.0): 4% less time in learning and 7% less in reading, with the same bits.
  - **Each sweep of the judge over a game reads other moments of it** (2027-01-01, 0.97.0, `tools/critic.py --sweeps N --readings SHARE`).
    Until then a third sweep would have read the very moments of the first. `--sweeps-before N` goes on with an earlier run's. The judge now
    learns from 199,200 stored games, a third of each (`training/metrics/lesson_truth_20261230/README.md`, "A word that takes in the units").
  - **A further sweep leaves out the turns that began decided** (2027-01-01, 18:10, 0.100.0, there, "Turns that begin decided").
    `tools/critic.py --sure 0.5` learns nothing from a side's turn before which the judge was surer than that of who wins, by what an
    earlier sweep said. It brings two thirds of what a whole second sweep does in half of the time (-0.28 ± 0.14 thousandths of the
    5.07 told). On decided boards its words grow less sure by 0.05, so it is for one sweep and not for several in a row. The loop has
    it too (`--critic-sure`); no line uses it yet.
  - **A light player may make the judge's games** (registered on 2027-01-01 at 18:29, `docs/light_player_prereg_20270101.md`). Once the
    stored games are used up, the play of a new game costs the card four times as much as the judge's learning from it. A network
    128 wide with four layers answers 2.5 to 3.6 times as many decisions a second, but it learned too slowly; since 18:59 the
    light player is three of the small network's own layers (1.9 times). Whether its games teach the judge as well is what the test reads.
  - **The network may learn in many small steps** (registered on 2027-01-01 at 21:18, `docs/many_steps_prereg_20270101.md`). Followed
    from move to move the judge's advice is worth three times what a round's one natural step brings into the network. Tested on the line's second
    round: Adam's small steps up the gain that the judge promises, less what the change costs, against the natural step from the same games.
    *Read since 22:22:* by the judge's words the small steps are better for their length (G 3.4 times the natural step's), by what came after the
    moves worse (a quarter to a third). Their walks follow the part of the advice that is least true.
    **The match (2027-01-02, 11:19): -31 ± 9 Elo, so the small steps stay out.** What came after the moves had told both steps' matches; the
    judge that made them had not.
  - **A judge may see only what its side sees** (registered on 2027-01-01 at 19:52, `docs/own_view_judge_prereg_20270101.md`, branch
    `feature/judge-own-view`). Today's sees the whole board, and what it says of a move holds what the player could not know: noise in
    the lesson. One with its side's own view might teach better, and a player could ask it before it moves. The test reads both. Whether
    such a player is ever used in play is the user's to decide.
  - **Two ideas for quicker learning failed their trials** (2027-01-01). A judge whose lesson trusts quiet positions more tells no more
    (-0.02 ± 0.13 thousandths, there, "A lesson that trusts quiet readings more"): what it learns in them does not help it in the melees,
    where half of its worth lies. And SOAP copies a teacher more slowly than Adam (0.795 nats a decision left for 0.755,
    `training/metrics/teach_optimizer_20261229/README.md`), so the larger network's teaching keeps Adam.
  - **Two fifths of its hidden neurons do nothing** (2026-12-30, `training/metrics/narrow_ff_20261230/README.md`).
    `tools/narrow_network.py` leaves them out (0.76.0): the network plays the same (a KL of 0.0001 a decision),
    learns 1.16 times and answers 1.14 times as fast. The next line of its games starts from such a network.
  - **A pass learns through a part of the rows** (0.77.0, `training/metrics/drawn_rows_20261230/README.md`). Most rows of a
    layer carry next to nothing of the gradient, so on the way back each layer goes over rows drawn by the length of theirs,
    each weighted by one over its chance: the gradient is right on average. At the length chosen 27% of the rows are kept, a pass
    takes 1.75 times as many decisions a second, 1.96 times with the narrower network, and the draw adds 1.5% to the
    gradient's noise. The next line takes it up too. The larger network's copying can do the same (0.101.0,
    `tools/pg_teach.py --rows-under 0.02`): 15.8 ms a decision for 22.5, for 1% more noise.
  - **Two of the layers' products skip the hidden neurons that are off** (0.78.0, `training/metrics/products_on_20261230/README.md`). In a row 2 to 6%
    of them are on; a wave of six rows reads only those that one of its rows needs. Alone the two take 0.46 and 0.54 of their time, with the
    same results to the bit; the server answers 8 to 9% more decisions a second, the pass learns from 4 to 10% more.
  - **Each part of a round starts while the one before it runs** (0.82.0, `training/metrics/turn_speed_20261228/README.md`): 8 to 10 s
    between two parts in place of 11 to 27. Rounds of 500 games took 11.4 minutes by it, and the card held 4.5 GB of ours at most.
  - **A small round leaves out what teaches nothing** (0.103.0, 2027-01-02). A training game ends after 2,000 commands, whatever its
    estimates say (the loop's `--stop-after 2000`; `training/metrics/decided_games_20261229/README.md`, "Games without an end"): 9 of a
    round's 500 games had gone on to the simulator's limit and held up its play. And the ways that matches have settled leave a natural
    step by products from a quarter of its game-sides, some 40 s less of a round's 700 by reckoning. The line `small_judged` takes both
    from its fifth round on. A game opens for the judge in three quarters of the time (0.103.1): the hexes near a changed unit are
    marked on a grid, and a walk's way is asked of the Rust core for that one unit.
  - **Four waits less inside a round** (0.88.0, 2027-01-01, the same README, "Where a round still waits"). The natural step uses the
    games that the pass has at hand (some 20 s a round); games come between the processes in few pieces (8 to 10 s); the sums of a
    table's rows no longer wait for the card (a tenth of each product); a tool started early leaves the processor to the part that
    begins (some 6 s). Together a twentieth to a fifteenth of a round.
  - **Past selves play in the turn form there** (`training/metrics/turn_speed_20261228/README.md`, "What bounds a round"). 65 of the 78
    in the pool are the simple loop's, which read every decision afresh and cost the card 45 s a round.
  - **No new part for the network yet** (`docs/new_parts_prereg_20261229.md`). What a table
    of distances in its attention would teach, or marks of the hexes that each side can
    reach, was read from the gradients of 4,500 games: nothing beyond chance. The marks
    looked strong after three of the five rounds and were gone after five. One part, by
    what a unit can do to a hex or another unit, was read again over 8,000 games of the next line and
    did not pass either (19 ± 11 thousand Elo² a nat, 1.7 errors where 2.5 were asked for).
    Whether hexes, units and the rest, or the six factions, should have weights of
    their own was still open after rounds 33 to 48; the next line's first eight rounds go on with it. A
    vector for each hex of each map, or for each unit type inside the layers, is out (`docs/weights_by_kind_prereg_20261230.md`).
  - **Games that end once they are decided.** A third of every self-play game is
    played after both players' estimates agree at 0.9 who wins, and they are
    wrong in 2.3 ± 0.2% of those games. Leaving it out keeps 96 ± 3% of the
    lesson; a fifth of the games is played to the end, to keep the estimates
    honest (`training/metrics/decided_games_20261229/`).
  - **A win estimate that only the training uses,** taught on stored games with
    the whole board in view: it explains 50% of the results where the players'
    own estimates explain 43% and the truth 60%. Averaged with theirs it gives a
    less noisy lesson for the same bias (`training/metrics/critic_20261228/`). **Out of
    the lesson since 2026-12-29:** what its rounds agreed on lost 16.5 ± 7.9 Elo in
    1,600 games. It overrates a move at once and takes that back later, and the
    policy goes where it is wrong.
  - **Dropped:** taking the later moves' luck out of a move's credit
    (`training/metrics/foresight_20261228/`).
  - **Then** the larger network's teaching in this form and its own games: one
    stretch of 2,000 steps beside the newest small network, which votes from both ends
    of a board, then rounds of 500 games with the small line's judge and lesson
    (departures 26 and 27, in `main` since 0.102.0; the run's pin moves to them
    once the small network's line gives up the card).

- **What trains:** the larger network (1024 wide, 12 layers, 160 million
  parameters), taught on the stored games of the small loop's rounds 609
  to 1027, in legs of 1,000 steps with a match after each as a reading
  (`docs/large_network_prereg_20261204.md`; "Open" below holds its log).
  **It stands at step 10,812 since 2026-12-29, 13:39,** while the small network's
  lines have the card, and starts again by itself when they end. Departures 26 and 27 then
  take its place: whole laws in the turn form for 2,000 steps, and its own games
  after that. Without it, it would end after the match at step 15,000 (departure 25:
  on 2026-12-28 the user asked for a plan to switch earlier, and when).
  - It had taken 10,000 steps on 2026-12-27 at 12:06 (10,390,760
    decisions, at chunk 341 of the stored games' 838). Against the
    reference, sampling, its last weights read -750.7 ± 54.0 Elo after
    1,000 steps, -258.6 ± 15.8 after 2,000, -97.9 ± 12.8 after 3,000,
    -31.3 ± 12.3 after 4,000, -4.3 ± 12.3 after 5,000, +32.2 ± 12.3
    after 6,000 and +48.0 ± 12.4 after 7,000. From step 8,000 on the
    average of its weights plays in their place (next item):
    +107.4 ± 12.9 after 8,000, +113.1 ± 12.9 after 9,000 and **+111.2 ±
    12.9 after 10,000** (524 of 800 decisive games). The small network's
    matches of the same form average +195.6.
  - **The average of its weights plays better** (2026-12-23, 03:14;
    `training/metrics/ema_match_20261221/prereg.md`): at step 7,000 the
    0.998 average reads **+102.6 ± 12.8 Elo** (515 of 800), 54.6 ± 17.8
    above the last weights, over the registered line of 35.7. Nothing
    that is trained changes. Self-play is to start from the average
    unless the user says otherwise. The average plays the legs'
    matches from step 8,000 on (item 17, change 2). They read +107, +113
    and +111 where about +108, +116 and +122 were forecast.
  - **Copying goes on, each leg bringing a little less** (2026-12-27, 21:00;
    `training/metrics/value_probe_20261222/README.md`, last section). The
    run's own 15 held-out game-sides had said that it was slowing. On 56 of
    them the average's KL from the players fell by 0.0165 ± 0.0029 nats over
    the last leg, after 0.0205 and 0.0287. The forecast is about +119 for step
    11,000 (one standard deviation about 14), as registered; for step 15,000
    these games give +134 to +142, and +138 to +161 for the end of the stored
    games. By these forecasts copying alone does not reach the small
    network's +195.6.
  - **How far the student is from its teachers** (2026-12-19,
    `training/metrics/players_kl_20261219/`): on the probe's held-out
    games, the stored small networks of rounds 736 to 1040 read a KL
    from the players of 0.090 ± 0.021, and the student 0.829 at step
    4,000, with a law about twice as spread (entropy 1.55 against
    0.75). The players' disagreement does not explain the student's
    KL: the gap is the teaching's or the student's. What holds it back,
    an analysis of the run's logs and code (no bug; underfit, its steps
    mostly noise; the levers ranked):
    `training/metrics/gap_levers_20261219/levers.md`. Its reading D1
    (2026-12-20) bears that out: over each 1,000 steps from 2,000 to
    5,000 the weights moved about 22 on its scale, under the 30 to 32
    that pure jitter reads, so they mostly jitter. The calibration
    reading (2026-12-21, `training/metrics/calibration_20261219/`):
    the gap is ranking, not calibration (no temperature lowers the
    student's KL), its greedy decode picks the players' action 0.14
    less often than round 1040's network, and 83% of the gap lies in
    moves, a little more in which hex than which unit (D3: not heavy
    on the hex as registered).
    D2 and D4, read at the step-6,000 stop as registered
    (2026-12-21, 18:49, from copies made after the runner ended;
    `training/metrics/d2d4_20261221/prereg.md`, "Result"), with no bar
    failed:
    - **D2:** the weights sit 5.01 on D1's scale from their 0.99
      average. That is shorter than every case the registration lists
      (pure noise 6.7, mildly cancelling gradients 6.2 to 6.5), so they
      come back toward their average within about 100 steps, by
      curvature or cancellation.
    - **D4:** Adam's ε is not a cap. 6.31% of the coordinates have
      almost stopped moving (5.89% after removing those a moving one
      would show by chance). They carry 12% of the gap between the
      update's size and pure noise's, a minor part. The rest is in the
      coordinates that move.
    - Neither had a registered rule for levers.md's order, and neither
      points against it (the improving session's reading): an average
      of the weights first, then a lowered learning rate.
  - **Two averages of its weights are read beside it** since step 5,201
    (departure 15; decays 0.99 and 0.998, `tools/pg_ema.py`). On the
    held-out games both are closer to the players than the last weights.
    - For the 0.99 average the registered rule says so (step 8,400,
      2026-12-24): its KL is lower by 0.124 ± 0.004, with the last
      weights' jitter allowed for. The match the rule asks for was played
      at step 7,000, so nothing follows. The 0.998 average, which plays the
      legs' matches, stands at 0.135 ± 0.005 after 12 of 16 readings.
    - They cost 1.4 to 1.5% of the steps' time (limit 2.5%).
    - Since step 9,000 they are read every 500 steps, not every 200: a
      guard on the tool's memory fired at step 8,000, probably not by their
      doing (item 15, changes 11 and 12).
  - **Its steps do not wait for the card** since step 5,601 (departure 16;
    CLAUDE.md, "The desktop's GPU", has the rules). A decision takes 4 to 6%
    less time than with a wait at each copy, and no fault of it has been
    shown.
    - **A step computed twice gave two results** (2026-12-24, step 8,241):
      the losses are 1 to 5 parts in 100,000 apart, and a kill criterion of
      this mode fired on it as worded. The probable cause is not the mode:
      the card added one row's gradient in no fixed order, in every mode
      (`training/metrics/last_bit_20261224/README.md`). That there was no
      fault is not shown.
    - **The mode stays,** though the criterion asks for the old way back at
      the next stop (item 16, change 6, 2026-12-25). The fix is in the run
      since step 9,001. From there on a step computed twice must come out the
      same to the bit. One difference, and the run waits at each launch.
    - **16 steps computed with the wait at each launch came out the same to
      the bit** (2026-12-26, steps 9,058 to 9,073).
    - **One step computed twice did not, and the cause is probably PyTorch's**
      (2026-12-27, step 9,551; item 16, change 7). When another program uses
      the card, one of its kernels now and then drops a piece of a gradient.
      That is shown on the card, 41 calls in 25,250
      (`training/metrics/embedding_race_20261227/README.md`). The step's
      gradient moved by 1 part in 100 billion, so nothing is lost in what the
      network learned.
    - **The mend** (`wesnoth_ai/tables.py`, 0.63.1) is in the run since step 10,023
      (departure 23), and the faster mode with it. On the card none of 64,000
      calls beside another program lost a piece, where PyTorch's form lost one
      in 40 of 21,000. From step 10,007 until then the run waited at each
      launch. The mend costs no time that shows: 87.3 ± 2.1 ms a decision
      over the first 100 steps, against 87.5 ± 0.5 before.
    - **A pass of self-play came out the same to the bit** in the mode and
      twice with the waits, on two games (2026-12-25, the trial's takes).
  - **It shares the card with the user's programs.** A process that starts
    with less than 3,400 MB held by them keeps its layers together until they
    hold 3,700. Any other recomputes them, which cost 20 to 25% a decision
    over steps 8,416 to 8,879. Since step 9,001 only the largest time steps
    would be, which should cost half a percent (not read in the run yet: the
    card has had room; self-play's pass gave the same gradient that way). The
    run waits from 4,200 MB on, not 5,100 (item 19).
  - **Its earlier moves and stops** (2026-12-16 to 2026-12-21) are in
    `docs/archive/status_run_moves_20261221.md`.
- **The small loop** is stopped at round 1040, on the user's word. Its
  last two matches average +204.8 Elo against the reference, which is the
  level of the series before them (+195.6; the difference is within
  ± 10.6).
  - **At the reference's own decode its last network reads +231.1 ±
    15.1 Elo** (2026-12-16, a PURE match of 800 decisive games;
    `docs/loop_pure_match_prereg_20261120.md`, "A second match"). It is
    the highest such reading in the record: the start network read
    +114.7 ± 6.5 and round 208's +152.2 ± 13.5, both before the rules'
    change of round 609. The loop improved the network's choices, and
    not only how sharply it samples.
  - **The reference does not hide a gain of the loop's, on the one pair
    played** (2026-12-16): round 1024's network reads +30.4 ± 12.3 Elo
    over round 736's when the two play each other, and their matches
    against the reference differ by +32 ± 20. At 2.5 standard errors
    the match is no reading by its rule: a slow gain, about 10 Elo a
    hundred rounds, is neither shown nor excluded
    (`docs/loop_head_to_head_prereg_20261216.md`).
- **The reference player** is unchanged: `own2`
  (`configs/reference_player.json`). Nothing has been adopted since.
- **An update of the display driver ends every job on the card**
  (2026-12-17, 12:24): each loses its context, with no display reset.
  Windows' device-configuration log shows it (the driver configured and
  started again), which a fault of the card does not leave. The legs'
  runner reads that log at a failed part and runs the part again
  (0.52.7). Since 0.53.3 the simple loop's runner and a match do too
  (`scripts/local_machine.py`, `DriverRideout`).
- **The card's fault of October is explained and mended** (0.47.15;
  `training/metrics/wait_cause_20261216/README.md`). A copy between the host
  and the card that nothing waits for could land before work queued ahead of
  it. The passes' copies now wait in code (`wesnoth_ai/host_copy.py`), and the
  run has had no fault since. How it was shown, and the checks of 2026-12-16
  on steps computed twice: `docs/archive/status_run_moves_20261221.md`.
- **A restart the machine needs is the session's to make** (the user,
  2026-12-16), with a wake-up left for after it:
  `scripts/restart_desktop.ps1`, `docs/new_machine.md` step 9.
- **Waiting for the user:** whether round 1040's network becomes the
  reference; the files, checkpoints and history that earlier rulings
  keep, and the design questions listed under "Open".

## How it got here

A short account. Every match, check and ruling of it is in
`docs/archive/status_one_paragraph_20261216.md` (this section's text until
2026-12-16, kept verbatim) and in the document each line names.

- **The policy-iteration rounds** (2026-10-29 to 2026-11-10; "Self-play"
  below). They took `own2` through 18 adopted rounds: at `own2`'s own
  decode, round 18 beats it by +105.7 ± 3.2 Elo. The line stopped in
  round 23 (departure 48), and nothing was adopted as the reference.
- **A full-network step 8 times larger gains** (2026-11-11; "A larger
  full-network step" under Measured). Added to the heads' step it reads
  +88.2 ± 6.3 Elo over `own2` at T=1, against the heads' +34.6 ± 6.2.
  The rounds' sizing of a step was what kept the trunk from training.
- **The simple loop** (2026-11-17, `docs/simple_loop_prereg_20261117.md`).
  The user ruled on ten of the rounds' mechanisms one by one and said
  "Launch training." A round is 128 games and one Adam step on the whole
  network, from round 22's network at a learning rate of 1e-5. A match
  every 16 rounds reads it against `own2`, the candidate sampling.
  - **Its registered verdict is "the loop trains"** (2026-11-19): the
    matches at rounds 128 to 160 average +120.7 ± 7.5 Elo, against
    +39.2 ± 12.4 at the start.
  - **Against Wesnoth's default AI** (2026-11-19,
    `docs/rca_games_prereg_20261119.md`): round 128's network won 91 of
    94 finished games.
  - **At the reference's own decode** (2026-11-20,
    `docs/loop_pure_match_prereg_20261120.md`): round 208's network reads
    +152.2 ± 13.5 Elo over `own2` in a PURE match. Against the start
    network's +114.7 that is 2.5 standard errors where 3 were
    registered: no change is read, and nothing is adopted.
    - **Round 1040's network reads +231.1 ± 15.1** (2026-12-16, the same
      document, "A second match"): +116.4 ± 16.4 over the start network
      and +78.9 ± 20.2 over round 208's, both above the registered 3
      standard errors. Those two matches were played before the rules'
      change of round 609. Allowing for it by the one reading there is
      (+22.0 ± 19.5), the gain over the start network stands at 3.7
      standard errors and the gain since round 208 reads 2.0. Sampling
      costs this network 21.5 ± 21.0 Elo, against 75.5 ± 14.0 for the
      start network. Nothing is adopted.
- **The value estimate was measured** (2026-11-20 to 2026-11-23,
  `docs/value_reliability_prereg_20261120.md`). It accounts for 45% of
  the result's spread, and it is optimistic in a game's middle and
  overconfident in its first third. The user keeps one learning rate for
  the whole network and declined a one-off refit of the head.
- **λ = 0.99 since round 465** (2026-11-23,
  `docs/lambda_prereg_20261123.md`). The five matches after the switch
  average +167.6 ± 6.1 against +152.5 ± 3.5 before it, 2.1 standard
  errors. No run at λ = 1 played beside it, so the 15 Elo are not shown
  to come from λ.
- **More of a unit is shown, and no attack from a distance, since round
  545** (2026-11-25, `docs/input_facts_prereg_20261125.md`, `main`
  0.36.0): 232 more numbers of each unit. The reading closed at round
  608 with no change read.
- **The blind-spot audit, and four fixes since round 609** (2026-11-25,
  `docs/blindspot_audit_20261125.md`,
  `docs/audit_fixes_prereg_20261125.md`): the weapon's score reads its
  target, the advancement is the side's choice, a move stops when an
  enemy comes into view, and the factions are Random.
  - **The verdict at round 736: the loop does not lose strength.**
  - **No gain is established since.** To round 992 the twenty-four
    matches average +195.6 ± 2.9 and are flat.
- **The user watched a game of round 1024's network** (2026-12-04) and
  listed six weaknesses. Their rulings led to the larger network ("Open"
  below, "What the user ruled on the six weaknesses").
- **Thirteen rounds on the widened inputs** (1028 to 1040, 2026-12-08):
  their two matches average +204.8 Elo, so the level stands. The loop is
  stopped at round 1040.

## The reference player

`own2` at `raw:t0+eo-1.5` with 64 memory slots, adopted 2026-10-21. It is
pinned in `configs/reference_player.json` (HF
`tier-b/memory_own_round2_20261011/own.pt`, local
`training/checkpoints/own2.pt`). `tools/reference_player.py --flags b`
turns it into run_elo_batch flags. Its lineage: each step is a match of 800
decisive games (6,400 for `own2`) under the observation of its day. Elo
does not chain across observation epochs.

| reference | adopted | over its predecessor |
|---|---|---|
| `own2` | 2026-10-21 | +22.7 ± 4.4 over `own1`: a second round of training on its own games; the memory no longer costs strength |
| `own1` | 2026-10-11 | +88.6 ± 12.7 over `parity3`: trained on its own games, the memory's cost in play cut from 105 to about 22 Elo |
| `parity3` | 2026-10-04 | +82 ± 13 over `parity2` (imitation under the anneal rule) |
| `parity2` | 2026-10-02 | +191 ± 14 over `obs8`: the network observes what a player sees, with a 64-slot memory |
| `obs8` | 2026-09-25 | +73 ± 13 over `terrain` |
| `terrain` | 2026-09-20 | +263 ± 16 over `relset` |
| `relset` | 2026-09-11 | +56 ± 12 over seed2 |
| seed2 | 2026-09-11 | +33 ± 12 over the original imitation seed |

Every reference up to `own2` came from imitation of the human corpus,
followed by fine-tuning on its own recorded games.

## Self-play: the policy-iteration rounds

- **Design:** `docs/training_design_20261019/current_design.md`. The
  pre-registration and its 50 departures are in
  `docs/stage_c_rounds_local_prereg_20261030.md` (main's copy holds 1-41;
  42-50 are on `feature/local-gpu-stage1`). The autonomous window's
  card, plan, reviews and log are in `docs/archive/autonomy_20261029.md`.
- **A round:**
  1. π_k plays itself at T=1: 5,000 games to train on, plus 2,500 held out
     (more in rounds 2-6).
  2. One gradient pass computes the outcome-labelled policy gradient over
     the **policy heads only**; the trunk and the memory do not move.
  3. One step is taken on a KL ladder. It is read on the held-out games
     (half A chooses the step, half B confirms it) and adopted unless half
     B reads it below −2 SE. When the importance weights fail their ESS check,
     a 10,000-game cross-play match decides instead.
  4. Every third round, a claim match plays the round's policy at T=1
     against `own2` at its decode.
- **A lean round** (from round 19, departures 43-47; `--rounds-lean` on
  `feature/lean-rounds`):
  - 5,000 games plus 1,250 held out;
  - the same pass, its floor check on 25 game-sides from round 21
    (departure 46: the check took 16-21% of each pass);
  - a step that is the KL search alone, along the average of the round's
    direction and the 8 before it, to the radius (twice the radius from
    round 25, departure 47). It is adopted unread.
  - Every 6th round, a 3,200-game claim and a 3,200-game argmax match on
    the finals' seeds. The line pauses unless the claim gains 2 combined SE
    over the last claim and the argmax match 1 SE over the last argmax
    reading.
  - About 4.9 h a round (round 19: 4.88 h), about 4.5 h with the smaller
    floor.
- **Code:** `scripts/rounds_local.py` and `scripts/chain_local.py`, over
  `tools/pg_corrections.py`, `tools/pg_pass.py`, `tools/pg_round.py` and
  `tools/pg_eval.py`. The library is `wesnoth_ai/pg_*.py`.
- **Wall time on the desktop:**
  - the games: about 2.25 h;
  - the pass: about 2.7 h;
  - the step: about 1.5 h;
  - a claim (12,800 games): about 3.5 h;
  - so about 6.3 h a round, or 9.7 h with a claim.
- **Games played:** stage 1 played 46,000 (stage C and round 1 read them),
  and rounds 2-18 played 150,000. Evaluation matches played about 210,000
  more.
- **Run state:** stopped ("The line is stopped", below). Its records
  are in `C:\Users\momom2\wesnoth_runs\` (`rounds_local/`, `chain.log`,
  `chain_lean.console.log`). The code ran from the detached worktree
  `wesnoth_ai-run` at 21862a0a (`feature/lean-rounds`), from round 21.
- **Round 19's first games failed a gate** (2026-11-09 20:41, departure
  42). The readout's I-V check read v against recruit at z −3.66, against
  the gates' 3.45.
  - The signal is diffuse: both shards, every map, not a few games. A
    bootstrap reproduces its SE, and over the line's 228 I-V readings z
    reads RMS 1.03. It fits the gates' 1% false-alarm rate, but the gate
    stands on those games.
  - Round 19 was replayed on fresh seeds from 29,500,000 under departure
    42's retry rule, and every gate passed on the fresh games (v against
    recruit z −1.39; round 20's −0.85).
- **The line is stopped** (2026-11-10, departure 48). At 22:29:14 the
  user asked for a stop after the round.
  - Every process of the line ended between 22:29:48 and 22:29:53, five
    minutes into round 23's games. The 64 games then running exited with
    Windows' console-interrupt code (0xC000013A), and the runners left no
    log line. The system's logs show no fault, display reset or restart.
    So the line's console was closed or interrupted. By whom is not
    established; the window's session ran no command then.
  - Round 22 is the last finished round (adopted 22:24:38,
    `round_22\pi.pt`). Round 23 holds 230 game results of 5,000.
  - Rounds 19-22 ran lean and were adopted unread. Round 24's claim and
    argmax match judge departures 43 and 44 (departure 45). They have not
    been played, and neither has a final match on the lean line.
  - **Round 22 read at the reference's decode** (2026-11-11, departure
    49): +114.7 ± 6.5 Elo over `own2` (3,200 decisive games). Paired by
    seed with round 18's final, round 22 leads by +0.0116 ± 0.0097 in
    score (1.2 SE). So the four lean rounds show no loss, and a gain is
    not shown at this size. Round 22's policy is a sound place to go on
    from.
  - It was not relaunched: that is the user's call. A new start resumes
    round 23 from its markers (by the tools' own account; not tried). It
    takes two steps, as the 12:52 arming did:
    - a `STOP` file naming "after round 3" in `rounds_local`, which the
      chain's `--after-stop 3` refuses to start without and moves aside;
    - then `arm_lean47.ps1 -Head 21862a0a`, in
      `C:\Users\momom2\wesnoth_runs\tools\` (outside the repository). The
      branch's `arm_lean.ps1` lacks departure 47's flags.
  - Rounds 23 and 24 with round 24's two matches would take about 12 h
    (reasoned from the rounds' 4.7 h and the final's rate).

### Measured

All matches below ran on the desktop with fp16 serving on both sides,
12,800 decisive games each.

**At the reference's decode** (argmax with the −1.5 end-turn offset, both
sides), against `own2`, seed base 900,000:

| policy | Elo |
|---|---|
| round 3 | +31.8 ± 3.1 |
| round 6 | +48.9 ± 3.1 |
| round 9 | +63.1 ± 3.1 |
| round 12 | +82.9 ± 3.2 |
| round 15 | +96.5 ± 3.2 |
| round 16 | +94.1 ± 3.2 (fresh seeds, base 980,000: **+102.7 ± 3.2**) |
| round 18 | **+105.7 ± 3.2** |

**Claims** (the round's policy at T=1 against `own2` at its decode):

| claim | Elo |
|---|---|
| `own2` itself (D0) | −415.2 ± 5.5 |
| round 3 | −296.8 ± 4.3 |
| round 6 | −204.2 ± 3.6 |
| round 9 | −146.5 ± 3.3 |
| round 12 | −100.8 ± 3.2 |
| round 15 | −43.4 ± 3.1 |
| round 18 | −8.7 ± 3.1 |

Round 3's claim read 2.2 SE under the forecast the rounds' own half-B
readings made, and fired the transfer stop (departure 33 went on past
it). The later claims are recorded as within 2 SE of theirs; the
2026-11-11 audit did not re-check that.

**Both sides at T=1:** round 16 beats `own2` by +429.1 ± 5.7 Elo, round 3
by +134.1 ± 3.3.

**A larger full-network step** (2026-11-11;
`docs/trunk_step_match_prereg_20261111.md`). One step from `own2` along
stage C's pass (20,000 games), each candidate against `own2` at T=1 on
both sides, 3,200 decisive games on the same seeds:

| step | Elo |
|---|---|
| heads only, at its KL-sized step (what a round takes) | +34.6 ± 6.2 |
| heads only, at twice that KL | +48.7 ± 6.2 |
| full network, 3 times its KL-sized step | +27.8 ± 6.2 |
| full network, 8 times | +52.5 ± 6.2 |
| the heads at their step and the rest at 8 times | **+88.2 ± 6.3** |

- Every pre-registered rule read on the gaining side, and each arm read
  at or above its first-order forecast.
- The two steps' gains add: by seed, the last row leads the heads-only
  step by +0.0747 ± 0.0110 in score (6.8 SE) and the larger heads-only
  step by +0.0547 ± 0.0110 (5.0 SE).
- At the reference's decode the last row reads +15.9 ± 6.1 Elo over
  `own2` (3,200 decisive games, 2.6 SE): the one reading there, and not a
  claim for an adoption.
- Not read: a second step, any size past 8 times, and a round's
  5,000-game pass.

### What the numbers do not show

- **At argmax the gains are uneven.**
  - Paired on the same seeds, in score per round:
    - rounds 4-12: about +0.008;
    - rounds 13-15: +0.006;
    - round 16: −0.003 ± 0.005;
    - rounds 17-18: +0.0154 ± 0.0048 together, about +0.008 a round.
  - Off Arcanclave Citadel, round 16 minus round 12 reads only +0.0091 ±
    0.0054. Round 16 wins 560 of its 616 games on that map. Whether that is
    a sound plan or a hole in `own2` is not established.
- **The rounds mostly sharpen the sampled policy toward its own argmax.**
  The gap between the policy at T=1 and at argmax shrank from 415 Elo
  (`own2`) to about 140 (round 15). That headroom is finite.
- **The heads' gradient signal is falling.** Its norm went from 3.97 (round
  2) to about 1.3 (rounds 11-13), while the noise per split stayed flat, so
  each round's 5,000 games buy less (`training/metrics/denoise_20261105.json`).
- **The trunk has never trained in self-play.** The pipeline is not why.
  The memory is why the step is small: on a few game-sides it turns a
  trunk step into a divergence, and the KL search sizes the step on that
  (2026-11-10). **The divergence does not cost a larger step its gain**
  (the match of 2026-11-11, "A larger full-network step" above). So the
  account below explains why the step came out small; it no longer says
  the trunk cannot be trained on this memory. The readings are `training/metrics/trunk_*_20261110.json`
  on `feature/local-gpu-stage1` (69ce95ff), and the account is that
  branch's `docs/archive/autonomy_20261029.md`, the entries of 2026-11-10 14:20
  and 19:07. The 22:01 review's limits are folded in below: the sides
  walked were picked by the step's KL, not sampled, and no reading
  compares the push with another direction of its size.
  - The planted signal reaches the gradient at its size: 0.0222 ± 0.0031
    against 0.0232 planted, in the heads and the trunk alike. Stage C's
    planted check missed (about 6 SE, both seats) on its forecast of how a
    trunk-heavy step moves the attack mass, read through 16-decision
    windows. That is the instrument, not the training.
  - Per √KL, a full-network step gains 0.50 against a heads-only step's
    3.03 (first order, on stage C's half A).
  - **A few game-sides hold a full-network step's KL.** The 1% that move
    most hold 65% of it and the top 5% hold 88% (59% and 84% when each
    decision is classed by its side's decisions of the other parity). A
    heads-only step reads 4% and 16%.
  - **On those sides the memory diverges.** Three were walked decision by
    decision, each network reading the other's memory:
    - `own2` reading the stepped network's memory reproduces 97-99% of the
      step's KL. The stepped network reading `own2`'s memory shows 2e-5 a
      decision, as an ordinary side does.
    - `own2`'s own recurrence amplifies there: a memory gap of about 1%,
      set once, peaks at 60%, 54% and 8%. On a fourth, ordinary side it
      decays.
    - A smaller step does not avoid it. On the one side read, the response
      at 1/64 of the step is linear and still costs about 500 times a
      median side.
    - Nine more sides were walked, down to the 5000th by the step's KL.
      The memory holds 94% to 99% of the KL on those ranked 2nd to 100th,
      81% at the 500th and about half at the 2500th and 5000th.
  - **The mechanism** (13 sides walked, picked by the step's KL rank and
    not sampled; a write's parts read on four):
    - `own2`'s memory holds one learned pattern, the same in every slot
      and on each of the 13 sides. It is up by turn 2 and released some
      turns later (turns 9 to 16 on eight of the nine diverging sides). On
      the ninth it dips at turn 6 and is held again, lower, to about turn
      14. On one side that does not diverge it is raised again from turn 5
      and stays up. Its level follows the game's phase (a rank correlation
      with the turn of −0.67 to −0.96 on twelve sides). The policy
      reads it far more than a random memory direction: a shift of 0.1 of
      the memory's norm along the gap costs a KL of 0.004 to 0.019 a
      decision, against 8e-5 to 4e-4.
    - While the pattern is held, a difference along it is regenerated, not
      stored. The gate keeps 0.67 to 0.84 of it a write and the trunk
      writes back 0.15 to 0.34, so it changes by 0.96 to 1.05 a write. A
      random difference loses 10% to 13% a write.
    - A trunk step writes the pattern higher (+0.008 to +0.012 after one
      write, on all 13 sides). That push is a large part of the gradient.
      The step's part in the span of 27 push gradients (one axis holds
      79.5% of their squared norm) is at a cosine of 0.62 with the
      gradient, and it holds 42.5% of the step's first-order gain on 8.2%
      of its squared norm, read between the pass's two halves. No other
      direction of that size was read beside it.
    - The pushes add up. At decision 100 the gap on the pattern is 116 to
      420 times one write's on the nine diverging sides. The stepped
      memory then releases the pattern 2 to 5 turns late on three of them
      and not within the decisions read (240 at most) on five. On the
      ninth, whose first dip the step does not move, the second hold reads
      +3.5 to +4.9 on turns 11 to 14 against the reference's +1.0 to +2.4.
      Between the two releases the policies differ by a KL of 0.1 to 0.2 a
      decision.
    - Without that part the step loses 98% to 99.7% of its KL on four
      diverging sides outside the span's fit. The part alone brings back
      74% to 88%. So the push is enough to make those sides diverge.
      Whether another 8.2% of the step would do as much was not read (no
      norm-matched control).
    - What is left of the step feeds the same loop: at 3 times its size
      the memory diverges again (the KL grows 18 to 67 times, not 9).
  - **So the step is sized on the memory's divergence.** At a given memory
    it changes the policy by about 2e-5 a decision, 60 to 100 times under
    the 0.00135 it is sized to.
  - **Those sides return no measurable gain** (the top 1%: −0.0035 ±
    0.0046 of the step's 0.0148). Outside the top 5%, the step gains 1.30
    per √KL against the heads' 2.89. So the diverging sides explain a
    factor of about 2.7 of the gap of 6, and a factor of 2.2 remains. On
    its KL at a given memory the trunk step is about as efficient as the
    heads' (2.5 to 3.4 per √KL against 3.0), so that factor may be the
    memory's too. This is reasoned, not measured: the step's first-order
    gain includes what comes through the memory inside a window, and the
    KL at a given memory was read on the 13 sides walked alone.
  - **Not the cause:** the optimizer (sgd, reduced AdamW and muon read
    alike), the fp16 rounding of the stepped weights, or the pass's noise
    (about 0.1% of the trunk step's KL, against 1% of the heads').
  - As the step is sized, on the mean KL over all sides, mixing the trunk
    in adds under 1%. Sized on a KL the diverging sides cannot fill, the
    mix would add at most about 10% (reasoned from the rates above, not
    measured). Without the divergence the step could be between about 3
    and 8 times larger, for a first-order gain of about 0.05 to 0.10
    against the heads-only step's 0.109, also reasoned:
    - 8 times is the step sized on its KL at a given memory (about 2e-5 on
      the 13 sides walked). It is an upper bound, since a memory that does
      not diverge would still move.
    - About 3 to 3.5 times is every side moving as the sides outside the
      top 5% do today (a KL of 1.1e-4 to 1.5e-4 a decision), at their
      measured 1.30 per √KL.
  - Open: which remedy, and it is the user's choice. The candidates:
    - a step sized apart from the divergence, which the match of
      2026-11-11 supports: the heads at their own KL and the rest at its
      KL at a given memory (about 8 times today's step). It needs a
      sizing rule in the rounds and a full-network pass, which ran at
      about a third of a heads-only pass's rate in stage C;
    - a memory with no such loop (`BACKLOG.md`, "Rework the memory
      system");
    - a pass that trains through the loop, past its 16-decision windows;
    - a memory written by a frozen trunk;
    - a step with its push taken out, which gives up 42.5% of the
      first-order gain and still diverges at 3 times the step;
    - heads-only rounds, as now.
  - Not established:
    - whether the push's signal comes through the decision's own policy or
      through the memory inside a 16-decision window;
    - whether a pattern held longer plays better. The pattern follows the
      game's phase, so the step may be moving a clock it has reason to
      move;
    - how the step reads on sampled sides: its KL and gain at a given
      memory, and the step without its push beside a control of the same
      norm;
    - the loop on a current round's games. Every reading is stage C's,
      from `own2`.
  - P stays skipped (departure 31).
- **Serving:** fp16 here against bf16 on a box. The fp16 path matches
  fp32's argmax on 200 of 200 bench positions; bf16 has fewer mantissa
  bits. The two kinds of match are not pooled in one fit.

## Open (for the user unless noted)

- **When the larger network moves to its own games** (the user's questions
  of 2026-12-22 and 2026-12-28;
  `training/metrics/self_play_timing_20261222/README.md`).
  - **Since January 1, 2027: after the small line's first four to eight rounds,** or when
    that line stops gaining. A step of the small network gains several times as much an
    hour of the card, by my reckoning, and the larger one starts from what it has
    learned (departures 26 and 27). What follows is the plan before that.
  - **After the match at step 15,000,** between January 2 and 4, by itself
    (departure 25, 2026-12-28). The step is the session's answer to the user's
    "Plan for switching training to self-play earlier. When would be the ideal
    time?" Until the switch another date is a word of theirs away.
  - **The date is not sharp.** 45 days on, a switch at any step from 13,000 to
    18,000 should end within 1.5 Elo of the best one on average. Step 12,000
    would cost about 1.4, the stored games' end (January 13 to 21) about 5. An
    earlier switch also shows sooner whether self-play works at this size.
  - **What to expect.** 10 to 15 rounds a day, and a match every 26 to 39
    hours. Before the match at round 160 (January 13 to 21) the matches can
    only stop the run, from round 32 on, if two in a row read more than 3
    standard errors below the first. At round 160 the learning rate is halved
    if they do not rise. Whether self-play trains this network can be read from
    round 304 on (January 22 to February 5). It should come within 6 Elo of the
    small network in five to eight weeks, if a round is worth to it what it was
    to the small one or three quarters of that. Nobody has measured that.
  - **It starts from the averaged weights** (2026-12-23), which play 55 Elo
    better than the last ones.
  - **A trial round at this size went through** (2026-12-25, item 18;
    `training/metrics/loop_trial_20261225/README.md`): 128 games and one step
    in 1 hour 51 minutes, by itself, in the teaching's faster mode.
  - **Before it:** the change proposed for the win estimate (next item), if at
    all: it can only be made while the copying goes on. The card's memory and
    the learning rate are settled.
  - **The card's memory** (2026-12-26, item 20;
    `training/metrics/serve_memory_20261225/README.md`). The own games go on
    beside 4,300 MB held by other programs, where the trial round allowed
    3,000. Their two servers hold 2,904 MB together, where they held about
    4,900, and their pass 3,375. Nothing is computed otherwise. It is in the
    run's code since December 27 (departure 23).
  - **The learning rate is read** (2026-12-26,
    `docs/own_games_rate_prereg_20261225.md`): 5e-6, not the small loop's
    1e-5. Pushed by the luck of twelve self-play steps, the network lost 40
    ± 16 Elo over two matches. By the rule's arithmetic a round then gains
    about 0.13 Elo, and 0.05 at 1e-5. The rate is in the run's code
    (departures 21 and 23), and is halved if the loop's matches stop rising.
  - **A round gets about a fifth shorter** (2026-12-27, item 22;
    `training/metrics/played_memories_20261226/README.md`): its pass runs one
    forward a decision and not two, over the memories that the play keeps. On
    the card it takes 0.755 of the time and is as close to the float32
    gradient as the form it replaces. A round then takes about 90 minutes. It
    is in the run's code since the same stop.
  - **What could have stranded them is mended** (2026-12-27, item 24). They
    run for weeks with no last round, and perhaps nobody there. Rare events
    would have stopped them for good or sent the run back to the teaching: a
    program's name that Windows cannot print, games killed for their time, a
    file held open, a night's sleep of the machine, a change of the run's code
    that fails. How to look after them, and what to do when they stand, is in
    that item. In the run's code since 21:44 that day.
- **How the larger network is taught who is winning** (2026-12-22;
  `training/metrics/value_probe_20261222/README.md`). Its win estimate has
  improved little since step 3,000, probably because no loss trains the row
  its head reads. By a first-order model, a round of self-play with it
  teaches about 0.7 of what it would with the small network's estimates.
  - **Proposed on 2026-12-22:** (1) the head is taught the
    odds the small network logged at each decision, not the game's result;
    (2) from about step 10,100, if the first helps and does not bring
    enough, a tenth of that lesson reaches the rest of the network. Code on
    `feature/teach-value-odds`, off by default.
  - **Read since** (2026-12-23). More copying shows no sign of mending the
    estimate: between steps 3,000 and 6,000 the network came much closer to
    the players' moves, and no reading shows it knows more of who is
    winning. The averages of the weights steady the estimate and close
    about a quarter of its gap to the players. By a simulation on stored
    games the first step should add about 0.04 to the 0.7 (between 0 and
    0.08), and the second is very likely needed. On the network's own 16
    games the odds' lesson carries: +0.063 ± 0.010, where today's lesson
    given the same way adds +0.014 ± 0.015.
  - **Copying alone may raise it after all, slowly** (2026-12-27). The
    averages of steps 7,000 to 10,000 read 0.733, 0.752, 0.739 and 0.773 on
    that scale, and the gap to the players in the run's log has fallen by
    0.0042 ± 0.0015 a leg since step 3,000, of about 0.19. Three legs may have
    brought what the first step is expected to bring, so there is less to gain
    from the change than was proposed on 2026-12-22. It is read again at step
    11,000.
  - **It is out by default,** as the user was told on 2026-12-28; the session
    may still take it up, by a numbered departure. With the switch after step
    15,000 there is time to read both steps only if the first is in by about
    step 12,100 (December 30).
- **Dead weight: what was removed on 2026-12-14, and what waits for the
  user's word** (0.46.2; the user: "get rid of the dead weight").
  Two audits listed every tracked file that nothing alive reaches.
  - **Removed:** 23 unused modules with their own tests, two Kaggle
    notebooks, four one-shot box scripts and a table script, five
    configs nothing reads,
    and the 49 input lists of a September box run: about 42,000 lines,
    35,000 of them the lists. Six superseded documents moved into
    `docs/archive/`. No behaviour changed: in the code that stays, only
    comments and docstrings were edited.
  - **Kept, the user's to decide** (109 Python files, 36,600 lines,
    unused by today's training but each under a ruling or a
    documented procedure): imitation (43 files, parked on 2026-10-04),
    the earlier self-play and the searched players (27), the earlier
    policy-iteration rounds (15), tools only the rented-box procedure
    uses (13), the fidelity tools (9), two developer tools. Also 74
    box scripts, five superseded desktop runners, the autonomous
    window's folder, and nine old checkpoints (70 MB of the tree's 154).
  - **The match's code still imports the searched players and the old
    trainer** (about 8,000 lines: `tools/mcts.py`, `mcts_policy.py`,
    `plan_tournament.py`, `turn_search.py`, `wesnoth_ai/trainer.py`).
    Removing the earlier self-play means cutting those imports first.
  - **Not done:** eight functions the Rust core exports and no Python
    calls (BACKLOG, "What the October program left open", names them);
    three Rust comments that cite the removed swap detector
    (`combat.rs`, `core_attack.rs`, `outcomes.rs`). Both wait for a wheel
    rebuild, which is not installed beside a live run.
  - **The history is 133 MB and removals do not shrink it.** That
    takes a rewrite and a force-push, on the user's word only.

- **The value estimate is low at the first decision of a side's turn,
  and right over the turn** (read 2026-12-16;
  `docs/audit_fixes_prereg_20261125.md`, "2026-12-16"). It is what read
  as "too low over the opening" until then.
  - **Where:** at a side's third turn, rounds 996 to 1027, the first
    decision reads 0.105 low and the turn's decisions together 0.022.
    From the fourth turn on the second decision is already right. The
    low reading was largest about round 700 (0.171) and has shrunk
    since.
  - **The cause, by a test registered before it ran** (48 games run
    again on the CPU): the memory the network reads there, which it
    wrote before the enemy's turn. With no memory the estimate at a
    turn's first decision stands 0.105 ± 0.005 higher, twice what
    it does at the turn's fourth decision.
  - **For training it costs noise, not direction:** at its own decision
    the estimate is the weight's baseline. The memory moves the choice
    of action no more at a turn's first decision than at its fourth.
  - **Open:** why the memory does it, and whether the larger network
    does the same (its matches do not log its estimates). It is a
    reading for the memory's rework (BACKLOG, "Open (2026-11-10)").
- **What the small loop's steps add up to** (read 2026-12-16, not
  registered; `docs/audit_fixes_prereg_20261125.md`, "What the steps add
  up to").
  - **The policy grew steadily more deterministic from round 1 to about
    round 740, and has not since.** The mean log probability it gave the
    action it sampled went from −1.19 to −0.66 and reads −0.77 to
    −0.66 since. The matches play it as it samples, and they have been
    level since round 624. Over the whole run its choices improved too,
    by the match at the reference's decode of 2026-12-16: round 1040's
    network reads +231.1 ± 15.1 Elo over `own2` there, and its gain over
    the start network (the one the loop started from) is 3.7 standard
    errors once the rules' change of round 609 is allowed for. With the
    same allowance its gain since round 208's match reads 2.0 standard
    errors, under the registered 3, and no match at that decode reads
    rounds 624 to 1040 alone ("How it got here";
    `docs/loop_pure_match_prereg_20261120.md`, "A second match").
  - **The trunk's moves over separate sixteen-round spans share one
    direction through the whole run,** small: a cosine of 0.0125 ±
    0.0012 between two of them. Derived: about 29% of the trunk's
    squared move over 1,024 rounds; the rest is the rounds' own noise.
    That part is the policy's training: the value's loss does not reach
    the trunk. It is spread over all eight layers and is not a change of
    the weights' scale. It is still there over rounds 768 to 1024, where
    the matches are level.
  - **The target head's moves share a direction in the first three
    quarters of the run and none in the last** (suggestive, not
    established).
- **The value head has not arrived where its gradient sends it** (read
  2026-12-01, `docs/archive/status_one_paragraph_20261216.md`). It moves
  in a near-constant direction at half to
  one learning rate a weight a round, nearly 800 rounds after the same
  was first read. The rulings stand (one learning rate for the whole
  network; no refit outside the loop); what, if anything, to do about
  it within them is the user's.
- **What the user ruled on the six weaknesses** (2026-12-04, "The
  user's rulings on the diagnosis" in
  `docs/archive/status_one_paragraph_20261216.md`) is built and in `main`
  (0.39.0 to 0.44.0, merged on 2026-12-07 on their "Always merge. Stop
  waiting for me."), and the larger network is taught since 2026-12-08
  (below). The rulings:
  - an advancement option is to be shown as the unit it would become,
    with the advancing unit's traits and those the new type adds, and
    marked as not being a unit on the board;
  - for the gap between a unit that touches its enemy and one that does
    not (the fight's numbers exist only for the first), the attention
    gets a learned term for the hex distance between two tokens;
  - a network ten times the parameters is to be tried: a fresh one,
    taught on the stored games of rounds 609 to 1027, trained on the
    desktop only.

  `docs/large_network_prereg_20261204.md` holds the plan and each
  step's result. On 2026-12-04:
  - **Step 1, what the desktop can do, is read: the shape fits.** The
    gradient pass of the 160M network holds 3.1 GB for one game-side
    and runs at 8.5 decisions a second with 8 game-sides in a group
    (today about 56); the play costs about 5 times today's a position.
    A round would take about 2.3 hours against 22 minutes. No stall.
    The pass groups 8 game-sides and the play caps a forward at 32
    positions. The morning's first readings are replaced (they were
    taken shortly before a game of the user's was found on the card).
  - **The teaching can only take a sample of the stored games:** one
    pass over all 26 million decisions would take about 35 days. Its
    size is proposed to the user with step 4's small run.
  - **Step 2, the advancement rows, is merged** (0.39.0, 2026-12-07).
    On the way a
    rule the simulator had wrong was fixed on the same branch: a unit
    that advances gains its new type's must-have traits (a Dark
    Sorcerer that becomes a Lich is undead). Two existing tests were
    edited, neither made easier to pass (the registration's departure 2
    says how, in plain terms); the observation epoch is 15 since the
    merge.
  - **Step 3, the distance term, is merged** (0.40.0, 2026-12-07).
    Each pair of
    tokens gets a learned number per attention head, looked up by the
    hex distance between them and added to the pair's attention score;
    the table starts at zero. It runs in the RX 6600's own attention
    kernels, for the play and for the gradient pass, and the kernels
    the loop runs today compile to the same code as before. At the
    registered shape the play and the pass reproduce each other with
    it. It costs about 7% of the play's time and 6 to 13% of the
    pass's: a round would take about 2.5 to 2.6 hours. I had left
    recruit and advancement options without a place in it, and the user
    overruled that on 2026-12-07 ("Recruit should always be located, and
    advancement too."): since 0.43.0 a recruit option stands on the hex
    of its side's leader and an advancement option on its unit's, where
    their position embedding already put them.
  - **Step 4, the teaching tool, is merged** (0.41.0, 2026-12-07). The
    teaching is the
    loop's own pass with every decision counted for 1, one Adam step
    for each group of 4 game-sides, on the game-sides the rounds' own
    networks played (25.5 million decisions in rounds 609 to 1027).
    **Its small run passed its number** (120 minutes on the desktop,
    48 steps, 53,500 decisions): on held-out games the policy's
    cross-entropy fell from 5.14 to 4.44 nats, 0.70 against the 0.2
    registered. The players' own is 0.74, so this is the start of the
    curve and no more. No fault, no display reset.
  - **What the teaching would cost:** a day teaches about 605,000
    decisions in 542 steps, so all 25.5 million would take 42 days. A
    group is capped at 2,600 decisions for the teaching: the largest
    groups would otherwise pass the card's memory.
  - **No reading ends the teaching (step 5), and it had no cap until
    2026-12-28.** The
    user, 2026-12-07: "I don't see why we would limit ourselves on
    training so."; and on 2026-12-08, of the +167 I had kept: "I said no
    limit! [...] Let's just train the network to be the best it can
    be!" It runs in legs of 1,000 steps, with the loop's match after each
    as a reading. It was to go on until the stored games are used up; since
    2026-12-28 it ends after the match at step 15,000 (departure 25). It
    stays on the desktop and spends no money.
  - **Playing its own games follows the teaching without waiting for
    the user** (step 7 of the registration, written 2026-12-08): the
    simple loop with the larger shape's settings, started by the chain
    when the teaching ends, with no last round. A round
    should take about 90 minutes (item 22), so a match comes about once a
    day. One round was tried at this shape, on 2026-12-25 (item 18).
  - **The runs wait for the card and resume by themselves** (0.44.0).
    A tool does not start, and one in flight is stopped and run again
    later, while the user's programs use 25% of a GPU engine or hold
    more of the card's memory than the part can spare: 4,200 MB for the
    teaching (4,100 from departure 27 on), 4,650 for its matches and 4,300 for the larger network's own
    games. Until 2026-12-08 the
    level was 2,600 MB for every part, and the desktop's ordinary
    programs (2,626 to 2,846 MB) held round 1031 back for over two
    hours. `scripts/teach_legs_local.py` runs the teaching's legs and
    matches; a leg ended this way loses at most 30 minutes.
  - **One chain runs what is registered**
    (`training/metrics/large_network_20261204/chain_20261207.py`, from
    the worktree `wesnoth_runs\worktrees\run-20261207`): the RX 6600's
    kernel tests, the simple loop's departure 13 (the widening, its
    match, rounds 1028 to 1040), the teaching, then the larger
    network's own games. Its log is
    `wesnoth_runs\chain_20261207\runner.log`, and a STOP file in that
    folder ends it before the next part. Nothing records its results
    unattended: each is written here when a session next reads its log.
  - **A restart of the machine ends the chain, and a task of Windows
    starts it again** (added on the user's word, 2026-12-08). The
    scheduled task "Wesnoth AI - restart training at sign-in" runs the
    launcher (`wesnoth_runs\tools\launch_chain_20261207.ps1`) two
    minutes after the user's sign-in, and the chain goes on where it
    stopped.
    - It starts nothing while the chain runs, and the chain runs nothing
      while a STOP file stands in its folder: a training stopped on
      purpose stays stopped.
    - It runs as the user, with no elevated rights. Each firing writes
      a line to `wesnoth_runs\chain_20261207\restart_task.log`.
    - It fires at a sign-in and, from 2026-12-28 to 2027-02-15 (the user is
      away), every three hours; not at the machine's start: a machine that
      waits at the sign-in screen still waits. It also opens the Claude app
      where that is closed.
    - **Tried on 2026-12-08 at 16:38:** the loop was stopped between
      two tools and the task, run on demand, started the chain one
      second later. The task ended and the chain lived on; round 1038's
      step and round 1039's games ran from it, on the card. Run while
      the chain lived, it refused. The trigger itself, a sign-in, is
      untried until the next one.
    - To start the chain by hand: `Start-ScheduledTask -TaskName
      'Wesnoth AI - restart training at sign-in'`. To remove the task:
      `Unregister-ScheduledTask` with the same name. Its registration is
      `wesnoth_runs\tools\register_restart_task.ps1`.
  - **Where the chain stands (2026-12-08):**
    - It waited from 12:37 to 16:51 on 2026-12-07 while the user's
      programs held 4.9 to 6.9 GB of the card.
    - The kernel tests pass (43 tests).
    - **The switch match reads +199.9 ± 14.4 Elo** (608 of 800 decisive
      games): the widened network on the new inputs plays at the
      series' level (+195.6 ± 2.8).
    - Rounds 1028 to 1030 are done. Round 1031's pass was held back by
      the old memory level, and the machine went down after 20:47
      without a clean shutdown (System event 41, no bugcheck code and
      no power-button press: a power cut, a freeze or a reset). No part
      of the chain was on the card then: the pass had been waiting
      since 18:34. The machine started again at 21:48.
    - The chain was started again on 2026-12-08 at 13:41, and runs at
      the new levels since 14:00. Rounds 1031 to 1040 were done by
      17:14 (about 20 minutes a round, no wait for the card; the table
      is in `docs/simple_loop_prereg_20261117.md`, departure 13).
    - **The match at round 1040 reads +209.6 ± 14.6 Elo** (616 of 800
      decisive games). With the switch match the mean is +204.8, which
      is 0.9 standard errors above the series' +195.6: the level did
      not move under the new inputs, and no gain is read. The loop is
      stopped again, with its STOP file.
    - **The teaching of the larger network runs since 17:27.** After 55
      steps (19:33) its policy cross-entropy went from 5.14 on the
      held-out games before any step to about 4.2 on the steps' own
      games, and its value cross-entropy from 3.84 to about 1.1. The
      players' own policy reads 0.74, so it is at the very start. It
      runs at 27 steps an hour, so the first leg's match comes on the
      morning of 2026-12-10. The readings are in
      `docs/large_network_prereg_20261204.md` (Results, step 5).
    - **Read on 2026-12-09 at 15:58: step 601 of the first 1,000,**
      2.5% of the stored games.
      - On the held-out games the policy's cross-entropy fell at every
        reading: 5.144, 4.367, 4.126, 4.011, 3.869, 3.771 and 3.557 at
        steps 0 to 600. That is 36% of the way to the players' 0.742.
      - **The value head does not yet tell who wins:** its squared
        error is 1.01 to 1.08 in every hundred steps, where an estimate
        of 0 reads 1 and the players read about 0.55. It is taught from
        the trunk's row with the gradient cut, as in the loop, so it
        reads only what copying the moves has built. Open, with nothing
        changed.
      - It waited once for the card (2026-12-08, 22:26 to 22:37; 29
        minutes lost, and the steps taught again read the same).
      - The rate holds at 27 steps an hour, about 670,000 decisions a
        day: the leg ends at about 06:45 on 2026-12-10, and the stored
        games last about 37 more days.
      - A step's time follows the length of its longest game-side, not
        its decisions, which answers the open point on the slow large
        groups.
    - **Read on 2026-12-10 at 14:25: the first leg's match, and step
      1,104.**
      - **The match at step 1,000 reads -750.7 ± 54.0 Elo** (10 of 800
        decisive games), lost outright as expected, in 40 minutes.
      - The held-out policy cross-entropy went on to 3.119, 2.875,
        2.666, 2.576 and 2.599 at steps 700 to 1,100: 58% of the way to
        the players. Step 1,100 is the first reading that did not fall.
      - **The value head has begun to tell who wins** (squared error
        0.84 over steps 1,001 to 1,100, from 1.0; the players' 0.58).
      - **The card's memory level has no margin left:** the ordinary
        programs hold about 3,180 MB against the level of 3,300, and
        the teaching has waited four times (12, 59 and 101 minutes, and
        since 14:23 today).
      - **Departure 4:** on the user's word, Windows' graphics
        preference for their game and their browser was set to the
        integrated adapter, and a run steps aside for the card's
        engines only (0.45.9).
        - **The preference moves nothing on this machine** (tested at
          16:18): the restarted browser was still on the card, and
          Windows lists the card first for every preference.
        - The memory level is still without margin. What is left is the
          user's to do: the screen on the motherboard's output, or the
          browser's hardware acceleration off.
    - **2026-12-14: the teaching needs half the memory it did, and its
      level went from 3,300 MB to 5,100 MB** (0.46.0; departures 5 to
      7 of `docs/large_network_prereg_20261204.md`).
      - **Where it stood:** waiting since 2026-12-12 11:19 at step
        1,689. Of the 87.8 hours since 2026-12-10 17:29 it had run
        20.8: the ordinary programs held 3,400 to 4,400 MB of the card
        against the level of 3,300.
      - **The pass's peak fell from 4,845 MB to 2,531 MB.** A step's
        inputs and memory states now wait in main memory, and each of
        the trunk's twelve layers is recomputed in turn in the backward
        pass, so the card holds one layer's activations of one step.
        The gradient is the same: one parameter of 186 differs, by
        what two runs of the old code differ from each other.
      - **It costs 20 to 23% more time a step** (read on a group of 470
        decisions). The user was told with the default taken;
        `--recompute-layers-from 0` out of the chain's command turns it
        off.
      - **A leg's match fell from 3,696 MB, with 429 MB spilled, to
        2,988 MB.** The inference server kept the network twice on the
        card (640 MB each), and the match now caps its forward at 8
        positions. It waits at a level of its own, 4,650 MB.
      - **What set the peak** was both: one step's activations over
        the twelve layers (1,680 MB plus 0.37 MB a token), and on the
        largest groups about 900 MB of inputs waiting on the card
        (read that afternoon: the pass with its layers kept together
        holds 3,702 MB on the largest group of a chunk, where the old
        code held 4,845 MB). The largest groups peak higher because
        long games are on large maps.
      - **Neither the user's browser nor their game was modified.**
        They had asked for it on 2026-12-10; nothing of the kind was
        built.
      - **Not read yet:** the larger network's own games (step 7) keep
        the level of 3,300 MB until their pass and their play are read
        with these changes.
      - **That afternoon, on the user's questions** (0.46.5; the
        registration's results of step 5):
        - **The integrated GPU cannot run the training:** 486 MB of
          its own, and the installed torch fails on its first kernel
          there.
        - **The 3.4 GB held with no game open** is seven background
          programs of 150 to 650 MB each. No growth was shown. What
          frees it is each program's own setting for drawing with the
          GPU, which is the user's to choose.
        - **The time of the layers in turn is the price of the
          memory,** not unused code: 19 to 23% on small groups, about
          25% on the largest. It comes off from 2,000 tokens (about 15%
          back) when the other programs stay under about 4,075 MB,
          and altogether (20% back on the largest groups) when they
          stay under about 3,400 MB. They held 3,309 to 4,391 MB
          today, so the setting stands.
        - **Rejected: the distance table's kernel form built once a
          step** (departure 8). It bought 0.9%, inside the runs'
          spread. The training was stopped 16 minutes for the
          readings and lost no step.
      - **That evening, each step chooses** (0.47.0; departures 9
        and 10 of the registration):
        - **The user changed two of their programs and freed about
          970 MB.** The other programs hold 2.4 to 2.8 GB with no game
          open. The two settings I turned off on their word freed
          nothing so far.
        - **Before each step the teaching reads the card.** With the
          other programs under 3,400 MB, the step keeps its layers
          together: 17 to 19% less time, and up to 3,975 MB. Once
          they hold 3,700 MB or more, the tool saves, ends and is
          started again, and the fresh process takes its layers in
          turn at 2,531 MB, as before. The gradient is the same
          either way.
        - **Rejected: turning back inside the process** (departure
          9's first form). After a group kept together, a group in
          turn held 353 MB more than in a process of its own: the
          card's driver keeps part of what a process frees.
        - **Each step's line of `log.jsonl`** records the choice, what
          the other programs held and what the tool itself held.
        - **A known exposure:** a program that takes more than about
          1.3 GB of the card during a step kept together finds less
          room than the step counted on, until that step ends.
        - **In the run since step 1,813** (17:05): kept together, a
          time step takes 0.457 s over 370 steps, where it takes
          0.566 s in turn. The tool held up to 3,794 MB.
        - **The first restart for room** came at 22:33, when the other
          programs reached 3,814 MB. The tool saved, ended and went on
          in turn at 2,429 to 2,557 MB, then kept its layers together
          again from step 2,000. Departure 10's check 2 passes.
        - **Since step 9,001** a process in turn recomputes the layers of
          its largest time steps only, and the teaching's level is 4,200 MB
          (item 19, 2026-12-25).
      - **Read on 2026-12-15 at 08:50: the second leg's match, and
        step 2,218.**
        - **The match at step 2,000 reads -258.6 ± 15.8 Elo** (147 of
          800 decisive games), from -750.7 (10 of 800) at step 1,000.
          The small network's matches of the same form average
          +195.6.
        - The held-out policy cross-entropy reads 1.866 at step 2,200:
          74% of the way to the players. It still falls, by about
          0.035 each 100 steps.
        - The value's squared error on the held-out games reads 0.70
          to 0.82 (the players' 0.43; 1.0 tells nothing).
        - 29 steps an hour, with no wait for the card since 2026-12-14
          at 10:48. 9.0% of the stored games are used, and the rest
          takes about 32 days of the card at this rate.
        - **A step's time is profiled** (10:32, five minutes of the
          run): 42% in the matrix products, at 7.7 TFLOP/s where the
          card's best is 12.5; 14% in the attention kernels; 22% in
          about 200,000 small copies, adds, sums and norms; the card
          busy 71% of the time. The run had waited since 08:57 for a
          program of the user's that used the card.
        - **The matrix products were timed alone** (11:16, five
          minutes of the run): 7.4 to 10.1 TFLOP/s at the pass's 1,311
          rows, and 13.4 at the card's best size. They run at what the
          card's library gives at these sizes. Rejected: another form
          for them, because it buys 1.3% of a step at most.
        - **The recent fast matrix-multiplication results were read
          and one was timed** (11:40, five minutes of the run). They
          are bounds for matrices of unbounded size, or schemes that
          trade one product in eight for additions. On the card, at
          the pass's sizes, one level of Strassen takes 1.7 to 3.9
          times the direct product. Rejected: its 7 half-size
          products alone cost more than the one they replace, and a
          kernel of our own that fused it gains 4.6% of a step at
          best.
        - **The wait after each operation costs about a fifth of a
          step** (12:35, seven minutes of the run). Each launch waits
          for the card since 2026-10-30, 0.05 ms a call. On a layer's
          operations, launches that do not wait are 16 to 22% faster;
          no setting that keeps the wait gains anything. The pass
          itself is not run without the wait: that setting reset the
          display in October, cause unknown.
        - **The pass without the wait, on one group: 23% less time
          and the same gradient** (16:00, on the user's "Yes, run
          it"; six minutes of the run). One group's gradient took
          66.2 s against 86.1 and 85.6 s with the wait, with no
          display reset. A minute's run does not show that hours are
          safe. The run keeps the wait until the user says to change
          it; the change would be a numbered departure whose rule is
          that any display reset puts the wait back for good.
        - **October's fault is reproduced: it needs the copies
          between the host and the card** (2026-12-16, 00:43; the
          user's "Find the root issue and fix it."). The teaching's
          probe takes the path of October's fault. With a wait after
          every copy and nowhere else, its walk is clean and takes
          14.6 s against 20.0; with the copies released too, it
          faults at once.
        - **AMD's public source gives how a copy goes out of its
          turn** (2026-12-16, read by a subagent; nothing run). On
          Windows a copy of 1 KiB or more runs on a copy engine of
          its own, and what makes a kernel wait for it is cleared
          when an event is recorded on the stream. torch records one
          each time a pinned tensor that a non-waiting copy read is
          dropped, which the passes' staging did right before the
          kernels that read the copy. It is a reading: the order
          test, which cannot fault, is registered with six
          predictions and waits for the card
          (`training/metrics/wait_cause_20261216/README.md`).
        - **The order test shows a copy out of its turn on the card,
          and none in the fix's form** (2026-12-16, 10:54, after the
          machine's restart; four settings, no display reset). With
          nothing waiting, a copy of 2 KB to 64 KB from a pinned
          tensor dropped at once, with an event recorded before it,
          landed before one matrix product queued ahead of it 60
          times of 60, in memory that product still read: 109 wrong
          readings in all, every one in that form, which is how the
          passes staged their data. The fix's form read right 2,280
          times of 2,280, and so did the match server's. Nothing
          read wrong with the launches waited for, with the copies
          waited for, or with the runtime's copy engine off. Half of
          the source's reading was wrong: an operation queued behind
          a copy always read what the copy brought. Departure 11's
          first condition is met; its second, the user's yes, was
          given that afternoon.
        - **The passes' copies wait for the card in the code**
          (0.47.15, `wesnoth_ai/host_copy.py`). On a ROCm build a
          copy of host data drains the queue, is made from ordinary
          memory by a call that waits, and drains the queue again;
          no pinned tensor is made. The match server keeps its own
          staging. Not shown on the card yet, and the run's pinned
          code is not moved to it. By the same reading the match
          server's overlapping batches may let a batch's copies land
          before the batch before has run: the order test has the
          case, and the server's clean record speaks against it.
        - **The teaching without the wait at each launch has the
          user's yes** (departure 11, written 2026-12-16; "Yes,
          switch" at 14:17 that day; in `main` since 0.50.0). The
          legs wait for the card at each copy only, and any end of
          the tool that is not an ordinary one puts the launches'
          wait back for good: a failed leg, a display reset, a hang,
          an end no runner saw (two reviews shaped this; the
          registration has what each found). The order test ran on
          the card first. The one group measured on 2026-12-15 read
          23% less time. The run was on it from step 2,475 to step
          2,491 (2026-12-16, 16:05 to 16:35): its last save held step
          2,474, and the 16 steps taken after that save with the wait
          were taken again without it, which is the departure's first
          check. One of the 16 agreed to 10 digits where 12 were
          registered, so the launches' wait is back (`LAUNCH_WAIT`).
          The cause was measured the same day: a third taking with
          the wait agrees with the taking without it on all 16 steps,
          so the difference was the first taking's (the earlier code,
          a program of the user's arriving) and not the wait's. On
          the user's word of 18:10 the file is removed, and the legs
          wait at each copy only again from step 2,505. Checks 2 and 3
          pass on steps 2,505 to 2,604 (18:16 to 21:11): 96.5 ms a
          decision, 20.6% less than before the switch, and no display
          reset. It ran so to step 3,097; the leg failed at 12:24 on
          2026-12-17 as the display driver was updated under it, and
          the runner put the launches' wait back (the entry of
          2026-12-17 below).
          - What is at stake: the stored games (53,632, in chunks
            of 64) are about 24,500 steps at the 29 steps a chunk
            has taken so far, and 2,393 are taken. The rest is about
            33 days of the card's time at about 130 s a step. A
            fifth less of it is about a week.
        - **The card's compute side was down until the machine
          restarted** (2026-12-16, 00:43 to 10:41): the fault left
          the runtime as in October, and every new context failed.
          The run stopped at step 2,393 and started again by itself
          at the user's sign-in, ten hours later. The session had
          left the restart to the user, who was away. Their ruling
          of that morning: a restart
          the machine needs is the session's to make, with a wake-up
          left for after it. `scripts/restart_desktop.ps1` does it:
          Windows signs the user in again by itself after a restart
          ordered while they are signed in, the run's task starts
          the training at that sign-in, and a RunOnce entry opens
          the app for the session's wake-up. No restart has been
          ordered by it yet.
      - **Read on 2026-12-17 at 14:20: the third leg's match, and a
        stop that a driver update caused.**
        - **The match at step 3,000 reads -97.9 ± 12.8 Elo** (290 of
          800 decisive games), from -258.6 (147 of 800) at step 2,000.
          The small network's matches of the same form average
          +195.6.
        - The held-out policy cross-entropy reads 1.724 at step 3,000,
          from 1.951 at step 2,000: 78% of the way to the players. Its
          last four readings, steps 2,700 to 3,000, are within 0.03 of
          each other; the loss on the games being taught still falls
          (1.63 and 1.61 over the 250 steps to 2,750 and to 3,000,
          1.54 over the 97 after). The match is the reading, and the
          next is at step 4,000.
        - The value's squared error on the held-out games reads 0.61
          to 0.72 over steps 2,600 to 3,000 (the players' 0.43).
        - 32.7 steps an hour from step 2,505 to step 3,097, the match
          included, with the wait at each copy only: 96.3 ms a
          decision.
        - **The run stood from 12:24 to 13:59.** The vendor's
          installer updated the display driver, the tool failed in
          step 3,098 (`hipErrorLaunchFailure`, no display reset), and
          the runner stopped as for a failed leg. Windows' log of
          device configuration holds the driver's four events of
          12:24:02 to 12:24:35. The steps taken again on the new
          driver read as before, 8 of 8. The runner reads such an end
          since 0.52.7 (`scripts/local_machine.py`,
          `display_driver_starts_since`) and runs the part again.
        - **The wait at each copy only is back from step 3,112**
          (14:54). The order test on the new driver reads as on
          2026-12-16, the run's pinned code is 0.52.7 (698442d7), and
          the session removed `LAUNCH_WAIT`. The first three steps
          took 97.2 ms a decision, against 126.1 for the 22 serialized
          steps on the new driver. The pause for it lasted six
          minutes.
      - **Read on 2026-12-18 at 18:30: the fourth leg's match.**
        - **The match at step 4,000 reads -31.3 ± 12.3 Elo** (364 of
          800 decisive games), from -97.9 (290 of 800) at step 3,000.
          The forecast written two hours before it said about -25,
          with one standard deviation of about 25
          (`docs/large_network_prereg_20261204.md`, the entry of
          2026-12-18, 16:00). The small network's matches of the same
          form average +195.6.
        - Progress is read from the loss on each step's own games
          before they are taught, in 200-step means (the same entry).
          The KL from the players reads 0.912, 0.849, 0.820, 0.814,
          0.800 and 0.796 over steps 2,801 to 4,000.
        - The held-out policy cross-entropy reads 1.571 at step 4,000,
          from 1.724 at step 3,000: 81% of the way to the players. The
          value's squared error on the held-out games reads 0.58 to
          0.82 over steps 3,100 to 4,000 (the players' 0.43).
        - 810 steps a day from step 3,112 to step 4,000, with the wait
          at each copy only on the new driver: 97.3 ms a decision, no
          display reset, and one yield of the card to a game of the
          user's (55 minutes).
        - The match ended 15 games at their 20-minute limit and played
          105 again, as the two before it did (15 and 103, 15 and
          105). The server of 0.52.12, which serves the games in turn,
          is read against these counts once the run's code holds it.
        - **The run stood from 18:26 to 18:46 for a registered pause**
          on the card (the same document, the entry of 16:05): a
          profile of one step in the run's own mode, and a first
          reading of the loop's play and pass on this network. It goes
          on from step 4,000 on the same code, waiting at each copy
          only: its first five steps took 85.2 ms a decision, with no
          display reset.
      - **2026-12-19, 00:58: the run's code is 0.53.3 (b4717c21)
        from step 4,211** (departure 12 of the same document, and its
        log's entry of that time).
        - The run was stopped between steps at 00:47 (saved at step
          4,210), the pinned worktree moved, and the leg started
          again at 00:58. The tool took its state, and no step was
          taken again.
        - Two registered checks on the card shared the stop (pause
          C, the same document): they ran from 00:47 to 00:56 with
          no display reset and no fault.
        - Before the move the leg had taken steps 4,001 to 4,210 at
          94.3 ms a decision; the KL read 0.747 and 0.742 over its
          two hundreds, after 0.796 over the fourth leg's last 200.
        - The departure's speed criterion is read at step 4,410,
          against the 200 steps before the move (98.9 s a step).
      - **2026-12-19, 07:06: the run's code is 0.54.0 (9bb85614)
        from step 4,415** (departure 13 of the same document, and its
        log's entries of 06:50 and 07:06).
        - Departure 12's speed criterion fired as written at step
          4,410 (+5.0% a decision at the same group sizes, standard
          error 2.5%, against 3%), and no cost of the move was
          found: the timed code is the same at both pins, and the
          window after the move drew heavier groups.
        - The run was stopped between steps at 06:48 (saved at step
          4,414), the pinned worktree moved, and the leg started
          again at 07:06. The tool took its state, and no step was
          taken again.
        - A registered check on the card shared the stop (pause D,
          the same document): it ran from 06:49 to 06:55 with no
          display reset and no fault.
        - Before the move the leg had taken steps 4,211 to 4,414 at
          98.6 ms a decision; the KL read 0.764 over steps 4,201 to
          4,400, after 0.744 over the 200 before.
        - The departure's speed criterion, read at step 4,514, did
          not fire: 98.1 ms a decision over the 100 steps after the
          move against 98.4 over the 100 before the stop (-0.4%,
          standard error 4.2%). With the groups' tokens counted the
          difference reads -2.0%, inside its band of 5.4%: the gain
          is not resolved.
      - **2026-12-19, 10:19: the run stood for 6.5 minutes at step
        4,519 for a registered check on the card** (pause E, note 3's
        extended order test: the same document's entries of 07:39 and
        10:24).
        - The check read PASS with no fault and no display reset,
          and left nothing that asks for the wait at each launch.
        - The leg started again at 10:19:46 on 9bb85614, copies
          waited for, at step 4,520. No step was taken again.
        - Departure 14's stop comes next, once this process has
          logged 100 steps.
      - **2026-12-19, 13:21: the run's code is 0.54.6 (554355c3)
        from step 4,623** (departure 14 of the same document, and its
        log's entry of 13:25).
        - The run was stopped between steps at 13:20 (saved at step
          4,622), the pinned worktree moved, and the leg started
          again at 13:20:57. The tool took its state, and no step
          was taken again.
        - Before the move the process had taken steps 4,523 to 4,622
          at 95.4 ms a decision. The held-out KL read 0.811 at step
          4,600 and 0.797 at the stop.
        - Departure 13's code read 2.2% less time a decision over
          its 208 steps than the 204 steps before it (2.0% with the
          groups' tokens counted, over 205 of them), inside the
          reading's band: not resolved.
        - The departure's speed reading comes at step 4,722.
      - **2026-12-19, 16:17: the run stood for 12.5 minutes at step
        4,724 for a registered check on the card** (pause F, the
        speed of the copies-in-queue mode: the same document's
        entries of 14:20 and 16:22).
        - Before it, departure 14's speed criterion was read at step
          4,722 and did not fire (the entry of 16:06).
        - The check read ADOPT with no fault and no display reset,
          and left nothing that asks for the wait at each launch.
        - The leg started again at 16:17:52 on 554355c3, copies
          waited for, at step 4,725. No step was taken again.
        - Departure 15's stop comes next, at the fifth leg's end.
      - **Read on 2026-12-20 at 01:35: the fifth leg's match.**
        - **The match at step 5,000 reads -4.3 ± 12.3 Elo** (395 of
          800 decisive games), from -31.3 (364 of 800) at step 4,000.
          The forecast written before it said about +8, with one
          standard deviation of about 31
          (`docs/large_network_prereg_20261204.md`, the entry of
          2026-12-19, 11:10).
        - The KL from the players on each step's own games, in
          200-step means, reads 0.744, 0.764, 0.762, 0.715 and 0.705
          over steps 4,001 to 5,000.
        - The leg took 27.8 hours of steps at 95.6 ms a decision.
        - **Departure 15's stop was missed at the leg's end** and
          comes at step 5,200 (the same document, item 15, change
          8). The sixth leg began at 01:32:45 on 554355c3.
      - **2026-12-20, 20:09: the run's code is 0.56.0 (94794db3)
        from step 5,201** (departure 15: the averages of the weights
        as a reading).
        - The tool ended at the STOP at 07:19:03, at step 5,200, by
          its ordinary path. The run then stood until 20:09:45, 12
          hours 50 minutes: the run's session could not act in that
          time. About 450 steps of teaching were not taken.
        - The checks read clean at 20:08: no fault, no display reset
          and no start of the display driver since the leg began.
        - The leg started again at 20:09:46 on 94794db3, copies
          waited for. The averages' first rows, at 0 updates, equal
          the raw row at step 5,200 to the last figure. No step was
          taken again.
        - Steps 5,001 to 5,100 read 95.2 ± 2.9 ms a decision and
          steps 5,101 to 5,200 read 96.1 ± 2.9. **The speed line
          did not fire at step 5,300:** steps 5,201 to 5,300 read
          94.9 ± 2.1, 0.3% and 1.2% less time, against a line of
          10% (+0.5% and +0.2% with the groups' tokens counted).
        - **The averages' first counted row** (step 5,400,
          2026-12-21): KL from the players 0.5980 at decay 0.99,
          against 0.7340 for the weights of record; 0.5997 at decay
          0.998, not counted yet. Their cost reads 1.27% and 1.40%
          over the first 201 steps, against lines of 2% and 2.5%.
        - **The tool's host memory** reads about 12 GB at most
          samples, above line (f)'s 11.3 GB. About 2 to 2.5 GB of
          it is freed copies of the optimizer's step, which this
          build's allocator hands back late. What the tool holds
          reads 9.6 GB from 20:32 to 01:42, with no rise. A rise is
          read on the lowest readings at step 5,600 (item 15,
          change 10).
        - The fifth leg's match read 45 Elo under the KL's map,
          inside the map's test of 50.
      - **2026-12-21, 07:09: the run's code is 0.57.0 (8727e953)
        from step 5,601** (departure 16: the copies in the kernels'
        queue).
        - The tool ended at the STOP at 07:06:34, at step 5,600, by
          its ordinary path, and the leg started again at 07:09:30.
          The run stood three minutes.
        - **Departure 15's first 400 steps fired none of its
          lines.** The averages cost 1.29% of the steps' time
          (line 2%) and 1.43% with their saves and the optimizer's
          step (line 2.5%).
        - **The tool's host memory read above its line with no
          rise.** The last sample read 12.9 GB against 11.3 GB. On
          the lowest readings, which show what the tool holds, it
          read 9,746 MB after step 5,500 against 9,583 MB before:
          +163 MB, where a rise is more than 640 MB. The rest is
          freed memory that the allocator hands back late.
        - **The averages' second counted row** (step 5,600): KL
          from the players 0.5817 at decay 0.99 and 0.5791 at
          decay 0.998, against 0.7016 for the weights of record.
        - The checks read clean at 07:09: no fault, no display
          reset and no start of the display driver since the leg
          began; the display driver is the one the mode's order
          test read PASS on.
        - The leg's line reads "copies in the kernels' queue" on
          8727e953. No step was taken again.
      - **2026-12-21, 09:36: departure 16's speed line did not fire
        at step 5,700,** and the run keeps the mode.
        - The mode's first 100 steps took 85.96 ± 2.16 ms a
          decision, against 94.90 ± 2.13 for the first 100 steps of
          the process before: 9.4% less. The line is 10% slower.
        - With the groups' time steps and tokens counted, a second
          reading that decides nothing, 5.4 to 5.9% less. Pause F
          read 5.25% on one group. Read by about 8% for two
          standard errors, so the gain is not resolved; no
          slowdown is shown.
        - The card's copy engine read 0 at each of the mode's
          fifteen readings, with no memory moved off the card: the
          mode took.
        - The steps' losses and norms read as before the move. No
          fault, no marker, no step taken again.
      - **2026-12-21, 12:10: the averages' probe read clean in the
        mode at step 5,800, and the mode's first 200 steps took 5.6%
        less time a decision.**
        - The probe's check that the card holds the weights of
          record, bit for bit, passed before and after the averages
          were written: what each step copies to the card in the
          kernels' queue lands whole.
        - **The averages' third counted row:** KL from the players
          0.5758 at decay 0.99 and 0.5652 at decay 0.998, against
          0.6979 for the weights of record.
        - Steps 5,601 to 5,800 took 83.89 ± 0.92 ms a decision
          against 88.86 ± 1.08 for steps 5,401 to 5,600: 5.6% less,
          standard error 1.6%. The two windows' groups were alike
          (0.9% more decisions after). It is note 3's number, kept
          as a reading: the same number has read as far as 2.6
          standard errors from 0 between windows of one code.
        - The copy engine read 0 at each of the mode's 31 readings,
          with no memory moved off the card. No fault, no marker,
          no step taken again.
        - The loss scale went up to 4,096 at step 5,801; the last
          two times a group overflowed within ten steps and it came
          back to 2,048.
      - **2026-12-21, 17:29: the sixth leg's steps ended at step
        6,000,** and its match plays since 17:35. The run stands
        after it for the match of the averaged weights (pause G).
        - **The mode's first 400 steps** took 85.15 ± 0.79 ms a
          decision against 88.86 ± 1.08 for the 200 steps before
          the move: 4.2% less, standard error 1.5%. Its second 200
          steps read 2.8% less and its first 5.6%. One group
          overflowed at step 5,811, as expected. The reading with
          the groups' tokens counted is made after the relaunch.
        - **No spill to the leg's end:** the copy engine read 0 in
          all 62 readings of the mode's process. No step was taken
          again.
        - **The averages' second window (5,601 to 6,000) fired no
          line:** 1.34% of the steps' seconds for their probes,
          1.49% with their other costs.
        - **The tool's host memory:** its lowest level through the
          averages' probes was 9,215 MB at step 5,800 and 9,875 MB
          at step 6,000. The rule reads a rise above 640 MB and
          found 602: no rise, by 38 MB. The same creep shows in the
          process before (+430 MB), and each new process starts
          lower. The averages' code keeps nothing between probes,
          so the cause is not established. The seventh leg's five
          pairs of probes are read for it. The machine has 33 GB
          free, and a leg's process is new. (Read on 2026-12-23:
          10,160 MB at the fifth pair, under the 11,300 to 11,900 of
          a creep at the earlier rates. The other four were not read,
          so a slower one is not excluded; the eighth leg's process
          is sampled from its start.) (Read on 2026-12-24: that leg
          ran in four processes, none with more than two pairs:
          9,378 then 10,071 MB, and 9,215 then 9,902. The climb
          slows with the process's age, and that it stops is not
          shown.)
        - **Before the averaged weights' match is read:** it plays
          the average at decay 0.998 (the lower KL at step 6,000:
          0.5534 against 0.5657). The probe's gap there is 0.1238
          nats, which the registration's map reads as +35 to +54
          Elo over the leg's own match.
      - **Read on 2026-12-21 at 18:52: the sixth leg's match.**
        - **The match at step 6,000 reads +32.2 ± 12.3 Elo** (437 of
          800 decisive games), from -4.3 (395 of 800) at step 5,000:
          the first reading above the reference. The forecast
          written before it said about +6, with one standard
          deviation of about 22
          (`training/metrics/forecast_20261221/`).
        - The KL from the players on each step's own games, in
          200-step means, reads 0.685, 0.664, 0.679, 0.653 and 0.674
          over steps 5,001 to 6,000.
        - The leg took 26.4 hours of steps at 88.3 ms a decision.
        - **The averaged weights' match plays since 18:49** (pause
          G), its checks passed. The run starts again after it.
          (It was cut at 19:11 and not read.)
      - **Read on 2026-12-23 at 01:59: the seventh leg's match.**
        - **The match at step 7,000 reads +48.0 ± 12.4 Elo** (455 of
          800 decisive games), against a forecast of about +45 with
          one standard deviation of about 17.
        - The KL from the players on each step's own games, in
          200-step means, reads 0.653, 0.657, 0.623, 0.603 and 0.620
          over steps 6,001 to 7,000.
        - The leg took 26.7 hours of steps at 87.8 ms a decision.
        - Five steps were taken twice, on 2026-12-21, after the tool
          stepped aside for the user: the losses are the same to the
          bit, the first such reading of the copies-in-queue mode in
          the run.
        - The averaged weights' match played from 01:59 to 03:14 and
          reads +102.6 ± 12.8. The run teaches again since 03:15.
      - **Read on 2026-12-24 at 10:48: the eighth leg's match.**
        - **The match at step 8,000 reads +107.4 ± 12.9 Elo** (520 of
          800 decisive games), the first played by the 0.998 average
          of the weights, against a forecast of about +108 with one
          standard deviation of about 15.
        - The KL from the players on each step's own games, in
          200-step means, reads 0.615, 0.598, 0.607, 0.587 and 0.568
          over steps 7,001 to 8,000. On the held-out games the
          average's fell from 0.517 to 0.487.
        - The leg took 26.5 hours of steps at 86.9 ms a decision, in
          30.2 of clock: the tool stepped aside for the user twice.
          The six steps it took again read the same losses to the bit.
        - The guard on the tool's host memory fired at step 8,000
          (item 15, change 11).
        - The run teaches again since 10:48.
      - **Read on 2026-12-25 at 20:12: the ninth leg's match.**
        - **The match at step 9,000 reads +113.1 ± 12.9 Elo** (526 of
          800 decisive games), against a forecast of about +116 with
          one standard deviation of about 14.
        - The KL from the players on each step's own games, in
          200-step means, reads 0.589, 0.555, 0.563, 0.558 and 0.553
          over steps 8,001 to 9,000. On the held-out games the
          average's fell from 0.487 to 0.463.
        - The leg took 29.3 hours of steps at 96.2 ms a decision, in
          32.1 of clock. Its 465 steps with the card short took 105.9,
          the others 87.8.
      - **Read on 2026-12-27 at 13:22: the tenth leg's match.**
        - **The match at step 10,000 reads +111.2 ± 12.9 Elo** (524 of
          800 decisive games), against a forecast of about +122 with
          one standard deviation of about 14.
        - The KL from the players on each step's own games, in
          200-step means, reads 0.545, 0.519, 0.536, 0.542 and 0.536
          over steps 9,001 to 10,000. On the held-out games the
          average's fell from 0.463 to 0.456.
        - The leg took 26.4 hours of steps at 91.2 ms a decision, in
          37.9 of clock: the tool stood aside for the user's programs
          7 hours 36 minutes.
        - One of the 31 steps computed again did not come out the same
          (9,551), so the run waits at each launch until its cause is
          mended (item 16, changes 6 and 7).

  Beyond round 1040 the simple loop's relaunch waits for the user's
  word.
- **The advancement choice is still a uniform pick with the options
  shown as the units they would become** (read 2026-12-18; the details
  are in `training/metrics/play_diagnosis_20261204/README.md`, "A later
  reading" and "The order of the options").
  - **Rounds 1028 to 1040** (1,326 self games, played by the networks
    of round 1027, widened, to round 1039;
    `advancement_choices_rounds_1028_1040.txt`): over 765 choices
    between two types the network's law averages 0.68 nats (a uniform
    pick: 0.69); over 266 among three, 1.09 (1.10). Round by round the
    same (`advancement_choices_by_round_1028_1040.txt`): round 1028,
    before any step on the new rows, and round 1040, after 12, read
    alike. Rounds 1026 and 1027, on the old rows, read 0.68 and 1.10.
  - **What it shows:** neither the new rows (the user's ruling on the
    fifth weakness, 0.39.0) nor the loop's 12 steps on them made the
    network prefer a type. **What it does not show:** whether the loop
    is slowly learning a preference (at 1e-5 a step the new column's
    weights moved at most about 4e-4 in 13 steps;
    `docs/simple_loop_prereg_20261117.md`, departure 13), nor whether
    one type would win more games.
  - **The few sure choices favour a type, not a place in the list**
    (`advancement_order_test.py` and `.txt`). The 12 choices of rounds
    1026 to 1040 under 0.35 nats all favour the type listed last, but
    with the list reversed at the source every type keeps its
    probability to within 8e-7, and nothing in the network reads an
    option's place: its law is a function of the set of options. The
    preference rides on the type's embedding, was already there at
    round 0, and grew surer mostly in rounds 0 to 608, before the
    choice was trained, through the training on other decisions. There
    is no encoding or mask bug; why those five types is not found.
  - **The larger network** is taught the players' picks of rounds 609
    to 1027, a uniform law as far as rounds 1026 and 1027 show, and its
    own games (step 7) start from it.
- **`tools/live_vs_rca.py` predates the rules of 2026-11-25** ("How it
  got here", the four fixes since round 609): a
  live series is not the network's play under its training rules until
  the tool stops the network's moves on a sighting and gives it its
  advancement choice.
- **The old entries under `wesnoth_runs`** (logs, smoke and match
  directories of 2026-10-28 to 2026-11-25, two files of about 1 GB, the
  worktrees' leftovers): nothing was deleted on 2026-12-04; a list was
  put to the user. On 2026-12-07 they said "Delete." of the two trial
  folders `audit_fixes_smoke` and `rows2_smoke` (3.3 GB), which are
  gone. The rest is as it was.
- **Zero or random for the pointer's new weights.** The user asked on
  2026-11-25 whether to randomise them. The answer recorded in
  `docs/audit_fixes_prereg_20261125.md` recommends zero (a weight's
  gradient does not depend on its own value, and Adam's step does not
  depend on the gradient's size), and the switch was made at zero, as
  built. The user has not answered back.
- **How the new weights are trained.** The user set it for discussion on
  2026-11-25, "if the night's training is clearly flawed or stalled". The
  design lists four options (`docs/input_facts_design_20261124.md`,
  "Training the new weights"). The night was not flawed: the match at
  round 560 read +157.4 ± 13.6, 0.7 standard errors under the baseline
  (+167.6 ± 6.1), and the sixteen rounds checked out. Nor is it stalled
  by the weights' reading: the new projection moved 4.6e-5 in sixteen
  rounds, the pace the whole network had in the loop's first sixteen
  (4.4e-5), where the loop's whole gain took a move of 4.6e-4
  (`docs/input_facts_prereg_20261125.md`, "The yardstick"). Whether the
  network comes to use the new numbers is not yet read; the audit's
  counts on a later network would say.
- **The audit's gaps that are left** (`docs/blindspot_audit_20261125.md`,
  "After the rulings"), one at a time:
  - the board's missing hex tokens, which the user was not sure how bad
    it is: a run would measure what it costs;
  - a check of the sighting stop against Wesnoth itself, which needs a
    replay export under fog and the user's agreement to launch Wesnoth
    (it is written from the engine's source and tested on hand-built
    boards);
  - letting the network plan an advancement for the enemy's turn, as the
    Plan Unit Advance modification lets a player;
  - the bounced recruit's hex, which CLAUDE.md's Principle 6 says the
    encoder shows and the code writes as 0.

  The audit's two chores are done (2026-12-16): its stale comments are
  corrected (0.48.10), and the fights' columns under the weapon specials
  are pinned by tests worked by hand, which found the columns right
  (0.48.11, `tests/test_fight_columns_specials.py`).
- **Resume the lean line, or leave it stopped.** It stopped in round 23's
  games on 2026-11-10 (departure 48; "How it got here"). Rounds 23 and 24
  with round 24's claim and argmax match would give departures 43 and 44
  their registered reading, for about 12 h of the desktop.
- **Adopt round 18, or a later round, as the reference.** The evidence is
  a local match of 12,800 decisive games (+105.7 ± 3.2), and the
  checkpoint is `C:\Users\momom2\wesnoth_runs\rounds_local\round_18\pi.pt`
  (SHA-256 c5796941...). Copies of rounds 3, 15, 16 and 18 are in
  `C:\Users\momom2\wesnoth_checkpoints_window\`.
- **The lean line's code and the stage-1 log commits were never merged.**
  Since 2026-11-20 they are the tags `archive/feature/lean-rounds` (5
  commits, the code the line ran, at 21862a0a) and
  `archive/feature/local-gpu-stage1` (ca21aaa1). The suite passed on the
  desktop at 21862a0a (2,258 passed, 139 skipped); CI has not run on it.
- **The loop's round size** stays 128 games, the user's number to revise
  (2026-11-17, `docs/simple_loop_prereg_20261117.md`). The options for
  the next training step after the policy-iteration rounds, the audit of
  2026-11-11 of what to take out of training and the user's rulings on
  it, which the simple loop answered, are in
  `docs/archive/status_next_step_20261111.md`, verbatim.
- **The run's code is pinned, and `main` does not reach it** (read
  2026-12-18). The chain (the teaching now, the larger network's own
  games after it) runs from the worktree
  `wesnoth_runs\worktrees\run-20261207`, detached at 3662605e (0.63.5)
  since 2026-12-27, 21:44 (8cdf1630, 0.63.1, from 14:34 that day;
  3babd82c, 0.60.7, from 2026-12-25, 22:08;
  e054acd3, 0.58.0, from 2026-12-23, 04:55;
  8727e953, 0.57.0, from 2026-12-21, 07:08;
  94794db3, 0.56.0, from 2026-12-20, 20:08;
  554355c3, 0.54.6, from 2026-12-19, 13:20;
  9bb85614, 0.54.0, from 06:49 that day; b4717c21, 0.53.3, from
  00:48; 698442d7, 0.52.7, before).
  Its launcher (`wesnoth_runs\tools\launch_chain_20261207.ps1`), which
  the restart task runs too, starts it there. A change merged into
  `main` reaches the run only when the run is stopped, the worktree is
  moved to the new commit and the chain is started again, and each such
  move is a numbered departure of `docs/large_network_prereg_20261204.md`,
  written before it. The run shares two things with the main checkout:
  its `.venv` (the chain's CPU tools) and the ROCm venv. A wheel
  installed in either reaches the run, so none is installed while it
  runs (CLAUDE.md, "Testing").
  - **Departure 12 moved it to b4717c21 (0.53.3) on 2026-12-19 at
    00:58,** at a stop between steps 4,210 and 4,211, before the fifth
    leg's match: less time between steps, the legs' matches served in
    turn, and one ride-out of a driver update for every runner. What
    the teaching computes does not change.
  - **Departure 13 moved it to 9bb85614 (0.54.0) on 2026-12-19 at
    06:49,** at a stop between steps 4,414 and 4,415 (the run went on
    at 07:06): the step reads the trunk's float16 weights from a copy,
    the dq kernel pads its bins, and the tool's readings of Windows
    are bounded. What the teaching computes does not change.
  - **Departure 14 moved it to 554355c3 (0.54.6) on 2026-12-19 at
    13:20,** at a stop between steps 4,622 and 4,623: the pass's
    forms without 14 card-to-card copies a time step (note 1). What
    the teaching computes does not change.
  - **Departure 15 moved it to 94794db3 (0.56.0) on 2026-12-20 at
    20:08,** at a stop between steps 5,200 and 5,201: two averages
    of the weights are kept and read every 200 steps. What is taught
    does not change.
  - **Departure 16 moved it to 8727e953 (0.57.0) on 2026-12-21 at
    07:08,** at a stop between steps 5,600 and 5,601: the legs'
    copies run in the kernels' queue, and the runtime waits at no
    copy and no launch. What is taught does not change.
  - **Item 17's change 2 moved it to e054acd3 (0.58.0) on 2026-12-23
    at 04:55,** at a stop between steps 7,051 and 7,052: the 0.998
    average of the weights plays the legs' matches. What is taught
    does not change. The move is one program's work now, outside any
    session (`scripts/move_pin.py`): it goes back to the old commit where
    the run ends before a step of the teaching on the new one, or before a
    round's games, pass and step.
  - **Item 18 moved it to 3babd82c (0.60.7) on 2026-12-25 at 22:08,** at the
    stop of the trial round, and **departure 23 to 8cdf1630 (0.63.1) on
    2026-12-27 at 14:34,** with the mend of the tables' gradient and what the
    own games take from items 20 to 22. **Departure 24 to 3662605e (0.63.5)
    that day at 21:44,** from step 10,274. What is taught does not change.
- **The Rust wheel:** both venvs hold the same phase-44 wheel (one
  binary, dated 2026-12-07), built from the source that `main` and the
  run's worktree both hold (the same source hash).
- **An outside yardstick past the default AI.** At 96.8% the default AI
  cannot track further progress. A stronger opponent or a handicap is the
  user's to choose.
- **`main` is pushed as work lands** (the user's ruling of 2026-12-07: a
  branch that is ready is merged and `main` pushed without asking). On
  2026-12-18 `main` and `origin/main` are the same commit.
- **Branches and worktrees.** `main` is the only lasting branch, here and
  on GitHub. Topic branches live in worktrees of their own while their
  work lasts, and the run has its own (above).
  - On 2026-11-20, on the user's word ("So the repo is clean."), every
    branch `main` held was deleted, and the five branches `main` did not
    hold were tagged and the tags pushed before they were deleted:
    `archive/feature/lean-rounds`, `archive/feature/fixed-step-rounds`,
    `archive/feature/local-gpu-stage1`, `archive/feature/int8-linear` (6
    commits) and `archive/feature/async-replies` (4). Where this file
    names one of those branches, the tag of that name holds it;
    `git worktree add <folder> archive/<name>` brings its files back.
    There are 28 `archive/*` tags in all on 2026-12-18
    (`git tag -l 'archive/*'`).
  - The log files the removed folders held untracked are in
    `C:\Users\momom2\wesnoth_runs\worktree_leftovers`.
  - This item, "`main` is pushed as work lands", "The run's code is
    pinned" and "The Rust wheel" replace three items of 2026-11-19 and
    2026-11-20 (the desktop's wheel and the run on `main`'s code, the
    push of 2026-11-19, one branch and one folder). Those are in
    `docs/archive/status_one_branch_20261120.md`, verbatim.

## Standing measured facts (from before the rounds)

- **Memory:** within `own2`, 64 slots against 0 reads +13.0 ± 12.3.
  - In `parity3` the 64 slots cost 105 Elo. A stronger end_turn offset
    recovered 65 of it. The rest was the memory continuing its own
    history's patterns, the causal confusion of history-conditioned
    imitation.
  - Training on its own games removed that cost
    (`docs/memory_own_round2_prereg_20261011.md`).
- **The end_turn logit offset −1.5** is worth about +229 Elo at decode
  (`docs/endturn_rule_prereg_20260919.md`).
- **No cheap turn grader passes**: within-position correlation against
  playout truth is 0.22-0.53 (`docs/turn_value_prereg_20260925.md`).
- **Turn-level gaps exist:** 7 of 60 holdout positions have a sampled turn
  better by at least 0.25 (`docs/turn_gap_ref_prereg_20260921.md`).
- **Search:** Gumbel-MCTS-32 over atomic actions lost to argmax by −124 ±
  58 (`docs/raw_argmax_control_20260904.md`). Every search and playout
  runs on the true state, so a search used in play needs a belief model
  (`docs/hidden_information_20260926.md`). Common random numbers across
  branches were measured dead.

## The simulator

- The Rust core (`rust/wesnoth_core`, phase 44) is the state of record. It
  answers every rule: commands, events, combat, reach, vision,
  observation and encoding.
- Game records are format 9. Formats 4 to 9 each mark a change of rule,
  most of them one brought into line with the engine, and an earlier
  record rebuilds under the rule it was played with
  (`tools/game_record.py`, "Formats").
- It was certified against the retired Python applier on 14,376 of 14,376
  replays.
- **The human corpus rebuilds at the current core** (2026-12-16, phase
  44): `tools/diff_replay.py` over the 17,019 replays of the imitation
  corpus finds no divergence, command by command. With `--jobs 4`
  (since 0.48.0) the sweep takes under 7 minutes on the desktop at Idle
  priority, so it can follow each change to the core's rules. The sweeps
  on record before it ran on boxes, on earlier phases of the core
  (`docs/box_specs.md`, `docs/rust_port_plan.md`).
  - The sweep's one warning is a known gap. On `around_mini`, side 2
    starts with a Tentacle whose movement costs the scenario changes, and
    the core drops that effect (`rust/wesnoth_core/src/effects.rs`,
    `movement_costs`). Three replays of the corpus play that scenario. It
    has been out of the scenario pool since 2026-07-14, on the user's
    word, for that unit.
- The engine checks it:
  - the scenario-init oracle, 28 of 28 scenarios;
  - the hidden-units oracle, 54 of 54 positions;
  - live games against the default AI, mirrored from the engine's log on
    the patched 1.18.8 (`tools/wesnoth_build/`). In the 100 games of
    2026-11-19 the boards agreed at every decision of the 94 finished
    games, on all 21 Ladder maps, and one stopped game found the
    simulator's one defect of the series (a dead unit's id left in the
    uncovered list).
- `OBSERVATION_EPOCH` is 15 and `CORPUS_VERSION` 5.

## Compute

| | desktop (RX 6600) | a 4090 box |
|---|---|---|
| self-play generation | about 470-570 decisions a second (about 3,450 games an hour in rounds 18-19, about 490 decisions a game) | about 2,900 decisions a second |
| a training step of `own2` | about 150 positions a second (fp16, HIP kernels) | about 1,480 |
| an 800-decisive-game match | about 15 min | about 17 min |

Sources: `docs/local_machine_use_20261029.md` and `docs/box_specs.md`.

- **The desktop** is free to use at any time; the user says when they want
  the GPU.
- **A box** costs about $0.42-0.58 an hour. The Vast balance read $81.18 on
  2026-10-22, and the budget is about $100 (user, 2026-10-09).
