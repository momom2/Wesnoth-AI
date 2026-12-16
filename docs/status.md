# Project status

The project's current state. CLAUDE.md holds only instructions and points
here. Update this file on `main` when a result lands. When a block is
superseded, move it verbatim to `docs/archive/` and index it there.
Earlier status logs: `docs/archive/claude_md_20261109.md` (CLAUDE.md's
"Current status", 2026-10-08 to 2026-10-21) and the files listed in
`docs/archive/README.md`.

Last updated 2026-12-16.

## Now (2026-12-16)

The sections below are the record, oldest first within each. This is
where things stand.

- **What trains:** the larger network (1024 wide, 12 layers, 160 million
  parameters), taught on the stored games of the small loop's rounds 609
  to 1027, in legs of 1,000 steps with a match after each as a reading
  (`docs/large_network_prereg_20261204.md`; "Open" below holds its log).
  Nothing ends the teaching (the user, 2026-12-08); its own games follow
  when the stored games are used up.
  - It has taken 2,393 steps. Against the reference, sampling, it read
    -750.7 ± 54.0 Elo after 1,000 steps and -258.6 ± 15.8 after 2,000.
  - **It is stopped since 2026-12-16, 00:39.** A test faulted the card,
    and the card's compute side is down until the machine restarts. The
    run starts again by itself at the user's sign-in after a restart.
- **The small loop** is stopped at round 1040, on the user's word. Its
  last two matches average +204.8 Elo against the reference, which is the
  level of the series before them (+195.6; the difference is within
  ± 10.6).
- **The reference player** is unchanged: `own2`
  (`configs/reference_player.json`). Nothing has been adopted since.
- **The card's fault of October is reproduced and has a fix in the code**
  (0.47.15): it needs copies between the host and the card that are not
  waited for. A test that cannot fault is registered to check how, and
  the teaching without the wait at each launch (about a fifth less time
  a step) is built and waits for that test and the user's yes
  (departure 11).
- **Waiting for the user:** a restart of the machine; a yes or no to
  departure 11 once the test has run; the files, checkpoints and history
  that earlier rulings keep, and the design questions listed under "Open".

## In one paragraph

Self-play now beats the reference. The policy-iteration rounds, run on the
desktop's RX 6600 from 2026-10-29, took `own2` through 18 adopted rounds.
At `own2`'s own decode, round 18 beats `own2` by +105.7 ± 3.2 Elo, and
paired on the same seeds it leads round 16 by 3.2 SE. Nothing has been
adopted as the new reference yet: that is the user's call. From
2026-11-10 03:03 the line ran lean (departures 43-47): each step is
adopted unread, and evaluation falls from about 32% of a round to about
11% (42% to 18% counting the held-out games). **The line is stopped**
(departure 48). It ended on 2026-11-10 22:29:53 in round 23's games, and
round 22 is its last finished round. Rounds 19-22 were adopted unread;
the 3,200-game claim and argmax match that judge them were due at round
24 and have not been played. One match since reads round 22 level with
round 18 at the reference's decode (+114.7 ± 6.5 against +105.7 ± 3.2;
+1.2 SE paired). The trunk has never trained in a round: the
KL search sizes a full-network step on a few game-sides where the memory
diverges ("What the numbers do not show"). A match on 2026-11-11 shows
that this sizing is what blocks it. At 8 times that size the full-network
step gains +52.5 ± 6.2 Elo over `own2` at T=1, and added to the
heads-only step it reads +88.2 ± 6.3 against the heads' +34.6 ± 6.2 ("A
larger full-network step", under Measured). No round does this yet.

**A simpler loop replaces the rounds** (2026-11-17). The user ruled on ten
of the rounds' mechanisms one by one and said "Launch training."
(`docs/simple_loop_prereg_20261117.md`). A round is now 128 games and one
Adam step on the whole network: the weight is the result less the logged
value estimate, the memory's gradient runs over the whole game, the value
head trains on the result, and 20% of the games are against a past self.
It starts from round 22's network at a learning rate of 1e-5. A match
every 16 rounds reads it against `own2`, the candidate sampling. **Its
registered verdict is "the loop trains"** (2026-11-19): the matches at
rounds 128, 144 and 160 average +120.7 ± 7.5 Elo against +39.2 ± 12.4 at
the start, a difference of +81.5 ± 14.5, 5.6 standard errors against the
registered 3. It is not an adoption claim: the candidate samples while
the reference plays its pinned decode. The run goes on, and since
2026-11-20 it plays from the main checkout (the loop's code is in `main`
since 0.34.0). Since the verdict the level has stepped up and held: the
seven matches of rounds 128 to 224 average +115.4 ± 4.9 and the fifteen
of rounds 240 to 464 average +152.5 ± 3.5 (to 2026-11-23). A line through
the twenty-two from round 128 rises 0.14 ± 0.03 Elo a round; within
rounds 240 to 464 no rise is read (0.02 ± 0.05). Round 464 is the last at
λ = 1.

**The loop's network at the reference's own decode** (2026-11-20,
`docs/loop_pure_match_prereg_20261120.md`). Round 208's network reads
+152.2 ± 13.5 Elo over `own2` in a PURE match of 800 decisive games:
+37.5 ± 15.0 over the start network's +114.7 at that decode, 2.5
standard errors against a registered 3, so no change is read. It leans
to a gain. Nothing is adopted.

**The value estimate was measured** (2026-11-20,
`docs/value_reliability_prereg_20261120.md`), before any weight that
leans on it (λ under 1) is tried. It accounts for 45% of the result's
spread, 2% in a game's first tenth and 89% in its last. It is exact at
the ends, optimistic by about 0.1 in the middle and overconfident in a
game's first third (slope 0.77 ± 0.03), where it fails the registered
rule narrowly. It reads the same in rounds 1 to 32 as in rounds 177 to
208. Today's weight spends half its power on the first three tenths of a
game's decisions.

**Why it errs** (2026-11-21 and 2026-11-23, the same document's two
follow-ups). The value head was fitted on human games' results and read
frozen until this loop, and Adam moves a weight by the learning rate a
step at most. No fault was found in the training code. In rounds 177 to
208 its optimism followed the enemy's faction (+0.20 against Undead,
+0.17 against Northerners), it carried an enemy unit that had gone out
of sight at three quarters of its worth, and its opening prior was too
strong (the result moves 0.54 to 0.66 for each 1 of the estimate at a
game's first decision). It is not blind to hidden enemies. In five of
seven windows it also rises over a side's own turn and falls back across
the enemy's, by up to 0.04. Over all decisions the optimism has fallen
from +0.078 (rounds 177 to 208) to +0.027 (rounds 393 to 424). The user
keeps one learning rate for the whole network (2026-11-21), declined a
one-off refit of the head and proposed continuing at λ = 0.99
(2026-11-23). Read on the logs, that weight has 0.30 to 0.32 of today's
mean square, the result being a third of what the present estimate is
compared with.

**The loop runs at λ = 0.99 since round 465** (2026-11-23 23:58, the
user: "Alright, do it.";
`docs/lambda_prereg_20261123.md`, departure 9 of the simple loop's
registration). The policy's weight becomes generalised advantage
estimation's, fading by the decision; the value head still trains on the
result, and the learning rate and the optimizer's state are unchanged.
The code is in `main` since 0.35.0 (`--lam` on the pass and the runner, 1
by default). The run switched after its match at round 464, and its
command now carries `--lam 0.99`. Round 465 checked out: its weights'
mean square is 0.33 of what the same round reads at λ = 1 (0.3 expected),
and its replay is inside the exact check. The first four matches at 0.99
read +139.8 ± 13.3, +178.1 ± 13.9, +164.9 ± 13.7 and +175.8 ± 13.9
(rounds 480 to 528, to 2026-11-24). They average +164.7 ± 6.8: +12.2 ±
7.7 against the block before the switch, 1.6 standard errors above, which
is no gain read. The early-loss criterion, first read at round 528, is
not met. The value estimate, read again on rounds 497 to 528, is as
before the switch: optimistic by +0.032 ± 0.003 over all decisions
(+0.030 in rounds 433 to 464), with a rise of +0.019 over a side's own
turn that the enemy's turn takes back. The match at round 544 read
+179.2 ± 13.9, and the reading closes there, since the inputs and the
legal actions change at round 545 (next paragraphs): the five matches
average +167.6 ± 6.1, +15.1 ± 7.1 against the fifteen of rounds 240 to
464 (+152.5 ± 3.5), 2.1 standard errors above. The registered verdict
asked for fifteen matches and cannot be read. No run at λ = 1 played
beside it, so the 15 Elo are not shown to come from λ. λ stays at 0.99.

**What the network is not shown of a unit and of a fight** (2026-11-24,
`docs/input_facts_design_20261124.md`). The user watched a game of round
503's network and asked what the network sees. The simulator's rules
checked out: over 11,622 positions the zone-of-control flags are those of
the visible enemies of level 1 or more. But a unit's row holds no level
and no defence, the network sees no number of a fight before it attacks,
and the weapon is scored without the target. Measured on 24 games of
round 513's network, its most likely weapon is beaten by another in 1.0%
of the attacks by a two-weapon unit, and 3.6% of attacks go into a
resistance of 40% or more. The user ruled: "for sure the network needs
that information". The design adds what the sidebar and the attack dialog
show as columns of the unit's row, every new weight starting at zero.

**The user approved it on 2026-11-24, with the attack from a distance
removed** ("Alright, remove attack from a distance. For the rest
approved."), and asked for training to go on with it at once: "No
special learning rate [...] maybe we'll reconsider tomorrow if the
night's training is clearly flawed or stalled."
(`docs/input_facts_prereg_20261125.md`, departure 10 of the simple loop.)
- **In `main` since 0.36.0** (merged 2026-11-25 on the user's word, "Yes,
  merge", after 32 rounds on it). The run executed from the branch's
  worktree (`C:\Users\momom2\wesnoth_worktrees\input-facts`, at
  2a523b56, the code that was merged) through round 608.
- **A unit attacks only an enemy on a hex that touches its own.** The
  simulator no longer moves a unit before its attack. The reference at
  its pinned decode ordered no such attack in 1,660, so the yardstick
  plays as before.
- **The network reads 232 more numbers of each unit:** its level, its
  defence where it stands and by terrain, its movement costs, and for a
  unit that can attack the numbers of each fight it can start (damage of
  a hit, strikes, chance to hit, for both sides). They go through a
  projection of their own that starts at zero, so the network at the
  switch is round 544's network to the last bit.
- **The weapon's score reading the target** (the design's Part 3) was
  not part of it. It is in the run since round 609 ("The audit's fixes"
  below).
- **The time of day** was already in the input, globally and per hex
  (the user asked on 2026-11-24): the registration lists where.
- **The first 32 rounds** (545 to 576, to 2026-11-25 11:41): every
  round's exact check holds (6.8e-6 to 7.8e-6), with no warning. The
  matches at rounds 560 and 576 read +157.4 ± 13.6 and +179.2 ± 13.9
  (570 and 590 of 800). They average +168.3 ± 9.7 against the baseline
  of +167.6 ± 6.1: no change read, and the "clearly flawed" criterion
  is not met and is spent. Rounds 561 to 576 took 7% longer than the
  sixteen before (18.8 minutes), not explained. The match at round 592
  read +173.6 ± 13.8 (585): the three average +170.1 ± 8.0, +2.5 ± 10.0
  against the baseline. Round 590's pass took 45 minutes instead of 15,
  slowed by a test run on the desktop and another job on the machine;
  the suite runs in CI from here.
- **The reading closed at round 608 with four matches of the eight: no
  change read.** The match at round 608 read +161.7 ± 13.6 (574). The
  four average +168.0 ± 6.9, +0.4 ± 9.2 against the baseline. The
  verdict was registered after the match at round 672; the switch to the
  audit's fixes at round 609 closed the reading early, as their
  registration said it would.
- **The audit's fixes are in the run since round 609** (2026-11-25
  22:49; `docs/audit_fixes_prereg_20261125.md`, departure 11 of the
  simple loop; the user's rulings of 2026-11-25). Four changes at once:
  - a move under fog stops where it brings an enemy into view;
  - a game is set up as two Random picks, so the enemy's faction starts
    at the era's six and is narrowed by each unit seen;
  - the weapon's score reads its target, through a pointer whose keys
    started at zero;
  - a unit that levels up on its own side's turn with several types to
    become is the side's to choose, among rows built like a recruit's.

  The run executed from the worktree of `feature/advancement-choice`
  (`C:\Users\momom2\wesnoth_worktrees\advancement`, at bec71da6) until
  its stop of 2026-12-01; since 2026-12-03 it plays from the main
  checkout (departure 12 of the loop's registration). Both venvs
  hold the core of phase 42. **Both branches are in `main` since
  2026-11-26** (on the user's word, "Commit, merge and push."):
  `feature/audit-fixes` at 0.37.0 and `feature/advancement-choice` at
  0.38.0. `main`'s code is the run's, the version line apart, and its
  source, its adapter and the installed core are all of phase 42. The
  run's records keep `code_version` 0.36.2, the version the branch was
  cut at.
  - **The switch match:** round 608's network read +161.7 ± 13.6 on the
    old code and +183.7 ± 14.0 on the new, so D0 = +22.0 ± 19.5 where
    the kill criterion asked for under −60. The matches do not chain
    across the switch: both players' rules changed.
  - **The GPU checks passed:** a round of the real tools replays within
    the exact check (6.9e-6); the inference server computes the pointer's
    term (its logged probabilities match a recomputation with the term to
    0.0007 and without it to 0.32, on a copy with keys far from zero);
    Adam's state carries (the keys' first step moves each by 1e-5 and no
    query).
  - **Round 609 checks out:** exact check 7.3e-6; the games keep their
    shape (20.2 turns, every game decided, no turn ended for a side);
    125 advancements chosen in 128 games, 54% a type other than the
    first. The value head read that round's games worse (cross-entropy
    0.511 where rounds 545 to 608 read 0.33 to 0.48), and round 610 is
    back at 0.385: not a new level.
  - **The first match from the switch, after round 624: +161.7 ± 13.6**
    (574 of 800, 2026-11-26 04:10). It is one match of the eight; nothing
    decides yet. The count is round 608's by coincidence (another
    network, other games, checked seed by seed).
  - **The second, after round 640: +212.0 ± 14.6** (618 of 800,
    2026-11-26 09:29), the highest of the run's 42 matches. It is one
    match: with the first it reads +186.9 ± 10.0, which is the switch
    match's reading of round 608's network (+183.7 ± 14.0). Sixteen
    rounds are not expected to add 50 Elo, so it is read as one match low
    and one high until the next ones say otherwise. Rounds 625 to 640
    check out (exact check 7.4e-6 to 8.3e-6; value head's cross-entropy
    0.403 ± 0.004).
  - **The third, after round 656: +207.1 ± 14.5** (614 of 800,
    2026-11-26 14:59). It stands with the second, not between the first
    two. The three read +193.6 ± 8.2, +9.9 ± 16.2 over the switch match:
    no change read by that comparison. The second and third average
    +209.6 ± 10.3, 1.5 standard errors over the switch match; no match
    of the run had read over +184 before round 640. Rounds 641 to 656
    check out (exact check 7.5e-6 to 9.0e-6; value head's cross-entropy
    0.397 ± 0.007).
  - **The fourth, after round 672: +199.9 ± 14.4** (608 of 800,
    2026-11-26 20:26). The four average +195.2 ± 7.1, the first half of
    the registered comparison: the verdict asks whether matches 5 to 8
    read more than 19.6 under it. The last three read +206.4 ± 8.4,
    +22.7 ± 16.3 over the switch match (1.4 standard errors): it leans
    to a gain since the switch and does not establish one, and the
    switch match's own standard error is what limits it. Rounds 657 to
    672 check out (exact check 7.5e-6 to 8.4e-6; value head's
    cross-entropy 0.399 ± 0.007). The weapon head's group, which holds
    the pointer, takes larger steps than before (0.0018 against 0.0013),
    and the pointer's keys stand at 8.2e-5.
  - **The fifth, after round 688: +220.8 ± 14.8** (625 of 800,
    2026-11-27 02:00), the highest of the run's 45 matches and the first
    of the four the verdict sets against +195.2 ± 7.1. For "the loop
    loses strength", matches 6 to 8 would have to average under +160.5.
    Since the switch: the five average +200.3 ± 6.4 (+16.6 ± 15.4 over
    the switch match), the four after the first +210.0 ± 7.3 (+26.3 ±
    15.8, 1.7 standard errors), and a line through the switch match and
    the five rises 0.54 ± 0.21 Elo a round. A gain since the switch is
    likelier than at match 4 and still under 3 standard errors on every
    reading; none of these comparisons was registered. Rounds 673 to 688
    check out (exact check 7.5e-6 to 8.5e-6; value head's cross-entropy
    0.391 ± 0.007).
  - **The sixth, after round 704: +218.3 ± 14.8** (623 of 800,
    2026-11-27 07:41), the run's second highest after the fifth. For
    "the loop loses strength", matches 7 and 8 would have to average
    under +131.7. Since the switch: the six average +203.3 ± 5.9 (+19.6
    ± 15.2 over the switch match), the five after the first +211.6 ± 6.5
    (+27.9 ± 15.5, 1.8 standard errors), and a line through the switch
    match and the six rises 0.48 ± 0.17 Elo a round (2.8 standard
    errors). None reaches 3, and none was registered.
  - **The seventh, after round 720: +209.6 ± 14.6** (616 of 800,
    2026-11-27 13:11). One match is left before the verdict, and "the
    loop loses strength" would need it under +53.8. **Since round 640
    the matches sit on one level, not on a rise:** the six from round
    640 average +211.3 ± 6.0 and a line through them is flat (+0.07 ±
    0.22 Elo a round). That level is +27.6 ± 15.2 over the switch match
    (1.8 standard errors). If there was a gain, it came in the first 32
    rounds on the new rules. Rounds 705 to 720 check out (exact check
    8.2e-6 to 9.4e-6; value head's cross-entropy 0.394 ± 0.005), and the
    update's norm has levelled off at 0.0092.
  - **The verdict (round 736, 2026-11-27 18:54): the loop does not lose
    strength under the new rules, and no change is read between the two
    halves.** Match 8 read +171.4 ± 13.8 (583 of 800), a low one. The
    second half (matches 5 to 8) averages +205.0 ± 7.3, the first +195.2
    ± 7.1: +9.8 ± 10.2, where "loses strength" asked for under −19.6.
    All eight average +200.1 ± 5.1, +16.4 ± 14.9 over the switch match:
    a gain since the switch is not established. Match 8 undid two
    readings recorded earlier (a rise at match 5, a level of +211 at
    match 7); eight matches of 800 games tell apart about 20 Elo between
    halves and nothing finer. Rounds 721 to 736 check out (exact check
    8.5e-6 to 9.4e-6); the value head's gradient is the largest of any
    span since the switch (46.7 against 29 to 42) and its cross-entropy
    reads 0.407 ± 0.007.
  - **After the verdict, round 752: +183.7 ± 14.0** (594 of 800,
    2026-11-28 00:26), the second low match in a row. It is −21.9 ± 15.1
    against the level of rounds 640 to 736 (+205.6 ± 5.5), the first of
    the matches the number fixed on 2026-11-27 will pool. No kill
    criterion is met. Rounds 737 to 752 check out (exact check 8.8e-6 to
    9.7e-6; value head's cross-entropy 0.395 ± 0.008); the update's norm
    is at its highest (0.0094).
  - **Against its own selves of the new rules the current network has
    lost more than it has won** (read 2026-11-28 from the rounds' games
    against a past self, not registered): 134 of 312 over twelve rounds,
    42.9% ± 2.8, where the same kind of game read 52 to 53% before the
    switch. It holds against a self a few rounds older, so if real it is
    not a loss of strength but something in how such a game is played.
    The self games are symmetric (49.7% for either player). Cause not
    established. A number is fixed before its games exist: the same
    share over the rounds from 753 on, against one half
    (`docs/audit_fixes_prereg_20261125.md`).
  - **Round 768: +195.2 ± 14.3** (604 of 800, 2026-11-28 06:02). The
    two numbers fixed before their data, so far: the matches from round
    752 on average +189.5 ± 10.0, −16.1 ± 11.4 against rounds 640 to
    736; against past selves from round 624 on, the rounds from 753 on
    read 52 of 104, one half exactly. Rounds 753 to 768 check out (exact
    check 8.4e-6 to 9.7e-6; value head's cross-entropy 0.390 ± 0.006),
    and the update's norm has come back down to 0.0083.
  - **Where the run stands on 2026-11-30 (round 928): no change in
    strength in 300 rounds on the new rules.** This bullet supersedes
    the match-by-match readings above it.
    - The twenty matches of rounds 624 to 928 average +195.6 ± 3.2
      against the reference, and a line through them is flat (−0.01 ±
      0.03 Elo a round). They scatter by 15.4 Elo where a match's own
      standard error is 14.3: one constant level. The rise read at
      match 5 and the level of +211 read at match 7 were that scatter.
    - Against the switch match (+183.7 ± 14.0) the twenty read +11.9 ±
      14.4: neither a gain nor a loss from the four fixes is
      established.
    - The number fixed on 2026-11-27: the eleven matches of rounds 752
      to 912 average +191.2 ± 4.3, 14.4 ± 7.0 under the seven of rounds
      640 to 736 (2.1 standard errors; 1.9 with the match at round 928,
      which landed two minutes after the user's return).
    - The number fixed on 2026-11-28: against its selves from round 624
      on, the current network won 740 of 1,456 games over rounds 753 to
      928, 50.8% ± 1.3. It does not lose to them (the 42.9% was chance)
      and it does not beat them, where the same games read 52 to 53%
      before the switch.
    - Rounds 769 to 928 check out: exact check 7.3e-6 to 9.5e-6, no
      warning, no stop. The update's norm rose to 0.0094 at round 752
      and has come back to 0.0072; the value head's cross-entropy stays
      at 0.40.
    - The matches of rounds 784 to 928 were entered on 2026-11-30: the
      session that watches was not woken for two days. The run itself
      needed nothing.
    - **Round 944: +204.7 ± 14.5** (612 of 800, 2026-11-30 17:13). With
      it the twenty-one matches average +196.0 ± 3.1, still flat
      (−0.003 ± 0.032 Elo a round). The first fixed number reads −12.1
      ± 6.8 (1.8 standard errors), and the second 822 of 1,612, 51.0% ±
      1.2. Rounds 929 to 944 check out (exact check 7.5e-6 to 8.8e-6,
      value head's cross-entropy 0.410 ± 0.007); the update's norm is
      rising again, from 0.0072 to 0.0080 over the span, unexplained.
    - **Round 960: +181.4 ± 14.0** (592 of 800, 2026-11-30 22:45),
      inside the scatter. The twenty-two matches average +195.4 ± 3.0,
      flat (−0.014 ± 0.030 Elo a round). The first fixed number reads
      −12.9 ± 6.7 (1.9 standard errors), the second 845 of 1,664, 50.8%
      ± 1.2. Rounds 945 to 960 check out (exact check 7.9e-6 to 8.7e-6,
      value head's cross-entropy 0.404 ± 0.007). The update's norm
      reached 0.0087, and the value head's step makes most of the rise
      (0.0020 at rounds 913 to 928, 0.0041 at 945 to 960) though its
      gradient grew by a quarter only. One reading at round 960: the
      value head's successive rounds agree a little in direction
      (+0.055, the trunk's +0.001); no earlier reading exists to set it
      against.
    - **Round 976: +198.7 ± 14.3** (607 of 800, 2026-12-01 04:03). The
      twenty-three matches average +195.5 ± 3.0, flat (−0.009 ± 0.028
      Elo a round). The first fixed number reads −12.5 ± 6.6 (1.9
      standard errors), the second 927 of 1,820, 50.9% ± 1.2. Rounds
      961 to 976 check out (exact check 7.8e-6 to 8.8e-6, value head's
      cross-entropy 0.407 ± 0.009), and the update's norm has turned
      down to 0.0077.
    - **Round 992: +197.6 ± 14.3** (606 of 800, 2026-12-01 09:23). The
      twenty-four matches average +195.6 ± 2.9, flat (−0.007 ± 0.026
      Elo a round). The first fixed number reads −12.2 ± 6.5 (1.9
      standard errors), the second 979 of 1,950, 50.2% ± 1.1. Rounds
      977 to 992 check out (exact check 7.9e-6 to 9.0e-6, value head's
      cross-entropy 0.404 ± 0.008); the update's norm is 0.0078.
    - **Round 1008: +188.3 ± 14.1** (598 of 800, 2026-12-04 03:41), the
      first match played from the main checkout. The twenty-five
      matches average +195.3 ± 2.9, flat (−0.010 ± 0.025 Elo a round).
      The first fixed number reads −12.5 ± 6.5 (1.9 standard errors),
      the second 1,081 of 2,132, 50.7% ± 1.1. Rounds 993 to 1008 check
      out (exact check 7.4e-6 to 8.4e-6, value head's cross-entropy
      0.402 ± 0.009); the update's norm is 0.0074.
    - **Round 1024: +203.5 ± 14.4** (611 of 800, 2026-12-04 09:08). The
      twenty-six matches average +195.6 ± 2.8, flat (−0.004 ± 0.023 Elo
      a round). The first fixed number reads −12.0 ± 6.4 (1.9 standard
      errors), the second 1,170 of 2,288, 51.1% ± 1.0. Rounds 1009 to
      1024 check out (exact check 7.7e-6 to 8.7e-6); the value head's
      cross-entropy is 0.384 ± 0.007, the lowest of the twenty-six
      spans since the switch and not read as a change; the update's
      norm is 0.0074.
    - **No gain, and perhaps a small loss that these readings cannot
      settle** (read at round 992, found by looking). Against its
      selves of the new rules 97 or more rounds older the current
      network won 511 of 1,066 games (47.9% ± 1.5), about 14 Elo under
      even: the sign and the size of the first fixed number, on other
      games. That number's standard error cannot fall under 5.5 Elo
      (its seven early matches), so it cannot settle a gap of 12. At
      round 1008 the same split reads 585 of 1,196 (48.9% ± 1.4), about
      8 Elo under even, and at round 1024, 629 of 1,274 (49.4% ± 1.4),
      about 4 under.
  - **The value head is still pushed one way, at the pace the learning
    rate allows** (read 2026-12-01, not registered;
    `docs/audit_fixes_prereg_20261125.md`, "The value head is still
    pushed one way"). It repeats on rounds 464 to 976 what was read on
    rounds 0 to 208.
    - Over sixteen rounds the value head moves nearly in a straight
      line (0.89 to 0.97, where 1 is straight), and the trunk as
      unrelated rounds would (0.59). Its weights move half to one
      learning rate a round; the trunk's 0.15 to 0.19.
    - From round 464 to round 976 its first layer went 85% as far as a
      straight line would have taken it, 6.5% of its norm.
    - It does not say where the value head is sent (a fixed place far
      off, or one that moves with the play), nor what the lag costs in
      games. The cross-entropy does not show it.
    - The update's latest rise (rounds 929 to 960) is this pace
      doubling. My guess that the pace follows how much the rounds'
      gradients agree is rejected: the agreement rose from round 960 to
      976 while the step fell by nearly half.
    - Rounds 977 to 992 read less straight: 0.75, the lowest of nine
      spans and still above the trunk's 0.59, at half a learning rate a
      weight a round. Rounds 993 to 1008 read 0.92 and rounds 1009 to
      1024 read 0.84, at the same pace. Two of the last three spans are
      under every one of the eight before (0.89 to 0.97): the push may
      be weakening since round 976, and three spans do not settle it.
      (At round 1008 I wrote "a swing of one span, not the push
      weakening"; one span could not say that.)
  - **The attacks on round 736's network** (the registration's
    measurement 5; 24 games on the seeds of round 513's count, 2,654
    attacks). The policy's most likely weapon is beaten by another in
    0.8% of the attacks of a unit with two weapons (1.0% on round 513's
    network), and 2.4% of attacks go into a resistance of 40% or more
    (3.6%). Neither is read as a change: the weapon's choice was right
    in 99 attacks of 100 before the pointer and still is, and the case
    the pointer was built for (several enemies next to the unit, with
    different best weapons) is 68 attacks of the 2,654.
  - **A defect in `main` from 0.38.0 to 0.38.17, found by that count: a
    game played without the inference server stopped when a unit waited
    for its advancement.** The masks built in Python offered ordinary
    orders and none of the options, and the simulator refuses those.
    The run was not touched: its games are served the core's masks, and
    its logs held no refusal in 22,784 games. Fixed by
    `fix/inprocess-advance-mask` (b3f9bb12, CI green), merged at 0.38.18
    on the user's word (2026-12-01).
  - **The update grew, and most of it is the value head** (rounds
    689 to 704). The update's norm went from 0.0076 at round 681 to
    0.0092 at round 704 on a gradient of the same norm; the value head's
    step went from 0.0034 to 0.0052. Its cross-entropy has not moved
    (0.400 ± 0.005) and the exact check holds (8.0e-6 to 9.3e-6). What
    the head is being pushed toward is not established.
  - **The value estimate since the switch** (read 2026-11-27, not
    registered; `where_optimism.py` on rounds 609 to 704). Its overall
    optimism has not grown (+0.013 to +0.032, against +0.030 before).
  - **The value estimate is too low over the opening, and has been
    falling there since about round 250** (corrected 2026-11-27; the
    first write-up gave it to the switch, wrongly). At the first
    decision of a side's third turn it reads 0.17 under the results in
    rounds 673 to 704; it read +0.03 over them at rounds 177 to 208,
    −0.10 at 393 to 424, −0.14 just before the switch. Turns 2 to 8
    follow, and the gap is back near zero by the ninth turn.
    - It is not the enemy's faction being unknown, the cause first
      proposed: by its fourth turn a side can name the faction in 95% of
      positions and the pessimism is there all the same
      (`early_faction.py`, 1,365 replayed games on each side of the
      switch).
    - The estimate reads an early sighting of the enemy as worse than it
      turns out: where a side has named the faction by its second turn
      it is 0.31 under the results, against 0.07 where it has not.
    - The cause is not established, and what it costs in play is not
      measured.
  - **The run goes on after the verdict** (the user, 2026-11-27: "I'll be
    back in two days. Let's see it keep training until then."). It has
    no round limit and holds the machine awake. Each match is recorded
    as before. One number was written before its matches exist: the mean
    of the matches from round 752 on, less that of rounds 640 to 736
    (`docs/audit_fixes_prereg_20261125.md`, "After the verdict"). A
    silent death is relaunched from its markers; a stop by a kill
    criterion is left stopped; a restart of the machine waits for the
    user's sign-in.
  - **The run is stopped since 2026-12-01 11:00:10, on the user's word**
    ("Interrupt training."). A STOP file was written at 10:57:48, as
    round 997's games against the current self began; the runner ended
    when they were played, before the games against a past self. Round
    996 is the last finished round, and the match after round 992 the
    last match. No process of the run is left and the GPU is free. The
    STOP file was left in the run's directory.
  - **The run is going again since 2026-12-03 23:38:39, on the user's
    word** ("Continue training."), **and from the main checkout**
    (departure 12 of `docs/simple_loop_prereg_20261117.md`, written
    before the relaunch; `wesnoth_runs\tools\relaunch_main.ps1`).
    - Round 997 took up from its markers: its 102 self games of
      2026-12-01 were kept, and its games against a past self began at
      23:38:50.
    - The run's code is `main`'s, which differs from the worktree's by
      the fix of the masks built in Python alone. A change to `main`
      now reaches the run at its next tool: a merge that changes the
      loop's tools or the simulator is a numbered departure first.
    - **The departure's check passed** (2026-12-04 00:13): the passes
      of rounds 997 and 998 replay their games within 8.0e-6 and
      7.8e-6, against a limit of 1e-4. Round 997's self games were
      played by the worktree's code and replayed by `main`'s.
    - Both rounds' gradients are large by the value head's part (99.2
      and 81.1, where a round read 42 to 85), on games the value head
      read at 0.466 and 0.440 (a round reads 0.34 to 0.47). Two rounds,
      with ordinary updates. They did not last: rounds 999 to 1008 read
      41.6 to 64.5, and round 997's value head gradient is the fourth
      largest of the 544 rounds that record it.
    - **The four worktrees are removed** (2026-12-04 09:52, on the
      user's word: "Yes, remove them"), and their local branches with
      them, all merged into `main`. They held no change and no
      untracked file. Their three copies of `own2.pt` match the pinned
      hash, and 46 small by-products of their test runs (304 kB) are
      kept in `wesnoth_runs\worktree_leftovers_20261204`. The run was
      not touched. The old `relaunch.ps1 -Worktree ...` has nothing
      left to launch from.
  - **The run is stopped since 2026-12-04 10:24:50, on the user's word**
    ("Interrupt training in the meantime."). A STOP file was written at
    10:16:33; the runner ended before round 1028's games against a past
    self. Round 1027 is the last finished round, and the match after
    round 1024 the last match (+203.5 ± 14.4). No process of the run is
    left and the GPU is free. The STOP file is left in the run's
    directory: a relaunch (`wesnoth_runs\tools\relaunch_main.ps1`,
    after deleting STOP) waits for the user's word.
    - **Thirteen more rounds are registered on the user's word of
      2026-12-07** ("Train the network a little bit to learn the
      change.", on the new inputs of 0.39.0): departure 13 of
      `docs/simple_loop_prereg_20261117.md`. Round 1027's network is
      widened to the unit rows of version 3, a match reads it before
      any round, rounds 1028 to 1040 are played with the loop's match
      at 1040, and the run stops again. Reading "a little bit" as 13
      rounds, about 5 hours of the card, is mine. They start when the
      card is free of the user's own programs (the chain, under Open).
    - **The four merged branches are deleted on GitHub** (2026-12-04,
      on the user's "Clean up anything you need to tidy up the
      project."): `feature/input-facts`, `feature/audit-fixes`,
      `feature/advancement-choice` and `fix/inprocess-advance-mask`,
      each checked an ancestor of `origin/main` first. Only `main` is
      left, here and there. Nothing under `wesnoth_runs` was deleted.
    - **Two games of round 1024's network are in the user's saves
      folder**, both sampled at temperature 1 with no end-of-turn offset
      and all 64 memory slots, as the training games are played.
      - `simple_loop_round1024_selfplay.bz2`: Swamp of Dread, Drakes
        against Loyalists, side 2 won on turn 18 (`tools/sim_demo_game.py`,
        seed 20261204).
      - `simple_loop_round1024_vs_default_ai.bz2`: a live game on the
        patched Wesnoth against the default AI. Aethermaw, the default
        AI's Undead (side 1) against the network's Northerners (side 2);
        the network won on turn 15, 384 commands. The mirrored game was
        rebuilt from the engine's own seeds before it was exported
        (`tools/game_record.rebuild`: 30 turn starts and the end agree).
        The user's preferences file was the same before and after.
        Whether the replay plays through in Wesnoth is the user's to
        see: nothing here can watch it.
      - **That file was faulty as first written, and is replaced.** The
        user, on playing it back: "Aethermaw game vs AI: OOS errors from
        turn 1, seems like the leaders are misplaced." Each of its 37
        recruits named its own hex in `[from]`, where a replay names the
        hex of the leader that recruits, and Wesnoth reports "Recruiting
        leader not found" for a `[from]` no unit stands on, then recruits
        anyway (`docs/wesnoth_rules.md`, "A recruit's `[from]` names the
        leader's hex", on the branch below). The leaders themselves
        stood where the engine had them: (29,18) and (21,24).
        - The cause: `WesnothSim.apply_engine_command`, the path a
          mirrored game takes, recorded a recruit without the leader's
          hex, and the export wrote the recruit's own hex in its place
          without a word. The check made before the export (the game
          rebuilt from its seeds) compares the simulator with itself,
          and so could not see a fault in what the export writes.
        - The fix is `fix/live-recruit-from` (c2bf3369, merged at
          0.38.36 on 2026-12-07): the simulator records the leader's hex
          before every
          recruit it applies, and the export refuses a recruit recorded
          without it. 53 tests of the mirror and the export pass on the
          desktop, and CI is green on the branch (run 47311378746).
        - The corrected file was exported from the game's record with
          that code and put in the saves folder at 10:57 (the faulty one
          is kept beside the record as `….faulty_from.bz2`). Of its 325
          recruits, moves and attacks, every one matches the engine's
          own log in kind, order, hexes, weapons and advancement choice,
          and all 37 `[from]` hexes are the engine's. One difference is
          left: after the last attack, which kills the leader, the file
          writes an advancement choice for the attacker where the
          engine's log holds none, the game being over. It was not
          played back in Wesnoth here.
    - **`tools/live_vs_rca.py` does not follow the rules of
      2026-11-25.** It builds the mirror's simulator with a move
      stopping on a sighting and the side choosing its advancement,
      while the engine does neither for an AI-controlled side (it
      records an AI's move with `skip_sighted="all"` and draws the
      advancement). The game above was played by a driver outside the
      repository that mirrors the engine's rules, stops the network's
      own moves on a sighting by sending the engine the move up to the
      stop (6 of its moves), and reads each command's seed from the
      `random` log domain at debug level. The engine drew the
      network's advancements. The tool itself is unchanged.
    - **The user's six observations of the self-play game** (2026-12-04):
      it overvalues villages, overextends, tries to hold skirmishers
      with a zone of control, sends a unit next to a healer and then
      moves the healer away, wastes chances to level a unit, and
      concentrates its force poorly on the attack. The user: "For each,
      check whether it may be due to a poorly thought-out training
      incentive or missing information. Do not fix without my approval
      on the diagnosis." The readings taken for it are in
      `training/metrics/play_diagnosis_20261204/` (README). In short:
      - the reward is the result alone, with no discount, no shaping and
        no entropy term, and the value head reads no material score, so
        no designed incentive pays for villages or for advancing;
      - the estimate is right for its size and does not overrate a
        village lead (+0.05 ± 0.03 the other way);
      - the estimate rises as a side acts and falls back when the turn
        passes (−0.13 ± 0.01 over the end of each of the first three
        turns), and counts a level only once the unit has advanced
        (+0.066 ± 0.014);
      - the play watched is sampled: 8% of the actions played are ones
        the network gave under 10%;
      - the network is given no relation between places (which hexes
        touch, how far), no mark of a zone of control, nothing that says
        a unit will be healed, the fight's numbers only once a unit
        touches its enemy, and no terrain for two thirds of the board,
        from which the user's ruling expected the enemy's reach to be
        worked out;
      - **the advancement choice is a uniform pick**, 419 rounds after
        the network was given it: entropy 0.68 against a uniform 0.69
        over 128 choices of two, 1.10 against 1.10 over 55 of three. The
        options share the board units' type rows and row projection, and
        their tokens differ, but the recruit scorer gives every option
        between −10.0 and −11.7 and tells them apart by 0.01 to 0.21.

      The diagnosis was put to the user; nothing was changed.
    - **The user's rulings on the diagnosis** (2026-12-04), in their
      words:
      - "1, 2, 3, 4: Do nothing." (villages, overextension, the zone of
        control against skirmishers, the healer.)
      - "5: If the value estimate jumps up when the unit advances, then
        the policy should attempt to advance, and price that in. The
        fact that it doesn't shows that something is missing. Mark
        advancements with a tag for not being real units (so the network
        can learn to upvalue them from the incoming traits) - or even
        better, show them with the appropriate traits depending on the
        advancing unit; consider that traits can be added from levelup
        (e.g. dark sorcerer -> lich gains undead)."
      - "6: So there's a visibility gap between having units adjacent to
        the enemy and not... Not sure how to handle that."
      - "For the rest, I guess it's time to upscale the network. Let's
        try to 10x the number of parameters."
    - **Three choices the user then made** (2026-12-04, each put to them
      with the alternatives and their costs):
      - *How the larger network starts:* "Taught on current games". A
        fresh network learns from the stored games of rounds 609 to 1027
        (the action played, the game's result), plays a match against
        today's network, then the loop goes on. The alternatives were to
        grow today's network into the larger shape, to start from random
        weights by self-play alone, and to imitate the human games first.
      - *Where it trains:* "Desktop only". Put to them with it: by
        proportion to its size, and not measured, a round would take
        about 3.5 hours on the desktop against 22 minutes today, and
        whether a whole-game gradient pass of that size fits in the RX
        6600's 8 GB and stays clear of the 2-second stall was not known.
        The alternative was a rented 4090 at $10 to 14 a day.
      - *The sixth weakness:* "Yes, add distance". The new network's
        attention gets a learned term for the hex distance between two
        tokens. No token per possible attack and no worked-out fight, as
        ruled on 2026-11-24.

      The plan and its first measurement are registered in
      `docs/large_network_prereg_20261204.md`.
  - **CI is green on `main` at 0.38.1** (14657e7e), the first commit of
    `main` that holds the run's code.
  - **Rounds 609 to 624 check out:** exact check 7.2e-6 to 8.0e-6, no
    warning. The value head's cross-entropy over rounds 610 to 624 is
    0.406 ± 0.008 against 0.398 ± 0.008 over the sixteen rounds before
    the switch: no change read. The update is 14% larger than before
    (0.0077 against 0.0068) on a gradient of the same norm, from the
    pointer's new weights, the value head and the encoder; the value
    head's part (0.0041 against 0.0032) is not explained. The pointer's
    keys stand at 4.4e-5, the loop's ordinary pace.
  - **Two matches on the same seeds are not independent:** a seed fixes
    the map, the sides and the factions, and the outcomes of a seed
    correlate 0.24 to 0.29. A difference between two matches has about
    0.85 of the standard error independent games would give. The
    registered figures stand as written.
  - **What decides:** after the eighth match from the switch (round
    736), the mean of matches 5 to 8 less that of 1 to 4.
- **The new weights move at the loop's ordinary pace.** After sixteen
  rounds the new projection's root mean square is 4.6e-5. That is about
  2,300 times under the old projection's size (0.104), but the size is
  the wrong yardstick: the loop made its whole gain (+39 to +168) while
  the whole network moved 4.6e-4 and the old unit projection 2.5e-4, and
  after the loop's first sixteen rounds they stood at 4.4e-5 and 4.3e-5.
  At round 576 the new projection is at 6.2e-5, where the old one stood
  at 6.0e-5 after the loop's first 32 rounds; the fights' columns grow
  fastest. Whether such moves make the network use the new numbers is
  read from the attacks, not from the weights.

**The blind-spot audit** (2026-11-25, `docs/blindspot_audit_20261125.md`;
the user asked for it once the new inputs were in). Seven agents read the
inputs and the outputs against what a player sees and can order, and
their findings were checked on the code and on the run's own games.
- **No input holds a wrong number, and nothing is truncated** between the
  input and the decision.
- **Three large gaps:** about two thirds of the board has no hex token
  (364 of 1,030 hexes a decision; 49% of the hexes the side sees have
  none); a unit that levels up always takes the first type listed, in
  training as in matches (42 of 42 advancements with a choice, 0.65 a
  game on the unit's own turn); the weapon is scored without its target
  (known).
- **Four of medium weight:** a move does not stop when an enemy comes
  into view (up to 22 moves a game); the reach the interface draws is
  not in the input; the enemy's faction is certain from the first
  decision (80 of 80 game-sides), which is a leak if the games stand for
  Random picks; anything seen before the enemy's last turn rests on the
  learned memory, whose content is not measured on the current network.
- **Cleared by a run:** the half-precision serving carries the new unit
  columns' effect on the policy in full (1.02 ± 0.02 of it, over 2,206
  decisions). At round 576 that effect is 0.0035 in log probability,
  root mean square.
- The user ruled on them the same day, and four are fixed in the run
  since round 609 ("The audit's fixes" above): the weapon and its target,
  the advancement, the sighting stop and the enemy's faction. The reach
  is ruled no gap and the memory stands. What is left is under "Open"
  below.

**The first reading against an outside opponent** (2026-11-19,
`docs/rca_games_prereg_20261119.md`). The loop's network after round 128
played 100 live games against Wesnoth's default AI at the reference's
decode: 91 wins, 3 losses and 6 stopped, so 91 of 94 finished games
(96.8% ± 1.8%). By the registered number the default AI is saturated as a
yardstick; the margin is one standard error. The six stopped games were
two scenario messages waiting for a click, three differences the board
check made itself, and one defect of the simulator, all fixed on `main`
(0.33.1 and 0.33.2).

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
    calls (BACKLOG schedules six); two Rust comments that cite the
    removed swap detector. Both wait for a wheel rebuild, which is not
    installed beside a live run.
  - **The history is 133 MB and removals do not shrink it.** That
    takes a rewrite and a force-push, on the user's word only.

- **The value estimate is too low over the opening** (up to 0.17 at a
  side's third turn, falling since about round 250;
  `docs/audit_fixes_prereg_20261125.md`, "Corrected the same day").
  Cause not established, cost in play not measured. Where it
  sits (by faction, map and side at turns 2 to 5) can be read from the
  logs on disk.
- **The value head has not arrived where its gradient sends it** (read
  2026-12-01, above). It moves in a near-constant direction at half to
  one learning rate a weight a round, nearly 800 rounds after the same
  was first read. The rulings stand (one learning rate for the whole
  network; no refit outside the loop); what, if anything, to do about
  it within them is the user's.
- **What the user ruled on the six weaknesses** (2026-12-04, "The
  user's rulings on the diagnosis", above) is built and in `main`
  (0.39.0 to 0.44.0, merged on 2026-12-07 on their "Always merge. Stop
  waiting for me."); the larger network itself is still to be taught:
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
  - **The teaching (step 5) has no cap and no reading ends it.** The
    user, 2026-12-07: "I don't see why we would limit ourselves on
    training so."; and on 2026-12-08, of the +167 I had kept: "I said no
    limit! [...] Let's just train the network to be the best it can
    be!" It runs in legs of 1,000 steps, about 1.85 days each, with the
    loop's match after each as a reading, until the stored games are
    used up (about 42 days of the card). It stays on the desktop and
    spends no money.
  - **Playing its own games follows the teaching without waiting for
    the user** (step 7 of the registration, written 2026-12-08): the
    simple loop with the larger shape's settings, started by the chain
    when the stored games are used up, with no last round. A round
    takes about 2.6 hours, so a match comes about every 42 hours. No
    round has been played at this shape yet.
  - **The runs wait for the card and resume by themselves** (0.44.0).
    A tool does not start, and one in flight is stopped and run again
    later, while the user's programs use 25% of a GPU engine or hold
    more of the card's memory than the part can spare: 4,000 MB for the
    loop's parts, 3,300 MB for the teaching's. Until 2026-12-08 the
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
    - It fires at a sign-in, not at the machine's start: a machine that
      waits at the sign-in screen still waits.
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
        - **The teaching without the wait at each launch is built
          and not in effect** (departure 11, written 2026-12-16;
          branch `exp/wait-copies-only`, CI green, not merged). The
          legs would wait for the card after each copy only, and any
          failure puts the launches' wait back for good. It takes
          the order test on the card first, then the user's own yes.
          The one group measured on 2026-12-15 read 23% less time.
        - **The card's compute side is down until the machine
          restarts** (since 2026-12-16, 00:43): the fault left the
          runtime as in October, and every new context fails. The
          run stopped at step 2,393 and starts again by itself at
          the user's sign-in after a restart.

  Beyond round 1040 the simple loop's relaunch waits for the user's
  word.
- **The advancement choice is not being learned** (a uniform pick after
  419 rounds; `training/metrics/play_diagnosis_20261204/`). The user's
  ruling on the fifth weakness is the answer to try.
- **`tools/live_vs_rca.py` predates the rules of 2026-11-25** (above): a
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
- **Not the user's, a chore:** the stale comments the audit lists, and
  hand-computed tests of the fights' columns for the weapon specials.
- **Resume the lean line, or leave it stopped.** It stopped in round 23's
  games on 2026-11-10 ("The line is stopped", above). Rounds 23 and 24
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
- **The next training step.** The options, each a single factor:
  - more games per step, against the falling signal-to-noise;
  - training the trunk. The match of 2026-11-11 says a full-network step
    sized 8 times larger gains and adds to the heads' step, so a reworked
    memory is not a precondition. The user then asked for the KL rule to
    go entirely (2026-11-11), and it is built, not launched:
    - `feature/fixed-step-rounds` (27cea50a; the desktop suite passed at
      f34d8766, 2,263 passed and 139 skipped): from round 23 the pass is
      the full one and the step has two fixed lengths in weight space,
      0.5 for the head maps and 0.019 for the rest, with no KL read
      (departure 50);
    - a full pass is about 8 h for a round's games at stage C's rate,
      against 2.5 h heads-only. Whether the trunk pays for that per
      GPU-hour, and whether its gain repeats over rounds, is not read;
    - departure 49 reads round 22 at the reference's decode first, and
      the line starts only on the user's word;
  - a step that budgets its KL by decision class. Per decision, recruits
    return about 3.4 times what moves do, while moves take 69-90% of the
    step.
- **What else to take out of training** (`docs/training_dynamics_audit_20261111.md`,
  the audit the user asked for on 2026-11-11). It lists every mechanism
  between "learn from who won" and the training that runs. Apart from the
  match test, none has a reading in games.
  `docs/training_dynamics_theory_20261111.md` judges each on theory, at
  the user's request, and names the loop theory would keep: every game
  trained on, one form of weight, Adam with momentum and a learning rate,
  rounds of about 1,000 games, exact checks only, one periodic match. The
  ones the audit singles out:
  - downstream of the KL rule, so now unsupported: the arm chosen once at
    equal KL, and the 5,000-game round;
  - never measured and now live: the 16-decision window and the
    per-weight normalisation of the direction;
  - something other than the network decides play: the end-of-turn
    offset at the reference's decode (fitted on `relset`), the attack's
    hex, the advancement, and rejected recruit hexes that the mask reads
    and the network cannot see (against CLAUDE.md's Principle 6).

  The user ruled on ten of these on 2026-11-12 (the theory document's
  last section). Nothing is built from the rulings yet:
  - out: the 8-round average, the held-out games, the entry switch, the
    fixed step lengths and the end-of-turn offset;
  - the step is the optimiser's own update with one learning rate for the
    whole network, not a rate for each of two groups;
  - out too: every correction to the signal but the value estimate (the
    map baseline and both dice-luck terms), with the value head to be
    trained on each round's results. The estimate enters as it is, with
    no fitted coefficient (2026-11-17): the weight is `z − v_t`;
  - smaller: a round is 128 games and one step (2026-11-17), a number
    the user wants revised later. The desktop gives about 525 games an
    hour with a whole-network pass;
  - no statistical check runs in a round; the exact checks stay;
  - the gradient through the memory runs over the whole game-side, not
    16 decisions (2026-11-17). It is not clipped: the pass logs a warning
    on a blow-up, and the choice is revisited then. Whether it fits the
    card, and its rate, are not measured;
  - 80% of a round's games are against the current self and 20% against
    past selves (2026-11-17);
  - all ten are ruled on, and the loop built from them was launched on
    2026-11-17 (`docs/simple_loop_prereg_20261117.md`):
    - the code was `feature/simple-loop` (23e4dff8) and is in `main`
      since 0.34.0 (2026-11-20, on the user's word);
    - the whole-game pass fits the card (2.8 GB at its peak) and runs at
      60 decisions a second, so a round takes about 23 minutes: about 62
      rounds and 8,000 games a day;
    - the run is `C:\Users\momom2\wesnoth_runs\simple_loop`; a STOP file
      there ends it, and the same command resumes it;
    - its verdict after round 160 is "the loop trains" (above). What
      follows is the user's: a PURE match of one of its networks at the
      reference's decode, the learning rate, the round's size, or leaving
      it to run.
- **The desktop's wheel is `main`'s again** (2026-11-20): both venvs hold
  the phase-39 wheel, installed when the simple loop moved to the main
  checkout (its departure 8). The run now plays from
  `...\projects\wesnoth_ai` on `main`'s code, so a change to the working
  tree's files there reaches the run at its next tool. Work on a branch
  goes in a worktree of its own.
- **An outside yardstick past the default AI.** At 96.8% the default AI
  cannot track further progress. A stronger opponent or a handicap is the
  user's to choose.
- `main` was pushed on 2026-11-19, on the user's word.
- **The repository is one branch and one folder since 2026-11-20,** on the
  user's word ("So the repo is clean."). `main` is the only branch, here
  and on GitHub, and `...\projects\wesnoth_ai` the only worktree.
  - Every branch `main` holds was deleted.
  - The five branches `main` does not hold were tagged and the tags
    pushed before they were deleted: `archive/feature/lean-rounds`,
    `archive/feature/fixed-step-rounds`,
    `archive/feature/local-gpu-stage1`, `archive/feature/int8-linear` (6
    commits) and `archive/feature/async-replies` (4). Where this file
    names one of those branches, the tag of that name holds it;
    `git worktree add <folder> archive/<name>` brings its files back.
  - The log files the removed folders held untracked are in
    `C:\Users\momom2\wesnoth_runs\worktree_leftovers`.
  - The run's own worktree went last, after the run had moved.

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

- The Rust core (`rust/wesnoth_core`, phase 39) is the state of record. It
  answers every rule: commands, events, combat, reach, vision,
  observation and encoding.
- Game records are format 5 since 0.33.2: a unit that leaves the board
  leaves the uncovered list, as in the engine. Records of format 4 and
  earlier rebuild under the rule they were played with.
- It was certified against the retired Python applier on 14,376 of 14,376
  replays.
- The engine checks it:
  - the scenario-init oracle, 28 of 28 scenarios;
  - the hidden-units oracle, 54 of 54 positions;
  - live games against the default AI, mirrored from the engine's log on
    the patched 1.18.8 (`tools/wesnoth_build/`). In the 100 games of
    2026-11-19 the boards agreed at every decision of the 94 finished
    games, on all 21 Ladder maps, and one stopped game found the
    simulator's one defect of the series (a dead unit's id left in the
    uncovered list).
- `OBSERVATION_EPOCH` is 11 and `CORPUS_VERSION` 5.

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
