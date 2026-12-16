# `docs/status.md`, "In one paragraph", as it stood on 2026-12-16

Moved verbatim from `docs/status.md` on 2026-12-16, where it was the
section "In one paragraph": a summary of the policy-iteration rounds,
then the simple loop's record from 2026-11-17 to its stop on 2026-12-04,
match by match, with the user's rulings on the way. `docs/status.md` now
holds a short account in its place ("How it got here").

"Above" and "below" are that file's. "Measured", "What the numbers do not
show" and "Open" are still its sections.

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
