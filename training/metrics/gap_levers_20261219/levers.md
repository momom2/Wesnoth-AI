# Levers to close the student's gap to its teachers (2026-12-19)

This note is part of the gap-levers audit. It builds on three analyses in
this folder: A1 (`a1_curves.md`, the curves and the noise), A2
(`a2_audit.md`, the code and the configuration) and A3 (`a3_theory.md`, the
target and the optimizer). It informs the run session and the user, and it
changes nothing in the run. A verification pass checked it the same evening
(`v1_*` to `v4_*` in this folder). Its findings are applied below and listed
in "Changes after verification" at the end.

## Summary

1. **Where the gap stands and why.** On the probe the student reads 0.754
   at step 4,900 and 0.829 at step 4,000. Teacher-level networks read 0.056
   to 0.107. So the gap is 0.65 to 0.70 nats now, and was 0.72 to 0.77 at
   step 4,000. The three analyses agree on why: the student is still
   underfit, and each of its Adam steps is mostly noise. No bug was found.
   The players' disagreement, the network's representational capacity and
   the supply of games are ruled out.
2. **The two likeliest levers both act on that noise.** One is to use an
   average of the recent weights. The other is to lower the learning rate
   toward the end of the teaching, measured first in a fork. Their size is
   not known.
   - If the weights' swings cost nothing, both gain nothing.
   - If the swings are a cost that an average removes (departure 15's
     second-order reading), an average gains at least about 0.02 nats.
   - The 0.16 nats of a straight line to updates of size zero is one
     extrapolation. It bounds nothing, in either direction.
3. **The coming reading sets the order.** Departure 15's averages measure
   the first lever from step 5,000, for about 1.5% of the card. Their
   verdict comes at step 8,400 (first written 8,200, before departure
   15's start moved from step 5,000 to 5,200), about four days after the
   relaunch, and it sets the order of the rest. Nothing that changes the
   steps should land in the run before then.
4. **The other levers are weaker, or out.**
   - A bigger batch is the same lever as a lower rate, in another form.
   - The evidence for changing the architecture is weak.
   - Soft targets from a stored network's law were proposed to the user on
     2026-12-09 and declined. They are not proposed again unless the user
     raises them (`docs/large_network_prereg_20261204.md:3976-3980`).
5. **More steps keep closing the gap.** The curve falls about 0.06 nats a
   1,000 steps, and the fall is slowing. Whether it flattens near 0.70 or
   keeps falling is not resolved.

## What the list rests on

The three analyses and the verification agree on these facts, within the
limits stated.

- **No defect in what is taught.** The loss, the gradient's sign and
  scale, the masks, the memory's gradient and the data order all match the
  registration. Two chunks were re-dealt to the decision, and they match
  the run's counts (A2 §A).
- **The steps are noise-dominated.** Two separate readings show it.
  - **Adam's ratio.** Every parameter group's normalised update sits at or
    below the size that pure noise gives: 0.135 to 0.196, against 0.229
    (A2 B1; A3 §2.1). In the trunk, this bounds the share of a step's
    whitened gradient energy that persists over about 10 steps at 0.037 to
    0.041 (A1 §3c). The bound and the update's size are one reading, not
    two.
  - **The probe's swings.** On the probe's 8 fixed games, the KL swings
    about its trend in step with the recent update sizes. The swings turn
    over in about 12 steps (`training/metrics/ema_reading_20261219/d15_draft.md:156`,
    `:163`).
  - **A noise scale in game-sides is model-dependent.**
    - A3's "at least about 50 game-sides" rests on the 17 groups of one
      game-side. Its intercept has a block-bootstrap standard error of
      10.6, not the 5.9 OLS gives. Without those groups the intercept is
      +13.5, and the bound goes away (`v1_curves.txt` [D]). A1 §2a had
      warned of this.
    - A1's "at least about 80" assumes that the noise falls as
      1/game-sides.
- **The noise comes mostly per game-side, not per decision. How much does
  is not settled.**
  - In groups of 4 game-sides, |g|² is flat across a 3.4-fold range of
    decisions (A1 §2a; A2 B1, evidence 2; A3 §1.4). Without a control, about
    9 ± 3% of it falls with decisions (A3 §1.4).
  - But longer groups are harder. Within the 4-side groups, log decisions
    and log `policy_ce` correlate at 0.40. With the group's `policy_ce` held
    fixed, |g|² falls with decisions at an elasticity of −0.21 to −0.28.
    That would put 20 to 28% of it in the part that averages down
    (`v2_pairs.txt`).
  - The group's `policy_ce` comes from the same sampled actions as its
    |g|², so the control may remove some label noise along with the
    difficulty. Which share is right is not settled.
- **The held-out KL moves with the recent update sizes.** Here u is the
  mean squared `update_norm` of the last 20 steps.
  - On the probe the KL rises 3.0 ± 0.3 nats per unit of u
    (`d15_draft.md:156`). It rises 2.64 ± 0.38 with a linear trend from step
    3,000 (`v1_curves.txt` [F]).
  - On the steps' own games it rises 2.45 ± 0.39 (A1 §1g).
- **The student hedges correctly on average but cannot yet tell states
  apart.**
  - Its CE − H is +0.026 ± 0.033, so its spread is right on average.
  - Its law is too flat where the players are sure and too sharp where
    they are not (A3 §3.2).
  - Moves carry 85% of the gap, at 0.99 nats a move decision (A2 §D).
- **The curve still falls, more slowly.** The fall is 0.056 ± 0.021 a
  1,000 steps raw, and 0.070 to 0.074 ± 0.024 with the groups' lengths
  taken out (A1 §1d; `v1_curves.txt` [B]).
  - The exponential's floor is 0.698 ± 0.014, and the free-floor power
    law's is 0.409 ± 0.062 (A1 §1c).
  - The 395 steps that the forecast did not see sit between the two.

**Scales.**
- **Probe and steps.** Over steps 1,000 to 4,900 the probe reads 0.082
  above the steps' own curve on average (A1 §1f). The margin is shrinking:
  +0.094 over the first half, +0.070 over the second, and +0.022 to +0.060
  at steps 4,500 to 4,800 (`v4_misc.txt`). The teachers' 0.090 ± 0.021 is on
  the probe's scale (`training/metrics/players_kl_20261219/README.md` §3).
- **Nats to Elo.** The maps disagree.
  - Legs 3 and 4 give 435 Elo a nat on the probe, but that rests on two
    single probes. On the steps' 200-step windows over the same legs it is
    615 (`v4_misc.txt`).
  - The forecast's map gives 755 (`d15_draft.md:174`). It was fitted on the
    steps' windows. On the probe's scale it is about 700: over legs 1 to 4
    the probe fell 1.005 nats where the windows fell 0.930 (`v4_misc.txt`).
  - The chord from step 4,000 to the teachers' point gives 307
    (players_kl README:387-388).
  - None of these is tested for the noise part. At all four legs' ends,
    the update sizes' predicted map residuals had the opposite sign to the
    observed ones (`d15_draft.md:176`). So the nats-to-Elo figures below are
    a guide only.

## How the list is ordered

- **First the cheapest to measure, then the likeliest to matter.**
- **One factor at a time** (CLAUDE.md:57-58). Departure 15's counted rows
  assume the steps stay as they are until step 8,400 at decay 0.99 and
  step 9,200 at 0.998 (first written 8,200 and 9,000, before departure
  15's start moved from step 5,000 to 5,200; A3 §2.3;
  `d15_draft.md:187-190`). So no lever that
  changes the run's steps lands before then. A reading, or a fork on a
  copy of the state, leaves the run's steps unchanged.
- **Proxies are crash barriers, never verdicts** (CLAUDE.md:59-60). Every
  KL figure below is a proxy. Strength is read from games.

## The levers, ranked

### 0. More steps: already pulled, no decision

- **What.** The teaching goes on at the constant rate.
  - About 19,600 steps of stored games remain: 838 chunks at 29.3 steps
    takes the teaching to about step 24,600
    (`training/metrics/ema_reading_20261219/README.md:155`).
  - At about 108 s a step, that is about 25 days.
- **Evidence.** The latest 200 steps read 0.724 on the steps' scale,
  against 0.789 a thousand steps earlier. Over steps 3,926 to 4,925 the
  slope is −0.056 to −0.074 a 1,000 steps. Over the 1,000 steps before, it
  was −0.088 to −0.095 (A1 §1a, §1d).
- **Expected effect.**
  - About 20 to 55 Elo a 1,000 steps:
    - 20 on the chord to the teachers (307 Elo a nat × 0.065 nats);
    - 55 on the forecast's 755 at the length-adjusted slope (0.074).
  - The legs' local slopes shrink: 788, 706 and 435 Elo a nat on the
    probes (players_kl §6). So the high end grows less likely as the
    student closes in. The match at step 5,000 reads it directly.
  - Where the curve ends is not resolved. It may reach an exponential
    floor near 0.70, or follow a power law still falling toward about 0.4
    (A1 §1c-1d).
  - Confidence: high that it keeps falling for now; low on where it ends.
- **How it is measured.** It is already logged: the steps' 200-step means,
  the probe every 100 steps, and a match at each leg's end. Re-fitting the
  forecast's forms at each leg takes seconds of plain python.
- **What it changes.** Nothing.
- **Whose decision.** No one's: it runs.

### 1. An average of the recent weights as the network that is used

- **What.** Keep exponential averages of the weights at decays 0.99 and
  0.998, which cover about the last 100 and the last 500 steps. Use an
  average in place of the latest weights for `pi.pt`, the legs' matches
  and step 7's start.
- **Evidence.**
  - The steps are noise-dominated (above).
  - The KL follows the update sizes, and the tie was predicted out of
    sample: the probe at step 4,600 was predicted at 0.809 and read 0.811
    (`d15_draft.md:157`).
  - In theory, averaging removes the variance part of a constant step's
    floor (Polyak and Juditsky 1992; Izmailov et al. 2018; A3 §2.3).
- **Expected effect.**
  - **If the swings cost nothing** (the first-order reading): 0, less a lag
    of 0.001 to 0.002 nats.
  - **If they are a cost the average removes** (the second-order reading):
    at least about 0.02 at decay 0.99, 0.018 to 0.024 depending on how the
    KL's slope goes. Under that reading this is "a floor, not a range"
    (`d15_draft.md:172`). It is about 5 to 18 Elo at 307 to 755 Elo a nat,
    on maps untested for this part.
  - **Beyond that, unknown.**
    - A straight line to updates of size zero gives 0.16
      (`d15_draft.md:161`; A1 §1g). That is one extrapolation, not a
      ceiling. Jitter along slow directions, and the bias of order η, are
      not bounded by a tie read over 20 steps.
    - The 0.99 average keeps only 10 to 12% of a noise that turns over as
      fast as the update sizes do. So it removes most of that fast part and
      little of any slower part (`d15_draft.md:164`).
  - **Confidence:** moderate that the effect is above zero, since the tie
    is replicated on two sets of games and was predicted ahead. Low on its
    size.
  - **The direction of cause is not fixed.** Weights that have wandered
    may draw larger updates (A1 §4). An average would remove that
    excursion too.
- **How it is measured.** By departure 15, which is registered
  (`docs/large_network_prereg_20261204.md:3093-3357`, with
  `d15_draft.md`).
  - **The reading.** Two averages are probed every 200 steps from step
    5,000. The number is the adjusted difference d_adj over 16 counted
    rows, read against a line of 2.35 standard errors, about 0.013 nats.
    The power is 0.80 to 0.86 for a d of 0.02 at decay 0.99
    (`d15_draft.md:183-185`).
  - **Its card time.** The readings take about 1.25% of the steps' time,
    and 1.46 to 1.72% in all (`d15_draft.md:100`, `:109`).
  - **If it fires.** The run session proposes a head-to-head of the kept
    average against the same step's `pi.pt`: about 1,800 decisive games,
    about 2.5 h of the card (`d15_draft.md:195-198`).
- **What it changes.**
  - The reading changes nothing taught (`d15_draft.md:16-28`).
  - Using an average changes the network that is played and the network
    step 7 starts from. It does not change the teaching's steps.
- **Whose decision.**
  - The reading is the run session's, in force at the relaunch from step
    5,000.
  - The match is the run session's proposal, "as a decision of its own"
    (prereg:3217-3221).
  - Switching `pi.pt`, the legs' matches or step 7's start to an average
    is the user's where it changes what is trained. That comes from the
    run session's own registration (prereg:3224-3226).

### 2. A decaying learning rate (a cool-down), measured first in a fork

- **What.** Lower the learning rate from 1e-4 toward 0 over a span of
  steps. In the run, the natural horizon is the stored games' end, about
  step 24,600. A lower constant rate is the other form.
  - Today the rate rises over 100 steps and stays constant after that
    (`tools/pg_teach.py:515-517` on `main`, `:488-490` at the run's pin;
    `config.json`: lr, warmup).
- **Evidence.**
  - **The noise readings,** as for lever 1. A2 names the constant rate on
    noisy steps as its likeliest cap (A2 B1).
  - **Scaling.** Carried crudely from language-model practice by Adam's
    scaling rule (Malladi et al. 2022), 1e-4 at about 1,000 targets a step
    is on the high side (A3 §2.2). The transfer is crude.
  - **Theory, and its limits.**
    - That Adam's constant-rate floor scales as η/√B is A3's own sketch,
      "not a cited result" (A3 §2.3).
    - Averaging removes the variance part.
    - For SGD on smooth, strongly convex losses that are not quadratic,
      the averaged constant-step iterate keeps a bias of order η
      (Dieuleveut, Durmus and Bach 2020). A decay removes it. So does
      Richardson-Romberg extrapolation of the averages at two step sizes,
      in the same paper.
    - Whether this carries to Adam on this loss is not established
      (Hägele et al. 2024 is the empirical counterpart in language models;
      A3 §2.3).
  - **The curve's shape.** The exponential's floor near 0.70 is the shape
    a constant-rate floor would give, but nothing identifies it as one
    (A1 §4).
- **Expected effect.**
  - It is 0 to unknown, with three parts:
    - the same variance part as lever 1: 0, or at least about 0.02 under
      the second-order reading;
    - plus a bias part that an average cannot read;
    - less the drift given up while the rate is low.
  - 0.16 is the straight-line extrapolation, not a bound (A1 §4; A3 §2.3).
  - **Confidence:**
    - moderate that a decay at the stored games' end helps, since little
      progress is given up there;
    - low for a lower rate now, since the drift per step scales with the
      rate and the curve still falls about 0.06 a 1,000 steps;
    - low on the size either way.
- **How it is measured.**
  - **A paired cool-down fork on the card,** A2's "deciding test" (A2 B1;
    A2 §E, item 6).
    - **The setup.** Start from a saved state, run the same groups as the
      main run's next 200 to 300 steps, and lower the rate linearly to 0.
      The order is deterministic and was re-dealt exactly (A2 §A, item 7).
    - **The reading.** Each step's `teacher_kl` on its own group is read
      against the main run's row for the same group and step. The probe at
      the fork's end is read against the main run's probe at that step.
    - **Why pair.** Pairing removes the group-to-group scatter: an sd of
      0.142 a step about the trend, and 0.106 after the length terms
      (A1 §1b).
  - **Its power is not estimated.**
    - The swings turn over in about 12 steps (`d15_draft.md:163`), so the
      last 100 paired steps hold about 8 independent stretches.
    - The verification put the standard error near 0.013 or more, which
      makes the fork reliable only for effects of about 0.03 or more.
    - The power is simulated before registering, as departure 15's rule
      was (`d15_draft.md:181`).
  - **The fork's own lag.** A linear decay to 0 over 300 steps gives up
    about 150 steps of drift: about 0.008 nats at today's 5e-5 a step
    (`d15_draft.md:167`). The registration subtracts it, as departure 15
    subtracts its own lag.
  - **Card cost.** 200 to 300 steps at about 104 s of `seconds` a step
    (`d15_draft.md:100`) is 6 to 9 hours. The main run stops meanwhile,
    since only one heavy job runs on the card.
    - That is far longer than any stop for a measurement so far. Pause F
      stood 12 minutes, and a leg's match takes about 67 minutes
      (`d15_draft.md:198`).
    - The main run's steps are delayed, not changed: a start retakes the
      same groups and reads the same to every printed digit (A1 §1h).
    - The delay is about 1.5% of the roughly 25 days left.
    - It needs a schedule option in the tool, with its test.
  - **Against departure 15.**
    - It does not disturb departure 15's reading. The run's steps do not
      change, and `ema.pt` is saved at a stop (`d15_draft.md:62`).
    - Its stop stays out of departure 15's speed windows, steps 5,001 to
      5,100 (prereg:3341-3346).
    - It also stays out of the windows of the copies-in-queue mode, which
      comes no earlier than step 5,400 (`docs/status.md:71-77`).
  - **On a rented 4090.** Both arms, constant and decayed, could run there
    and be paired with each other, at about 10 times the desktop's
    training rate. That spends money and leaves "Desktop only"
    (prereg:86), so it needs the user's word with its cost first
    (CLAUDE.md, "Rulings in force"). A rented 4090 was named to the user
    on 2026-12-09, and "Desktop only" stands (prereg:3997-4000).
- **What it changes.** The steps' sizes: the optimizer's schedule, and so
  what is taught per step. It does not change the target or the
  architecture.
- **Whose decision.**
  - **The fork.** It stops the teaching for 6 to 9 hours, and it only
    informs a decision that is the user's. So it is put to the user in
    plain terms, with its cost and the default taken. The default is no
    fork before departure 15's verdict, then as the outcome table below
    says. The run session registers it if it runs.
  - **A change of the rate in the run.** It is the user's because the run
    session's registration says so (prereg:3224-3226), not because of a
    ruling of the user.
    - The rate was the session's own choice, "for the user to overrule"
      (prereg:204-206).
    - A higher rate was among the options named to the user on 2026-12-09.
      It was neither taken nor tested (prereg:3997-4000).
  - Such a change comes after departure 15's verdict, one factor at a
    time. Until then the default is the constant rate.

### 3. More game-sides in each Adam step

- **What.** Three forms:
  - sum two or more groups' gradients before one Adam step;
  - form groups of 8 game-sides (`config.json`: streams 4,
    group_decisions 2,600);
  - teach windows of game-sides, so that a step holds more game-sides for
    the same decisions.
- **Evidence.** A step's noise falls mostly with its game-sides, and how
  much falls with its decisions is not settled (above).
  - |g|² is 233, 57, 54 and 38 at 1, 2, 3 and 4 game-sides a step.
  - Without a control, it is flat across decisions within the groups of 4
    (A2 B1, evidence 2; A1 §2a; A3 §1.4). With the group's difficulty held
    fixed, 20 to 28% of it falls with decisions (`v2_pairs.txt`).
  - A step's groups hold 3.86 to 3.89 distinct games (A2 B2).
- **Expected effect.**
  - **Per decision.** By Adam's scaling rule (Malladi et al. 2022; A3
    §2.4), k groups a step at the same rate act like the present step at a
    rate of lr/√k. That is lever 2's effect by another route, with nothing
    of its own.
  - **Per second:**
    - Summing groups is at most 1.6% faster (A3 §2.4).
    - Groups of 8 read 16% more decisions a second on step 1's code
      (prereg:175-176). Against that, the pass would take 20 to 23% more
      time a step if it had to run its layers in turn to fit (A3 §2.4).
      This is unmeasured at today's code.
    - Windows of game-sides would add game-sides for each second of the
      card. But they cut the memory's gradient at each window's edge. That
      conflicts with the memory's uncut gradient as built (A2 §A, item 4;
      `tests/test_pg_game_pass.py:121`) and "the memory as designed"
      (prereg:36-37), so the user would weigh it. Low value while the
      split of the noise is unsettled.
  - **Confidence:** moderate that summing or widening groups is lever 2's
    mechanism with no separate gain on the KL. The equivalence rests on an
    SDE approximation that holds below the critical batch, and the
    critical batch is not resolved here.
- **How it is measured.** Not separately. If lever 2 is wanted and speed
  matters, a short card measurement of an 8-side group's rate at today's
  code would settle that (a registration of the run session).
- **What it changes.** What is taught per step.
  - Every setting counted in steps would cover k times as many decisions:
    the probe every 100 steps, legs of 1,000, the averages' decays, and
    β2's window of about 1,000 steps (A3 §2.4).
- **Whose decision.**
  - It is the run session's registration, put to the user in plain terms
    with the default taken (A2 B2).
  - No ruling names the batch. prereg:3224-3226 names the averages and
    the rate, and the group of 4 was the session's choice "for the user to
    overrule" (prereg:204-206).
  - Larger groups by recomputing the activations were named to the user
    on 2026-12-09, neither taken nor tested (prereg:3997-4000).
- **Recommendation.** Not pursued on its own. Lever 2's single number does
  the same.

### 4. The trunk's form and the move head

- **What.** Two changes are possible:
  - A pre-norm trunk. Today it is post-norm, and its 12 layers start as
    copies (torch's `transformer.py:754`, `:365`, `:1199-1201`;
    `wesnoth_ai/model.py:162-175`).
  - A change to how a move's hex is chosen. The target pointer is q·k/√d
    (`wesnoth_ai/model.py:1340-1342`), and the distance term starts at
    zero (`:342-343`).
- **Evidence: weak.**
  - **Nothing yet points at the hex choice.**
    - Moves carry 85% of the gap (A2 §D).
    - The student's KL rises with the number of legal actions, from 0.03
      under 10 to 0.94 at 400 or more (A3 §3.1). But within moves, the
      legal count barely relates to the gap: the correlation is 0.03
      (A2 §D; `v2_pairs.txt`).
    - s1040's own KL also rises with the legal count, from 0.009 to 0.139
      (`v2_pairs.txt`).
    - So the rise is mostly the mix of action kinds.
  - **Underfitting looks the same.** A calibrated student that is underfit
    behaves this way too (A3 §3.2).
  - **The teachers have the same form** and reach 0.056 to 0.107
    (players_kl §3). They got there as the players' own lineage, not by
    being taught (players_kl §7).
- **Expected effect.** Unknown. Confidence: low.
- **How it is measured.** There is no cheap reading of the form itself. D3
  below says first whether the gap is in which unit moves or in which hex
  it goes to.
- **What it changes.** The architecture. The packed trunk and the card's
  kernels would be rebuilt (A2 B5).
- **Whose decision.** The user's (CLAUDE.md:527, architectural changes).

## Out by ruling: soft targets (kept as a record, not a lever)

- **The ruling.** On 2026-12-09 the user was asked how the training could
  be faster, and was given the detail of teaching from the small network's
  move probabilities. They answered: "No, let's keep things uncomplicated
  for now."
  - The record adds: "It is not proposed again unless they raise it"
    (`docs/large_network_prereg_20261204.md:3976-3980`).
  - The design declined then is the s1040 variant below: each decision
    teaches round 1040's law over the legal moves (prereg:3982-3986).
  - The first version of this note ranked soft targets fourth, and A3
    recommended putting them to the user once the KL flattens. Both
    missed this ruling.
- **The arithmetic, as a record.** It decides nothing.
  - **What.** Each decision would be taught on the full law of the nearest
    stored network in place of the one action the player sampled. Every
    16th round is stored, so the nearest is at most 8 rounds from the
    player (A3 §1.1).
  - **Per decision, label noise is large.** It is 0.355 a decision
    (1 − Σp²), and 37 to 76% of the hard gradient's second moment
    (A3 §1.3).
  - **Per step, it is smaller.** It lies in the part of a step's noise that
    falls with decisions. That part is 9 ± 3% of |g|² without a difficulty
    control (A3 §1.4), and 20 to 28% with the group's `policy_ce` held fixed
    (`v2_pairs.txt`). So today label noise is at most about 10 to 28% of a
    step's noise.
  - **Only through the noise.** In one pass over abundant games the
    expected step is the same with either target (A3 §1.1). The known gains
    of distillation in classification (Hinton et al. 2015; Menon et al.
    2021) are largely explained by reusing finite data. That may not carry
    to a single pass, and A3 calls the information gain "not established"
    (A3 §1.5).
  - **Bias and cost.**
    - The nearest stored network moves the target by 0.0005 to 0.0013 nats
      on average (A3 §1.6).
    - s1040 alone reads 0.107 from the players (players_kl §3).
    - The second network's forward costs 2.4 to 8% more card time a step
      (A3 §1.6).
    - CLAUDE.md:145 would also require a PURE match for each stored network
      used. Only s1040 has one (A3 §1.8).

## Cheap readings that sort the list (not levers)

None of these changes the run. Each CPU reading runs after step 5,100, at
Idle priority on at most 4 threads, outside the speed windows that the run
session names.

**D1. How far the weights moved between legs.**
- **What.** ‖θ_5000 − θ_4000‖, and the same for 3,000 to 4,000 and 2,000
  to 3,000. It is read from copies of `legs/step_00N000/pi.pt`, 640 MB
  each, at about a minute a pair.
- **The references.**
  - The run's step norm is 0.229 a step over steps 3,926 to 4,925
    (`v1_curves.txt` [E]: `update_norm`). That is a normalised update r of
    0.18.
  - The figures below are Adam with the run's betas and no curvature,
    scaled to that step norm. Each is the simulation's distance over
    √1,000 times its own step norm (`lv_adam_walk.txt`, `v3_walk.txt`),
    multiplied by √1,000 × 0.229 = 7.25.

  | Gradient | r in the simulation | Distance after 1,000 steps |
  |---|---|---|
  | Pure noise: Gaussian, t3-tailed, v lagging a falling scale, 8% idle coordinates, or successive gradients that cancel mildly (0.2 to 0.35) | 0.15 to 0.23 | 30 to 32 |
  | A constant part, f = 0.001 of the whitened gradient's energy | 0.231 | 44 |
  | A constant part, f = 0.01 | 0.248 | 96 |
  | A constant part, f = 0.04 (about A1's upper bound on f) | 0.297 | 152 |
  | Every step one way | 1 | 229 |

- **Why not 7 or 40.**
  - A1 §3d and A3 §3.4, item 3, gave about 7 (√1,000 × 0.228). That
    treats the steps as independent. Adam's momentum correlates successive
    updates over about (1 + β1)/(1 − β1) = 19 steps. So pure noise travels
    about √(1,000 × 19) × 0.229 ≈ 32 (`v1_curves.txt` [E]: 31.6).
  - A2 B1 and the first version of this note gave lr √(N T) = 40. That
    holds when r is 0.229. The run's r is 0.18, so at its logged step norm
    the noise walk is about 32.
  - The first version's 14 for strongly cancelling gradients came from a
    simulated r of 0.104. The run's r of 0.18 rules that out as the main
    cause. At the run's step norm that case would read about 25.
  - A1's 227 and A3's 228 for a steady drift stand.
- **Caveats.**
  - Curvature pulls both noise and drift back in stiff directions. So the
    distance can sit below 32 with no signal, and a persistent part can
    read lower than in the table.
  - A signal whose direction turns within 1,000 steps reads shorter than
    the path it travelled.
- **What it does to the list.**
  - **About 32 or less:** the weights mostly jitter, and levers 1 and 2
    move up.
  - **About 45 to 95:** a small persistent part (f of 0.001 to 0.01) moves
    beside the jitter.
  - **About 150 or more:** much of the motion is directed. A lower rate
    now would slow it, so lever 2 becomes a decay timed to the stored
    games' end.
- **The reading (2026-12-20, 23:06:53 to 23:06:54 local; the run's last
  logged step 5,302 throughout): about 22 at every pair, so the weights
  mostly jitter.** Levers 1 and 2 move up, as registered.

  | Legs | Distance | Steps | rms `update_norm` | Path length | Ratio to √steps × rms | At the step norm 0.229 over 1,000 steps | Distance over path |
  |---|---|---|---|---|---|---|---|
  | 2,000 to 3,000 | 21.73 | 1,000 | 0.2260 | 224.3 | 3.04 | 22.0 | 0.097 |
  | 3,000 to 4,000 | 21.27 | 1,000 | 0.2247 | 223.4 | 2.99 | 21.7 | 0.095 |
  | 4,000 to 5,000 | 21.78 | 1,000 | 0.2299 | 227.4 | 2.99 | 21.7 | 0.096 |

  - It reads below the no-curvature noise of 30 to 32, by about a third.
    By the caveat above, that is curvature pulling the jitter back in
    stiff directions; it does not by itself exclude a small persistent
    part, which curvature would shorten too.
  - It does not change from one pair to the next: the motion's character
    is the same from step 2,000 to step 5,000.
  - **By group** (the distance's parts, summed as the step's norm): the
    trunk 21.2, 20.8 and 21.3, about 95% of the square; the value head
    2.3, 2.4 and 2.7; the memory's write 2.8, 2.7 and 2.8; the encoder
    2.4, 2.0 and 1.7; the weapon head 1.2, 1.2 and 1.1; the target
    projection 1.1, 1.2 and 1.1; the rest under 0.6. The belief head
    reads 0.0: the teaching gives it no loss, so Adam never moves it.
  - The weights' norm is 798.5, 798.9 and 799.2 at steps 3,000, 4,000
    and 5,000.
  - Code and output: `d1_distance.py` and `d1_distance.json` in the
    calibration reading's folder (`training/metrics/calibration_20261219/`;
    registered there as D1 before the reading). It read
    the four legs' `pi.pt` (`weights_only=True`), 188 trained tensors,
    on the CPU at Idle priority on 4 threads, through that folder's
    guard (GO from step 5,300 logged); the three pairs took 0.3 to 0.5 s
    each.

**D2. The distance from the weights to their average** (from step 6,000).
- **What.** ‖`legs/step_006000/pi.pt` − `ema/step_006000/pi_ema_0.99.pt`‖,
  read from the kept copies.
  - Departure 15 forbids opening `ema.pt` or `pi_ema_*.pt` in the run's
    folder while the tool runs (change 4, prereg:3260-3265).
- **The references**, scaled to the run's step norm as for D1:
  - pure noise: 6.5 to 6.7 (`v3_walk.txt`);
  - a constant part of 0.001: 7.3;
  - a constant part of 0.01: about 11;
  - a constant part of 0.04: about 16;
  - every step one way: 22.7 (99 steps of mean age × 0.229).
- **What it gives.** The size of the jitter, read directly (A1 §4).
- **Registered 2026-12-21** with D4, for the step-6,000 stop, before its
  files existed: `training/metrics/d2d4_20261221/prereg.md` (the scale, the
  words by X, the sanity bars).
- **Read 2026-12-21 (18:49): X = 5.01, "under 6.0".** The distance to the
  0.99 average is 5.067 at u = 0.2316, and the trunk holds 0.963 of its
  square. No bar failed, and X is 0.99 from the nearest line.
  - The registered words: shorter than every case in `v3_walk.txt`, so
    the weights come back toward their average within about 100 steps
    (curvature or cancellation at that span).
  - Not registered: with D1's 22 at the 1,000-step span, the weights
    travel less there than every simulated walk with no curvature.
  - At the 100-step span they travel less than every case in
    `v3_walk.txt`, and about as far as the strongly cancelling walk of
    `lv_adam_walk.txt` (about 5.0). The run's r of 0.18 rules that walk
    (r 0.104) out as the main cause (D1 above).
  - The 0.998 average reads X 10.52, with no words (mean age 362 steps,
    not at its steady state).
  - The registration's "Result" has the full reading.

**D3. The KL by factor** (actor, type, target, weapon).
- **What.** The student against s1040, from a small change to `k1_pair`,
  at about 65 minutes a pair (A3 §3.4, item 1).
- **What it gives.** Whether the moves' gap lies in which unit moves or in
  which hex it goes to. Only an answer heavy on the hex would give lever 4
  a reason.
- **Read 2026-12-21: not heavy on the hex.** It was read from the
  calibration reading's rows, which hold each factor's law, with no
  change to `k1_pair`. Its rule was registered there before the
  students' rows existed (`training/metrics/calibration_20261219/prereg.md`,
  "D3 from the stored rows" and "Result").
  - leg5000's gap to s1040 is 0.626 ± 0.051 nats a decision, and moves
    hold 0.519 of it (83%). Of the moves' gap, which hex holds 57% and
    which unit 41%.
  - The hex's share is S_hex 0.571 ± 0.016, short of the line (S_hex −
    2 SE ≥ 0.6). The ratio Q of the hex's cross-entropy ratio to the
    unit's is 1.379 ± 0.051, past its line (1.25). Both were needed.
  - So D3 gives lever 4 no reason, and it stays last on weak evidence.
  - The same reading says the gap is ranking, not calibration: no
    temperature lowers the students' KL (C 0.001 ± 0.002 at step 5,000).

**D4. Adam's second moments** (minutes, from `state.pt` at a stop).
- **What.** The share of `exp_avg_sq` under 10 ε, and of coordinates that
  barely move (A2 §E, item 5).
- **What it gives.**
  - It confirms that ε is not a cap (A2 C).
  - It counts the idle coordinates directly.
- **Why it cannot be read from r alone.** The run's r of 0.18, below
  0.229, has more than one possible cause.
  - **v's lag.** v lags a gradient scale that is falling: the mean |g|² is
    57.8, 43.6 and 37.4 over steps 2,001-3,000, 3,001-4,000 and
    4,001-4,925 (`v1_curves.txt` [E]). A1 §3c reads v at 1.28 times the
    last 100 steps' mean square.
  - **v's lag with idle coordinates.** Together with the step-1 count's 8%
    of idle coordinates, it gives r = 0.193 in simulation, with no
    cancellation.
  - **Cancellation.** Mild cancellation of 0.2 gives 0.185 (`v3_walk.txt`).
  - **Heavy tails, ruled out at moderate weight.** t3-tailed noise keeps r
    at 0.227 (`lv_adam_walk.txt`).

  So r cannot separate cancellation from v's lag and idle coordinates.
  D4 counts the idle coordinates, and D5's cosine of successive updates
  reads cancellation.
- **Registered 2026-12-21** with D2, for the step-6,000 stop:
  `training/metrics/d2d4_20261221/prereg.md`. `state.pt` is saved every
  few minutes while the tool runs, so it is copied only once the runner
  has ended after the leg's match and the run stands (the registration's
  change 2, after a review: not at the tool's end, as first written).
- **Read 2026-12-21 (18:49): ε is not a cap (A2 C confirmed), and idle
  coordinates are a minor part of the shortfall.** No bar failed, and the
  state gives the logged step within a relative 2.7e-6.
  - Count 3 is under 1% of every group's moving coordinates (at most
    0.061%, in the weapon head).
  - 6.31% of the coordinates are idle; less the floor, f = 5.89%.
  - Of r̄'s shortfall below 0.229 (r̄ = 0.1831 over steps 5,801 to
    6,000), the idle coordinates carry 12.2% and the moving ones 87.7%
    (r_M = 0.1888).
  - So most of the shortfall is in the coordinates that move. This
    reading does not split it among v's lag, cancellation and lapsed
    gradients; D5's cosine would read the cancellation.
  - Reported with no words: the encoder is 37% idle, 30% of it never
    had a gradient (v = 0); why was not examined. The belief head has
    no state (it gets no gradient).

**D5. Readings the logs lack** (A1 §4).
- **What.** The cosine of successive updates, per-group gradient norms,
  and per-kind `teacher_kl` in the step rows.
- **Cost and owner.** Code in the tool; nothing taught changes. It would be
  a departure of the run session's, after the copies-in-queue mode's.

**D6. Re-fits at each leg's end** (plain python over `log.jsonl`, seconds).
- **What.** Three re-fits:
  - the split of |g|² into the part that falls with decisions and the part
    that falls with game-sides, with and without the group's `policy_ce`
    (A3 §1.4; `v2_pairs.py`);
  - the forecast's forms (A1 §1c);
  - the per-decision less per-step KL (`a2_noise.py`).

**Order after step 5,100.** D1 first, then D3. D4 at the next stop, D2 from
step 6,000, and D6 at each leg's end.

## What departure 15 answers, and how each outcome reorders the list

**What it answers.** These are registered in prereg item 15 and
`d15_draft.md:126-223`.
1. **Does an average read lower?** Does an average of about the last 100
   steps' weights (0.99) or the last 500 (0.998) read lower on the probe's
   8 games than the weights of record, net of the update sizes?
   - The number is d_adj = d − 3.0 (u_P − ū_P), read against a line of 2.35
     standard errors, about 0.013 nats, at 16 counted rows.
   - It says whether the fast jitter of the constant rate costs KL.
2. **How much?** To about ±0.006 nats a decay (`d15_draft.md:183`).
3. **Recorded beside it, deciding nothing:**
   - **The 0.998 − 0.99 difference.** Its standard error is 0.002 to
     0.003. It is predicted at −0.003 to 0 if the KL flattens, and near
     −0.017 at a constant slope (`d15_draft.md:173`, `:215`). So it hints
     whether the path is flattening.
   - **The value head's paired difference** (`d15_draft.md:217`).
4. **If it fires:** whether the gain shows in games, through the proposed
   head-to-head match (`d15_draft.md:195-198`).

**What it cannot answer.**
- The bias of order η, which an average cannot read (A3 §2.3).
- Noise slower than about 500 steps.
- Strength, without its match.
- Anything about the batch, the target or the architecture.
- A null does not show that a decay gains nothing (A3 §2.3).

**When.**
- Decay 0.99's 16th counted row comes at step 8,400, about four days after
  the relaunch. Decay 0.998's comes at step 9,200 (`d15_draft.md:187-190`,
  which gives 8,200 and 9,000 for a start at step 5,000; the start moved
  to step 5,200).
- It is one look: the records at legs' ends before then are not acted on
  (`d15_draft.md:193`).

| Outcome | What it says | The list after it |
|---|---|---|
| **Fires at 0.99** (adjusted mean ≥ about 0.013; at least about +0.02 expected under the second-order reading) | The constant rate's fast jitter is a measured cost | 1. The match on the kept average, then the user's word on using an average for the legs' matches and step 7's start. 2. A decay becomes the next factor, put to the user with the reading; the fork, if run, sizes it. 3. The batch, as its other form. 4. The architecture stays last. |
| **Fires at both, and 0.998 − 0.99 ≥ 0** | Slower jitter costs too, and the path is flattening | As above. The case for a decay reaching to the stored games' end gets stronger. It fits part of the floor near 0.70 being the rate's, but a firing does not identify the exponential's floor. |
| **Does not fire; adjusted mean 0.005 to 0.013** | A small cost, under the line (the power at 0.01 is only 0.31) | A decay's case now rests on its bias part, which an average cannot read. So the paired fork, its power simulated first, comes before any proposal of a decay to the user. The averages go to a cadence of 400 (registered) and are kept as candidates for step 7's start, a decision of its own (`d15_draft.md:208-211`). |
| **Null or negative** | At these time scales the tie to the update sizes is co-movement, not cost, and the straight line to 0.16 fails | Lever 2 drops to "only if a fork shows a bias part". More steps is the main lever. D3 and the gap's place (moves, spread laws) lead the questions. Lever 4 rises by comparison but stays weak. |
| **0.998 − 0.99 near −0.017**, whatever the line says | The path still falls at a constant slope: the lag dominates, as on the power-law forecast | Keep the rate until near the horizon. A decay is timed to the stored games' end, not brought forward. |

D1 sorts in the same direction and arrives earlier, at step 5,100.
- **About 32 or less:** read with a firing or a small positive departure
  15, it puts lever 2 first among the changes.
- **About 45 to 95:** the steps carry a small persistent part. A decay
  timed to the horizon keeps it, and a lower rate now would slow it.
- **About 150 or more:** read with a null, it says the steps mostly make
  progress, and the rate should stay.

## Beside the gap: the value head (a risk for step 7, not a lever on the KL)

- **What.** The value loss trains its head on the trunk's detached global
  row (`tools/pg_game_pass.py:319`; `wesnoth_ai/model.py:1307-1313`). No
  policy head reads that row, so the value loss does not compete with the
  policy in the trunk (A2 B3; A3 §3.3).
- **Evidence.**
  - The probe's `value_ce` has stayed between 0.438 and 0.653 since step
    2,261. It reads 0.546 at step 4,900, against s1040's 0.331.
  - Its squared error is 0.746, against the players' 0.432
    (`probe.jsonl`: value_ce, value_se, teacher_value_se; A2 B3).
  - No trend is established. The steps' windows rise +0.037 ± 0.019 a
    1,000 steps (A1 §1i). The probe's `value_ce` rises +0.009 ± 0.020 from
    step 3,000 (`v4_misc.txt`).
- **Why it matters.** Step 7 weighs each decision by about z − v. At
  today's error that weight would carry about 1.7 times the variance of a
  teacher-level value's (A2 B3).
- **How to measure it** (CPU, after step 5,100). Fit a fresh value head on
  a frozen checkpoint's global rows over held-out games (A2 §E, item 4).
  - If it reaches teacher level, the head is chasing a row that the policy
    keeps moving.
  - If not, the row lacks the information.
  - It is a reading only, and its fitted head is used for nothing. It is
    close in kind to the one-off refit of the head that the user declined
    on 2026-11-23 (`docs/value_reliability_prereg_20261120.md:372-373`;
    `docs/status.md:235-236`).
- **Whose decision.** Letting the value loss reach the trunk, or any other
  change of the registered value design (prereg:156-164), is the user's.

## Not levers: what the analyses ruled out

- **The players' disagreement.** A single teacher-level network reads
  0.056 to 0.107 on the same decisions. The players' mixture costs about a
  tenth of a nat, not 0.7 (players_kl §3, §6; A3 §3.3).
- **Representational capacity.** The 15.8M networks read 0.056 to 0.107,
  and the student has 160M parameters (players_kl; A1 §4; A2 C).
  Optimisation is not excluded.
- **The supply of games, or a second pass over them.**
  - 5.11M of the 25.5M stored decisions are used, none twice (A1 §4;
    A2 C).
  - A second pass would need its own registration (prereg:305).
- **Overfitting, and so regularisation (weight decay, dropout).** The
  steps' readings are on untaught games and match the probe. The CE sits
  at the student's own entropy (A3 §3.2).
- **A decode temperature, for the KL.** CE − H is +0.026 ± 0.033, so no
  single temperature lowers the CE (A3 §3.2). What is wrong differs by
  state. The player being trained samples from its policy (Principle 3).
- **Gradient clipping.** The update's size barely follows the gradient's
  (correlation 0.10 to 0.13). Clipping would touch steps no larger than the
  rest (A3 §2.1), and `grad_norm`² does not carry the probe's tie
  (`training/metrics/ema_reading_20261219/README.md:74`).
- **Adam's ε.** It is 4 to 5 orders below the gradient's entries (A2 C).
- **A learning rate per parameter group.** The normalised updates are alike
  across groups, 0.135 to 0.196 (A2 B1, C). The user also keeps one
  learning rate for the whole network (2026-11-21;
  `docs/archive/status_one_paragraph_20261216.md:85`; `docs/status.md:235`).
- **Each step counting the same, whatever its decisions.** The
  per-decision KL less the per-step KL has held at 0.028 to 0.036 since
  step 2,000, and it is not growing (A2 B4; `v1_curves.txt` [G]). Keep
  reading it (D6).
- **The exact law parts in the records** (the slot split, the attack
  share): about 1% of a step's noise (A3 §1.7). At the verification's
  higher share for the part that falls with decisions (20 to 28%), it is
  at most about 2 to 3%.
- **The logged entropy as a control variate.** It cuts the readings' noise
  only, by 2.7% (A3 §1.6).
- **The value loss competing with the policy in the trunk.** It is detached
  by construction (above).
- **The memory.**
  - Its gradient is uncut (`tests/test_pg_game_pass.py:121`), and it has 64
    slots, as the players had.
  - The gap is barely larger at a turn's first decision: 0.774 a decision,
    against 0.67 to 0.75 at later ones (A2 §D).
- **The inputs and the masks.**
  - Epoch 15's inputs contain epoch 14's.
  - The masks are the core's in play and in replay.
  - Format-8 records replay under the old advancement rule.
  - The data hold no refused decisions: shadow is 0 in every step and
    chunk (A2 §A, C).
- **The float16 forward and the loss scale.** The card's probe reads the
  CPU's float32 within 6e-5, and an overflow re-runs its group (A2 C;
  players_kl §4).
- **The heads' initialisation.** The probe read 5.144 nats before the first
  step, about uniform (A2 C).
- **The data order and the groups' make-up.** They were re-dealt exactly,
  and a group holds about 3.9 distinct games (A2 §A item 7, B2).
- **Process starts and pin moves.** No systematic jump: −0.001 ± 0.008
  over 32 starts (A1 §1h).
- **Out by ruling, not weighed here:**
  - soft targets from a stored network's law (declined 2026-12-09,
    prereg:3976-3980; the section above);
  - a learning rate per part of the network (one rate for the whole
    network, 2026-11-21, as above);
  - growing the small network into the larger shape. The user chose a fresh
    network taught on current games (2026-12-04;
    `docs/archive/status_one_paragraph_20261216.md:638-643`; prereg:75-81);
  - ending the teaching early, or at a reading. It goes on through the
    stored games, then to the network's own games (2026-12-08,
    prereg:446-464);
  - search distillation (2026-10-06);
  - shaped rewards or decode rules (Principle 3);
  - a smaller student (the user's tenfold network, prereg:31-32).

## Who decides what

| Lever or reading | What it changes | Whose decision |
|---|---|---|
| 0. More steps | Nothing | No one's: it runs |
| 1. Departure 15's reading | Nothing taught | The run session's, registered, in force from step 5,000 |
| 1. A match on the kept average | Nothing taught | The run session's proposal, if the reading fires |
| 1. An average as `pi.pt`, for the legs' matches or for step 7's start | The network played; what step 7 trains from | The user's, by the run session's registration (prereg:3224-3226) |
| 2. A paired cool-down fork on the desktop | Nothing in the run (a stop of 6 to 9 h) | Put to the user with its cost and the default taken (no fork before departure 15's verdict); the run session registers it if it runs |
| 2. The same fork on a rented box | Nothing in the run | The user's (money; "Desktop only", prereg:86) |
| 2. A rate schedule in the run | The steps | The user's, by the run session's registration (prereg:3224-3226; the rate was the session's choice "for the user to overrule", prereg:204-206), after step 8,400 |
| 3. More game-sides a step | The steps | The run session's registration, put to the user with the default taken; no ruling names it (prereg:204-206) |
| 3. Windows of game-sides | The memory's gradient | The user's to weigh (prereg:36-37) |
| 4. A pre-norm trunk, or the move head | The architecture | The user's (CLAUDE.md:527) |
| Soft targets | The target | Out: declined by the user on 2026-12-09 (prereg:3976-3980); not proposed again unless they raise it |
| D1 to D4, D6 | Nothing | The improving session's: CPU at Idle, after step 5,100, outside the speed windows; D4 at a stop |
| D5 | The tool's logging | The run session's, as a departure |
| The value head's refit | Nothing | A CPU reading only, its head used for nothing (the user declined a refit on 2026-11-23). Changing the detachment is the user's. |

Under CLAUDE.md's working style (2026-12-07 and 2026-12-16), nothing here
waits on the user's answer.
- What is theirs is put to them in plain terms, with the default already
  taken. Since their answer of 2026-12-09 was to keep things uncomplicated,
  each goes to them as one plain item.
- Until departure 15's verdict, the defaults are:
  - the constant rate;
  - groups of 4;
  - hard targets;
  - `pi.pt` from the weights of record;
  - no fork;
  - the readings D1 to D4 and D6 as they become allowed.

## Files and conduct

- **Written for this note, in this folder:**
  - `levers.md`: this note.
  - `lv_adam_walk.py` and `lv_adam_walk.txt`: the Adam walk behind D1 and
    D2. It is numpy only and reads no copy of the run. Its "run's scale"
    columns use the simulation's own r. D1 and D2 rescale them to the
    run's step norm, and the script's docstring says so.
- **The verification's files:** `v1_curves`, `v2_pairs`, `v3_walk` and
  `v4_misc` (`.py` and `.txt`).
- **The rest** is the analyses' own files: `a1_*`, `a2_*`, `a3_*` and the
  copies of the run's text files.
- **Conduct, first version.**
  - No torch, no pytest and no card.
  - There were two plain-python runs of about 1 s each, at Idle priority on
    one thread through `run.sh`, at 22:35:05 and 22:38:55. Both are logged
    in `jobs.log` and tagged there as this note's.
  - The run's own folder was not read for this note.
- **Conduct, revision after verification.**
  - No python run at all: the rescaled figures are the printed ratios
    times 7.25.
  - Edits of this folder's markdown files and of one docstring, made with
    the Edit and Write tools. A comment line in `jobs.log` records the
    revision.
- **What was read:**
  - the repository files `docs/status.md`,
    `docs/large_network_prereg_20261204.md`, `CLAUDE.md`,
    `training/metrics/players_kl_20261219/README.md`, and
    `training/metrics/ema_reading_20261219/README.md` and `d15_draft.md`;
  - `tools/pg_teach.py:508-547`, with the Read tool;
  - for the revision, also `docs/archive/status_one_paragraph_20261216.md`
    (lines 80-91, 128-137 and 636-649) and
    `docs/value_reliability_prereg_20261120.md:366-381`;
  - the prereg at lines 19-93, 170-209, 440-464, 3093-3357 and 3960-4019,
    and the entries of 20:50 to 21:34.

  All were read only.

## Changes after verification (2026-12-19, 23:04 to 23:10)

A verification pass checked this note and the three analyses against
their copies, the code and the records (`v1_curves`, `v2_pairs`,
`v3_walk` and `v4_misc` in this folder). Every code citation it checked
held, and A1's, A2's and A3's key numbers reproduced. Its findings, most
severe first, and what changed:

1. **Soft targets are out by ruling.**
   - The user declined teaching from the small network's move
     probabilities on 2026-12-09: "No, let's keep things uncomplicated for
     now". The record says it "is not proposed again unless they raise it"
     (prereg:3976-3980).
   - The first version ranked soft targets as lever 4, with "look again
     if...". A3 §1.8 and §4 recommended putting them to the user.
   - They moved to "Out by ruling", with the arithmetic kept as a record.
     A3's recommendation is replaced. The former lever 5 (the architecture)
     is now lever 4, in the outcome table, D3 and the table of decisions
     too.
2. **D1's noise reference is about 32, not 40, and D2's is about 6.7, not
   8.5.**
   - lr √(N T) = 40 holds at r = 0.229. The run's logged step norm, 0.229,
     is r = 0.18.
   - Across the noise cases simulated, the walk is 4.1 to 4.5 times
     √1,000 × the step norm, which gives 30 to 32.
   - The references were rescaled to the run's step norm: 44, 96 and 152
     for f = 0.001, 0.01 and 0.04, and 229 for a steady drift. D1's rule
     is now about 32 or less, about 45 to 95, and about 150 or more.
   - The correction of A1's and A3's 7 stands in direction.
3. **D4 no longer infers the cause of r = 0.18 from r.** v's lag behind a
   falling gradient scale, together with idle coordinates, gives r = 0.193
   with no cancellation (`v3_walk.txt`). So D4 now counts idle coordinates,
   and leaves cancellation to D5's cosine.
4. **The noise per game-side is partly a difficulty confound, and the
   noise-scale bound is not robust.**
   - With the group's `policy_ce` held fixed, 20 to 28% of |g|² falls with
     decisions, against A3's 9 ± 3% and 1 ± 6% (`v2_pairs.txt`). Both are
     now given, with the reason the control may overcorrect.
   - A3's "at least about 50 game-sides" goes away without the one-side
     groups. The block-bootstrap standard error of its intercept is 10.6
     (`v1_curves.txt` [D]).
   - "Noise-dominated" now rests on Adam's ratio (one reading, not two)
     and the probe's swings.
   - The label noise's share of a step's noise now reads at most 10 to
     28%, which is moot for soft targets after item 1. The confidence on
     lever 3 is now moderate.
5. **The expected-effect ranges were overstated at both ends.**
   - The low end of 0.02 is departure 15's floor under its second-order
     reading (`d15_draft.md:172`), not a fact of the data. The low end is
     0.
   - 0.16 is one straight-line extrapolation, not a ceiling. "The ceiling"
     in lever 1 is gone.
   - The outcome table no longer says a firing makes the floor near 0.70
     "likely the rate's".
6. **Theory had been stated as established for this setting.**
   - The scaling of the floor as η/√B is now labelled as A3's sketch.
   - "Only a decay removes" the bias of order η now adds
     Richardson-Romberg extrapolation, and names the setting of
     Dieuleveut, Durmus and Bach: SGD on strongly convex losses.
   - The confidence on lever 3's equivalence went from high to moderate.
   - The claim that distillation's known gains do not apply now carries
     A3's own hedge.
7. **The architecture's evidence does not point at the hex choice.**
   Within moves the legal count's correlation with the gap is 0.03, and
   s1040's KL also rises with the legal count (`v2_pairs.txt`). "That
   points at the spatial choice" was removed.
8. **Whose decision is now labelled by its source.**
   - The rate and the averages' use are the user's by the run session's
     registration (prereg:3224-3226). The group of 4 and the rate were
     the session's choices "for the user to overrule" (prereg:204-206). No
     ruling names the batch.
   - Added the user's one learning rate (2026-11-21) and the declined
     refit of the value head (2026-11-23).
   - The 6-to-9-hour fork is now put to the user with the default taken.
     Its power is to be simulated before registering, and the verifier's
     rough standard error near 0.013 is quoted.
   - The options named to the user on 2026-12-09 are cited
     (prereg:3997-4000).
9. **Smaller fixes.**
   - The gap is 0.65 to 0.70 at step 4,900, and 0.72 to 0.77 at 4,000.
   - The 435 Elo a nat rests on two single probes, and the windows give
     615. 755 is about 700 on the probe's scale. The 307 chord was added.
     Lever 0 is now 20 to 55 Elo a 1,000 steps, down from 40 to 55.
   - The probe-to-steps offset is shrinking.
   - The gap at a turn's first decision is "barely larger" (0.774 against
     0.67 to 0.75), not "no larger".
   - "Out by ruling" gains soft targets, one learning rate, the fresh
     start and the teaching through all stored games.
   - Windows of game-sides are added to lever 3 as a low-value form that
     the user would weigh.

**Also changed in the analyses.** Each change is marked in place, and
each file has a dated section at its end:
- `a1_curves.md`: summary, §2a, §3c, §3d and §4;
- `a2_audit.md`: summary, B1, B2, B3, B6, C, D, E and F;
- `a3_theory.md`: summary, §1.4, §1.8, §2.1, §2.3, §3.1, §3.3, §3.4 and §4.

`lv_adam_walk.py`'s docstring notes that its "run's scale" columns use the
simulation's r, so `lv_adam_walk.txt` still matches the script.

**Not changed.**
- The order of levers 0 to 3.
- The registered facts of departure 15.
- Every citation the verification confirmed.
