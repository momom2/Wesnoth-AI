# A2: what in the teaching's code and configuration could slow or cap the student's fit (2026-12-19)

An audit, read only, of the larger network's teaching
(`docs/large_network_prereg_20261204.md`, step 5). The student reads a KL of
0.83 from its players on the probe at step 4,000, where single teacher-level
networks read 0.056 to 0.107 (`training/metrics/players_kl_20261219/`). The
question here is what in the code or the settings could slow that fit or put
a floor under it. Nothing here changes the run.

## Summary

- **No clear defect was found in what the teaching computes.** The loss, the
  gradient's sign and scale, the loss scale, the masks, the memory's
  gradient and the data order all do what the registration says. The order
  was re-dealt in plain Python for two chunks, and it matches the run's
  counts exactly.
- **The likeliest cap is a design choice: a constant learning rate on steps
  that are mostly noise.**
  - Every parameter group's Adam update sits at or below the size that a
    gradient of pure noise gives.
  - The step gradient's size falls with the game-sides in a step, and not
    with its decisions. So the noise comes from game to game, and four
    game-sides a step leave it large.
  - On the probe's fixed games the KL swings by 0.044 about its trend. The
    swing follows the recent update sizes, and it turns over within 100
    steps.
  - If that tie runs straight down to updates of size zero, about 0.16 nats
    of the probe's 0.75 belongs to the step noise. That is departure 15's
    own figure (`d15_draft.md:499`). The draft expects an average of the
    weights to win back 0.02 to 0.03 of it. [Corrected after verification,
    2026-12-19: the 0.16 is one extrapolation, not a bound either way. The
    draft's 0.018 to 0.024 at decay 0.99 holds under its second-order
    reading, as "a floor, not a range"; under the first-order reading the
    gain is 0 (`d15_draft.md:172`).]
  - Departure 15's reading, from step 5,000, measures this, and so does a
    cheap check of how far the weights drifted between two legs. Changing
    the learning rate, or starting step 7 from an average, is the user's
    decision.
- **Second: four game-sides a step.** Step 1 measured 16% more decisions a
  second with 8 game-sides a group, and the choice of 4 bought twice the
  steps. While steps are mostly noise, more steps buy less than more game
  in each one. Changing it changes what is taught, so it needs the user's
  word. [Labelled after verification, 2026-12-19: no ruling of the user
  names the batch. The group of 4 was the session's choice "for the user to
  overrule" (prereg:204-206), so the change would be put to the user with
  the default taken.]
- **The value loss does not compete with the policy in the trunk.** It is
  detached. So it trains a head on a row that nothing trains to carry the
  outcome, and its reading has been flat since about step 2,300: value_ce
  0.55 at step 4,900 against s1040's 0.33. This does not touch the policy's
  fit. It is a risk for step 7, whose weights z − v would carry about 1.7
  times the variance of a teacher-level value's.
- **What the student is shown can represent the players' law.**
  - The inputs of epoch 15 contain those of epoch 14.
  - The masks are the core's both in play and in the replay.
  - Old records replay under the old advancement rule.
  - There are no refused decisions in the data.
- **Where the gap sits.**
  - Moves carry 85% of it, about 0.99 nats a move decision.
  - It sits where the players' own law is spread (entropy 0.5 to 2 nats
    holds 75% of the gap).
  - It is barely larger at a turn's first decision, where the memory
    carries the most (0.774 a decision against 0.67 to 0.75 at later ones;
    wording corrected after verification, 2026-12-19). It does not grow
    later in the game.
  - That is the pattern of an under-fit student, not of a blocked input or
    a broken memory.

## How it was done

- **The code** was read at the run's pin, `wesnoth_runs/worktrees/run-20261207`
  at 554355c3, and on `main` at 792066e5:
  - `tools/pg_teach.py`, `tools/pg_game_pass.py`, `tools/pg_adam_step.py` and
    `tools/pg_loss_scale.py`;
  - `wesnoth_ai/pg_loss.py`, `wesnoth_ai/own_loss.py`, `wesnoth_ai/pg_records.py`,
    `wesnoth_ai/model.py`, `wesnoth_ai/memory.py`, `wesnoth_ai/packed_trunk.py`
    and `wesnoth_ai/param_groups.py`;
  - `tools/fresh_network.py` and `tools/sequence_setup.py`;
  - the core's advancement code;
  - the installed torch's `transformer.py`.

  Between the pin and `main`, only `tools/pg_teach.py` differs among these
  files. Its difference is departure 15's averages: nothing in `_apply`, the
  learning rate or `TeachPass` changed.
- **The data** were copies in this folder:
  - `log.jsonl`: 4,926 steps, to 22:08;
  - `probe.jsonl`: 67 rows, to step 4,900;
  - `legs.json` and `config.json`;
  - `teach.log`, copied as `run_teach_copy.log`;
  - the players' KL study's per-decision pair rows for s1040 against the
    student at step 4,000 (`pair_s1040_leg4000.json.gz`).

  Two chunks' game records were also read in place, from the simple loop's
  rounds.
- **The runs.** Each was plain Python with numpy and took under 1.2 s. Each
  run's start time and length is in `jobs.log`, on the lines marked "a2".
  No torch, no pytest, no card, and nothing was written outside this folder.

## A. Clear defects: none found

Each item below was checked against the code and, where the logs allow,
against the run.

1. **The loss is the registered one.** Each decision counts 1
   (`tools/pg_teach.py:249-250`). The pass sums −log π(a|h) and the value
   head's cross-entropy (`tools/pg_game_pass.py:322-327`).
   - The law is a masked log-softmax per factor, with no probability floor,
     no smoothing and no clamp (`wesnoth_ai/own_loss.py:192-247`).
2. **The gradient's sign and scale are right.**
   - The ascent direction is minus the gradient, divided by the loss scale,
     a power of two (`tools/pg_game_pass.py:384-398`).
   - It is then divided by the group's decisions
     (`tools/pg_teach.py:502`).
   - Adam steps with `maximize=True` (`:331`).
3. **The learning rate is as registered.** It rises linearly over 100 steps
   and is constant after (`tools/pg_teach.py:488-490`; `config.json`: lr
   1e-4, warmup 100). That matches the registration
   (`docs/large_network_prereg_20261204.md:177-181`).
4. **The memory's gradient is not cut.** A group runs from each side's
   first decision to its last as one graph (`tools/pg_game_pass.py:29-37`,
   `:350-371`; the test at `tests/test_pg_game_pass.py:121`).
   - The memory's tables and its write take updates at every step
     (`log.jsonl`: update_norms, memory_initial about 0.0046 and
     memory_write about 0.027). That shows they are trained, not that the
     gradient crosses time steps; the test is what holds that.
5. **Refused decisions do not occur in the data.**
   - Every step reads `shadow` 0 (`log.jsonl`: shadow, 4,926 steps).
   - So does every chunk's replay line (`run_teach_copy.log`, 33 lines).
   - So "refused decisions included with weight 1" changes nothing taught.
6. **The replay agrees with the records.** Each chunk line reports no
   disagreement count (`run_teach_copy.log`).
7. **The data order is the registered one.** `a2_groups.py` re-deals
   chunks 166 and 167 by the rules of `tools/pg_teach.py:310-312` and
   `:580-583` and of `deal_groups` (`tools/pg_game_pass.py:177-193`).
   - It gives 115 and 119 game-sides in 29 and 31 groups, as the run's
     chunk lines say.
   - It counts 30,669 and 37,143 decisions over both sides of every game,
     the run's replay lines to the unit.
   - Its probe games are the players' KL study's eight.

One caution, which is no defect of the fit. The tool saves `state.pt` and
`pi.pt` by a rename (`tools/pg_teach.py:154-158`). Departure 15, change 4
(prereg:3260-3265), found that a reader holding such a file on Windows makes
the rename fail. So the checks below that read `state.pt` wait for a stop.

## B. Design choices that may slow or cap the fit

Ranked by the likely size of the effect.

### B1. A constant learning rate on steps that are mostly noise (the likeliest cap)

- **What.**
  - One Adam step a group of at most 4 game-sides and 2,600 decisions.
  - The learning rate is 1e-4 after the rise, never lowered
    (`tools/pg_teach.py:488-490`; `config.json`: lr, warmup, streams,
    group_decisions).
  - Betas 0.9 and 0.999, no clipping, no weight decay
    (`tools/pg_adam_step.py:49`).
- **Why it could cap the fit.** When each step's direction is mostly noise,
  a constant step leaves the weights jittering about the path. The KL read
  at the jittering weights stays above what the path itself would read.
  Training longer at the same rate does not remove that excess; a smaller
  rate or an average of the weights does.
- **The evidence.**
  1. **Adam's normalised update is at the pure-noise level in every
     group.** This is the update's norm over lr × √(parameters), from
     steps 3,001 on (`a2_logstats.txt` §3; `log.jsonl`: update_norms, lr;
     the counts from the shapes in `wesnoth_ai/model.py:162-175`, `:253-267`
     and `wesnoth_ai/memory.py:66-76`).
     - The trunk reads 0.174 (151.2 million parameters; 10 to 90%: 0.159
       to 0.204).
     - target_proj reads 0.137, actor_head 0.135, memory_write 0.157, and
       the memory's two tables 0.186 and 0.196.
     - The whole network reads 0.173.
     - Adam fed a gradient of pure noise gives about √((1 − β1)/(1 + β1)) =
       0.229, and a steady gradient gives 1. Heavy-tailed noise gives less
       than 0.229. No group shows the excess over 0.229 that a mean
       direction would add.
     - [Added after verification, 2026-12-19] In simulation, t3-tailed
       noise gives 0.227 (`lv_adam_walk.txt`). v lagging the falling
       gradient scale, together with 8% idle coordinates, gives 0.193, and
       a mild cancellation between successive gradients gives 0.185
       (`v3_walk.txt`). The cause of the run's 0.18 is not read from this.
  2. **The noise comes from game to game.** Here is the step gradient's
     squared norm, |g|², over steps 3,501 to 4,926 (`a2_noise.txt`;
     `log.jsonl`: grad_norm, game_sides, decisions):
     - By game-sides a step, the mean is 233 at 1 side (10 steps), 57 at 2
       (14 steps), 54 at 3 (35 steps) and 38 at 4 (1,367 steps).
     - Within the steps of 4 game-sides it does not fall with decisions:
       40 at fewer than 400, 40 at 400 to 700, 35 at 700 to 1,000, 35 at
       1,000 to 1,500, and 45 at 1,500 to 2,600.
     - So a longer game in the step does not cut the noise, and another
       game would. The steps of fewer sides are remnants or long games, so
       that comparison is confounded, but the flat run within 4 sides is
       not.
     - [Corrected after verification, 2026-12-19] The flat run within 4
       sides is confounded too, by difficulty. Longer groups are harder:
       log decisions and log `policy_ce` correlate 0.40. With the group's
       `policy_ce` held fixed, |g|² falls with decisions at an elasticity of
       −0.21 to −0.28, which puts 20 to 28% of it in the part that averages
       down (`v2_pairs.txt`). The group's CE comes from the same sampled
       actions as its |g|², so the control may overcorrect. Most of the
       noise still comes from game to game.
  3. **The probe swings on its fixed games, in step with the update
     sizes.**
     - From step 3,000 the probe's KL falls 0.096 a 1,000 steps. It
       scatters 0.044 about that line, and probes 100 steps apart differ
       by 0.065 rms: about √2 × 0.044, so nothing of a swing carries to
       the next probe (`a2_logstats.txt` §4).
     - The card's probe reads the CPU's within 6e-5, so the swings belong
       to the weights, not to the reading (`players_kl_20261219/README.md`
       §4).
     - The probe's residual rises 3.0 ± 0.3 nats a unit of u_P, the mean
       squared update norm of the 20 steps before it. That tie carries
       about 70% of the probe's scatter (`d15_draft.md:156`, `:464`).
  4. **The curve flattens as a constant-rate floor would.** The forecast's
     best-hindcasting curve, the exponential, flattens at 0.700 ± 0.017
     (prereg:6519-6522).
     - The players' KL study closed the other way out: one teacher-level
       network reads 0.056 to 0.107 on the same decisions.
- **How big.**
  - At u_P's mean of 0.054, the u-tied part of the probe's KL is 3.0 ×
    0.054 ≈ 0.16 nats, if the tie is straight down to updates of size zero
    (`d15_draft.md:499`). That is not shown.
  - The draft expects an average of the weights to read 0.021 to 0.024
    lower at decay 0.99 (`d15_draft.md:7`, `:499`). That holds under its
    second-order reading; under the first-order reading it is 0
    (`d15_draft.md:172`; added after verification, 2026-12-19).
  - A lowered rate could win back more of the 0.16. It would also slow the
    path, so the net gain is not known.
  - For scale only: the legs' latest local slope is 435 Elo a nat (legs 3
    to 4), so 0.03 to 0.16 nats would be about 13 to 70 Elo. The map from
    KL to Elo bends below the student's range, so this is a guide, not a
    prediction.
- **How to measure it cheaply.**
  - **Departure 15's averages** (registered, starting at step 5,000). Their
    rows count from step 5,200, and 16 counted rows at 0.99 come by about
    step 8,200. Nothing beyond what is registered.
  - **A drift check, after step 5,100, on the CPU, read only.** Compare the
    norm of the change between `legs/step_004000/pi.pt` and the step-5,000
    leg's `pi.pt` with two references.
    - Updates that are pure noise give a random walk of about lr × √N ×
      √1,000 ≈ 40, less where the curvature pulls back. Adam's momentum
      does not change that sum.
      - [Corrected after verification, 2026-12-19] 40 holds when Adam's
        normalised update is 0.229. The run's logged step norm, 0.229 a
        step, is a normalised update of 0.18. At that step norm, pure noise
        walks about 30 to 32 in simulation, and a constant part of 0.001,
        0.01 or 0.04 of the whitened energy about 44, 96 or 152
        (`v3_walk.txt`; `levers.md`, D1). So the noise reference is about
        32, not 40.
    - Updates that all point one way give the sum of the steps' norms,
      about 228 (`log.jsonl`: update_norm, about 0.228 a step).
    - Two loads of 640 MB and a subtraction, about a minute at Idle
      priority. Legs 2,000 to 3,000 and 3,000 to 4,000 give the trend of
      the same ratio.
  - **The deciding test** needs the card. From a stopped state, fork the
    teaching at a lower rate, or at a rate decayed to 0 over about 500
    steps, on the same groups. The order is deterministic, so the
    comparison with the main run is paired, step by step and on the probe.
    That takes card time and the run session's registration.
- **The user's word.** Changing the learning rate, or starting step 7 or the
  legs' matches from an average, is the user's where it changes what is
  trained (prereg:3224-3226). It breaks no Principle. [Labelled after
  verification, 2026-12-19: that line is the run session's own
  registration, not a ruling of the user. The rate was the session's
  choice "for the user to overrule" (prereg:204-206).]

### B2. Four game-sides a step

- **What.** `config.json`: streams 4, group_decisions 2,600. The choice was
  made in step 4: "4 gives twice the steps for 14% fewer decisions a day".
  Step 1 read 7.3 decisions a second with 4 and 8.5 with 8 (prereg:173-176).
- **Why it could slow the fit.** Each step's noise falls with its game-sides
  (B1, evidence 2). By a rough reckoning, in Adam's noise-dominated regime
  twice the game-sides at the same rate lowers the floor about as much as
  dividing the rate by √2. It takes half the steps, and at step 1's rates
  16% more decisions a second.
  - A step's groups are almost all distinct games. Of the groups of 4 in
    chunks 166 and 167, 3.89 and 3.86 games on average, and 14% and 16% of
    all groups hold both sides of one game (`a2_groups.txt`).
  - So the effective batch is about 4 games, not fewer.
- **How big.** No reading separates this from B1. It is the same mechanism.
- **How to measure it cheaply.** Nothing beyond B1's readings. Summing two
  groups' gradients before one step needs no more of the card: a gradient
  already waits in main memory in the loop's pass
  (`tools/pg_game_pass.py:435-443`).
- **The user's word.** Yes: it changes what is taught. The run session
  would register it. [Labelled after verification, 2026-12-19: no ruling
  names the batch. prereg:3224-3226 names the averages and the rate, and
  the group of 4 was the session's choice "for the user to overrule"
  (prereg:204-206). Larger groups by recomputing the activations were
  named to the user on 2026-12-09, and neither taken nor tested
  (prereg:3997-4000).]

### B3. The value head reads the trunk's detached global row

- **What.** The value loss trains the value head alone, on
  `global_ctx.detach()` (`tools/pg_game_pass.py:319`;
  `wesnoth_ai/model.py:1307-1313`; the test at
  `tests/test_pg_game_pass.py:420`).
  - The policy heads read the actor and hex rows
    (`wesnoth_ai/model.py:1332-1342`). Only the value head reads the global
    row (`:1347-1348`).
  - So no loss trains the last layer's global row to carry the outcome.
- **Does it compete with the policy in the trunk?** No. That is the
  registered design (prereg:156-164; the simple loop's,
  `docs/simple_loop_prereg_20261117.md:37-39`).
- **The evidence.**
  - The probe's value_ce read 0.438 at step 4,000 and 0.546 at 4,900. It
    has stayed between 0.438 and 0.653 since step 2,261, with no trend
    (`a2_noise.txt`; `probe.jsonl`: value_ce, value_se).
  - The steps' own reading went from 0.531 over steps 3,001 to 4,000 to
    0.547 over 4,001 to 4,926 (`a2_logstats.txt` §6).
  - On the probe, the head's squared error reads 0.746 at step 4,900
    against the players' logged 0.432 (`probe.jsonl`: teacher_value_se).
  - s1040 reads 0.331 and 0.427 on the same games
    (`players_kl_20261219/readings.jsonl`).
- **What it does to the policy's fit.** Nothing, by construction.
- **What it does to step 7.** The loop weighs a decision by about z − v_t,
  at λ = 0.99 (prereg:341-345). That weight's mean square is the value's
  squared error: 0.75 now against about 0.43 for a teacher-level value, so
  about 1.7 times the variance in the loop's first rounds.
  - The loop also detaches, so the trunk never meets the outcome.
  - The teachers' trunks come from a longer lineage. Which losses reached
    them was not traced here.
- **How to measure it cheaply** (after step 5,100, on the CPU). Fit a fresh
  value head on a frozen student checkpoint's global rows over held-out
  games.
  - If it reaches teacher level, the stall is the head chasing a row that
    the policy keeps moving.
  - If not, the row lacks the information.
  - [Added after verification, 2026-12-19] It is a reading only, and its
    fitted head is used for nothing. It is close in kind to the one-off
    refit of the head that the user declined on 2026-11-23
    (`docs/value_reliability_prereg_20261120.md:372-373`;
    `docs/status.md:235-236`).
- **The user's word.** Yes, for letting the value loss into the trunk, or
  for any change of the registered value design. An outcome-trained value
  is within Principle 3.

### B4. Each step counts the same, whatever its decisions

- **What.** A step's gradient is divided by its own decisions
  (`tools/pg_teach.py:502`). So a decision in a group of 31 decisions
  weighs 83 times one in a group of 2,586 (steps 3,001 on). The loop
  divides by game-sides instead (`tools/pg_game_pass.py:491`).
- **Why it could slow the fit.** The objective under-weights the long game-
  sides, which are the hardest, while the probe reads per decision.
  - The steps' KL by group size, from step 3,001: 0.69 under 500
    decisions, 0.71 at 500 to 1,000, 0.78 at 1,000 to 2,000, and 0.955 at
    2,000 or more (`a2_logstats.txt` §5).
- **How big.** Small. The per-decision KL less the per-step KL reads 0.028
  to 0.036 in every 500-step window since step 2,000 (0.030 over steps
  4,501 to 4,926), and it is not growing (`a2_noise.txt`).
  - Since the noise comes per game-side (B1), equal weight per step of
    about 4 game-sides is close to the weighting that minimises the noise.
- **How to measure it.** Keep reading that gap by window. Growth would say
  the weighting bites.
- **Kind.** A design choice. A change would be the run session's
  registration, and the user's if it changes what is trained.

### B5. A post-norm trunk whose 12 layers start as copies

- **What.**
  - `nn.TransformerEncoderLayer` defaults to post-norm (torch's
    `transformer.py:754`, `norm_first=False`; built at
    `wesnoth_ai/model.py:162-175`).
  - `nn.TransformerEncoder` deep-copies the one layer it is given, so all
    12 start equal (`transformer.py:365`, `:1199-1201`).
  - The packed trunk takes post-norm only (`wesnoth_ai/packed_trunk.py:564-565`,
    `:592-599`).
  - The rest is torch's default initialisation, and a ReLU feed-forward.
- **Why it could slow the fit.** In published comparisons, post-norm deep
  transformers train more slowly than pre-norm ones and lean on warm-up.
  The copies break their symmetry at the first step, since each layer
  reads different inputs.
- **How big.** Not known. The teachers have the same form.
- **How to measure it.** No cheap reading at this shape.
- **The user's word.** Yes: an architectural change. It would also need the
  packed trunk and the card's kernels rebuilt.

### B6. One sampled action a decision as the target; the logged law summaries unused

- **What.** The target is the sampled action. The records also log the
  player's entropy and its masses on end_turn, attack and recruit
  (`wesnoth_ai/pg_records.py:41-56`: H, p_end, p_att, p_rec, p_att_actor).
  The teaching reads only `logp`, and that only for its readings.
- **Why it could slow the fit.** One sample of the law carries less than
  the law, and adds noise from the sampling.
- **How big.** Probably small for the noise.
  - The sampling noise is independent from decision to decision, so it
    would shrink as decisions are added. |g|² does not shrink with
    decisions at 4 game-sides (B1, evidence 2), so this part of a step's
    noise is small.
  - Soft targets taken from stored networks were not assessed beyond that.
- **The user's word.** Yes. Soft targets from stored networks are teacher
  distillation (CLAUDE.md, "The reference player": no teacher is distilled
  before it wins a PURE match; s1040 has, +231.1). Either change changes
  what is taught.
  - [Added after verification, 2026-12-19] Soft targets from round 1040's
    law were proposed to the user on 2026-12-09 and declined: "No, let's
    keep things uncomplicated for now". They are not proposed again unless
    the user raises them (`docs/large_network_prereg_20261204.md:3976-3986`).

## C. Checked, and not a cap

- **Adam's ε (1e-8) is not large against the second moments.**
  - The step gradient is a mean per decision. Its norm of about 2 to 15
    over 160 million parameters puts a typical entry near 1e-4 to 1e-3,
    some 4 to 5 orders above ε.
  - Every group's normalised update sits at 0.135 to 0.196. A group run by
    ε would read near 0.
  - Only parameters with no gradient (the belief head, update 0.0) and
    rows unused for many thousands of steps fall under ε.
  - A direct check of `exp_avg_sq` in `state.pt` waits for a stop (A, the
    caution).
- **One learning rate for every group.** The normalised updates are alike
  across groups (B1, evidence 1). No group is starved or over-driven in
  Adam's terms. The user also keeps one learning rate for the whole
  network (2026-11-21; `docs/archive/status_one_paragraph_20261216.md:85`;
  added after verification, 2026-12-19).
  - A rare embedding row takes a larger normalised step when it is used,
    not a smaller one.
- **The masks, and the inputs of epoch 14 against epoch 15.**
  - **The masks.** In play the masks were the core's, since the games were
    served. The defect in the masks built in Python never reached them
    (`docs/audit_fixes_prereg_20261125.md:1004-1046`). The replay builds
    the masks from the core again.
  - **The masks across encodings.** The players' KL study found no time
    step whose masks differed between a pass with unit rows 2 and one with
    unit rows 3, over 54,516 decisions.
  - **The old advancement rule.** The stored games are of record format 8
    and replay under `advance_without_musthave`
    (`rust/wesnoth_core/src/core_units.rs:165-172`; `lib.rs:696-698`). So
    the positions are those the players saw.
  - **The option rows.** An epoch-14 player saw an advancement option as a
    fresh unit of the new type. That row is a function of the type, which
    the version-3 row carries (`wesnoth_ai/constants.py:236-249`).
  - **The distance term** starts at zero (`wesnoth_ai/model.py:342-343`),
    so it adds to what can be represented and takes nothing away.
  - The student's law can therefore represent the players' law. What it
    must learn is to ignore what it is shown beyond them: the option's
    marker and traits, at the rare advancement choices.
- **The memory.**
  - It has 64 slots, as the players had (`tools/sequence_setup.py:27`).
  - Its gradient is not cut, and shadow rows would read the memory from
    before them (none occur).
  - Its gate starts at 88% retention (`wesnoth_ai/memory.py:37`).
  - Where the gap sits shows no memory locus (D below).
- **The data order.**
  - Rounds 609 to 1027 are mixed by one shuffle, and each game is taught
    once. 19% of the decisions are used so far, so the single pass binds
    nothing yet. A second pass would need its own registration
    (prereg:305).
  - The groups hold near-distinct games (B2).
- **The float16 forward and the loss scale.**
  - The probe on the card reads the CPU's float32 within 6e-5.
  - The scale moved 9 times down and 11 times up over 4,926 steps, between
    1,024 and 8,192 (`log.jsonl`: loss_scale). An overflow re-runs its
    group, so nothing is lost but time.
- **The heads' initialisation.**
  - Default linear layers; the target pointer is q·k/√d
    (`wesnoth_ai/model.py:1340-1342`).
  - The weapon pointer's key and the distance table start at zero
    (`:336`, `:342-343`).
  - The probe before the first step read 5.144 nats, about uniform over
    the legal actions, so nothing started saturated.
- **The size.** 160 million parameters against the teachers' 15.8 million,
  which reach 0.056. Capacity is not what binds.
- **The probe.** It holds 8 games, 15 game-sides and 4,956 decisions. It is
  a crash barrier, as registered. A single probe is a poor tracker, since
  its swing (0.044) is half a leg's fall; 200-step means of the steps' own
  readings track better.

## D. Where the gap sits on the probe

These come from the players' KL study's per-decision pair rows, s1040
against the student at step 4,000, on 4,956 decisions (`a2_where.txt`). The
gap is the student's KL less s1040's at each decision: 0.722 a decision in
all.

| Split | Share of the gap | Gap a decision | Student's entropy | s1040's entropy |
|---|---|---|---|---|
| Moves (3,089) | 85.4% | 0.989 | 1.893 | 0.895 |
| Recruits (397) | 7.6% | 0.689 | 1.783 | 1.030 |
| Attacks (1,135) | 6.9% | 0.219 | 0.716 | 0.329 |
| end_turn (335) | 0.0% | −0.001 | 0.861 | 0.462 |
| Player's entropy under 0.1 (1,019) | 4.6% | 0.163 | 0.426 | 0.034 |
| Player's entropy 0.5 to 2.0 (2,898) | 75.2% | 0.82 to 1.03 | 1.73 to 2.17 | 0.80 to 1.33 |
| First decision of a turn (342) | 7.4% | 0.774 | 1.893 | 0.997 |
| Later decisions of a turn (4,614) | 92.6% | 0.67 to 0.75 | 1.49 to 1.53 | 0.72 to 0.74 |

- **By turn.** By the side's turn (0-2, 3-6, 7-12, 13-20, 21 on), the gap
  a decision is 0.52, 0.83, 0.68, 0.77 and 0.73. It does not grow late in
  the game.
- **Where s1040 is near-certain** (entropy under 0.1, 20% of decisions),
  the student gives s1040's choice about 0.88 of its mass.
- **The legal count.** Within moves, the number of legal actions barely
  relates to the gap (correlation 0.03).
- **What it says.** The student over-spreads where the players' law is
  spread, mostly among moves. A student fitted by cross-entropy that is
  still under-fit does this. Nothing points at the memory (little excess at
  a turn's first decision: 0.774 against 0.67 to 0.75), at long games' late
  phases, or at inputs a structure blocks.

## E. Cheap measurements, in order

| # | What | Finding | Cost and when |
|---|---|---|---|
| 1 | Departure 15's averages: d at 0.99 and 0.998 | B1 | Registered. Rows count from step 5,200, and 16 at 0.99 by about step 8,200 |
| 2 | The drift between the legs' `pi.pt` (4,000 to 5,000, 3,000 to 4,000, 2,000 to 3,000) against a pure-noise walk's ~32 (first written ~40; corrected after verification, 2026-12-19) and a steady drift's ~228 | B1, B2 | CPU, about a minute a pair, read only, after step 5,100 |
| 3 | The per-decision less per-step KL by window (this folder's `a2_noise.py`) | B4 | Plain Python, seconds, any time |
| 4 | A fresh value head fitted on a frozen checkpoint's global rows | B3 | CPU, minutes to an hour at Idle on 4 threads, after step 5,100 |
| 5 | Adam's `exp_avg_sq`: the share under 10 ε | C | CPU, minutes, from `state.pt` read at a stop |
| 6 | A fork at a lower or decaying rate on the same groups, paired with the run | B1 | Card time, a registration, and the user's word for any use of the result in what is trained |

## F. What needs the user's word

- Any change of the learning rate or its schedule, of the step's batch
  (streams, summing groups), of the loss's weighting or targets (soft
  targets, the logged law summaries), or of the value's detachment. Each
  changes what is trained (prereg:3224-3226).
- Starting step 7 or the legs' matches from an average of the weights.
- A pre-norm trunk, or any other change of the architecture.
- Soft targets from stored networks also fall under the ruling on
  distilling a teacher.
- [Labelled after verification, 2026-12-19]
  - prereg:3224-3226 is the run session's registration, and it names the
    averages and the learning rate, not the batch or the weighting. The
    group of 4 and the rate were the session's choices "for the user to
    overrule" (prereg:204-206).
  - Soft targets from round 1040's law were proposed to the user on
    2026-12-09 and declined (prereg:3976-3980). They are not proposed
    again unless the user raises them.

Nothing proposed here shapes the reward, fixes a prior or a decode rule, or
uses search (Principle 3; the rulings of 2026-10-06 and 2026-09-05).

## Files (in this folder)

- `a2_audit.md`: this report.
- `a2_logstats.py` / `.txt`: decisions a step, the weighting, |g|² against
  1/decisions, Adam's normalised updates, the probe's swings, the loss
  scale, the value readings.
- `a2_noise.py` / `.txt`: |g|² by game-sides and decisions, the weighting's
  gap by window, the probe's value series.
- `a2_where.py` / `.txt`: where the gap sits, from the pair rows.
- `a2_groups.py` / `.txt`: chunks 166 and 167 re-dealt, checked against the
  run's counts.
- Copies, read by the scripts: `log.jsonl`, `probe.jsonl`, `legs.json`,
  `config.json`, `run_teach_copy.log` and `pair_s1040_leg4000.json.gz`.
- `jobs.log`: the "a2" lines give each Python run's start and length.

## Changes after verification (2026-12-19)

The verification pass (`v1_curves`, `v2_pairs`, `v3_walk` and `v4_misc` in
this folder) confirmed every code citation here and reproduced the
numbers. These corrections follow from its findings. Each is marked in
place, made with the Edit tool, with no python run.

1. **B1, the drift check.** The pure-noise reference is about 32 at the
   run's step norm, not 40 (`v3_walk.txt`).
2. **B1, evidence 2.** The flat run of |g|² within 4 sides is confounded
   by difficulty. With `policy_ce` held fixed, 20 to 28% falls with
   decisions (`v2_pairs.txt`).
3. **B1, evidence 1.** v's lag and idle coordinates lower the normalised
   update as well as heavy tails do. t3 tails lower it to 0.227 only.
4. **Summary and B1, "How big".** The draft's 0.02 to 0.03 holds under
   its second-order reading only. 0.16 is an extrapolation, not a bound.
5. **Summary, B1, B2 and F, whose decision.** Each is now labelled by its
   source. B6 and F record that soft targets were declined on
   2026-12-09.
6. **B3.** The value-head refit is a reading only, close in kind to the
   refit the user declined on 2026-11-23.
7. **C.** Adds the user's one learning rate (2026-11-21).
8. **Summary and D.** The gap at a turn's first decision is "barely
   larger", not "no larger".
9. **E, item 2.** ~32, not ~40.
