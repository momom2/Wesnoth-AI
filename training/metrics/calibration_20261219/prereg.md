# The calibration reading, 2026-12-19: registration

Written 2026-12-19 21:21 (local time, +0100), while the teaching run was on
step 4,902 and before any reading. The folder is
`C:/Users/momom2/wt/audit_20261218/calibration_20261219`. It is not under git.
The reading reuses the players' KL folder
(`training/metrics/players_kl_20261219`, read only, imported through
`sys.path` from `K1_REPO`).

## The question

The players' KL folder read each network's KL from the teaching probe's
players. These are KL(player ‖ network), in nats a decision, over the probe's
4,956 decisions (8 held-out games, 15 game-sides):
- s1040: 0.1071;
- s1024: 0.0973;
- leg4000: 0.8287.

That KL mixes two things:
- **Calibration.** The law is too flat or too sharp, and a temperature fixes
  it.
- **Ranking.** The network orders the actions differently, and no
  temperature fixes it.

This reading splits the two for each network, at each decision. It also
reads how often the network's greedy decode picks the players' action. The
student's leg matches are played at `raw:t1`, while the reference plays and
is judged at `raw:t0+eo-1.5`. So it matters whether the student's gap is
calibration, which greedy play does not see, or ranking, which it does.

## What is measured

### Networks

They are read in this order:
1. **s1040.** Loop round 1040, a teacher. It reads +209.6 ± 14.6 Elo at
   `raw:t1` and +231.1 ± 15.1 at the reference's decode, both PURE against
   `own2`.
2. **s1024.** Loop round 1024, a teacher. It reads +203.5 ± 14.4 at
   `raw:t1`.
3. **leg4000.** The larger network at teaching step 4,000 (`legs/step_004000/pi.pt`).
   It reads −31.3 ± 12.3 at `raw:t1` (legs.json, 800 decisive games).
4. **leg5000.** `legs/step_005000/pi.pt`, read only if its checkpoint exists
   when its turn comes. If it does not, it is recorded as not read, with why.

### The pass

The pass is the players' KL folder's own:
- `k1_pair.make_pass` and `k1_pair.run_pass` build `k1_read.ReadPass` on the
  run's `config.json` (64 slots, 4 streams, 2,600 decisions a group, packed).
- They read the probe's games (`k1_read.probe_games`), forward only, on the
  CPU in float32.
- At every time step, `k1_pair`'s patch of `tools/pg_game_pass.py`'s
  `action_log_probs` calls this folder's hook, `c1_step.StepReader`.

The reading takes the following at each of the 4,956 decisions.

### 1. The logged action's log probability under the network's law tempered at tau

The grid is tau ∈ {1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4}. A fine search for the
best tau follows (below). There are three forms.

- **(a) Primary: the law the project's sampler draws from at temperature tau.**
  Reading `tools/raw_player.py` showed that the sampler tempers the *joint*
  law over the legal actions, not each factor:
  - `pick_index` (`tools/raw_player.py:66-76`) takes the compact list's
    priors.
  - It computes `logp = np.log(np.maximum(priors, 1e-300)) / temperature`,
    subtracts the max, exponentiates, normalizes and draws (`:72-76`).
  - The priors are the products of the factors' float32 softmaxes, in
    float64 (`wesnoth_ai/server_priors.py:403`), over the compact legal list
    (`:347-363`).
  - `RawPolicyPlayer._select_compact` (`tools/raw_player.py:141-155`) hands
    them to `_choose` (`:157-161`), which applies the end_turn offset and
    then `pick_index`.

  So form (a) is q_tau(a) ∝ prior(a)^(1/tau) over the compact list, computed
  by `pick_index`'s own lines:
  - the law is captured through a stand-in for its generator
    (`c1_step.sampler_law`);
  - it is held against the same lines normalized in the log domain
    (`c1_step.sampler_log_law`), which is what is stored.

  The task's wording ("per-factor tempering the way the sampler applies a
  temperature") assumed the sampler tempers each factor. It does not. Form
  (a) follows the sampler, and per-factor tempering is form (c).

- **(b) A cross-check: joint tempering, exact.** It is q^(1/tau)/Z over every
  mask-legal (actor, type, target, weapon), built from the factors' float32
  log laws:
  - `c1_step.joint_flat` builds the layout in the compact list's order
    (`wesnoth_ai/server_priors.py:357-363`): per actor, the attacks
    hex-major with the weapon inner, then the moves, the recruits and
    end_turn.
  - The law is normalized with a logsumexp per decision.

  It differs from (a) only in rounding and in entries whose float32 factor
  underflows to 0, which (a) leaves out (`server_priors.py:347-356`).

- **(c) Recorded, secondary: each factor tempered on its own.** Each factor's
  log law (actor; type; attack, move or recruit target; weapon) is divided by
  tau and normalized again over its legal entries
  (`wesnoth_ai/own_loss.py`'s `_log_softmax_masked`). No `raw:tT` decode does
  this. It is what scaling the heads' logits would do.

From these come:
- **KL(player ‖ q_tau),** estimated as the mean over decisions of
  (logged log p_player − log q_tau(logged action)). The players' log
  probability is the record's own (`PGPosition.logp`), as `teacher_kl` reads
  it.
- **Each tempered law's entropy,** and the players' own law entropy from the
  records (`H`).

### 2. The greedy decode

It is `RawPolicyPlayer._choose` at temperature 0, called through the
sampler's own functions: `pick_index(shift_end_turn_prior(priors, is_end, offset), 0.0, None)`.

At temperature 0, `pick_index` returns `int(priors.argmax())`
(`tools/raw_player.py:70-71`), the first largest prior in the compact list's
order. It is read at two offsets:
- **At offset 0, as `raw:t0` decodes.** `shift_end_turn_prior` returns the
  priors unchanged at offset 0 (`tools/raw_player.py:53-54`).
- **At the reference's offset,** read from `configs/reference_player.json`
  (−1.5; the reference's decode is `raw:t0+eo-1.5`). `shift_end_turn_prior`
  adds the offset to end_turn's actor logit exactly:
  - p' = sigmoid(logit(p_end) + offset);
  - every other prior scales by (1 − p')/(1 − p_end) (`:44-63`).

At each decision this records:
- the greedy action;
- whether it is the logged action (`greedy_eq`, `greedy_eo_eq`);
- the network's own probability of it (`q_greedy`, `q_greedy_eo`);
- the gap between the two largest log priors (`margin`; ties are counted).

**G** is the mean of `greedy_eq` over decisions. Its expectation is the
players' mean probability of the network's greedy action.

### 3. By kind

Items 1 and 2 are also read by the logged action's kind (attack, move,
recruit, end_turn), together with the greedy action's kind against the
logged action's.

### 4. Entropy

Entropy is read at tau = 1 and at the best tau, for forms (a) and (b).
Form (c)'s entropy is read on the grid only.

### Errors

Every mean has a standard error clustered by the probe's 8 games
(`k1_sum.clustered`):
- The best tau, its KL and C have jackknife errors over the 8 games, for (a)
  and (c). Form (b)'s best tau is a point, held against (a)'s.
- A student's G against s1040's is a paired difference on the same
  decisions, clustered.
- Between each pair of networks read, the summary prints the share of
  decisions whose greedy actions are the same action, at both offsets.

### The search

The search runs over beta = 1/tau in [0.5, 5] (tau 0.2 to 2.0), by golden
section to 1e-7 (`c1_calc.py`):
- −log q_beta(a) = −beta·s_a + logsumexp(beta·s) is convex in beta. So is
  form (c)'s sum of such terms. So the minimum is the only one.
- A best value at a bound is flagged (`edge`).
- It runs after the pass, on the stored laws (`c1_rows/<mode>_<net>.npz`).

## When it runs, and why

Only in the teaching's steps 5,101 to 5,380, by its `log.jsonl`. The guard
(`c1_guard.py`) checks before torch or the model code is imported, before each
checkpoint, replay and group, and at every time step. It reads:
- **GO** when LEG_OPEN stands in the run's folder, no STOP does, pause F's
  folder is absent or holds ENDED (as `k1_guard.py`), and the last logged step is in
  5,101 to 5,380.
- **WAIT** when the step is below 5,101, a STOP stands, LEG_OPEN does not, or
  the log holds no step. It sleeps 60 s, logs why, and asks again. A group
  dropped by a wait is read again from its start (`k1_pair.run_pass`).
- **END** when the step is past 5,380. It is read first and does not wait.
  The network being read and every network after it are recorded as not
  read, with why and the run's step.

Why these steps:
- **Not before 5,101.** The run session registered that from step 4,901 to
  step 5,100 no CPU job of the project's sessions runs beside the run but
  short ones (`docs/large_network_prereg_20261204.md:7402-7403`, in the entry of
  20:51 at `:7391`; change 7 at `:3329-3356`). Steps 4,901 to 5,000 are departure 15's second window
  before for its speed line (h). Steps 5,001 to 5,100 are departure 15's
  window after (`:7389-7390`). The copies-in-queue mode's draft departure
  takes that same window as its window before
  (`wt/audit_20261218/mode_departure_draft.md:138`).
- **Not after 5,380.** That draft stops the run at step 5,400
  (`mode_departure_draft.md:6`, `:112`; the mode's move comes no earlier
  than 5,400, `docs/large_network_prereg_20261204.md:7234-7237`). Its window
  after would start at 5,401, and its (d) allows no CPU job of the project's
  sessions while either window's steps are taken
  (`mode_departure_draft.md:159`). Ending at 5,380 leaves 20 steps (about 25
  to 35 minutes) before the stop, so no reading runs in the stop or after.
- **What it lies beside, recorded.** Two readings fall inside the window:
  - Departure 15's first 400-step window (5,001 to 5,400) is read at the
    stop for its lines (a), (e) and (f).
  - The draft's "last 100 counting steps before the stop" (5,301 to 5,400)
    are recorded and do not decide (`mode_departure_draft.md:138`).

  Each network's row in `c1_readings.jsonl` holds its start and end times
  and the run's step at each, so the run session can set them beside those
  readings.
- **If the run session moves those windows,** this window moves too, by a
  numbered departure written here before it takes effect.

**Conduct:**
- Idle priority, 4 threads (OMP, MKL, OPENBLAS and RAYON at 4,
  `torch.set_num_threads(4)`, 1 interop thread), per CLAUDE.md's rule for
  CPU work beside a run. No GPU.
- The networks are read one at a time.
- The repository's `.venv` python, with `PYTHONDONTWRITEBYTECODE=1`.
- From the players' KL folder's costs (about 450 s for a small network's
  pass, about 3,900 s for the student's), with this hook's extra work per
  step, the whole reading should take about 2.5 to 4 hours. That is against
  280 steps of 75 to 105 s, so 6 to 8 hours of window.

## Sanity (each network; c1_post.py)

1. **At tau = 1, each of forms (a), (b) and (c) reproduces readings.jsonl's
   `teacher_kl` within 1e-4 nats:**
   - s1040: 0.10712;
   - s1024: 0.09732;
   - leg4000: 0.82865.

   The counts must also match: 4,956 decisions, 15 game-sides.
2. **leg5000, which has no CPU row, is held to the card.** The pass's
   `teacher_kl` and `policy_ce` must be within 0.005 nats of probe.jsonl's
   step-5,000 row (float16 on the card; `k1_read.SANITY_NATS`), with the
   same counts. leg4000 is held to probe.jsonl's step-4,000 row as well
   (0.82860).
3. **The logged action's log probability, each way, matches the pass's own:**
   - from the factors (`k1_pair.logged_logp`): within 1e-5;
   - forms (b) and (c) at tau = 1: within 1e-5;
   - form (a)'s compact prior: within 1e-5 × max(1, |log p|). It is a
     product of float32 softmaxes, and the pass sums float32 log-softmaxes.
4. **Every law's total is 1 within 1e-5:** the factors, the compact priors,
   and each tempered law of (a), (b) and (c) on the grid.
5. **Zero counts:**
   - the logged action is missing from the compact list;
   - the logged action is not legal in (b)'s layout;
   - a factor of the logged action is not legal;
   - a check is NaN.
6. **Each decision's difference against the pass's own per-game-side
   accumulators:** within 1e-9.
7. **In the one-game check (`--game s0678`), for s1040, s1024 and leg4000:**
   - the pass's per-decision differences are within 1e-6 of the players' KL
     folder's `k1_rows/game_<net>.json`;
   - each form's mean at tau = 1 is within 1e-4 of their mean.

A FAIL ends the reading. The networks after it are recorded as not read, and
nothing is read from a failed network until the cause is found and recorded.
Recorded, not failing:
- the decisions where (a)'s and (b)'s greedy actions differ;
- those where the offset changes the greedy action;
- exact and near ties (margin below 1e-6);
- compact lists shorter than the mask's count.

## How the result reads

All numbers below are form (a) and G at offset 0 (`raw:t0`), with G at
−1.5 beside it.

- **Calibration share C = 1 − KL(tau*)/KL(1).**
  - The teachers are expected near C = 0, tau* about 1. The probe's players
    sampled at `raw:t1` from networks of the same loop.
  - **A student with C ≥ 0.25 and tau* < 0.8 is too flat.** Part of its KL is
    calibration, and its greedy and low-temperature play may be stronger than
    its `raw:t1` leg matches show.
  - **C < 0.10: the gap is ranking.** No temperature closes it.
  - Between the two lines, nothing is read. C ≥ 0.25 with tau* ≥ 0.8 has no
    registered reading.
- **G, the student's less s1040's, on the same decisions.**
  - **Within 0.05 (or above):** its greedy play may be near teacher level.
  - **More than 0.15 below:** it is not.
  - Between the two lines, nothing is read.

**This is information for the run session only.** The KL, C and G are
proxies, and proxies are crash barriers, never verdicts (CLAUDE.md,
Principle 1):
- Nothing here is a strength claim.
- Nothing here changes the run, its pin, its decode or what it teaches.
- At most, the run session may be recommended a PURE match of the student
  at the reference's decode (`raw:t0+eo-1.5`, CLAUDE.md "Strength claims").
  Whether to play one, and its registration, are the run session's.

The result is recorded here either way.

## Outputs and how to run

Run from the Bash tool, each in the background (they wait for the window):

    cmd //c 'C:\Users\momom2\wt\audit_20261218\calibration_20261219\c1_read.cmd --game s0678'
    cmd //c 'C:\Users\momom2\wt\audit_20261218\calibration_20261219\c1_sum.cmd --mode game'
    cmd //c 'C:\Users\momom2\wt\audit_20261218\calibration_20261219\c1_read.cmd'
    cmd //c 'C:\Users\momom2\wt\audit_20261218\calibration_20261219\c1_sum.cmd'

1. **The one-game check first.** It covers s1040, s1024 and leg4000, against
   the players' KL folder's game rows. Every network must read PASS before
   the probe runs.
2. **Then the probe:** every network in turn. A network that
   `c1_readings.jsonl` holds already is skipped unless `--again` is given.

The files it writes:
- the log: `c1_read_<arguments>.log`;
- the rows: `c1_readings.jsonl` (probe) and `c1_checks.jsonl` (one game);
- the per-decision rows and the laws: `c1_rows/<mode>_<net>.json` and
  `.npz`;
- the summary (numpy, no torch): `c1_sum.txt` and
  `c1_sum_--mode_game.txt`.

The torch-free tests are `c1_tests.cmd`, which writes `c1_guardtest.log` and
`c1_posttest.log`.

## What only the run settles

- **`c1_step.py` and `c1_pass.py` (torch) have not run.** The rule for steps
  4,901 to 5,100 allowed no torch process when this was written. The
  one-game check is their first run, and its sanity bars are the test.
- **The CPU cost of the hook** per time step, and so the whole reading's
  time.
- **Whether underflowed entries leave the compact list** (form (a) against
  (b)) for any network.
- **Greedy near-ties.** The matches serve in float16 on the card, and this
  reads float32 on the CPU. Near-ties are counted, not resolved.
- **leg5000's checkpoint** at `legs/step_005000/pi.pt`, its `teaching` step,
  and probe.jsonl's step-5,000 row under departure 15's pin.
- **The code the reading runs on** is the repository's working tree at
  `K1_REPO` when it runs (its version is recorded in each row). The players'
  KL readings were taken at 18114ac8 and 6c479e0e. A change to the pass's
  code since then would show in sanity bar 1.

## Changes before any reading (2026-12-19, 22:05, the run on step 4,922)

Written after a review of this folder, before any reading. No torch process
of this folder's has run, and neither `c1_readings.jsonl` nor
`c1_checks.jsonl` exists. Where a change below contradicts the text above,
the change holds. The registration's time and the text above stay as
written.

### 1. One process at a time, in order (review finding A)

- `c1_read.py` takes `c1_read.lock` before anything else, created with
  `O_CREAT|O_EXCL` and holding its pid, start and arguments
  (`c1_record.take_lock`). It removes the lock at its end
  (`release_lock`). It refuses to start while a live reading holds the
  lock. A lock whose pid is no longer a live python process is taken over,
  with a warning in the log.
- The probe refuses to start unless `c1_checks.jsonl`'s last "read" row for
  each of s1040, s1024 and leg4000 reads sanity PASS
  (`c1_record.game_checks`). Once the code is read at GO, it also refuses
  unless those rows ran on the same code as its own (change 5). A refusal
  writes "not read" rows, with why.
- `c1_sum.py` waits while a live reading holds the lock, and while the
  guard's summary reading is not GO (change 2). It waits at most 8 hours,
  then refuses.
- The four commands run strictly one after another (the run instructions
  below replace "Outputs and how to run").

### 2. When the reading runs (findings B and F, nits 1 and 4)

This replaces "When it runs, and why" where the two differ.

- **The window, exactly.** The reading works only while the run takes steps
  5,101 to 5,380. The guard reads GO only while the last logged step is
  5,100 to 5,379, and END once step 5,380's row is logged. Before this
  change, GO held while 5,101 to 5,380 were logged, so the reading ran while
  steps 5,102 to 5,381 were taken. The step is read at most every 10 s, so a
  check may see a new step up to 10 s late.
- **Each teaching process's first 100 counting steps.** The run's deciding
  speed windows count "counting steps", not step numbers:
  - departure 15's (h) window after is the first 100 counting steps after
    its relaunch (`training/metrics/ema_reading_20261219/d15_draft.md:95`,
    `:118-120`);
  - the copies-in-queue mode's draft window before is the first 100
    counting steps of the latest process that holds 100 by its stop
    (`wt/audit_20261218/mode_departure_draft.md:138-139`).

  Either window moves past step 5,100 if a step of 5,001 to 5,100 does not
  count, or if the teaching tool starts again after step 5,000 (a yield to
  the user's programs does this). So the guard WAITs until the teaching
  process that LEG_OPEN marks holds 100 counting steps. These are the
  log.jsonl rows whose "time" is at or after LEG_OPEN's and whose
  "layers_together" is true. The runner writes LEG_OPEN at each start of
  the tool (`scripts/teach_legs_local.py:315-320`) and removes it at each
  end (`:371`).
- **LAUNCH_WAIT.** The guard WAITs while it stands. The tool then runs
  serialized, its steps do not count, and the runner writes no LEG_OPEN
  (`:313-320`).
- **The averages' probe.** The guard WAITs while the last logged step is a
  multiple of 200. The averages' probe of that step runs before the next
  step is taken (`tools/pg_teach.py:641-643`, `tools/pg_ema.py:292`), and
  departure 15's lines (a) and (d) read its rows. In the window that is step
  5,200 alone. It costs the group in flight, read again after, and about
  6.5 minutes of waiting: the raw probe and the averages' two readings,
  about 390 s (`d15_draft.md:271`).
- **Safe reads (nit 4, done another way).**
  - The guard never opens LEG_OPEN. It reads the file's time, which is the
    tool's start, as the file's first line says: the runner renames a
    temporary file into place (`scripts/teach_legs_local.py:316-320`).
  - It opens log.jsonl only while LEG_OPEN stands and log.jsonl's file
    time is later than LEG_OPEN's. The tool's start, which may write
    log.jsonl again by a rename (`tools/pg_teach.py:383-405`), is then past.
    On Windows a rename over a file another process holds open fails, so a
    read at that moment could end the tool's start in an error.
  - END is read only from a step read this way. A reader that has never
    read the log WAITs instead.
  - probe.jsonl, which the tool's start also writes again, is read once
    per network, right after the guard reads GO (`c1_pass.probe_rows`).
- **The summary** (`c1_sum.py`) waits by the same rules without END. It
  also waits while the last logged step is 5,380 to 5,400, so the 20 steps
  before the mode's draft stop at 5,400 (`mode_departure_draft.md:6`) and
  the stop itself stay clear of every job of this folder's. After the stop,
  the next process's first 100 counting steps (the mode's window after)
  keep it waiting too.
- **Started only once step 5,100 is logged (finding F).** The later agent
  does not start `c1_read.cmd` before the window. It polls `c1_state.cmd`
  (stdlib only, under a second, Idle priority) and starts the first reading
  once it prints `reading: go`. These polls are short jobs of this
  folder's; the agent records them with their times.

### 3. What it lies beside, in full (finding E)

This replaces the bullet "What it lies beside, recorded" of "When it runs,
and why".

- Departure 15's first 400 counting steps (steps 5,001 to 5,400 if every
  step counts, `d15_draft.md:94-97`) are read against its lines (a), (d),
  (e) and (f) (`:101`, `:107`, `:110-113`, `:116`):
  - (a) is the averages' probe rows' `seconds`. Their probe step in the
    window, 5,200, is kept clear (change 2). Expected: 1.25% of the steps'
    `seconds`, against a 2% line (`:100-101`).
  - (d) is the swap's seconds at a probe step: 5,200's is kept clear.
  - (e) is the whole added time over the window: (a), (b)'s rise in
    `apply_seconds`, and (c). (b) is read over the first 100 counting steps
    after the relaunch, which are kept clear. (c) is the `ema.pt` saves'
    seconds, about 12 saves every 200 steps at 1 to 3 s each (`:106`), some
    of them in the window beside this reading. Expected: 1.46 to 1.72%,
    against the run session's line, recommended at 2.5% (`:109-110`).
  - (f) is the tool's own private bytes. Another process's work does not
    enter them.
- The mode draft's note-3 D, over steps 5,201 to 5,400 (its (e),
  `mode_departure_draft.md:160`), and its last 100 counting steps before
  the stop (5,301 to 5,400, `:138`) are recorded and do not decide.
- Each network's row holds its start and end times and the run's step at
  each. The summary prints its own start and end the same way.

### 4. Bars on the tempered numbers (finding C)

These are added to "Sanity" as bars 8 to 11. Each is a FAIL.

8. **Forms (a) and (b) against each other.** At each decision whose
   compact list and joint layout hold as many entries (`c1_post.ab_gaps`),
   the two forms' log probability of the logged action, and their tempered
   laws' entropies, agree within 1e-4 nats at every grid point. They must
   be held against each other at one decision at least. The other
   decisions, where a float32 factor underflowed to 0, are counted
   (`ab_not_compared`), not failed.
9. **`pick_index`'s law against its own lines in the log domain:** within
   1e-9 nats.
10. **The stored laws against the rows.** Each form's mean KL on the grid,
    from the laws the search reads (`c1_rows/<mode>_<net>.npz`), agrees
    with the rows' mean:
    - within 1e-6 nats for (a);
    - within 1e-5 for (b), which is stored as float32;
    - within 1e-5 for (c), whose rows are tempered in float32. The review
      proposed 1e-6 ("What was not taken", below).
11. **Forms (a) and (b)'s best tau:** within 1e-3, when neither form misses
    a decision.

### 5. The code (finding D)

This changes "The code the reading runs on".

- The reading reads the code (`c1_code.identity`; git, read only, with
  `--no-optional-locks`) at GO, before torch is imported, and at each
  network's start and end. It reads:
  - HEAD, recorded;
  - a digest of the git blobs the reading can import: tools/, wesnoth_ai/,
    configs/, and the players' KL folder's .py files;
  - the working tree's changes to those files (`git status --porcelain`);
  - the sha256 of each file of the installed Rust core.
- It refuses to start, with "not read" rows, if the working tree's code
  differs from HEAD's.
- A network's sanity FAILs if the code at its start or end differs from the
  process's.
- The probe refuses unless the one-game check ran on the same code.
- Read today at 792066e5: digest a46731720e54, 310 files, no changes. The
  pass's code under tools/, wesnoth_ai/ and configs/ is the same as at
  18114ac8 and 6c479e0e, apart from `wesnoth_ai/__init__.py`.

### 6. Smaller changes (nits 2, 3 and 5)

- `pass.replay.max_abs` is renamed `sum_of_groups_max_abs`: k1_pair sums the
  groups' maxima under that key (`k1_pair.py:265`, `:271`).
- A failure in the setup (the probe's digest check, an import) writes "not
  read" rows, with why.
- The greedy margin is read at the reference's offset too (`margin_eo`), and
  its ties are counted (`greedy_eo_exact_ties`, `greedy_eo_near_ties`).
  These are recorded and do not fail.

### 7. How the result reads (finding G)

This replaces the lines of "How the result reads". The rest of that section
stands.

- **A line is read only when the point and its interval of two standard
  errors lie on the same side of it.** Otherwise the reading is "between the
  registered lines".
  - Too flat: C − 2 SE ≥ 0.25 and tau* + 2 SE < 0.8.
  - Ranking: C + 2 SE < 0.10.
  - G less s1040's, near teacher level: d − 2 SE ≥ −0.05.
  - G less s1040's, not near: d + 2 SE < −0.15.
  - C ≥ 0.25 with tau* ≥ 0.8, as points, still has no registered reading.
- **The teachers' baseline.** The probe's players come from rounds 609 to
  1027, and a later network may be sharper or flatter than their mixture.
  - If s1040's C (form a) is 0.10 or more, every other network's C lines
    are read on its C less s1040's and its tau* over s1040's
    (`c1_sum.relative`). Their errors are paired jackknife errors by game,
    and the thresholds are the same.
  - Below 0.10, the lines are read on the network's own C and tau*.
  - Both are printed either way, and the registered one is marked.

### 8. Tests (nit 6)

- **The gates' test (`c1_guardtest.py`): 56 of 56 pass.** It covers:
  - the window's edges (the last logged step 5,099, 5,100, 5,379 and
    5,380);
  - END from a step read safely, and none without one;
  - WAIT on a STOP, no LEG_OPEN, LAUNCH_WAIT, a pause folder without ENDED,
    a process that has not yet written log.jsonl (the log then never
    opened), no step, and step 5,200;
  - a new process's first 100 counting steps: rows of an older process, and
    rows whose layers were apart, do not count;
  - the summary's reading, the log read from its end, `blocked` and
    `wait_clear`, and the step cache;
  - the lock and the probe's gate on the one-game check;
  - the code's identity at `K1_REPO`.

  Read only, it gives the real run's reading as WAIT: "the run's step 4921
  is logged: its step 4922 is before the window's first step 5101".
- **The post-pass test (`c1_posttest.py`): 40 of 40 pass.** Its made-up
  target laws now depend on the actor, so form (c) differs from (a) and
  (b), and the test tells the forms apart. Form (b) is stored as float32.
  The test covers:
  - each new bar's PASS, and a FAIL on its breach;
  - the readings' lines with their 2-SE intervals, and the paired reading
    relative to s1040.
- **What neither test covers:** neither runs `c1_step.py` or `c1_pass.py`.
  The post test's laws are made up, so only the one-game check reads
  whether the real compact list and joint layout agree (bars 8 and 10).

### What was not taken, or was taken another way

- **HEAD equality (finding D).** Records on main move HEAD without touching
  the code, so requiring it would end the reading on a log entry. The digest
  of the importable code takes its place, and HEAD is recorded.
- **rust/'s sources (finding D).** What runs is the installed wheel, whose
  files are hashed.
- **1e-6 for (c)'s grid bar (finding C).** (c)'s rows are tempered in
  float32 by `_log_softmax_masked`, while the search reads float64. With no
  fault they can differ by about 2e-6 nats a decision at tau 0.4 (an
  estimate from float32's rounding, not measured), so a bar of 1e-6 on the
  mean could fail a sound reading. The bar is 1e-5, as
  (b)'s.
- **LEG_OPEN's first line (finding B).** The guard reads its file time
  instead, which is the same to the second, so it never holds LEG_OPEN
  open.
- **"Less than 5 minutes old" (nit 4).** The file-time rule above replaces
  it, and does not depend on how long the tool's start takes.

### The run instructions (these replace "Outputs and how to run")

Run each from the Bash tool, in the background, only once the one before it
has ended:

0. **Wait for the window.** Poll every 10 to 15 minutes:

       cmd //c 'C:\Users\momom2\wt\audit_20261218\calibration_20261219\c1_state.cmd'

   Go on once it prints `reading: go`. Expected: after step 5,100 is logged
   and the process begun at departure 15's relaunch holds 100 counting
   steps. Before that come the leg's end at step 5,000, departure 15's
   stop and relaunch, and the run session's quiet steps 5,001 to 5,100.
1. **The one-game check:**

       cmd //c 'C:\Users\momom2\wt\audit_20261218\calibration_20261219\c1_read.cmd --game s0678'

   - Expected: about 5 to 15 minutes. The k1 pass took 27 s, 26 s and
     242 s on this game; this hook adds an unmeasured cost.
   - Each network must read sanity PASS, against `k1_rows/game_<net>.json`
     (2 game-sides, 351 decisions): s1040 0.17093, s1024 0.15862, leg4000
     0.74536, each form at tau = 1 within 1e-4 and each decision within
     1e-6. Bars 3 to 6 and 8 to 11 apply too.
2. **Its summary** (seconds):

       cmd //c 'C:\Users\momom2\wt\audit_20261218\calibration_20261219\c1_sum.cmd --mode game'

   It writes `c1_sum_--mode_game.txt`.
3. **The probe:**

       cmd //c 'C:\Users\momom2\wt\audit_20261218\calibration_20261219\c1_read.cmd'

   - Expected: s1040 and s1024 about 8 to 20 minutes each (k1's pass took
     433 s and 447 s); leg4000 about 65 to 100 minutes (k1's took 3,926 s);
     leg5000 as leg4000. In all about 2.5 to 4 hours, plus the wait at step
     5,200.
   - Sanity, at 4,956 decisions and 15 game-sides:
     - bar 1, each form at tau = 1 against readings.jsonl, within 1e-4:
       s1040 0.10712, s1024 0.09732, leg4000 0.82865;
     - bar 2, the pass against probe.jsonl, `teacher_kl` and `policy_ce`
       within 0.005: leg4000 against step 4,000's row (0.82860 and
       1.57066); leg5000 against step 5,000's row;
     - bars 3 to 6 and 8 to 11.
4. **Its summary** (under a minute once it runs):

       cmd //c 'C:\Users\momom2\wt\audit_20261218\calibration_20261219\c1_sum.cmd'

   It writes `c1_sum.txt`. If the probe ends at the window's end (step
   5,380 logged), the summary waits through steps 5,381 to 5,400, the stop
   and the next process's first 100 counting steps: about 3 to 4 hours at
   about 108 s a step. It gives up after 8 hours and says so.

**Files written:** `c1_read_<arguments>.log`, `c1_checks.jsonl`,
`c1_readings.jsonl`, `c1_rows/<mode>_<net>.json` and `.npz`, `c1_sum*.txt`,
and `c1_read.lock` while a reading lives. The torch-free tests are
`c1_tests.cmd`, which writes `c1_guardtest.log` and `c1_posttest.log`.

### What only the run settles, beyond the list above

- **Bars 8 and 10 on real laws:** whether the compact list and the joint
  layout hold the same entries at most decisions, and whether the stored
  laws reproduce the rows' grid within the bars.
- **How often the guard drops a group,** at step 5,200 and at any start of
  the tool, and so how much reading the window allows.
- **leg5000's place.** If the run reaches step 5,380 before leg5000's turn
  ends, leg5000 is recorded as not read, with why.

## D1, added before any reading (2026-12-19 23:17, local; the run near step 4,964)

`d1_distance.py` (through `d1_distance.cmd`) reads, before the calibration
reading and under the same guard, how far the teaching's weights moved
between the legs' checkpoints (`legs/step_00N000/pi.pt`, N = 2,000 to
5,000, read only): the distance over the trained parameters
(`named_model_parameters`), summed as the teaching sums a step's norm, with
its groups. This is D1 of `training/metrics/gap_levers_20261219/levers.md`,
whose reading is registered there before it: scaled to the run's step norm
over 1,000 steps (0.229), about 32 or less says the weights mostly jitter,
about 45 to 95 that a small persistent part moves beside the jitter, about
150 or more that much of the motion is directed. Each pair is read against
its own steps' rms `update_norm` from `log.jsonl` (the ratio to
sqrt(steps) x rms; pure noise about 4.1 to 4.4, every step one way 31.6).
Curvature pulls both noise and drift back in stiff directions, so a low
reading does not by itself exclude a signal (levers.md, D1's caveats). It is
information for the run session only; it changes nothing in the run.

## Change of 2026-12-20: the window after departure 15's stop at 5,200 (01:48 local, before any reading; the run's last logged step 5,007)

Departure 15 did not move at step 5,000: the run session missed its stop
and registered it for step 5,200 (its change 8 of item 15, main 159da4b0).
Its note of about 01:40 moved this reading's slot. Before this change the
guard would have read GO from step 5,100 logged, in the process started at
01:32:45 for the sixth leg, inside departure 15's speed windows.

1. **The window is steps 5,301 to 5,580** (`FIRST_STEP`, `LAST_STEP`): GO
   only while the last logged step is 5,300 to 5,579, END once step 5,580
   is logged. No CPU job but short ones runs from step 5,001 to step 5,300
   (departure 15's (h) windows: 5,001 to 5,200 before, 5,201 to 5,300
   after).
2. **Departure 15's averages first.** The guard also WAITs while
   `probe_ema.jsonl` does not stand in the run's folder: the averages are
   first probed at the relaunch's step 5,200, before any step, and the tool
   writes nothing to that file before (`Teaching._trim` writes no missing
   file, `tools/pg_teach.py:383-405` at 94794db3). Only its standing is
   read, never the file (the tool writes it again by a rename at each
   start). With the first-100-counting-steps rule, GO comes once the
   process started at departure 15's relaunch holds 100 counting rows:
   step 5,300 logged if the stop lands at 5,200. If the stop is missed
   again, the guard waits for the averages, and then for that process's
   first 100.
3. **The averages' probe at 5,400** stays clear by the existing rule (WAIT
   while the last logged step is a multiple of 200).
4. **The summary's hold** is steps 5,580 to 5,600 (`HOLD_TO`): the
   copies-in-queue mode's draft stop moves to S_m = 5,600 by the same note.
5. **The code is read from a detached worktree at main's 159da4b0**
   (`C:/Users/momom2/wt/c1code`; every .cmd wrapper's `K1_REPO`), not from
   main's checkout. Found while making this change: the code's digest
   (`c1_code.py`) covers every file under `wesnoth_ai/`, so any records
   commit on main, each of which bumps `wesnoth_ai/__init__.py`'s version
   line, would have refused the probe after the one-game check
   (`c1_read.py:126-133`), and any merge during the probe would have marked
   its networks as read on other code. No session moves the worktree; it is
   removed once the reading and its record are done.

The torch-free tests were brought to the new window and gained seven cases
on the averages (63 of 63 pass, 01:44:42 to 01:44:45 and again 01:46:29 to
01:46:31 with the worktree; the post-pass tests 40 of 40). D1 runs under
the same guard. What is read and how it is read are unchanged.

### Further changes of 2026-12-20, from a check of the change above (02:10 local, before any reading; the run's last logged step 5,016)

Two agents read the change above and tried to refute it, reading files and
running read-only git commands only (about 01:50 to 02:05). They found no
case where the guard reads GO inside a protected window. They did find the
following, now changed:

6. **The step before each averages' probe is kept clear too.** The guard
   WAITs while the last logged step is a multiple of 200 or one less (5,399
   and 5,400 in the window). D1 asks the guard only between its pairs, and
   the summary asks once before it runs (under a minute). Without the
   margin, a unit started while 5,399 was the last logged step could still
   be running when step 5,400 is logged and the probe begins. A step takes
   75 to 150 s, more than a D1 pair or the summary. The reading itself
   asks at every time step (10 s cache) and pauses through those two steps.
7. **D1 waits on the guard and takes the reading's lock.** Before its setup
   and before each pair it waits (60 s sleeps) while the guard reads WAIT,
   and stops only at END, writing why into `d1_distance.json`. It takes
   `c1_read.lock`, so it never runs beside the reading or its summary, and
   it reads nothing unless the checkpoints of all four legs (2,000 to
   5,000) stand. It runs first, by hand, once the guard reads go, and the
   one-game check starts after it has ended.
8. **This change amends, besides the guard:**
   - **Change 3, "What it lies beside".** Departure 15's first 400 counting
     steps are now 5,201 to 5,600. Its probe step kept clear is 5,400, and
     the reading ends before 5,600. The mode draft's note-3 D runs over
     5,401 to 5,600, and its last 100 counting steps before the stop are
     5,501 to 5,600 (`mode_departure_draft.md`, moved to S_m = 5,600). The
     reading lies inside both of those, which are recorded and do not
     decide, and inside departure 15's first 400-step window, which its
     lines (a), (d), (e) and (f) read. It lies outside every deciding speed
     window: departure 15's (h) windows (5,001 to 5,300) and the mode's
     window before (5,201 to 5,300) and after (5,601 to 5,700). Each job
     records its start and end times and the run's step at each, to be
     read with those readings.
   - **The run instructions.** Step 0 expects GO once step 5,300 is logged,
     departure 15's averages are probed and its process holds 100 counting
     steps. Before that come its stop at 5,200, its relaunch and the run
     session's quiet steps 5,001 to 5,300. D1 (`d1_distance.cmd`) runs
     between steps 0 and 1. In step 3 the waits are at steps 5,399 and
     5,400, not 5,200. In step 4, a probe ended by the window's end (step
     5,580 logged) leaves the summary waiting through steps 5,581 to 5,600,
     the mode's stop, and the next process's first 100 counting steps.
   - **"What only the run settles".** Groups are dropped at steps 5,399 and
     5,400 and at any start of the tool. leg5000 is recorded as not read if
     the run reaches step 5,580 before its turn ends.

## D3 from the stored rows, added before any reading of it (2026-12-20, 23:40 local; the run's last logged step 5,326)

Written while the probe was reading leg4000: `c1_rows/` then held the
probe rows of s1040 and s1024 only, and no factor split had been computed
from any rows, the one-game check's included.

**What.** D3 of `training/metrics/gap_levers_20261219/levers.md` asks
whether the student's gap lies in which unit acts or in which hex it goes
to ("Only an answer heavy on the hex would give lever 4 a reason"). It was
to be a new pass against s1040 at about 65 minutes a pair. This reading's
rows already hold what it needs, so it is read from them at a few seconds
of CPU and no pass:
- At every decision, each network's rows hold its log law for each factor
  of the logged action, on the logged path (`c1_step.py:322-344`, stored
  as `c_<factor>_*` by `c1_post.py:171-178`): the actor (which unit, or
  which recruit or end slot, acts), the type (attack or move, for a unit),
  the target (the hex of a move or an attack, the castle hex of a
  recruit) and the weapon (attacks only). Their sum is the network's log
  probability of the logged action (bar `logp_c_path_vs_factors`).
- The players' own factor laws are not stored, so the KL to the players
  cannot be split by factor. The gap to s1040 can: on the same decisions,
  for a network N and a factor f, Δ_f = the mean over the probe's 4,956
  decisions of (−log q_N,f + log q_s1040,f), zero where the logged action
  has no such factor. The players' term cancels, so Σ_f Δ_f = KL_N −
  KL_s1040 at tau = 1 exactly: checked against both networks' `kl_a` at
  tau = 1 in `c1_readings.jsonl`, within 1e-6, or the reading refuses.
- Also read: the same by the logged action's kind, and each factor's
  ratio R_f = CE_N,f / CE_s1040,f, where CE_X,f is the mean of
  −log q_X,f over the decisions that have the factor.
- Errors: the leave-one-game-out jackknife over the probe's 8 games
  (`c1_calc.jackknife`), each statistic recomputed whole without a game.
- Networks: leg4000 and leg5000 (if read) against s1040; s1024 against
  s1040 as the control (two teachers: its Δ should be small at every
  factor).

**How it reads** (information for the run session and for lever 4, which
is the user's; nothing in the run changes). At move decisions (the
logged action a move):
- **S_hex** = Δ_target,move / Δ_all,move: the share of the student's move
  gap that lies in which hex.
- **Q** = R_target,move / R_actor,move: how much worse than s1040 the
  student is at the hex than at the unit, each relative to s1040's own
  cross-entropy at that factor (the hex has many more options, so its
  share alone would overstate it).
- A line is read only when the point and its interval of two standard
  errors lie on the same side of it (as change 7):
  - **Heavy on the hex:** S_hex − 2 SE ≥ 0.6 and Q − 2 SE ≥ 1.25. Lever
    4's hex part gets a reason, put to the user with this reading.
  - **Otherwise** D3 gives lever 4 no reason, and it stays last on weak
    evidence. Which factor holds the most of the gap is said either way.
- leg5000's reading decides if it is read; leg4000's is printed beside it.

**How it runs.** `d3_factors.py` (numpy only; through `d3_factors.cmd`,
Idle priority, 4 threads) after the probe's summary has written
`c1_sum.txt`. It reads only this folder's `c1_rows/probe_*` and
`c1_readings.jsonl`, nothing of the run's. It writes `d3_factors.txt` and
`d3_factors.json`. Before the probe's rows of the students exist, it is
tested only on the one-game rows (`--mode game`), after this section is
written.

## Result (2026-12-21, 02:10 local; the run's last logged step 5,417)

Written after the probe, its summary and D3 ran as registered. Every
number below is from `c1_sum.txt` and `d3_factors.txt` in this folder.

### In short

- **Every network read PASS on every sanity bar**, leg5000 included (it
  ran after the guard held it ten minutes at steps 5,399 and 5,400).
- **C1: the students' gap is ranking, not calibration.** No temperature
  lowers their KL from the players:
  - leg4000: C 0.000 ± 0.001, tau* 1.014 ± 0.018;
  - leg5000: C 0.001 ± 0.002, tau* 1.024 ± 0.023.

  The line "C + 2 SE < 0.10: the gap is ranking" is read for every
  network. s1040's C is 0.057 ± 0.021, under 0.10, so each network's
  lines are read on its own C, as change 7 registered.
- **Their laws are twice as spread as the players', and that spread is
  not a temperature.** leg5000's entropy is 1.43 at the players'
  decisions, the players' own 0.72. Sharpening it raises its KL: 0.733 at
  tau 1, 0.786 at 0.8, 0.982 at 0.6. The extra spread is mass on actions
  the players do not take, not a too-flat law over the right ones.
- **G: the greedy decode picks the players' action 0.14 less often than
  s1040's.** leg5000 reads 0.566 ± 0.018 against s1040's 0.706 ± 0.012;
  on the same decisions the difference is −0.140 ± 0.013 (leg4000:
  −0.155 ± 0.008). Both lie between the registered lines (neither within
  0.05 nor past −0.15 with two standard errors). At the reference's
  offset: −0.137 ± 0.013 and −0.152 ± 0.009.
- **So this reading recommends no PURE match at the reference's decode.**
  Nothing in it says the student's greedy or low-temperature play is
  stronger than its `raw:t1` leg matches show.
- **The control, s1024 against s1040:** C 0.041 ± 0.019, tau* 1.102 ±
  0.030; G +0.0004 ± 0.0014 (within 0.05: near teacher level, as
  expected of a teacher). Its greedy action is s1040's at 97.3% of the
  decisions; the students' at 62 to 63%.
- **D3, the registered reading (leg5000's): not heavy on the hex.** At
  moves S_hex is 0.571 ± 0.016, short of its line (S_hex − 2 SE ≥ 0.6),
  while Q is 1.379 ± 0.051, past its own (Q − 2 SE ≥ 1.25). Both are
  needed, so **D3 gives lever 4 no reason, and lever 4 stays last on
  weak evidence.** leg4000 reads the same way (S_hex 0.572 ± 0.014, Q
  1.439 ± 0.068).

### Where the student's gap lies (D3, leg5000 against s1040)

The gap is 0.626 ± 0.051 nats a decision (KL 0.733 less s1040's 0.107).
By the kind of the logged action, each kind's part of that gap:

| Kind | Decisions | Part of the gap | Share | Within the kind |
|---|---|---|---|---|
| move | 3,089 | 0.519 ± 0.039 | 83% | which unit 41%, which hex 57%, move or attack 1.5% |
| attack | 1,135 | 0.062 ± 0.005 | 10% | which unit 35%, move or attack 32%, weapon 24%, target 9% |
| recruit | 397 | 0.043 ± 0.015 | 7% | which unit type (the actor's recruit slot) 56%, the hex 44% |
| end_turn | 335 | 0.002 ± 0.004 | 0% | |

(The factors are the sampler's, `wesnoth_ai/action_sampler.py`
`ActionPriors`: the actor, then for a unit the type, ATTACK or MOVE,
its target and its weapon; for a recruit slot, the hex.)

- At moves the student's cross-entropy is 1.56 times s1040's on which
  unit moves and 2.15 times on which hex it goes to.
- **From leg4000 to leg5000** the gap fell 0.096 nats a decision, and
  moves carry all of it (0.616 to 0.519). Attacks went from 0.050 to
  0.062 and recruits from 0.055 to 0.043. Neither change is read: their
  unpaired errors are about 0.009 and 0.020, and nothing about them was
  registered.
- C1's KL by kind says the same (leg5000 against s1040, at tau 1):
  moves 0.963 against 0.131, recruits 0.609 against 0.068, attacks
  0.301 against 0.031, end_turn 0.220 against 0.195.

### Sanity, in figures

- **Bar 1:** for s1040, s1024 and leg4000, forms (a), (b) and (c) at
  tau 1 reproduce the CPU readings within 3e-8 nats (bar 1e-4), with
  4,956 decisions and 15 game-sides each. leg5000 has no CPU row and is
  held to the card (bar 2).
- **Bar 2:** leg4000 reads 5.8e-5 above probe.jsonl's step-4,000 row and
  leg5000 1.5e-5 above step 5,000's (bar 0.005, float16 on the card
  against float32 here).
- **Bars 3 to 11:** PASS for each network; `c1_sum.txt`'s "checks" lines
  hold the worst figure of each. Bar 8 compared (a) and (b) at all 4,956
  decisions (`ab_compared`), so none was set aside for a factor that
  underflowed.
- **D3's checks:** each network's `kl_a` at tau 1 within 2.9e-8 of its
  reading, and its factors summing to its KL less s1040's within 3.1e-8
  (bar 1e-6).
- **Recorded, not failing:** the offset changes the greedy action at 88
  (s1040), 86 (s1024), 132 (leg4000) and 149 (leg5000) of 4,956
  decisions.

### A flaw of the text, not of the numbers

D3's line "most of the gap" names the factor with the largest part. For
s1024, whose gap to s1040 is negative (−0.0098 ± 0.0053), it names
`type`, the only factor with a positive part; that means nothing. The
registered reading is leg5000's, whose gap is positive.

### The jobs, for departure 15's first window (steps 5,201 to 5,600)

CPU only, Idle priority, 4 threads, through this folder's guard;
`jobs.log` holds them.

| Job | Local time | The run's steps |
|---|---|---|
| D1 (`d1_distance.cmd`) | 2026-12-20 23:06:50 to 23:06:55 | 5,302 |
| The one-game check (`c1_read.cmd --game s0678`) | 23:07:21 to 23:12:43 | 5,303 to 5,308 |
| Its summary (`c1_sum.cmd --mode game`) | 23:12:49 (1 s) | 5,308 |
| The probe (`c1_read.cmd`) | 23:12:57 to 2026-12-21 02:06:51 | 5,308 to 5,416 |
| (held by the guard) | 01:36:43 to 01:46:43 | 5,399 and 5,400 |
| D3's tests and its one-game run (`d3_tests.cmd`, `d3_factors.cmd --mode game`) | 23:44, seconds | about 5,330 |
| The summary (`c1_sum.cmd`) | 02:07:07 to 02:07:46 | 5,416 to 5,417 |
| D3 (`d3_factors.cmd`) | 02:08:00 (0.7 s) | 5,417 |

The run session's own jobs beside them, by its notes: its token-counted
reading 23:02:35 to 23:06:30 and a memory sampler 23:06:58 to 23:11:54
(2026-12-20), three host tests 01:49 to 01:55 and a third sampler from
01:55 (2026-12-21).

### Files

- **Code:** `c1_*.py`, `d1_distance.py`, `d3_factors.py`, with the `.cmd`
  wrappers. The wrappers' `K1_REPO` was a clean worktree of `main` at
  159da4b0 (`c1_code.py` read its digest, a2e8ebb27ef6, 310 files, at
  every network's start and end), removed after this record. To run
  again, check out 159da4b0 into a worktree and point `K1_REPO` at it.
- **Tests:** `c1_guardtest.py` (56 of 56), `c1_posttest.py` (40 of 40)
  and `d3_factorstest.py` (10 of 10), with their logs.
- **Results:** `c1_checks.jsonl` and `c1_readings.jsonl` (each network's
  row), `c1_sum.txt` and `c1_sum_--mode_game.txt`, `d1_distance.json`,
  `d3_factors.txt` and `.json` (and `_game`), the logs, `jobs.log` and
  `c1_state_polls.log`.
- **The per-decision rows:** `c1_rows/game_*.json` and
  `c1_rows/probe_*.json.gz`.
- **Not tracked: the stored laws** (`c1_rows/<mode>_<net>.npz`, 1.9 MB a
  one-game file and 30 MB a probe file), which C1's grid bar and D3
  read. The reading writes them again from the same code and
  checkpoints, deterministically on the CPU. Their sha256:

      ce9bfd4bf18a0a3e9f0b456c6a1ec2ca2acab9e80a4993d156f637cd045f64a8  game_leg4000.npz
      a607b9f8d336709dded1b544962a3bfd5dff589c229307b1a8f20ead849adc5a  game_s1024.npz
      13034fdb0dfab0cb0196679f6a1d57afe36897cc3d19b8e8b8f5d24ff51dcded  game_s1040.npz
      42f6c01f0023278ae780b1dd35d89b5a5567125fe0989d6de774a699cb308510  probe_leg4000.npz
      8a66a46119b7d9e47a38a090ad9048b2bec644625fe2ed2f5fde583a7e7f170a  probe_leg5000.npz
      f12f7a6d8d81c3d87e43d1ef9c1814cfd1b8dbf3dc296eb2dd2b6c011ee4291c  probe_s1024.npz
      fbbca32e8a7c3378600fed99538740d18d34421e1da3fed000819105b2451694  probe_s1040.npz

### What it means for the run (information only)

- Nothing about the decode would recover strength: the student's extra
  spread costs KL at every temperature, and its greedy play is not near
  its teachers'.
- The gap is where play is hardest to copy, moves, a little more in
  which hex than in which unit, and not enough on the hex to make the
  architecture a reason.
- With D1 (the weights mostly jitter) and departure 15's first counted
  row (the average of the weights reads 0.136 nats below the weights of
  record at step 5,400), it points at the steps' noise rather than at
  the decode or the architecture.
