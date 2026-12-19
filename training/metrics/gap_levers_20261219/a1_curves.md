# A1: the teaching's own learning curves and gradient statistics (2026-12-19)

Part A1 of the gap-levers audit. Read only: copies of the larger network's
teaching logs (`log.jsonl` to step 4,925, `probe.jsonl` to step 4,900,
`legs.json`, `config.json`, `teach.log`), taken at 22:07 on 2026-12-19 from
`C:/Users/momom2/wesnoth_runs/large_network/teaching`. Every number below is
printed by one of the `a1_*.py` scripts in this folder (outputs in the `.txt`
of the same name). Plain python with numpy and scipy, no torch, no repository
import, each run under 2.5 s at Idle priority on one thread; each run's start
and length is in `jobs.log`.

## Summary

- **The held-out curve is still falling, more slowly.** A weighted line
  through each step's own reading over steps 3,926-4,925 falls 0.056 ±
  0.021 nats of `teacher_kl` a 1,000 steps (0.074 ± 0.024 with the groups'
  lengths taken out). Over steps 2,926-3,925 it fell 0.088 to 0.095. The
  latest 200 steps (4,726-4,925) read 0.724, against 0.789 a thousand steps
  earlier.
- **The 395 steps the forecast did not see (4,531-4,925) fall between its
  exponential and its free-floor power law.** Fitted to the forecast's own
  data, the exponential (floor 0.700) reads the latest window 0.012 too
  high, and the free-floor power law (floor 0.36) reads it 0.019 too low.
  Each is 0.6 to 1.4 standard errors off, so these steps do not choose
  between them. The power law with floor 0 runs 0.051 too low, 3.7
  standard errors (2.7 window scatters). Fitted to all the data to 4,900,
  the floors are 0.698 ± 0.014 (exponential) and 0.409 ± 0.062 (power law).
- **No form fits from the warmup on.** Every 3- or 4-parameter form fitted
  from step 1 or step 101 misses by 3 to 4 times the window scatter. What
  is said about a floor rests on steps 1,001 and later.
- **The per-decision noise model fails.** In the run's groups of 4
  game-sides, the squared norm of the group's mean gradient does not fall
  as the group's decisions grow (400 to 1,600 decisions: flat). Decisions
  within a game-side do not average the noise away. So the requested
  regression on 1/decisions gives a "B_simple" of 100 to 400 decisions, an
  artefact of the few groups of 1 to 3 game-sides, not a noise scale. The
  game-side model (noise ∝ 1/game-sides) fits the group kinds roughly, but
  its bound on |G|² rests on 26 one-side groups and goes away without them.
  [Corrected after verification, 2026-12-19: the flat run is partly a
  difficulty confound. Longer groups are harder (log decisions and log
  `policy_ce` correlate 0.40 within the 4-side groups), and with the
  group's `policy_ce` held fixed, |g|² falls with decisions at an
  elasticity of −0.21 to −0.28 (`v2_pairs.txt`). So some 20 to 28% of the
  noise may average down within game-sides. The control may also remove
  label noise, so the share is not settled.]
- **Adam's own update sizes bound the signal.** In the trunk, the share of a
  step's (Adam-whitened) gradient energy that persists over the momentum's
  span of about 10 steps is at most 0.037 to 0.041 (97.5% bound). With v's
  lag it is at most about 0.05, and at most 0.07 if half the trunk's
  coordinates were dead. The point reading against independent noise is
  about 0. So each step's gradient is at least about 20 times more noise
  than signal, in energy, at the run's 4 game-sides.
- **What that says.** The teaching's steps are noise-dominated, and the
  held-out KL moves with the recent update sizes: 2.45 ± 0.39 nats per unit
  of mean squared update over 50-step blocks of the steps' own games. That
  replicates the probe's 3.0 ± 0.3. Both are consistent with a noise floor
  that a decay or an average of the weights would lower. The logs cannot
  say how large that gain is: the line to zero update size (0.16 nats) is
  an extrapolation. Data exhaustion is excluded, since 20% of the stored
  decisions have been used, each once. Capacity is not readable from these
  logs.

## Data and definitions

- **Rows.** One `log.jsonl` row per Adam step, 4,925 contiguous steps,
  chunks 0 to 167, 5,109,948 decisions taught (`a1_inspect.txt`).
- **What a step reads, and when.** A step's `teacher_kl`, `policy_ce` and
  `value_ce` are read on its own group in the pass that makes its gradient,
  before the step (`tools/pg_teach.py:660-668`; `step_readings`, `:222-231`).
  Those games were never taught, so every row is a held-out reading, on
  other games each step.
  - `teacher_kl` = policy_ce minus the players' own mean -log p of the
    action. That second term is a property of the data: 0.716 a decision
    at the median step, and 0.7421 on the probe at every probe
    (`a1_inspect.txt`).
- **Group sizes.** 4,727 groups of 4 game-sides, 113 of 3, 50 of 2 and 35
  of 1. Decisions per group: median 953, mean 1,038, 10 to 90% from 502 to
  1,721, at most 2,593 (`config.json:group_decisions` = 2,600).
  - After step 1,000, groups of 3 game-sides are long games (median 2,027
    decisions).
  - Groups of 1 and 2 game-sides are a chunk's short leftovers (median 59
    and 150 decisions).
- **The learning rate.** 1e-6 x step to step 100, then 1e-4 throughout
  (`tools/pg_teach.py:515-517`).
- **The optimizer.** torch Adam with betas (0.9, 0.999), eps 1e-8, no weight
  decay and no clipping (`tools/pg_teach.py:344`,
  `tools/pg_adam_step.py:49`).
- **The loss scale** moved 20 times between 1,024 and 8,192. It is divided
  out of the gradient (`tools/pg_game_pass.py:393-398`).
- **The layers mode** (`layers_together`) is logged from step 1,813: in
  turn for steps 1,964-1,999, together otherwise.
- **`grad_norm`** (checked): the norm, over every parameter that has a
  gradient, of the group's summed ascent direction divided by the group's
  decisions (`tools/pg_teach.py:526-531`, `:546`).
  - The sum covers every live time step of every game-side
    (`tools/pg_game_pass.py:350-371`). Its loss is minus the log
    probability of the action played plus the value head's cross-entropy
    (`:322-327`).
  - The value head reads the trunk's row detached (`:319`), so its term
    reaches the value head's parameters only.
  - Only the total norm is logged. Per-group gradient norms are not, though
    `tools/pg_adam_step.py:152` computes them for the loop.
- **`update_norm` and `update_norms`**: the norm of the change of the float32
  weights of record at the step, in all and per parameter group
  (`tools/pg_teach.py:532-547`; groups in `wesnoth_ai/param_groups.py:18-49`,
  where anything unclaimed is "trunk").
- **No per-kind field.** Rows hold no reading by action kind
  (`a1_inspect.txt`, the keys).

## 1. The held-out curve

### 1a. Windows (`a1_curve.txt` A; means weighted by decisions)

| steps | teacher_kl | policy_ce | value_ce | decisions taught at the end |
|---|---|---|---|---|
| 901-1,100 | 1.7020 | 2.4236 | 0.6222 | 1,057,260 at step 1,000 |
| 1,901-2,100 | 1.0966 | 1.8274 | 0.5822 | 2,091,296 at step 2,000 |
| 2,901-3,100 | 0.8800 | 1.6096 | 0.5239 | 3,119,391 at step 3,000 |
| 3,901-4,100 | 0.7716 | 1.4947 | 0.5255 | 4,143,471 at step 4,000 |
| 4,326-4,525 | 0.7544 | | | |
| 4,526-4,725 | 0.7351 | | | |
| 4,726-4,925 | 0.7238 | | | 5,109,948 at step 4,925 |

The first four reproduce the forecast's windows (1.702, 1.097, 0.880,
0.772). The 100-step blocks from step 4,001 read 0.747, 0.742, 0.765, 0.764,
0.726, **0.796**, 0.709, 0.721, 0.716, and 0.719 for steps 4,901-4,925.
Steps 4,501-4,600 had large update sizes: a mean squared `update_norm` of
0.072, against 500-step means of 0.049 to 0.052
(`training/metrics/ema_reading_20261219/README.md:82`; §1g).

### 1b. The group's length moves its reading (`a1_curve.txt` B)

After step 1,000, a step's residual from the trend rises by 0.178 nats per
unit of log(decisions per game-side), and by 0.13 for groups of fewer than 4
sides. These terms explain 43.5% of the per-step variance; the residual sd
falls from 0.142 to 0.106. By decisions per side, the mean residuals are:

| decisions per side | 0-120 | 120-200 | 200-300 | 300-450 | 450+ |
|---|---|---|---|---|---|
| mean residual | -0.128 | -0.105 | -0.065 | +0.006 | +0.160 |

The shuffled order makes the composition stationary, so window means are
unbiased. The length terms only reduce noise. "Length-adjusted" below means
these terms are removed.

### 1c. Fits to 100-step means, each placed at its block's last step (`a1_curve.txt` C)

| data | form | floor | shape | at 5,000 | slope at 4,800 (a 1,000 steps) | rms |
|---|---|---|---|---|---|---|
| 1,001-4,500 (the forecast's) | exponential | 0.700 ± 0.017 | tau 1,126 | 0.730 | -0.032 | 0.0265 |
| | power, free floor | 0.362 ± 0.081 | exponent 0.92 | 0.693 | -0.066 | 0.0295 |
| | power, floor 0 | 0 | exponent 0.61 | 0.658 | -0.086 | 0.0336 |
| 1,001-4,900 | exponential | 0.698 ± 0.014 | tau 1,133 | 0.729 | -0.033 | 0.0272 |
| | power, free floor | 0.409 ± 0.062 | exponent 0.98 | 0.704 | -0.062 | 0.0303 |
| | power, floor 0 | 0 | exponent 0.59 | 0.669 | -0.085 | 0.0369 |
| 101-4,900 (warmup out) | exponential | 0.736 ± 0.022 | tau 893 | 0.750 | -0.019 | 0.0799 |
| | power, free floor | -1.77 | exponent 0.27 | 0.581 | -0.134 | 0.146 |
| 1-4,900 (warmup in) | exponential | 0.725 ± 0.023 | tau 927 | 0.741 | -0.021 | 0.0831 |

- **The forecast's floors are reproduced.** On the forecast's data the
  floors are 0.700 ± 0.017 and 0.36 ± 0.08 to the digit.
- **The axis does not matter.** Against decisions taught, the forms give
  the same floors (0.698 ± 0.017 exponential and 0.360 ± 0.081 power law,
  on data to 4,500), since a step teaches about 1,040 decisions throughout.
  The free-floor power law on decisions failed to converge on the data to
  4,900, a fitting failure.
- **Nothing fits from the warmup on.** From step 101, a shifted power law
  (rms 0.098) and two exponentials (a degenerate fit, rms 0.080) do no
  better than the single forms (`a1_compare.txt`). The curve has a fast
  regime over its first ~1,000 steps that these forms do not join to the
  slow one.

### 1d. The slope now, and the forms against the unseen steps

**The slope** of a line through each step's reading, weighted by decisions
(`a1_curve.txt` D; pairs block bootstrap, blocks of 50):

| steps | raw | length-adjusted |
|---|---|---|
| 2,926-3,925 | -0.088 ± 0.023 | -0.095 ± 0.020 |
| 3,426-4,425 | -0.078 ± 0.029 | -0.082 ± 0.025 |
| 3,926-4,925 | -0.056 ± 0.023 | -0.074 ± 0.024 |
| 4,426-4,925 | -0.106 ± 0.072 | -0.109 ± 0.071 |

- **Per million decisions:** -0.092 over 2,926-3,925 and -0.071 over
  3,926-4,925 (length-adjusted).
- **In Elo:** at the legs' map of 755 Elo a nat, the latest 1,000 steps'
  fall is about 40 to 55 Elo a 1,000 steps (about 30 hours of steps).

**The forms against what they predict** for the latest steps
(`a1_compare.txt`). The logged values are:

- the line over steps 3,926-4,925: -0.0564 ± 0.0214;
- the window 4,726-4,925: 0.7238 ± 0.0139;
- that window minus the window 3,726-3,925: -0.0655 ± 0.0195.

The errors come from a residual block bootstrap about the trend (blocks of
50 steps drawn from steps 2,501-4,925). The forecast's empirical window
scatter is 0.019.

| fitted to 1,001-4,500 | its line | its window 4,726-4,925 (logged minus form) | its difference of windows | its window 4,901-5,100 |
|---|---|---|---|---|
| exponential | -0.0459 (-0.5 SE) | 0.7355 (-0.0118; -0.8 SE, -0.6 window scatters) | -0.0508 (-0.8 SE) | 0.730 |
| power, free floor | -0.0776 (+1.0 SE) | 0.7046 (+0.0192; +1.4 SE, +1.0) | -0.0814 (+0.8 SE) | 0.694 |
| power, floor 0 | -0.0980 (+1.9 SE) | 0.6729 (+0.0509; +3.7 SE, +2.7) | -0.1020 (+1.9 SE) | 0.658 |

- **Against the floors the task names:** the exponential (0.700 ± 0.017)
  and the free-floor power law (0.36) are both inside about 1.4 standard
  errors of the unseen steps.
- **The data sit between them.** They fall faster than the exponential
  and slower than the power law.
- **The slope's-decay form** (floor 0.63) was not refitted here. Its
  prediction for the window 4,901-5,100 was 0.735 ± 0.032.
- **The flattening is real:** the slope over the last 1,000 steps is about
  two thirds of the slope over the 1,000 before.
- **How it ends is not resolved.** Whether it ends near 0.70 or keeps
  going cannot be told from these steps. The two forms' slopes now differ
  by 0.03 a 1,000 steps, which is about one standard error of the slope.

### 1e. By action kind

The rows carry no per-kind reading. The one by-kind reading on record is
the probe at step 4,000 (`training/metrics/players_kl_20261219/README.md`,
from the 20:50 entry). The student against the small networks reads:

| kind | student | small networks |
|---|---|---|
| moves | 1.12 | 0.07-0.14 |
| recruits | 0.76 | 0.03-0.24 |
| attacks | 0.25 | at most 0.04 |
| end_turn | within their range | |

### 1f. The probe against the steps' curve (`a1_events.txt` C)

- **Offset.** At the 40 probes at multiples of 100 from step 1,000 to 4,900,
  the probe reads above the steps' centred 100-step mean by +0.082 (sd
  0.045). The offset is +0.094 over the first half and +0.070 over the
  second: the probe's 8 games are harder than the average group, by a
  slowly shrinking margin.
- **Shared weights.** The row of step s+1 is read at the probe's own weights,
  on other games. Its length-adjusted residual correlates +0.24 with the
  probe's residual (40 probes, SE about 0.16), and +0.28 for rows s+1 to
  s+5. That is weak evidence that the probe's swings are partly a state of
  the weights that other games see too.

### 1g. The steps' curve against the update sizes (`a1_events.txt` D)

- **The tie.** Over 78 blocks of 50 steps from step 1,001, the block's
  length-adjusted residual rises by **2.45 ± 0.39** nats per unit of u (r
  +0.59). Here u is the mean squared `update_norm` of the 20 steps before
  each reading.
- **The range.** u ran from 0.040 to 0.075 (mean 0.0527). One sd of u moves a
  block by 0.019 nats.
- **The other readings.** This replicates
  `training/metrics/ema_reading_20261219/README.md:79` (2.46 and 2.83 on
  50-step blocks) and sits beside the probe's 3.03 ± 0.32 (`:70`).
- **The extrapolation.** 3.0 x the mean u, the line through u = 0
  (`:81`), is 0.158 nats. It lies far outside the range of u seen.

### 1h. Jumps at process starts, pins and mode switches (`a1_events.txt` A-B, `a1_extra.txt` B)

**The statistic:** the mean length-adjusted residual over the 50 steps
after a start minus the 50 before.

- **Pooled over 32 starts:** -0.001 ± 0.008. Net of u (coefficient 2.41 a
  step), +0.006 ± 0.005.
- **Starts against random points.** Starts are more spread than placebo
  points taken 25 steps apart away from starts: sd 0.047 against 0.031,
  and net of u 0.030 against 0.020. The starts cluster, and their windows
  overlap. Net of u, the 8 starts with no other within 100 steps read sd
  0.028.
- **No mechanism.** A start goes on from `state.pt` with the optimizer's
  moments, and retakes the same groups at the same weights. At the start
  of 2026-12-14 10:48, steps 1,688 and 1,689 read the same to every printed
  digit before and after it (`teach.log`).

| step | what | raw | net of u |
|---|---|---|---|
| 1,813 | layers together from here | -0.047 ± 0.020 | -0.015 |
| 1,964 | layers in turn | +0.036 ± 0.023 | +0.032 |
| 2,000 | layers together again | +0.081 ± 0.022 | +0.044 |
| 2,475 | no launch wait (departure 11) | +0.039 ± 0.020 | +0.032 |
| 2,505 | copies-only wait | -0.071 ± 0.018 | -0.003 |
| 3,112 | copies-only again | +0.031 ± 0.018 | +0.023 |
| 4,211 | departure 12 (b4717c21) | +0.034 ± 0.016 | +0.046 |
| 4,415 | departure 13 (9bb85614) | -0.032 ± 0.016 | -0.036 |
| 4,623 | departure 14 (554355c3) | -0.072 ± 0.015 | -0.020 |

- **No systematic shift.** No sign is shared, nothing exceeds what the
  slow wander gives, and the residual's autocorrelation is about +0.1 at
  lags 1 to 20.
- **Step 4,623.** Departure 14's -0.072 is mostly the end of the high-u
  stretch 4,501-4,600: net of u, it is -0.020.

### 1i. The value head (`a1_extra.txt` A, `a1_compare.txt`)

- **The level.** Its held-out cross-entropy in 500-step windows reads
  0.943, 0.679, 0.612, 0.601, 0.565, 0.546, 0.532, 0.530, 0.539 and 0.555.
- **The slope.** The line over steps 3,926-4,925 rises +0.037 ± 0.019 a
  1,000 steps (+0.035 ± 0.020 length-adjusted). Over 2,926-3,925 it rose
  +0.008 ± 0.021.
- **Reading.** A rise is not established (1.9 SE). It is noted because
  the value head's update ratio also rose (§3).

## 2. The gradient noise scale

**The model asked for.** If a group's gradient is the mean of B independent
per-decision gradients with mean G and covariance Σ, then E|g_B|² = |G|² +
tr(Σ)/B. Here g_B is what `grad_norm` measures (§Data).

### 2a. The regression on 1/decisions (`a1_noise.txt` A)

The model is grad_norm² = a + b/B in 300-step windows, with bootstrap 16-84%
intervals (1,000 draws, steps resampled within the window):

| steps | a | b | b/a = "B_simple" (16-84%) |
|---|---|---|---|
| 1,001-1,300 | 60.8 | 21,576 | 355 (235-539) |
| 1,301-1,600 | 80.6 | 8,965 | 111 (35-216) |
| 1,601-1,900 | 58.7 | 12,609 | 215 (93-321) |
| 1,901-2,200 | 67.8 | 5,175 | 76 (4-114) |
| 2,201-2,500 | 43.9 | 9,333 | 213 (169-268) |
| 2,501-2,800 | 39.6 | 7,062 | 178 (84-251) |
| 2,801-3,100 | 41.6 | 7,379 | 177 (95-472) |
| 3,101-3,400 | 42.1 | 402 | 10 (-17-49) |
| 3,401-3,700 | 35.3 | 6,872 | 195 (67-844) |
| 3,701-4,000 | 28.9 | 11,385 | 394 (124-539) |
| 4,001-4,300 | 35.5 | 2,423 | 68 (-3-100) |
| 4,301-4,600 | 22.9 | 8,573 | 374 (251-457) |
| 4,601-4,900 | 31.3 | 5,122 | 164 (-85-288) |

**This "B_simple" of 100 to 400 decisions is not a noise scale.** Taken at
its word, it would put the run's 1,040-decision groups above the noise scale
(signal-dominated). Three readings show the model fails:

- **Within the 4-side groups, |g_B|² does not fall with B**
  (`a1_noise.txt` B and C; `a1_noise2.txt`).
  - In steps 3,926-4,925 the binned means are 34-39 at 400 to 1,100
    decisions and 31-33 at 1,100 to 1,600, then rise to 42 and 54 for
    groups of 1,600 to 2,700 (long games).
  - Over steps 1,001-4,925, each step divided by the local median of the
    4-side groups, the 4-side groups alone give a slope on 1/B of +0.042
    [-0.042, +0.143] per 1/(1,000 decisions), and +0.006 on log(decisions
    per side) (95% block-bootstrap intervals).
  - In 1,000-step windows the 4-side groups' b is 3,944, 3,495, 14 and
    -1,766, against 12,910, 7,484, 6,541 and 7,346 with all groups.
  - Where the slope comes from: it is the 157 groups of 1 to 3 game-sides.
    These differ from the rest in kind: short leftover sides, and long
    games.
- **So decisions within a game-side do not average the noise.** A game's
  decisions share its situation and the memory's chain, and the gradient
  noise behaves as if its unit were the game-side.
  - [Corrected after verification, 2026-12-19] Not entirely. The flat
    run is partly a difficulty confound: within the 4-side groups of steps
    2,001 to 4,925, log decisions and log `policy_ce` correlate 0.40.
    log|g|² on log decisions alone gives −0.095 ± 0.045, and with log
    `policy_ce` added −0.275 ± 0.049 (−0.205 ± 0.052 with a trend)
    (`v2_pairs.txt`). As elasticities, these put 20 to 28% of |g|² in the
    part that averages down with decisions. The group's CE comes from the
    same sampled actions as its |g|², so the control may overcorrect. Most
    of the noise still behaves as if its unit were the game-side.
- **The group kinds roughly follow 1/(game-sides).** In normalised units
  (`a1_noise2.txt`), 1-side groups read 8.98 ± 0.93, 2-side 2.99 ± 0.49,
  3-side 2.32 ± 0.23 and 4-side 1.78 ± 0.03. Pure 1/k from the 4-side
  level gives 7.1, 3.6 and 2.4.
  - **The fit.** a + c/k gives a = -0.44 [-1.00, +0.13] and c = 8.8 [6.6,
    10.9]: |G|² cannot be told from 0.
  - **The bound, and why it does not hold.** Taken at face value, c/a ≥ 41
    to 52 game-sides at the 2.5% point (two bootstrap runs, `a1_extra.txt`
    C and `a1_noise3.txt`). But this bound rests
    on the 26 one-side groups. Without them a = +0.49 [-0.35, +1.34], and
    the share of a 4-side group's mean square that would not average down
    is 0.28, with a 97.5% point of 0.75 (`a1_noise3.txt`). That is no
    bound.

**So, from grad_norm alone:**

- the per-decision B_simple is not defined (the iid-decision model fails);
- the game-side B_simple is not bounded robustly, because the run varies
  its game-sides too little and in confounded ways (96% of steps after
  1,000 have 4).

### 2b. What bounds the signal: Adam's update (§3c)

At the run's group, each step's trunk gradient carries at most about 4-5% of
its whitened energy in a component that persists over 10 steps. So noise is
at least about 20 times the signal in energy.

- **If the noise falls as 1/game-sides,** B_simple is at least about 80
  game-sides, about 20,000 decisions, against the run's 4 game-sides and
  about 1,040 decisions.
- **In Adam's metric, not SGD's.** This is the noise scale in Adam's
  preconditioned (whitened) metric, which is the one that sets Adam's step.

### 2c. Assumptions and failure modes, plainly

- **Drift.** |G| drifts inside a window. Windows of 300 to 1,000 steps keep
  that small; the slow fall of the gradient's size is divided out in
  `a1_noise2`.
- **Heterogeneity.** Group kinds differ in more than size: length moves
  both the KL and the gradient's size (§1b; long games read higher on
  both). With B ≈ 4 x length for 96% of steps, a length effect cannot be
  told from a 1/B effect, and only k's variation separates them. That
  variation is thin and confounded with kind.
- **The value head's share.** grad_norm includes the value head's
  gradient, whose share is not logged.
- **The bootstrap.** Resampling steps (or blocks of 50) treats groups as
  independent given the weights. Successive groups are other games, so
  that holds apart from the weights' drift.

## 3. The update

### 3a. Sizes by module (`a1_adam.txt` E; rms over each window)

| steps | total | trunk | encoder | target_proj | value_head | weapon_head | memory_write | memory_initial | memory_slots | type_head | actor_head |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 101-1,000 | 0.2346 | 0.2277 | 0.0248 | 0.0149 | 0.0129 | 0.0139 | 0.0438 | 0.0075 | 0.0062 | 0.00057 | 0.00051 |
| 1,001-2,000 | 0.2365 | 0.2319 | 0.0180 | 0.0192 | 0.0154 | 0.0123 | 0.0312 | 0.0061 | 0.0057 | 0.00061 | 0.00048 |
| 2,001-3,000 | 0.2260 | 0.2214 | 0.0169 | 0.0193 | 0.0181 | 0.0128 | 0.0292 | 0.0053 | 0.0054 | 0.00062 | 0.00047 |
| 3,001-4,000 | 0.2247 | 0.2200 | 0.0163 | 0.0204 | 0.0198 | 0.0138 | 0.0286 | 0.0053 | 0.0051 | 0.00066 | 0.00047 |
| 4,001-4,925 | 0.2308 | 0.2256 | 0.0162 | 0.0219 | 0.0218 | 0.0145 | 0.0303 | 0.0053 | 0.0053 | 0.00072 | 0.00048 |

- **The trunk carries 96% of the update's square.** The update's norm has
  been flat since the warmup, at the constant rate.
- **It barely depends on the group's size.** The rms update is 0.279 for
  groups under 400 decisions and 0.222-0.232 for every size from 400 to
  2,700. That is the prereg's standing note
  (`docs/large_network_prereg_20261204.md:3786-3801`), and it is what
  noise-dominated Adam gives: the momentum averages about 10 steps and v
  about 1,000.

### 3b. How many coordinates move (`a1_adam.txt` A)

- **The step-1 count.** At step 1 Adam's update is lr x g/(|g| + eps), so
  (update/lr)² counts the coordinates whose gradient is well above eps:
  147,218,533 in all, 139,510,596 in the trunk.
- **Against the registered count.** The registered count is 159,959,355
  parameters, with about 151.0M in the 12 layers
  (`docs/large_network_prereg_20261204.md:67-72`, `:197-203`). So about 8%
  of the trunk had a gradient near or below 1e-8 at step 1.
- **Dead units are possible.** The layers are torch's default
  `nn.TransformerEncoderLayer` (`wesnoth_ai/model.py:162-166`: ReLU,
  post-norm), so dead feed-forward units are possible later. The logs
  cannot count them.

### 3c. Adam's ratio: signal against noise (`a1_adam.txt` B-E, `a1_adam2.txt`)

**The ratio.** Let r² = (update/lr)²/N, the mean over coordinates of
m̂²/v̂.

- **The bound needs no noise model.** Per coordinate, E[m²] = μ² + Var(m)
  ≥ μ², and v is the mean square of g over v's span, about μ² + σ². So
  the persistent share f = μ²/v is at most r².
- **The benchmark.** If successive gradients are independent, r² = 0.0526
  at a steady state ((1-β1)/(1+β1)). A gradient that repeats moves it
  toward 1, by r² = (1 - f) x 0.0526 + f.

**The trunk's readings** (block-bootstrap errors, blocks of 50):

| steps | r² trunk (step-1 N) | f bound, 97.5% | noise/signal at least | point f against 0.0526 |
|---|---|---|---|---|
| 1,001-2,000 | 0.0386 ± 0.0012 | 0.041 | 23 | -0.015 |
| 2,001-3,000 | 0.0351 ± 0.0011 | 0.037 | 26 | -0.018 |
| 3,001-4,000 | 0.0347 ± 0.0010 | 0.037 | 26 | -0.019 |
| 3,926-4,925 | 0.0368 ± 0.0013 | 0.039 | 24 | -0.017 |

**How the bound moves with its inputs:**

| assumption (steps 3,926-4,925) | f at most | noise/signal at least |
|---|---|---|
| N = 151.0M | 0.034 | 28 |
| 30% of the trunk dead | 0.053 | 18 |
| half of the trunk dead | 0.074 | 13 |
| v's lag (v reads 1.28 x the last 100 steps' mean square, median) | about 0.047 | about 20 |

**Readings:**

- **Signal share about 0.** The trunk's r² sits at or below the
  independent-noise value in every window from step 1,000. The point
  reading of the persistent share is about 0. The bound is 4-5% of a
  step's whitened energy (7% if half the trunk were dead).
- **The heads read lower still.** r = update/(lr √N₁) per module, steps
  4,001-4,925:
  - below the independent-noise r of 0.229: actor_head 0.151, type_head
    0.160, target_proj 0.151, weapon_head 0.137, memory_write 0.178;
  - above it: the encoder 0.260 and memory_initial 0.240;
  - rising: value_head, from 0.123 (steps 101-1,000) to 0.207.
- **Why below 0.229, the logs cannot say.** It can come from successive
  gradients that partly cancel, an oscillation in stiff directions at this
  step size. Or it can come from heavy-tailed gradients, which make E[m²/v]
  fall below 0.0526 even for independent noise.
  - [Added after verification, 2026-12-19] Two more causes fit, and
    moderate tails fit less well than written. In simulation:
    - t3-tailed noise keeps r at 0.227 (`lv_adam_walk.txt`).
    - v lagging the falling gradient scale (mean |g|² 57.8, 43.6 and 37.4
      over steps 2,001-3,000, 3,001-4,000 and 4,001-4,925; the 1.28 x of
      the table above), with the step-1 count's 8% of idle coordinates,
      gives 0.193 with no cancellation.
    - A mild cancellation of 0.2 gives 0.185 (`v3_walk.txt`).
- **A check that failed.** A self-calibration, regressing S_t - 0.81
  S_{t-1} on grad_norm_t²/V_t to read N from the data, returned N of 1.7 to
  3.7e7, against 1.4e8 (`a1_adam.txt` C). So a step's grad_norm does not
  spread over the coordinates as the typical gradient does. The
  profile-aware benchmark and sections C and D of `a1_adam.txt` lean on
  that spreading, and are not used here.
- **Step 2.** Its ratio S₂/N = 0.748, against 0.50 for two independent
  gradients of equal size. At the fresh weights, gradients repeated.

### 3d. The update against the weights' size (`a1_extra.txt` D)

- **No weight norm is logged.** Only the initial scale is derivable, from
  torch's default initialisation (computed, not read from a checkpoint).
- **The initial scale.** The 12 layers' matrices and biases have norm 207;
  with the LayerNorm gains, 260.
- **The step against it.** The trunk's rms update over steps 3,926-4,925,
  0.2266, is 0.9 to 1.1e-3 of that a step. A coordinate's rms step is lr x r
  = 1.9e-5.
- **Over 1,000 steps:** 7.2 if the steps were independent, 227 if they all
  pointed one way.
  - [Corrected after verification, 2026-12-19] Under pure noise, Adam's
    steps are not independent. Momentum correlates successive updates over
    about (1 + β1)/(1 − β1) = 19 steps, so pure noise travels about
    √(1,000 × 19) × 0.229 ≈ 32. In simulation at the run's step norm it is
    30 to 32 across Gaussian, t3, v-lag, idle-coordinate and
    mild-cancellation cases (`v1_curves.txt` [E], `v3_walk.txt`). So 7.2 is
    not the noise reference. The 227 stands.

### 3e. The successive updates' correlation

It is not recorded: only norms are logged. §3c's ratio is the one indirect
reading.

## 4. Noise-limited, step-limited, or capacity- or data-limited?

### What the logs support

- **The steps are noise-dominated.** Two separate readings agree:
  - Adam's ratio bounds the persistent part of the trunk's step at 4-5% of
    its energy, with a point reading of about 0.
  - Within the run's groups, adding decisions from the same 4 game-sides
    does not shrink the gradient's noise.
- **The noise costs held-out KL, in the within-run sense.** The steps'
  own games read 2.45 ± 0.39 nats per unit of recent mean squared update,
  and the probe 3.0 ± 0.3. Departure 14's apparent drop at step 4,623 is
  largely the end of the high-u stretch.
  - The direction of cause is not fixed by these logs. Larger updates may
    push the weights off, or weights that have wandered off may draw larger
    and more aligned gradients. Both are the excursions that an average of
    the weights removes.
- **The fall goes on, slowing.** -0.056 ± 0.021 a 1,000 steps raw, -0.074
  ± 0.024 length-adjusted, against about -0.09 a thousand steps earlier.
  More steps still help, at a falling rate, about 40 to 55 Elo a 1,000
  steps now on the legs' map. [Corrected after verification, 2026-12-19:
  about 20 to 55. The low end is the chord from step 4,000 to the
  teachers' point, 307 Elo a nat
  (`training/metrics/players_kl_20261219/README.md:387-388`). The legs'
  435 rests on two single probes, and their 200-step windows give 615
  (`v4_misc.txt`).]

### What they do not tell apart

- **How much a decay or an average would buy.** The tie to u is measured
  over u from 0.040 to 0.075. The 0.16 nats of the line to u = 0 is an
  extrapolation. Departure 15's reading (the averages at decays 0.99 and
  0.998, probed from step 5,000) measures exactly this, on the probe.
- **Whether lr is too high for the batch, or the batch too small for the
  lr.** In this regime they are one statement, the same trade.
  - A larger group would cut the noise only through more game-sides, at
    proportional card time, so progress per hour would barely move.
  - A lower rate or an average lowers the noise floor at the cost of the
    trend's speed. Which wins is the reading departure 15 sets up, or a
    registered run.
- **A floor near 0.70 against a continued fall.** The unseen steps sit
  between the exponential and the free-floor power law, inside 1.4
  standard errors of each. The exponential's floor is not identified as a
  noise floor rather than a limit of another kind: the shape is shared.
- **Capacity.** Nothing in these logs speaks to it. Another record does: a
  15.8M network reads 0.056-0.107 on the same probe
  (`training/metrics/players_kl_20261219/README.md`). So the 160M
  student's representational capacity is not what holds it near 0.72. A
  limit of optimisation (the noise floor, or slow progress on moves and
  recruits) is not excluded.
- **Data.** Not limiting in the sense of exhaustion. 5.11M of the 25.5M
  stored decisions are used, none twice, and the steps' readings are on
  the same distribution as the taught games. The players' own sampling at
  temperature 1 is part of the per-decision gradient noise, and cannot be
  separated from the rest here.

### Readings the logs lack, cheap to add

These are for the session that owns the run; nothing here changes it.

- **The cosine of successive updates.** One dot product over the float32
  weights of record already in host memory at `_apply`. It would tell
  cancellation from independence, which §3c cannot.
- **The distance between the weights of record and each average**, once
  departure 15's averages exist. It gives the noise excursion's size
  directly.
- **Per-group gradient norms.** `tools/pg_adam_step.py:152` already
  computes them for the loop.
- **Per-kind teacher_kl in the step rows.**

## Files

All in `C:/Users/momom2/wt/audit_20261218/gap_levers_20261219/`. Run each
with `bash run.sh <script> <output>`, which runs it at Idle priority on one
thread through `run_low.cmd` and appends to `jobs.log`.

| script | output | what it backs |
|---|---|---|
| `a1_common.py` | (no output) | the shared readers; the cut at step 4,925; the pins |
| `a1_inspect.py` | `a1_inspect.txt` | keys, group sizes, the schedule, loss-scale changes, layers switches, process starts, probes, legs |
| `a1_curve.py` | `a1_curve.txt` | §1a windows, §1b composition, §1c fits, §1d slopes |
| `a1_compare.py` | `a1_compare.txt` | §1d forms against the unseen steps, §1c warmup-out fits, §1i value windows |
| `a1_events.py` | `a1_events.txt` | §1f probe against steps, §1g tie to u, §1h jumps (raw) |
| `a1_extra.py` | `a1_extra.txt` | §1i value slope, §1h jumps net of u, §2a game-side bound, §3d update against the initial scale |
| `a1_noise.py` | `a1_noise.txt` | §2a windows, 1,000-step windows, bins |
| `a1_noise2.py` | `a1_noise2.txt` | §2a normalised pooled models, by kind |
| `a1_noise3.py` | `a1_noise3.txt` | §2a robustness of the game-side bound |
| `a1_adam.py` | `a1_adam.txt` | §3a-§3c N at step 1, ratios by module, the failed self-calibration |
| `a1_adam2.py` | `a1_adam2.txt` | §3c the trunk's r² with errors, the bound and its sensitivity |

The copies (`log.jsonl`, `probe.jsonl`, `legs.json`, `config.json`,
`teach.log`, `runner.log`, `matches.log`) are kept beside the scripts, so
that every output reproduces.

## Conduct

- **Reads only.** No torch, no pytest, no card, no repository import.
  Every python run read only the text copies here and took 0.1 to 2.5 s;
  each is in `jobs.log`, which the sibling parts of this audit share.
- **One slip.** At about 22:24 an empty `python -` heredoc was started by
  mistake. It waited on input, read nothing, did no work, and was stopped
  after about two minutes. It is recorded in `jobs.log`.
- **No forbidden names.** No process was started whose command line names
  the run's tools. The teaching tool's source was read with the Read tool
  only.

## Changes after verification (2026-12-19)

The verification pass (`v1_curves`, `v2_pairs`, `v3_walk` and `v4_misc` in
this folder) reproduced this note's windows, slopes, fits and ratios. Four
corrections follow from it. Each is marked in place, made with the Edit
tool, with no python run.

1. **§3d.** The pure-noise walk over 1,000 steps is about 32 at the run's
   step norm, not 7.2: momentum correlates Adam's steps.
2. **Summary and §2a.** The flatness of |g|² across decisions within the
   4-side groups is partly a difficulty confound. With the group's
   `policy_ce` held fixed, 20 to 28% of |g|² falls with decisions
   (`v2_pairs.txt`).
3. **§3c.** v's lag and idle coordinates can lower r as well as
   cancellation can. t3 tails barely lower it.
4. **§4.** More steps are worth about 20 to 55 Elo a 1,000 steps, not 40 to
   55.
