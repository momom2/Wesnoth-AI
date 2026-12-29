# Design constants — derivations and rationale

This document collects numerical constants used in our model,
training, and search code that AREN'T arbitrary tuning knobs but
are DERIVED from a specific assumption or measurement. It exists
because re-deriving a constant from a docstring fragment costs
real time, and because constants get copy-pasted across files
faster than their justifications do.

## How to use this document

**When a constant is derived (from math, from a measurement, or
from a fixed external standard), add an entry here.** Required:

- The constant's name + value (e.g. `cliffness_max = 0.577`)
- Where it's defined in code (file:line or symbol name)
- The derivation: math, measurement protocol, or external source
- A "why this number specifically" note — what it would mean if it
  were different, what bounds it on each side

**When you find yourself writing "where does this value come from?"
in a code comment, the rationale belongs HERE, not in the
comment.** A two-line code comment + cross-reference here is fine
and preferred.

**Tuning knobs that are arbitrary defaults DON'T belong here.**
This doc is for derived / measured / canonical constants only.
Things like learning rate, c_puct, dirichlet_alpha live in
`constants.py` with their own comment block; if they're
defended by experiment, the experiment goes in BACKLOG.md.

---

## Table of contents

- [Gumbel target: `gumbel_rescale_floor`](#gumbel-target)
- [Value head / cliffness](#value-head--cliffness)
- [Encoder normalizations](#encoder-normalizations)
- [Gumbel q-transform: `c_visit`, `c_scale`](#gumbel-q-transform-c_visit--50-c_scale--01-rescale-to-01)
- [Value trust region: `trust_delta`](#value-trust-region-trust_delta--008-2-c51-atoms-2026-09-02)
- [Consistency-term precision: `sigma2`](#consistency-term-precision-sigma2--point--128--se-2026-09-03)
- [TCS linear-link advantage gain: `target_beta`](#tcs-linear-link-advantage-gain-target_beta--50-2026-08-17)
- [`CERT_RESERVE_PAD` (tools/plan_tournament.py)](#cert_reserve_pad--20-toolsplan_tournamentpy)
- [`_T_CRIT` (tools/plan_tournament.py)](#_t_crit--2-337-3-20-4-172-5-161-toolsplan_tournamentpy)
- [Search tempo bonus: `tempo_bonus`](#search-tempo-bonus-tempo_bonus-2026-09-04-default-is-00)
- [Activation bytes per token (tools/sequence_timing.py)](#activation-bytes-per-token-toolssequence_timingpy-2026-10-13)
- [The natural step's KL](#the-natural-steps-kl-2026-12-29)

---

## Gumbel target

### `gumbel_rescale_floor = 0.04` (one C51 atom)

**Defined:** `tools/mcts.py` (`MCTSConfig.gumbel_rescale_floor`),
CLI `tools/sim_self_play.py --mcts-gumbel-rescale-floor`.

**Derivation:** the C51 value head quantizes [-1, +1] into 51 atoms,
so its resolution is `2 / (51 - 1) = 0.04` — one atom. A root whose
completed-Q spread is below one atom is indistinguishable from value
noise. The sigma rescale divides the Q vector by
`max(spread, floor)`, so with the floor at one atom, sub-resolution
spreads scale the injected target perturbation down proportionally
(smooth fade to the prior), while any spread ≥ one atom is passed
through unchanged.

**Why it exists (2026-08-12 diagnosis, "the self-play loop is
distilling its own noise"):** the legacy floor of `1e-8` made the
min-max rescale fully scale-invariant, so a pure-noise root received
the same `(c_visit + max_N) · c_scale ≈ 5.2`-logit target
perturbation as a decisive one — measured KL(target‖prior)
independent of value-noise level. Iterated, that is a sharpening
random walk on the policy; it also explains the measured
raise-`--mcts-sims`-doesn't-help result (more sims raise the sigma
gain, not the signal). Regression tests:
`test_gumbel_rescale_floor_fades_noise_targets_to_prior`,
`test_rescale_floor_caps_rank_noise_amplification`. Live instrument:
the `distill_kl_prior` telemetry column.

---

## Value head / cliffness

### `cliffness_max = 0.577` (≈ 1/√3) — HISTORICAL since 2026-08-10

**Status:** the two in-search consumers (`cliffness_bootstrap_alpha`
Bayesian backup shrinkage and `adaptive_sim_budget`, with
`cliffness_max` as its normalizer and `_BOOTSTRAP_PRIOR_VAR = 1/3`)
were DELETED 2026-08-10 (technique review, user ruling X2 — both
uncalibrated and never measured; `git log -S cliffness_bootstrap_alpha`
recovers the code). `output.cliffness` itself and the root-cliffness
debug log remain. The derivations below are preserved for any future
epistemic-uncertainty revival (BACKLOG item 8).

**Derivation:** `cliffness = std(Z(s))` is the standard deviation
of the network's predicted categorical value distribution over
atoms in [V_MIN, V_MAX] = [-1, +1]. The MAXIMUM possible std for
ANY distribution supported on [-1, +1] is achieved by the
two-point distribution placing mass 0.5 on each endpoint, which
has std = 1.0. The maximum std for a UNIFORM-ish distribution
(maximum entropy under a fixed support) is the std of the
continuous uniform on [-1, +1]:

```
σ_uniform = sqrt((V_MAX - V_MIN)² / 12) = sqrt(4/12) = 1/√3 ≈ 0.5774
```

The discrete uniform on K=51 atoms over [-1, +1] gets to within
3 decimal places of this; verified in
`test_distributional_value.test_cliffness_high_when_distribution_spread`.

**Why this number specifically:** 0.577 is the practical "I have
no idea what's going to happen" upper bound — corresponding to
the network outputting uniform-over-atoms logits, which is the
max-entropy state of a freshly-initialized C51 head. Cliffness
above 0.577 means the network's distribution is BIMODAL or
otherwise more spread than uniform — possible in principle but
unusual to see during training. The deleted consumers used 0.577
as the normalizer for the adaptive sim budget
(cliffness/cliffness_max in [0, 1]) and 1/3 as the prior variance
in the Bayesian bootstrap shrinkage
(`scale = σ²_prior / (σ²_prior + α·cliffness²)`, uniform prior on
[-1, +1] matching a fresh C51 head's max-entropy output; at
cliffness² ≈ 1/3 that gives a 50/50 blend with the prior).

**Cross-references:**

- `model.py` `VALUE_V_MIN, VALUE_V_MAX, VALUE_N_ATOMS`: define
  the support that 1/√3 is computed against. If the support
  changes, this number changes (proportional to support range).

---

## Encoder normalizations

### `HP_NORM, MOVES_NORM, EXP_NORM, ...`

**Defined:** `constants.py`, re-exported from `encoder.py`.

**Derivation:** these are ROUGH normalizers ("typical max"
values), not derived constants — chosen to keep encoded inputs
in [0, ~1] for stable training. They live in `constants.py`
with their own comment block explaining "scale rationale".
Listed here only for completeness; if you wonder where these
come from, check the `constants.py` block — they're era-mod
overridable in one place.


## Gumbel q-transform: `c_visit = 50`, `c_scale = 0.1`, rescale to [0,1]

`tools/mcts.py` — `_gumbel_sigma` / `_rescale_q`, consumed by BOTH
sequential-halving selection and `extract_gumbel_policy_target`.

    sigma(q) = (c_visit + max_b N(b)) * c_scale * rescale(q)
    rescale(q) = (q - min q) / max(max q - min q, 1e-8)     -> [0, 1]

**Where the numbers come from.** They are the reference implementation's
defaults, not free knobs: DeepMind's `mctx`
(`_src/qtransforms.py::qtransform_completed_by_mix_value`) ships
`value_scale=0.1`, `maxvisit_init=50.0`, `rescale_values=True`, and
`_rescale_qvalues` min-maxes the completed-Q vector into [0,1]. Verified
against the source 2026-07-28.

**Why the rescale is load-bearing (not cosmetic).**

1. *Bounded sharpening.* The logit spread sigma can contribute is exactly
   `c_scale * (c_visit + max_N)` — about **8.2** at 32 sims — regardless of
   whether this node's raw Q values span 0.02 or 2.0. Without it, sharpening
   is at the mercy of the value head's current scale.
2. *Offset invariance.* Adding a constant to every Q leaves the target
   unchanged. This matters concretely: a side-to-move bias in the value head
   was measured drifting 0.06 -> 0.37 over ~1M decision steps, which without
   the rescale becomes a ~30-logit shove on every cross-turn comparison.

**The bug this replaced (2026-07-28).** We ran the PAPER's `c_scale = 1.0`
on RAW q in [-1, 1] with no rescale — the paper's constant without the
paper's normalization. That multiplies Q differences by `(50 + max_N)`
≈ 50-82, saturating the softmax: the distillation target became a near
one-hot label, so every iteration distilled `argmax` rather than a policy
improvement. Measured on the live campaign: an action whose PRIOR was ~0.16
received target mass **0.000-0.002 across four independent searches** of the
same state, while `end_turn` was inflated from a ~0.10 prior to 0.43-1.00
target. That is a systematic teaching signal, and it tracked the observed
collapse in recruiting (prior p90 mass 0.48 -> 0.30 over the regressing leg).

Guarded by `tests/test_gumbel_qtransform.py` (reference defaults, unit
interval, softer-than-old, offset invariance, monotonicity). `MCTSConfig.
gumbel_rescale_q` exists only as an A/B escape hatch.

**Two implementation notes.**

*Completed-Q, not raw Q.* Both call sites feed `_completed_q(root, edges)`
into sigma: visited edges keep their own q, unvisited ones take `v_mix`.
Using raw `edge.q_value` would inject **0.0** for every unvisited edge, and
on a node whose visited Q are all negative those zeros anchor the rescale
window's upper bound — distorting the transform state-dependently. Caught
in review of 4fecbca; guarded by
`test_completed_q_uses_v_mix_not_zero_for_unvisited`.

*The escape hatch is not "the old behaviour".* `gumbel_rescale_q=False`
alone, at the new `c_scale=0.1`, is a THIRD regime (soft but unrescaled).
To A/B against the pre-2026-07-28 setting you must set BOTH
`gumbel_rescale_q=False` AND `gumbel_c_scale=1.0`.

## Value trust region: `trust_delta = 0.08` (2 C51 atoms) (2026-09-02)

Defined: `TrainerConfig.trust_delta` (wesnoth_ai/trainer.py);
consumed by MCTSPolicy's dual ascent on `trust_lambda`.

The trust region bounds how far one iteration's updates may move
the value head's mean prediction on search-consulted states. Its
radius is the search's own DECISION RESOLUTION: TCS accepts a
candidate turn when the re-graded value difference clears
`min_delta` and two-stage acceptance, and the probe-measured
median accepted delta is ~2 C51 atoms (docs/archive/tcs_spec.md, the
300-state probe; atom spacing 2/50 = 0.04 -> 0.08). Moving the
consulted valuations by MORE than that per step re-scrambles the
comparisons the search just made (signal-profiler round 5:
3-4 atoms/step at seed; arm VG: up to 8, then K-collapse). Larger
delta = search's substrate can be rewritten between iterations;
smaller = the head can barely learn on consulted states at all.
The multiplier lambda is NOT a constant: proportional
multiplicative dual ascent, lambda <- lambda * (dv_consult /
delta), per-iteration factor bounded to [1/2, 4] for controller
stability. Its INITIAL value is measured, not guessed (VG2
postmortem: iteration 0 at lambda=1 was unprotected and the
collapse horizon is one iteration): the calibration harvest runs
one production iteration at lambda=1 on a scratch copy and sets
lambda0 = p90(dv)/delta -- the upper spread of the measured
movement (a risk posture: too much lambda costs a couple of slow
iterations, too little costs the leg), relaxed by the controller's
own halving as iterations confirm dv < delta. lambda0 rides the
calibrated checkpoint's training_meta with the recipe fingerprint
(frame, projection depth, rollouts per label) and is refused on
mismatch. (The initial PPO-style x2/÷2 schedule was replaced
2026-09-02 after VG2 iteration 0 read dv 0.38 = 4.7 delta: a
doubling schedule needs ~3 iterations to answer that, against a
measured ~4-iteration collapse horizon.)

## Consistency-term precision: `sigma2 = point + 1.28 * SE` (2026-09-03)

Defined: MCTSPolicy._vg2_prepare (tools/mcts_policy.py).

The Gaussian consistency term's strength is 1/(2 sigma2), where
sigma2 = var(search - rollout) - mean(1 - V^2) is the search
estimate's residual variance after subtracting the rollout's own
outcome noise. Both quantities are ~0.95; their difference is
small and its standard error, var * sqrt(2/(n-1)) ~ 0.14 at
n=96 pairs, EXCEEDS the point estimate (0.05-0.10). Arm VG3
showed the consequence: the point estimate drifted to 0.067, the
term's precision hit ~7 per state, and it owned 99% of the update
direction (self-distillation; pin 6-0-18). The precision the term
is allowed is therefore the upper bound of a one-sided 90%
confidence interval on sigma2 (z = 1.28): the strength the pairs
can support, not the strength a noisy point estimate happens to
read. It is a confidence bound, not a cap: with more pairs it
tightens toward the point estimate. A calibrated seed written
before this change (seed_imit_tierb_start_vg3cal.pt) carries the
POINT sigma2 and must be recalibrated before use.

The rollout-noise term itself is MEASURED since 2026-09-03: two
playouts per grounded state (GroundingConfig.rollouts_per_state =
2) give the variance of the paired label directly (z_pair_var =
sample variance / k); the 1 - V^2 proxy, which overshot in VG3
(the observed pair spread 0.90 fell below the proxy's 0.95 and
floored sigma2), remains only as the single-rollout fallback.

## TCS linear-link advantage gain: `target_beta = 5.0` (2026-08-17)

`tools/turn_search.py::tcs_target_distribution(link="linear")` builds
the TCS distill target as
`prior^lam * max(0, 1 + beta*(q - LOO_mean))`, where `LOO_mean` is
the mean boundary value of the OTHER evaluated actions at the same
coordinate. The link is linear in q by USER RULING (2026-08-17):
"random draw among the evaluated actions should not push their
probability up" — under an uninformative value head, evaluation
EXPOSURE must carry no expected mass gain, which the exp/sigma link
violates through Jensen's inequality (the leg-3 `end_turn` exposure
ratchet: +0.068 expected target mass per coordinate for an
always-evaluated action under pure noise vs +0.002 for an
equal-prior decoy; see docs/archive/leg3_passivity_rootcause_20260817.md R2
and tests/test_turn_target_link.py's decoy invariant).

**Why beta = 5.** The natural unit for value differences is the C51
atom, width `2/(51-1) = 0.04` (docs/design_constants.md, C51
section). Anchors:

- The rung-1 probe's **median accepted improvement was 0.070 ≈ 2
  atoms** (docs/archive/tcs_spec.md validation). At beta=5 a 2-atom
  advantage earns a multiplicative factor 1 + 5*0.08 = **1.4** —
  a firm but not saturating push, comparable in spirit to the
  Gumbel path's post-fix "soft improvement, not argmax" regime.
- The zero-clip lands at advantage `-1/beta = -0.2` = **5 atoms
  below the evaluated peers' mean**: an action has to be
  decisively outclassed before its target mass zeroes. Clip
  frequency is telemetered (`link_clip_frac` rides the distill
  stats); a high clip rate in production means beta is too hot.
- Sensitivity is linear (it is the point of the link): halving
  beta halves every push. No cliff, no saturation, so the knob is
  safe to tune from telemetry.

`beta` scales down with `distill_target_temp` (temperature applies
to the advantage, not as an exponent, to preserve the linearity
that makes the link exposure-invariant).

## CERT_RESERVE_PAD = 2.0 (tools/plan_tournament.py)

Safety factor on the plan-tournament certification reserve's
half-turn cost estimate. The reserve guards the invariant "an
optimistic cost estimate shrinks selection, never certification"
(review round 6). 2.0 is PICKED, not derived: no half-turn length
distribution has been measured yet (review round 8, C4) -- the
telemetry columns pt_half_est and pt_cert_starved_rate from the
step-1 match are the measurement that will replace it. Scope
(round-21 C3): the pad only discounts while PAD x est <
project_max_actions, i.e. est < 10 at the defaults -- at the
documented operating point (est ~12-17) the reserve sits at the
hard bound and the pad is inert, so its calibration loop applies
to the short-half-turn regime only. Priced at the hard bound
(project_max_actions) instead, the reserve over-charged ~250
forwards and pushed fundable long side-turns into value-only
abstention (review round 7, C0).

## _T_CRIT = {2: 3.37, 3: 2.0, 4: 1.72, 5: 1.61} (tools/plan_tournament.py)

n-aware critical factors for certification acceptance
(mean > crit * sd / sqrt(n)). The legacy rule (factor 2 at n=3,
from turn_search.two_stage_accept) has band-free false-accept rate
P(t_2 > 2) = 0.0918; these are the t_{n-1} quantiles at 1 - 0.0918,
holding that alpha for every replicate count a mid-stage budget
death can leave (n=2 under the raw factor-2 rule inflates alpha to
0.148 -- review round 8, C0, verified by simulation). n=2:
tan(pi*(0.5-0.0918)) = 3.37; n=4/5 from the t-quantile tables.
Coverage rule (round-9): config_from_args clamps cert_redraws to
the tabled range, so every reachable replicate count has an
alpha-holding factor; extend the table before raising the knob
ceiling.

## Search tempo bonus: `tempo_bonus` (2026-09-04; DEFAULT IS 0.0)

No shipped DEFAULT is 0.44: `tools/az_loop.py`'s `--tempo-bonus`
defaults to 0.0. 0.44 is the DERIVED value the section below
computes, and it is quoted as that in az_loop.py (the flag's own
help, and again later), mcts_policy.py and sim_self_play.py.

Used by `tools/az_loop.py --tempo-bonus` with `--value-center`: the
search value center is `mean_V - tempo_bonus`, so search reads every
value as `V - mean_V + tempo_bonus`. In the mover frame an acting
child keeps the side (its Q carries `+tempo_bonus`) and the end_turn
child flips it (`-tempo_bonus`), so the constant prices the tempo
that ending the turn hands over: a gap of `2 * tempo_bonus` in
favour of acting when the head is flat within a turn.

Derivation: the imitation seed's value head sits at +0.44 above its
labels on its own self-play states (measured +0.48 on az2 iteration
0, +0.45 on az3 iteration 0, both 24-game batches), and that seed
plays K median 10-12 with 23-24/24 decisive under plain 32-sim
search -- the strongest configuration ever measured. Correcting the
level to the label mean (which outcome training does within ~8
iterations) drops K to 4-7 with 63-84% decided: with a level-free,
tempo-blind head, PUCT's act-vs-end choice falls to the priors, and
end_turn is usually the single highest-prior action. The bonus
restores the seed's measured act/end balance explicitly and keeps
it fixed while the head's level is trained to the labels. It is a
config constant, not a weight, so it can be revised from
measurement (e.g. the value of a tempo estimated from handover
pairs once the head learns tempo).

## Activation bytes per token (tools/sequence_timing.py, 2026-10-13)

`ACTIVATION_BYTES_PER_TOKEN_LAYER = {"padded": 17_000, "packed": 10_800}`:
the bytes one trunk token leaves for the backward pass in one layer of the
sequence trainer's network (d_model 384, d_ff 1536, 12 heads) under
bfloat16 autocast. `--activation-budget-gb` divides its budget by these
(times the layers, scaled by d_model / 384) to decide how many of a
window's last time steps keep their activations instead of being
recomputed (`plan_kept_steps`). The padded trunk's count is per padded
token, the packed trunk's per real token.

Derivation: an estimate from the tensors autograd saves in one post-norm
`nn.TransformerEncoderLayer`, per token (2 bytes in bfloat16, 4 in
float32, 1 for a dropout mask):

| saved for the backward pass | padded | packed |
|---|---|---|
| in-projection input (bf16, d) | 768 | 768 |
| q, k, v (bf16, 3d) | 2,304 | 2,304 |
| attention output, out-projection input (bf16, d) | 1,536 | 768 |
| softmax log-sum-exp (fp32, per head) | 48 | 48 |
| dropout masks after attention, in the MLP, after the MLP (d, d_ff, d) | 2,304 | 0 |
| norm1 input, norm2 input (fp32, 2 x d) | 3,072 | 3,072 |
| linear1 input (bf16, d) | 768 | 768 |
| ReLU output (bf16, d_ff) | 3,072 | 3,072 |
| dropout output, linear2 input (bf16, d_ff) | 3,072 | 0 |
| **total** | **about 17,000** | **about 10,800** |

The padded figure is the readers' count of the 2026-10-13 plan
(docs/trainer_speed_20261013.md); the packed path saves no dropout masks
or dropout outputs (it has no dropout) and one copy of the attention
output instead of the MHA path's layout copy. Both are estimates, not
measurements: every steps.jsonl row records the bytes the kept steps
measured (`kept_gb`, from `torch.cuda.memory_allocated` around their
forwards) over their tokens (`kept_tokens`), and
`--activation-bytes-per-token` takes the measured figure in their place
(scripts/trainer_speed_box.sh measures it before it chooses a budget).
Too low a figure keeps more steps than fit: the step runs out of device
memory. Too high keeps fewer: slower, never wrong. Whichever figure is
used, the numbers trained are the same (the recomputation restores the
random state its forward drew from).

## The natural step's KL (2026-12-29)

`scripts/simple_loop_local.py --natural-kl 0.0025 --natural-kl-until 43` (`kl_of_round`): a step of KL 0.0025 a
decision each round to round 43, then 0.0025 x 43 / k at round k. It is a course for the small network's self-play in
the turn form, derived from the survey's balance (`training/metrics/speed_survey_20261228/algorithm.md`, 5.2). The
balance is a model of the old loop's matches; no game has tested the course.

**The balance** for rounds of 256 games, x the step's length in units of the running test's own (rate 1.41e-5), whose KL
is 0.0015 along one round's gradient (`training/metrics/natural_step_20261229/README.md`):

    dL = G w x e^(-(L - 195.1) / E) - D x^2     a round

- D = 0.56 Elo: the noise's cost, the old loop's 0.28 at 128 games and rate 1e-5, times 1.41 squared. The KL goes with
  x squared too, so a nat of noise costs 371 Elo.
- G = 1.02 Elo: the gain at +195.1, where the old loop's cost and gain cancelled, times 1.41 for the rate, 1.41 for twice
  the games and 1.83 for the lesson's pace. w is what the natural step is worth against Adam's.
- E = 81 Elo: the gain falls by e with every so many.

**The best course.** The best length at each level is x = G w e^(-(L - 195.1) / E) / (2 D). Put back, it gives
e^(2 (L - 195.1) / E) growing in proportion to the rounds, and so a KL that falls as B / k with

    B = E / 2 x 0.0015 / D = 0.109

whatever w is: each time the rounds grow by e, the noise costs E / 2 Elo and the level, net of that, rises by E / 2.
0.0025 x 43 = 0.1075. The KL of round k is the same for rounds of any size: B / k counts games on both sides.

**Why these numbers** (`kl_course.py` beside the natural step's record): over 64, 128, 256 and 512 rounds from +190 the
course stays within 3 Elo of the best one where w is 1.4 to 3, and within 5 where it is 1. With 22 in 43's place it loses
up to 4, with 130 up to 18. A KL that stays at 0.0025 for good loses 46 Elo by round 512 where w is 1.4, and one of 0.0015
loses 27. D and E are each known to about a third, so B may be off by half; at half or twice the best KL a round keeps
91 or 83% of the best one's gain.

## How long an edge lasts: `EDGE_TURNS = 9.0` (2026-12-29)

`wesnoth_ai/pg_loss.py`. The value estimate is taught on a network's games against itself. Against a weaker opponent the
network wins more often than it says, by the most at the start: later the edge already shows in the position. Fitted on the
7,500 games of the line `small_ends` against 14 past selves (rounds 1 to 15), one number an opponent, each half of the games
read by the other half's fit: with exp(-t / 9) of the edge left at the player's turn t the log loss a game is 0.4773. Eight or
ten turns read the same within its error, six 0.0007 ± 0.0002 more, fifteen 0.0009 ± 0.0002, an edge that stays whole 0.0068,
no edge 0.049 (`training/metrics/opponent_edge_20261229/`).

`EDGE_PRIOR = 2.0`, one standard deviation of an edge in log-odds before any game is seen, is some 350 Elo, about the most
between two networks of the pool. Beside 500 games it takes 0.015 off an edge of 1.8, the largest there, and less off others.
