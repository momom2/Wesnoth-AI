# The self-play learning step: what it computes, its signal and noise, and what limits a round

Read on 2026-12-28 on `main` at dc6aa4e7, for the session that designs the next weeks.
Read only: no network was run, the card was not used, nothing changed in the project or the run.

**How each number is marked**

- **[M]** measured, in a record: the file and lines follow.
- **[R]** measured today, by me, from the stored games' logs: the script follows (in `scripts/` beside this file; section 11).
- **[C]** computed from measured numbers. **[G]** a guess, a model or a forecast.

**Short names** (under the repository unless a path is given)

| Name | File |
|---|---|
| SL | `docs/simple_loop_prereg_20261117.md` |
| LP | `docs/lambda_prereg_20261123.md` |
| VR | `docs/value_reliability_prereg_20261120.md` |
| AF | `docs/audit_fixes_prereg_20261125.md` |
| OG | `docs/own_games_rate_prereg_20261225.md` |
| TH, TA | `docs/training_dynamics_theory_20261111.md`, `docs/training_dynamics_audit_20261111.md` |
| TS | `docs/trunk_step_match_prereg_20261111.md` |
| SC | `docs/stage_c_rounds_local_prereg_20261030.md` |
| PM | `docs/loop_pure_match_prereg_20261120.md` |
| VP | `training/metrics/value_probe_20261222/README.md` |
| LB | `training/metrics/luck_baseline_20261030/README.md` |
| ST | `docs/status.md` |
| LN28 | `training/metrics/lesson_noise_20261228/`: the main session's readings of today, made beside mine |
| ED, PT | two other agents' reports of today, beside this file: `earlier-designs.md`, `pass-time.md`. read after the readings of section 3.8 were made |

**Units.** z is the result: +1 won, -1 lost, 0 no winner. Near an even game 1 of z is 347.4 Elo [C]. A match's Elo
is the network sampling at temperature 1 against `own2` at the reference's decode, 800 decisive games, plus or minus
12 to 15, unless said otherwise. A game-side is one side of one game: about 265 decisions. "Pace" is signal kept over
the root of the noise: how fast a noisy step learns, today's weight being 1.

---

## 1. The answer on one page

1. **The step is plain REINFORCE with a baseline.** Each decision's log probability is pushed by the later changes of
   the side's own win estimate, each decision further counting 0.99 times the last, up to the result. Then one Adam
   step a round. No correction for old data, no entropy term, no clipping (section 2).
2. **A round's step is almost all noise.** In the trunk one round's gradient holds 0.08% signal in squares [C, from
   AF:2195-2203]: it would take about 160,000 games, not 128, for the two to be equal. A step's cosine with
   the direction that lasts is 0.03. In the value head it is 5% and 2,500 games.
3. **The small loop did not stop for want of something to learn. Most likely its steps' noise ate their lesson.** At
   rounds 833 to 1040 the exact slope towards a sharper policy still reads +0.245 +- 0.047 of z a unit [R], yet the
   policy had stopped sharpening at round 740. It levelled off twice: at +152 +- 4 under λ 1 (rounds 240-464) and at
   +195 +- 3 under λ 0.99 (rounds 624-1024) [M]. A balance of lesson and luck foresees +42 +- 7 between the two; the
   matches read +43 +- 5, of which a change of rules may hold +22 +- 20 (section 5.2). Consistent, not proof.
4. **The largest lever I found costs no card time: another weight.** Taking λ 0.95 instead of 0.99, and the plain mean
   of both sides' logged win estimates instead of the side's own, multiplies signal over noise by **1.83 +- 0.09** on
   the small network's 1,040 rounds [R]. On the larger network's own games it cuts the noise to **0.191 +- 0.005**
   of today's [R]; its pace should rise by 1.4 to 1.9 [C]. Near the best rate the net gain of a round goes with the
   square of the pace.
   - By the same balance it would lift the level where the loop stops by about 49 Elo, at the same steps [G].
   - What it risks: a weight under λ 1 pays for what the estimate believes. The part of the push that is wrong is 25%
     of the signal in squares at 0.95 (15% at 0.97, 45% at 0.9; today's 4%) [R].
   - What is firm and what is not: the noise is confirmed with the true gradient sizes over all the policy's weights
     (section 3.1). The signal was read along 30 readable directions of the policy only.
   - It is cheapest before the first round. Adam's memory of the gradient's size takes 693 rounds to fade by half, so
     a change in mid-run shortens the steps for hundreds of rounds (section 5.1, 4).
5. **The second lever: a pass over fewer decisions.** 10% of the decisions hold 80 to 85% of the gradient's noise [R].
   Taking 37% of them with known probabilities, and dividing by those, is worth 1.64 times the games an hour on the
   larger network [C]. It needs the memory's gradient cut. On six ordinary sides that changes 0.6% of the gradient's
   square [M, LN28]; what it changes on the rare sides whose memory runs away is not known.
6. **The larger network starts with a handicap:** its win estimate is poorer, and a round teaches it 0.73 to 0.77 of
   what it would with the small one's (VP:213-232) [M, by a model]. The weight of point 4 gives part of that back.

---

## 2. The estimator

### 2.1 A round

- 128 games at temperature 1: 102 of the network against itself (204 sides), 26 against one past self drawn evenly
  from the pool (26 sides). 230 sides are trained, 26 left out (`scripts/simple_loop_local.py:146-147`,
  `scripts/simple_loop_play.py`, `tools/pg_game_pass.py:232-257`).
- The pool: the start network and every network that played a match (one round in 16).
- Then one pass over all 230 sides at the weights that played them, one Adam step, and the games are never used
  again. A match of 800 decisive games every 16 rounds, on fixed seeds.

### 2.2 The gradient

For game-side i with decisions t = 0..T-1, h_t what the side has seen (its view and its memory), a_t the action drawn:

    g = (1/N) Σ_i Σ_t  w_t ∇ log π(a_t | h_t)   -   (1/N) Σ_i Σ_t  ∇ CE( value head(stop-gradient x_t), z )

- N is the number of game-**sides** (230), not of decisions (`tools/pg_game_pass.py:606`). Decisions are summed, so a
  long game weighs more.
- The loss is `-(w * lp).sum()` plus the value's cross-entropy, coefficient 1 (`tools/pg_game_pass.py:347-370`).
- Each side climbs its own result with the other side held as it is. Refused orders are trained too, their memory
  write undone.

### 2.3 The weight

    w_t = Σ_{k>=0} λ^k (v_{t+k+1} - v_{t+k}),   v_T = z            (`wesnoth_ai/pg_loss.py:107-129`)
        = (1-λ) Σ_{k>=1} λ^(k-1) v_{t+k}  +  λ^(T-t) z  -  v_t

- **The return** is the result alone. No discount, no shaped reward.
- **The baseline** is v_t: the value head's mean, logged when the game was played, from the side's own view.
- **λ** was 1 over rounds 1 to 464 and is 0.99 since round 465.
- **A time step is one own decision.** The enemy's whole turn falls between two own decisions. About 13 decisions make
  a turn, so 0.99 a decision is 0.88 a turn; a change counts for half after 69 decisions, five turns (VR:402-404).
- At λ 1 the gradient is unbiased whatever v is, as long as v was fixed before the action was drawn. Under λ 1 it is
  right only as far as the estimate is.

### 2.4 The policy's law

An action is drawn factor by factor (unit, kind, target, weapon), each softmax over what is legal; log π is the sum,
at temperature 1 with no offset (`wesnoth_ai/pg_loss.py:62-90`, `:136-180`). Kinds: attack, move, recruit (also an
advancement's choice), end_turn. Heads: a linear layer for the unit, one for the kind, a pointer for the target, a
small network for the weapon.

### 2.5 The value head

- Linear (d, d), GELU, linear (d, 51): a law over 51 atoms on [-1, 1] (`wesnoth_ai/model_output.py:43-45`,
  `wesnoth_ai/model.py:270-315`). Its loss is the cross-entropy against z placed on the atoms
  (`wesnoth_ai/pg_loss.py:91-104`). Its target is the result itself, at any λ.
- It reads the trunk's global row **detached**: nothing of this loss enters the trunk (`value_logits_detached`).
- No loss trains that global row in the last layer in either program (VP:143-148).

### 2.6 The memory

64 rows of width d (`wesnoth_ai/memory.py:5-16`):

    gate = sigmoid(W_z [h; m] + b),   m' = (1 - gate) m + gate tanh(W_c h)

The gate starts at 0.12, so a row keeps 88% at a write (`memory.py:35-37`). The gradient runs uncut from a side's last
decision to its first. With `--played-memories` the pass walks back over the memories the play kept, one forward a
decision, in 0.755 of the time (`training/metrics/played_memories_20261226/README.md:72`).

### 2.7 What is not in it

No importance weights and no correction for old data (every game is used once, by the network that played it), no
entropy bonus, no KL term, no clipping of gradient or ratio, no scaling of the advantages, no dice or map terms, no
weight decay, no belief loss, no average of the weights. The pass refuses itself when its log probabilities miss the
logged ones by more than 1e-4 in half the mean square; it reads 5e-6 to 9e-6 (`tools/pg_game_pass.py:76-83`).

### 2.8 The optimizer

`torch.optim.Adam(..., maximize=True)`: β1 0.9, β2 0.999, ε 1e-8, one rate for every weight, no schedule
(`tools/pg_adam_step.py:120`). Both averages go on from round to round; only the latest `adam.pt` is kept. The small
loop's rate is 1e-5.

### 2.9 The larger network's settings

`training/metrics/large_network_20261204/chain_20261207.py:377-383`: rate **5e-6** (OG, read from two matches),
λ 0.99, 4 sides at a time and at most 2,600 decisions a group, `--played-memories`, copies in queue. It starts from
the 0.998 average that played the last leg's match, with a fresh Adam. A round should take about 90 minutes: 23 of
play, 66 of pass [C from the trial round of 2026-12-25 and the 0.755].

The loop refuses to start with another configuration than its `config.json`
(`scripts/simple_loop_local.py:565-574`), so a changed weight is chosen before round 1 or by a departure that edits it.

### 2.10 What is stored for each decision

`wesnoth_ai/pg_records.py:41-56`, for **both sides of every game**, also in the games against a past self [R,
`past_rows.py`: 128 of 128 games in both runs]:

- the side, the first command it gave, whether it was refused, the action (unit, kind, target, weapon);
- the number of legal actions, their summed mass, log p of the action drawn, the entropy;
- p(end_turn), p(attack), p(recruit), p(attack given the unit), the cumulative mass before and at the drawn action;
- the win estimate v.

**Not stored:** the logits or the law over all actions; the dice, as such. But the record holds the setup, every
command and the seeds, so replaying it on the Rust core gives every position, each side's view and every fight
(`tools/game_record.py`). The memories are kept only for the pass and deleted after the step. `grad.pt` is deleted
too: its norms by group of weights and by group of sides stay in `grad.json`.

---

## 3. The noise and the signal

### 3.1 Norms

| Reading | Value | Source |
|---|---|---|
| Gradient's norm, 256 sides against 32, at the start network | 52.3 against 153.6: falls as noise does | SL:177-178 [M] |
| 5% of the sides hold, of the groups' squared norms | 23% | SL:179-181 [M] |
| λ 1, rounds 454-464: policy part, value head, whole | 57.0, 30.4, 68.2 | LP:181-183 [M] |
| λ 0.99, rounds 465-500: the same | 33.3, 29.5, 45.1 | LP:283-285 [M] |
| Policy part at round 465 over its median at λ 1 | 0.56; pure noise following the weight reads 0.57 | LP:255-256 [M] |
| Weight's mean square, 0.99 over 1 | 0.310 | LP:282 [M] |
| Update's length a round: first, λ 1, just after λ 0.99, rounds 737-752 | 0.036, 0.0090, 0.0058, 0.0094 | SL:896, LP:286 [M]; [R] `series.py` |
| Larger network's trial round: whole, value head, trunk | 76.4, 74.6, 16.3 | `wesnoth_runs/loop_trial_20261225/result.json` [M] |
| Small loop, rounds 1028-1040: whole, value head, trunk | 52.6, 33.9, 38.0 | `training/metrics/loop_trial_20261225/README.md:168-169` [M] |

The larger network's norm is the value head's (95% in squares). It says nothing of the trunk's noise.

**Do groups' norms follow the weights?** Over 1,423 groups at λ 1, the sum of w²(1-p)² explains 84% of the spread of a
group's squared norm, 87% with the value's error beside it; the count of decisions alone 79%. At λ 0.99, 40%, 59% and
54% [R, `group_norms.py`]. That test is weak: these norms hold the value head's part too.

**The true sizes settle it for the small network.** The main session took the gradient of 1,623 single decisions over all
the policy's weights (`grad_parts.py` in LN28: round 1024's network, six game-sides, λ 0.99). From its file
[R, `true_sizes.py`]:

- the true square goes as (1-p)² to the 1.02, correlation 0.986 of the logarithms. So **w²(1-p)² is the right stand-in**, and I
  use it below as "noise";
- a side's decisions act about independently: the sum's square is 1.10 times the sum of the squares (0.90 to 1.28);
- the trunk holds 98% of the policy's square;
- the top 5, 10, 20, 30% of the decisions hold 73, 89, 97, 99% of it;
- 0.6% of the square comes through the memory; the cut gradient has a cosine of 0.996 to 0.998 with the uncut one;
- **the noise of other weights by the true sizes,** over today's, on these six sides: 0.95 own 0.349 +- 0.048 (the stand-in
  says 0.358 on the same decisions), 0.97 both 0.381 +- 0.038 (0.352), 0.95 both **0.252 +- 0.033** (0.238), 0.9 both 0.144
  +- 0.022 (0.142).

An older reading had the memory count for far more: at `own2`, over 64 games, the gradient cut every 16 decisions had a raw
cosine of 0.881 with the uncut one (`wesnoth_runs/window_check64.json`; the two differ by 23% of the square [C]). Six ordinary sides cannot show the rare ones whose memory
runs away (1% of the sides held 65% of a step's KL, ST:459-464). Both can be true.

### 3.2 Do two gradients agree?

| Reading | Trunk | Value head | Source |
|---|---|---|---|
| Mean cosine between two different rounds' gradients, near rounds 960 and 976 | +0.001; +0.000 | +0.055; +0.091 | AF:2092-2101 [M] |
| How straight sixteen rounds go: 1 a line, 0.59 unrelated gradients | 0.58-0.59 | 0.75-0.97 | AF:2031-2060 [M] |
| Cosine between spans of 16 rounds, all pairs (unrelated: 0.0003) | **+0.0125 +- 0.0012** | +0.455 +- 0.033 | AF:2195-2203 [M] |
| ... by quarter of the run | +0.024, +0.007, +0.020, +0.010 | +0.82, +0.78, +0.69, +0.58 | AF:2195-2199 [M] |
| One round's signal over its noise, in squares | 0.0008 | 0.052 | [C] `test_power.py` |
| Games a round at which the two are equal | 160,000 | 2,500 | [C] the same |

- The trunk went 1.27 in 1,024 rounds, where unrelated steps give 0.78 (1.09 with Adam's averaging) and a straight
  line 6.14 (AF:2210-2211) [M].
- The shared part rose 2.9 +- 0.9 times from rounds 256-512 (mostly λ 1) to 512-768 (λ 0.99). The change of weight
  predicts 2.2 [C, mine]. It is the one full-space sign that a lower λ helps, and it is weak.
- Only a direction that stays constant counts here, so 160,000 is an upper bound.

### 3.3 The critical batch at the start of it all

At `own2`, under the older weight, whole network: 44.3 +- 6.4 games; heads alone: 280.9 +- 29.9 (SC:415-416;
TH:370-373) [M]. So 128 games were plenty for the first rounds and are a thousand times too few now. The signal fell;
the noise did not. It was never read again under the loop's weight.

### 3.4 The win estimate

| Reading (small network) | Value | Source |
|---|---|---|
| Share of the result it explains, all decisions | 45.3% (squared error 0.547) | VR:121-122 [M] |
| By tenth of a side, first to last | 2, 5, 13, 26, 40, 53, 65, 77, 85, 89% | VR:122-125 [M] |
| Slope of the result on it, by third | 0.771 +- 0.030, 1.089, 1.043 | VR:101-103 [M] |
| Its error over the run: first 80 rounds, last 80 | 0.533 +- 0.005, 0.532 +- 0.005 | VP:162 [M] |
| It moves by (root mean square): own decision, enemy's turn, last reading to the result | 0.08, 0.24, 0.35 | VR:361-363 [M] |
| Jitter that means nothing, of a decision's change in squares | about 1/5 | VR:129-131 [M] |
| Error with the true state in view, against the own view | 0.4595 against 0.4740 nats | `docs/training_design_20261019/analysis/round5_challenge_lookahead.out:32-33` [M] |

It never got better in 1,040 rounds: it is not short of data. Seeing hidden units helps it by 3%.

### 3.5 Where the weight's noise is

Rounds 1025 to 1040, 977,143 decisions [R, `decomp.py`, `luck_read.py`]:

| | λ 1 | 0.99 | 0.95 | 0.9 |
|---|---|---|---|---|
| Weight's mean square | 0.525 | 0.158 | 0.049 | 0.031 |
| Noise, w²(1-p)² a decision | 0.124 | 0.037 | 0.011 | 0.0068 |
| Of the mean square, from changes at own moves | 65% | 55% | 40% | |
| at own attacks | 13% | 12% | 13% | |
| over the enemy's turn | 7% | 21% | 37% | |
| from the last reading to the result | 13% | 11% | 8% | |

- Moves hold 79% of the noise at 0.99, recruits 11%, attacks 7%, end_turn 2%.
- **It sits in few decisions:** the top 1, 5, 10, 20, 30% hold 24, 60, 80, 95, 99% of it at 0.99; 32, 68, 85, 96, 99% at
  0.95. Sides are far more even: the top 10, 25, 50% hold 24, 46, 71%.
- The action drawn is itself a large part: 1 - Σp² is 0.355 a decision
  (`training/metrics/gap_levers_20261219/a3_theory.md:82-84`) [M].

### 3.6 The dice's share

- **Of the weight:** I replayed 1,632 games and took each fight's result less its exact mean. In material it explains
  11.8 +- 1.5% of the weight's mean square at λ 1, **13.0 +- 0.6% at 0.99**, half from own fights and half from the
  enemy's, 8.8 +- 0.3% at 0.95 and 7.0 +- 0.2% at 0.9 [R, `luck.py`, `luck_read.py`].
- **What that is worth:** 1.07 on the pace at 0.99, 1.05 at 0.95 [C]. A value for each outcome could find more than
  material does. All the changes at own attacks are 12% at 0.99. Those over the enemy's turn are 21% (37% at 0.95), and
  material explains 3% of them; how much of the rest is dice and how much the enemy's choices, nobody has split.
- **Of a match's result** (argmax play): 6% by material and leaders, 15% by all seven columns
  (`training/metrics/match_luck_20261019/readout.json`; ratios 0.940 and 0.848) [M].
- **Of `own2`'s label at temperature 1:** the luck columns take 2.1% alone; with the win estimate 32.3% against its
  26.9% (LB:48-52). What remains "is not in any cheap function of the logged readings" (LB:160) [M].

### 3.7 The signal, read from the logs

**How.** An offset on a kind of action's logits, or a sharpening of the law, is a direction in the policy's space whose
score can be computed from what is logged. The sum of weight times score is an unbiased slope of E[z] along it at λ 1.
I took 30 such directions (end_turn, attack, recruit; sharpening between and within kinds; each by phase of the turn,
by v and by place in the turn) over all 1,040 rounds [R, `slopes.py`, `slopes_read.py`]. S² is the squared slope in
the policy's own metric: the best step along them, of K nats a side, would earn √(2 K S²) of z.

| Rounds | S², λ 1 (e-3) | S², λ 0.95 (e-3) | Slope of a sharper policy, λ 1 | λ 0.95 | Mean match |
|---|---|---|---|---|---|
| 1-80 | 3.01 +- 0.92 | 1.72 +- 0.18 | +0.619 +- 0.087 | +0.453 +- 0.026 | +73 |
| 81-160 | 0.75 +- 0.60 | 1.39 +- 0.17 | +0.388 +- 0.083 | +0.420 +- 0.025 | +110 |
| 161-304 | 1.04 +- 0.43 | 0.79 +- 0.09 | +0.312 +- 0.061 | +0.297 | +132 |
| 305-464 | 0.51 +- 0.33 | 0.59 +- 0.07 | +0.227 +- 0.057 | +0.250 | +155 |
| 465-624 | 1.04 +- 0.39 | 0.66 +- 0.08 | +0.346 +- 0.054 | +0.255 | +167 |
| 625-832 | 0.48 +- 0.25 | 0.38 +- 0.05 | +0.213 +- 0.047 | +0.197 +- 0.014 | +198 |
| 833-1040 | 0.44 +- 0.26 | 0.37 +- 0.05 | **+0.245 +- 0.047** | +0.203 +- 0.014 | +197 |

- The slope is z a unit of log inverse temperature, one side's: +0.2 means that sharpening by a tenth earns 7 Elo.
- **The signal falls by e every 81 Elo of level** (slope -0.0124 +- 0.0011 at λ 0.95; 76 Elo at 0.99) [R,
  `level_model.py`].
- These 30 directions hold a small part of what there is: at `own2` one step of the heads, 0.110 of z at a quarter nat a
  side (SC:502), says S² = 0.024 [C]. They say nothing of which hex or which target.

### 3.8 What each weight keeps, and its noise

The main table of this report. All 1,040 rounds, games against itself [R, `slopes2.py`, `slopes3.py`,
`est_signal.py`]. "Both" is the plain mean of the side's own estimate and minus the other side's latest one.

| Weight | Signal kept, of λ 1's | Noise, of λ 1's | **Pace, today = 1** | Wrong part over signal, in squares |
|---|---|---|---|---|
| λ 1, own | 1 | 1 | 0.60 +- 0.04 | 0 |
| **0.99, own (today)** | 0.91 +- 0.05 | 0.297 | **1** | 4 +- 3% |
| 0.97, own | 0.82 +- 0.07 | 0.128 | 1.37 +- 0.04 | 16 +- 6% |
| 0.95, own | 0.78 +- 0.08 | 0.088 | 1.57 +- 0.07 | 28 +- 8% |
| 0.9, own | 0.74 +- 0.08 | 0.055 | 1.87 +- 0.13 | 57 +- 11% |
| 0.99, both | 0.90 +- 0.06 | 0.263 | 1.05 +- 0.01 | 4 +- 3% |
| **0.97, both** | 0.81 +- 0.07 | 0.098 | **1.55 +- 0.05** | 15 +- 7% |
| **0.95, both** | 0.76 +- 0.07 | 0.061 | **1.83 +- 0.09** | 25 +- 9% |
| 0.93, both | 0.72 +- 0.07 | 0.045 | 2.04 +- 0.12 | 34 +- 10% |
| 0.9, both | 0.69 +- 0.07 | 0.032 | 2.28 +- 0.15 | 45 +- 11% |

- In the second half alone (rounds 465 to 1040): 1.63 +- 0.08 and 1.96 +- 0.13 for 0.97 and 0.95 with both.
- Along the sharpening directions alone: 1.43 +- 0.04 and 1.65 +- 0.06. ED (section 5.2) read 1.65 for the same weight
  along one such direction, on other rounds and with its own script.
- Fading by the turn instead of the decision: 1.11 +- 0.05 at best with the own estimate, against 1.57 at 0.95 a decision.
  Smoothing the estimates inside a turn: no gain (1.76 against 1.83).
- **How much of a change of the estimate is real,** by whether it holds until the end: attacks 0.81 +- 0.03, moves 0.64 +-
  0.02, recruits 0.60 +- 0.04, ends of turn 0.64 +- 0.01 (LN28, `td_truth.py`) [M]. A weight at λ near 0 would keep about
  that much; the table's 0.69 to 0.74 at 0.9 fits.
- **Both sides' estimates are a valid baseline:** the other side's latest one was fixed before the action. The mean
  has no number to fit. Its squared error is 0.511 against 0.524 for the small network, 0.565 against 0.585 for
  the larger [R, `est_noise_large.py`].

**The push by kind of action.** The old reason against a lower λ: the estimate rises over a side's own turn and the
enemy's takes it back, by up to 0.04; 28% of that gets into the weight at 0.95, 6% at 0.99 (LP:71-74) [M]. Over what λ 1
gives, each decision less its turn's mean [R, `kind_bias.py`]:

| | Attack | Move | Recruit | End of turn |
|---|---|---|---|---|
| Small, rounds 1025-1040, 0.95, own | +0.0001 | +0.0001 | +0.0000 | -0.0011 +- 0.0004 |
| the same, both | -0.0001 | -0.0001 | +0.0010 +- 0.0001 | -0.0001 +- 0.0005 |
| Larger, trial round, 0.95, own | -0.0015 +- 0.0003 | -0.0006 | +0.0018 +- 0.0007 | +0.0078 +- 0.0019 |
| the same, both | -0.0014 +- 0.0003 | -0.0002 | +0.0022 +- 0.0005 | +0.0032 +- 0.0019 |

- In squares these are at most a few hundredths of the signal at 0.95. At 0.9 and below they grow fast.
- **Attacks are where it would mislead first.** In rounds 1 to 464 the wrong part on attacks at 0.95 with the own
  estimate reads -0.011 (2.5 errors) [R, `lam_bias.py`]; ED found the wrong sign there over rounds 1 to 80, and the mean
  of both halving it.

### 3.9 The larger network's own games

One round of them exists (trial, 204 sides against itself) [R, `large_vs_small.py`, `large_options.py`]:

| | Larger | Small |
|---|---|---|
| Win estimate's squared error | 0.595 +- 0.023 | 0.525 +- 0.007 |
| Its change a decision, mean square | 0.0330 | 0.0107 |
| Decisions that move it by more than 0.3 | 10.4% | 2.2% |
| Consecutive changes' correlation (0 when exact) | -0.271 | -0.130 |
| Mean log p of the action drawn | -1.18 | -0.73 |

| Noise over its own today's | 0.98 | 0.97 | 0.95 | 0.9 |
|---|---|---|---|---|
| own estimate | 0.595 | 0.457 | 0.349 +- 0.011 | 0.266 |
| both | 0.430 | 0.294 | **0.191 +- 0.005** | 0.118 |

(0.99 with both: 0.838 +- 0.010.)

- Its estimate jumps and falls back, so a lower λ and the second estimate take off more than for the small network.
- **How much signal it keeps cannot be read on 204 sides.** If it keeps the small one's share, its pace rises 1.91
  times at 0.95 with both and 1.65 at 0.97 [C]. ED's `pace_lambda.py`, on 16 games of step 4,000 with the small
  network's estimate taken for the truth, gives 0.641 to 0.902: 1.41 times. So 1.4 to 1.9.

### 3.10 What a step's noise costs

- **The larger network.** One self-play step taken ten times over moves its choices 0.0965 nats a decision. Twelve
  times over, one way and the other: +111.4 +- 18.3 and +36.6 +- 17.5 Elo, against +113.1 +- 12.9 unmoved. The push
  costs **40 +- 16 Elo** (OG:187-207) [M].
- By the record's arithmetic a round's luck then costs 0.42 Elo at 1e-5 and 0.10 at 5e-6, and what is left of its
  lesson is 0.05 and 0.13 (OG:89-97, 210-213) [C].
- **The price of a nat:** averaging the teaching's weights took 0.118 nats away and gained 54.6 +- 17.8 Elo: 464 Elo a
  nat (OG:63-65) [M, one case].
- **The small loop:** 6e-4 nats a round, so 0.28 Elo (OG:101-103) [C].
- **It adds up.** Round 1040's network plays 0.005 nats from the one 16 rounds before, 0.046 at 80, 0.084 at 240, 0.155 at
  304, 0.185 at 432 (OG:156-162) [M]. A loop that pulled itself back would level off.

---

## 4. The course of the small loop

### 4.1 Every match (`wesnoth_runs/simple_loop/matches.json`) [M]

| Rounds | Elo |
|---|---|
| 0, 6, 16 | +39.2, +49.8, +48.0 |
| 32 to 128, every 16 | +84.0, 78.5, 89.5, 87.7, 97.0, 93.3, 107.4 |
| 144 to 256 | +134.8, 119.9, 124.8, 104.5, 92.3, 123.8, 153.2, 146.0 |
| 272 to 384 | +150.1, 150.1, 142.9, 159.6, 167.1, 143.9, 144.9, 159.6 |
| 400 to 464 (the last at λ 1) | +157.4, 161.7, 151.1, 152.2, 148.0 |
| 480 to 608 | +139.8, 178.1, 164.9, 175.8, 179.2, 157.4, 179.2, 173.6, 161.7 |
| 624 to 736 (rules mended at 609) | +161.7, 212.0, 207.1, 199.9, 220.8, 218.3, 209.6, 171.4 |
| 752 to 880 | +183.7, 195.2, 205.9, 178.1, 191.7, 183.7, 192.9, 190.6, 199.9 |
| 896 to 1024 | +195.2, 186.0, 208.4, 204.7, 181.4, 198.7, 197.6, 188.3, 203.5 |
| 1040 (more input rows since 1028) | +209.6 |

### 4.2 By stretch

| Rounds | Elo a round | Source |
|---|---|---|
| 0-160 | +0.495 +- 0.070 | `training/metrics/self_play_timing_20261222/sp_rate.txt` [M] |
| 0-416 | +0.267 +- 0.019 | the same |
| 128-416 | +0.184 +- 0.035 | the same |
| 416-608 | +0.112 +- 0.063 | the same |
| 240-464, λ 1 | +0.017 +- 0.050, level **+152.4 +- 3.5**, scatter 3.9 on 14 | [R] `two_levels.py` |
| 480-608, λ 0.99, short steps | +0.094 +- 0.110, mean +167.4 +- 4.6 | the same |
| 624-1024, λ 0.99 | **-0.004 +- 0.023**, level **+195.1 +- 2.8**, scatter 24.5 on 25 | the same; the record's plain mean is +195.6 (SL:402) |

- **It levelled off twice.** 224 rounds flat at +152 before λ changed, 400 rounds flat at +195 after. The first
  stretch's start is mine to choose: from 224 to 272 on, the level reads +150 to +153.
- **At the reference's own decode it gained as much:** start +114.7 +- 6.5, round 208 +152.2 +- 13.5, round 1040
  **+231.1 +- 15.1** (PM:16, 77, 183). So it is not only sharpening. Sampling cost the start 75.5 +- 14.0 Elo and costs
  round 1040 21.5 +- 21.0.
- **Head to head,** round 1024 beats round 736 by +30.4 +- 12.3, though the line against `own2` is flat between them
  (-1 +- 7 over those 288 rounds). Two errors apart: a gain that `own2` does not show, or chance.
- A round took 191 s of play and 916 s of pass. In all 61 million decisions, about 133,000 games [M, `progress.jsonl`].

---

## 5. Why it stopped at about +195

### 5.1 What is measured

1. **The objective still had a slope there.** Unbiased, rounds 833-1040: +0.245 +- 0.047 of z a unit of sharpening
   (5 errors); +0.203 +- 0.014 at λ 0.95 [R]. ED reads the same on other windows (+0.34 +- 0.08, rounds 948-1027). So the
   level is not a resting point of what the loop climbs.
2. **The loop no longer went up that slope.** Mean log p of the action drawn: -1.17 (rounds 1-16), -0.86 (353-464),
   **-0.67 (737-752)**, then -0.76 to -0.73 (849-1040). Its drift per 100 rounds: +0.098 +- 0.008 (1-256), +0.031 +- 0.004
   (257-512), +0.075 +- 0.006 (513-736), **-0.017 +- 0.006 (737-1040)** [R, `series.py`]; the record saw the same
   (AF:2128-2160).
3. **The trunk still shared one small direction in the last quarter:** +0.010 +- 0.003 (AF:2195, 2262-2265) [M].
4. **The steps had grown back.** λ 0.99 cut the gradient by a third, and Adam's step with it at first: 0.0090 to 0.0058.
   As Adam's average forgot the larger gradients (half-life 693 rounds), the step returned to 0.0094 at rounds
   737-752, and that is where the policy stopped sharpening [R, `series.py`].
5. **The signal fell with the level,** by e every 81 Elo, while the noise of a step stays what the rate makes it.

### 5.2 The balance, as a model [G]

A round's net gain at level L and rate x (in units of 1e-5): `g(L) p x - K x²`, with g falling by e every 81 Elo, p the
pace and K the noise's cost. For the small loop K is 0.28, and between +140 and +190 it netted about 0.13 a round (OG:89-92).
Then lesson and luck cancel at **+196 (+184 to +216, 10 to 90% of the draws)** [C, `balance_model.py`].

- A loose check: K and the price of a nat are each known to a third, and the 81 Elo was read on windows that include
  the level stretch.
- **A sharper one: the two levels.** By this balance the level moves by 81 ln(pace / step's length). From λ 1 to 0.99
  (pace 0.60 to 1) that is +42 +- 7 at one step's length, +60 +- 8 with the lengths as they were (0.0101, 0.0080). The
  matches read +42.7 +- 4.5. The rules changed between the two, worth +22.0 +- 19.5 at round 609 (AF:300), which
  leaves +20.7 +- 20.0 [R, `two_levels.py`]. So it agrees with the plain difference, and stands up to two errors
  above the corrected one.
- By the same rule, at the same steps: 0.97 with both +36 +- 4, 0.95 with both +49 +- 6, half the rate +56 +- 5.
- **A direct test in the logs is only suggestive:** drift = a × slope × step - h × step² over the spans gives
  a 16.2 +- 6 and h 3.7 +- 2.6 [R, `balance.py`]. The noise's pull has the right sign at 1.4 to 1.7 errors.

### 5.3 What the model says for the larger network [G]

From +140, 14 rounds a day, medians. "Estimate" is its win estimate's share of the small one's pace (VP: 0.73-0.77).

| Estimate | Weight | Rate | Net Elo, first round | Day 30 | Days to +190 | Where it would stop |
|---|---|---|---|---|---|---|
| 1 | today | 5e-6 | +0.18 | +183 | 40 | +220 |
| 1 | 0.97, both | 5e-6 | +0.33 | +208 | 18 | +256 |
| 1 | 0.95, both | 5e-6 | +0.41 | +218 | 14 | +269 |
| **0.73** | **today** | **5e-6** | **+0.10** | **+167** | **more than 60** | +194 |
| 0.73 | 0.97, both | 5e-6 | +0.21 | +189 | 31 | +230 |
| **0.73** | **0.95, both** | **5e-6** | **+0.27** | **+199** | **22** | +244 |
| 0.73 | today | 1e-5 | -0.01 | +139 | never | +138 |
| 0.73 | 0.95, both | 1e-5 | +0.33 | +182 | never | +187 |

- The rate read on 2026-12-26 (5e-6) stays about right with a better weight. At 1e-5 the first rounds would bring a
  little more (0.33 against 0.27), but by day 15 the lower rate is ahead (+179 against +174), and it goes higher.
- Halving the rate raises that level by about 56 Elo and slows the way there. So the rate should fall as the gains
  shrink, which the registered rule does (halve when the matches stop rising, OG:105-121).
- **What the model leaves out:** anything the 30 directions do not see, a wrong push that adds up, and self-play's own
  changes of opponent.

### 5.4 Other explanations, and what stands against them

| Explanation | Evidence |
|---|---|
| Nothing left to learn | Against: the slope (5.1, 1), the shared direction (5.1, 3), round 1024 over round 736 |
| It was only sharpening | Against: +116.4 +- 16.4 at the reference's decode (PM:187). Sharpening is worth 58 +- 2 to 73 +- 6 of the 157 sampled Elo at first order [R, `sharpening.py`] |
| The win estimate got worse, or stopped learning | It never moved: 0.533 to 0.532. It bounds the pace; it does not explain a stop |
| Memory trouble | The estimate's low reading at a turn's start comes from it, but was largest near round 700 and shrank since (ST:694, AF:1328) |
| It goes in circles | Not excluded. It beats its recent selves by less: 51.1 +- 1.0% over rounds 753-1024 against 53.0 +- 1.2% over 1-544 (AF:1978, 1525) [M] |
| The network is too small | Not tested. The larger one is that test |

---

## 6. What was tried

| Change | Result | Source |
|---|---|---|
| λ 1 to 0.99, round 465 | +167.6 +- 6.1 against +152.5 +- 3.5: +15.1 +- 7.1, not attributable. In force | LP:387 |
| λ 0.98, 0.95 | Tabled for noise and correlation only; refused by argument. **Never run** | VR:392-400, LP:71-74 |
| The other side's estimate in the weight | 1.59% less noise at λ 1, under a 5% bar. Never read under λ 1 until today | LB:119 |
| New unit inputs, round 545 | +168.0 +- 6.9 against +167.6 +- 6.1: no change | `docs/input_facts_prereg_20261125.md:297` |
| Four rule fixes, round 609 | +22.0 +- 19.5 at the switch | AF:300 |
| More input rows, round 1028 | no change: +204.8 against +195.6 | SL:504 |
| Fitted corrections (scale of v, dice columns, map) | 32% off the label's noise. Removed on the user's rulings of 2026-11-12 and 17: nothing chosen by hand | LB:52, TH:216-248 |
| Steps sized on their KL | Blocked the trunk: a few sides' memories diverge and hold the KL (1% hold 65%). Removed | TS, ST:459-470 |
| Heads alone, 5,000 games a round | +31.8 (round 3) to +96.5 (round 15) at the reference's decode; the signal's norm fell from 3.97 to 1.3 | `docs/archive/autonomy_20261029.md:57`, `training/metrics/denoise_20261105.json` |
| **Two step sizes: heads as they were, the rest 8 times** | **+88.2 +- 6.3**, against +52.5 (all 8 times) and +34.6 (heads alone), one step from `own2`. Set aside for one rate | TS:183-187 |
| Averaging the step over rounds | +0.019 +- 0.009 of z | `docs/archive/autonomy_20261029.md:1354` |
| SGD, reduced AdamW, Muon at the same KL | 0.0128, 0.0124, 0.0147 (+- 0.0036): alike | `docs/final_match_local_prereg_20261031.md:60` |
| Critics that see the true state | Kill: selection gain +0.031 +- 0.019 | `training/metrics/critic_step1_20261009/readout.md:1-13` |
| Near ties settled by a coin | +0.0003 +- 0.0007 of z | `docs/near_tie_coins_prereg_20261020.md:231-235` |
| Search as a teacher | Lost, or no gain; out by the user's ruling of 2026-10-06 | CLAUDE.md; ED 1.3 |
| Larger network: the rate | 5e-6, from two matches | OG:187-213 |

---

## 7. What limits a round, and a test of each on stored games

None of these plays a game or moves the loop. Card times are estimates [G] unless marked. An hour of card is 38 steps of
the teaching or two thirds of a self-play round. The small network's rounds 1025 to 1040 (3,680 sides) are the
best ground: all their games are on disk, and the policy hardly moves across them (0.005 nats).

| # | Cause | What says so | The test | Decides |
|---|---|---|---|---|
| 1 | **The weight's noise:** 0.99 lets in five turns of later play | 3.5, 3.8 | The small network's pass over the 16 rounds with several weights. Cosine of λ 1's gradient on one half with each weight's on the other. Expected in the trunk: 0.0023 (λ 1), 0.0038 (today), 0.0058 (0.97, both), 0.0069 (0.95, both), scatter 0.0003 [C, `test_power.py`]. 4.1 h a weight [C from 916 s a round], less when one forward serves several; 8 rounds do with half the margin | λ and both, over all weights |
| 1b | the same, cheap | | One forward over the same games, keeping what the heads read; then any weight's gradient on the heads by CPU. About an hour | the same for the heads |
| 1c | the same, on the larger network | | Nothing but its own logs, after about 100 rounds: `slopes3.py` and `est_signal.py` on them. No card | whether its λ should move |
| 2 | **The steps' own noise** adds up | 3.10, 5 | The mean of the small loop's networks of rounds 736 to 1024, in a match. The main session has made it and registered two matches (`training/metrics/small_average_20261228/README.md`). +11 to +25 expected (OG:164-166); 1,600 games read it to 9. This one plays | whether luck is what is lost |
| 3 | **What a step gains and loses, apart** | not known | Sum of w (log π' - log π) on sides the step did not train on: forwards only. One round's step of the small network: +- 1.2 Elo on 230 sides. A stretch of 16 rounds: +- 3.7 on 3,680, where a match gives +- 13 [C]. The larger network's step: +- 3.2 on 230, +- 1.4 with the better weight | g and K of 5.2, directly |
| 4 | **The larger network's win estimate** | 3.9; VP | Its stored first round, estimate against result, as in 3.9. No card | how much both sides' mean mends |
| 5 | **Too much pass for the lesson** | 3.5 | Answered today for the small network on six sides (3.1): 0.6% through the memory, the stand-in right. Left: the same over some hundred sides, to catch the rare ones, and once on the larger network. Minutes to an hour | whether sampling decisions works |
| 6 | **The signal is small where the policy is already good** | 3.7 | Replay four rounds through the network and log the whole law: slopes for readable choices (village moves, leader moves, focus). About half an hour | where the lesson is |
| 7 | **The dice** | 3.6 | Done by material: 13%. Finer: the network's own estimate after each outcome of the stored fights, forwards only | whether it is worth more |

---

## 8. The levers, best first

1. **λ 0.95 with the mean of both sides' estimates, from the loop's first round.**
   - Gain: pace 1.83 +- 0.09 [R, small network, 30 directions]; 1.4 to 1.9 on the larger [C]. By 5.3's model, 22 days to +190
     where today's setting takes more than 60 [G].
   - Work: `_weights` (`tools/pg_game_pass.py:341-344`) needs the other side's rows, which the same record holds in play
     order. For each own decision: the other side's last v before it, sign turned; none yet, the own one alone. The
     choice must enter the pass's saved identity (`:567`) and the loop's config. Tests, and a numbered departure.
   - Card time: none.
   - The careful form is 0.97 (1.55, and 15% wrong instead of 25%). 0.9 is not worth its bias.
   - Watch: the attacks' share, and test 1c every week.
2. **A pass over part of the decisions,** each taken with a known probability and divided by it.
   - Gain: 1.64 times an hour for the larger network at λ 0.95 (37% trained, noise up 1.15); 1.94 for the small one [C,
     `thin.py`]. PT reads 1.66 at λ 0.99 with its own script. By whole turns 1.13, by whole sides 1.01. On a faster pass less:
     1.42 at 35 minutes (PT).
   - LN28 reads the same on its own: 35% of the larger network's decisions at 1.21 times the noise, about 1.6 times an hour.
   - Risk: the memory's gradient runs through every decision and must be cut, or cut at random places. It is 0.6% of the
     square on six sides (3.1). Older readings of a cut every 16 decisions: a cosine of 0.62 on 8 games in the optimizer's
     metric (TA:61), 0.88 raw on 64. What the cut does to learning to use the memory, no norm tells.
   - First: test 5.
3. **An average of the weights as the network that is judged and handed on.** The one that learns stays as it is.
   - Gain: 11 to 25 Elo by arithmetic on the small loop [G]; the teaching's gained 54.6 +- 17.8 [M].
   - Work: `tools/pg_ema.py` exists. Test 2 is ready.
4. **A better win estimate for the larger network.** From 0.73-0.77 towards 1, so up to 1.3 on the pace.
   - `--value-odds` in the teaching: +0.04, 0 to +0.08 (VP:473). It needs a stop by about step 14,100
     (`docs/large_network_prereg_20261204.md:4637-4643`). Lever 1 brings more for no stop.
   - In self-play: some loss that trains the row it reads, or a separate critic with both views. Neither tried.
5. **Steps that fit each part's signal.** One step with two sizes gained 88.2 against 52.5 [M]. The user chose one rate for
   simplicity (2026-11-12, TH:210). A general form (curvature or noise per direction) would need its own test. Test 1's
   gradients give signal and noise by part of the network.
6. **The rate over time.** Halve it when the matches flatten, as registered. When the weight changes in mid-run, Adam's
   second average keeps the old size for hundreds of rounds, and the steps are short. Scale it by the noise's measured
   ratio: a fresh one gives long first steps instead (0.036 against 0.009).
7. **Free instruments:** S², the sharpening slope, mean log p, the step's length and test 3, every round, from logs.
8. **The dice removed exactly:** 1.05 to 1.07 on the pace as far as material shows. Weak, though not closed (3.6).
9. **Another number of games a round:** no gain by itself. With the rate set anew, the gain an hour is the same while noise
   rules [C]; only fixed costs change.

---

## 9. Ruled out

By measurement:
- Fading λ by the turn, and smoothing inside a turn (3.8).
- Weighing decisions by their state (2026-12-29, `../lesson_by_state_20261229`): signal over noise is the same in every phase of a
  game, so the best such weights are worth 0 to 4% more games.
- Splitting a move's lesson by how far from its own hexes the later changes of the estimates happen (2026-12-29; 28,160 stored games, along
  a sharper law, 48.9 ± 3.5 Elo a unit in all). The side's own later changes from five hexes on hold -15.8 ± 1.7 of it: a good move made
  now is not left to be made later, so they belong to the lesson. The enemy's from five hexes on hold nothing (+1.4 ± 1.8) and a tenth of the
  noise; a rule by distance beside the network is not worth that. Dropped.
- Choosing whole game-sides to train: 1.01 to 1.02 (`thin.py`); the top 10% hold only 24% of the noise.
- Critics with the true state for ranking actions; near-tie coins; SGD or Muon over Adam (section 6).
- A higher rate for the larger network at today's weight (OG:210-213).

By the user's word, unless they say otherwise:
- shaped rewards, material scores, hand-chosen luck columns, a fitted scale on v (Principle 3; 2026-11-12, 11-17);
- an entropy bonus, as a hand-set term (Principle 3; TH:533-538);
- dropping the memory (2026-10-05); search distillation (2026-10-06);
- more rounds of the small loop: stopped at round 1040, theirs to start again.

One rate for the whole network (2026-11-12) and the value head's own rate (2026-11-21, 23) were refused for
simplicity. The words of December 28 free complexity; I read them as open, the session decides.

---

## 10. Not found

- The signal of any λ over all the weights. Only 3.2's weak sign.
- What one decision's gradient weighs on the larger network; on the small one it is known since today (3.1).
- Any run at λ under 0.99, or at another number of games a round.
- Whether the uncut memory gradient helps play, and what cutting it costs over many sides.
- The small loop's lesson and luck measured apart. Both come from a price read once.
- Why the larger network's estimate is worse. VP calls its cause probable, not shown.
- How much signal the larger network keeps under a lower λ.
- The law over all actions at stored decisions: so nothing on which hex or target the push favours.
- What rarely drawn actions cost: `tail_cost.py` is confounded by the position; no claim.

---

## 11. Scripts and data

In `C:/Users/momom2/AppData/Local/Temp/claude/s/177482326072/scratchpad/away/understand/`, one idle thread each:

| File | What |
|---|---|
| `scripts/extract.py`, `extract_large.py` | stored logs to `data/r_*.npz` (all 1,040 rounds) and `data/large/` |
| `decomp.py`, `large_vs_small.py`, `est_noise_large.py`, `large_options.py` | the noise, by weight and by kind |
| `luck.py`, `luck_read.py` | the dice |
| `slopes.py`, `slopes_read.py`, `slopes2.py`, `slopes3.py`, `est_signal.py`, `lam_bias.py`, `kind_bias.py` | the signal, its loss and its bias |
| `series.py`, `balance.py`, `sharpening.py`, `level_model.py`, `balance_model.py`, `two_levels.py`, `check_course.py` | the course and the balance |
| `true_sizes.py`, `group_norms.py`, `thin.py`, `test_power.py`, `past_rows.py`, `pass_cost.py`, `pass_cost_small.py` | checks and arithmetic |

- Errors are from resampling spans of rounds or games. None of these readings was registered beforehand.
- **Where I broke the rules of the task, all on the processor and all stopped by me:** one script ran for about seven
  minutes instead of two; a stray `python -` hung twice for some minutes; one file search over the stored rounds ran for two
  minutes at normal priority. Nothing touched the run, its folders or the card.
- The pass's price, read on the way: small network 0.199 s a time step and 0.0063 s a decision, so 62% of its time goes
  with the number of time steps, not of decisions [R, `pass_cost_small.py`, 148 groups]. More sides at a time would
  speed it up. The larger network's groups are nearly all full, so its two costs cannot be told apart (11.1 decisions/s).
