# a3: the target and the optimizer of the larger network's teaching (2026-12-19)

This covers the theory and the evidence on two parts of the teaching: what it learns from (one sampled action per decision) and how it steps (Adam, lr 1e-4, one step per group). It also covers why the student's law is twice as spread as its teachers'. It is information for the gap audit and changes nothing in the run.

It was written during the run session's quiet window (steps 4,901 to 5,100). Nothing here used torch, the card, pytest or a repository import. Every reading is plain python, with numpy, over copies in this folder. Each run's start time and duration are in `jobs.log` (the `a3_` lines): each reading took 0.1 to 0.5 s, and a few small edits of this folder's own files by `python -` about 60 ms each.

Sources read: `docs/status.md`; CLAUDE.md's Principles and "Rulings in force"; `docs/large_network_prereg_20261204.md` (the teaching's registration at lines 152-325, departures 12-15, the entries of 11:10 and 20:50); `training/metrics/players_kl_20261219/README.md`; `training/metrics/forecast_20261219/README.md`; `training/metrics/ema_reading_20261219/README.md` and `d15_draft.md`; and the docstring of `tools/pg_teach.py`.

## Summary

1. **Per decision, the sampled action is most of the gradient's randomness.**
   - In the logits of one softmax over the legal set, the hard target's gradient is q − e_a and the soft target's is q − p. Their means are the same. The hard one has an extra second moment of 1 − Σp².
   - For the players this is **0.355 a decision** on the probe and 0.357 on 23,235 decisions of taught games.
   - The soft gradient's own second moment |q − p|² lies between 0.11 and 0.59 (0.15 by a plug-in estimate).
   - So the sampled action makes up **37 to 76%** (about 70% by the plug-in) of one decision's gradient second moment.
   - Near the teacher, the soft part shrinks with the gap. The hard part's extra noise does not: at q = p it equals the decision's Fisher information.
2. **Per step it is a small part, because a step's noise comes from its 4 game-sides, not its ~1,000 decisions.**
   - In `log.jsonl`, |g|² ≈ a + b/sides + c/decisions gives a = −7.9 ± 5.9 (the true gradient's part, not resolved from 0), b = 211 ± 27 and c = −259 ± 1,089.
   - Within the 4-side groups, |g|² is flat across a 3.4-fold range of decisions.
   - A log-scale fit puts the part that falls with decisions at 9 ± 3% of a step's |g|² from step 2,001, and 1 ± 6% from step 4,001. All label noise sits in that part.
   - [Corrected after verification, 2026-12-19] Longer groups are harder (log decisions and log `policy_ce` correlate 0.40 within the 4-side groups). With the group's `policy_ce` held fixed, the part that falls with decisions reads 20 to 28% (`v2_pairs.txt`). The control may also remove label noise, since the CE comes from the same sampled actions, so the share is between about 10 and 28% and not settled.
   - So soft targets would remove **at most about a tenth, and at most about a quarter, of a step's gradient noise today**, by the two fits. Their larger promise is the information each decision would carry. It is not established for a teaching like this one (section 1.5).
3. **Soft targets from the nearest stored network.**
   - **Bias:** 0.0005 to 0.0013 nats a decision on average, and at most 0.0014 to 0.0025 at 8 rounds away. That is under 3% of what the teachers themselves read (0.090).
   - **Card cost:** about 2.4 to 8% of a step's pass, plus code. The full-law KL already exists (`wesnoth_ai/pg_loss.py:297-312`).
   - **CPU alternative:** a producer on the CPU would need 4 threads at the teaching's own pace for about 22 days.
   - **It needs the user's word:**
     - `CLAUDE.md:145` says no teacher is distilled before it wins a PURE match, and only s1040 has one among the stored networks.
     - The user's "Taught on current games" was registered as "the action played" (`prereg:75-81`).
     - `prereg:3224-3226` makes changes to what is trained the user's.
   - **Out by ruling** [corrected after verification, 2026-12-19]: the user declined teaching from the small network's move probabilities on 2026-12-09 ("No, let's keep things uncomplicated for now"), and it "is not proposed again unless they raise it" (`prereg:3976-3980`; the design at `:3982-3986` is the s1040 variant of section 1.6). Sections 1.3 to 1.7 stay as a record of the arithmetic.
4. **The records already allow an unbiased partial fix, at no cost.** They log the exact split of the players' law into end / recruits / units, and the attack share of the sampled unit. Using those parts' exact laws would remove 11% of the players' entropy, about 1% of a step's noise. **Rejected on the arithmetic.**
5. **The step is deep in the noise-dominated regime.**
   - No true gradient is resolved within a step.
   - Adam's per-weight update has an RMS of 0.18 × lr, below the 0.23 × lr of pure noise.
   - The gradient noise scale was put at at least ~50 game-sides, against 4 in a step. [Corrected after verification, 2026-12-19: that bound is not robust. Its intercept's block-bootstrap standard error is 10.6, not 5.9, and without the 17 one-side groups the intercept is +13.5 and the bound goes away (`v1_curves.txt` [D]; A1 §2a). The noise domination rests on Adam's ratio and the probe's swings.]
   - **Several groups per step:**
     - Adam's scaling rule (Malladi et al. 2022), an SDE approximation that holds below the critical batch, says batch and lr trade along about η/√B. So k groups per step act like lr/√k per decision.
     - They gain at most 1.6% per second.
     - They are a lever on noise, not on speed.
   - **Wider groups:** they were 16% faster per decision on step 1's code (`prereg:175-176`). But they would push the pass into recomputing its layers, which costs 20 to 23% a step.
6. **The constant-lr floor.**
   - By my sketch (section 2.3, not a cited result) it scales as η/√B for Adam (SGD: η/B). Averaging removes its variance part. For SGD on strongly convex losses that are not quadratic, a bias of order η remains; a decay removes it, and so does Richardson-Romberg extrapolation of averages at two step sizes (Dieuleveut, Durmus and Bach 2020).
   - Here, the probe's tie to update size (3.0 nats per unit of u, the 20-step mean of `update_norm`²) shows 0.027 nats of the KL rising and falling with the update sizes over their observed range. [Corrected after verification, 2026-12-19:] What an average would gain is 0 if the swings cost nothing, and at least about 0.02 under departure 15's second-order reading (`d15_draft.md:172`). A line through zero update would put the whole at 0.16, which nothing supports or excludes; it is one extrapolation, not a bound.
   - Departure 15's EMA reading measures what averaging removes. No lr or batch change should come before its 16th counted row (step 8,200): one factor at a time.
7. **The student's spread is calibrated hedging, not a temperature error.**
   - Its entropy is 1.545, against 0.724 for the players and 0.747 for s1040.
   - Its cross-entropy against the players' actions sits at its own entropy: CE − H(q) = +0.026 ± 0.033 (clustered by game-side). This is the derivative of the CE in a common inverse temperature, so no single temperature would lower its CE.
   - By state it is too flat where the players are sure (−0.22, −0.31) and too sharp where they are unsure (+0.43).
   - Its KL grows with the legal count, from 0.03 to 0.94. [Corrected after verification, 2026-12-19: that is mostly the mix of action kinds. Within moves the correlation of legal count and gap is 0.03, and s1040's own KL also rises with the legal count, 0.009 to 0.139 (`v2_pairs.txt`).]
   - That is an underfit model that cannot yet tell states apart.
   - **Other causes:**
     - the players' disagreement: bounded at about 0.1 nats (players_kl);
     - the value head: excluded by construction, since its input is detached;
     - lr noise: bounded as in item 6.
   - Three cheap CPU readings, for after the window, would separate them further (section 3.4).

## 1. The target: one sampled action per decision, not the player's law

### 1.1 What the teaching learns from

- **The loss.** The loss is −Σ_t log π(a_t | h_t) over the actions the players took (plus the value head's term), with weight 1 (`tools/pg_teach.py:1-21`). The players sampled at temperature 1 from the laws they logged. So the expected loss is the cross-entropy against those laws, and its minimizer is the players' law itself. Hard and soft targets have the same expected gradient. They differ only in variance.
- **What a decision's record holds.** It holds more than the sampled action's logp: the law's entropy H, its mass on end_turn, attacks and recruits, and the attack share of the sampled actor (`wesnoth_ai/pg_records.py:41-56`; computed in `tools/decision_log.py:54-75`). It does not hold the law over the legal set.
- **Which networks are stored.** The players are each round's network, and only every 16th is stored. `round_0816` holds a `pi.pt`; `round_0799`, `0801`, `0802` and `0808` hold none (listed 22:10). A game of round r is played by round r − 1's network (`game_s0800_*` lies in `round_0801`). So a player is at most 8 rounds from a stored network.

### 1.2 The arithmetic of one decision

- **The model.** Take one flat softmax over the legal set, with logits z, the player's law p and the student's q.
  - Hard target: ∇_z(−log q(a)) = q − e_a, with a drawn from p.
  - Soft target: ∇_z CE(p, q) = q − p.
- **The noise.** E_a ‖q − e_a‖² = ‖q − p‖² + (1 − Σ_b p(b)²). The extra term is the label noise. In parameter space it is Jᵀ(diag p − ppᵀ)J, with J = ∂z/∂θ.
- **At q = p.** That covariance is the decision's Fisher information F, which is also the Hessian of the expected loss there. So at the teacher, the hard target still pushes each step with covariance F a decision. The soft target's push goes to zero on every decision the network can fit.
- **The textbook consequence.** For a realizable model fitted by maximum likelihood on N hard labels, the expected excess KL is about d/(2N) (the asymptotic statistics of the MLE, Σ = H = F). With exact soft labels, that label term is zero.
- **The factored law.** The real law is factored (actor, type, target, weapon; `wesnoth_ai/pg_loss.py:297-312`). The flat softmax is a proxy for the noise's size. Its total, 1 − Σp² over the joint, is exact. How it spreads over the factors is not computed here.

### 1.3 The numbers here

From `a3_k1.txt` (the probe's 4,956 decisions, with logged logp and the exact per-decision laws' entropies and KLs from `players_kl_20261219/k1_rows`) and `a3_records.txt` (44 self-play records from rounds 610 to 1010, 23,235 decisions):

- **The players.**
  - Mean H is 0.724, and mean −logp is 0.742 ± 0.015.
  - Σp² is estimated without bias by the mean of p(a) = exp(logp), since E_{a~p} p(a) = Σp². It reads 0.645 ± 0.005, so the **label noise is 1 − Σp² = 0.355 a decision**. The records give 0.643 and 0.357. Rényi's bound, 1 − e^{−H}, gives 0.437.
  - Moves hold 76% of the label noise and 75% of the entropy. Attacks hold 10%, recruits 10% and end_turn 3%.
  - 21% of decisions have H < 0.1, and 40% have H < 0.5, yet those hold only 8% of the entropy.
- **The student (step 4,000) against the players.**
  - Σ_b p(b)q(b) is estimated without bias by the mean of q(a): 0.433.
  - Σq² is not recorded, so it is bracketed per decision: below by e^{−H_q} (Rényi), and above by the largest top mass a law on n_legal actions can have at entropy H_q (a Fano-type bound).

| Σq² taken at | soft ‖q−p‖² | hard E‖q−e_a‖² | label noise | its share of the hard moment |
|---|---|---|---|---|
| its lower bound e^{−H_q} | 0.111 | 0.465 | 0.355 | 0.76 |
| plug-in (the players' own Σp²/e^{−H} = 1.15) | 0.148 | 0.503 | 0.355 | 0.71 |
| its upper bound (top mass) | 0.591 | 0.946 | 0.355 | 0.37 |

So per decision, the sampled action is 37 to 76% of the hard gradient's second moment in logit space, about 70% by the plug-in. As the student closes on its teachers, the soft column shrinks and the label column stays.

### 1.4 But a step averages ~1,000 decisions of 4 game-sides

- **Why the decisions' noise averages away.**
  - Label noise is a martingale difference: decision t's term has mean 0 given everything before it, the memory included.
  - So it is uncorrelated with every other decision's terms, and in a step's mean gradient (`pg_teach.py:529`: the sum over the group divided by its decisions) it falls as 1/decisions.
  - State noise, which games and positions are in the group, is correlated within a game-side: the same map, factions and game.
- **The fit.** `a3_logs.txt`, over the logged `grad_norm` of steps 2,001 to 4,926, with a trend term:
  - |g|² = a + b/sides + c/decisions gives a = −7.9 ± 5.9, b = 211 ± 27 and c = −259 ± 1,089.
  - Medians by group: 183 at 1 side (17 groups), 46 at 2 (34), 35 at 3 (60) and 25 at 4 (2,815). They fall about as 1/sides.
  - Within the 4-side groups, |g|² is flat over decisions. By quintile (511 to 1,755 decisions) the medians are 25.6, 26.5, 23.2, 23.3 and 26.3.
  - A fit of log|g|² puts the part that falls with decisions at 2.2 ± 0.9 of 25.7 (9 ± 3%) from step 2,001, and 0.2 ± 1.3 of 21.3 (1 ± 6%) from step 4,001.
- **Caveats.**
  - Groups of fewer sides are unusual: short game-sides, or a chunk's ends.
  - The number of decisions varies with game length.
  - |g|² is heavy-tailed: mean 45, median 25.
- **A confound** [added after verification, 2026-12-19]. Within the 4-side groups, log decisions and log `policy_ce` correlate 0.40: longer groups are harder, which raises |g|² and can hide its fall with decisions. In logs over steps 2,001 to 4,925, log|g|² on log decisions alone gives −0.095 ± 0.045; with log `policy_ce` added, −0.275 ± 0.049; with a trend as well, −0.205 ± 0.052 (`v2_pairs.txt`). As elasticities these put 20 to 28% of |g|² in the part that falls with decisions. The group's CE comes from the same sampled actions as its |g|², so the control may also take out label noise. The share is between about 10 and 28%, and not settled.
- **What it means.** About a tenth, and at most about a quarter, of a step's gradient noise falls with decisions, and all label noise is inside it. The rest is game-side-level. That fits section 1.3 if a game-side's soft gradients correlate by about 0.1 or more, which is plausible for decisions that share a map, factions and a game.
- **For soft targets today.** They would cut a step's gradient noise by at most about a tenth (a quarter with the confound's control). That is less than the per-decision table suggests.
- **Later.** The game-side part falls as the student fits (the trend: −10.6 ± 1.2 of |g|² per 1,000 steps on a level of ~45), while the label part stays. So the label part's share grows toward the teaching's end.

### 1.5 What is established about soft against hard targets

- **Established exactly.** Soft targets give the same expected gradient with less variance (Rao-Blackwell). The label noise's covariance at q = p is the Fisher information.
- **Established empirically, in supervised classification.** A student taught on a teacher's soft outputs learns more per example than on one-hot labels.
  - Hinton, Vinyals and Dean, "Distilling the Knowledge in a Neural Network" (2015), trained a speech model on 3% of the data. Soft targets came close to the full-data model, while hard targets overfit. From memory, unchecked: about 57% frame accuracy against 44.5%, with 58.9% on all the data.
  - Menon, Rawat, Reddi, Kim and Kumar, "A Statistical Perspective on Distillation" (ICML 2021), explain the gain as lower variance of the empirical risk. They also show that a teacher's probabilities help only insofar as they are close to the true class probabilities: a bias-variance trade on the target, which is the trade in section 1.6.
- **Established in policy distillation, against argmax targets.** Rusu et al., "Policy Distillation" (ICLR 2016), found KL to the teacher's sharpened distribution better than NLL on the teacher's argmax action. That compares soft targets with argmax labels, not with samples from the teacher's own law, so it does not transfer directly.
- **A counterpoint.** Kim and Rush, "Sequence-Level Knowledge Distillation" (EMNLP 2016), found training on the teacher's beam-search outputs (hard, but from a mode-seeking decode) at least as useful as word-level soft targets in translation. Hard targets are not always the weaker choice.
- **Not established.**
  - The size of the gain for a recurrent policy taught on whole games, where a step's noise is mostly between games (section 1.4) and the teachers are many networks.
  - Whether the information carried by the non-chosen actions' probabilities speeds learning here. That is the part most likely to matter: the student sees each stored decision once, and only 5.1M of 25.5M so far (`log.jsonl`, the steps' decisions summed).
  - Nothing in this project has measured it.

### 1.6 Soft targets from the nearest stored network

- **Bias.** The student would learn q_s (the stored network) where p (the player) stands. Its optimum moves by KL(p ‖ q_s).
  - The exact KL between stored networks is 0.00003 at 1 round and 0.0051 at 16 (`players_kl_20261219/README.md` §3, recomputed here as 0.00508).
  - A power through those two points has exponent 1.85. It overshoots at 48 rounds (0.039 against a measured 0.027), so at 8 rounds it is if anything high.
  - It reads 0.0014 at 8 rounds, the farthest a player can be. Over a player's offset of 0 to 8 rounds it averages **0.0005**; a straight line in rounds gives 0.0025 and **0.0013**.
  - Against the teachers' own 0.090 that is under 3%, and against the student's 0.83 it is 0.1 to 0.3%.
  - On the forecast's map (755 Elo a nat, untested so far below the student) it is about 1 Elo.
- **Gain.**
  - It removes all label noise: 0.355 a decision in logit space, about 70% of a decision's hard moment.
  - Per step it removes at most about a tenth of today's noise (section 1.4), more as the gap closes.
  - It also gives each decision the full law. The gain from that is not established here (section 1.5).
- **Cost on the card.** The stored network must run forward over every taught decision, with its own unit rows (version 2 for s0608 to s1024) and its own memory.
  - Per token, its matmuls are 8 × 384 × 4,608 against the student's 12 × 1,024 × 12,288: a ratio of 0.094. Its attention scores are 8 × 384 against 12 × 1,024: 0.25.
  - Forward only, against the student's forward and backward (about 3 forwards, or 4 with the layers in turn), that is **2.4 to 8% of the pass**.
  - Its weights in fp16 are about 32 MB.
  - The second encoding runs on the CPU. The replay waited 2.1 to 4.7 s per chunk of about 50 minutes for chunks 161 to 166 (`teach.log`, 2026-12-19), so it has room. A second encoder is unmeasured.
- **Cost as a CPU producer instead.**
  - k1's small-network readings ran 4,956 decisions in 433 to 463 s on 4 threads at Idle: about 11 decisions a second.
  - The teaching takes 10.5 a second (95.1 ms a decision over the last 500 steps).
  - So the producer would need 4 threads at the teaching's pace for the ~22 days of steps left (about 20.4M decisions × 95 ms), beside the replay.
- **Code.**
  - The KL of two full factored legal laws is in `wesnoth_ai/pg_loss.py:297-312` (`legal_kl_laws`), and its gradient in Q is the soft cross-entropy's. `tools/pg_eval.py:400` uses it.
  - The work is plumbing a second network's laws into the pass, picking each game's nearest stored network (`round_games` already knows each game's player, `pg_teach.py:192-210`), and tests.
  - `teacher_kl` stays computable, since the records keep logp, so the probe stays comparable.
- **A variant that obeys the rule as written: s1040 alone.** It has a PURE win, +231.1 ± 15.1 (`docs/status.md:121-127`). It is not an estimate of the players: it reads 0.107 from them on the probe and 0.18 from round 608's network. It is a different teacher, which is the point of that variant.
- **A free control variate for the step readings, rejected on the arithmetic.**
  - The logged H can serve as a control variate for the KL estimate of the step readings: KL_c = mean(logged − lp) − c·mean(logged + H) is unbiased for any c.
  - At the best c (0.34), a decision's standard deviation falls from 1.328 to 1.292. That is 2.7% less noise for the forecast's step windows.
  - It does nothing for the probe, which reads the same sampled actions each time.

### 1.7 What the records allow with no new network

- **What the records give exactly.** The actor factor's slots are units, recruit options and the end of the turn (`pg_loss.py:310-312`). So the split of the actor's mass into (end, recruits, units) = (p_end, p_rec, 1 − p_end − p_rec) is logged exactly, and so is the attack share of the sampled unit, `p_att_actor`.
- **The unbiased change.** The cross-entropy's parts on those two choices could take the player's exact law in place of the one sample, keeping the sampled action's term below them. This is unbiased (Rao-Blackwell) and needs no network.
- **What it would remove** (`a3_records.txt`): the slot split holds 0.063 nats of the players' 0.741 (8.5%), and the attack share 0.017 (2.3%). Together that is **11% of the players' entropy**.
- **Verdict.** Since label noise is at most about a tenth of a step's noise, the change removes about 1% of it. **Rejected:** not worth a departure. The randomness is in which unit or recruit, and where (0.66 nats).

### 1.8 The rulings: it needs the user's word

- **Declined on 2026-12-09** [added after verification, 2026-12-19; this section first missed it]. "Proposed and declined on 2026-12-09: teaching from the small network's move probabilities." The user's answer was "No, let's keep things uncomplicated for now", and it "is not proposed again unless they raise it" (`prereg:3976-3980`). The design proposed then is this section's s1040 variant: round 1040's law over the legal moves, with a 100-step test against the main run (`prereg:3982-3986`). The rest of this section is kept as it was written, for the record.
- **The rule as written.** `CLAUDE.md:145`: "No teacher is distilled before it wins such a match" (a PURE match against the reference, `:143-144`).
  - Among the stored networks of rounds 608 to 1040, only s1040 has a PURE match (`docs/status.md:121-127`).
  - The others have sampled-candidate matches (`raw:t1` against the reference's decode), which are not PURE.
  - Distilling s0608 to s1024's laws directly would act against the rule as written. `CLAUDE.md:138`: "Ask before acting against one."
  - A PURE match for each network used (27 of them, s0608 to s1024, at about an hour each: roughly a day of the card) would satisfy it, at that cost.
- **The user's choice.** "Taught on current games" (`prereg:75-81`) was registered as "the action played, and the game's result for the value head". The registration named the networks' sampled matches (+195.6) as their qualification (`prereg:82-84`). Changing "the action played" to "the stored network's law" changes what is taught.
- **The registration's own line.** `prereg:3224-3226`: "Switching `pi.pt` ... or changing the learning rate ... is the user's where it changes what is trained."
- **Principle 1.** One factor at a time. It would be a numbered departure with its own number and kill criterion, and it would collide with departure 15's reading if it came before step 8,200.
- **No obstacle from:**
  - Principle 3: the target is another network's learned law, with no hand-set rule.
  - Principle 2: imitation remains a warm start, and step 7 is still self-play.
  - "Search distillation is out": there is no search.
- **The user's "no limit" / "the best it can be"** (2026-12-08, `prereg:449-452`) favours making the teaching more efficient. It does not choose its teachers.
- **Default:** not proposed. [Corrected after verification, 2026-12-19: the user declined it on 2026-12-09 (first item of this section), so it is not put to them again unless they raise it. The recommendation first written here, to put it to the user when the KL curve flattens or the EMA reading is read, is withdrawn.]

## 2. The optimizer and the step

### 2.1 Where the step sits: noise-dominated

- **The setting.** Adam with β = (0.9, 0.999), ε = 1e-8, one learning rate, no weight decay, no clipping (`tools/pg_adam_step.py:49`, `pg_teach.py:344`). The lr rises linearly over 100 steps and is constant at 1e-4 after (`pg_teach.py:515-517`). There is one step per group: since step 2,001 the mean is 1,032 decisions and the median 949, and 2,815 of 2,926 groups have 4 game-sides (`a3_logs.txt`).
- **The true gradient is not resolved within a step.** The intercept of |g|² is −7.9 ± 5.9 against a mean |g|² of 45 (section 1.4). Its 2σ upper bound, 4, gives a noise scale tr(S_side)/|G|² of at least 211/4 ≈ 50 game-sides, about 13,000 decisions. A step takes 4.
  - [Corrected after verification, 2026-12-19] That bound is not robust. The intercept's block-bootstrap standard error is 10.6, not the OLS 5.9, and without the 17 one-side groups the fit gives a = +13.5 and b = 124, and the bound goes away (`v1_curves.txt` [D]). A1 §2a found the same of its own game-side bound. The noise scale in game-sides is model-dependent; the noise domination rests on Adam's ratio (below) and the probe's swings.
- **Adam's update looks like noise.**
  - The per-weight RMS of a step, `update_norm` / (lr·√N) with N = 159,959,355, is 0.177 to 0.185 in every 1,000-step span.
  - For pure zero-mean noise at steady state, Adam's m/√v has an RMS of √((1−β1)/(1+β1)) = 0.229. For a constant gradient it is 1.
  - The reading sits below the noise level. The likely reasons are heavy tails and weights that a group does not touch. It shows no sign of a signal-dominated step. The trunk holds 95% of the update's square.
  - [Corrected after verification, 2026-12-19] In simulation, t3-tailed noise keeps the ratio at 0.227 (`lv_adam_walk.txt`), so moderate tails do not explain 0.18. v lagging the falling gradient scale (mean |g|² 57.8, 43.6 and 37.4 over steps 2,001-3,000, 3,001-4,000 and 4,001-4,925) together with 8% idle coordinates gives 0.193, and a mild cancellation between successive gradients gives 0.185 (`v3_walk.txt`). The reading cannot tell these apart.
- **The update's size barely follows the gradient's.**
  - corr(u², |g|²) is 0.10. With |g|² taken against the moment Adam remembers (an EMA at β2 over the logged |g|²), it is 0.13 (`a3_updates.txt`).
  - Clipping the gradient's norm at its 90th, 95th or 99th percentile would touch steps whose u² is 0.054 to 0.064, against 0.052 overall.
  - So clipping is not a lever on the update sizes that the probe follows. The draft's own check found the same: `grad_norm`² in u's place carries nothing (`training/metrics/ema_reading_20261219/README.md:74`).

### 2.2 What scaling results say about lr and batch at 160M

- **Language-model practice at this size.** Brown et al., "Language Models are Few-Shot Learners" (2020, Table 2.1), used a peak lr of 6e-4 at 125M and 3e-4 at 350M, with batches of 0.5M tokens and cosine decay. Kaplan et al., "Scaling Laws for Neural Language Models" (2020), fit an optimal lr that falls slowly with size. Its fitted values are not quoted here, since I do not recall them reliably.
- **The comparison that matters is targets and noise per step, not parameters.**
  - A language-model step carries about 0.5M targets. This teaching's step carries about 1,000, from 4 game-sides.
  - Adam's scaling rule (Malladi, Lyu, Panigrahi and Arora, "On the SDEs and Scaling Rules for Adaptive Gradient Algorithms", NeurIPS 2022) says that below the critical batch, (η, B) and (√k·η, kB) follow the same path per example.
  - Carried crudely from 0.5M to 1,000 targets, 6e-4 becomes about 3e-5. By that transfer, 1e-4 at this batch is on the high side, consistent with the noise domination measured in section 2.1.
  - The transfer is crude: the domain differs, and the decisions are correlated within a game-side.
- **Critical batch.** McCandlish, Kaplan, Amodei et al., "An Empirical Model of Large-Batch Training" (2018), and Kaplan et al. (2020) find that the critical batch grows as the loss falls and depends little on model size. Here it is at least ~50 game-sides and not otherwise resolved.
- **Width.** Yang, Hu et al., "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer" (2022), show that in standard parameterization Adam's best lr falls with width. 1024 wide is within the band where 1e-4 is ordinary, and the registration says the value was not tuned (`prereg:177-181`).

### 2.3 The noise floor of a constant lr, and what the EMA reading measures

- **Theory, SGD.** Near a minimum with Hessian H and per-example gradient covariance Σ, SGD at lr η and batch B settles where the expected excess loss is about (η / 4B)·tr(Σ). Mandt, Hoffman and Blei, "Stochastic Gradient Descent as Approximate Bayesian Inference" (JMLR 2017), give the stationary picture.
- **Theory, Adam (my sketch).** Take Adam in the noise-dominated regime, on a diagonal quadratic, with v_i ≈ σ_i²/B. It acts as SGD with per-weight lr η√B/σ_i, and the excess is about (η / 4√B)·Σ_i σ_i. This is a back-of-envelope sketch, not a cited result. It agrees with the η/√B invariance of Malladi et al.
- **What removes the floor.**
  - Averaging the iterates removes the variance part: Polyak and Juditsky, "Acceleration of Stochastic Approximation by Averaging" (1992); Bach and Moulines, "Non-strongly-convex smooth stochastic approximation with convergence rate O(1/n)" (NeurIPS 2013), for least squares at constant step.
  - For losses that are not quadratic, the averaged constant-step iterate keeps a bias of order η: Dieuleveut, Durmus and Bach, "Bridging the gap between constant step size stochastic gradient descent and Markov chains" (Annals of Statistics 2020). Their setting is SGD on smooth, strongly convex losses.
  - A decay removes both, and pays in drift. [Corrected after verification, 2026-12-19: a decay is not the only remedy for the bias. The same paper shows that Richardson-Romberg extrapolation, combining the averages at two step sizes, removes its leading term. Whether any of this carries to Adam on this loss is not established.]
- **In language-model training.**
  - A constant lr followed by a short decay recovers a cosine schedule's result, and averaging during the constant phase captures part of the decay's gain: Hägele et al., "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations" (2024). I am confident of the paper and of that finding, not of its magnitudes.
  - Defazio et al., "The Road Less Scheduled" (2024), match schedules with an averaging scheme.
  - Izmailov et al., "Averaging Weights Leads to Wider Optima and Better Generalization" (UAI 2018), is the classic weight average.
- **The evidence here** (departure 15's record):
  - The probe's residual rises with u at 3.0 ± 0.3 (partial r +0.84 to +0.89), and it predicted the probe at 4,600 before it was written.
  - The part that varies with u is 3.0 × (mean u − its 10th percentile) ≈ **0.027 nats**.
  - A line through u = 0 would put the whole at 3.0 × mean u ≈ 0.16. The record says nothing supports or excludes that (`d15_draft.md:161`).
  - [Corrected after verification, 2026-12-19] The 0.027 is how much the KL varies with u over u's observed range, not a gain any change is sure to win. Under the first-order reading the swings cost nothing and an average gains 0; under the second-order reading it gains at least about 0.02 at decay 0.99 (`d15_draft.md:172`, "a floor, not a range"). The 0.16 is one extrapolation, not a ceiling: jitter along slow directions and the O(η) bias are not bounded by the 20-step tie.
  - Against the teachers' 0.09 and the student's 0.75 to 0.83, the floor, if the tie is a cost, is anything from a small to a sizeable part of the gap.
- **What the EMA reading reads, and what it cannot.**
  - It reads the variance part along directions that turn over within about 100 steps (0.99) or 500 (0.998). Its registered line is 0.013 at 16 rows, with power 0.86 at d = 0.02 (`prereg`, item 15).
  - It does not read the O(η) bias, or noise along directions slower than the averages' windows. Only a decay reads those.
  - So a null EMA reading does not show that a decay would gain nothing. A positive one shows the floor's fast part.
- **Order.**
  - Departure 15's counted rows assume the step's dynamics stay as they are up to step 8,200 (0.99) and 9,000 (0.998).
  - An lr change, a batch change, or soft targets before then would confound it. Principle 1 says one factor at a time.
  - A decay's natural horizon is the stored games' end, about step 24,600 (838 chunks at 29.3 steps, `training/metrics/ema_reading_20261219/README.md:155`). Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022), found that a schedule much longer than the run hurts. That is the usual reason to tie a decay to the horizon.
  - Changing the lr is the user's where it changes what is trained (`prereg:3224-3226`).

### 2.4 A larger effective batch: several groups per step

- **Per decision.**
  - In the regime of section 2.1, k groups summed into one Adam step at the same lr act, by Malladi et al.'s rule, like the present step at lr/√k.
  - The drift per decision falls by √k, and so does the floor. Raising the lr by √k with it gives back the present path.
  - "Don't Decay the Learning Rate, Increase the Batch Size" (Smith, Kindermans, Ying and Le, ICLR 2018) is the SGD form of that equivalence.
  - Zhang et al., "Which Algorithmic Choices Matter at Which Batch Sizes?" (NeurIPS 2019), show that preconditioning and averaging move where perfect scaling ends, not what happens below it.
- **Per second.** The passes are the same. A merged step saves the Adam step and copy (`apply_seconds` 0.744 s, 0.74% of a step's seconds) and the gap between steps (0.9 s, `docs/status.md:80`), out of about 100 s a step. At large k that is at most **1.6%**. Card memory does not change: each group's gradient is already copied to float32 tensors on the host (`pg_teach.py:529`), and summing there takes 640 MB of host memory. **So it is a lever on noise, not on speed.** If less noise is wanted, the lr is one number in `config.json`, while summing groups needs code.
- **Side effects.**
  - Many settings count steps: the probe every 100, legs of 1,000, the averages' decays, and Adam's β2 window of about 1,000 steps. Each would cover k times as many decisions.
  - The teaching would take about 24,600 / k steps.
- **Wider groups instead (8 game-sides).**
  - Step 1 measured 8.5 decisions a second at 8 against 7.3 at 4: 16% more per decision (`prereg:175-176`), on the code of 2026-12-04.
  - The pass held 4,845 MB at 4 sides with the layers together, and 2,531 MB with them in turn, for 20 to 23% more time a step (`prereg:4103-4123`, departure 6).
  - At 8 sides the layers would have to go in turn, which roughly cancels the gain. That is unmeasured at today's code.
  - Per decision, an 8-side step at the same lr is the √2 case above.

## 3. The student's entropy, twice the players'

### 3.1 The facts

- **The entropies** (`a3_k1.txt`, the probe's 4,956 decisions):
  - the student at step 4,000: 1.545 (at step 3,000: 1.754);
  - s1040: 0.747;
  - the players' logged entropy: 0.724.
- **The excess is spread over all states,** grouped by the player's entropy at the decision:
  - player H under 0.1 (21% of decisions): 10% of the excess;
  - 0.1 to 0.5: 25%;
  - 0.5 to 1: 33%;
  - 1 and over: 32%.
- **Thin tails where the players are sure.** Where the player is nearly sure, the student gives the played action 0.97 (H < 0.01) and 0.81 (0.01 ≤ H < 0.1), against the players' 1.00 and 0.98. Its extra entropy there is a thin tail over many actions.
- **The KL grows with the legal count:** 0.03 under 10 actions, 0.33 for 10 to 50, 0.53 for 50 to 150, 0.85 for 150 to 400, and 0.94 at 400 or more (2,621 of the decisions). By kind, moves read 1.12 (`players_kl_20261219/README.md` §3).
  - [Corrected after verification, 2026-12-19: this first said "The hard part is the spatial choice among many actions". The rise is mostly the mix of action kinds. Within moves the legal count's correlation with the gap is 0.03 (A2 §D), and s1040's own KL also rises with the legal count, from 0.009 to 0.139 (`v2_pairs.txt`). Whether the moves' gap lies in the unit or the hex is what section 3.4's first reading would say.]

### 3.2 The calibration reading: CE − H(q)

- **The identity.** For the joint law raised to a power β (q_β ∝ q^β, the decode temperature on the joint), d/dβ E_{a~p}[−log q_β(a)] at β = 1 equals CE(p, q) − H(q) exactly.
  - If it is positive, the law is sharper than its errors warrant, and flattening would lower the CE.
  - If it is negative, the law is too flat.
  - Every term is in the pair rows: −log q(a) from `d_b` and the logged logp, and H(q) exact.
- **The readings.**
  - **Student, step 4,000:** CE 1.5707, H 1.5450, so **CE − H = +0.026**: ± 0.020 assuming independent decisions, **± 0.033 clustered by the 15 game-sides**. At step 3,000: 1.7238 − 1.7544 = −0.031.
  - **s1040:** +0.102 ± 0.015, about its KL from the players (0.107), as expected for a different network whose entropy matches theirs.
- **The student is at its CE-optimal joint temperature.** No single temperature would lower its CE. Its spread equals its error. This is the mark of a model that hedges because it cannot yet discriminate, not of a temperature off by a factor.
- **By state-level groups** (the player's entropy and the legal count, which are features of the state; the table's standard errors assume independent decisions):

| player's H | decisions | CE | H(q) | CE − H |
|---|---|---|---|---|
| < 0.1 | 1,019 | 0.202 | 0.426 | −0.224 ± 0.018 |
| 0.1 to 0.5 | 956 | 1.024 | 1.337 | −0.312 ± 0.038 |
| 0.5 to 1 | 1,387 | 1.702 | 1.729 | −0.026 ± 0.039 |
| ≥ 1 | 1,594 | 2.659 | 2.226 | +0.434 ± 0.043 |

  - The student is too flat where the players are sure and too sharp where they are unsure, while right on average. That is what a model does when it cannot tell sure states from unsure ones and gives both a middling certainty.
  - By legal count it is calibrated within ± 0.06 in every group.
  - Grouping by the kind of the logged action selects on the outcome, so it is not a calibration reading. The kinds' values are in `a3_k1.txt` with that caution.
- **No overfitting.** The games are taught once, and each step's readings come from games not yet taught. The step KL (0.742 over steps 4,001 to 4,926) matches the probe (0.74 to 0.81), and the CE sits at H(q). Calibration papers (Guo, Pleiss, Sun and Weinberger, "On Calibration of Modern Neural Networks", ICML 2017) tie over-confidence to overfitting the log loss, which this teaching cannot do.

### 3.3 The mechanisms, and what tells them apart

| Mechanism | What it predicts | What the data say | Its share of the 0.74-nat gap from the teachers |
|---|---|---|---|
| **Underfitting** (too few decisions or steps; one pass over the games) | calibrated spread (CE ≈ H); too flat in sure states, too sharp in unsure ones; KL and entropy falling together with training | all three: CE − H = +0.026 ± 0.033; the group pattern above; from step 3,000 to 4,000 entropy falls 0.21 as KL falls 0.15 | most of it, by elimination |
| **Weight noise from the constant lr** | a probe that follows the update sizes; a lower KL (and entropy) for an average of the weights | the tie of 3.0 nats per unit of u: 0.027 varies over u's range; a line to u = 0 gives 0.16, unsupported | 0 if the swings cost nothing; at least about 0.02 under the second-order reading; 0.16 an extrapolation, not a bound (corrected after verification, 2026-12-19); the EMA reading reads its fast part from step 5,200 |
| **Label noise of a mixture of players** (no single law fits all players) | a floor at the mixture's own spread | one network as strong as the teachers reads 0.056 to 0.107 on these decisions (players_kl); a mixture's extra entropy is at most its mean KL to the mixture | ≤ about 0.1, closed by that reading |
| **Capacity spent on the value head** | policy capacity lost to the value loss | the value loss reaches only the value head and the material projection: the trunk's global row is detached (`tools/pg_game_pass.py:50-54`, `wesnoth_ai/model.py:1307-1313`) | none, by construction |
| **Hard targets themselves** | none in expectation: the forward KL's minimizer is p, so label noise does not bias the entropy; it adds the iterate noise of section 1.4 | label noise is at most about a tenth of a step's noise | inside the weight-noise row; whether label-noise SGD pushes toward flatter laws is not settled (Damian, Ma and Lee, "Label Noise SGD Provably Prefers Flat Global Minimizers", NeurIPS 2021, is about curvature in weight space, not entropy) |
| **Forward KL's mass-covering** (Ghasemipour, Zemel and Gu, "A Divergence Minimization Perspective on Imitation Learning Methods", CoRL 2019: behaviour cloning is forward KL) | an underfit model covers every action a player might take, hence the thin tails | the thin tails in sure states (q(a) 0.81 to 0.97) | the form underfitting takes, not a separate cause |

### 3.4 Cheap readings that would separate them (CPU, after the window, none on the card)

1. **The KL split by factor:** actor, type, target, weapon. k1_pair's chain-rule sums (`legal_kl_laws`) already compute each factor's term. A small change would write them separately, at about 65 minutes per pair at Idle on 4 threads. It would say whether the gap is in which unit or in which hex. (Corrected after verification, 2026-12-19: this first added that the legal-count gradient points at the hex; it does not, see section 3.1.)
2. **The kept averages' entropy and CE − H.** From step 6,000, `ema/step_NNNNNN/pi_ema_*.pt` exist. Read with k1_pair against s1040, they would show whether averaging lowers the entropy as well as the KL. Lower entropy at equal calibration would point at weight noise; the same entropy, at underfitting.
3. **The weights' displacement against their path.** ‖θ_4000 − θ_3000‖ between the kept `legs/step_00N000/pi.pt` files, against 1,000 × 0.228 ≈ 228 for a straight path, or about 32 for pure noise. This is a minute of CPU torch. It shows how much of the steps is motion and how much is jitter. (Corrected after verification, 2026-12-19: the random walk was first given as √1000 × 0.228 ≈ 7, which treats Adam's steps as independent. Momentum correlates them over about 19 steps, so at the run's step norm pure noise travels about 30 to 32, and a constant part of 0.001, 0.01 or 0.04 of the whitened energy about 44, 96 or 152 (`v3_walk.txt`; `levers.md`, D1).)
4. **Kept up to date from the logs alone:** CE − H(q) by player-entropy group at each leg's pair reading, if pair readings continue.

## 4. Levers, in the order the evidence supports them

| Lever | Per decision | Per second | Today's evidence | Needs | Recommendation |
|---|---|---|---|---|---|
| Nothing before the EMA reading's 16th row (step 8,200) | none | none | departure 15's reading needs the step's dynamics unchanged | none | **taken** (Principle 1) |
| lr decay toward the stored games' end, or `pi.pt` and step 7's start from an average | 0 if the swings cost nothing; at least about 0.02 under the second-order reading; 0.16 an extrapolation, not a bound (corrected after verification, 2026-12-19) | none | the u tie; the EMA reading to come | a numbered departure; the user's word by the run session's registration (`prereg:3224-3226`) | put to the user with the EMA reading |
| Soft targets from the nearest stored network | removes all label noise (at most a tenth, or a quarter with the confound's control, of a step's noise now); full law per decision (gain unmeasured); bias ≤ 0.0025 | 2.4 to 8% slower, more code | sections 1.3 to 1.6 | declined by the user on 2026-12-09 (`prereg:3976-3980`) | out by ruling (corrected after verification, 2026-12-19; first written "not now; one plain item for the user once the KL flattens") |
| Several groups per step | the same as lr/√k | ≤ 1.6% faster | section 2.4 | code | rejected as a speed lever; the lr is the simpler knob |
| Wider groups (8 sides) | the √2 case | +16% (step 1's code) less 20 to 23% for the layers in turn | section 2.4 | a measurement | not before a measurement at today's code |
| Exact parts from the records (slot split, attack share) | removes 11% of the label entropy, about 1% of a step's noise | none | section 1.7 | a departure | rejected on the arithmetic |
| Clipping the gradient's norm | no lever on the update sizes | none | corr(u², \|g\|²) 0.10 | a departure | rejected on the arithmetic |
| The logged H as a control variate for the step readings | 2.7% less reading noise | none | section 1.6 | code | rejected on the arithmetic |

## 5. Citations and how sure I am of them

- **Sure of title, authors and year:**
  - Hinton, Vinyals and Dean 2015, "Distilling the Knowledge in a Neural Network". The 3% speech experiment's figures are from memory and unchecked.
  - Menon et al. 2021 (ICML), "A Statistical Perspective on Distillation".
  - Rusu et al. 2016 (ICLR), "Policy Distillation".
  - Kim and Rush 2016 (EMNLP), "Sequence-Level Knowledge Distillation".
  - Brown et al. 2020, "Language Models are Few-Shot Learners" (Table 2.1's lrs and batches).
  - Kaplan et al. 2020, "Scaling Laws for Neural Language Models". Its lr fit's values are not quoted.
  - McCandlish et al. 2018, "An Empirical Model of Large-Batch Training".
  - Malladi, Lyu, Panigrahi and Arora 2022 (NeurIPS).
  - Smith, Kindermans, Ying and Le 2018 (ICLR).
  - Zhang et al. 2019 (NeurIPS).
  - Mandt, Hoffman and Blei 2017 (JMLR).
  - Polyak and Juditsky 1992.
  - Bach and Moulines 2013 (NeurIPS).
  - Izmailov et al. 2018 (UAI).
  - Hoffmann et al. 2022.
  - Defazio et al. 2024.
  - Guo, Pleiss, Sun and Weinberger 2017 (ICML).
  - Yang, Hu et al. 2022 (Tensor Programs V).
- **Sure of the paper, less of the venue or details:**
  - Dieuleveut, Durmus and Bach 2020 (Annals of Statistics).
  - Hägele et al. 2024 (the finding stated above; not its magnitudes).
  - Ghasemipour, Zemel and Gu 2019 (CoRL).
  - Damian, Ma and Lee 2021 (NeurIPS).
- **Not cited because I am unsure of them:** a figure for the loss drop at a language model's cooldown, and Czarnecki et al.'s specific claims on sampled against full-distribution policy-distillation losses.

## Files (this folder; each script's output is the `.txt` of its name)

- **Copies:**
  - `log.jsonl`, `probe.jsonl`, `legs.json`, `config.json` (copied 22:08 from the run's folder);
  - `a3_k1/` (the players_kl rows: `pair_s1040_leg4000.json.gz`, `pair_s1040_s1024.json.gz`, `probe_leg4000.json`, `probe_s1040.json`);
  - `a3_rec/` (44 self-play records: rounds 610 to 1010, 4 each, and one of round 801).
- **Scripts:**
  - `a3_logs.py`: the groups, time, Adam's update RMS, |g|² against sides and decisions, the players' surprisal, the probes.
  - `a3_k1.py`: the players' label noise, calibration, where the excess entropy sits, the logit-space moments, the stored network's bias, the control variate.
  - `a3_records.py`: the label noise on taught games, and the exactly logged parts.
  - `a3_updates.py`: the update against the gradient, and clipping.
  - `a3_peek*.py`: layout checks.
- **Conduct:** every reading went through `run.sh`, at Idle priority on one thread, and its line is in `jobs.log`, as is each `python -` edit of this folder's files. Nothing outside this folder was written. No process of this work is left running.

## Changes after verification (2026-12-19)

The verification pass (`v1_curves`, `v2_pairs`, `v3_walk` and `v4_misc` in this folder) reproduced this note's numbers. These corrections follow from its findings. Each is marked in place, and the text first written is kept where it records what was claimed. The edits were made with the Edit tool, with no python run.

1. **Soft targets were declined by the user on 2026-12-09** (`prereg:3976-3980`). This note missed that ruling. Summary item 3, section 1.8 and section 4 now say "out by ruling", and the recommendation to put them to the user is withdrawn.
2. **The part of a step's noise that falls with decisions** reads 20 to 28% once the group's `policy_ce` is held fixed (`v2_pairs.txt`), against 9 ± 3% without that control. Both are now given (summary item 2, section 1.4).
3. **The noise-scale bound of at least ~50 game-sides is not robust** (`v1_curves.txt` [D]): summary item 5 and section 2.1.
4. **The constant-lr floor.**
   - "η/√B" is labelled as my sketch.
   - Richardson-Romberg extrapolation also removes the O(η) bias, in Dieuleveut, Durmus and Bach's setting of SGD on strongly convex losses.
   - "At least 0.027" is now "0 to at least about 0.02, by reading", and 0.16 is not a bound (summary item 6, sections 2.3, 3.3 and 4).
5. **The legal-count gradient does not point at the hex**: it is mostly the mix of action kinds (summary item 7, sections 3.1 and 3.4).
6. **The random-walk reference of section 3.4, item 3** is about 32 at the run's step norm, not 7.
7. **Why Adam's ratio is 0.18.** v's lag and idle coordinates explain it as well as cancellation does, and t3 tails do not (section 2.1).
