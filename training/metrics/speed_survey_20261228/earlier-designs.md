# Every self-play and learning method considered so far, and its fate

Prepared 2026-12-28, for the session that designs the work of the next weeks.
Repository read at `dc6aa4e7`. Nothing was changed, no network was run.

How each number is marked:
- **[M]** measured, in the record at the place given;
- **[N]** new: measured today for this report from stored games, with a script
  in `scripts/` beside this file (section 5);
- **[C]** computed from measured numbers (the record's arithmetic, or mine where
  it says so);
- **[G]** a guess or a model's forecast.

A number with a place and no mark is measured there.

Short names of the sources (all under the repository unless a path is given):

| Name | File |
|---|---|
| CL | `CLAUDE.md` |
| ST | `docs/status.md` |
| TH | `docs/training_dynamics_theory_20261111.md` |
| LN | `docs/large_network_prereg_20261204.md` |
| SL | `docs/simple_loop_prereg_20261117.md` |
| VR | `docs/value_reliability_prereg_20261120.md` |
| LP | `docs/lambda_prereg_20261123.md` |
| OG | `docs/own_games_rate_prereg_20261225.md` |
| VP | `training/metrics/value_probe_20261222/README.md` |
| LB | `training/metrics/luck_baseline_20261030/README.md` |
| S1 | `docs/selfplay_t1_local_prereg_20261028.md` |
| SC | `docs/stage_c_rounds_local_prereg_20261030.md` |
| TM | `docs/trunk_step_match_prereg_20261111.md` |
| AU | `docs/archive/autonomy_20261029.md` |
| OP | `docs/archive/status_one_paragraph_20261216.md` |
| CD, SEED, R3, R5, R11, OPT | `docs/training_design_20261019/`: `current_design.md`, `00_seed.md`, `round3_synthesis.md`, `round5_synthesis.md`, `round11_synthesis.md`, `optimizer_discussion.md` |
| PR, PG, RL | `docs/selfplay_program_20261008.md`, `docs/selfplay_pg_design_20261015.md`, `docs/selfplay_rl_rounds_prereg_20261012.md` |
| INV | `quarantine/INVENTORY.md` |
| BA, LS, CA, TA, PP, PA | `docs/archive/`: `backlog_20260904.md`, `literature_scan_20260810.md`, `credit_assignment_design_20260817.md`, `teacher_arms_findings_20260829.md`, `procedure_propositions_20260826.md`, `planning_abstractions_litreview_20260812.md` |
| LIT | `docs/literature_sparse_signal_20260921.md` |
| N-credit, N-star, N-search, N-rts | `docs/literature_notes/sparse_signal_20260921/`: `credit_assignment.md`, `starcraft_agents.md`, `search_selfplay.md`, `affordable_rts_wargames.md` |

---

## 0. The short version

1. **What runs is one plain algorithm.** Policy gradient on the network's own
   sampled games. A decision's weight is generalised advantage estimation
   (λ 0.99 a decision, no discount, the result the only reward) on the side's
   own logged win estimate. The value head learns the result and sends nothing
   into the trunk. One Adam step a round, one learning rate. 102 games against
   itself, 26 against one past self drawn uniformly. Nothing else: no entropy
   term, anchor, auxiliary loss, reuse, average or search
   (`tools/pg_game_pass.py:5-35, 341-391`; `tools/pg_adam_step.py`;
   `scripts/simple_loop_local.py:147`; `scripts/simple_loop_play.py:40-45`).
2. **It is the self-play with by far the best result here.** Every AlphaZero-type
   leg of August and September 2026 lost strength. The policy-iteration rounds
   gained, mostly by sharpening (ST:436). The plain loop went from +39.2 ± 12.4
   to +195.6 ± 2.8 Elo sampling, and reads +231.1 ± 15.1 at the reference's
   decode, the highest on record (SL:703-712, OP:311-391, ST:145-151).
3. **The record's arguments have been wrong more often than its
   measurements.** "Outcome-driven policy gradient" was listed as killed on
   2026-10-19 by argument (SEED:73). A month later it was the algorithm that
   worked. Section 2 lists other arguments that have lost their ground.
4. **New: the best cheap lever is in the logs already.** Both sides of a game
   log a win estimate, and the game is zero-sum, so they are two readings of one
   number. The loop uses one. Their plain average, on the **larger network's own
   games**, cuts the weight's mean square by **17.1 ± 0.9%** at λ 0.99 [N, 102
   games], and raises the record's own measure of an estimate's worth ("pace")
   from 0.641 to 0.705, **+0.064 ± 0.011** [N, 16 games]. It needs no training,
   no network and no card time. The record met this lever once, on the small
   network (2026-10-30), and turned it down because a 1.6% cut did not pay for
   its upkeep (LB:119-126).
5. **New: it also halves the record's one reason not to go under λ 0.99**, a
   win estimate that rises over a side's own turn and is taken back by the
   enemy's (LP:71-74). Along the best-resolved direction of the policy, λ 0.98
   with the average has a signal 1.27 times better over its noise than today's
   weight, and λ 0.95 with it 1.65 times [N, 32,640 games of the small network].
   Bias is the risk: that signal is 11% and 24% smaller than today's.
6. **New: the small loop's level is not a resting point of its objective.**
   Over the whole run the exact gradient still asks for a sharper policy, at 8.6
   standard errors, unbiased [N]. The policy has not sharpened since about round
   740 (ST:681-734). The likeliest reading is steps whose noise undoes what
   their signal brings. That favours everything that lowers noise, and speaks
   against an entropy bonus.
7. **The largest known loss** is the larger network's own win estimate: a round
   teaches about 0.7 of what it would with the small network's estimates [C,
   VP:346-371]. Item 4 gives back about a sixth of that gap.
8. **The owner's words of December 28** (CL:140-151) free architecture and small
   gains from asking. They do not free Principle 3, the sampling player, the
   memory, the three conditions on any search, the reference player or money.

---

## 1. The methods

"Ground" says what ruled a method out: **M** a measurement, **A** an argument,
**O** the owner's word.

### 1.1 Whole algorithms

| Method | What it does | Tried, and the result | Fate (ground) |
|---|---|---|---|
| REINFORCE with shaped rewards, the first loop | outcome plus hand-set rewards and an entropy bonus | yes; "No REINFORCE-era strength number exists on the current net" (INV:116-122) | shaped rewards forbidden (O, CL:71) |
| AlphaZero-style, Gumbel MCTS-32 as teacher (arm M) | the search's improved probabilities teach the policy | turns collapsed within 10 iterations; -263 ± 90 against its seed (TA:9-21) | refuted (M), then "Search distillation is out" (O, 2026-10-06, CL:161) |
| Turn-commitment search (TCS), as player and teacher | climbs a whole turn by single swaps graded by the value head | lost 9-0-31 to MCTS-32 on the same weights; every leg it taught lost strength; its targets lay 0.3% from the prior (INV:388-402) | refuted (M) |
| Mends of the value under TCS: value memory (V1, V2), value grounding (VG1-3), consistency and rollout labels, event heads (GBC), material labels for draws | better value targets for the search | V1 and V2 collapsed at 5 and 3 iterations; VG about -190; GBC's gradient about 1% of the value's; material labels took a late-game AUC from 0.88 to 0.60 (TA:82-99, 323-331; INV:404-442) | refuted on that stack (M); each Elo number there "is a verdict on the whole stack it ran in" (INV:664-667) |
| Own-trajectory distillation of the memory | the network relearns its own choices with its memory's history as it is in play | +88.6 ± 12.7, then +22.7 ± 4.4 (ST:264-265); no further round | done; saturated (M, `docs/README.md:62`) |
| Value-guided policy iteration with exact chance (PR) | critics grade alternatives, dice averaged out | step 1's critics failed the test they were built for (PR:258-316) | killed 2026-10-09 (M) |
| Turn planner on the CPU, in Rust | search over turns with a cheap evaluator | never built (`docs/archive/selfplay_algorithm_design_20261007.md`) | parked (A, PR:353-363) |
| Tilt towards the played action (RL) | the policy moves by each action's estimated advantage | never run | rejected before any run (A, RL:112-127) |
| Policy gradient with a full critic of the true state (PG) | AIVAT luck terms, cross-fitted critic, KL penalty | never built; its own guess was a million games or more (PG:14-27) | superseded |
| Near-tie coins | randomises near ties and reads the result | +0.0003 ± 0.0007 over 60,000 games (`docs/README.md:52`) | about zero (M); withdrawn (O, CD:259-265) |
| Policy-iteration rounds (2026-10-29 to 11-10) | result less luck columns and baseline; 15,000 to 20,000 games a round; one step sized by its KL, mostly on the heads | argmax +31.8 to +105.7 ± 3.2 over 18 rounds; sampling -415.2 ± 5.5 to -8.7 ± 3.1 (ST:373-391) | replaced by the simple loop (O, 2026-11-17) |
| **The simple loop** (2026-11-17 on) | section 0, item 1 | +39.2 to +195.6 sampling; flat over rounds 624 to 1024 | **in force** for step 7 |
| Teaching a network ten times larger from stored games | cross-entropy on the small network's moves, the result for the value | average of weights: +107.4, +113.1, +111.2 ± 12.9 at steps 8,000 to 10,000 (ST:26-33) | ends after step 15,000 (LN:4596) |

### 1.2 Credit: baselines, luck, value

| Method | Tried, and the result | Fate (ground) |
|---|---|---|
| Result less the side's own estimate (λ 1) | with the luck columns, the weight's mean square went 1 to 0.603 (TH:226-229) | in force 2026-11-17 to round 464 (O, "We're going for option 2", TH:248) |
| A fitted coefficient on the estimate | 0.70 to 0.78 in the rounds (TH:299-322) | dropped (O, 2026-11-17, "Approved. Drop it.", TH:324) |
| λ 0.99 a decision | matches +167.6 ± 6.1 against +152.5 ± 3.5: +15.1 ± 7.1, no control run (LP:379-398) | in force since round 465 (O, "Alright, do it.", LP:17) |
| λ under 0.99 a decision | mean squares computed only (VR:397-400) | not run: "Why not lower", the rise within a turn (A, LP:71-74) |
| λ that fades by the turn | computed: 0.38 of λ 1's mean square at 0.9 a turn, 0.23 at 0.8 (VR:356-358) | never run; the record says it "keeps none of" that rise (VR:471) |
| Seven luck columns | 0.603 to 0.542 (TH:228-229) | dropped: "still a material score inside the training signal" (O, 2026-11-12, TH:232-248) |
| Other side's latest estimate | 0.0140 ± 0.0002 off 0.5958: 1.59% of the luck-only weight (LB:119), 2.35% of what was left [C, mine] | "None enters": under a 5% bar priced in upkeep (A on an M, LB:126) |
| Other side's surprise at its own moves | 1.2% (S1:257) | same bar (S1:257-262) |
| Earlier own estimates, by turn, cubed | 0.01 to 0.68% (LB:100-130) | rejected (M) |
| Critics trained on results, to rank alternatives | within-position correlation 0.22 to 0.52, material 0.38; best selection gain +0.031 ± 0.019 against material's -0.010 ± 0.017 (PR:258-316) | killed (M) |
| Critic that sees the true state, as a baseline | held-out loss 0.4595 nats against 0.4740 on the player's own view (`docs/training_design_20261019/analysis/round5_challenge_lookahead.out:32-33`); never used as a baseline | dropped because critics "did not improve in ranking with data" (A, R5:8-10); a baseline does not need to rank |
| Forks: several playouts from one turn | at most 1.53 times, 1.19 at 8 forks (CD:161) | rejected (C on M) |
| Common random numbers | a median of 0 shared fights (CA:201-208) | dead (M) |
| Luck ledger as a label correction | ρ² 0.0305 and 0.0499, bar 0.05 (CA:176-178) | dead (M) |
| Exact-chance control variate on value targets | "Adopt in any training leg" (PP:170); a learned form priced at 2.0 to 3.9 times a game's forwards (R5:103-107) | never built (A) |
| Hindsight credit | mechanism rejected (O, 2026-08-17, BA:464-476) | measurement parked |
| Value on its own trunk, no value gradient into the policy | written as a rule in September (`docs/plan_20260904.md:166-168`) | half done: the loop detaches the trunk; the separate trunk was never built |
| Value head refitted once on the loop's games | proposed 2026-11-23 | "No. How about we continue with λ = 0.99?" (O, VR:372-373) |
| HL-Gauss, label smoothing | smoothing 0.02 in the old stack, never isolated (INV:550-553) | open |

### 1.3 Search and teachers

| Method | Tried, and the result | Fate (ground) |
|---|---|---|
| MCTS-32 in play | +321 ± 153 over the sampling seed, 10 games (BA:23-33); -124 ± 58 against argmax, 40 games (`docs/raw_argmax_control_20260904.md:31`) | not pursued (M); "No optimization conditioned on the MCTS loop" (O, 2026-09-05, CL:169) |
| One-step look-ahead on material | -8.7 ± 12.3 against `parity3` (`docs/lookahead_material_gate_prereg_20261009.md:86`) | no gain (M) |
| The same with gold and exposure | -8.7 ± 12.3 against `own1` (`docs/exposure_evaluator_prereg_20261012.md:88`) | no gain (M) |
| Exact-outcome override (XOD) | a form of it measured on a branch | parked (O, 2026-09-24, `docs/archive/README.md:89`) |
| Cheap turn graders | 0.22 to 0.53 against playout truth, bar 0.7 (`docs/turn_value_prereg_20260925.md:242-252`) | fail (M) |
| Rollouts from the mover's own view | -0.002 ± 0.018; on the true state +0.049 ± 0.017 a turn (`docs/rollout_regrade_prereg_20261012.md:94-97`) | no teacher built (M) |
| Rollouts in sampled worlds | +0.015 ± 0.015 (`docs/belief_worlds_prereg_20261012.md:144`) | no teacher built (M) |
| Plan tournament | built, never ran (INV:609-613) | quarantined |
| Search over hidden states (PIMC, ISMCTS) | never; "The belief model is the design decision" (`docs/hidden_information_20260926.md:95`) | open question (`BACKLOG.md:489-507`) |
| Learned abstractions, options | research only; OptionZero gate's result not found | battle regions parked (O, 2026-08-13, PA:164) |
| Hierarchies | none | weak evidence in the literature (LIT:61) |

### 1.4 Data and opponents

| Method | Tried, and the result | Fate |
|---|---|---|
| Past selves, 26 of 128 games, uniform | **in the loop since 2026-11-17**, never isolated. The loop holds level with its past selves: 51.1% ± 1.0 over 2,288 games, 49.4% ± 1.4 against ones 97 or more rounds older (OP:375-391) | in force (O, TH:568) |
| Opponent sampling in one leg, seed and past pins | "approved to note" 2026-08-27 (BA:216-220) | never run |
| League with prioritised opponents, exploiters, the imitation network as a permanent member | proposed (LS:131-136; BA:571-583) | never built |
| Best-response probe (how exploitable is it?) | suggested (R3:113) | never run; exploitability never read (R11:170) |
| Human mid-game starts | 20% of games on legs 2 to 5 of the old stack (INV:579-584) | never isolated; not in the loop |
| Starts from an archive of its own positions (Go-Exploit) | proposed twice (LS:65; SEED:74) | never tried |
| Small maps, fogless, drills | all off by default (`docs/techniques.md:1287-1296`) | never isolated |
| Replay buffer, 16 updates | old stack: "No replay-vs-one-pass strength comparison exists" (INV:564) | not in the loop |
| Several passes over fresh games (PPO, V-trace) | rejected by price (CD:41-45, 257; OPT:14-33) | never tried |
| Reanalysis of stored games | proposed (LS:165; `docs/plan_20260904.md:184-192`) | never built |
| Direction averaged over three rounds | exact +0.0189 ± 0.0091, first order +0.0172 ± 0.0051 in score a round (AU:1354) | ended with the rounds |

### 1.5 Regularisation, optimiser, averages

| Method | Tried, and the result | Fate (ground) |
|---|---|---|
| Human anchors | on the old legs | default off as "symptom control" (O, 2026-08-26, BA:13-22) |
| Step sized by its KL, tested on held-out games | the rounds | gone with them |
| Magnet towards a fixed or averaged policy | never; held in reserve in case claims missed (CD:116-123, 212-213) | open |
| Entropy bonus | never in an outcome loop since the first | "it is the user's to rule on and is not proposed" (TH:533-538); "not ruled on" (TH:571) |
| Two step sizes: heads by one scale, trunk by another | +88.2 ± 6.3 against +52.5 ± 6.2 for one scale: +35.8 Elo at 4.5 standard errors, sampling (TM:187-209, 253-260) | set aside: "Just use a single learning rate. Decomplicate things." (O, 2026-11-12, TH:210; kept 2026-11-21, OP:85) |
| SGD, reduced AdamW, Muon | "read alike" on the rounds' bench (ST:529) | (M) |
| SOAP, K-FAC, schedule-free | listed (OPT:39-55; `BACKLOG.md:301-305`) | not built |
| KL budgeted by kind of decision | moves took 69 to 90% of a step and returned little (AU:150-161) | never built; it is a patch by class |
| Average of the weights | teaching, 0.998: +102.6 ± 12.8 against +48.0 ± 12.4, +54.6 ± 17.8 (`training/metrics/ema_match_20261221/prereg.md:194-201`) | plays the teaching's matches; self-play starts from it; none inside self-play |
| Falling learning rate | never tested (`training/metrics/gap_levers_20261219/levers.md:229`) | open |
| Larger batch | critical batch 44.3 ± 6.4 games for the whole network, under an older label (TH:370) | open; "B under z - v_t is not read" (TH:379) |

### 1.6 Auxiliary predictions, memory, decode

| Method | Tried, and the result | Fate (ground) |
|---|---|---|
| Material-margin head | 4 to 6% of the old update, "a real trunk regularizer, not a dominant channel" (INV:529-535) | never isolated; detached by ruling ("telemetry-only", 2026-09-01, TA:317-318); removed |
| Moves-left head | 0.03% of the gradient (INV:533) | off |
| "Dies soon", "village flips soon" (GBC) | inert on that stack (INV:428-434) | refuted there (M) |
| Belief head (hidden enemies) | trained in imitation only; gets no gradient in the loop (SL:946) | open |
| Opponent's reply, ownership, survival | never (LS:153) | open |
| Auxiliary losses in the rounds | refused: a KL-limited step has no room (A, CD:135) | that step is gone |
| Memory | "The memory stays" (O, CL:158); its rework is the user's to design (`BACKLOG.md:156-172`) | in force |
| Recruit rule, decode offsets, tables beside the network | recruit rule +15.3 ± 1.8 (`docs/README.md:51`); knobs +1.7 ± 12.3 (`:58`); end_turn offset about +229 (ST:1705) | withdrawn, or frozen in the reference's decode (O, CL:70, 74) |

---

## 2. Judged promising, and never tried or tried in a setting that is gone

**What has changed since most verdicts were written**

| Argument in the record | Why it held | What is different now |
|---|---|---|
| "Outcome policy gradient cannot work" (SEED:73) | arithmetic of games per decision context | contradicted by the loop (M) |
| Auxiliary losses waste the step (CD:135) | the step was limited by its KL, and the value's gradient was 94 to 99% of the trunk's updates | no KL limit; the value's gradient no longer enters the trunk. A bounded share has never been tried |
| A pool game costs 3.41 times and trains one seat (CD:133) | box prices | here the backward pass is about 73 minutes of 96. By the trial round's times, a trained game-side costs 28 s in self-play and 34 s against a past self: 1.2 times [C, mine, from `wesnoth_runs/loop_trial_20261225/result.json`] |
| Corrections under 5% do not pay (LB:126) | upkeep; the small network; λ 1 | the cost is a few lines; at λ 0.99 the cut is 11%, and 17% on the larger network [N] |
| Critics do not rank, so no critic (R5:8-10) | they were to choose between actions; no memory; about 6,800 games; overfitted before one epoch | a baseline or a bootstrap needs no ranking |
| Reuse saves too little (CD:41-45) | reuse cost 0.67 of a game | still true for speed: play is a quarter of a round |
| Searches do not beat argmax (ST:1717) | the September network, 32 simulations, 40 games | no search has been measured on a network trained by the loop. October's turn-level tests used networks before `own2` |
| Rounds larger than 128 games are wasteful (TH:366-420) | B read under labels in force before 2026-11-17 | B was never read under today's weight |

**The ideas, with what has changed for each**

1. **Both sides' information in the value.** "the largest single-mechanism effect
   in the whole survey" of the literature (LIT:37), allowed by the seed
   (SEED:16), designed in rounds 1 to 4, dropped unbuilt. Changed: trace 4.1.
2. **λ under 0.99, or by the turn.** Computed, never run. Changed: the average of
   both sides halves the reason against it.
3. **A value network of its own.** A written rule in September, never built.
   Changed: the larger network's estimate now costs about 30% of the pace.
4. **Averages of the weights within self-play.** Looked at only by arithmetic:
   "an average of that loop's level stretch would play 11 to 25 Elo better than
   its last network. No match was played for that" (OG:164-166). Changed: the
   average won its match in the teaching.
5. **Several step sizes across the network.** Won its match, set aside for
   simplicity. Changed: the words of December 28 (my reading, section 3).
6. **Auxiliary predictions.** KataGo's ablation: without the ownership and score
   heads the same Elo takes 1.65 times as long, without the opponent's reply
   1.30 times (LIT:35; N-search:18). Changed: nothing here forbids a bounded
   share any more.
7. **Go-Exploit** (N-search:50), **prioritised past selves and exploiters**
   (N-star:40-41), **magnet** (OPT:76-90): never tried. Changed: the loop exists
   to test them on. Cycling, which two of them cure, has not been read (4.6).
8. **Several passes with importance weights.** RL:128-132 names them as part of
   what would make outcome learning worth its money here. Never tried.
9. **Critical batch under today's weight.** Never read. The user expects the
   round's size to be revised (TH:414-419).
10. **An exact or learned removal of the dice.** Never built. The bound I read
    today makes it weak (4.2).
11. **Search with a determinized root.** Waits for a belief model.

---

## 3. The owner's rulings that bind a new design

### 3.1 The words of December 28

"to improve training effectiveness and speed as much as possible. Consider how to
eke out every single inch of performance you can out of this machine, from the
high-level code to the compiled binaries; you can rewrite everything! Besides
improving the training that exists, also consider algorithmic improvements for
self-play - prefer principled, general solutions to ad hoc project-specific ones.
Keep up to date with the literature." (CL:141-146)

What `CLAUDE.md` itself draws from them (CL:147-151): small gains in speed count
again; "a change of the architecture that serves these goals needs no question";
"Each change is still measured, registered and recorded"; money, the reference
player, force-pushes and unmerged or tracked work still ask.

### 3.2 The rulings, and whether they are loosened

"Loosened" is my reading. No line of the record says it of a ruling below.

| Date | Ruling, quoted | Where | Now |
|---|---|---|---|
| 2026-10-19 | "Strength comes first" | CL:15 | binds |
| 2026-10-19, 10-21 | "nothing hand-set beside the network decides play or shapes its training signal"; "no decode-time rule, table or fitted head beside the network, no hand-placed prior bias, and no shaped reward or material score" | CL:17, 67-73 | binds; "prefer principled, general solutions" strengthens it |
| 2026-10-21 | "The player being trained samples from its policy." | CL:74; SEED:119 | binds |
| 2026-10-19 | "The network picks actions, never whole turns" | SEED:13 | binds |
| 2026-10-19 | "Components used only in training (a critic, a teacher, a grader) may see the full state." | SEED:16 | binds; it permits a critic with both views |
| 2026-10-20 | "That's fire-and-hope" (of runs without a diagnosis) | SEED:79 | binds, as Principle 1 |
| 2026-10-05, 10-09 | "The memory stays" | CL:158 | binds; the rework is the user's to design (`BACKLOG.md:156-172`) |
| 2026-10-06 | "Search distillation is out", and a new algorithm must handle "the reward's sparsity", "multi-step turns whose plans depend on dice rolled inside the turn", "the simulator's speed, without bottlenecking on the network" | CL:161-166 | binds |
| 2026-09-05 | "No optimization conditioned on the MCTS loop" | CL:169 | binds |
| 2026-11-12 | luck columns: "Do we need it? Isn't it supposed to be learned by the network rather than corrected by hand?", then "We're going for option 2" (the value estimate alone) | TH:216-248 | binds for hand-chosen columns |
| 2026-11-12, kept 11-21 | "Just use a single learning rate. Decomplicate things." | TH:210; OP:85 | **loosened**: its reason was simplicity |
| 2026-11-17 | no fitted coefficient on the estimate: "Approved. Drop it." | TH:324 | binds as the default. The plain average of 4.1 has no fitted number; a fitted one would break it |
| 2026-11-17 | "Let's go for batches of 128 games, with a note to revise this number in the future." | TH:414-419 | open by its own words |
| 2026-11-17 | "Let's do a whole-game version." (the memory's gradient) | TH:485 | binds as the default |
| 2026-11-17 | "Let's for a 80/20 mix of present/past play." | TH:568 | **loosened** as a setting; how the past opponent is drawn was never ruled on |
| 2026-11-12 | entropy bonus: "a hand-set term in the training signal, which Principle 3 excludes, so it is the user's to rule on" (the session's words; never answered) | TH:533-538, 571 | not loosened |
| 2026-11-23 | "No. How about we continue with λ = 0.99?" (to a refit of the value head), "Alright, do it." | VR:372-373; LP:17 | **loosened** as a setting |
| 2026-12-04 | larger network: "Taught on current games", "Desktop only" | OP:638-644 | binds |
| 2026-12-07, 12-08 | "I don't see why we would limit ourselves on training so."; "I said no limit!"; "Let's just train the network to be the best it can be!" | ST:809; LN:12, 336, 456 | binds: no cap, no target number |
| 2026-12-09 | teaching from the small network's probabilities: "No, let's keep things uncomplicated for now." | LN:5326 | **loosened** in tone; the record says not to propose it again |
| 2026-12-28 | "Plan for switching training to self-play earlier. When would be the ideal time?" | LN:4600 | step 15,000 is in force; on the win estimate "The session may still take it up by then, by a numbered departure" (LN:4641) |
| 2026-08-05 | material labels for draws "stay OFF" | BA:947 | binds |
| 2026-08-13 | "No aggression priors, ever." | `docs/archive/tcs_spec.md:284` | binds |
| 2026-08-17 | "random draw among the evaluated actions should not push their probability up." | `docs/archive/tcs_spec.md:382` | binds for any all-action or sampled-action update |
| 2026-08-17 | "NO fallback graders", "the only real solution is to fix the value head" | BA:319-326 | said of the old search's grader; it points the same way for the larger network's estimate |
| 2026-08-17 | "learned-or-exact": every quantity in training is exact or learned | BA:322 | binds |
| 2026-08-17 | revisit the luck compensator | BA:451-462 | open request, answered in part on 2026-11-12 |
| 2026-10-04 | "Imitation's remaining gains are parked" | CL:175 | binds |
| standing | a teacher must first win a PURE match; every strength claim is one; one factor at a time; proxies are "crash barriers, never verdicts" | CL:57-59, 157, 187 | binds |

---

## 4. The eleven traces

### 4.1 Value estimates that see both sides' information

- **Literature.** AlphaStar: 22% to 82% wins with the opponent's observations in
  the critic (LIT:37). COMA: +4 to +10 points, near nothing later
  (N-credit:76-77). The opponent's private view is a valid input to a baseline
  (N-credit:31). A critic that sees only the true state is unbiased at λ 1; under
  λ 1 it needs the histories too (PG:87-91, after Baisero and Amato).
- **Measured here, four times, always small as information:**
  1. true state against own view, critics of the policy's size: 0.4595 against
     0.4740 nats on held-out positions, 3% (2026-10-09; no standard error on
     file; none of these critics had a memory);
  2. the other side's latest estimate added to the player's: 2.35% of the
     remaining variance (2026-10-30, LB:119);
  3. the same on the loop's games, plain average: 2.38% at λ 1 [N];
  4. **on the larger network's own games: 3.5 ± 0.7% at λ 1** [N].
- **Why it is worth more than that here.** At λ under 1 the weight is a sum of
  the estimate's changes, and the average jumps less from decision to decision:
  1.4% of the larger network's decisions move it by more than 0.3, against 10.2%
  for its own estimate [N]. So at λ 0.99 the weight's mean square falls by 11%
  on the small network's games and by 17% on the larger's.
- **What stopped it.** The 5% bar (LB:126), and in October the design's loss of
  faith in critics that did not rank (R5:8-10). Neither holds for this use.
- **Rulings.** Allowed (SEED:16; `BACKLOG.md:499-501`). The choices of November
  were the network's own estimate, no hand-chosen column and no fitted
  coefficient. The plain average is two readings by the network itself with
  nothing fitted, so I read it as inside those choices.
- **Open.** (a) The plain average, now. (b) A value network with both sides'
  views and histories, trained on results. On the small network's games my
  readings bound its extra at a few percent of variance. On the larger's they do
  not, since its estimate is poor for another reason: no loss trains the row it
  is read from (VP:143-148). Lever 2 of section 6 is the cure for that.

### 4.2 Removing the dice's luck from the returns

- **Measured.** Material and terminal terms leave 0.940 (0.928 to 0.957) of a
  match result's variance, all seven columns 0.848
  (`docs/match_luck_prereg_20261019.md:270-292`). On top of the value estimate:
  0.603 to 0.542 (TH:228-229). Dropping them costs 10 to 20% more games [G,
  TH:242-244].
- **Ruled.** The columns are material chosen by hand, so they went (O,
  2026-11-12). The owner had asked on 2026-08-17 to revisit the compensator.
- **Never built.** The exact-chance control variate (PP:170): the value averaged
  over an attack's outcomes, less the value of the one that came. No hand-set
  term. Priced at 2.0 to 3.9 times a game's forwards.
- **New bound [N].** Of the squared change of the estimate from one own decision
  to the next, attacks hold 14.8 ± 0.1%, at 21.9% of the decisions. An attack
  moves the estimate by 0.0866 (root mean square); a move, which rolls nothing,
  by 0.0851. So most of what happens after an attack is not dice: at most 15% of
  the weight's noise could go this way, and about 1% if a move is the measure of
  what is left. **A weak lever today.** It grows if the estimate becomes sharp.

### 4.3 Estimates of every action's value

- **Never built.** A position has 662 to 677 legal actions
  (`docs/archive/selfplay_algorithm_design_20261007.md`).
- **Against it.** It needs a critic that ranks the actions of one position, and
  every critic tried here failed at that: corrected correlation 0.52 for the
  best, 0.38 for material, and more games did not help (PR:258-316). COMA's gain
  faded later (N-credit:77). Reading an action's worth to 0.05 takes about 100
  paired samples (N-credit:139).
- **Changed.** Those critics had no memory and few games. A value of both views
  trained on hundreds of thousands of games has not been tried for this.
- **Ruling to respect.** Evaluating an action must not raise its probability
  (`tcs_spec.md:382`).

### 4.4 Search or look-ahead inside a turn

- **Measured.** MCTS-32 on single actions: -124 ± 58 against argmax. TCS: about
  -200 against MCTS-32 (INV:392). One-step look-ahead: -8.7 ± 12.3 twice. No
  cheap grader passes 0.7; 8 playouts, reading 7 turns on, reach 0.532 ± 0.050
  (`docs/turn_value_prereg_20260925.md:252`).
- **The prize, where it was measured.** 7 of 60 positions have a turn better by
  0.25 or more (`docs/turn_gap_ref_prereg_20260921.md:148`). But choosing among
  five turns by rollouts brings "a few hundredths of a game result per turn",
  even seeing through the fog (`docs/belief_worlds_prereg_20261012.md:178`).
- **Conditions.** The three of CL:164-166, no distillation of `az_loop`'s search,
  and a belief model, since every search here reads the true state
  (`docs/hidden_information_20260926.md`).
- **Changed.** All of it was read on networks 200 Elo or more below today's best,
  none of them trained by the loop. That cuts both ways: a better policy leaves
  less for a search to find.

### 4.5 Starting games from stored positions

- **Tried once,** as 20% of games from human mid-game positions on the old legs;
  never isolated (INV:579-584).
- **Rejected as forks** (several playouts from one turn): at most 1.53 times, 1.19
  at eight (CD:161). That is variance reduction. Go-Exploit claims something
  else, more varied starts and more games finished a step: 0.593 to 0.643 against
  AlphaZero in Connect Four, 0.641 to 0.670 in 9x9 Go, at about twice the games a
  learning step (N-search:50).
- **Open.** Never tried in the loop. Here a stored start must carry both sides'
  memories, or replay the game to build them (my inference). Expected gain
  unknown: games are already varied by 21 maps, all faction pairs, fog and dice.

### 4.6 A league of past selves

- **In the loop since 2026-11-17** at 20%, uniform, one past self a round (O,
  TH:568). Never compared with none.
- **Is there cycling to cure?** None is read. The loop does not lose to its past:
  51.1% ± 1.0, and 49.4% ± 1.4 against the oldest (OP:375-391). The same numbers
  say that the flat stretch gained nothing on them.
- **Never tried.** Drawing opponents by how often they win, exploiters, the
  imitation network as a permanent member (LS:131-136). In AlphaStar's ablation
  prioritised draws mixed with self-play read 1540 against 1519 for self-play
  alone, but beat every past version 71% of the time against 46%; exploiters took
  the main agents from 1540 to 1693 and 1824 (N-star:40-41). The same notes warn
  that a short schedule leaves exploiters too weak to matter (N-star:188).

### 4.7 Regularising towards an average policy

- **Never tried in an outcome loop.** The rounds' design held it in reserve and
  left "a magnet or a pool" to the user (CD:116-123, 212-213; SC:717-740). The
  user took the pool.
- **For it.** Self-play without an anchor can cycle; a pull towards a fixed
  reference converges (OPT:76-90, CD:120-123).
- **Against it, now with a number.** An entropy bonus or a magnet towards a
  flatter policy pulls against the sharpening that the gradient still asks for at
  8.6 standard errors [N]. A magnet towards the network's own recent average does
  not have that fault, and acts much like averaging weights.
- **Ruling.** An entropy bonus waits for the user. A magnet's strength is one
  hand-set number of the same kind.

### 4.8 Population or best-response training

- Never built, never run. One suggestion of a probe: train a best response to the
  frozen network and read what it wins (R3:113). Exploitability is unknown
  (R11:170; SEED:75).
- On one desktop a second learner doubles the bill. As a measurement it could
  start from the network itself with only its heads free. I can name no gain.

### 4.9 Auxiliary predictions

- **Tried on the old stack only,** where the value's gradient ruled the trunk:
  margin head 4 to 6% of the update, moves-left 0.03%, event heads about 1%. None
  was isolated for strength (INV:428-434, 529-535).
- **By ruling** the margin and moves-left heads were made telemetry only
  (2026-09-01, TA:317-318). A prediction of the opponent's reply or of the final
  board is not a material score, but its share of the gradient is a hand-set
  number. Say so when proposing it.
- **The loop has a belief head that gets no gradient** (SL:946), and the larger
  network's too (LN:5122-5135). In imitation it learned: loss 0.0158 against
  0.0490 for the last-seen baseline (`BACKLOG.md:198-199`).
- **Targets the record found exact here:** village ownership, final gold and unit
  difference, the opponent's next decision, turns left, each unit's survival
  (N-search:166-171).
- **Why now.** The larger network's shared row carries little of who is winning,
  because no loss trains it (VP:28, 143-148). An auxiliary loss with a bounded
  share is a principled way to feed the trunk without the result's noise.

### 4.10 Reusing old games

- **Old stack:** 16 updates from a buffer, never compared with one pass
  (INV:560-565). Replaying values alone collapsed twice (INV:404-410).
- **The rounds:** rejected by price (CD:41-45). Averaging three rounds' directions
  gained +0.0189 ± 0.0091 in score a round, exact, and +0.0172 ± 0.0051 at first
  order (AU:1354): the one form of reuse with a reading.
- **The loop:** each game once. Momentum already averages about ten rounds.
- **What reuse can save here.** Play is 23 of about 96 minutes. A second pass
  over a round's games costs a whole pass (73). So reuse buys little speed; a
  cheaper backward pass does. For the value head alone it is nearly free (its
  input can be stored), and that head learns far too slowly at the policy's rate
  (VR:158-179).

### 4.11 Averaging weights in self-play

- **In the teaching:** +54.6 ± 17.8 Elo at step 7,000. Costs 1.4 to 1.5% of a step
  (ST:91-99).
- **In self-play:** the start is an average; within the loop there is none. The
  small loop's networks drift apart without levelling, 0.005 nats at 16 rounds,
  0.185 at 432 (OG:156-162), which is what noise that adds up looks like.
- **By arithmetic** an average of its level stretch plays 11 to 25 Elo better than
  its last network [G, OG:164-166].
- **The test is cheap and has not been run.** The networks of every 16th round
  from 624 to 1040 are on disk (`simple_loop/round_*/pi.pt`). A match of 800 games
  of the small network takes 13 minutes of the card
  (`simple_loop/runner.log:5187-5188`). Two matches read it to 9 Elo (OG:166).
- **A caution:** an average that plays the training games is no longer the policy
  whose gradient is taken. Use it as the network that is judged and handed over,
  not as the one that learns.

---

## 5. New readings made for this report (2026-12-28)

All from games already stored. One thread at idle priority, each script under
two minutes, nothing written but this file and the scripts. No network was run.

**The quantity.** At a game-side's decision t the side logged the estimate v.
"Other" is minus the other side's latest logged estimate before t. "Average" is
half their sum. All were fixed before the action was drawn, so at λ 1 any of
them is an unbiased baseline. Under λ 1 each carries its own estimate's errors.

### 5.1 The larger network's own games

`large_average.py` on the trial round of 2026-12-25 (102 self games, 52,138
decisions, the 0.998 average of step 9,000;
`wesnoth_runs/loop_trial_20261225/loop/round_0001/games_self`). Errors by drawing
games again.

| λ a decision | Weight's mean square, own | average | average over own |
|---|---|---|---|
| 1 | 0.5851 | 0.5646 | 0.965 ± 0.007 |
| **0.99 (planned)** | **0.1556** | **0.1290** | **0.829 ± 0.009** |
| 0.98 | 0.0937 | 0.0671 | 0.717 ± 0.012 |
| 0.95 | 0.0557 | 0.0306 | 0.550 ± 0.012 |

- The gradient's noise (variance) along four exact directions at 0.99, average
  over own: end_turn 0.838 ± 0.061, attack 0.978 ± 0.078, recruit 0.799 ± 0.073,
  inverse temperature 0.746 ± 0.066; their mean is 0.84. The signals are not
  resolved on 102 games.
- With coefficients fitted on the other half of the games the error at λ 1 falls
  by 8.5% (0.5851 to 0.5356). They add to 1.29 and 1.42: the larger network's
  estimates are too timid. Fitted numbers go against the ruling of 2026-11-17.
- The same on pause A's 16 games of step 4,000: 0.809 ± 0.025 at 0.99.

`pace_average.py` reads the record's own measure (`pace.py`: signal over the root
of the noise, the small network's estimate of the same positions being 1) on
pause A's 16 games:

| Estimate | Signal | Noise | Pace |
|---|---|---|---|
| the larger network's own | 0.748 | 1.359 | 0.641 ± 0.056 |
| **average of both sides** | 0.739 | 1.099 | **0.705 ± 0.057** (paired **+0.064 ± 0.011**) |
| average of its own and the small network's | 0.874 | 1.011 | 0.869 ± 0.032 |

The first row is the record's 0.64 ± 0.06 again (VP:185). The other side's
estimate answers an action only after that side has played. With that delay put
into the signal (`pace_lambda.py`) the gain is +0.048 ± 0.012. By the same script,
own to average: 0.705 to 0.781 at λ 0.98, 0.786 to 0.902 at 0.95. That model takes
the small network's estimate for the truth, so **it does not see bias and must
not choose λ**. The third row needs a second network and goes against the user's
choice of November (VP:475).

### 5.2 The small network's games: signal and noise by λ

`class_directions.py`, `class_directions_turn.py`, pooled by `pool_windows.py`:
rounds 1-80, 309-388, 609-688, 948-1027, 32,640 games, 16.7 million decisions.
The derivative of the result (-1 to 1) a game-side along an offset on one kind of
action's logits, or along the inverse temperature. Each cell: value (value over
its error).

| Weight | end_turn | recruit | inverse temperature |
|---|---|---|---|
| λ 1, own: **unbiased** | -0.0191 (3.7) | +0.0057 (1.1) | +0.364 (8.6) |
| λ 1, average: **unbiased** | -0.0197 (3.9) | +0.0069 (1.3) | +0.359 (8.6) |
| **0.99, own: today** | -0.0150 (5.2) | +0.0059 (2.0) | +0.334 (14.5) |
| 0.99, average | -0.0170 (6.1) | +0.0083 (2.9) | +0.323 (14.9) |
| 0.98, own | -0.0144 (6.3) | +0.0059 (2.5) | +0.316 (17.8) |
| 0.98, average | -0.0183 (8.6) | +0.0088 (4.2) | +0.296 (18.4) |
| 0.95, own | -0.0145 (8.1) | +0.0051 (3.1) | +0.297 (23.4) |
| 0.95, average | -0.0223 (14.1) | +0.0084 (6.1) | +0.253 (23.9) |
| 0.8 a turn, own | -0.0153 (6.5) | +0.0048 (1.8) | +0.299 (15.0) |
| 0.8 a turn, average | -0.0181 (8.0) | +0.0086 (3.5) | +0.308 (16.2) |
| 0.7 a turn, own | -0.0159 (7.8) | +0.0040 (1.8) | +0.278 (16.0) |
| 0.7 a turn, average | -0.0196 (10.3) | +0.0087 (4.2) | +0.291 (18.1) |

The attack offset is not resolved over the four windows (+0.001 ± 0.007,
unbiased).

What it says:
- **The average, at today's λ,** cuts the noise by 9 to 13% (variance). It changes
  the signal by -3.5 ± 2.1% along the temperature, and on end_turn towards the
  unbiased value. Over its noise the signal gains 3% along the temperature and
  19% along end_turn. On the small network that is a modest gain. On the larger
  one the cut is larger (5.1).
- **λ is the larger lever.** Along the temperature, 0.98 with the average is 1.27
  times today's signal over noise and 0.95 with it 1.65 times. The signal shrinks
  by 11% and 24%: credit lost.
- **One warning.** In rounds 1 to 80 alone the attack offset read +0.022 ± 0.015
  unbiased, but -0.011 ± 0.005 at 0.95 and -0.023 ± 0.004 at 0.9 with the side's
  own estimate: the wrong sign. The average halved that error. Attacks are where
  a low λ would mislead first.
- **Fading by the turn** has no clear advantage along the temperature: 0.7 a turn
  with the average is level with 0.98 a decision with it.
- These are four directions of a very large space, all about kinds of action.
  None says which hex or which target.

**The rise within a turn** (`turn_rise.py`), the record's reason against a lower
λ:

| Games | Own estimate over a side's own turn | Average |
|---|---|---|
| small network, rounds 1-20 | +0.012 ± 0.001 | +0.006 |
| rounds 309-328 | +0.040 ± 0.001 | +0.021 |
| rounds 609-628 | +0.045 ± 0.001 | +0.023 |
| rounds 948-967 | +0.060 ± 0.001 | +0.031 |
| **larger network, trial round** | **-0.050 ± 0.007** | -0.029 ± 0.003 |

The enemy's turn takes back about the same amount each time. The halving is
arithmetic: the other side's estimate stands still during one's own turn. The
small network's rise kept growing after λ 0.99 came in. The larger network's
estimate falls over its own turn: the opposite error.

### 5.3 The plateau

The derivative along the inverse temperature, unbiased, a game-side: +2.64 ± 0.08
for `own2` (S1:272), 1.36 ± 0.15 and 0.90 in the rounds (AU:1245, 1334), then +0.63
± 0.09 (loop rounds 1-80), +0.29 ± 0.09 (309-388), +0.20 ± 0.08 (609-688), +0.34 ±
0.08 (948-1027) [N]. It fell, and then stopped falling above zero. A tenth more
inverse temperature is worth about 0.036 in the result, 12 to 13 Elo, at first
order [C, 1 Elo being 0.00288 near even].

Along this best-resolved direction one round of 102 self games has a signal of
0.81 of its noise [C]. The other three read far less. One step is mostly luck.

### 5.4 Two smaller readings

- `td_shares.py`, rounds 978-1027: section 4.2's shares.
- `opp_estimate.py`, `opp_average.py`, rounds 928-1027 and 978-1027: fitted, the
  other side's estimate cuts the error at λ 1 by 2.65% (3.48% at a turn's first
  decision, where the own estimate is known to be low); unfitted, by 2.38%.

---

## 6. The levers this record leaves open, best first

What a better weight is worth: by the record's own accounting a round gains in
proportion to the rate and loses to luck by its square (OG:83-90; the square is an
assumption there, OG:167). At the best
rate the net gain then goes with the **square** of signal over noise [C, mine]:
1.10 times is +21%, 1.22 times +49%.

1. **The weight, before self-play's first round.**
   - (a) The average of both sides' logged estimates. Measured on the network and
     games it is for: pace +0.05 to +0.064 on 0.64. Work: `_weights` in
     `tools/pg_game_pass.py:341-344` needs the other side's `v` before each
     decision, which the game's record holds; tests; a numbered departure. In
     games against a past self the other side's estimate is that network's: still
     a valid baseline.
   - (b) With it, λ 0.98. Signal over noise 1.27 times today's along the
     temperature on the small network's games. Risk: bias. Watch attacks.
   - The larger network's self-play has no baseline yet, so what is chosen before
     round 1 breaks no comparison. One factor at a time argues for (a) in the
     first round and (b) as the first departure.
2. **A win estimate that learns.** From about 0.7 of the pace towards 1. Options,
   simplest first: the value head's own learning rate (it moves at 91% of Adam's
   limit and still lags, VR:158-179); several passes of the head on stored rows;
   a separate network of the small one's size with both sides' views and
   histories, trained on the loop's results (a pass of the small network took
   about 16 minutes a round, SL:757-758). The last was never put to the user in
   this form. It is learned, uses no material, and sees what SEED:16 allows.
3. **Averages of the weights,** as the network judged and handed over. First the
   26-minute test on the small loop's stored networks: 11 to 25 Elo forecast.
4. **Step sizes across the network.** +35.8 Elo measured for two scales over one,
   on one step. A principled form (SOAP, K-FAC, Fisher-scaled steps) rather than
   hand-set groups. It was set aside for simplicity.
5. **Less noise a step:** the critical batch under today's weight (never read),
   the round's size, a longer momentum (consecutive rounds' signals had a cosine
   of 0.95 ± 0.16, AU:240), a falling rate at the plateau.
6. **The odds as the value's target in the teaching.** +0.04 of pace (0 to +0.08)
   by VP:473; needs a stop by about step 12,100 or 14,100 (LN:4637-4641). Lever
   1(a) gives as much with no stop, so this matters less than it did. The run was
   at step 10,729 on the morning of December 28: at 95 s a step, 12,100 comes in
   about a day and a half, 14,100 in under four days [C].
7. **Auxiliary predictions with a bounded share of the trunk's gradient.**
8. **Who the past opponents are:** prioritised draws; one best-response probe.
9. **A magnet towards the network's own average,** only if cycling is read.
10. **Stored starts.**
11. **Reuse with importance weights:** at most the play's quarter of a round.
12. **Dice removed by learning:** about 1%, at most 15% of the noise today.
13. **Every action's value, or a search inside the turn,** after a value of both
    views has been shown to rank actions.

---

## 7. Ruled out

By the owner: shaped or material rewards and hand-chosen luck columns; rules or
fitted heads beside the network in play; training on argmax play; aggression
priors; distilling `az_loop`'s search; work conditioned on the MCTS loop;
dropping the memory; material labels for draws; the hindsight-credit mechanism as
proposed; rented compute without asking; any cap put in front of the user.

By measurement: common random numbers; the luck ledger; forks from one turn;
near-tie coins; one-step look-aheads on material and exposure; cheap turn graders;
October's critics for ranking actions; decode knobs; material as an input to the
value ("Do not re-run it", `docs/value_head_study_20260907.md:80`); SGD against
Muon against reduced AdamW as a lever; more simulations for MCTS (INV:380-386).

---

## 8. Not found, and not read in full

Not found:
- any run of Go-Exploit, prioritised opponents, exploiters, a magnet or an entropy
  term in the outcome loop, importance-weighted reuse, a critic of both histories
  as a baseline, auxiliary losses or averages inside the loop;
- a comparison of the loop with and without its past selves;
- the result of the OptionZero gate;
- a standard error for the true-state critic's advantage of 0.0145 nats;
- the critical batch under today's weight;
- any reading of exploitability, or of cycling as such;
- a λ = 1 control for the +15.1 ± 7.1 at λ 0.99.

Not read in full: `training_design_20261019`'s `build_contracts.md`, rounds 6 to 9
and most single proposals and critiques; `docs/archive/turn_proposer_design_20260905.md`
beyond line 140; the root-cause files of legs 3 to 5; the registrations of the
near-tie coins, the recruit rule and the parity memory (their results come from
the indexes).

A note for whoever tests a weight: the larger network's 102 self games of the
trial round trained nothing, but they are on disk with both sides' estimates.
With pause A's 16 they are the only full games it has played against itself with
both sides logged that I found.

---

## 9. The scripts

In `scripts/` beside this file, a folder that other agents of this workflow share:
only the ones below belong to this report. They read stored games and print.

| Script | Reads |
|---|---|
| `large_average.py FOLDER` | 5.1: both sides' estimates on any `games_self` folder. Run it again on self-play's first rounds |
| `pace_average.py`, `pace_lambda.py` | 5.1: the pace on pause A's 16 games |
| `class_directions.py A B`, `class_directions_turn.py A B`, `pool_windows.py` | 5.2 and 5.3 |
| `turn_rise.py FOLDER...` | the rise within a turn |
| `td_shares.py`, `opp_estimate.py`, `opp_average.py` | 4.2 and 5.4 |
| `check_quotes.py` | finds quoted phrases and their lines |
