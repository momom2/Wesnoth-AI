# Documents

Start with `status.md` (where the project stands), `CLAUDE.md` (the
instructions: principles, rulings, the code map, rules of work) and
`BACKLOG.md` (open items).
A dated document is a record of the day it names: its "Measured"
section holds the result, and a status line at its top says what
became of it when that changed later. `archive/` holds superseded plans,
leg records and runbooks (index in `archive/README.md`).

## Current references

| document | what it is |
|---|---|
| status.md | the project's state: the reference player and its lineage, the self-play rounds' results, the open questions, compute |
| work_plan_20261228.md | the order of the work while the user is away, from 2026-12-28: each piece, what it should bring, the test that tells |
| literature_20261228.md | what the literature says about this training, as of 2026-12-28, and what it does not support here |
| turn_selfplay_prereg_20261228.md | the small network's own games in the turn form, with a less noisy lesson: was it noise or size that held it at +195? (registered 2026-12-28) |
| natural_step_prereg_20261229.md | those games go on from round 32 with a natural-gradient step in Adam's place: does the loop gain more from the same games? (registered 2026-12-29) |
| small_main_prereg_20261229.md | the small network's next line: a natural step corrected by the policy's own curvature, decided games ended, 500 games a round, 1,000 since round 18 (registered 2026-12-29) |
| board_turn_prereg_20261229.md | both sides play the board from the same end: 16 of the 21 boards look the same from either end, and the network learns the two ends apart (registered 2026-12-29) |
| new_parts_prereg_20261229.md | what small parts that the small network lacks would bring (a table of distances, the hexes a unit can reach), read from their gradients over that line's games (registered 2026-12-29) |
| weights_by_kind_prereg_20261230.md | whether hexes, units and the rest, or the six factions, should each have weights of their own in the network's layers, and each hex of each map a vector of its own, read from the gradients of the small network's rounds 33 to 64 before anything is built (registered 2026-12-30) |
| small_quick_prereg_20261230.md | the small network's next line: the same lesson in rounds that should cost some 40% less a game, by a narrower network, a learning pass over drawn rows, 2,000 games a round and past selves in the turn form (registered 2026-12-30) |
| small_like_prereg_20261231.md | the small network's next line: other moves of the same unit, or other recruits, held against the one played by the judge that has learned from 32,000 games more, 500 games a round (registered 2026-12-31) |
| small_judged_prereg_20270101.md | the line after it: larger rounds, in which the judge proposes a direction, a match decides how far to go along it, and what games have settled is left out of later steps |
| light_player_prereg_20270101.md | a very small, very fast network plays games from which only the judge learns; whether such games teach it as well as the present player's |
| many_steps_prereg_20270101.md | whether the small network takes up more of the judge's advice in many small steps than in one natural step, from the same games |
| own_view_judge_prereg_20270101.md | a judge that sees only what its side sees: whether its word teaches the player better, and how much stronger a player is that asks it before it moves |
| turn_sequence_prereg_20261228.md | a side's turn read as one sequence, tested on the small network: its third form passes, +174.7 +- 13.9 Elo at 0.147 nats from the network it copies and 4.5 ms a decision (2026-12-28) |
| simple_loop_prereg_20261117.md | the simple loop's pre-registration (2026-11-17): what runs, what is measured, the numbers that decide, the kill criteria, and its departures |
| input_facts_prereg_20261125.md | the new inputs and the end of the attack from a distance, the simple loop's departure 10, switched in at round 545 |
| audit_fixes_prereg_20261125.md | three fixes from the blind-spot audit, and a fourth: the simple loop's departure 11, switched in at round 609 |
| large_network_prereg_20261204.md | a network ten times larger (2026-12-04): its steps, the teaching in legs of 1,000 steps, and their results |
| local_machine_use_20261029.md | the desktop as a compute source: its measurements and the rules of use |
| plan_20260904.md | the plan of 2026-09-04: engineering first (phase 1, closed), then search over turns (phase 2, superseded by the policy-iteration rounds); its standing rules still apply |
| wesnoth_rules.md | the engine rules the simulator follows, each with its source citation |
| design_constants.md | where the derived numerical constants come from |
| box_runbook.md | how a run goes on a rented box, from the checks before renting to the destroy, with the box library's quickstart |
| box_specs.md | the current box shape, the worksheet that derives it, and every throughput measurement |
| checkpoint_naming.md | the checkpoint naming scheme and the lineage of named checkpoints |
| new_machine.md | setting up a new development machine: credentials, the secret guard, Claude's state, the Rust core, Wesnoth, and the data that lived only on the first laptop |
| techniques.md | catalog of every learning technique the training system implements beyond bare REINFORCE, with its default and a code citation |
| corpus_v2_20260926.md | the corrected imitation corpus (version 2): what each correction changes, its measured reach, and the rebuild |
| hidden_information_20260926.md | every search and playout runs on the true state under fog: where, what it means for the turn-gap and turn-value verdicts, and the determinization the fix needs |
| refactor_plan_20260925.md | the refactor into one package per system: what is wrong now, the target layout, what a move must not break, the order of steps |
| refactor_inventory_20260925.md | the inventory the refactor plan rests on: the system map, dead code with evidence, structure problems (commit 90ff321) |

## Pre-registrations and their results

| document | result |
|---|---|
| own_games_rate_prereg_20261225.md | how large self-play's steps should be for the larger network: a reading of its choices and two matches set the learning rate before its own games start: 5e-6, half the small loop's (a push by twelve steps' luck cost 40 ± 16 Elo) |
| lambda_prereg_20261123.md | a weight with lambda = 0.99: the registered verdict cannot be read, as the inputs change at round 545; lambda stays 0.99; matches at rounds 480 to 544 read +139.8 to +179.2 |
| loop_pure_match_prereg_20261120.md | the simple loop's round 208 at the reference's decode: +152.2 +- 13.5 Elo over `own2`, +37.5 +- 15.0 over the start network (2.5 SE, under the registered 3), so no change is read (2026-11-20); a second match, of round 1040's network, reads +231.1 +- 15.1 (2026-12-16), nothing adopted |
| loop_head_to_head_prereg_20261216.md | one match between two of the simple loop's own networks (round 1024 against round 736), to tell a loop that stopped improving from a reference that stopped showing it: +30.4 +- 12.3 Elo (2026-12-16), 2.5 SE, no reading by its rule, and the same difference as the two networks' matches against the reference gave |
| value_reliability_prereg_20261120.md | how reliable the value estimate is: by the registered rule it does not pass, narrowly (first-third slope 0.771 +- 0.030 against 0.8 to 1.2), so no run at lambda under 1 was registered then (2026-11-20) |
| rca_games_prereg_20261119.md | the loop's network against Wesnoth's default AI: 91 of 94 finished games won (96.8% +- 1.8%), so the default AI is saturated as a yardstick; 6 games stopped (2026-11-19) |
| trunk_step_match_prereg_20261111.md | a larger full-network step read by matches: mix8 +88.2 +- 6.3 Elo over `own2t1` (the heads alone +34.6 +- 6.2); at the reference's decode +15.9 +- 6.1 |
| window_end_prereg_20261104.md | the autonomous window's end: round 16 confirmed on fresh seeds at +102.7 +- 3.2 Elo against `own2` (12,800 decisive games, 2026-11-08; recorded in archive/autonomy_20261029.md), and a T=1 tail |
| tail_local_prereg_20261102.md | the tail match at T=1: round 3's candidate reads +134.1 +- 3.3 Elo against `own2t1`, near the forecast +141.6 +- 8.1 (2026-11-03) |
| final_match_local_prereg_20261031.md | the autonomous window's final match against `own2`: round 3's candidate reads +31.8 +- 3.1 Elo (12,800 decisive games), the first self-play policy to beat a reference; adoption is the user's (2026-11-03) |
| stage_c_rounds_local_prereg_20261030.md | stage C and the policy-iteration rounds on the desktop: the plan, the kill criteria and the departures (1-41 on `main`); its matches are in the three documents above, and the line stopped after round 22 (status.md) |
| int8_linear_prereg_20261029.md | int8 linear layers on the RX 6600: speed passes (fp16 over int8 2.02) but the accuracy gate fails in both arms; rejected (2026-10-29) |
| selfplay_t1_local_prereg_20261028.md | stage 1 on the desktop, no training: `own2` at temperature 1 reads -415.2 +- 5.5 Elo against the reference at its decode; all five gates pass; 30,000 games, none capped (2026-10-29) |
| recruit_rule_l_prereg_20261021.md | match L, the capped recruit rule Bd in uncoined play: `own1` plus the rule beats `own1` by +15.3 +- 1.8 Elo, below the sealed window [+17.6, +31.5]; a partial link (2026-10-21) |
| near_tie_coins_prereg_20261020.md | near-tie coins: the attack's known answer (stage A) and batch 1 both pass; pooled mean label +0.0003 +- 0.0007 over 60,000 decisive games (2026-10-21) |
| own2_base_prereg_20261020.md | `own2` as the base, stage S0(b): `own2` reads +22.7 +- 4.4 Elo over `own1`, so `own2` is the base (2026-10-20) |
| match_luck_prereg_20261019.md | the dice's share of a match result at argmax: primary 0.940 (95% interval 0.928 to 0.957), negligible; the correction removes 6% of the variance (2026-10-19) |
| fp8_inference_prereg_20261019.md | fp8 products for self-play generation: the gate failed (3 of the 4 fp8 CUDA tests), so no speed arm or play check ran and fp8 stays off (2026-10-19) |
| trainer_acceptance_prereg_20261014.md | the trainer's faster options, accepted by holdout loss: B passes (794 against 279 positions a second) and becomes the real-run configuration; the others are not adopted (2026-10-14) |
| selfplay_rl_rounds_prereg_20261012.md | self-play RL in rounds with an advantage-tilted target: withdrawn 2026-10-12 before any code or box, after an independent review; kept as the record of why it is not run |
| decode_knobs_prereg_20261012.md | the reference's four decode knobs tuned against matches: flat; the winner kv15 reads +1.7 +- 12.3 Elo against `own1` over 800 decisive games (predicted +40); the decode stays `raw:t0+eo-1.5` (2026-10-12) |
| exposure_evaluator_prereg_20261012.md | a look-ahead player with the evaluator fixed for gold and exposure: neutral, -8.7 +- 12.3 Elo against `own1` over 800 decisive games (predicted +5) (2026-10-12) |
| belief_worlds_prereg_20261012.md | the rollout re-grade in belief worlds: an unresolved ceiling; TU - O2 is +0.015 +- 0.015 (predicted +0.040), so nothing is built on the decomposition (2026-10-12) |
| rollout_regrade_prereg_20261012.md | rollouts from the mover's own view re-grade the turn benchmark: fail, selection gain -0.002 +- 0.018 (predicted +0.030); no rollout teacher built (2026-10-12) |
| memory_own_round2_prereg_20261011.md | the memory trained on its own trajectories, round 2: saturated; `own2` against `own1` at 0 slots is -6.1 +- 12.3 Elo, no further round of this form (2026-10-12) |
| own_confirm_prereg_20261011.md | round 1 of the own-trajectories memory confirmed: tuned at 64 slots it beats `parity3` by +88.6 +- 12.7 Elo and is adopted as the reference `own1`; the 0-slot gain (+22.6 +- 12.3) misses its bar (2026-10-11) |
| memory_own_trajectories_prereg_20261011.md | the memory trained on its own trajectories, round 1: -4.3 +- 12.3 Elo at 64 slots and +37.4 +- 12.3 at 0 slots against `parity3` (2026-10-11) |
| lookahead_material_gate_prereg_20261009.md | a look-ahead player with a material evaluator against `parity3`: neutral, -8.7 +- 12.3 Elo over 800 decisive games (2026-10-09) |
| memory_in_play_parity3_prereg_20261009.md | why `parity3`'s memory costs strength in play: no hypothesis confirmed; a stronger end_turn offset recovers about 65 of the 105 Elo, a per-turn reset recovers nothing (2026-10-09) |
| parity3_baselines_prereg_20261008.md | `parity3`'s baselines in play: the memory costs `parity3` 105.5 +- 12.8 Elo (64 slots against 0); 16 slots play as 64 do (2026-10-09) |
| imitation_anneal_prereg_20261003.md | imitation training under the anneal rule: the candidate beats `parity2` by +82 +- 13 Elo (493-307 over 800 decisive games), pass (2026-10-04) |
| parity_memory_prereg_20260929.md | the parity-memory retrain: pass 1 killed (`obs8` +83 +- 13 Elo); pass 2 passes, +191 +- 14 Elo over `obs8`, though the memory costs 30 to 37 Elo in play (2026-10-02) |
| turn_value_prereg_20260925.md | the turn-ranking value function: every judged grader FAILS (linear 0.274, head 0.269, rollout 0.422 against a bar of 0.7), barrier passed (2026-09-26) |
| unit_vocab_retrain_prereg_20260925.md | `obs8`'s recipe with every unit type on its own embedding row; done inside the parity-memory retrain (2026-10-02; docs/archive/backlog_next_20261009.md) |
| observation_retrain_prereg_20260924.md | `obs8`, the recipe on the current observation, beat `terrain` +73 +- 13 Elo and is the reference since 2026-09-25 |
| time_of_day_prereg_20260922.md | not run alone: batched into the observation retrain |
| turn_gap_ref_prereg_20260921.md | the turn-level gap under the reference is RICH (7 of 60), and no forward-only pre-grader passes (2026-09-23) |
| serve_batch_prereg_20260920.md | the serve batch cap 64 is the default; 3,000 leaves per second per 4090 met (2026-09-21) |
| terrain_multi_hot_prereg_20260919.md | the terrain set: +44 +- 12 Elo over `relset`; `terrain` was the reference 2026-09-20 to 2026-09-25 |
| composed_levers_prereg_20260919.md | the terrain arm and the end_turn offset add: +263 +- 16 over `relset` at `raw:t0` |
| endturn_rule_prereg_20260919.md | end_turn at the actor level passed (+193 Elo); the offset -1.5 scored +229 and became the reference decode (2026-09-20) |
| endturn_offset_sweep_prereg_20260919.md | the offset curve peaks between -1.5 and -2.5 |
| continuous_generation_20260918.md | continuous generation (`--stream`) failed its rule by a hair; it stays opt-in |
| turn_gap_prereg_20260904.md | the turn-level gap under the seed is sparse (3 to 4 of 60 confirmed, 2026-09-05) |

## Studies and reviews (dated records)

| document | what it is |
|---|---|
| raw_argmax_control_20260904.md | the finding that set the reference frame: argmax beats sampling +412, and 32-evaluation search loses to argmax |
| archive/selfplay_redesign_20260904.md | the 20-agent panel's verdict on self-play designs; its XOD proposal was not built on `main` |
| gpu_forward_design_20260904.md | the GPU cost of one inference batch and the levers against it, priced at 1,270 tokens per leaf (the relevant-set basis runs about 320) |
| training_signal_panel_20260905.md | six proposers, three judges, seven kept proposals; test 1 (end_turn) ran 2026-09-19 |
| model_cost_study_20260905.md | plan step 1.4: tokens per leaf; the relevant-set basis adopted 2026-09-11 |
| value_head_study_20260907.md | the seed's value head against human outcomes, by game phase |
| data_contamination_20260908.md | the holdout contamination review, and the manifest split every tool now uses |
| literature_sparse_signal_20260921.md | literature survey: human data densifies the win-loss signal; its notes are in literature_notes/sparse_signal_20260921/ |
| archive/scenario_build_plan_20260922.md | the scenario builder checked against the game; done 2026-09-23 |
| rust_port_plan.md | the Rust port's plan (2026-08-30 to 2026-09-26): its rules, phases 1 to 14 and their status then; the port is done and the Rust core is the state of record |
| observation_parity_20260926.md | what the network observed against what a player sees, for `obs8`: the parity table, eight input gaps with their frequency in corpus games, two facts a player does not have; closed by the parity observation (2026-10-02) |
| parity_memory_design_20260929.md | the design of the parity-memory retrain: the user's rulings, what the network observes, the 64-slot memory, the belief head, training and serving |
| parity_memory_audit_20260929.md | the audit before the parity-memory retrain: the reviewers' findings with their dispositions, and the core's certification, clean on 14,376 of 14,376 replays (2026-10-01) |
| memory_everywhere_20261005.md | the plan that carries a side's memory into every place that runs the network: eight holes, all closed on 2026-10-05 (0.14.0) |
| test_trim_20261006.md | the test suite's trim: 52 tests deleted and 13 slimmed; 1,847 tests became 1,795 |
| selfplay_program_20261008.md | the self-play program, value-guided policy iteration with exact chance; its step 1 (a critic against material) was killed on 2026-10-09 |
| trainer_speed_20261013.md | the sequence trainer's speed, in four rounds: round 1 on a 4090 went from 249.6 to 709.9 positions a second; the options, their measurements and the rejected items |
| network_size_20261014.md | research on whether to grow the network before self-play: no at about a million games (15.6M parameters is in range) |
| selfplay_pg_design_20261015.md | a design for self-play policy gradient from game results, written for the user's decision; nothing built or run from it |
| training_design_20261019/current_design.md | the design the policy-iteration rounds followed (2026-10-29 to 2026-11-10): on-policy policy gradient, one certified step a round; superseded by the simple loop (2026-11-17) |
| stage1_local_handoff_20261029.md | the plan for handing the local stage 1's games to stage C: what stage C reads, what the local run leaves, the differences and the upload script |
| training_dynamics_audit_20261111.md | an audit of every mechanism between "learn from who won" and the training that ran |
| training_dynamics_theory_20261111.md | each training mechanism judged on theory, not measured; it names the loop theory would keep and records the user's rulings of 2026-11-12, which the simple loop follows |
| input_facts_design_20261124.md | the design for level, defence and fight numbers in the network's input; approved 2026-11-24, in the run from round 545 |
| blindspot_audit_20261125.md | the audit of what a player sees or orders that the network cannot: no input holds a wrong number; three large gaps (hexes with no token, the level-up choice, a weapon scored without its target) |

## Environment variables the code reads

Each is optional; the default is the behaviour with the variable unset.

| variable | default | effect |
|---|---|---|
| `WESNOTH_STRICT_WML` | unset | set, an unmodelled WML construct raises instead of warning (`wesnoth_ai/rules/scenario_cfg.py`, `tools/scenario_events.py`, `wesnoth_ai/rules/wml_state.py`, `tools/neutral_ai.py`) |
| `WESNOTH_GAME_RECORD_DIR` | unset | the default of `sim_self_play --game-record-dir` (else `training/game_records`); the test suite points it at a temporary directory |
| `WESNOTH_EXE` | the Steam install's `wesnoth.exe` | the Wesnoth executable for the live bridge, the engine oracles and the template builder (`wesnoth_ai/constants.py`) |
| `WESNOTH_ENUM_REFERENCE` | unset | 1 uses the reference legal-action enumerator instead of the vectorized one (`wesnoth_ai/action_sampler.py`) |
| `WESNOTH_CHECK_VIEWS` | unset | set (the test suite sets it), a state's view edited after it was bound to its core is refused instead of read (`wesnoth_ai/game_core.py`, `tools/wesnoth_sim.py`) |
| `WESNOTH_MINI_RANDOM_TOD` | unset | set, the fixed-time mini maps start at a random time of day (`wesnoth_ai/rules/scenario_pool.py`; `sim_self_play --mini-random-tod` sets it) |
| `WESNOTH_RUN_TAG` | the launch time | the run's provenance tag, which `sim_self_play` sets for every process it spawns (`tools/validation_exports.py`) |
| `WESNOTH_GRAPHED_DUMP` | unset | a directory where the graphed inference server saves a batch it failed on (`tools/inference_seam.py`) |
| `ELO_MOVES_LEFT_UTILITY` | 0 | the moves-left utility of a searched eval player (`tools/elo_eval_game.py`) |
| `SIM_FORK_GUARD` | unset | 1 asserts that each search leaves the caller's live state unchanged, at two state hashes per search (`tools/mcts.py`) |
| `WAI_TORCH_THREADS` | 4 | torch threads of `sim_self_play` on CPU when `--torch-threads` is not given |
| `WAI_STREAM_GET_TIMEOUT` | 60 | seconds an imitation encode-worker read waits before checking for dead workers (`tools/supervised_train.py`) |

The desktop's runners need `HIP_VISIBLE_DEVICES` (the card's index,
`scripts/local_machine.py`, `require_visible_gpu`), and set
`AMD_SERIALIZE_KERNEL=3` themselves for the tools that run serialized,
or `AMD_SERIALIZE_COPY=3` in its place for a tool whose command carries
`--wait-copies-only`, or `PAL_DISABLE_SDMA=1` in its place for one whose
command carries `--copies-in-queue` (`tool_env`; the run's legs use the
mode since departure 16, `docs/large_network_prereg_20261204.md`,
item 16), so none is set by hand
for a runner.

The box scripts read the Hugging Face settings (`HF_TOKEN`, `HF_REPO`,
`HF_PREFIX`, `HF_EXTRA_FILES` and the `HF_UPLOAD_*` limits of
`scripts/hf_upload_loop.py`) and Vast's `CONTAINER_ID` and
`CONTAINER_API_KEY`, with which a box stops its own instance.
`WESNOTH_SRC` and `WESNOTH_PATH` are Python constants, not
environment variables: the data tree's path (`wesnoth_ai/rules/scenarios.py`,
`wesnoth_ai/rules/scenario_cfg.py`) and the executable's path, which
`WESNOTH_EXE` overrides (`wesnoth_ai/constants.py`).
