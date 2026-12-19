# The players' KL to teacher-level networks (2026-12-19)

A measurement for the larger network's teaching
(`docs/large_network_prereg_20261204.md`). It asks whether one network as
strong as the teachers could itself read the KL that the forecast of 11:10
put at the teachers' level. Information only: nothing here changes the run
or ends the teaching.

## Summary

**A network as strong as the teachers reads a KL of about 0.09 on the
teaching's probe. The forecast placed the teachers' level at 0.48. The
student reads 0.83 at step 4,000.** The question's premise was that the
players are many networks that disagree with each other, so even a single
teacher-level network might read near or above 0.48. It does not: their
disagreement costs about a tenth of a nat a decision, not half.

- **K_teacher**, the registered number, is the mean probe KL of the 8
  stored simple-loop networks of rounds 736 to 1040. It reads **0.090 ±
  0.021** (error clustered by game), and the 8 range from 0.060 to 0.107.
  All 10 small networks read, rounds 608 to 1040, lie between 0.056 and
  0.107. Their matches lie between +161.7 and +209.6.
- **The student** (the teaching's `legs/step_004000/pi.pt`) reads 0.829.
  On the same decisions it sits 0.72 to 0.77 above every small network.
- **What it does to the forecast.**
  - The forecast's straight map from the KL to the match cannot reach down
    to the teachers. Fitted on the probe's scale, it would put a network at
    KL 0.09 at +470 Elo, but the teachers there play +171 to +210. So the
    map bends somewhere between 0.83 and 0.09. These readings do not say
    where.
  - The forecast's floor of about 0.70 is not explained by the players'
    disagreement. If that floor is real, it belongs to the student or to
    the teaching. The forecast's caution that the teaching may flatten
    below its teachers is neither confirmed nor refuted. Only this one way
    out of it is closed.

The detail follows: the question, the method with its citations, every
reading with its source and time, the sanity check, the verification, the
forecast, what this does not show, the conduct, the files, and the entry
for the prereg's log.

## 1. The question

- **The setup.** The larger network (160M parameters) is taught on the
  stored games of the simple loop's rounds 609 to 1027. Each decision's
  target is the action the network that played it sampled from its
  policy at temperature 1: one sample of that policy, not the policy
  itself (`tools/pg_teach.py`'s docstring).
- **The probe.** It reads `teacher_kl`, the mean KL from those players to
  the student, on 8 held-out games (15 game-sides, 4,956 decisions). It
  read 0.829 at step 4,000 and 0.74 to 0.92 since then (`probe.jsonl`; 0.742
  at step 4,800, 18:42; `k3_record.txt` §6).
- **The forecast** (the prereg's entry "2026-12-19, 11:10", and
  `training/metrics/forecast_20261219/`) maps the student's KL on its
  step games to its leg matches: Elo = 560.5 − 754.9 × KL. It puts the
  teachers' level, +195.6, at KL 0.483. Its exponential floor (0.700 ±
  0.017) and its slope-decay floor (0.63) both lie above that, so on those
  curves the student never reaches its teachers.
- **The premise this tests.** That extrapolation assumes a teacher-level
  network would itself read about 0.48. But the players are 8 different
  networks spread over rounds 678 to 1000. If they disagree enough, no
  single network can match them all, and a teacher-level network's own KL
  could be far above 0.48.
- **What is measured.** The KL from the probe's players to teacher-level
  networks, read with the teaching's own probe machinery, so the number
  compares directly with `probe.jsonl`'s `teacher_kl`.

## 2. Method

### How the probe reads `teacher_kl` (main at df0ea15e)

- **Which games.** `Teaching.__init__` sorts the game names, shuffles them
  with the run's seed (20261204), and holds out the first 8 as the probe
  (`tools/pg_teach.py:323-325`).
  - The probe's pass is `self._pass(self.probe_games, "probe", 0)`, with
    its groups shuffled by the seed "probe" (`pg_teach.py:579`, `:461`,
    `:245`).
  - It uses the run's `config.json`: streams 4, group_decisions 2600,
    slots 64, packed.
- **The readings.** `TeachPass.read` runs `_forward_group` over every
  group, forward only, with recompute off (`pg_teach.py:260-276`).
  `step_readings` then gives `teacher_kl = sums[2] / n` and `policy_ce =
  (loss − sums[4]) / n` (`pg_teach.py:222-231`).
- **Which sides.** `TeachPass._sides` keeps only the sides played by each
  round's own network (`pg_teach.py:247-255`; `own_sides`,
  `tools/pg_game_pass.py:196`). Every decision has weight 1.
  - The probe's games hold 16 game-sides. Side 2 of game_s0802_p0304
    (232 decisions) was played by round 304's network and is not read.
    That is why the probe replays 5,188 decisions and reads 4,956.
- **One decision.** In `GamePass._step`, `diff = logged − lp`
  (`pg_game_pass.py:329`) and `sums[2] += diff.sum()` (`:228`).
  - `logged` is the record's `logp`: the log of the sampled action's prior
    over the legal mass, under the player's masks (`pg_game_pass.py:356`;
    `wesnoth_ai/pg_records.py:49`).
  - `lp` is the reading network's masked joint log probability of that
    action. The masks are rebuilt from the replay (`core_packed_masks(raw)`,
    `tools/pg_positions.py:252`).
  - The players sampled at temperature 1 with no offset
    (`SELF_PLAY_PROCEDURE = "raw:t1"`, `pg_positions.py:328`). So the mean
    of `diff` is an unbiased estimate of KL(player ‖ network), in nats a
    decision. Single values can be negative.
- **The players** of the 8 probe games are the output networks of rounds
  678, 696, 757, 758, 797, 802, 979 and 1000 (`k1_plan.json`). None of them
  is stored. The nearest stored checkpoints are 2 to 8 rounds away.

### What this folder does

- **`k1_read.py`** builds that same probe pass from the run's
  `config.json`. It uses the same games (it holds their digest against the
  run's), the same groups in the same order, and the same `_forward_group`
  and `step_readings`. Any checkpoint can stand in the student's place.
  - Its additions are each game-side's KL, each action kind's KL, and each
    decision's difference (`k1_rows/probe_<net>.json`).
  - It runs on the CPU in float32. The run reads on the card under float16
    autocast, which the pass turns on only on CUDA
    (`pg_game_pass.py:286`).
- **Every network can be read.**
  - `network_of` builds the encoder and the model from the checkpoint's own
    `unit_row_version`, `weapon_target` and `attention_distance`
    (`tools/pg_pass.py:161-172`).
  - The replay encodes each position with the reading network's unit rows
    (`pg_game_pass.py:284`).
  - Rounds 608 to 1024 are observation epoch 14 (unit rows 2). Rounds 1039
    and 1040 and the student are epoch 15 (unit rows 3); the student alone
    has the distance term (`readings.jsonl`'s `observation_epoch`,
    `unit_row_version`, `attention_distance`).
  - The replay checks each record's turn and final fingerprints
    (`verify=True`, `tools/pg_positions.py:176-195` and `:232`;
    `tools/game_record.py:446-455` raises `RecordMismatch`). A divergence
    of the simulator from the game as played would stop the reading. Every
    reading replayed all 5,188 decisions.
- **`k1_pair.py`** gives the exact KL between two networks on the probe's
  4,956 decisions.
  - It reads network A, keeps its law at every time step, then reads B and
    lays A's law on B's masks.
  - It sums by the chain rule over actor, type, target and the weapon read
    at each attack target. This follows `wesnoth_ai/pg_loss.py`'s
    `legal_kl_laws` (`:297`), with the weapon read as
    `wesnoth_ai/model_output.py`'s `weapon_logits_for` reads it (`:330`).
  - It also gives each law's entropy. Each network's probe row comes from
    the same pass.
- **The registration** (`k1_prereg.md`) was written at 14:51 (the file's
  time; its text says 14:52), while the sanity reading ran and before any
  small network's probe reading.
  - It came after the one-game timing reads of 14:32 to 14:43
    (`checks.jsonl`). On game s0678, those read s1024 at 0.159, s1040 at
    0.171 and the student at 0.745, so the registration was written with
    that hint in view.
  - It fixed what is measured, a sanity bar (0.005 nats), and how the
    outcome is read: K_teacher at or below about 0.5 means the floor is
    not the players' mixture, and at or above about 0.70 means it is.

## 3. The readings

Each row comes from `readings.jsonl`: the whole probe, on the CPU in
float32, at Idle priority on 4 threads. "Done" is the row's time on
2026-12-19. "Strength" is the network's own match: the candidate at
`raw:t1` against own2 at `raw:t0+eo-1.5`, fp16, 800 decisive games, from
`wesnoth_runs/simple_loop/matches/step_NNNN/result.json` and the
teaching's `legs.json`. The ± on `teacher_kl` is a standard error
clustered by the 8 games. "Sides" is the spread of the 15 game-sides' KL.
"Student − net" is leg4000's KL minus the network's, on the same
decisions, also clustered. The numbers come from `k1_table.txt`; "read by,
done, wall s" from `readings.jsonl`.

| net | strength | teacher_kl | policy_ce | sides min / median / max | student − net | read by, done, wall s |
|---|---|---|---|---|---|---|
| s1040 | +209.6 ± 14.6 | 0.1071 ± 0.0281 | 0.8492 | 0.008 / 0.114 / 0.221 | 0.722 ± 0.059 | k1_read, 16:00, 433 |
| s1039 | none | 0.1056 ± 0.0276 | 0.8477 | 0.008 / 0.113 / 0.217 | 0.723 ± 0.059 | k1_read, 16:24, 1,442 (960 of them waiting on the guard) |
| s1024 | +203.5 ± 14.4 | 0.0973 ± 0.0244 | 0.8394 | 0.008 / 0.092 / 0.195 | 0.731 ± 0.058 | k1_read, 16:31, 447 |
| s0992 | +197.6 ± 14.3 | 0.1056 ± 0.0309 | 0.8477 | −0.006 / 0.064 / 0.233 | 0.723 ± 0.057 | k1_pair, 17:35, 452 |
| s0960 | +181.4 ± 14.0 | 0.0934 ± 0.0292 | 0.8354 | 0.005 / 0.042 / 0.243 | 0.735 ± 0.065 | k1_pair, 17:05, 458 |
| s0864 | +190.6 ± 14.2 | 0.0803 ± 0.0192 | 0.8224 | 0.015 / 0.067 / 0.167 | 0.748 ± 0.065 | k1_pair, 17:12, 463 |
| s0800 | +178.1 ± 13.9 | 0.0601 ± 0.0190 | 0.8022 | −0.002 / 0.051 / 0.165 | 0.769 ± 0.077 | k1_pair, 17:43, 444 |
| s0736 | +171.4 ± 13.8 | 0.0698 ± 0.0187 | 0.8119 | 0.000 / 0.082 / 0.165 | 0.759 ± 0.086 | k1_pair, 17:20, 459 |
| s0672 | +199.9 ± 14.4 | 0.0561 ± 0.0164 | 0.7982 | 0.002 / 0.056 / 0.218 | 0.773 ± 0.077 | k1_pair, 17:50, 455 |
| s0608 | +161.7 ± 13.6 | 0.0984 ± 0.0157 | 0.8404 | 0.016 / 0.104 / 0.248 | 0.730 ± 0.075 | k1_pair, 17:28, 463 |
| leg3000 | −97.9 ± 12.8 | 0.9817 ± 0.0808 | 1.7238 | 0.553 / 0.906 / 1.332 | −0.153 ± 0.022 | k1_pair, 18:55, 3,894 |
| leg4000 | −31.3 ± 12.3 | 0.8287 ± 0.0714 | 1.5707 | 0.480 / 0.799 / 1.099 | none | k1_read `--sanity`, 15:50, 3,926 |

- **The code used.** Each row's `code` is main's HEAD when the row was
  written: 18114ac8 (leg4000, s1040), 6c479e0e (s1039 to s0672) or
  df0ea15e (leg3000).
  - From 3058976c to df0ea15e, nothing under `tools`, `wesnoth_ai`,
    `rust`, `scripts` or `configs` changed except
    `wesnoth_ai/__init__.py`'s version (`git diff --stat`).
  - From the run's pin (554355c3) to df0ea15e, `tools/pg_teach.py` gained
    the averages of the weights, with no change to `TeachPass`,
    `round_games`, `step_readings` or the probe pass's construction (now
    `_held_out`, `pg_teach.py:573-580`).
  - The core is at phase 44 throughout.
- **Matches across epochs.** s0608 to s1024's matches are epoch 14;
  s1040's and the legs' are epoch 15. Elo does not chain across epochs.
  The loop's series level, +195.6, carries over the input change (below).
- **The student's earlier legs.** These are not read here. `probe.jsonl`
  read 1.8336 at step 1,000 and 1.2093 at step 2,000, on the card.
- **K_teacher** (`k1_sum.txt`, `k3_record.txt` §3):
  - **Rounds 736 to 1040, the registered span:** 8 networks, mean
    **0.0899**, sd 0.0179, from 0.0601 (s0800) to 0.1071 (s1040). The
    mean's error, clustered by game on the per-decision mean over the 8
    networks, is ± 0.0214: the networks share the 8 games, so their errors
    move together. Their matches run +171.4 to +209.6 (7 of the 8 have
    one; s1039 has none).
  - **Rounds 736 to 1024 (the epoch-14 part):** 6 networks, mean 0.0844,
    sd 0.0174, ± 0.0196. Their matches run +171.4 to +203.5.
- **By action kind** (`k3_record.txt` §4; decisions: move 3,089, attack
  1,135, recruit 397, end_turn 335). The student is far above every small
  network except on end_turn:

  | kind | leg4000 | leg3000 | rounds 736-1040 |
  |---|---|---|---|
  | move | 1.120 | 1.271 | 0.074 to 0.141 |
  | recruit | 0.756 | 1.009 | 0.026 to 0.239 |
  | attack | 0.250 | 0.312 | −0.003 to 0.040 |
  | end_turn | 0.193 | 0.551 | −0.024 to 0.195 |

  On end_turn, leg4000's 0.193 lies inside the teachers' range, at its
  top, beside s1039 and s1040 (0.190, 0.195). Most epoch-14 networks read
  far less there: s0736 −0.024, s0608 0.004, s0960 0.034, s0672 0.035,
  s0800 0.043.
- **The exact KL between networks** (`pairs.jsonl`, `k1_table.txt`,
  `k3_record.txt` §5). KL(s1040 ‖ B) / KL(B ‖ s1040), in nats a decision,
  on the 4,956 decisions, with each network's entropy H:

  | B | rounds from 1040 | KL(s1040 ‖ B) | KL(B ‖ s1040) | H(B) | done |
  |---|---|---|---|---|---|
  | s1039 | 1 | 0.00003 | 0.00003 | 0.747 | 16:49 |
  | s1024 | 16 | 0.0051 | 0.0051 | 0.757 | 16:57 |
  | s0992 | 48 | 0.027 | 0.026 | 0.772 | 17:35 |
  | s0960 | 80 | 0.048 | 0.044 | 0.746 | 17:05 |
  | s0864 | 176 | 0.065 | 0.060 | 0.782 | 17:12 |
  | s0800 | 240 | 0.089 | 0.079 | 0.722 | 17:43 |
  | s0672 | 368 | 0.132 | 0.127 | 0.774 | 17:50 |
  | s0736 | 304 | 0.176 | 0.135 | 0.671 | 17:20 |
  | s0608 | 432 | 0.181 | 0.189 | 0.808 | 17:28 |
  | leg3000 | – | 0.973 | 2.674 | 1.754 | 18:55 |
  | leg4000 | – | 0.822 | 2.029 | 1.545 | 20:16 |

  - **Entropies.** s1040's own H is 0.747, and the players' logged H is
    0.724. The student's law is about twice as spread as any small
    network's.
  - **Checks over the 11 rows** (54,516 decisions): each law's mass is 1
    within 6.0e-7. The logged action's log probability from the factors
    matches the pass's own within 9.5e-7. No time step had masks that
    differed between the two passes.
  - **Distance.** Two networks a round apart barely differ. Equally strong
    networks far apart differ much more: s0672 (+199.9) against s1040
    (+209.6) reads 0.13.
- **Rounds apart.** Each game-side's KL grows with the rounds between the
  reading network and the player, on both sides of the player
  (`k1_table.txt`, the lag curve):

  | lag | KL |
  |---|---|
  | −400 to −201 | 0.119 |
  | −200 to −101 | 0.092 |
  | −100 to −1 | 0.030 |
  | 0 to +100 | 0.039 |
  | +101 to +200 | 0.092 |
  | +201 to +300 | 0.110 |
  | +301 to +400 | 0.174 |

  The bins hold different game-sides. The far negative lags are early
  networks reading the late players' easier games, and the far positive
  ones are late networks reading the early players' harder games
  (`k2_rows.txt`, per game-side difficulty: 0.029 to 0.159). So the
  curve's symmetry is partly the games' difficulty.

  The matched test compares like with like: the same game-side, read by a
  network before its player and by one after it, at lags within 40 rounds
  of each other (`k2_rows.txt`). Over 29 pairs, after − before is −0.002
  (+0.007 weighted by decisions), and the later network reads lower in 12
  of 29. Having been trained on a probe game, as the later networks were,
  does not lower a teacher's KL on it.

## 4. The sanity check: PASS

leg4000 read here was set against `probe.jsonl`'s step-4,000 row, which
the run read on the card in float16 on 2026-12-18 at 17:19. The bar,
registered before the reading ended, was 0.005 nats (`k3_record.txt` §1).

| | game-sides | decisions | teacher_kl | policy_ce | value_ce |
|---|---|---|---|---|---|
| leg4000, CPU float32 (15:50) | 15 | 4,956 | 0.82865 | 1.57072 | 0.43813 |
| `probe.jsonl`, step 4,000 | 15 | 4,956 | 0.82860 | 1.57066 | 0.43812 |
| difference | | | +5.8e-5 | +5.8e-5 | +6.0e-6 |

- **leg3000.** Read later, against the run's step-3,000 row (2026-12-17
  08:28): +4.3e-5 on `teacher_kl`, +4.2e-5 on `policy_ce`.
- **Each network on its own game** (`checks.jsonl`, 14:38). A network
  reading a game it played itself should read a KL of about 0. s1024 on a
  game of round 1025 (551 decisions) read a mean difference of 2.0e-4,
  half mean square 4.6e-6, largest 0.035. s1039 on a game of round 1040
  (332 decisions) read −1.5e-4, 6.2e-6 and 0.026.
- **Grouping.** s1040's one-game reading of game s0678 (14:43) equals its
  side values in the full probe, so how the games are grouped does not
  matter.

## 5. The verification

A second session checked the readings; its independent re-run ran at
20:24 to 20:26. Its findings were then fixed here.

- **The code, line by line.** `k1_read.py` was set against the teaching's
  probe. It uses the same games (sorted, shuffled by the seed, the first
  8), the same pass settings and group order, the same sides (15; the
  past-self side left out), weight 1, recompute off, the same sums and
  `step_readings`. The only difference is the device.
- **An independent re-run.** `k2_redo.py` chooses the probe's games again
  and calls the unmodified `TeachPass.read`. Its only override is a guard
  check at each time step. Source: `k2_redo.jsonl`, `k3_record.txt` §8.
  - s0800 on game s0696 (1,309 decisions, 20:24 to 20:26):
    `teacher_kl` 0.106698. k1's rows read the same within 1.7e-7, and the
    logged log probabilities agree within 5.0e-8.
  - `teacher_kl − policy_ce − mean logged logp` is −1.0e-6, so the
    reading is KL(player ‖ network).
  - The script's own field for that identity had the wrong sign
    (`kl_minus_ce_plus_logp`, which equals twice the mean logged logp).
    The slip was in the check, not the reading. It is fixed
    (`kl_minus_ce_minus_logp`, not re-run), and §8 recomputes it from the
    stored values.
  - s1040 on game s0979 (348 decisions, 20:37, after the move of the paths
    below): 0.052664, within 2.4e-7 of k1's rows; identity −5.5e-8.
- **The CPU repeats itself exactly.** s1040 was read 12 times in separate
  processes, and s1039, s1024 and leg4000 twice each. All 14 repeats equal
  the first reading to the bit (`k3_record.txt` §2).
- **The arithmetic.** Recomputed from the per-decision rows in
  `k2_rows.py`, with no torch. Every KL, every clustered error and every
  paired difference matches within 1e-9. The probe-scale map and the
  probe/window ratios match too.
- **Matches.** Each figure was checked against its `result.json` or
  `legs.json`: all are `raw:t1` against `raw:t0+eo-1.5`, fp16, 800
  decisive games.
  - s0672's +199.9 equals the switch match's to every digit because both
    won 608 of 800.
  - `match_s1040_pure` (+231.1) plays the candidate at the reference's
    decode, so it is not comparable and not used.

**What the verification found, and what was done:**

1. **K_teacher's span had departed from the registration.**
   `k1_prereg.md` registers rounds 736 to 1040, but the first report used
   736 to 1024 (0.0844). The registered figure, 0.0899, is now the one
   reported; 736 to 1024 is given as the secondary reading. `k1_sum.py`
   prints both.
2. **The teachers' level is +195.6, not +204.8.** The first report took
   the two epoch-15 matches (+199.9, +209.6; mean +204.8) as the
   leg-comparable teacher figure. The record says otherwise.
   - The result of 2026-12-08 found them 0.9 standard errors above the
     series: "the series carries over: the level is +195.6"
     (`docs/simple_loop_prereg_20261117.md:503-506`).
   - The forecast's entry of 2026-12-18 16:00 took +195.6, "not the +204.8
     of rounds 1028 to 1040" (`docs/large_network_prereg_20261204.md:5036-5040`).
   - The KL verdict does not move.
3. **The lag curve was confounded** by which games fall in each bin. The
   matched test now carries the claim (§3).
4. **"end_turn is the only kind where the student is as close as the
   teachers" held only against s1039 and s1040.** It is restated in §3.
5. **Nits.**
   - The mass check is within 6.0e-7, not 5e-7 (pair s0672).
   - The networks in K_teacher's span play +171.4 to +209.6. The first
     report's "+162 to +210" included s0608, which lies outside the span.
   - The run's slowdown is weaker than first stated (§8).
   - `k2_rows.py` printed "11 small networks" for 10.

## 6. What it says about the forecast

- **Where a teacher-level network sits.**
  - On the probe it reads about 0.06 to 0.11: K_teacher is 0.090. That is
    9 times below the student (0.829). It is also 5 to 6 times below the
    forecast's 0.483, which sits at about 0.51 on the probe's scale.
  - Two ways give that scale. The probe-scale map, a straight line fitted
    to the four leg matches against `probe.jsonl`'s KL at those steps,
    reads Elo = 529.0 − 656.5 × KL (χ² 5.78 on 2 degrees of freedom) and
    puts +195.6 at 0.508. The probe read 1.07 to 1.12 times the forecast's
    windows at legs 1 to 4, which gives 0.52 to 0.54.
  - No teacher was read on the forecast's own scale, the KL on each step's
    games from rounds 609 to 1027.
- **The target, 0.483, was never a teacher's KL.** It is where the
  student's straight line meets +195.6. At the teachers' KL that line
  predicts +470 (+493 on the forecast's own map), but the teachers play
  +171 to +210. So the map bends between the student's range (0.83 to 1.83
  on the probe) and about 0.09. The data do not say where.
- **Which way the bend points.** The legs' local slopes on the probe's
  scale already shrink: 788, 706 and 435 Elo a nat over legs 1-2, 2-3 and
  3-4.
  - The chord from step 4,000 (0.829, −31.3) to the teachers' point (0.090,
    +195.6) has a slope of only 307 Elo a nat. On that chord, KL 0.483
    reads +75.
  - Legs 3 and 4 alone put +195.6 at 0.31, and legs 2 to 4 put it at 0.46.
  - So if the slope keeps shrinking, the student needs a KL below 0.483
    to play at its teachers' level, not above it.
  - These are hints on few points with large errors. Nothing here moves
    the target up.
- **What it does to "the teaching may flatten below its teachers".** The
  premise offered a way out of that conclusion: the student's floor near
  0.70 might simply be where the players' mixture puts anyone. That way
  out is closed, because a single small network reaches 0.056 on the same
  decisions.
  - So a floor near 0.70, if it is real, belongs to the teaching or the
    student, not to the stored games.
  - Candidates include the step size and its schedule, the single pass
    over the games, and the student's spread law. Its entropy is 1.55
    against the players' 0.72, and its reverse KL to s1040 is 2.0. None
    of these is tested.
  - The forecast's conclusion stands as a reading of the student's KL
    curve, neither confirmed nor refuted. The data leave about 0.7 nats of
    room below the student that they do not forbid.

## 7. What it does not show

- **0.09 is not the student's attainable floor.** A mixture of networks,
  or one that infers the player's era from the game through its memory,
  could read lower than any single network. The best single network read
  0.056 (s0672), so that is an upper bound on the floor the data impose on
  this probe.
- **KL is not strength.** Among the teachers, KL to these players does not
  follow Elo: s0672 reads 0.056 at +199.9, s0608 0.098 at +161.7, and
  s1040 0.107 at +209.6. Here the KL measures distance in rounds from the
  players.
  - A student at a given KL need not play like a teacher at that KL.
  - Its spread law, sampled at temperature 1 in the leg matches, may cost
    more Elo a nat. That is untested.
- **The map below 0.83 on the probe is not measured.** The teachers' point
  shows that the map bends, not where. The forecast's floors are fitted to
  the student's curve (exponential 0.700, power laws 0.36 to 0.63), and
  nothing here tells them apart.
- **Coverage.**
  - 8 probe games, with errors of 0.016 to 0.031 a network, players from
    rounds 678 to 1000 only, and stored networks 2 to 8 rounds from them
    at best.
  - The probe/window ratio (1.07 to 1.12) was measured on the student, not
    on the teachers.
  - The matched test of the training on the probe's games rests on 29
    pairs.

## 8. Conduct

- **Machine rules.**
  - All torch work ran on the repository's CPU venv, through the `.cmd`
    wrappers here: Idle priority, 4 threads (OMP, MKL, OpenBLAS, Rayon and
    `torch.set_num_threads`), with no GPU.
  - Peak memory was 1.0 to 1.2 GB for a small network and 2.0 to 2.1 GB
    for the student.
  - Nothing was written outside this folder, and no pytest ran. No process
    of this work is left running.
- **The guard** (`k1_guard.py`) checks before each checkpoint, group,
  replay and time step. Work goes on only while `LEG_OPEN` stands, no
  `STOP` stands, and pause F's folder is absent or holds `ENDED`.
  - It closed once. During s1039's reading, group 3 was dropped at
    16:02:49 when the run's STOP appeared for pause F (`LEG_OPEN` was also
    absent at times).
  - It waited 16 × 60 s, cleared at 16:18:49, and the group was read again
    from its start (`k1_read_s1040s1039.log`). Nothing of this work ran
    during pause F.
  - `k1_guardtest.py` closes the guard at its 50th check. The reading came
    out the same to the bit as an uninterrupted one, at 14:40
    (`k1_guardtest_1440.log`) and again at 20:36 after the paths moved
    (`k1_guardtest.log`, `k1_test/`).
- **Departures from the registration's list.**
  - **Legs 1,000 and 2,000** ("if time allows") were not read on the CPU.
    Each costs about 65 minutes, and the CPU reproduces the card's
    `probe.jsonl` within 6e-5, which already holds them.
    - A leg2000 reading began after leg3000's, and the reading session
      stopped it, its own process. Its log ends at 18:55:47, and the next
      run began at 18:57:38.
    - leg4000's pair with s1040 ran in its place (18:57 to 20:16).
    - The leg2000 that followed it did not start, because its time limit
      was 20:00.
  - **Added beyond the registration:** the pairs at larger distances, since
    the 1039-1040 pair was trivial, and s0992, s0800 and s0672 for the
    distance in rounds.
  - **A relaunch,** by the reading session's account. One launch was
    killed after 30 s: a colon in its log name sent the log into an NTFS
    alternate data stream. The stray empty file was removed and the launch
    run again.
- **The run's speed** (`k3_record.txt` §9; `log.jsonl`, the steps' seconds
  over their decisions; layers kept together throughout):

  | steps | time | ms a decision | what ran here |
  |---|---|---|---|
  | 4,623 to 4,726 | 13:22 to 16:23 | 90.4 | leg4000's sanity reading, 14:45 to 15:50 |
  | 4,728 to 4,823 | 16:26 to 19:17 | 97.7 | the small networks' and leg3000's readings |
  | 4,824 to 4,870 | 19:18 to 20:29 | 91.8 | leg4000's pair reading, and k2_redo |

  - Similar loads sit on both sides of the 97.7 without such a rise.
  - The time a decision also varies with the groups' make-up.
  - So this work's share of the 7% is not established.
- **After the readings** (20:30 to 20:50), these changes were made:
  - The scripts' absolute paths moved into the `.cmd` wrappers, as
    `K1_REPO` and `K1_RUNS` (`k1_paths.py`), or onto the command line, as
    `--runs`.
  - `k1_sum.py` reports the registered span, `k3_record.py` was added, and
    the slips above were fixed.
  - The 13 per-decision pair files were gzipped (`gzip -9 -n`;
    16,578,975 bytes became 4,487,075, and each was checked to restore byte
    for byte).
  - The checks then run were: `k1_plan.json` regenerated identical, the
    guard test, `k1_pair.py --help` through its wrapper
    (`k1_pair_--help.log`), and k2_redo's second row. Every summary's
    output was the same as before, except the lines changed on purpose.
  - `ruff check` is clean, with the repository's `ruff.toml` and without.

## 9. Files

**Scripts.** Each torch script runs through its `.cmd`: Idle priority, 4
threads, `K1_REPO` and `K1_RUNS`, and its log beside it. Run from Bash
with this folder's absolute path, e.g. `cmd //c '<folder>\k1_read.cmd s1024
s1040'`.

- `k1_paths.py`: the two roots, from the environment or `--runs`.
- `k1_guard.py`: the guard.
- `k1_plan.py` / `.cmd`: the probe's games, with no torch, giving
  `k1_plan.json`.
- `k1_read.py` / `.cmd`: the probe readings (`--sanity`, `--self-check`,
  `--game`). Writes `readings.jsonl`, `checks.jsonl` and
  `k1_rows/probe_*.json`.
- `k1_pair.py` / `.cmd`: the exact pair KL. Writes `pairs.jsonl` and
  `k1_rows/pair_*.json`, gzipped here.
- `k1_guardtest.py` / `.cmd`: the guard's test, written to `k1_test/`.
- `k2_redo.py` / `.cmd`: the verification's independent re-run, giving
  `k2_redo.jsonl`.

**Summaries.** These use no torch and read no game. Run each as `python
<script> --runs <the runs' folder>`; each `.txt` is its output.

- `k1_sum.py` gives `k1_sum.txt`: KL, errors, matches, K_teacher, kinds
  and the lag table.
- `k1_table.py` gives `k1_table.txt`: the table above, the pairs and the
  lag curve.
- `k2_rows.py` gives `k2_rows.txt`: the verification's arithmetic, the
  map refits, the matched test and each game-side's difficulty.
- `k3_record.py` gives `k3_record.txt`: the sanity readings, repeats,
  K_teacher with its clustered error, the maps, kinds, pairs' checks, the
  probe's latest rows, the re-runs, and the run's speed.

**Data and logs.**

- `k1_prereg.md`: the registration.
- `readings.jsonl`, `pairs.jsonl`, `checks.jsonl`, `k2_redo.jsonl`: the
  readings.
- `k1_rows/`: every decision's difference (`probe_*`, `game_*`,
  `self_check_*`) and the pair rows (`pair_*.json.gz`).
- `k1_plan.json`, plus the logs `k1_read_*.log`, `k1_pair_*.log`,
  `k1_plan.log`, `k1_guardtest*.log` and `k2_redo_*.log`.

## 10. The entry for the prereg's log

- **2026-12-19, 20:50: the players' KL to teacher-level networks is about
  0.09, not 0.48. The players' disagreement does not explain the
  student's KL floor.** (`training/metrics/players_kl_20261219/`,
  registered in its `k1_prereg.md` at 14:51.)
  - **What was read.** The teaching's own probe pass (`TeachPass.read`;
    the 8 held-out games, 15 game-sides, 4,956 decisions), on the CPU in
    float32, with a stored simple-loop network in the student's place. Ten
    networks were read, rounds 608 to 1040, and the student at steps 3,000
    and 4,000.
  - **Sanity.** The student at step 4,000 reads 0.82865 against
    `probe.jsonl`'s 0.82860 (+5.8e-5), and step 3,000 reads +4.3e-5.
    Repeats are the same to the bit. An independent re-run through the
    unmodified `TeachPass.read` agrees within 2.4e-7.
  - **The result.**
    - K_teacher, the mean over rounds 736 to 1040 (8 networks, the
      registered span), is **0.090 ± 0.021**, with the 8 between 0.060 and
      0.107. All ten read 0.056 to 0.107, and their matches run +161.7 to
      +209.6.
    - The student reads 0.829 at step 4,000, which is 0.72 to 0.77 above
      every small network on the same decisions.
    - It is far above them on moves (1.12 against 0.07 to 0.14), recruits
      (0.76 against 0.03 to 0.24) and attacks (0.25 against 0.04 at most),
      and within their range on end_turn.
    - Its law is about twice as spread: entropy 1.55 against s1040's 0.75.
  - **The players disagree by the rounds between them.** The exact KL
    between s1040 and a stored network is 0.00003 at 1 round apart, 0.027
    at 48, 0.089 at 240 and 0.18 at 430.
  - **What it says about the forecast.**
    - The forecast's 0.483 (about 0.51 on the probe's scale) was where the
      student's straight map meets +195.6, not a teacher's KL. At the
      teachers' 0.09 that map would read +470, but they play +171 to +210,
      so the map bends below the student's range. Where is not measured.
    - The legs' local slopes already shrink (788, 706, 435 Elo a nat). If
      that goes on, teacher level needs a KL below 0.483, not above it.
    - The way out that the question offered is closed: a single network
      reads 0.056 on these decisions. A floor near 0.70, if real, is the
      teaching's or the student's, not the stored games'. The forecast's
      caution that the teaching may flatten below its teachers is neither
      confirmed nor refuted.
  - **What it does not show.**
    - 0.09 is not the student's floor: a mixture, or a network that reads
      the player's era from the game, could go lower.
    - Among the teachers, KL does not track Elo.
    - The map below 0.83 is unmeasured.
    - These are 8 games, with players from rounds 678 to 1000.
