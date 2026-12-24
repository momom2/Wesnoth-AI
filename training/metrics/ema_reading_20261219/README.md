# Departure 15's reading: the arithmetic behind the draft (2026-12-19)

This folder reproduces every number that departure 15's draft
(`d15_draft.md`, a copy here as it was sent to the run session on
2026-12-19; once entered as item 15 of
`docs/large_network_prereg_20261204.md`, the entered text stands) states about
the teaching's logs and about its reading's rule: item 15's "Why", "The
statistic", "The expected size", "N", "The decision rule", the cost lines
(a) to (g), and "## Facts checked". It is the folder the draft's "The
record" names (`training/metrics/ema_reading_20261219/`). Draft line numbers
below are those of `d15_draft.md` as revised after the independent check
(505 lines).

`verify/` is that independent check: scripts written apart from this
folder's code, by another session, against the draft's first revision.
It is kept as it ran. "What the verification changed", below, says what
each of its findings did to the rule, the scripts and the draft.

## Files

| File | What it reproduces | Draft lines it backs |
|---|---|---|
| `s0_freeze.py` | The only script that reads the run's folder (passed as its argument, read only). Writes `probe_rows.csv` (every `probe.jsonl` row: step, teacher_kl, policy_ce, value_ce, seconds, time), `step_rows.csv` (every `log.jsonl` row: step, decisions, time_steps, teacher_kl, update_norm, seconds, apply_seconds, time, grad_norm, chunk), `save_rows.csv` (each "saved at step N" line of `teach.log` with the line before it), `match_rows.csv` (`runner.log`'s match, STOP and leg-start lines only) and `run_facts.csv` (`config.json`, `legs.json`, the sizes of `pi.pt` and `state.pt`). Frozen at 13:25 on 2026-12-19: the log to step 4,624, the probes to 4,622. | 403, 460, all |
| `ema_common.py` | Shared pieces: the readers; u_P (`u_windows`, the 20-step mean of update_norm squared); the exponential trend and its fit over `C_GRID`; the trends the lag is read on (`kl_trends`: from 2,000 or 3,000, alone or net of 3.0 u); the noise model's likelihood (the reviews' grid); the averages' schedule, `scheduled_decay` copied from `wesnoth_ai/weight_ema.py:29-31` (e3dbff8e = 0aee9546) so that nothing imports torch, the average starting at the weights of S and lerping by 1 - d_t (`WeightEMA.__init__`, `update`, `:52-57`), warm-up 2 (`tools/pg_ema.py:90`); each probe's weights over the iterates (`ema_weights`); the registered centre ū_P (`u_bar_own`); the counted rows (`counted_rows`, `ROW_NEED`); the registered line (`LINE` = 2.35). | 140, 141 |
| `s1_noise.py` / `.txt` | The swings, the 16 close pairs, the scatter about a local line, the progress equivalent, the 100-step differences (no longer used by the draft), the noise model about the trend alone and its time constant, update_norm squared's autocorrelation, the noise left after 3.0 u and its time constant, a slow AR(1) beside it, the 27 probes at multiples of 100, the probe's seconds, teacher_kl - policy_ce. | 15, 99, 150, 153, 163-165, 455, 462, 467, 471, 473-474 |
| `s2_updates.py` / `.txt` | The probe's tie to u_P (slope, t, partial r, residual sd), its robustness, the out-of-sample check, the 4,600 and 4,622 predictions, the 4,519 rise, the steps' own games (both detrendings), the size, the legs' predicted residuals and the four-point line, the trend of update_norm and its slopes. | 7, 145-146, 156-161, 176, 454, 464-466, 468-469, 499 |
| `s3_lag.py` / `.txt` | The four exponential trends (alone and net of 3.0 u) and their slopes now and later, the steps' 200-step means' slope, the schedule (mean age, effective iterates), the counted rows by S, each decay's lag over them (exact and as age x slope), what an average keeps of an AR(1) and of the logged u, the expected size and the 0.998 - 0.99 difference. | 6, 15, 134-136, 164-173, 187-191, 194, 232, 238, 475, 499-500, 503, 505 |
| `s4_rule.py` / `.txt` | The line (t15, and 2.35's tail), the trend-only noise model's figures for d (exact covariances, as the review's `ema_model.py`), the noise left after u (GLS), and a simulation of the rule under the null and at d = 0.01, 0.02, 0.03, for each form of the control variate's centre and for the registered rule R, in twelve scenarios; the benefit's shapes; the line that holds both decays to 2.5%; R's line in nats and Elo and the lag in its standard errors. | 7, 143-145, 149-152, 169, 178, 180-186, 194, 214-215, 472-473, 476-483, 501 |
| `s5_costs.py` / `.txt` | The window 4,381-4,580 (seconds, apply_seconds, wall), the lines (a), (c), (e), the saves' times, the bytes, the stored games' legs, the match's cost and power, the map, when the counted rows come. | 15, 59-66, 90, 100-111, 174, 188, 191, 197-201, 209, 240, 280, 284, 334, 454, 456, 458, 497-498, 502, 504 |
| `ema_rule.py` | Not a reproduction: the rule's tool, which computes the registered statistic from the run's own files at each leg's end and at the N-th counted row ("The rule's tool", below; its test `tests/test_ema_rule.py`). | 127-153, 180, 192-193, 212-220, 388-389 |
| `host_memory.py` / `host_memory_008000.txt` | Line (f), read from the run since its changes 9 to 11: the tool's host memory through each probe, from the five-second samples ("Line (f)", below). | - |
| `run_low.cmd` | Runs one script at Idle priority on one thread: `cmd //c run_low.cmd s1_noise.py s1_noise.txt` (called by its full path; s0 takes the run's folder as a third argument). | - |
| `verify/` | The independent check (its own `run_idle.cmd`, `vcommon.py`, `vsim.py`, `v1` to `v6` with their outputs). | 379, 397, 403 |

Each script runs in under 20 s at Idle priority (s4 about 17 s, s1 about
10 s, the others a few seconds), numpy and scipy only, from the frozen
CSVs. Every script cuts the data where the draft does (the probes at 4,519
or 4,600, the log at 4,592 to 4,605, as each line says), so the freeze's
two later steps and one later probe change no output but the lines that
name them (the probe at 4,622 in s2). `ruff check .` passes.

## Line (f): the tool's host memory (2026-12-24)

Line (f) of item 15 fired as written at step 8,000. This is what was read to
tell its cause, from the process's private bytes every five seconds. The
decision is in `docs/large_network_prereg_20261204.md`: the log's entry of
2026-12-24, 10:48, and item 15's change 11.

- **As changes 9 and 10 read it.**
  - Step 8,000 fires: 11,854 MB at the step's row against 11,300, and the
    lowest level up by 689 MB in 200 steps (9,151 to 9,840) against 640.
  - Step 7,600 does not, by half a minute: 11,644 MB, and a rise of 407 over
    the spans change 10 names (9,246 to 9,653). The 9,653 was read after the
    probes, as step 7,601 began. Without that half minute the rise is 760,
    and the line fires. Through the averages' probes alone it is 629 (9,377
    to 10,006). So the two steps read alike.
  - Step 7,200 does not: 10,931 MB at the row (up to 12,300 in the five
    minutes before), with no earlier pair in its process to rise from.
- **The level by the process's age:** the median through the averages'
  probes, in MB (`host_memory_008000.txt`; steps 5,400 to 6,000 and 7,000 are
  the log's own figures).

  | The process's probes at steps | 4 to 5.5 h | 10 to 11 h | 27 h |
  |---|---|---|---|
  | 5,400 and 5,600 | 9,585 | 10,015 | |
  | 5,800 and 6,000 | 9,215 | 9,875 | |
  | 6,200 to 7,000: only the fifth pair was sampled | | | 10,160 |
  | 7,200 | 9,300 | | |
  | 7,400 and 7,600 | 9,378 | 10,071 | |
  | 7,800 and 8,000 | 9,215 | 9,902 | |

- **The climb slows. That it stops is not shown.** Between the first two
  columns the level rose by 80 to 136 MB an hour, in four processes. The
  fifth pair, at 27 hours, stands 194 ± 104 MB above the mean of the four
  levels at 10 to 11 hours: 12 ± 6 an hour, by one process. Had each pair, or
  each save, gone on adding what the one before it did, it would have stood
  at 11,300 to 12,400.
- **Before 4 hours the two processes read disagree:** 8,418 MB at 1.3 hours
  in one and 9,721 at 2.1 in the other, through a step's own probe, which
  reads higher than the averages' probes just after it.
- **Between the probes the bytes go on rising a little:** 12.5 to 12.8 GB at 6
  to 11 hours (the median of each hour) and 13.1 to 13.4 at 23 to 27. That is
  mostly freed memory the allocator keeps.
- **The averages are probably not the cause.** By their code they keep nothing
  more with time: a step's update is in place (`wesnoth_ai/weight_ema.py`,
  `update`), a save writes the averages it holds, and the check around a probe
  copies one parameter at a time and drops it (`tools/pg_ema.py`).
- **Not shown:** that they have no part in the rise from 4 to 10 hours. No
  process without them has been read at two ages, only in single samples
  (9,096 MB five hours in, at step 4,906).
- **The line from step 8,200 on is 10,800 MB:** the highest level read so far
  and one copy of the weights. A leak of a copy at each pair (640 MB, or 830 to
  1,090 at what a copy was read to cost) would put a second pair at 10,500 to
  11,200 and a third above 11,100.

## The draft says / reproduced

SAME: equal at the draft's rounding. CLOSE: within a rounding step or a
small definitional difference (said how close). N/A: a machine reading,
not in the logs. After this revision no line is DIFFERENT.

### The swings and the noise (s1)

| Line | The draft says | Reproduced | |
|---|---|---|---|
| 15 | 0.790 at 4,500 and 0.921 at 4,519; 0.805 and 0.753 at 4,200 and 4,210 | 0.7903, 0.9210; 0.8047, 0.7528 | SAME |
| 15 | moves by 0.03 to 0.13 nats between steps a few apart | the 16 close pairs' sizes run from 0.0011 to 0.1307, median 0.034; 10 of 16 are 0.03 or more | CLOSE: the range is the larger 10's |
| 15, 462 | 16 pairs under 50 steps apart since 1,754: rms 0.053 | 16 pairs, rms 0.0531 | SAME |
| 15, 462 | leave-one-out about a ±500-step line, 20 probes 3,000-4,519: 0.055 (0.0548) | 0.0548 (ddof 0, the lines from the span's probes only; 0.0532 with ddof 1 and every probe within 500 steps) | SAME |
| 15, 462 | the design's 0.047 on the 19 to 4,500 | 0.0465 (ddof 0) to 0.0477 (ddof 1) | SAME |
| 15 | at about 0.5 to 0.6e-4 a step, 0.03 to 0.13 nats is 500 to 2,700 steps | the four trends' fall at 4,550 (as s3), 4.77e-5 to 6.00e-5: 500 to 2,727 | SAME |
| 150, 462 | the 27 probes at multiples of 100, 2,000-4,600: about the trend alone sd 0.0357, r -0.15 at 100 steps; about the trend and 3.0 u, 0.0225 and -0.22 | the same | SAME |
| 150, 474 | a slow AR(1) of 100 to 800 steps fits at sd 0; within two units 0.018 to 0.024 | 0.018, 0.018, 0.020, 0.024 at 100, 200, 400, 800; best 0.000, gain +0.00 | SAME |
| 163, 471 | about the trend alone, T 12, nugget 0, AR sd 0.042; 5 to 25 within one unit; 2 or less and 70 or more more than 2 units worse (39 probes to 4,600) | T 12, nugget 0, AR sd 0.0424; within one T 5 to 25; more than two T 1, 2 and 70 up | SAME |
| 471 | on the 38 probes to 4,519: 8 to 25 within one unit (5 at 1.02) | the same (T 5 at -1.018) | SAME |
| 164, 467 | update_norm squared's autocorrelation +0.77, +0.62, +0.36, +0.21, +0.09 (to 4,600); +0.10 at lag 20 to 4,592 | +0.774, +0.616, +0.361, +0.205, +0.093; +0.096 to 4,592 | SAME |
| 165, 473 | after 3.0 u: sd 0.022, best T 5, every T from 1 to 200 within 0.5 units | 0.0224, T 5, every T within 0.50 | SAME |
| 99, 455 | the raw probe 124 to 134 s at its last twelve (124.2 to 134.4), 126.3 at 4,600 | 124.2 to 134.4; 126.3 | SAME |
| 99 | a median of 130.4 s since step 3,000 (the design) | 130.3 (3,000-4,519), 130.2 (to 4,600) | CLOSE: 0.1 s |
| 153, 455 | teacher_kl - policy_ce -0.7420720 to -0.7420681 over the 62 probes | the same | SAME |

### The tie to the update sizes (s2)

| Line | The draft says | Reproduced | |
|---|---|---|---|
| 7, 156, 464 | slope 3.03 ± 0.32 (t 9.5, partial r +0.85) on 39 probes from 2,000; 3.09 ± 0.38 (t 8.2, +0.89) on 21 from 3,000 | 3.03 ± 0.32 (t 9.5, +0.85); 3.09 ± 0.38 (t 8.2, +0.89) | SAME |
| 156, 464 | with 10 steps 2.95 and 2.71 | 2.95, 2.71 | SAME |
| 146, 464 | residual sd 0.043 to 0.023; u_P carries about 70% of the raw's variance | 0.0430 to 0.0231, 0.71 of the variance | SAME |
| 156, 464 | with linear and quadratic time terms 3.07 | 3.066 (c 1700), 3.067 (c 1300) | SAME |
| 464 | Spearman +0.71; without 4,519 r +0.80; grad_norm squared in u's place +0.01 | +0.71, +0.80, +0.01 | SAME |
| 157, 465 | fitted to 3,400, predicts 3,500-4,519 with rms 0.021 to 0.033 against 0.057 | 0.0207 (w 20), 0.0331 (w 10), against 0.0568 | SAME |
| 7, 157, 465 | the 4,600 probe predicted at 0.809 (0.8088), read 0.811 | 0.8088, read 0.8108 | SAME |
| 157, 465 | the probe at 4,622 predicted at 0.785, read 0.797 (0.796 by the trend alone) | 0.7853 from u 0.0501, read 0.7973; the trend alone 0.7962 | SAME |
| 158 | the 0.131 rise from 4,500 to 4,519 predicted at +0.133 | +0.1328 for a rise of +0.1307 | SAME |
| 159, 466 | the steps' own games: 2.07 and 2.22 (SE 0.31), centred 201-step mean; 2.46 and 2.83 (SE 0.22, 0.21), 50-step blocks r +0.73 and +0.79 | 2.07, 2.22 (0.31, 0.31), log to 4,605; 2.46, 2.83 (0.22, 0.21), +0.73, +0.79, log to 4,595 | SAME |
| 161, 499 | 3.0 x (0.0536 - 0.0447) = 0.0267 | mean 0.0536, 10th percentile 0.0447: 0.0267 | SAME |
| 161, 499 | a line through u = 0: 3.0 x the mean of u, about 0.16 (0.161; 0.155 on the steps' 0.0517) | 0.161; 0.155 | SAME |
| 145, 469 | u's slope +2.29 ± 1.6e-6 over 2,001-4,600; +0.54 ± 1.3e-6 over 2,001-4,500; +6.7 ± 3.2e-6 over 3,001-4,600; -0.75 ± 1.0e-6 over 1,001-4,600; 4,501-4,600 at 0.0721 against 0.049 to 0.052 | the same (500-step means 0.0490 to 0.0520 from 2,001 to 4,500) | SAME |
| 176, 468 | u at the legs' steps against the windows' mean: -0.0046, +0.0063, +0.0039, -0.0045; +10.5, -14.2, -8.8, +10.2 Elo | the same | SAME |
| 176 | the four-point line's residuals -37.5, +6.1, +6.2, -7.5 at 741 Elo a nat; the opposite sign at all four | -37.5, +6.1, +6.2, -7.5 at 741.0; opposite at all four | SAME |
| 454 | update_norm in 50-step means since 4,101: 0.211 to 0.258, then 0.263 and 0.261 | 0.211 to 0.258; 0.263, 0.261 | SAME |

### The lag, the schedule and the expected size (s3)

| Line | The draft says | Reproduced | |
|---|---|---|---|
| 167, 500 | slope at 4,550: 4.8 to 5.0e-5 by the trend alone, 5.8 to 6.0e-5 net of 3.0 u; 1.6 to 2.3e-5 at 6,000; 0.4 to 0.7e-5 at 8,000 (probes from 2,000 or 3,000 to 4,600) | 5.01, 4.77; 5.83, 6.00; 1.61 to 2.34; 0.36 to 0.66 | SAME |
| 167 | the steps' 200-step means fell by 5.4 to 5.6e-5 a step over the last 1,000 steps | 5.38e-5 (log to 4,600), 5.58e-5 (to 4,592) | SAME |
| 128 | counted from 200 updates at 0.99 and 1,000 at 0.998 | 2/(1 - β) | SAME |
| 134, 503 | at 0.99 after 200 updates: mean age 81.1, 176 effective iterates | 81.1, 176.1 | SAME |
| 134 | keeps 12.2% of a 12-step noise's variance against 10.8% at steady state; 12.3% of u's | 0.122, 0.108; 12.3% | SAME |
| 134 | at 100 updates about twice that (21%) | 0.210 | SAME |
| 135, 503 | at 0.998 after 1,000: 407.5 and 881, keeping 2.7% against 2.3% (1.0% of u's) | 407.5, 880.8; 0.027, 0.023; 1.0% | SAME |
| 136 | the 0.998's mean age drifts 408 to 499: 0.0046 of lag change at 5e-5 | 407.5 to 498.8; 0.0046 | SAME |
| 164, 475 | on the logged u, 0.99 keeps 12.3% after 200 updates and 9.8% after 1,000; 0.998 1.0% | the same | SAME |
| 165, 475 | of the noise left after u, 0.99 keeps 4.8% (T 5) to 20% (T 25), 0.998 1.0 to 4.8%, steady | 0.048, 0.201; 0.010, 0.048 | SAME |
| 166, 168 | ages 81 to 99 and 408 to 499; the counted rows' mean ages 98 and 482 | 81.1-99.0, 407.5-498.8; 97.7, 481.7 | SAME |
| 4, 168, 500 | the mean lag over the 16 rows at S = 5,000: 0.0012 to 0.0018 at 0.99 (0.0003 to 0.0035 by row), 0.004 to 0.007 at 0.998 (0.0044 to 0.0068); at a constant 5e-5, 0.0049 and 0.024 | the same (s3's "over the four trends to 4,600") | SAME |
| 169 | the lag 0.2 to 0.3 of d_adj's SE at 0.99, 0.9 at a constant slope; 0.8 to 1.2 at 0.998 | against R's SE 0.00565 and 0.00577 (s4): 0.21 to 0.32, 0.87; 0.76 to 1.18 (s4 prints 0.30, 0.87, 1.19 on its own lag scenario) | SAME |
| 172, 499 | under the second-order reading +0.021 to +0.024, +0.018 to +0.0205 at a constant slope | +0.0209 to +0.0241; +0.0178 to +0.0205 | SAME |
| 173, 499 | 0.998: about 9 points more removed (+0.0023), 0.0026 to 0.0055 more lag: -0.003 to 0; near -0.017 at a constant slope | 8.7 points, +0.0023; 0.0026 to 0.0055; -0.0032 to -0.0003; -0.0169 | SAME |
| 187-191 | the 16th counted row at 8,200 (S = 5,000), 8,000 at S ≤ 4,800; 0.998 at 9,000 (8,800); N = 10 at 7,000 (6,800) | 8,200; 8,000 at S = 4,750 and 4,722; 9,000 (8,800); 7,000 (6,800) | SAME |
| 194 | the 16-row means over 5,200-8,200 and 6,000-9,000 | the same; 12 rows shared | SAME |
| 6, 232, 505 | a shared stop from S = 4,722: 0.99 counted at 5,000 after 250 to 278 updates; the probe at 4,800 after 50 to 78 | 250 (S 4,750), 278 (S 4,722); 4,800 - 4,722 = 78 | SAME |
| 503 | the mean age 88.1 at 250 updates, 90.8 at 278, 99.0 at 1,000 | 88.1; 90.8 (S 4,722's first row); 99.0 | SAME |
| 503 | the two decays first differ at t = 99 | the same | SAME |

### The rule (s4)

| Line | The draft says | Reproduced | |
|---|---|---|---|
| 180, 501 | 2.35 is t15's one-sided 1.64% point; 2.131 its 2.5% point | 1.64%; 2.1314 | SAME |
| 152 | ρ̂ above 0.5 is two standard errors at 16 rows | 2/√16 = 0.50 | SAME |
| 178, 472 | under the trend-only model, sd(d) 0.040 to 0.046 for T from 5 to 50 (0.045 with the scatter since 3,000) | 0.0399 to 0.0403 (0.99) and 0.0410 to 0.0429 (0.998); 0.0453 to 0.0466 with the raw sd 0.0482 to 0.0496 | SAME |
| 472 | at S = 5,000, T 12: correlation 200 apart -0.018 and -0.016, true SE 0.0098 and 0.0100 against 0.0100 and 0.0105, kept 10.9% (12.2%) and 2.4% (2.7%), corr 0.97; T 5 4.8% and 1.0%; T 16 14.0% and 3.2%; T 50 15.5% and 4.2% | the same | SAME |
| 194, 472 | d at the two decays correlate 0.96 to 0.99 at the same step | 0.96 to 0.99 (the model); 0.97 (the simulation) | SAME |
| 215 | the 0.998 - 0.99 difference's per-row sd 0.007 to 0.012 | 0.0066 to 0.0121 | SAME |
| 473 | with u's coefficient fitted (GLS): 3.03, an AR(1) of 5 steps, sd 0.0235 | the same | SAME |
| 178, 477 | simulated per-row sd(d) 0.037 and 0.038, d_adj's 0.023 (0.0228, 0.0234) | 0.0370, 0.0380; 0.0228, 0.0234 | SAME |
| 149, 477 | d_adj at rows 200 apart -0.004 and -0.006; reported SE 0.0056 and 0.0058 against the estimate's 0.0057 and 0.0058 | -0.004, -0.006; 0.00565, 0.00577 against 0.00572, 0.00579 | SAME |
| 151, 478 | at the slow bound (400 steps, sd 0.020): +0.10 at 0.998, 2.3% over both | +0.099; 2.3% | SAME |
| 152, 477-478 | the ρ̂ rule applies in 0.5 to 0.6% of null runs, 2.2% at 0.998 at the slow bound | 0.6%, 0.5%; 2.2% | SAME |
| 143, 478 | a true tie of 3.8 with u rising: +0.0008 at 0.998 | +0.00082 | SAME |
| 144, 480 | the bias under 0.0001 for a constant benefit, one proportional to ū_P or to u_P; the extreme shape 0.43 at 0.02 against 0.86 | +0.00004/+0.00001; +0.0000; 0.43/0.42 | SAME |
| 145, 482 | the span's centre: +0.003 at 0.998 for u rising 2.3e-6; 6.2% at 0.998 and 7.2% over both at 2.13 | +0.00332; 6.2%, 7.2% | SAME |
| 7, 180, 477 | 2.5% over both decays; 1.4% and 1.6% each | 1.4, 1.6, 2.5% | SAME |
| 182, 478 | the other scenarios 1.6 to 3.1% over both; 0.7 to 1.2% with the lag | 2.4, 2.8, 2.8, 3.0, 2.6, 3.1, 2.8, 1.6, 2.3%; 0.7, 1.2% | SAME |
| 478 | without the lag the bias under 0.0002 but the one named; with it -0.0017 and -0.0069 (net of u), -0.0013 and -0.0045 (trend alone) | the same | SAME |
| 7, 183, 483 | the line about 0.013 nats (0.0133 and 0.0136), 10 Elo | 0.0133, 0.0136; 10.0, 10.2 | SAME |
| 7, 184, 477 | power 0.31 and 0.29 at 0.01; 0.86 and 0.84 at 0.02 (0.92 either); 0.995 or more at 0.03 | 0.310, 0.294; 0.861, 0.842 (0.917); 0.996, 0.995 | SAME |
| 169, 185, 479 | with the lag net of u: 0.80 and 0.46 (0.81) at 0.02, 0.99 and 0.93 at 0.03; the trend alone 0.82 and 0.63 (0.84), 0.99 and 0.97 | 0.798, 0.461 (0.813), 0.994, 0.933; 0.818, 0.626 (0.843), 0.989, 0.968 | SAME |
| 186, 482 | the plain mean: the estimate's sd 0.0095, power 0.54 and 0.52 at 2.13; 2.3% over both | 0.00951, 0.00946; 0.542, 0.520; 2.3% | SAME |
| 194, 481 | the 16-row means correlate 0.75; at 2.13 3.9% over both; 3.1, 2.8, 2.5, 2.3, 2.0% at 2.25 to 2.50 | 0.75; the same | SAME |

### The costs (s5)

| Line | The draft says | Reproduced | |
|---|---|---|---|
| 100, 454 | steps 4,381-4,580: mean seconds 104.1, sum 20,820 | 104.1, 20,820 | SAME |
| 100, 454, 497 | 108.3 s a step of wall time (108.26 over the 198 gaps under 600 s); 21,653 s for 200 steps | 108.26; 21,653 | SAME |
| 100, 497 | 2 x 130.4 = 260.8 s: 1.25% of seconds, 1.20% of wall time | 1.25%, 1.20% | SAME |
| 101, 497 | 2% of 41,640 s = 833 s, 208 s a row | 833, 208 | SAME |
| 103, 454 | apply_seconds 0.713 (sd 0.045); 0.006 s the SE of a difference of two 100-step means | 0.713 (0.045); 0.0063 | SAME |
| 104, 454 | 100-step means 0.977, 0.747, 0.751, 0.712, 0.713 from 4,100 | the same (steps 4,100-4,199 and on) | SAME |
| 106 | about 12 saves every 200 steps | 12.0 | SAME |
| 109, 498 | the whole added time 304 to 358 s, 1.46 to 1.72%; 2.5% is 520 s | 304 to 358, 1.46 to 1.72%, 520 | SAME |
| 111, 498 | the slowest probe 173.5 s, 43.1 s over: 0.10% over 400 steps, 0.21% over 200 | 43.1 s: 0.10%, 0.21% | SAME |
| 66, 456 | step line to save line 0.84 to 1.04 s over the eight periodic saves from 08:08 to 12:24 (0.851, 0.869, 0.836, 0.890, 0.933, 0.886, 0.846; 1.042 at 12:24; 0.837 after the probe at 10:13) | the same | SAME |
| 62, 504 | ema.pt: 1,279,674,840 bytes | 159,959,355 x 8 (the design's count; pi.pt's 639,893,503 bytes are 4 x that + 56,083) | SAME |
| 62 | about 61 GB a day of writes | 61.4 | SAME |
| 64 | 1.28 GB a leg, some 25 GB over the legs the stored games last | 838 chunks x 29.3 steps: about 24,570 steps, 19.6 legs after 5,000: 25 GB | SAME |
| 59, 66, 458 | state.pt 1.92 GB (1,919,740,954 bytes); pi.pt 639,893,503 | the same | SAME |
| 90, 240, 334 | a leg's end about 4.4 minutes more | 4.35 | SAME |
| 198 | 67 minutes per 800 (17:19:30 to 18:26:06) | 66.6 | SAME |
| 197-198, 502 | 12.3 Elo at 800; 8.2 for 80% at 23 Elo; about 1,800 games; 150 minutes | 12.28; 8.21; 1,791 (1,800 with the rounded figures); 150 | SAME |
| 201, 502 | two matches: 17.7 Elo; 13% at 15 Elo, 25% at 23 | 17.7; 0.13; 0.25 | SAME |
| 174 | 755 Elo a nat: +0.02 is 15 Elo | 15.1 | SAME |
| 15 | the teachers' 0.483 on the 755 map | (560.54 - 195.6)/754.89 = 0.483 | SAME |
| 209 | at a cadence of 400 the averages cost 0.63% of the card | 0.63% | SAME |
| 188 | step 8,200 about four days after the relaunch | 4.01 days of steps, 4.16 with the three leg matches | SAME |
| 191, 284 | N = 10 about 1.5 days earlier; one probe interval about six hours | 1.50 days; 6.0 h | SAME |
| 280 | the card stood 20 minutes on 2026-12-18 (18:26:06 to 18:46:27) | 20.4 | SAME |
| 60, 115-116, 484 | 9.05 GB private, 36 GB free, 10.3 and 11.3 GB, 1,497 GB free | machine readings, not in the logs (the arithmetic 9.05 + 1.28 = 10.33 holds) | N/A |
| 15, 489 | the exponential flattening at 0.700 ± 0.017 | the forecast record's (`training/metrics/forecast_20261219/`), not reproduced here | N/A |

## The rule that decides

**R: d_adj,P = d_P - 3.0 (u_P - ū_P), at a line of 2.35 standard errors,
with the ρ̂ rule** (draft lines 139-152, 180, 192-194). ū_P =
Σ_j w_j u_(S'+j) is u at the average's own steps, weighted as the average
weighs them (`ema_common.u_bar_own`, from the row's `start_step` and
`updates` and `log.jsonl` alone).

**Why this centre.** Under the null (the KL linear in the weights) an
average reads the average of its iterates' readings. If the iterate's
reading at step s carries 3.0 (u_s - c), the average's carries
3.0 (ū_P - c), and d's u-tied part is 3.0 (u_P - ū_P) exactly, whatever u
does over the rows. So R is unbiased under any drift of the update sizes,
which the earlier centre (F1, one mean of u over the counted rows' span)
is not: F1 is unbiased under a linear drift of u_P against its span mean,
but the average lags the u-tied part of the raw reading, by 3.0 x the
drift x the mean age (+0.0033 at 0.998 for 2.3e-6 a step).

**Why 2.35.** The two decays' 16-row means run over different rows and
correlate 0.75, so t15's 2.5% line (2.131) gives 3.9% over both decays for
R's form. 2.35 gives 2.5% over both (1.4% and 1.6% each).

**The forms by simulation** (`s4_rule.txt`, base: S = 5,000, 16 rows a
decay, 8,000 runs, update sizes bootstrapped in 200-step blocks from steps
2,001-4,600, the probe's tie 3.0, the noise left after u as fitted, an
AR(1) of 5 steps with sd 0.0235). Each cell gives 0.99 / 0.998. The
false-firing column gives each decay, then either. Every form but R at
t15's 2.131 (t14's 2.145 for the regressions).

| Form | sd of the estimate | mean reported SE | false-firing | power at 0.01 | at 0.02 | at 0.03 |
|---|---|---|---|---|---|---|
| F0 plain mean of d | 0.00951 / 0.00946 | 0.00900 / 0.00922 | 1.7 / 1.0 / 2.3% | 0.152 / 0.137 | 0.542 / 0.520 | 0.893 / 0.892 |
| F1 u-bar over the span's steps (the first revision's) | 0.00593 / 0.00594 | 0.00626 / 0.00587 | 2.0 / 2.5 / 3.8% | 0.312 / 0.353 | 0.849 / 0.880 | 0.995 / 0.997 |
| F1 with the ρ̂ rule | 0.00593 / 0.00594 | 0.00629 / 0.00590 | 2.0 / 2.5 / 3.8% | 0.310 / 0.352 | 0.846 / 0.876 | 0.994 / 0.996 |
| F2 u-bar the rows' own mean, SE of d_adj | 0.00951 / 0.00946 | 0.00626 / 0.00587 | 9.3 / 10.2 / 14.6% | (0.364 / 0.397) | (0.752 / 0.785) | (0.960 / 0.969) |
| F3 regression, intercept at the rows' mean u | 0.00951 / 0.00946 | 0.00621 / 0.00586 | 9.5 / 10.2 / 14.8% | (0.365 / 0.395) | (0.751 / 0.784) | (0.958 / 0.968) |
| F4 regression, intercept at the span's u-bar | 0.00638 / 0.00628 | 0.00654 / 0.00617 | 2.1 / 2.4 / 3.8% | 0.292 / 0.327 | 0.808 / 0.845 | 0.982 / 0.989 |
| F5 u-bar a constant fixed now (no drift) | 0.00653 / 0.00647 | 0.00626 / 0.00587 | 3.1 / 3.6 / 5.3% | 0.326 / 0.363 | 0.834 / 0.862 | 0.988 / 0.994 |
| F6 u-bar_P, the average's own mean of u | 0.00572 / 0.00579 | 0.00562 / 0.00575 | 2.4 / 2.4 / 4.0% | 0.383 / 0.370 | 0.907 / 0.893 | 0.999 / 0.998 |
| **R: F6 with the ρ̂ rule at 2.35 (registered)** | 0.00572 / 0.00579 | 0.00565 / 0.00577 | **1.4 / 1.6 / 2.5%** | 0.310 / 0.294 | 0.861 / 0.842 | 0.996 / 0.995 |

The powers in brackets come with a false-firing rate about four times the
nominal one, so they are not powers at 2.5%. F2 equals the plain mean of d
exactly (the sum of u_P - mean u_P is 0), so its correction removes no
variance while its standard error claims it did; F3 is the same estimate
with the residual standard error. F5 is shown without drift: with u rising
2.3e-6 a step its bias is -0.023 nats, falling 2e-6 +0.020, held at
4,501-4,600's level -0.061, each larger than the line.

Across the other scenarios (`s4_rule.txt`), over both decays: R fires 1.6
to 3.1% without the lag and 0.7 to 1.2% with it; F1 fires 7.2% when u
rises 2.3e-6 a step (9.3% with a true tie of 3.8 as well), F6 at 2.131
3.6%, R 2.4%.

## The rule's tool

`ema_rule.py` computes R and every reading the draft records beside it
from the teaching's own files, as item 15 asks ("a tool on `main`, with a
test, that computes the rule's statistic from the run's own files, before
the first counted row"). Its test is `tests/test_ema_rule.py` (fast tier,
no torch).

**How to run it**, from the repository's root with the repository's
`.venv` (numpy only; no torch, no scipy):

    .venv/Scripts/python.exe training/metrics/ema_reading_20261219/ema_rule.py \
        --run C:/Users/momom2/wesnoth_runs/large_network/teaching --json <a path outside the run's folder>

`--start` (default 5,200, item 15's change 8) and `--n` (default 16) are
the registered values; `--start` is checked against the first row of each
decay in `probe_ema.jsonl`. `--exit5-step P` (repeatable) names a probe
step that ended in an exit 5, which these files cannot show (below).

**What it reads.** `log.jsonl` (`update_norm` of every step),
`probe.jsonl` (the raw probe) and `probe_ema.jsonl` (the averages' rows),
each read whole by one `read_text` call, which opens and closes the file at
once. A last line cut short is left out, as `tools/pg_teach.py` `_rows`
leaves it (the tool may be writing it). It opens no `.pt` file. Rows of
steps taken again are not in these files (a start moves them to
`*.retaken.jsonl`, `Teaching._trim`), and it does not read those; a row
carrying `retaken` is refused. One exception: after a pin back to
554355c3, whose start moves only `log.jsonl`'s and `probe.jsonl`'s later
rows off (d15_draft.md line 360), `probe_ema.jsonl` keeps the averages'
rows of the steps being taken again. A row past `probe.jsonl`'s last step
is such a row: it is passed over, listed under "passed over", and enters
no figure (item 15: "The counted rows' rule passes over them"). Once the
old tool has taken that step again, its new raw row differs from the
row's `raw_teacher_kl`, and the row is counted out as a retaken line's.

**What it computes,** per row of an average at step P:
- d = the raw row's `teacher_kl` minus the average's (draft line 138);
- u_P = the mean of `update_norm`² over steps P - 19 to P, both included
  (line 139; `ema_common.u_windows`);
- ū_P = `ema_common.u_bar_own(u, start_step, P, decay)` (line 140). Its
  weights (`ema_weights`) are `WeightEMA`'s: the average starts as a copy of
  the weights of step S' (`wesnoth_ai/weight_ema.py:47`) and update t lerps
  it toward the next step's weights by 1 - min(β, (1 + t)/(2 + t))
  (`:29-31`, `:52-57`, warm-up `tools/pg_ema.py:90`). The test checks
  them against that rule run on scalars, and checks the two source lines
  it copies;
- d_adj = d - 3.0 (u_P - ū_P) (line 141);
- whether the row counts (lines 127-133, 153): `updates` ≥ 2/(1 - β)
  (200 at 0.99, 1,000 at 0.998, counted from the row's own `start_step`);
  `raw_teacher_kl` equal to `probe.jsonl`'s; the `policy_ce` difference
  within 1e-5 of the `teacher_kl` difference (a row that is not is void);
  not a step given as `--exit5-step`;
- the row against the raw probes' line over ±500 steps (line 216), marked
  `*` while the probes do not yet reach P + 500.

Per decay, on its first N counted rows: the mean of d_adj, its sd/√n, ρ̂
(the lag-1 autocorrelation, as `s4_rule.py` `rho_rule`) and, if ρ̂ > 0.5,
the standard error times √((1 + ρ̂)/(1 − ρ̂)); the line 2.35 SE and whether
the mean exceeds it. Before the N-th counted row the report says
"recorded, not acted on"; at it, "read at the 16th counted row (step P)"
and whether it fires. Rows counted after the N-th are listed and enter no
figure of the rule (one look, line 193).

Recorded beside it (lines 212-220): the plain mean of d with its SE; the
earlier centre, ū one mean of `update_norm`² from the first counted row's
step - 19 to the last (`s4_rule.py` F1), its mean d_adj and SE, its gap to
R (3.0 × (that ū − the rows' mean ū_P)) and `update_norm`²'s slope over
the span from 100-step block means (as `s2_updates.py`); the local-line
reading; `value_ce`'s paired difference; each row's `mean_age` and
`effective_iterates`; d(0.998) − d(0.99) over the steps counted for both
(the 0.99 average's `teacher_kl` minus the 0.998's), plain and adjusted;
the probe's tie to u (slope, SE, partial r, the trend's scale) on the raw
probes from 2,000 and from 3,000, as `s2_updates.py`'s first block; ρ̂.
The switch-in rows: each row at 0 updates against the raw row to the bit,
and the two decays' rows at a step where both hold the same average.

**What it cannot read from these files:** which probe steps ended in an
exit 5 (`teach.log`'s `PG_TEACH_STOPPED` line and the STOP file: an exit
5 after the probe still writes the rows), the cost lines (a) to (h), and
the match. Lines (a), (d) and (e) are read by
`../large_network_20261204/leg_end.py`, line (f) by `host_memory.py`.

**What it refuses** (exit 3 and one line on stderr): a file missing or
with no row; a line that is not JSON before the last; a row marked
`retaken`; two rows of one step in `log.jsonl` or `probe.jsonl`, or of
one (step, decay) in `probe_ema.jsonl`; a decay other than 0.99 and
0.998; a first row whose `start_step` is not `--start`; an average's row
with no raw row at its step while `probe.jsonl` holds later rows (not a
step taken again: the tool probes every cadence step it takes, and writes
the raw row before the averages', `tools/pg_teach.py:559` before `:592`),
or past `probe.jsonl`'s last row while `log.jsonl` runs past its step (a
pin back cuts the two back together);
`updates` other than its step less its
`start_step`, or a `mean_age` and `effective_iterates` that are not the
schedule's at warm-up 2 (the weighting it rebuilds would not be the
run's); a step missing from `log.jsonl` among the 20 of a row's u_P or in
its average's span (from `start_step` - 19); a `--json` inside the run's
folder. It writes nothing in the run's folder.

**When it is safe against the live run.** At any time between steps,
except in the minutes around a stop or a relaunch. The reads hold each
file open for milliseconds, but at every start `Teaching._trim` rewrites
`log.jsonl`, `probe.jsonl` and `probe_ema.jsonl` by a rename, and on
Windows a reader that holds one open makes that rename fail (item 15,
change 4, for `ema.pt`). Its command line names the folder and this
script, neither of which names a tool of the run. On stand-in folders of
8,800 steps it takes under half a second.

## What the verification changed

The independent check (`verify/`) confirmed the coefficient 3.0, the
centring identity of the span's ū under a linear drift of u_P, that no
benefit shape loses its mean to the correction, the schedule, the
validity of the adjusted rows' standard error, and the warning against
the rows' own mean. Its ten findings, and what was done:

1. **The joint false-proposal rate** was 3.3 to 3.5% for the first
   revision's form, not "2.5 to 3%". Taken: the line is set by simulation
   on the registered form, 2.35 for 2.5% over both (s4's line search).
   This folder's own run reads 3.8% for F1 at 2.13.
2. **A drift of u biases the span's centre** (+0.003 at 0.998 for
   +2.3e-6 a step; 6.7 to 7.4% over both). Taken: the average's own mean
   of u (F6) decides, ū_P computed by `ema_common.u_bar_own`; F1 is
   recorded and decides nothing (draft lines 140-145, 214). s4 shows R at
   2.4% under that drift, bias -0.0001.
3. **The lag at 0.998** is 0.004 to 0.007 on the trends (0.024 at a
   constant slope), and the lag scenario should use the trend net of u.
   Taken: `kl_trends` fits both, s3 reads the lag on all four, s4
   simulates the lag of the trend net of u, and the draft states the
   power with the lag (0.80 and 0.46 at 0.02).
4. **The powers and sd(d_adj) from simulation, not the normal
   approximation.** Taken: the normal-approximation section is removed
   from s4, and every power and rate the draft gives is simulated.
5. **The "slower part" of the first revision's line 144** (100-step
   differences 0.043 against 0.055) was unsupported. Taken: replaced by
   the 27 probes at multiples of 100 (r -0.15 about the trend, -0.22 after
   u) and the slow AR(1)'s bound (0.018 to 0.024 within two units, s1),
   with its effect simulated (s4: +0.10 at 0.998, 2.3% over both).
6. **The 12-step time constant** belongs to u's 20-step window; after
   3.0 u the noise has no identified time constant. Taken: s1 profiles
   the noise left after u (every T from 1 to 200 within 0.5 units), and
   the draft says so (lines 15, 163-165).
7. **The shared stop's S range** starts at 4,722, since departure 14 is
   in effect from step 4,623 (36fc07a7). Taken (lines 6, 232-235, 505).
8. **12.2% is kept at 200 updates, not 11.3%** (that is 250); 0.998 keeps
   2.7%, not 2.6%. Taken (lines 134-135, 472).
9. **Summary item 4's "control variate fixed now"**: only the coefficient
   is. Taken (line 7).
10. **"+0.02 a floor" holds only under the second-order reading**, and
    reads +0.021 to +0.025 (+0.018 to +0.021 at a constant slope).
    Taken, with this folder's figures: +0.021 to +0.024 and +0.018 to
    +0.0205 (line 172), and the null's 0 less the lag beside it.

**Not taken, and why.**
- The check's fixes for findings 1 and 2 that keep F1 (a line of 2.25,
  and u's slope recorded as the safeguard against a drift): F6 removes the
  drift's bias at its source. F1 at 2.25 still fires 5.6% over both under
  a rise of 2.3e-6 a step (s4's line search; the check's own run reads
  6.4%).
- The check's own figures for F6 at 2.35 (2.5% over both, power 0.89 and
  0.88 at 0.02) are not the draft's. This folder's simulation reads 2.5%
  and 0.86 and 0.84. The check bootstraps u in blocks of random length
  (mean 100) and draws the noise left after u at sd 0.0226; this folder
  uses 200-step blocks and the GLS fit's 0.0235. Both set the line at
  2.35; the draft gives this folder's lower powers.
- `verify/` is kept as it ran, against the first revision; its line
  numbers are that revision's.
- `s0_freeze.py` was not run again: every script cuts the data where the
  draft does, so a later freeze would change no figure.
