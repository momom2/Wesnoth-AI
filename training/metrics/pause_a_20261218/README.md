# Pause A, 2026-12-18: the teaching's own mode profiled, and step 7's blockers read at 160M

Registered on 2026-12-18, before anything here runs, on the branch
`test/pause-a-20261218`. It is item R6 of the audit of 2026-12-18. Its
evidence is the audit's `profile-run-mode`,
`replay-identity-on-trained-big-network`, `dry-run-round-at-160m` and
`mem-levels`. The result lands in this file and in
`docs/large_network_prereg_20261204.md` whatever it says.

## Why

Three questions, which nothing on record answers:

1. **Where does a step of the teaching go, in the mode it runs in?** Since
   step 3,112 the teaching waits for the card at each copy only
   (`AMD_SERIALIZE_COPY=3`, departure 11). The only profile is the
   serialized one of 2026-12-15 (prereg, "2026-12-15, 08:57 to 10:38"),
   so every share quoted for the copies-only mode is extrapolated.
   - One-copy staging (audit R9) would cut the waits at each time step
     from about 27 to 2 or 3.
   - Whether card-to-card copies and fills also drain the queue in this
     mode decides what R9 must take in.
2. **Does the loop's pass replay the larger network's games closely
   enough?** Step 7's pass refuses a round whose replay reads above
   1e-4 (`tools/pg_game_pass.py`, REPLAY_KL_LIMIT, exit 3), and the loop
   then stops unattended.
   - At 160M the only reading is 2.13e-8, on random weights over 78
     decisions (`training/metrics/large_network_20261204/e2e_d1024_dist.txt`).
   - The small network reads 8.3 to 8.8e-6.
   - Trained weights at 160M were never read.
3. **Is step 7's card level of 3,300 MB right?** It was set from the
   teaching's pass. The loop's pass and play at 160M were never read
   with the code as it is (`docs/status.md`, "Not read yet"). The audit
   reads the pass's peak at about 4,950 to 5,350 MB (R10a), which would
   overrun the level.

## When and where

- **When:** in one pause of the teaching of at most about 60 minutes:
  - after the teaching has stopped at a step's edge on a STOP file in
    its folder;
  - before it is started again.

  The runner refuses to start otherwise. It holds the whole pause to 58
  minutes (`--pause-min`): a part whose cuts no longer fit does not
  start.
- **Read only:** the run's folder
  `C:\Users\momom2\wesnoth_runs\large_network\teaching`, and its pinned
  worktree `C:\Users\momom2\wesnoth_runs\worktrees\run-20261207`
  (698442d7). Nothing is written in either, not even bytecode.
- **Outputs:** they go to `C:\Users\momom2\wesnoth_runs\pause_a_20261218\`.
- **The pause is mine to run** (2026-12-16 ruling, "a short registered
  measurement on the card"), between two legs' steps.

## What runs

### Part (a): the profile in the run's own mode (about 10 minutes)

- **Code:** the run's own, the pinned worktree at 698442d7, imported
  through `--code`. Only the worker, `profile_group.py`, comes from this
  folder.
- **Mode:** `AMD_SERIALIZE_COPY=3` and no `AMD_SERIALIZE_KERNEL`, set by
  `scripts/local_machine.py`'s `tool_env` from `--wait-copies-only`, as
  `teach_legs_local.py` sets it for the run. The worker refuses any other
  mode.
- **Inputs:**
  - the run's latest `state.pt`, copied out first (its sha256 is
    recorded) and deleted after;
  - its `config.json`.
- **The group:** group 2 of chunk 75, dealt as `tools/pg_teach.py` deals
  it. It is the group the profile of 2026-12-15 and the copies-only test
  timed: 4 game-sides, 702 decisions and 178 time steps; 75.4 s at step
  2,206 in `log.jsonl`.
- **The run's settings:** layers kept together, as the run keeps them
  while the other programs hold under 3,400 MB; 3 replay workers.
- **Two takes, each its own process:**
  - **Timing:** two gradients of the group, of which the second is read
    (the first warms the allocator and the kernels). It reads:
    - the wall time per time step: a time step's forward segment plus
      its recomputation and backward segment, from host stamps at each
      call of the pass's step;
    - the share of the wall the card is busy: Windows' GPU engine
      counter of the tool's process tree, the mean over the take;
    - `host_copy.to_device`'s calls a time step, and the share of the
      wall spent inside them (each call waits for the card before and
      after its copy).
  - **Counts:** one gradient under the HIP runtime's API log
    (`AMD_LOG_LEVEL=3`, `AMD_LOG_MASK=0x80001`: API calls with
    timestamps, to `a_counts/amd_api.log`). The log is cut into time
    steps by marker calls: `hipRuntimeGetVersion` with the worker's own
    pointer argument, at the same points as the stamps. Per time step it
    counts:
    - host-to-card, card-to-host and card-to-card copies (sizes in
      three classes);
    - fills (`hipMemset*`), launches and synchronizations.

    The log slows the host, so this take's times are not read; its
    counts do not depend on speed.
- **Why not torch.profiler:** its device activity does not work on this
  build. `torch_hip.dll` carries the text "roctracer isn't available on
  Windows", and its operation times are not kernel times once launches
  do not wait. The worker records what the profiler offers in
  `profiler_probe.json` and does not use it.
- **Shares, not seconds:** the state differs from the one of 2026-12-15
  (step 2,300 then), so seconds are context only.
- **A check, not a rule:** the counting take's loss should equal the
  timing take's. On 2026-12-15 both modes read 1216.855224609375. A
  difference is recorded.

### Part (b): step 7 in small, at 160M (about 30 minutes)

- **Code:** main's at 1b4a86c5, which is this branch. Its code folders
  equal 698442d7's except the version. Nothing is modified.
- **Network:** `legs/step_004000/pi.pt`, or else the newest leg's
  (copied; sha256 recorded).
- **The play:** `scripts/simple_loop_local.py`'s `play_argv`, as the loop
  plays, unserialized as the loop's play runs:
  - the network on both sides, at temperature 1, with memory 64 and
    `--log-decisions`;
  - 16 games, seeds from 960,000,000, with `--jobs 64 --worker-games 8
    --inference-max-batch 32` (step 7's), fp16 serving;
  - a time budget of 16 minutes, cut at 20.
- **The pass:** `tools/pg_game_pass.py` with step 7's arguments
  (`--device cuda --fp16 --packed-trunk --workers 6 --streams 4
  --group-decisions 2600 --lam 0.99`), under `AMD_SERIALIZE_KERNEL=3`
  (`run_tool`'s default for it), cut at 15 minutes.
  - It runs over the 6 longest games of the 16 (12 game-sides, at least
    8, in at least 2 groups), linked with their results into
    `b_pass/games`.
  - The longest games fill the groups nearest their 2,600 decisions,
    which is where a pass peaks.
- **It reads:**
  - `replay.half_mean_square` from `grad.json`, or from
    `grad.refused.json` when the pass refuses at the limit;
  - torch's peak;
  - the peak of the tool's process tree on the card in Windows'
    counters, play and pass apart, read every 10 s;
  - the main memory the tree held, in case the card spilled.

### Throughout

- **Windows' counters are read in a side thread:** each reading is one
  `Get-Counter` call, about every 2 s in (a) and 10 s in (b)
  (`card_samples.jsonl`). The runner holds nothing on the card, so its
  tree's figures are the tool's.

## What decides (written before anything runs)

1. **The replay.** `replay.half_mean_square` is compared with 1e-4:
   - above it, step 7 cannot start as registered, since its pass would
     refuse its rounds. The cause is root-caused now, before the stored
     games run out;
   - at or under it, step 7's replay check clears at this leg.
2. **The memory.** The largest of the play's and the pass's peaks
   (Windows' dedicated memory of the tool's tree) is compared with
   4,376 MB, which is 8,176 − 3,300 − 500:
   - above it, step 7's memory level is reset by the levels' rule: the
     level becomes 8,176 − peak − 500 MB, and R10a's fixes are weighed
     against it;
   - otherwise the level holds;
   - a part during which the card held within 150 MB of its 8,176 MB
     may have spilled: its peak is a floor and the rule is not read.
3. **The copies (R9's design).** The counting take's median per time
   step of card-to-card copies plus fills is compared with 3:
   - at 3 or more, R9 must take them in as well, or it cannot bring a
     step to 2 or 3 drains;
   - under 3, R9 stages the host's data in one copy, as designed.

   **R9's ceiling:** the timing take's idle share (1 − busy) bounds what
   removing drains can gain. Under 4%, R9's stated low end, R9 is not
   built in D13.

## Stops

- **A fault ends the pause at once.** It is any of:
  - a display reset since the part began (System event 4101);
  - a start of the display driver (a driver update);
  - a HIP error in a tool's output or in the play's server logs;
  - a tool ended by a crash (a status over 255);
  - the timing take past its cut of 6 minutes, where about 3.5 are
    expected.

  When one comes, `FAULT` says what happened and what to do before the
  teaching goes on:
  - if it came in (a), without the launch wait, write `LAUNCH_WAIT` in
    the run's folder (`CLAUDE.md`, "The desktop's GPU");
  - check the card;
  - if HIP is wedged, restart the machine with the STOP file in place.
- **The user's programs on the card stop a part** when they use 25% of
  an engine or hold above the part's level, twice in a row: 3,400 MB in
  (a), the run's level for layers kept together; 3,300 MB in (b),
  step 7's. A part does not start while they do, waiting up to 10
  minutes. Nothing is run again: the teaching goes first.
- **A file `ABORT` in the output folder** stops the pause the same way.
- **If `LAUNCH_WAIT` stands in the run's folder, (a) does not run:** the
  run is serialized until its cause is found, and nothing runs meanwhile
  with launches that do not wait.
- **Cuts:**

  | Part | Cut |
  |---|---|
  | (a) timing | 6 min |
  | (a) counts | 7 min, plus about 3 to read its log |
  | (b) play | 20 min (budget 16) |
  | (b) pass | 15 min |

- **No new kernel:** every kernel is the run's own, the teaching's pass
  in (a) and the loop's play and pass in (b), all run before at these
  sizes (`training/metrics/large_network_20261204/`). None comes near
  the 2 s a stall may last. The API log adds host time only.

## What it does not show

- **The busy share is sampled:** Windows' counter covers about 1 s of
  every 2 s. It is not a device trace.
- **The per-step times are host stamps,** taken without any added wait.
  The host can run ahead of the card between two copies that wait for
  it, so a stamp may lag the card by the work queued since the last such
  copy. A time step makes about 13 of them (the audit's count, R9), and
  the pass's own clock waits at both ends of the take, so the take's
  time is exact.
- **The copies are the runtime's API calls.** A copy torch makes inside
  a kernel is not one. A call whose kind the log does not name is
  counted as `memcpy_unknown`.
- **One group at one state.** Other groups differ in size and in their
  shares.
- **The play is a floor.** It had 16 games in flight, not 64:
  `play_argv` caps the jobs at the games. Its forwards held at most 16
  positions, not 32, so its peak is a floor for step 7's play. The cap
  of 32 is still unread, and so are two servers at once (the past-self
  games: R6's optional item c, not run here).
- **One leg.** The replay is read on 12 game-sides of one leg's network,
  not the network the teaching ends with. Repeat (b) near the data's
  end.

## Running it

After the teaching has stopped on its STOP file and its runner has
exited, from PowerShell in `C:\Users\momom2\wt\pausea`:

    $env:HIP_VISIBLE_DEVICES='1'
    & C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe training\metrics\pause_a_20261218\run_pause_a.py --out C:\Users\momom2\wesnoth_runs\pause_a_20261218

- **Before (a) and (b):** the runner checks:
  - the STOP file;
  - that no runner or tool of the run is alive (the chain included),
    and no other job on the card;
  - the code identities;
  - the Rust wheel;
  - the disk.
- **Parts:** `--parts a` or `--parts b` runs one part alone.
- **After it ends:** remove the STOP file and start the chain again
  (`C:\Users\momom2\wesnoth_runs\tools\launch_chain_20261207.ps1`). It
  goes on from its markers.

## Outputs

All in the output folder:

| File | What |
|---|---|
| `runner.log` | the runner's lines |
| `preflight.json` | the checks |
| `card_samples.jsonl` | Windows' readings |
| `a_timing/`, `a_counts/` | the worker's `head.json`, `takes.jsonl`, `markers.json`, the API log and `counts.json` |
| `a_*.log` | the tools' output |
| `b_play/games_self/` | the games, with the server's logs and stats |
| `b_pass/grad.json` | the pass's summary (the gradient is deleted) |
| `results.json` | every reading and the rules' verdicts |
| `summary.txt` | the short version |

## Exit status

| Status | Meaning |
|---|---|
| 0 | every part asked was read and its rules applied |
| 2 | not started (a check failed), or stopped for the user's programs, the pause's length or ABORT |
| 3 | a part could not be read (`summary.txt` says which and why) |
| 5 | a fault |

## Result

Not run yet.
