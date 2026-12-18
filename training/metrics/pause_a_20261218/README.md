# Pause A, 2026-12-18: the teaching's own mode profiled, and step 7's blockers read at 160M

Registered on `main` before anything here runs:
`docs/large_network_prereg_20261204.md`, entry "2026-12-18, written at
16:05: a pause on the card after the fourth leg's match" (e18ba7ac,
0.52.10). This file is that entry's detail, written on the branch
`test/pause-a-20261218` before anything runs. Where the two differ, the
entry on `main` stands. The result lands in this file and in that entry
whatever it says.

It is item R6 of the audit of 2026-12-18. Its evidence is the audit's
`profile-run-mode`, `replay-identity-on-trained-big-network`,
`dry-run-round-at-160m` and `mem-levels`.

**What this file adds to the entry on `main`** (to go into it as a dated
line before the pause runs, since records land on `main`):

> Pause A's rules in detail (`training/metrics/pause_a_20261218/README.md`
> at the branch's tip, "What decides"): the memory rule reads one way
> only. A peak above 4,376 MB resets step 7's level; a peak under it does
> not say the level holds, since the past-self form (two 160M servers),
> forwards of 32 positions and step 7's heaviest step are not read here.
> The copies rule: R9 must take in the card-to-card copies, fills,
> host-to-host copies and copies of unread kind if their median is 3 or
> more a time step; the timing take's idle share under 4% means R9 is not
> built in D13. A pass that refuses for any reason other than the replay
> is a blocker for step 7 too. Any end of a take of (a) that the runner
> does not read as ordinary means LAUNCH_WAIT in the run's folder before
> the teaching goes on.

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
    its folder whose text begins with `pause A` (a STOP the run writes
    for a fault is never taken for the pause);
  - before it is started again.

  The runner refuses to start otherwise. It holds the whole pause to 58
  minutes (`--pause-min`): a part whose cuts no longer fit does not
  start.
- **Read only:** the run's folder
  `C:\Users\momom2\wesnoth_runs\large_network\teaching`, and its pinned
  worktree `C:\Users\momom2\wesnoth_runs\worktrees\run-20261207`
  (698442d7). Nothing is written in either, not even bytecode.
- **Outputs:** they go to `C:\Users\momom2\wesnoth_runs\pause_a_20261218\`,
  which must be empty (a start refused at the checks is moved aside into
  `refused_<time>\` by the next start).
- **The pause is mine to run** (2026-12-16 ruling, "a short registered
  measurement on the card"), between two legs' steps.

## What runs

### Part (a): the profile in the run's own mode (about 10 minutes)

- **Code:** the run's own, the pinned worktree at 698442d7, imported
  through `--code`. Only the worker, `profile_group.py`, comes from this
  folder; the runner, which sets the worker's environment and reads the
  card, runs from this checkout (`scripts/local_machine.py`'s `tool_env`
  is the same code at 698442d7 and here).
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
  while the other programs hold under 3,400 MB; 3 replay workers. Before
  each take the loader keeps the group's own games alone, so the take
  replays the next group's beside it, as every step of the run does.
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
      after its copy);
    - the take's seconds a time step against the run's own copies-only
      steps of its size (`log.jsonl` from step 3,112, layers kept
      together, time steps within 15%). The difference is recorded: the
      take stands for the run only if the two agree.
  - **Counts:** one gradient under the HIP runtime's API log
    (`AMD_LOG_LEVEL=3`, `AMD_LOG_MASK=1`, LOG_API alone, to
    `a_counts/amd_api.log`). Every line carries the runtime's stamp in
    microseconds and the calling thread, so each call's host time is its
    return's stamp less its entry's, paired on its thread. The log is cut
    into time steps by marker calls: `hipRuntimeGetVersion` with the
    worker's own pointer argument, at the same points as the stamps.
    Each point's label goes to `markers.txt` before its marker call, so a
    take cut short keeps the counts of what it reached. The marker binds
    only to the venv's HIP runtime already loaded in the process
    (`GetModuleHandleW`), else torch's `hipMemGetInfo`. Per time step it
    counts:
    - host-to-card, card-to-host, card-to-card and host-to-host copies,
      and copies of default or unread kind (sizes in three classes);
    - fills (`hipMemset*`), launches and synchronizations;
    - each kind's host time, the copies and fills one by one.

    The log slows the host, so this take's times are not read; its
    counts do not depend on speed. The log is read on the CPU after the
    card is let go (at most 10 minutes, at Idle priority).
- **Why not torch.profiler:** its device activity does not work on this
  build. `torch_hip.dll` carries the text "roctracer isn't available on
  Windows" (checked again after the card is let go, in `results.json`),
  and its operation times are not kernel times once launches do not
  wait. Nothing of it runs on the card here.
- **Shares, not seconds:** the state differs from the one of 2026-12-15
  (step 2,300 then), so seconds are context only.
- **A check, not a rule:** the counting take's loss should equal the
  timing take's. On 2026-12-15 both modes read 1216.855224609375. A
  difference is recorded.

### Part (b): step 7 in small, at 160M (about 35 minutes)

- **Code:** main's at d14dfc12 (0.53.1), merged into this branch, which
  step 7 will run. Beside 698442d7 it holds the loop pass's total kept on
  the host and its resumable save (0.53.0) and the server's fair order
  (0.52.12): this part is their first run on the card. Nothing is
  modified.
- **Every kernel serialized** (`AMD_SERIALIZE_KERNEL=3`), the play
  included, as the entry on `main` registers. The wait changes no number
  the play computes; it only slows it.
- **Network:** `legs/step_004000/pi.pt`, or else the newest leg's
  (copied; sha256 recorded).
- **The play:** `scripts/simple_loop_local.py`'s `play_argv`, as the loop
  plays:
  - the network on both sides, at temperature 1, with memory 64 and
    `--log-decisions`;
  - 16 games, seeds from 960,000,000, with `--jobs 64 --worker-games 8
    --inference-max-batch 8`, fp16 serving. The cap is the legs'
    matches' (departure 7), not step 7's 32: the run's session asked that
    no forward of the pause be larger than the matches have run on this
    card (its condition 3, 2026-12-18);
  - a time budget of 16 minutes, cut at 20.
- **The pass:** `tools/pg_game_pass.py`'s own `main`, with step 7's
  arguments (`--device cuda --fp16 --packed-trunk --workers 6 --streams 4
  --group-decisions 2600 --lam 0.99`), cut at 15 minutes. It runs through
  `pass_tokens.py`, which changes nothing of it and notes each step's
  packed tokens (the first dimension of the packed trunk's input).
  - It runs over the 6 longest games of the 16 (12 game-sides, at least
    8, in at least 2 groups), linked with their results into
    `b_pass/games`.
  - The longest games fill the groups nearest their 2,600 decisions,
    which is where a pass peaks.
- **It reads:**
  - `replay.half_mean_square` from `grad.json`, or from
    `grad.refused.json` when the pass refuses, and the refusal's reason
    (`PG_GAME_PASS_REFUSED` in `b_pass.log`);
  - torch's peak;
  - the largest group's decisions and time steps, and the heaviest
    step's tokens;
  - the peak of the tool's process tree on the card in Windows'
    counters, play and pass apart, read every 10 s;
  - the play's largest forward (the server's `batch_hist`);
  - the main memory the tree held, in case the card spilled.

### Throughout

- **Windows' counters are read in a side thread:** each reading is one
  `Get-Counter` call (about 1 s), every 3 s in (a) and 10 s in (b)
  (`card_samples.jsonl`). The runner holds nothing on the card, so its
  tree's figures are the tool's.
- **The machine is kept awake** while the runner lives
  (`SetThreadExecutionState`, `scripts/local_machine.py`'s
  `keep_awake`): the chain's request ends with the chain, and an idle
  machine may otherwise sleep mid-part.

## What decides (written before anything runs)

1. **The replay.**
   - A pass that refuses for any reason other than the replay (the
     decisions it trained against the logs', `tools/pg_game_pass.py`) is
     a blocker: step 7's pass would refuse its rounds the same way, and
     the cause is found now.
   - Otherwise `replay.half_mean_square` is compared with 1e-4. Above
     it, step 7 cannot start as registered, since its pass would refuse
     its rounds: the cause is found now, before the stored games run
     out. At or under it, step 7's replay check clears at this leg.
2. **The memory, one way only.** The largest of the play's and the
   pass's peaks (Windows' dedicated memory of the tool's tree) is
   compared with 4,376 MB, which is 8,176 − 3,300 − 500:
   - above it, step 7's memory level is reset by the levels' rule: the
     level becomes 8,176 − peak − 500 MB, and R10a's fixes are weighed
     against it;
   - under it, the verdict is "not exceeded by the parts read", never
     that the level holds. It names what step 7 runs that was not read:
     the past-self form (26 of a round's 128 games against a past self,
     so two 160M servers on the card at once), forwards of 32 positions
     (the play's are capped at 8), and step 7's
     heaviest step. For the last, the pass's peak is carried to the
     heaviest step counted on 2026-12-14 (3,542 tokens) at departure 9's
     0.37 MB a token of torch's count, times the 1.185 torch reserves
     (0.44 MB a token in Windows' count), and the result is set against
     4,376;
   - a part during which the card held within 150 MB of its 8,176 MB
     may have spilled: its peak is a floor and the rule is not read.
3. **The copies (R9's design).** The counting take's median per time
   step of the copy and fill commands that staging the host's data in
   one copy does not take in by itself is compared with 3. They are the
   card-to-card copies, the host-to-host copies, the fills, and the
   copies whose kind is default or not read, counted as such:
   - at 3 or more, R9 must take them in as well, or it cannot bring a
     step to 2 or 3 drains. Their host times, read apart by kind, show
     whether each drains (a draining call's time holds the work queued
     before it);
   - under 3, R9 stages the host's data in one copy, as designed.

   **R9's ceiling:** the timing take's idle share (1 − busy) bounds what
   removing drains can gain. Under 4%, R9's stated low end, R9 is not
   built in D13.

## Stops

- **The pause does not start** (exit 2, nothing on the card) when:
  - the STOP file is missing, or does not begin with `pause A`;
  - `LAUNCH_WAIT` or `LEG_OPEN` stands in the run's folder;
  - a tool of the run, or another card job, is alive;
  - Windows logged a display reset or a start of the display driver in
    the last hour, or a count could not be read;
  - the code is not as registered, or the disk is short.
- **Before each part** the same markers and processes are read again
  (a change stops the pause, exit 2), and a display reset or a start of
  the driver since the pause began is a fault.
- **A fault ends the pause at once.** It is any of:
  - a display reset since the part began (System event 4101), or a
    count that could not be read;
  - a start of the display driver (a driver update);
  - a HIP error in a tool's output or in the play's server logs;
  - a tool ended by a crash (a status over 255);
  - the timing take past its cut of 6 minutes, where about 3.5 are
    expected;
  - the counting take past its cut of 7 minutes with no call added to
    its log since the poll 15 s before (a hang, not the log's slowness).
- **The takes of (a) leave `OPEN` in the output folder** while their
  launches are not waited for, as the run's legs leave `LEG_OPEN`. It is
  removed once the runner has read the take's end. Ordinary ends are a
  status of 0 or 2, or a stop of the runner's own (the user's programs,
  ABORT), with no reset, no driver start and no HIP error. Every other
  end is written to `NOT_ORDINARY`:
  - another status;
  - the counting take cut while its log still grew;
  - an error of the runner's;
  - a fault.

  `OPEN` left standing means a runner killed mid-take, or a machine
  that went down. Any of these means `LAUNCH_WAIT` goes into the run's
  folder before the teaching goes on (`CLAUDE.md`, "The desktop's GPU";
  the entry on `main`, "Kill criteria"). Its text is the end's, and the
  run then goes on serialized until the cause is found and recorded.
  `--check-relaunch` says so.
- **After a fault:** check the card with a small serialized product; if
  HIP is wedged, restart the machine with the STOP file in place.
- **The user's programs on the card stop a part** when they use 25% of
  an engine or hold above the part's level, twice in a row: 3,400 MB in
  (a), the run's level for layers kept together; 3,300 MB in (b),
  step 7's. A part does not start while they do, waiting up to 10
  minutes. Nothing is run again: the teaching goes first.
- **A file `ABORT` in the output folder** stops the pause the same way.
- **Cuts:**

  | Part | Cut |
  |---|---|
  | (a) timing | 6 min |
  | (a) counts | 7 min |
  | (b) play | 20 min (budget 16) |
  | (b) pass | 15 min |
  | the API log's reading, on the CPU after the card | 10 min |

- **No new kernel:** every kernel is the run's own, the teaching's pass
  in (a) and the loop's play and pass in (b), all run before at these
  sizes (`training/metrics/large_network_20261204/`). None comes near
  the 2 s a stall may last. The API log adds host time only.

## What it does not show

- **The busy share is sampled:** Windows' counter covers about 1 s of
  every 3 s. It is not a device trace.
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
- **The play's peak is a floor for step 7's play.** It had 16 games in
  flight, not 64, since `play_argv` caps the jobs at the games, and its
  forwards are capped at 8 positions, not 32. The cap of 32 is still
  unread, and so are two servers at once (the past-self games: R6's
  optional item c, not run here).
- **The pass's peak is read on 12 game-sides,** whose heaviest step is
  likely lighter than a 128-game round's. Departure 9's slope carries
  it to the heaviest step counted on the teaching's games; step 7's own
  games are not counted.
- **One leg.** The replay is read on 12 game-sides of one leg's network,
  not the network the teaching ends with. Repeat (b) near the data's
  end.

## Running it

1. **Stop the teaching** with a STOP file whose text begins with
   `pause A`, for example (Bash):

       printf 'pause A, 2026-12-18: the registered pause (training/metrics/pause_a_20261218)\n' > C:/Users/momom2/wesnoth_runs/large_network/teaching/STOP

   Wait until the teaching's runner and the chain have exited (no
   python process with `chain_20261207`, `teach_legs_local` or
   `pg_teach` in its command line).
2. **Start the runner detached,** from PowerShell in
   `C:\Users\momom2\wt\pausea`:

       powershell -NoProfile -File training\metrics\pause_a_20261218\launch_pause_a.ps1

   It starts `run_pause_a.py` through WMI with `HIP_VISIBLE_DEVICES=1`,
   its console in `C:\Users\momom2\wesnoth_runs\pause_a_20261218.console.log`.
   Do not run the runner in the foreground of a call that can be cut: a
   runner killed on Windows leaves its tools on the card unwatched. A
   Bash call with `run_in_background`, waited on for its exit code, is
   the other safe way.
3. **Wait** for `ENDED` in the output folder (its first word is the
   exit status), following `runner.log`. `CARD_DONE` comes first: from
   it on nothing of the pause is on the card, and the runner reads the
   API log on the CPU at Idle priority.
4. **Before removing the STOP file,** once `CARD_DONE` or `ENDED`
   stands:

       C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe training\metrics\pause_a_20261218\run_pause_a.py --check-relaunch

   Status 0: remove the STOP file and start the chain again
   (`C:\Users\momom2\wesnoth_runs\tools\launch_chain_20261207.ps1`); it
   goes on from its markers. Status 4: it prints what stands (a process
   alive, `OPEN`, `NOT_ORDINARY`, `FAULT`) and what to do first, for
   example writing `LAUNCH_WAIT` in the run's folder.
- **Parts:** `--parts a` or `--parts b` runs one part alone.
- **Before (a) and (b):** the runner checks everything under "Stops",
  then the Rust wheel and the disk.

## Outputs

All in the output folder:

| File | What |
|---|---|
| `runner.log` | the runner's lines |
| `preflight.json` | the checks |
| `card_samples.jsonl` | Windows' readings |
| `a_timing/`, `a_counts/` | the worker's `head.json`, `takes.jsonl`, `markers.json`, `markers.txt`, the API log and `counts.json` |
| `a_*.log`, `b_*.log` | the tools' output |
| `b_play/games_self/` | the games, with the server's logs and stats |
| `b_pass/grad.json` or `grad.refused.json` | the pass's summary (the gradient is deleted) |
| `b_pass/tokens.json` | each group's heaviest step in tokens |
| `OPEN` | while a take of (a) runs; left standing, an end no runner read |
| `NOT_ORDINARY`, `FAULT` | ends that mean `LAUNCH_WAIT` in the run's folder |
| `CARD_DONE` | nothing of the pause is on the card from here on |
| `results.json` | every reading and the rules' verdicts |
| `summary.txt` | the short version |
| `ENDED` | the exit status and why |

## Exit status

| Status | Meaning |
|---|---|
| 0 | every part asked was read and its rules applied |
| 2 | not started (a check failed), or stopped for the user's programs, the pause's length, ABORT or a change in the run's folder |
| 3 | a part could not be read (`summary.txt` says which and why) |
| 5 | a fault |
| 4 | `--check-relaunch` only: something stands before the teaching may start again |

## Result

**Read, 2026-12-18, 18:27:49 to 18:45:19** (exit 0, "read"; the relaunch
check: exit 0, "clear"). The run had stopped after the step-4,000 match
(its STOP at 17:19:45, its runner gone at 18:26). No part faulted, none
ended out of the ordinary, and no display reset or driver start fell in
any part. The figures are in `result/` (`results.json`, `summary.txt`,
`a_counts.json`, `b_grad.json`, `b_tokens.json`); the API log (836 MB)
stays in the output folder.

- **(a) The run's own step, waiting at each copy only, on 698442d7:**
  - **Timing** (one group: 4 game-sides, 702 decisions, 178 time
    steps): 60.4 s and 57.8 s for the two read takes, 0.340 and 0.325 s
    a time step; the card busy 88% and 92% (Windows' engine readings).
    Against the run's own 188 copies-only steps of the group's size:
    -0.2% a time step, so the pause's take is the run's step.
    `to_device` was called 13 times a time step and held 1.3 to 1.5% of
    the wall.
  - **Counts** (the runtime's API log, 359 of 359 markers, complete),
    medians a time step, forward and backward: 13 copies from the host,
    1 to it, 18 on the card, 48 fills (all in the backward), 26 waits
    for the whole card (16 in the forward, 10 in the backward), and
    2,123 launches.
  - **The rules for R9** (one staged copy of the host's data a step):
    - **Ceiling:** the card idles 8.4% of a step, so R9 gains at most
      that. It is above the 4% under which R9 is not built.
    - **Design:** 66 copies and fills a time step are not staged from
      the host (18 on the card and 48 fills; 3 or more), so R9 must
      take them in, or it cannot bring a step down to 2 or 3 drains.
- **(b) Main at d14dfc12 on the card, serialized, the network at step
  4,000:**
  - **The play:** 16 games of the network against itself at
    temperature 1 in 242 s, all with a result, through the server that
    reads the games it has read least recently first, forwards of at
    most 8 positions; peak 1,986 MB in Windows' count.
  - **The pass** (the loop's, with its total on the host): 12
    game-sides, 4,467 decisions in 3 groups (the largest 2,294
    decisions and 646 time steps; its heaviest step held 2,305 tokens),
    no refusal; peak 3,088 MB in Windows' count, 2,462 MB in torch's.
    The replay's half mean square was 1.01e-06: step 7's replay check
    clears at this leg.
  - **Memory, the one-way rule:** neither part reached 4,376 MB, so
    step 7 does not need a reset of its level from what was read. Not
    read: the past-self form (two 160M servers on the card at once, 26
    of step 7's 128 games a round), forwards of 32 positions, and step
    7's heaviest step (3,542 tokens by departure 9's count, about 3,630
    MB at 0.44 MB a token, under 4,376).
- **After the pause, before the run went on:** the in-process readings
  of Windows that departure 12 brings
  (`training/metrics/pdh_beside_hip_20261218/pdh_beside_hip.py`, at
  62120b1f, registered on `main` at 124af4a9) ran beside a ROCm context
  at 18:45:33 for 12 s and passed (exit 0): 2,000 memory readings, every
  one answered (0.3 ms at the median, 0.8 ms at most, with and without
  kernels queued), the process's own memory seen in each (1,203 to
  1,310 MB), and 40 readings of the resets (10.5 ms at the median), none
  counted. `result/pdh_beside_hip.json`.
