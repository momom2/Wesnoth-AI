# What the desktop can do with a larger network (2026-12-04)

Step 1 of `docs/large_network_prereg_20261204.md`. The readings and what
they decide are in that document's Results; this folder holds what
produced them.

- `make_random_ckpt.py`: a checkpoint of another shape with freshly
  initialised weights, in the loop's checkpoint format. It prints the
  parameter counts.
- `time_pass.py`: runs the loop's gradient pass (`tools/pg_game_pass.py`)
  on stored games with such a checkpoint, timing only. The gradient is
  not written, and the pass's replay check refuses at the end, as it
  must: the weights are not the ones that played.
- `pass_guarded.ps1`, `play_guarded.ps1`: one run of the pass or of the
  play under a guard. The run does not start when the card is in use,
  and it is stopped when another program takes memory on the card, when
  the run itself spills out of the card, or past its minutes.
- `pass_d384_s4b.txt`, `pass_d384_s16.txt`, `pass_d768_s4b.txt`,
  `pass_d1024_s1.txt`, `pass_d1024_s4b.txt`, `pass_d1024_s8.txt`: the
  pass under the guard at each shape and group size (stdout, then
  stderr). `pass_d1024_s16.txt` is the run that spilled out of the card
  and was stopped.
- `play_d384_j96.txt`, `play_d1024_j96_b16.txt`,
  `play_d1024_j64_b32.txt`: the play's server counters every 30 s, and
  its log. Each run was cut after a few minutes: random play does not
  end its games.
- `pass_d384_s4.txt`, `pass_d768_s4.txt`: the first readings, replaced
  (taken shortly before a game of the user's was found on the card; the
  re-takes are 1.7 and 2.2 times faster). `pass_d1024_s4.txt`: the run
  that game interrupted. Void.

The command of each pass, from the repository's root, in the ROCm venv
(the guard scripts build it, and the play's):

    HIP_VISIBLE_DEVICES=1 AMD_SERIALIZE_KERNEL=3 python -u time_pass.py . \
        <sha256 of round_1026/pi.pt> --checkpoint random_<shape>.pt \
        --games <run>/round_1027/games_self --out grad.pt --device cuda \
        --fp16 --packed-trunk --workers 6 --streams 4 \
        --group-decisions 8192 --lam 0.99 --limit-games 2

## The distance term (step 3, 2026-12-04)

What produced step 3's readings (the registration's Results hold them).
The code is `wesnoth_ai/attention_distance.py` and
`wesnoth_ai/hip_distance.py`.

- `same_code.py`, `same_code.json`: the attention kernels without the
  term compile to the instructions they had before their templates
  gained the term's flag. All ten are compared with 947e881d: the
  forward, its log-sum-exp and bias variants and the backward's two, at
  head sizes 32 and 64. No GPU is used.

      python same_code.py --root <repo> --objdump <ROCm venv>/Lib/site-packages/_rocm_sdk_core/lib/llvm/bin/llvm-objdump.exe --out same_code.json

- `make_random_ckpt.py` takes a last argument, `distance`: the network
  then has the term, its table drawn at unit scale. The other weights
  are those of the checkpoint made without it (the same seed).
- `pass_guarded.ps1` and `play_guarded.ps1` take `-Repo`, the checkout
  whose code runs (the main checkout when it is not given).
- `pass_d1024_s8_dist.txt`: the pass at the registered shape with the
  term, 8 game-sides in a group. `pass_d1024_s8_retake.txt`: the same
  pass without the term, started five minutes after it ended.
- `play_d1024_j64_b32_dist.txt` and `play_d1024_j64_b32_retake.txt`:
  the play with the term and without it, one after the other.
- `e2e_d1024_dist.txt`: the network with the term plays 8 games of 3
  turns through the inference server, and the gradient pass runs on 4
  of them with its replay check on. The pass reproduces the
  probabilities the players logged.

## The teaching (step 4, 2026-12-04)

The tool is `tools/pg_teach.py`, its desktop runner
`scripts/teach_local.py`, and the fresh network's maker
`tools/fresh_network.py`. The registration holds what the teaching is and
what its small run decides.

- `teach_guarded.ps1`: the teaching on the RX 6600 under a guard. It does
  not start when the card is in use. When another program takes memory
  on the card it writes a STOP file, so the tool saves its state after
  the step in flight and ends; the run is killed only when it has not
  ended ten minutes later, when it spills out of the card, or past its
  minutes. `-Overlay` names a folder whose Rust wheel is read ahead of
  the venv's, for a branch whose core is newer than the installed one.

      teach_guarded.ps1 -Repo <checkout> -Out <teaching dir> -Start <fresh.pt> -Minutes 120

- The fresh network of the registered shape:

      python tools/fresh_network.py --vocabulary <run>/round_1027/pi.pt --out fresh_d1024_l12_seed20261204.pt --seed 20261204 --d-model 1024 --layers 12 --heads 16 --d-ff 4096 --unit-row-version 3 --attention-distance

**The small run** (2026-12-04, 14:47 to 16:55; the registration's step 4):
`teach_small/` holds its `config.json`, `log.jsonl` (a line a step),
`probe.jsonl` (the held-out readings), `console_err.txt` (the tool's own
lines), `guard.txt` (the guard's verdict and the card's memory) and
`summary.txt`.

- `teach_summary.py <teaching dir>` prints `summary.txt`: the held-out
  readings, what the steps cost, and every step's line.
- `leg_end.py <the run's teaching folder> <first step> <last step>` prints
  the readings due when a leg ends, from the run's logs: the time, the KL and
  the held-out readings, the averages' cost lines, overflowed steps (from
  the tool's log since 2026-12-24), steps taken again against their first
  takes, with a verdict by item 16's criterion, and the tool's warnings.
  With `--against <a result.json of two_steps_both_ways.py>` in place of
  the two steps, it reads the run's steps against the same ones computed
  with the wait at each launch, by the same criterion.
- `group_sizes.py <run dir> <checkout>` (`teach_small/group_sizes.txt`)
  reads how long the stored game-sides are from the games' summaries
  and deals them as the pass does, in a shuffled order of its own: how
  many decisions a group holds, with and without a cap. A group's
  decisions are what the card's memory follows, so the guard takes
  `-GroupDecisions` (the tool's `--group-decisions`; the small run ran
  with the tool's default, 8192).

## The teaching itself (step 5, 2026-12-07)

- `chain_20261207.py`: the runs registered on 2026-12-07, one after the
  other, each when the card is free of the user's own programs. First
  the RX 6600's kernel tests; then the simple loop's departure 13 (round
  1027 widened to the unit rows of version 3, its match, rounds 1028 to
  1040); then the teaching in legs, with a match after each
  (`scripts/teach_legs_local.py`). Its docstring lists the parts; each
  leaves a marker and a line in `wesnoth_runs/chain_20261207/`. It runs
  from a worktree pinned at the launch's commit and is started by
  `wesnoth_runs/tools/launch_chain_20261207.ps1`, which is outside the
  repository like the simple loop's `relaunch_main.ps1`. Its teaching
  keeps two averages of the weights, at decays 0.99 and 0.998
  (`--ema-decays`), read on the probe's games every 500 steps
  (`tools/pg_ema.py`; every 200 before the pin's move that brings this
  text into the run); in the run since step 5,201. The 0.998 average
  plays the legs' matches in the last weights' place (`--match-average`)
  from step 8,000 on; in the run's code since step 7,052.
