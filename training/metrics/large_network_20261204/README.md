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
