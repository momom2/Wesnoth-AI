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
- `pass_d384_s4.txt`, `pass_d768_s4.txt`: the pass over 2 games of round
  1027 (4 game-sides, 1,352 decisions, 415 steps) at today's shape and at
  768 wide, 12 layers. The first log's last line counts the first step in
  its "longest": the script separated the warm-up from the next run on.
- `pass_d1024_s4.txt`: the same at the registered shape, stopped after 12
  minutes without a result: a game of the user's had taken the card. Void.

The command of each run, from the repository's root, in the ROCm venv:

    HIP_VISIBLE_DEVICES=1 AMD_SERIALIZE_KERNEL=3 python -u time_pass.py . \
        <sha256 of round_1026/pi.pt> --checkpoint random_<shape>.pt \
        --games <run>/round_1027/games_self --out grad.pt --device cuda \
        --fp16 --packed-trunk --workers 6 --streams 4 \
        --group-decisions 8192 --lam 0.99 --limit-games 2
