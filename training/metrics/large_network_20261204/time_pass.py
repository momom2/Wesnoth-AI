"""Time the loop's gradient pass (tools/pg_game_pass.py) on stored games
with a checkpoint that did not play them. Timing only:
- the pass takes the stored game-sides as the checkpoint's own (the sha256
  of the checkpoint that played them is given in its place);
- the gradient is not written;
- the pass's replay check refuses at the end, as it must: the weights are
  not the ones that played.

Reported: the card's memory before, each group's time (the pass's own
log), the longest single forward step, the peak memory, and display-driver
resets since the start.

usage: time_pass.py <repo root> <sha256 of the checkpoint that played> <pg_game_pass arguments...>
"""
import json
import sys
import time
from pathlib import Path


def main() -> None:
    import torch

    root = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "tools"))
    sys.path.insert(0, str(root / "scripts"))
    played_sha = sys.argv[2]
    argv = sys.argv[3:]
    started = time.time()

    import tools.eval_provenance as provenance
    import tools.pg_game_pass as gp

    checkpoint = Path(argv[argv.index("--checkpoint") + 1]).resolve()
    real_sha = provenance.file_sha256

    def sha_for_timing(path):
        return played_sha if Path(path).resolve() == checkpoint else real_sha(path)

    provenance.file_sha256 = sha_for_timing

    steps = {"n": 0, "longest": 0.0, "total": 0.0}
    durations: list = []
    real_step = gp.GamePass._step

    def timed_step(self, *args, **kwargs):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t = time.perf_counter()
        out = real_step(self, *args, **kwargs)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t
        steps["n"] += 1
        steps["total"] += dt
        steps["longest"] = max(steps["longest"], dt)
        durations.append(dt)
        return out

    gp.GamePass._step = timed_step

    def report_only(result, out):
        keep = {k: result.get(k) for k in ("game_sides", "games", "decisions", "skipped_sides", "seconds", "rate",
                                           "peak_memory_mb", "groups", "finite", "loss_scale")}
        print("RESULT " + json.dumps(keep, default=str), flush=True)

    gp.save_grad = report_only

    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"card memory before: {free / 2 ** 20:.0f} MB free of {total / 2 ** 20:.0f} MB", flush=True)
    code = gp.main(argv)
    print(f"exit code {code} (3 = the replay check refused, expected with weights that did not play)")
    # The backward's recomputation of a step stops early inside the step
    # (torch.utils.checkpoint), so only the forward steps are timed here.
    later = sorted(durations[5:], reverse=True)
    print(f"forward steps timed: {steps['n']}, mean {steps['total'] / max(1, steps['n']):.3f} s; "
          f"the first five {[round(d, 3) for d in durations[:5]]}; "
          f"the three longest after them {[round(d, 3) for d in later[:3]]}")
    try:
        from local_machine import display_resets_since
        print("display-driver resets since the start:", display_resets_since(started))
    except Exception as e:  # noqa: BLE001
        print("display-driver resets: not read:", repr(e))


if __name__ == "__main__":
    main()
