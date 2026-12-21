"""D1: how far the teaching's weights moved between the legs' checkpoints
(training/metrics/gap_levers_20261219/levers.md, "Cheap readings", D1).

For each pair of consecutive legs' checkpoints (legs/step_00N000/pi.pt in
the run's folder, read only, weights_only=True), the distance between the
two networks over the trained parameters only, the ones the teaching's
`update_norm` covers: `named_model_parameters` of the network built from
the first checkpoint (wesnoth_ai/param_groups.py; tools/pg_teach.py builds
its optimizer over the same list). The buffers a checkpoint holds beside
them are left out. The distance is summed as tools/pg_adam_step.py sums a
step's norm (`squares`, `norm`, `group_norms`), so its groups read
against log.jsonl's `update_norms`.

Beside each distance, from log.jsonl (read by this folder's guard's safe
reads only, never beside a start of the tool): the steps between the two
checkpoints, the rms of their `update_norm`, the path's length (the sum of
`update_norm`) and the ratio of the distance to sqrt(steps) x rms. That
ratio is what levers.md's table reads in units of the run's step norm:
pure noise 4.1 to 4.4 (30 to 32 at the step norm 0.229 over 1,000 steps),
a constant part of 0.001 of the whitened gradient's energy 6.1 (44), of
0.01 13.2 (96), of 0.04 21 (152), every step one way 31.6 (229). Read as
levers.md registered it, before this reading: about 32 or less, the
weights mostly jitter; about 45 to 95, a small persistent part moves
beside the jitter; about 150 or more, much of the motion is directed.

Works only while this folder's guard reads go (c1_guard.py: steps 5,301
to 5,580 of the run, after departure 15's averages are probed and its
process's first 100 counting steps, not while the last logged step is a
multiple of 200 or one less, LEG_OPEN standing, no STOP, no LAUNCH_WAIT).
It waits on the guard (sleeping 60 s at a time) before its setup and
before each pair, and stops only when the window ends, with why in its
output. It takes c1_read.lock (c1_record.py), so it never runs beside the
calibration reading or its summary. Every leg of LEGS must have its
checkpoint, or it reads nothing. Run through d1_distance.cmd (Idle
priority, 4 threads, K1_REPO and K1_RUNS). Writes d1_distance.json and its
log in this folder, nothing else.
"""
from __future__ import annotations

import json
import logging
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import c1_guard  # noqa: E402  (stdlib only)
import c1_paths  # noqa: E402
import c1_record  # noqa: E402  (no torch: the lock)

LEGS = (2000, 3000, 4000, 5000)
OUT = HERE / "d1_distance.json"


def write(legs, rows, stopped) -> None:
    OUT.write_text(json.dumps({"legs": list(legs), "rows": rows, "stopped": stopped,
                               "written": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    why = c1_record.take_lock(["d1"])
    if why:
        print(f"{time.strftime('%H:%M:%S')} refused: {why}", flush=True)
        return 1
    try:
        return read()
    finally:
        c1_record.release_lock()


def read() -> int:
    c1_paths.k1_folder()                    # k1_paths on sys.path, for the guard's K1_RUNS
    guard = c1_guard.from_runs()
    run = guard.run
    missing = [s for s in LEGS if not (run / "legs" / f"step_{s:06d}" / "pi.pt").is_file()]
    if missing:
        print(f"{time.strftime('%H:%M:%S')} refused: no checkpoint for the legs {missing}", flush=True)
        return 1
    legs, rows = list(LEGS), []
    try:
        guard.wait_clear("D1's setup")
    except c1_guard.WindowOver as e:
        write(legs, rows, f"the window ended before the setup: {e}")
        print(f"{time.strftime('%H:%M:%S')} stopped: {e}", flush=True)
        return 0
    print(f"{time.strftime('%H:%M:%S')} guard: {guard.last_reading}", flush=True)
    # log.jsonl read once, at GO: the guard reads it then as safe to open (c1_guard.py, "Safe reads").
    log_rows = {}
    for line in (run / "log.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and isinstance(r.get("step"), int):
            log_rows[r["step"]] = r
    repo = c1_paths.repo()
    sys.path.insert(0, str(repo))
    import torch
    torch.set_num_threads(4)
    from tools.pg_adam_step import group_norms, norm, squares
    from tools.pg_pass import network_of
    from wesnoth_ai.param_groups import named_model_parameters

    def load(step: int):
        return torch.load(run / "legs" / f"step_{step:06d}" / "pi.pt", map_location="cpu", weights_only=True)

    def tensors(ck, names):
        out = {}
        for name in names:
            owner, _, key = name.partition(".")
            out[name] = ck[f"{owner}_state"][key].to(torch.float32)
        return out

    a_ck = load(legs[0])
    encoder, model = network_of(a_ck, torch.device("cpu"))
    names = [n for n, _ in named_model_parameters(model, encoder)]
    del encoder, model
    stopped = None
    for a, b in zip(legs, legs[1:]):
        try:
            waited = guard.wait_clear(f"D1's pair {a}-{b}")
        except c1_guard.WindowOver as e:
            stopped = f"the window ended before the pair {a}-{b}: {e}"
            print(f"{time.strftime('%H:%M:%S')} stopped: {e}", flush=True)
            break
        t0, step_at_start = time.time(), guard.step()
        b_ck = load(b)
        if a_ck["teaching"]["step"] != a or b_ck["teaching"]["step"] != b:
            raise ValueError(f"the checkpoints' steps are {a_ck['teaching']['step']} and {b_ck['teaching']['step']}")
        ta, tb = tensors(a_ck, names), tensors(b_ck, names)
        diff = {n: tb[n] - ta[n] for n in names}
        sums = squares(diff)
        dist = norm(sums)
        weight_b = norm(squares(tb))
        steps = [s for s in range(a + 1, b + 1) if s in log_rows]
        u = [float(log_rows[s]["update_norm"]) for s in steps]
        rms = math.sqrt(sum(x * x for x in u) / len(u)) if u else float("nan")
        unit = math.sqrt(len(u)) * rms if u else None
        row = {"from": a, "to": b, "distance": dist, "groups": group_norms(sums), "weights_norm_to": weight_b,
               "steps_logged": len(steps), "update_rms": rms, "path_length": sum(u),
               "ratio_to_walk_unit": dist / unit if unit else None,
               # levers.md's D1 table: the ratio scaled to 1,000 steps at the step norm 0.229
               "at_step_norm_0229_over_1000": dist / unit * math.sqrt(1000) * 0.229 if unit else None,
               "directedness": dist / sum(u) if u else None, "seconds": round(time.time() - t0, 1),
               "guard_waited_s": waited, "run_step_at_start": step_at_start, "run_step_at_end": guard.step(),
               "time": time.strftime("%Y-%m-%d %H:%M:%S"), "trained_tensors": len(names)}
        rows.append(row)
        print(json.dumps(row), flush=True)
        a_ck = b_ck
    write(legs, rows, stopped)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
