"""async_hazard.py: can a host-to-device copy deliver other data than the host
held when it was asked for? Copies, matrix products as queued work, and
comparisons only: no kernel here reads through an index, so wrong data shows as
a wrong value, not as a fault.

Four readings, under the runtime settings the caller set:
- launch: is a launch waited for (how long a 10 ms product's call takes);
- event: does an event recorded behind queued work read complete at once
  (torch's pinned-memory cache hands a freed block out again on that reading);
- late: a persistent pinned buffer copied non-blocking, then overwritten on the
  host at once: which contents arrive;
- temp: the staging's pattern (a temporary pinned tensor, a non-blocking copy,
  the temporary dropped), several in a row with no wait: do the right contents
  arrive, and is a pinned block handed out again within the row;
- pageable: the same overwrite test on a tensor that is not pinned.

    set HIP_VISIBLE_DEVICES=1
    <rocm python> async_hazard.py --label k0 --out k0.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SETTINGS = ("AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY", "ROC_ACTIVE_WAIT_TIMEOUT", "HIP_LAUNCH_BLOCKING")
SIZES = (512, 8192, 131072, 1048576)        # int64 elements: 4 KB, 64 KB, 1 MB, 8 MB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[3],
                    help="the checkout whose code is walked")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--row", type=int, default=6, help="temporaries in a row with no wait")
    a = ap.parse_args()
    sys.path.insert(0, str(a.code))
    from scripts.local_machine import display_resets_since, require_visible_gpu  # noqa: E402

    require_visible_gpu()
    import torch  # noqa: E402

    began = time.time()
    settings = {k: os.environ.get(k) for k in SETTINGS}
    print(a.label, settings, torch.__version__, flush=True)
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(7)
    x, y = torch.randn(256, 256, generator=g), torch.randn(256, 256, generator=g)
    off = float(((x.to(dev) @ y.to(dev)).cpu() - x @ y).abs().max())
    print(f"health: a 256-square product differs from the processor's by {off:.2e}", flush=True)
    if not off < 1e-2:
        sys.exit(5)

    X = (torch.randn(4096, 4096, generator=g) * 0.01).to(dev).half()
    Y = torch.empty_like(X)

    def sync():
        torch.cuda.synchronize(dev)

    small = torch.zeros(64, device=dev)

    def queue_work(load):
        """Work queued with no wait: ("big", n) is n products of about 10 ms,
        ("small", n) is n additions on 64 numbers, as a step's many small
        operations."""
        kind, n = load
        for _ in range(n):
            if kind == "big":
                torch.mm(X, X, out=Y)
            else:
                small.add_(1.0)

    LOADS = (("none", 0), ("big", 1), ("big", 4), ("small", 50), ("small", 400))

    def name(load):
        return f"{load[0]}{load[1] or ''}"

    for _ in range(5):
        queue_work(("big", 1))
        sync()
    out = {"label": a.label, "settings": settings, "torch": torch.__version__}

    # ---- launch: is a product's call waited for ---------------------------
    call, wait = [], []
    for _ in range(30):
        sync()
        t0 = time.perf_counter()
        torch.mm(X, X, out=Y)
        t1 = time.perf_counter()
        sync()
        t2 = time.perf_counter()
        call.append((t1 - t0) * 1e3)
        wait.append((t2 - t1) * 1e3)
    out["launch"] = {"call_ms_median": float(np.median(call)), "sync_after_ms_median": float(np.median(wait))}
    print("launch", out["launch"], flush=True)

    # ---- event: does an event behind queued work read complete at once ----
    early = {}
    for load in LOADS:
        complete_at_once, after = 0, 0
        for _ in range(a.trials):
            sync()
            queue_work(load)
            e = torch.cuda.Event()
            e.record()
            complete_at_once += bool(e.query())
            sync()
            after += bool(e.query())
        early[name(load)] = {"complete_at_once": complete_at_once, "complete_after_sync": after, "trials": a.trials}
    out["event"] = early
    print("event", early, flush=True)

    # ---- late: a persistent pinned buffer overwritten after its copy ------
    late = {}
    for n in SIZES:
        P = torch.empty(n, dtype=torch.int64, pin_memory=True)
        for load in LOADS:
            first, second, mixed = 0, 0, 0
            for trial in range(a.trials):
                A, B = 1000 + trial, -(1000 + trial)
                P.fill_(A)
                sync()
                queue_work(load)
                d = P.to(dev, non_blocking=True)
                P.fill_(B)
                sync()
                lo, hi = int(d.min()), int(d.max())
                if lo == hi == A:
                    first += 1
                elif lo == hi == B:
                    second += 1
                else:
                    mixed += 1
            late[f"{n}:{name(load)}"] = {"as_asked": first, "the_later_contents": second, "a_mix": mixed}
        del P
    out["late"] = late
    print("late", late, flush=True)

    # ---- temp: the staging's pattern, several in a row --------------------
    temp = {}
    stats_before = dict(torch.cuda.host_memory_stats())
    for n in SIZES:
        for load in LOADS:
            wrong, reused, total = 0, 0, 0
            examples = []
            for trial in range(a.trials):
                sync()
                kept, pointers = [], []
                for i in range(a.row):
                    queue_work(load)
                    value = trial * 100 + i + 1
                    p = torch.from_numpy(np.full(n, value, dtype=np.int64)).pin_memory()
                    pointers.append(p.data_ptr())
                    d = p.to(dev, non_blocking=True)
                    del p
                    kept.append((value, d))
                sync()
                reused += len(pointers) - len(set(pointers))
                for value, d in kept:
                    lo, hi = int(d.min()), int(d.max())
                    total += 1
                    if not lo == hi == value:
                        wrong += 1
                        if len(examples) < 3:
                            examples.append({"asked": value, "arrived_min": lo, "arrived_max": hi})
            temp[f"{n}:{name(load)}"] = {"copies": total, "wrong": wrong, "blocks_handed_out_again_in_a_row": reused,
                                   "examples": examples}
    out["temp"] = temp
    stats_after = dict(torch.cuda.host_memory_stats())
    out["pinned_cache"] = {k: (stats_before.get(k), v) for k, v in stats_after.items()
                           if isinstance(v, (int, float)) and v != stats_before.get(k)}
    print("temp", temp, flush=True)

    # ---- pageable: the overwrite test without pinning ----------------------
    pageable = {}
    for n in SIZES:
        arr = np.empty(n, dtype=np.int64)
        t = torch.from_numpy(arr)
        first, other = 0, 0
        for trial in range(a.trials):
            A, B = 1000 + trial, -(1000 + trial)
            arr[:] = A
            sync()
            queue_work(("big", 1))
            d = t.to(dev, non_blocking=True)
            arr[:] = B
            sync()
            lo, hi = int(d.min()), int(d.max())
            first += lo == hi == A
            other += not (lo == hi == A)
        pageable[str(n)] = {"as_asked": first, "other": other}
    out["pageable"] = pageable
    print("pageable", pageable, flush=True)

    sync()
    out["display_resets"] = display_resets_since(began)
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("display resets", out["display_resets"], flush=True)


if __name__ == "__main__":
    main()
