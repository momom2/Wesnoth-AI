"""order_test.py: is a copy between the host and the card carried out in its
turn among the queued operations?

Copies, fills, additions, matrix products as queued work, one own kernel
that adds a bias in place, and comparisons. No kernel reads through an
index, so an operation out of its turn shows as a wrong value and not as a
fault.

Three readings, under the runtime settings the caller set:
- early: a copy lands in a block that held other values, and an operation
  queued right behind it reads the copy's destination. Did it read what
  the copy brought?
- late: an operation that reads a block is queued, the block is freed, and
  a copy lands in it. Did the operation read the block's earlier values?
- event: an event recorded behind a pinned copy reads complete. Had the
  copy been carried out? (torch hands a pinned block out again on that
  reading.)

Each copy is made in the forms the code has or had: `pinned` (a pinned
buffer, not waited for), `temporary` (a temporary pinned tensor, not waited
for, dropped at once), `ordinary` (ordinary memory, a call that waits),
`numbers` (a tensor built from Python numbers on the card) and `helper`
(wesnoth_ai/host_copy.py's to_device).

    set HIP_VISIBLE_DEVICES=1
    <rocm python> order_test.py --label k0 --out k0.json

`--device cpu` runs the forms a processor has, to check the program itself.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SETTINGS = ("AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY", "PAL_DISABLE_SDMA", "ROC_ACTIVE_WAIT_TIMEOUT",
            "HIP_LAUNCH_BLOCKING")
WIDTH = 1024                          # fp16 values a row
ROWS = (1, 2, 32, 512)                # 2 KB, 4 KB, 64 KB and 1 MB of fp16
LOADS = (("none", 0), ("big", 1), ("small", 50))
STALE, OLD, NEW = 500.0, 3.0, 40.0    # exact in fp16, and so are their sums below


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[3],
                    help="the checkout whose code is used")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--queries", type=int, default=200, help="the event's queries at most")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    a = ap.parse_args()
    sys.path.insert(0, str(a.code))
    from scripts.local_machine import display_resets_since, require_visible_gpu  # noqa: E402

    cuda = a.device == "cuda"
    if cuda:
        require_visible_gpu()
    import torch  # noqa: E402

    from wesnoth_ai.host_copy import to_device  # noqa: E402

    began = time.time()
    settings = {k: os.environ.get(k) for k in SETTINGS}
    print(a.label, settings, torch.__version__, flush=True)
    dev = torch.device(a.device)
    h16 = torch.float16
    g = torch.Generator().manual_seed(7)
    x, y = torch.randn(256, 256, generator=g), torch.randn(256, 256, generator=g)
    off = float(((x.to(dev) @ y.to(dev)).cpu() - x @ y).abs().max())
    print(f"health: a 256-square product differs from the processor's by {off:.2e}", flush=True)
    if not off < 1e-2:
        sys.exit(5)

    side = 4096 if cuda else 64
    X = (torch.randn(side, side, generator=g) * 0.01).to(dev)
    X = X.half() if cuda else X
    Y = torch.empty_like(X)
    small = torch.zeros(64, device=dev)

    def sync():
        if cuda:
            torch.cuda.synchronize(dev)

    def queue_work(load):
        """Work queued with no wait: ("big", n) is n products of about 10 ms,
        ("small", n) is n additions on 64 numbers."""
        kind, n = load
        for _ in range(n):
            if kind == "big":
                torch.mm(X, X, out=Y)
            else:
                small.add_(1.0)

    def name(load):
        return f"{load[0]}{load[1] or ''}"

    def whole(t):
        """(the least, the greatest) of t's values, read after a wait."""
        return float(t.min()), float(t.max())

    def both(value):
        return float(value), float(value)

    # The own kernel: relu(rows + bias) in place, launched as the own kernels are.
    own = False
    if cuda:
        from wesnoth_ai.hip_elementwise import _kernels_for, hip_bias_relu_  # noqa: E402
        kern = _kernels_for(dev)                       # built and tested here, with waits
        own = kern is not None and kern.bias_served
    half = torch.full((WIDTH,), 0.5, dtype=h16, device=dev)
    keep = torch.ones((64, WIDTH), dtype=h16, device=dev)
    kinds = (("pinned", "temporary") if cuda else ()) + ("ordinary", "numbers", "helper")
    pinned = {rows: torch.empty((rows, WIDTH), dtype=h16, pin_memory=True) for rows in ROWS} if cuda else {}
    for _ in range(5):
        queue_work(("big", 1))
        sync()

    def copy(kind, rows, value):
        """The host's [rows, WIDTH] of `value`, on the card, in the form `kind`."""
        if kind == "pinned":
            pinned[rows].fill_(value)
            return pinned[rows].to(dev, non_blocking=True)
        arr = np.full((rows, WIDTH), value, dtype=np.float16)
        if kind == "temporary":
            return torch.from_numpy(arr).pin_memory().to(dev, non_blocking=True)
        if kind == "ordinary":
            return torch.from_numpy(arr).to(dev)
        if kind == "numbers":
            return torch.tensor(arr.tolist(), dtype=h16, device=dev)
        return to_device(torch.from_numpy(arr), dev)

    def cells():
        for kind in kinds:
            for rows in ROWS:
                if kind == "numbers" and rows > 2:
                    continue
                for load in LOADS:
                    yield kind, rows, load

    def tally(table, key, ok, same, seen):
        c = table.setdefault(key, {"trials": 0, "right": 0, "the_block_was_the_same": 0, "examples": []})
        c["trials"] += 1
        c["right"] += bool(ok)
        c["the_block_was_the_same"] += bool(same)
        if not ok and len(c["examples"]) < 3:
            c["examples"].append(seen)

    out = {"label": a.label, "settings": settings, "torch": torch.__version__, "device": a.device,
           "own_kernel": own}

    # ---- early: does an operation queued behind a copy read what it brought
    early = {}
    for kind, rows, load in cells():
        for trial in range(a.trials):
            value = 2.0 + trial % 50
            # torch's addition: a new tensor from the destination, then the destination in place.
            s = torch.full((rows, WIDTH), STALE, dtype=h16, device=dev)
            sync()
            block = s.data_ptr()
            del s
            queue_work(load)
            d = copy(kind, rows, value)
            same = d.data_ptr() == block
            r = d + 1
            d.add_(1)
            sync()
            seen = {"sum": whole(r), "in_place": whole(d), "asked": value}
            tally(early, f"{kind}:torch:{name(load)}:{rows}", whole(r) == both(value + 1) == whole(d), same, seen)
            del r, d
            if not own:
                continue
            # the own kernel in place on the destination
            s = torch.full((rows, WIDTH), STALE, dtype=h16, device=dev)
            sync()
            block = s.data_ptr()
            del s
            queue_work(load)
            d = copy(kind, rows, value)
            same = d.data_ptr() == block
            written = hip_bias_relu_(d, half)
            sync()
            seen = {"in_place": whole(d), "asked": value, "written_elsewhere": written is not d}
            tally(early, f"{kind}:own:{name(load)}:{rows}", whole(written) == both(value + 0.5), same, seen)
            del d, written
            if rows != 1:
                continue
            # the own kernel reading the destination as its bias
            s = torch.full((1, WIDTH), STALE, dtype=h16, device=dev)
            sync()
            block = s.data_ptr()
            del s
            keep.fill_(1.0)
            queue_work(load)
            d = copy(kind, 1, value)
            same = d.data_ptr() == block
            hip_bias_relu_(keep, d.view(WIDTH))
            sync()
            seen = {"rows": whole(keep), "asked": value}
            tally(early, f"{kind}:own bias:{name(load)}:1", whole(keep) == both(value + 1), same, seen)
            del d
    out["early"] = early
    print("early", {k: (v["right"], v["trials"]) for k, v in early.items() if v["right"] != v["trials"]},
          flush=True)

    # ---- late: does a queued operation read a block's values of before the copy
    late = {}
    for kind, rows, load in cells():
        for trial in range(a.trials):
            s = torch.full((rows, WIDTH), OLD, dtype=h16, device=dev)
            sync()
            block = s.data_ptr()
            queue_work(load)
            r = s + 1
            del s
            d = copy(kind, rows, NEW)
            same = d.data_ptr() == block
            sync()
            seen = {"read": whole(r), "copied": whole(d)}
            tally(late, f"{kind}:torch:{name(load)}:{rows}", whole(r) == both(OLD + 1) and whole(d) == both(NEW),
                  same, seen)
            del r, d
            if not own or rows != 1:
                continue
            s = torch.full((1, WIDTH), OLD, dtype=h16, device=dev)
            sync()
            block = s.data_ptr()
            keep.fill_(1.0)
            queue_work(load)
            hip_bias_relu_(keep, s.view(WIDTH))
            del s
            d = copy(kind, 1, NEW)
            same = d.data_ptr() == block
            sync()
            seen = {"read": whole(keep), "copied": whole(d)}
            tally(late, f"{kind}:own bias:{name(load)}:1",
                  whole(keep) == both(OLD + 1) and whole(d) == both(NEW), same, seen)
            del d
    out["late"] = late
    print("late", {k: (v["right"], v["trials"]) for k, v in late.items() if v["right"] != v["trials"]},
          flush=True)

    # ---- event: an event behind a pinned copy reads complete: was the copy made
    event = {}
    if cuda:
        for rows in ROWS:
            for load in LOADS:
                complete, void, asked = 0, 0, []
                for trial in range(a.trials):
                    first, second = 2.0 + trial % 50, 100.0 + trial % 50
                    P = pinned[rows]
                    P.fill_(first)
                    sync()
                    queue_work(load)
                    d = P.to(dev, non_blocking=True)
                    e = torch.cuda.Event()
                    e.record()
                    n = 0
                    while n < a.queries and not e.query():
                        n += 1
                    if n < a.queries:               # torch would hand the block out again now
                        complete += 1
                        asked.append(n)
                        P.fill_(second)
                    sync()
                    void += n < a.queries and whole(d) != both(first)
                event[f"{name(load)}:{rows}"] = {
                    "trials": a.trials, "read_complete_within_the_queries": complete,
                    "of_those_the_copy_had_not_been_made": int(void),
                    "queries_before_complete_median": float(np.median(asked)) if asked else None}
    out["event"] = event
    print("event", event, flush=True)

    wrong = {reading: sum(c["trials"] - c["right"] for c in table.values())
             for reading, table in (("early", early), ("late", late))}
    wrong["event"] = sum(c["of_those_the_copy_had_not_been_made"] for c in event.values())
    by_kind = {}
    for reading, table in (("early", early), ("late", late)):
        for key, c in table.items():
            k = by_kind.setdefault(f"{reading}:{key.split(':')[0]}", {"trials": 0, "wrong": 0})
            k["trials"] += c["trials"]
            k["wrong"] += c["trials"] - c["right"]
    out["wrong"], out["by_kind"] = wrong, by_kind
    sync()
    out["display_resets"] = display_resets_since(began) if cuda else 0
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("wrong", wrong, by_kind, "display resets", out["display_resets"], flush=True)


if __name__ == "__main__":
    main()
