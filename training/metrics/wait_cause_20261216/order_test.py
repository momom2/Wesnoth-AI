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

Each copy is made in the forms the code has or had:
- `pinned`: a pinned buffer that stays, not waited for;
- `temporary`: a temporary pinned tensor, not waited for, dropped at once
  (the passes' staging before wesnoth_ai/host_copy.py);
- `held`: a temporary pinned tensor, not waited for, kept until the
  operations that read its copy are queued (the match server's staging);
- `ordinary`: ordinary memory, a call that waits;
- `numbers`: a tensor built from Python numbers on the card;
- `helper`: wesnoth_ai/host_copy.py's to_device.

Each case runs plain and with an event recorded on the stream between the
copy and the operation (`marker`): torch records one when a pinned tensor
that a non-waiting copy read is dropped, and the runtime's source says a
recorded event clears what makes a kernel and a copy wait for each other
(README.md, "The runtime's source"). The sizes straddle 1 KiB, under
which the runtime puts a copy in the kernels' own queue.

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
# [rows, width] of fp16: 512 bytes, then 2 KB, 4 KB, 64 KB and 1 MB.
SHAPES = ((1, 256), (1, 1024), (2, 1024), (32, 1024), (512, 1024))
LOADS = (("none", 0), ("big", 1), ("small", 50))
STALE, OLD, NEW = 500.0, 3.0, 40.0    # exact in fp16, and so are their sums below


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[3],
                    help="the checkout whose code is used")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trials", type=int, default=20)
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

    side = 2048 if cuda else 64
    X = (torch.randn(side, side, generator=g) * 0.01).to(dev)
    X = X.half() if cuda else X
    Y = torch.empty_like(X)
    small = torch.zeros(64, device=dev)

    def sync():
        if cuda:
            torch.cuda.synchronize(dev)

    def queue_work(load):
        """Work queued with no wait: ("big", n) is n products of 2048-square
        matrices (their time is measured below), ("small", n) is n
        additions on 64 numbers."""
        kind, n = load
        for _ in range(n):
            if kind == "big":
                torch.mm(X, X, out=Y)
            else:
                small.add_(1.0)

    def record_event():
        """An event recorded on the stream, as torch records one when a
        pinned tensor that a non-waiting copy read is dropped."""
        torch.cuda.Event().record()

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
    widths = sorted({w for _, w in SHAPES})
    half = {w: torch.full((w,), 0.5, dtype=h16, device=dev) for w in widths}
    keep = {w: torch.ones((64, w), dtype=h16, device=dev) for w in widths}
    kinds = (("pinned", "temporary", "held") if cuda else ()) + ("ordinary", "numbers", "helper")
    markers = (False, True) if cuda else (False,)
    pinned = {s: torch.empty(s, dtype=h16, pin_memory=True) for s in SHAPES} if cuda else {}
    for _ in range(5):
        queue_work(("big", 1))
        sync()
    t0 = time.perf_counter()
    for _ in range(5):
        queue_work(("big", 1))
        sync()
    product_ms = 1000 * (time.perf_counter() - t0) / 5
    print(f"a product of the queued work takes {product_ms:.1f} ms", flush=True)

    def copy(kind, shape, value):
        """(the host's `shape` of `value` on the card in the form `kind`,
        what the caller keeps until its operations are queued)."""
        if kind == "pinned":
            pinned[shape].fill_(value)
            return pinned[shape].to(dev, non_blocking=True), None
        arr = np.full(shape, value, dtype=np.float16)
        if kind == "temporary":
            return torch.from_numpy(arr).pin_memory().to(dev, non_blocking=True), None
        if kind == "held":
            p = torch.from_numpy(arr).pin_memory()
            return p.to(dev, non_blocking=True), p
        if kind == "ordinary":
            return torch.from_numpy(arr).to(dev), None
        if kind == "numbers":
            return torch.tensor(arr.tolist(), dtype=h16, device=dev), None
        return to_device(torch.from_numpy(arr), dev), None

    def cells():
        for kind in kinds:
            for shape in SHAPES:
                if kind == "numbers" and shape[0] * shape[1] > 2048:
                    continue
                for load in LOADS:
                    for marker in markers:
                        yield kind, shape, load, marker

    def key(kind, reader, load, marker, shape):
        return f"{kind}:{reader}:{name(load)}:{'marker' if marker else 'plain'}:{shape[0]}x{shape[1]}"

    def tally(table, k, ok, same, seen):
        c = table.setdefault(k, {"trials": 0, "right": 0, "the_block_was_the_same": 0, "examples": []})
        c["trials"] += 1
        c["right"] += bool(ok)
        c["the_block_was_the_same"] += bool(same)
        if not ok and len(c["examples"]) < 3:
            c["examples"].append(seen)

    def stale_block(shape):
        """A block of `shape` that held STALE, freed: where the next tensor of that shape lands."""
        s = torch.full(shape, STALE, dtype=h16, device=dev)
        sync()
        return s.data_ptr()

    out = {"label": a.label, "settings": settings, "torch": torch.__version__, "device": a.device,
           "own_kernel": own, "trials": a.trials, "product_ms": product_ms}

    # ---- early: does an operation queued behind a copy read what it brought
    early = {}
    for kind, shape, load, marker in cells():
        width = shape[1]
        for trial in range(a.trials):
            value = 2.0 + trial % 50
            # torch's addition: a new tensor from the destination, then the destination in place.
            block = stale_block(shape)
            queue_work(load)
            d, held = copy(kind, shape, value)
            same = d.data_ptr() == block
            if marker:
                record_event()
            r = d + 1
            d.add_(1)
            sync()
            seen = {"sum": whole(r), "in_place": whole(d), "asked": value}
            tally(early, key(kind, "torch", load, marker, shape), whole(r) == both(value + 1) == whole(d),
                  same, seen)
            del r, d, held
            if not own:
                continue
            # the own kernel in place on the destination
            block = stale_block(shape)
            queue_work(load)
            d, held = copy(kind, shape, value)
            same = d.data_ptr() == block
            if marker:
                record_event()
            written = hip_bias_relu_(d, half[width])
            sync()
            seen = {"in_place": whole(written), "asked": value, "written_elsewhere": written is not d}
            tally(early, key(kind, "own", load, marker, shape), whole(written) == both(value + 0.5), same, seen)
            del d, written, held
            if shape[0] != 1:
                continue
            # the own kernel reading the destination as its bias
            block = stale_block(shape)
            keep[width].fill_(1.0)
            queue_work(load)
            d, held = copy(kind, shape, value)
            same = d.data_ptr() == block
            if marker:
                record_event()
            hip_bias_relu_(keep[width], d.view(width))
            sync()
            seen = {"rows": whole(keep[width]), "asked": value}
            tally(early, key(kind, "own bias", load, marker, shape), whole(keep[width]) == both(value + 1),
                  same, seen)
            del d, held
    out["early"] = early
    print("early", {k: (v["right"], v["trials"]) for k, v in early.items() if v["right"] != v["trials"]},
          flush=True)

    # ---- late: does a queued operation read a block's values of before the copy
    late = {}
    for kind, shape, load, marker in cells():
        width = shape[1]
        for trial in range(a.trials):
            s = torch.full(shape, OLD, dtype=h16, device=dev)
            sync()
            block = s.data_ptr()
            queue_work(load)
            r = s + 1
            del s
            if marker:
                record_event()
            d, held = copy(kind, shape, NEW)
            same = d.data_ptr() == block
            sync()
            seen = {"read": whole(r), "copied": whole(d)}
            tally(late, key(kind, "torch", load, marker, shape),
                  whole(r) == both(OLD + 1) and whole(d) == both(NEW), same, seen)
            del r, d, held
            if not own or shape[0] != 1:
                continue
            s = torch.full(shape, OLD, dtype=h16, device=dev)
            sync()
            block = s.data_ptr()
            keep[width].fill_(1.0)
            queue_work(load)
            hip_bias_relu_(keep[width], s.view(width))
            del s
            if marker:
                record_event()
            d, held = copy(kind, shape, NEW)
            same = d.data_ptr() == block
            sync()
            seen = {"read": whole(keep[width]), "copied": whole(d)}
            tally(late, key(kind, "own bias", load, marker, shape),
                  whole(keep[width]) == both(OLD + 1) and whole(d) == both(NEW), same, seen)
            del d, held
    out["late"] = late
    print("late", {k: (v["right"], v["trials"]) for k, v in late.items() if v["right"] != v["trials"]},
          flush=True)

    # ---- event: an event behind a pinned copy reads complete: was the copy made
    event = {}
    if cuda:
        for shape in SHAPES:
            for load in LOADS:
                complete, void, asked = 0, 0, []
                for trial in range(a.trials):
                    first, second = 2.0 + trial % 50, 100.0 + trial % 50
                    P = pinned[shape]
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
                event[f"{name(load)}:{shape[0]}x{shape[1]}"] = {
                    "trials": a.trials, "read_complete_within_the_queries": complete,
                    "of_those_the_copy_had_not_been_made": int(void),
                    "queries_before_complete_median": float(np.median(asked)) if asked else None}
    out["event"] = event
    print("event", event, flush=True)

    # ---- the totals, by what the runtime's source says matters ------------
    cases = {}
    for reading, table in (("early", early), ("late", late)):
        for k, c in table.items():
            kind, reader, _, mark, shape = k.split(":")
            rows, width = (int(v) for v in shape.split("x"))
            size = "under 1 KiB" if rows * width * 2 < 1024 else "1 KiB and over"
            t = cases.setdefault(f"{reading}:{kind}:{mark}:{reader}:{size}", {"trials": 0, "wrong": 0})
            t["trials"] += c["trials"]
            t["wrong"] += c["trials"] - c["right"]
    wrong = {reading: sum(c["trials"] - c["right"] for c in table.values())
             for reading, table in (("early", early), ("late", late))}
    wrong["event"] = sum(c["of_those_the_copy_had_not_been_made"] for c in event.values())
    out["wrong"], out["cases"] = wrong, cases
    sync()
    out["display_resets"] = display_resets_since(began) if cuda else 0
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("wrong", wrong, flush=True)
    print("cases with a wrong reading", {k: v for k, v in cases.items() if v["wrong"]}, flush=True)
    print("display resets", out["display_resets"], flush=True)


if __name__ == "__main__":
    main()
