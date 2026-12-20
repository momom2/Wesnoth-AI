"""order_test_more.py: are the card's own memory commands, and its reads to
the host, carried out in their turn among the queued operations?

The order test of 2026-12-16 (training/metrics/wait_cause_20261216/
order_test.py) reads the copies from the host to the card. The
copies-in-queue mode (README.md beside this file) also stops the runtime
from waiting at the commands this program reads, so they must keep their
turn by themselves:
- `fill`: hipMemsetAsync(pointer, 0, bytes, the null stream), through the
  HIP runtime torch has loaded, which is how torch's reduction zeroes its
  semaphores (the bias gradients' fills: one_copy_staging_20261218,
  DESIGN.md, "The fills");
- `copy`: `d.copy_(src)` between two card tensors (torch's hipMemcpyAsync
  from card to card);
- `clone`: `d = src.clone()` (the clone inside an out-of-place
  `masked_fill`);
- `reduce`: torch's sum over the rows, `G.sum(0)`, of fp16 [rows, cols]
  with the trunk's four widths in the backward's order, back to back: each
  zeroes its semaphores in the block the previous one freed;
- `read`, card to host: `w.cpu()`, `w.to("cpu", torch.float32)`, `.item()`
  of one element, and wesnoth_ai/host_copy.py's `to_host`.

No kernel in it reads through an index, so an operation out of its turn
shows as a wrong value, not as a fault. Readings, under the runtime
settings the caller set (run_order_tests.py runs each in a fresh process):
- early (fill, copy, clone): the operation writes a block that held other
  values, and operations queued right behind it read the block: did they
  read what it wrote? (torch's `d + 1` and `d.add_(1)`, and on the card
  the own kernel in place and as a bias, as order_test.py reads);
- late (fill, copy, clone): an operation that reads a block is queued,
  the block is freed, and the operation writes a tensor that lands in it:
  did the queued reader read the earlier values?
- reduce: the four sums queued behind work, with or without an event
  between them: each the same to the bit as the same sum taken alone;
- read: a sum is queued behind work into a block that held other values,
  and the block is read to the host: does the host hold the sum?
- speed (not a pass rule): the copies' own time, to the card through
  `to_device` and back through `.cpu()`, at 64 KiB, 1 MiB and 16 MiB,
  smallest first: each size's first copy each way a warm-up, recorded
  apart (`first_<way>_ms`), then --speed-reps copies each way, their mean
  and slowest recorded. A size is not timed, and the skip is recorded, when
  the slowest copy of the size timed before it, either way and its warm-up
  included, scaled by size, would take more than SKIP_MS; and a size is
  cut, recorded with the copy that did it, once any of its copies takes
  more than SKIP_MS, every larger size then skipped: no copy of the test
  comes near the 2 s past which the display driver is reset (the run
  session's conditions for any pause: no call near 2 s).

Each case runs plain and with an event recorded on the stream before the
reader (`marker`), behind no work, one product (`big1`) or 50 small
additions (`small50`), 20 trials a case. The sizes are order_test.py's
(512 B to 1 MB), and 5.4 MB for `copy` (the pass's largest card-to-card
copy, a `slice_backward`). The queued work's matrix and the sums' matrices
are made on the card by torch's generator there, so that outside the speed
case no copy between the host and the card is larger than 1 MiB.

    set HIP_VISIBLE_DEVICES=1
    <rocm python> order_test_more.py --label k0nosdma --out k0nosdma.more.json

`--device cpu` runs it on the processor, to check the program itself.
Exit status: 0 read (the JSON written), 3 not run (the fill's call not
bound to the runtime torch loaded, or a stream other than the null
stream), 5 the health check failed.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wait_cause_20261216"))

from order_test import LOADS, NEW, OLD, SETTINGS, SHAPES, STALE  # noqa: E402

OPS = ("fill", "copy", "clone")
READS = ("cpu", "float32", "item", "helper")
COPY_ALSO = (2637, 1024)                  # fp16: 5.4 MB, the pass's largest card-to-card copy
# The trunk's linears in the backward's order (linear2, linear1, out_proj, in_proj), and token rows around the
# busiest trunk calls' 2,002 to 2,305 (pause A).
REDUCE_COLS = (1024, 4096, 1024, 3072)
REDUCE_ROWS = (1024, 2048, 4096)
SPEED_BYTES = (64 * 1024, 1 << 20, 16 << 20)    # timed smallest first
# A size is not timed when the slowest copy of the size timed before it, scaled by size, would pass this: a tenth of
# the 2 s past which Windows resets the display driver (the run session's conditions for any pause: no call near 2 s).
SKIP_MS = 200.0
CASES = ("fill", "copy", "clone", "reduce", "read", "speed")
EXIT_NOT_RUN, EXIT_HEALTH = 3, 5


def bind_memset():
    """(hipMemsetAsync of the HIP runtime this process has loaded, the
    module's path), or (None, why). Only a module of this venv's runtime
    (sys.prefix/Lib/site-packages/_rocm_sdk_core/bin) that is loaded already
    is bound: GetModuleHandleW loads nothing, so no second runtime comes
    into the process (as training/metrics/pause_a_20261218/profile_group.py
    binds its marker)."""
    if sys.platform != "win32":
        return None, "not Windows"
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    k32.GetModuleHandleW.restype = wintypes.HMODULE
    k32.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    k32.GetModuleFileNameW.restype = wintypes.DWORD
    venv_bin = os.path.join(sys.prefix, "Lib", "site-packages", "_rocm_sdk_core", "bin")
    for path in sorted(glob.glob(os.path.join(venv_bin, "amdhip64*.dll"))):
        handle = k32.GetModuleHandleW(os.path.basename(path))
        if not handle:
            continue
        buf = ctypes.create_unicode_buffer(1024)
        k32.GetModuleFileNameW(handle, buf, len(buf))
        if os.path.normcase(os.path.abspath(buf.value)) != os.path.normcase(os.path.abspath(path)):
            continue                                  # a module of that name from elsewhere: not bound
        fn = ctypes.CDLL(buf.value, handle=handle).hipMemsetAsync
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        return fn, buf.value
    return None, f"no amdhip64 module of {venv_bin} is loaded"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--code", type=Path, default=HERE.parents[2], help="the checkout whose code is used")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--speed-reps", type=int, default=20)
    ap.add_argument("--only", nargs="+", choices=CASES, default=list(CASES))
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    a = ap.parse_args(argv)
    sys.path.insert(0, str(a.code))
    from scripts.local_machine import display_resets_since, require_visible_gpu

    cuda = a.device == "cuda"
    if cuda:
        require_visible_gpu()
    import numpy as np
    import torch

    from wesnoth_ai.host_copy import reads_wait, to_device, to_host

    began = time.time()
    settings = {k: os.environ.get(k) for k in SETTINGS}
    print(a.label, settings, torch.__version__, flush=True)
    dev = torch.device(a.device)
    h16 = torch.float16
    memset, bound = (None, "the processor's zero_") if not cuda else bind_memset()
    if cuda and memset is None:
        print(f"not run: hipMemsetAsync is not bound ({bound})", flush=True)
        return EXIT_NOT_RUN
    stream = torch.cuda.current_stream(dev).cuda_stream if cuda else 0
    if stream != 0:
        print(f"not run: the current stream is {stream:#x}, not the null stream the pass uses", flush=True)
        return EXIT_NOT_RUN
    def sync():
        if cuda:
            torch.cuda.synchronize(dev)

    g = torch.Generator().manual_seed(7)
    on_card = torch.Generator(device=dev).manual_seed(7)      # the large matrices are made where they are read
    x, y = torch.randn(256, 256, generator=g), torch.randn(256, 256, generator=g)
    product = x.to(dev) @ y.to(dev)
    sync()                                  # read only once it is made, whatever the settings
    off = float((product.cpu() - x @ y).abs().max())
    print(f"health: a 256-square product differs from the processor's by {off:.2e}", flush=True)
    if not off < 1e-2:
        return EXIT_HEALTH

    side = 2048 if cuda else 64
    X = torch.randn(side, side, generator=on_card, device=dev) * 0.01
    X = X.half() if cuda else X
    Y = torch.empty_like(X)
    small = torch.zeros(64, device=dev)

    def queue_work(load):
        """("big", n): n products of `side`-square matrices; ("small", n): n
        additions on 64 numbers. Queued with no wait."""
        kind, n = load
        for _ in range(n):
            if kind == "big":
                torch.mm(X, X, out=Y)
            else:
                small.add_(1.0)

    def record_event():
        """An event recorded on the stream, as torch records one when a
        pinned tensor that a non-waiting copy read is dropped."""
        if cuda:
            torch.cuda.Event().record()

    def fill(d):
        """d's bytes to 0, as torch's reduction zeroes its semaphores."""
        if not cuda:
            d.zero_()
            return
        assert d.is_contiguous() and d.data_ptr() != 0
        rc = memset(d.data_ptr(), 0, d.numel() * d.element_size(), stream)
        if rc != 0:
            raise RuntimeError(f"hipMemsetAsync returned {rc}")

    def operate(kind, shape, src):
        """A tensor of `shape` written by `kind` (`src` holds the value a
        copy or a clone brings)."""
        if kind == "clone":
            return src.clone()
        d = torch.empty(shape, dtype=h16, device=dev)
        if kind == "fill":
            fill(d)
        else:
            d.copy_(src)
        return d

    def name(load):
        return f"{load[0]}{load[1] or ''}"

    def whole(t):
        return float(t.min()), float(t.max())

    def both(value):
        return float(value), float(value)

    def stale_block(shape):
        """A block of `shape` that held STALE, freed: where the next tensor of that shape lands."""
        s = torch.full(shape, STALE, dtype=h16, device=dev)
        sync()
        return s.data_ptr()

    def key(case, reader, load, marker, shape):
        return f"{case}:{reader}:{name(load)}:{'marker' if marker else 'plain'}:{shape[0]}x{shape[1]}"

    def tally(table, k, ok, same, seen):
        c = table.setdefault(k, {"trials": 0, "right": 0, "the_block_was_the_same": 0, "examples": []})
        c["trials"] += 1
        c["right"] += bool(ok)
        c["the_block_was_the_same"] += bool(same)
        if not ok and len(c["examples"]) < 3:
            c["examples"].append(seen)

    own = False
    if cuda:
        from wesnoth_ai.hip_elementwise import _kernels_for, hip_bias_relu_
        kern = _kernels_for(dev)                       # built and tested here, with waits
        own = kern is not None and kern.bias_served
    shapes = {kind: SHAPES + ((COPY_ALSO,) if kind == "copy" else ()) for kind in OPS}
    widths = sorted({s[1] for s in SHAPES + (COPY_ALSO,)})
    half = {w: torch.full((w,), 0.5, dtype=h16, device=dev) for w in widths}
    keep = {w: torch.ones((64, w), dtype=h16, device=dev) for w in widths}
    markers = (False, True) if cuda else (False,)
    for _ in range(3):
        queue_work(("big", 1))
        sync()
    t0 = time.perf_counter()
    for _ in range(5):
        queue_work(("big", 1))
        sync()
    product_ms = 1000 * (time.perf_counter() - t0) / 5
    print(f"a product of the queued work takes {product_ms:.1f} ms", flush=True)
    out = {"label": a.label, "settings": settings, "torch": torch.__version__, "device": a.device,
           "own_kernel": own, "trials": a.trials, "product_ms": product_ms, "fill_bound_to": bound,
           "stream": stream, "reads_wait": reads_wait(dev), "cases_run": list(a.only)}

    def cells(kinds):
        for kind in kinds:
            for shape in shapes[kind]:
                for load in LOADS:
                    for marker in markers:
                        yield kind, shape, load, marker

    # ---- early: do operations queued behind the command read what it wrote
    early = {}
    for kind, shape, load, marker in cells([k for k in OPS if k in a.only]):
        width = shape[1]
        for trial in range(a.trials):
            value = 2.0 + trial % 50
            wrote = 0.0 if kind == "fill" else value
            src = torch.full(shape, value, dtype=h16, device=dev)       # made first: it keeps its own block
            readers = ("torch",) + (("own",) if own else ()) + (("own bias",) if own and shape[0] == 1 else ())
            for reader in readers:
                block = stale_block(shape)
                if reader == "own bias":
                    keep[width].fill_(1.0)
                queue_work(load)
                d = operate(kind, shape, src)
                same = d.data_ptr() == block
                if marker:
                    record_event()
                if reader == "torch":
                    r = d + 1
                    d.add_(1)
                    sync()
                    seen = {"sum": whole(r), "in_place": whole(d), "wrote": wrote}
                    ok = whole(r) == both(wrote + 1) == whole(d)
                    del r
                elif reader == "own":
                    written = hip_bias_relu_(d, half[width])
                    sync()
                    seen = {"in_place": whole(written), "wrote": wrote}
                    ok = whole(written) == both(wrote + 0.5)
                    del written
                else:
                    hip_bias_relu_(keep[width], d.view(width))
                    sync()
                    seen = {"rows": whole(keep[width]), "wrote": wrote}
                    ok = whole(keep[width]) == both(wrote + 1)
                tally(early, key(kind, reader, load, marker, shape), ok, same, seen)
                del d
            del src
    out["early"] = early
    print("early", {k: (v["right"], v["trials"]) for k, v in early.items() if v["right"] != v["trials"]},
          flush=True)

    # ---- late: does a queued reader read a block's values of before the command
    late = {}
    for kind, shape, load, marker in cells([k for k in OPS if k in a.only]):
        width = shape[1]
        wrote = 0.0 if kind == "fill" else NEW
        src = torch.full(shape, NEW, dtype=h16, device=dev)
        for trial in range(a.trials):
            for reader in ("torch",) + (("own bias",) if own and shape[0] == 1 else ()):
                s = torch.full(shape, OLD, dtype=h16, device=dev)
                sync()
                block = s.data_ptr()
                if reader == "own bias":
                    keep[width].fill_(1.0)
                queue_work(load)
                r = s + 1 if reader == "torch" else hip_bias_relu_(keep[width], s.view(width))
                del s
                if marker:
                    record_event()
                d = operate(kind, shape, src)
                same = d.data_ptr() == block
                sync()
                read = whole(r) if reader == "torch" else whole(keep[width])
                seen = {"read": read, "written": whole(d)}
                tally(late, key(kind, reader, load, marker, shape),
                      read == both(OLD + 1) and whole(d) == both(wrote), same, seen)
                del r, d
        del src
    out["late"] = late
    print("late", {k: (v["right"], v["trials"]) for k, v in late.items() if v["right"] != v["trials"]},
          flush=True)

    # ---- reduce: the four sums back to back, each against itself taken alone
    reduce = {}
    if "reduce" in a.only:
        cols = REDUCE_COLS if cuda else tuple(c // 32 for c in REDUCE_COLS)
        rows_all = REDUCE_ROWS if cuda else tuple(r // 32 for r in REDUCE_ROWS)
        for rows in rows_all:
            mats = [(torch.randn(rows, c, generator=on_card, device=dev) * 0.1).half() for c in cols]
            refs = []
            for G in mats:
                sync()
                ref = G.sum(0)
                sync()
                refs.append(ref.cpu().view(torch.int16))
            for load in LOADS:
                for marker in markers:
                    k = f"reduce:torch:{name(load)}:{'marker' if marker else 'plain'}:{rows}x{'+'.join(map(str, cols))}"
                    for _ in range(a.trials):
                        queue_work(load)
                        sums = []
                        for G in mats:
                            sums.append(G.sum(0))
                            if marker:
                                record_event()
                        sync()
                        bad = [i for i, (s_, ref) in enumerate(zip(sums, refs))
                               if not torch.equal(s_.cpu().view(torch.int16), ref)]
                        tally(reduce, k, not bad, False, {"sums_not_the_same": bad})
                        del sums
            del mats, refs
    out["reduce"] = reduce
    print("reduce", {k: (v["right"], v["trials"]) for k, v in reduce.items() if v["right"] != v["trials"]},
          flush=True)

    # ---- read: does the host hold what was queued before the read
    def read_to_host(form, w):
        if form == "cpu":
            return w.cpu()
        if form == "float32":
            return w.to("cpu", torch.float32)
        if form == "item":
            return torch.tensor([w.view(-1)[-1].item()])
        return to_host(w)

    readings = {}
    if "read" in a.only:
        for form in READS:
            for shape in (SHAPES if form != "item" else ((1, 1),)):
                for load in LOADS:
                    for marker in markers:
                        for trial in range(a.trials):
                            value = 2.0 + trial % 50
                            base = torch.full(shape, value, dtype=h16, device=dev)
                            w = torch.full(shape, STALE, dtype=h16, device=dev)
                            sync()
                            queue_work(load)
                            torch.add(base, 1, out=w)
                            if marker:
                                record_event()
                            host = read_to_host(form, w)
                            sync()
                            seen = {"read": whole(host), "queued": value + 1}
                            tally(readings, key(form, "read", load, marker, shape),
                                  whole(host) == both(value + 1), False, seen)
                            del base, w, host
    out["read"] = readings
    print("read", {k: (v["right"], v["trials"]) for k, v in readings.items() if v["right"] != v["trials"]},
          flush=True)

    # ---- speed: the copies' own time, each on an empty queue, the sizes smallest first
    def to_card(host):
        return to_device(host, dev)

    speed = {}
    if "speed" in a.only:
        timed = None                                 # (bytes, its slowest copy either way, warm-up included, ms)
        for nbytes in sorted(SPEED_BYTES):
            if timed is not None and timed[1] * nbytes / timed[0] > SKIP_MS:
                speed[str(nbytes)] = {"skipped": True, "predicted_ms": timed[1] * nbytes / timed[0],
                                      "from_bytes": timed[0], "from_ms": timed[1], "skip_ms": SKIP_MS}
                print(f"speed: {nbytes} B not timed, {speed[str(nbytes)]['predicted_ms']:.0f} ms predicted from "
                      f"{timed[0]} B", flush=True)
                continue
            host = torch.ones(nbytes // 2, dtype=h16)
            resident = host.to(dev)
            sync()
            times = {"to_card": [], "to_host": []}
            first, over = {}, None
            for rep in range(a.speed_reps + 1):          # copy 0 each way: a warm-up, recorded apart
                for way in times:
                    ms = copy_ms(way, host, resident, sync, to_card)
                    if rep:
                        times[way].append(ms)
                    else:
                        first[way] = ms
                    if ms > SKIP_MS:                     # no more copies of this size, nor of a larger one
                        over = {"way": way, "copy": rep, "ms": ms}
                        break
                if over is not None:
                    break
            row = {f"first_{way}_ms": ms for way, ms in first.items()}
            for way, ts in times.items():
                if ts:
                    mean = float(np.mean(ts))
                    row.update({f"{way}_ms": mean, f"{way}_max_ms": max(ts),
                                f"{way}_gb_per_s": nbytes / max(mean / 1000, 1e-12) / 1e9})
            if over is not None:
                row.update(cut=True, over=over, skip_ms=SKIP_MS)
                print(f"speed: {nbytes} B cut, copy {over['copy']} {over['way']} took {over['ms']:.0f} ms",
                      flush=True)
            speed[str(nbytes)] = row
            timed = (nbytes, max([*first.values(), *(t for ts in times.values() for t in ts)]))
            del host, resident
    out["speed"] = speed
    print("speed", speed, flush=True)

    # ---- the totals, by case
    cases = {}
    for reading, table in (("early", early), ("late", late), ("reduce", reduce), ("read", readings)):
        for k, c in table.items():
            case, reader, load_name, mark, shape = k.split(":")
            nbytes = 2 * eval_shape(shape)
            size = "under 1 KiB" if reading != "reduce" and nbytes < 1024 else "1 KiB and over"
            t = cases.setdefault(f"{reading}:{case}:{mark}:{reader}:{load_name}:{size}", {"trials": 0, "wrong": 0})
            t["trials"] += c["trials"]
            t["wrong"] += c["trials"] - c["right"]
    out["wrong"] = {reading: sum(c["trials"] - c["right"] for c in table.values())
                    for reading, table in (("early", early), ("late", late), ("reduce", reduce), ("read", readings))}
    out["cases"] = cases
    sync()
    out["display_resets"] = display_resets_since(began) if cuda else 0
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("wrong", out["wrong"], flush=True)
    print("cases with a wrong reading", {k: v for k, v in cases.items() if v["wrong"]}, flush=True)
    print("display resets", out["display_resets"], flush=True)
    return 0


def copy_ms(way, host, resident, sync, to_card) -> float:
    """One copy's own time (ms) on an empty queue: `host` to the card
    through `to_card`, or `resident` back through `.cpu()` (which returns
    once the copy has landed)."""
    sync()
    t0 = time.perf_counter()
    if way == "to_card":
        moved = to_card(host)
        sync()
    else:
        moved = resident.cpu()
    ms = 1000 * (time.perf_counter() - t0)
    del moved
    return ms


def eval_shape(shape: str) -> int:
    """The elements of a key's shape: `rows`x`cols`, or `rows`x`c1+c2+...`."""
    rows, cols = shape.split("x")
    return int(rows) * sum(int(c) for c in cols.split("+"))


if __name__ == "__main__":
    raise SystemExit(main())
