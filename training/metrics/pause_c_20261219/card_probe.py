"""card_probe.py: pause C's card probe (README.md, "The card probe"). A
fresh process computes something small entirely on the card, reads it back
once, and compares it bit for bit with the same computation done exactly on
the CPU.

    set HIP_VISIBLE_DEVICES=1
    set AMD_SERIALIZE_KERNEL=3
    <the ROCm venv>\\Scripts\\python.exe -I card_probe.py [--device cuda]

The runner starts it (checks.run_probe) with `-I`, from an empty temporary
folder: no folder of any checkout is on its path, so it imports the standard
library and torch only. On the card it refuses (exit 2) unless every launch
waits (AMD_SERIALIZE_KERNEL=3, and no AMD_SERIALIZE_COPY).

- Its inputs are made on the device (torch.arange and elementwise kernels):
  its own code makes no copy from the host and pins no memory. Its results
  are read back once, after torch.cuda.synchronize().
- Every input is a small positive integer, and every product and partial sum
  is an integer under 2,048, so float16 and float32 hold each one exactly,
  in any order of summation and at any width of accumulation. The card's
  answer then equals the CPU's integer arithmetic to the bit, or the card did
  not compute right. With no zero input, no -0.0 can arise.
- `--device cpu` runs the same on the CPU (the tests, which have no card).

It prints one JSON line. Exit status: 0 every value matches; 1 a value
differs; 2 it could not compute (an error, or the waits refused), its text
in the line.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

M, K, N = 64, 48, 32          # A is M x K with entries 1 to 3, B is K x N with 1 to 5: sums at most 48 * 15 = 720
DTYPES = ("float32", "float16")


def operands(torch, device: str, dtype):
    """A (M x K, entries 1 to 3) and B (K x N, entries 1 to 5), made where
    they are used: on the device, from torch.arange."""
    a = (torch.arange(M * K, device=device) % 3 + 1).reshape(M, K).to(dtype)
    b = (torch.arange(K * N, device=device) % 5 + 1).reshape(K, N).to(dtype)
    return a, b


def compute(torch, device: str) -> Dict[str, object]:
    """On `device`, for each dtype: the product A @ B, the elementwise
    A * 2 + 1, and A's row sums. Read back to the host after one wait."""
    out = {}
    for name in DTYPES:
        a, b = operands(torch, device, getattr(torch, name))
        out[f"matmul_{name}"] = a @ b
        out[f"elementwise_{name}"] = a * 2 + 1
        out[f"row_sums_{name}"] = a.sum(dim=1)
    if device != "cpu":
        torch.cuda.synchronize()
    return {k: v.to("cpu") for k, v in out.items()}


def expected(torch) -> Dict[str, object]:
    """The same values in exact integer arithmetic on the CPU, each in its
    dtype (exact: every value is an integer under 2,048)."""
    a, b = operands(torch, "cpu", torch.int64)
    out = {}
    for name in DTYPES:
        dtype = getattr(torch, name)
        out[f"matmul_{name}"] = (a @ b).to(dtype)
        out[f"elementwise_{name}"] = (a * 2 + 1).to(dtype)
        out[f"row_sums_{name}"] = a.sum(dim=1).to(dtype)
    return out


def compare(torch, got: Dict[str, object], want: Dict[str, object]) -> Dict[str, Dict]:
    """Each value's bits against the expected ones: its dtype and shape, and
    how many elements differ."""
    views = {torch.float16: torch.int16, torch.float32: torch.int32}
    out = {}
    for name, w in want.items():
        g = got.get(name)
        if g is None or g.dtype != w.dtype or tuple(g.shape) != tuple(w.shape):
            out[name] = {"equal": False, "why": f"got {None if g is None else (str(g.dtype), tuple(g.shape))}, "
                                                f"not {(str(w.dtype), tuple(w.shape))}"}
            continue
        differ = int((g.contiguous().view(views[w.dtype]) != w.contiguous().view(views[w.dtype])).sum())
        out[name] = {"equal": differ == 0, "elements": int(w.numel()), "differ": differ}
    return out


def waits_refused(device: str) -> Optional[str]:
    """Why the probe does not run on the card in this environment: every
    launch of pause C waits (README.md, condition 1)."""
    if device == "cpu":
        return None
    kernel, copy = os.environ.get("AMD_SERIALIZE_KERNEL"), os.environ.get("AMD_SERIALIZE_COPY")
    if kernel != "3" or copy is not None:
        return (f"not run: AMD_SERIALIZE_KERNEL is {kernel!r} and AMD_SERIALIZE_COPY {copy!r}; the probe runs with "
                f"every launch waited for ('3', and no AMD_SERIALIZE_COPY)")
    return None


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    a = ap.parse_args(argv)
    t0 = time.monotonic()
    line: Dict = {"ok": False, "device": a.device, "pid": os.getpid(), "isolated": bool(sys.flags.isolated),
                  "cwd": os.getcwd(),
                  "waits": {k: os.environ.get(k) for k in ("AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY",
                                                            "HIP_VISIBLE_DEVICES")}}
    status = 2
    try:
        refused = waits_refused(a.device)
        if refused:
            line["why"] = refused
        else:
            import torch
            line["torch"], line["hip"] = torch.__version__, getattr(torch.version, "hip", None)
            if a.device == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError("torch sees no card")
                line["card"] = torch.cuda.get_device_name(0)
            checks = compare(torch, compute(torch, a.device), expected(torch))
            line["checks"] = checks
            line["ok"] = all(c["equal"] for c in checks.values())
            status = 0 if line["ok"] else 1
            if not line["ok"]:
                line["why"] = "differ: " + ", ".join(n for n, c in checks.items() if not c["equal"])
    except Exception as e:                   # an error is the probe's answer: printed, exit 2
        line["why"] = f"{type(e).__name__}: {e}"[:500]
    line["seconds"] = round(time.monotonic() - t0, 3)
    print(json.dumps(line), flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
