"""The repository's lines behind a time step's card-to-card copies, read on
the CPU (DESIGN.md, "Where each drain comes from").

One group of the suite's games (tests/helpers/pg_games.py, a tiny network)
goes through the loop's pass with each step recomputed in the backward and
the packed trunk, as the teaching runs it, under a dispatch mode that lists
the operations which become a card-to-card copy on the card:

- a `copy_` between two contiguous tensors of one dtype that are not the
  same memory (torch's copy then calls hipMemcpyAsync, Copy.cu:274 and
  :304-317 at the build's commit);
- a `clone`, a `slice_backward` or a `select_backward` (each ends in such
  a copy_), and a `cat` of one tensor.

Each row names the autograd node and the repository's lines that made it
(in the backward, from the node's forward traceback, which anomaly mode
keeps). An operation whose CPU kernel makes the copy inside itself, as
`masked_fill` does (a clone, then `masked_fill_`), is one operation here
and is not listed: DESIGN.md attributes those by their sizes and order.
The attention runs torch's own on the CPU, so its slices are listed here
and not on the card, where the project's kernels run it.

Usage: trace_copies_cpu.py <worktree> <out.json>. On the CPU, about 10 s;
run it at Idle priority beside a run."""
from __future__ import annotations

import json
import os
import sys
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
os.chdir(ROOT)
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "tools")]

import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

PHASE = {"now": "setup"}
_ROOT_TEXT = str(ROOT).replace("\\", "/") + "/"


def _ours(text: str) -> bool:
    return _ROOT_TEXT in text.replace("\\", "/") and "trace_copies_cpu" not in text


def _short(text: str) -> str:
    return text.replace("\\", "/").split(_ROOT_TEXT)[-1].strip()


def _where() -> list:
    """The repository's frames of the present call, innermost last."""
    return [f"{_short(fr.filename)}:{fr.lineno} {fr.name}" for fr in traceback.extract_stack()[:-3]
            if _ours(fr.filename)][-4:]


def _copy_kind(name: str, args: tuple):
    """("d2d" or the backward's name, bytes) for an operation that becomes
    a card-to-card copy, else None."""
    if name == "copy_":
        dst, src = args[0], args[1]
        if not isinstance(src, torch.Tensor):
            return None
        same = (dst.untyped_storage().data_ptr() == src.untyped_storage().data_ptr()
                and dst.storage_offset() == src.storage_offset() and dst.stride() == src.stride())
        if (not same and dst.dtype == src.dtype and dst.is_contiguous() and src.is_contiguous()
                and dst.numel() == src.numel()):
            return ("d2d", dst.numel() * dst.element_size())
        return None
    if name in ("clone", "slice_backward", "select_backward"):
        return (name, args[0].numel() * args[0].element_size())
    if name == "cat" and len(args[0]) == 1:
        return ("cat1", args[0][0].numel() * args[0][0].element_size())
    return None


class CopySpy(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.rows = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func.overloadpacket.__name__) if hasattr(func, "overloadpacket") else str(func)
        found = _copy_kind(name, args)
        if found is not None:
            node = torch._C._current_autograd_node()
            where = _where()
            if node is not None:
                tb = node.metadata.get("traceback_")
                if tb:
                    text = "".join(tb) if isinstance(tb, list) else str(tb)
                    where = [_short(x) for x in text.splitlines() if _ours(x)][-3:]
            self.rows.append({"phase": PHASE["now"], "op": name, "kind": found[0], "bytes": found[1],
                              "node": None if node is None else node.name(), "where": where})
        return func(*args, **(kwargs or {}))


def main() -> None:
    from helpers.pg_games import played_games
    from tools.pg_game_pass import GamePass, GamePassConfig
    torch.set_num_threads(4)
    games = played_games()
    p = GamePass(games.checkpoint, dict(games.records), torch.device("cpu"),
                 GamePassConfig(streams=4, group_decisions=10_000, recompute=True, packed=True))
    spy = CopySpy()
    with spy, torch.autograd.detect_anomaly(check_nan=False):
        PHASE["now"] = "forward"
        loss, r = p._forward_group(p.groups[0])
        PHASE["now"] = "backward"
        loss.backward()
    p.loader.close()
    steps = r["steps"]
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"steps": steps, "rows": spy.rows}, f, indent=0)
    count = Counter((x["phase"], x["op"], x["node"], x["where"][-1] if x["where"] else "?") for x in spy.rows)
    for key, n in sorted(count.items(), key=lambda kv: -kv[1]):
        print(f"{n / steps:6.2f} a step  {key}")
    print("time steps", steps)


if __name__ == "__main__":
    main()
