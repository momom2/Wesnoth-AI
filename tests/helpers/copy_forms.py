"""The three forms that made a card-to-card copy in each time step of the
whole-game pass, as main had them before fix/exact-no-copies
(training/metrics/one_copy_staging_20261218/DESIGN.md, note 1), and a
trace of the operations that become such a copy on the card.

The old forms are swapped in by the tests that read the new ones against
them to the bit (tests/test_exact_no_copies.py) and by the card's check
(training/metrics/exact_copies_20261219/one_group_old_new.py):
- `log_softmax_masked`, an out-of-place `masked_fill` in place of
  `own_loss._log_softmax_masked`'s `where`;
- `action_log_probs`, `[:, 0]` in place of a view of the one column;
- `add_readings`, the running maximum assigned to `sums[1]` in place of
  written into it with `out=`.

`CopyTrace` lists, as the study's trace_copies_cpu.py did, each operation
that becomes a card-to-card copy on the card, with the functions of the
repository it came from: in the backward, from the forward traceback that
anomaly mode keeps on each node. Out-of-place `masked_fill` is listed
too: its kernel clones its input, then fills the clone in place
(TensorAdvancedIndexing.cpp:2513-2522 at the ROCm build's torch,
11ef1093), which the dispatch does not show as a clone of its own.
"""
from __future__ import annotations

import traceback
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

_NEG_INF = float("-inf")

# The functions, new and old, at whose lines the copies were made.
SITES = ("_log_softmax_masked", "log_softmax_masked", "action_log_probs", "_add_readings", "add_readings")


def log_softmax_masked(logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """`own_loss._log_softmax_masked` before the branch."""
    valid = valid | ~valid.any(dim=-1, keepdim=True)
    return F.log_softmax(logits.masked_fill(~valid, _NEG_INF), dim=-1)


def action_log_probs(padded, batch) -> torch.Tensor:
    """`pg_loss.action_log_probs` before the branch."""
    from wesnoth_ai import own_loss
    return own_loss.legal_log_probs(padded, batch)[:, 0]


def add_readings(sums: torch.Tensor, diff: torch.Tensor, ce: torch.Tensor, error: torch.Tensor) -> None:
    """`pg_game_pass._forward_group`'s six lines before the branch."""
    sums[0] += diff.abs().sum()
    sums[1] = torch.maximum(sums[1], diff.abs().max())
    sums[2] += diff.sum()
    sums[3] += (diff * diff).sum()
    sums[4] += ce.sum()
    sums[5] += error.sum()


def old_forms() -> Dict[Tuple[object, str], object]:
    """{(module, attribute): the old form} for every name the passes, the
    probes and the readings look the three forms up by."""
    import tools.pg_game_pass as game_pass
    from wesnoth_ai import own_loss, pg_loss
    return {(own_loss, "_log_softmax_masked"): log_softmax_masked,
            (pg_loss, "_log_softmax_masked"): log_softmax_masked,
            (pg_loss, "action_log_probs"): action_log_probs,
            (game_pass, "action_log_probs"): action_log_probs,
            (game_pass, "_add_readings"): add_readings}


@contextmanager
def swapped_in(old: bool) -> Iterator[None]:
    """The old forms in place of the new for the block when `old`; the new
    forms (the code as it stands) otherwise. Put back after."""
    forms = old_forms() if old else {}
    kept = {key: getattr(*key) for key in forms}
    try:
        for (module, name), form in forms.items():
            setattr(module, name, form)
        yield
    finally:
        for (module, name), form in kept.items():
            setattr(module, name, form)


def _copy_kind(name: str, args: tuple) -> Optional[Tuple[str, int]]:
    """(what, bytes) for an operation that becomes a card-to-card copy on
    the card, else None: a `copy_` between two contiguous tensors of one
    dtype that are not the same memory (torch's copy then calls
    hipMemcpyAsync), a clone, select's and slice's backward (zeros, then a
    copy_ into them), an out-of-place `masked_fill` (module docstring) and
    a `cat` of one tensor."""
    if name == "copy_":
        dst, src = args[0], args[1]
        if not isinstance(src, torch.Tensor):
            return None
        same = (dst.untyped_storage().data_ptr() == src.untyped_storage().data_ptr()
                and dst.storage_offset() == src.storage_offset() and dst.stride() == src.stride())
        if (not same and dst.dtype == src.dtype and dst.is_contiguous() and src.is_contiguous()
                and dst.numel() == src.numel()):
            return ("copy_", dst.numel() * dst.element_size())
        return None
    if name in ("clone", "slice_backward", "select_backward", "masked_fill"):
        return (name, args[0].numel() * args[0].element_size())
    if name == "cat" and len(args[0]) == 1:
        return ("cat", args[0][0].numel() * args[0][0].element_size())
    return None


def _frames(lines: List[str]) -> List[Tuple[str, str]]:
    """(file, function) of a traceback's frames, innermost last."""
    out = []
    for line in lines:
        text = line.strip()
        if text.startswith("File \"") and "\", line " in text and " in " in text:
            out.append((text[len("File \""):text.index("\", line ")], text.rsplit(" in ", 1)[1]))
    return out


_TORCH = str(Path(torch.__file__).resolve().parent).replace("\\", "/").lower() + "/"


# torch's own frames between a caller and a dispatch mode.
_WRAPPERS = ("/_compile.py", "/_dynamo/", "/utils/_python_dispatch.py")


def _caller(frames: List[Tuple[str, str]]) -> Optional[str]:
    """The function that called into torch's dispatch: the innermost frame
    that is not one of torch's wrappers of the mode."""
    for file, function in reversed(frames):
        file = file.replace("\\", "/").lower()
        if not (file.startswith(_TORCH) and any(w in file for w in _WRAPPERS)):
            return function
    return None


def _site(frames: Tuple[Tuple[str, str], ...]) -> Optional[str]:
    """The function of the innermost frame outside torch and this trace,
    if it is one of the `SITES`."""
    for file, function in reversed(frames):
        if function == "__torch_dispatch__" or file.replace("\\", "/").lower().startswith(_TORCH):
            continue
        return function if function in SITES else None
    return None


class CopyTrace(TorchDispatchMode):
    """The operations that become a card-to-card copy, while the mode is
    on: `rows`, each (what, bytes, the autograd node whose backward made
    it or None, the stack's (file, function) frames).

    An operation of a node's backward is called by the autograd engine
    itself, with no Python frame of its own. Under
    `torch.autograd.detect_anomaly(check_nan=False)` its stack is the
    node's forward traceback; otherwise it has none. Any other operation,
    a step's recomputation inside the backward among them, has the Python
    stack it was called from."""

    def __init__(self):
        super().__init__()
        self.rows: List[Tuple[str, int, Optional[str], Tuple[Tuple[str, str], ...]]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func.overloadpacket.__name__) if hasattr(func, "overloadpacket") else str(func)
        found = _copy_kind(name, args)
        if found is not None:
            node = torch._C._current_autograd_node()
            frames = [(fr.filename, fr.name) for fr in traceback.extract_stack()[:-1]]     # less this frame
            backward = None
            if node is not None and _caller(frames) == "_engine_run_backward":
                backward = node.name()
                tb = node.metadata.get("traceback_")
                frames = _frames(("".join(tb) if isinstance(tb, list) else str(tb or "")).splitlines())
            self.rows.append((found[0], found[1], backward, tuple(frames)))
        return func(*args, **(kwargs or {}))

    def at_sites(self) -> Counter:
        """The copies made at the three sites, by (what, the site): those
        of a node's backward only under anomaly mode."""
        out: Counter = Counter()
        for what, _, _, frames in self.rows:
            site = _site(frames)
            if site is not None:
                out[(what, site)] += 1
        return out

    def in_backward(self) -> Counter:
        """The copies made by a node's backward, by (what, the node)."""
        return Counter((what, node) for what, _, node, _ in self.rows if node is not None)
