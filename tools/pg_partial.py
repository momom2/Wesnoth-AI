"""The partial saves of the loop's gradient pass (tools/pg_game_pass.py,
"A pass that is stopped"): what the pass has summed after some of its
groups, written atomically, and taken up again only by a pass of the same
checkpoint, config, kind of device, groups, code version and torch.

The pass's runner stops it while the user's programs hold the card and
runs the same command again (scripts/local_machine.py, `run_match`); a
restart of the machine ends it too. Without a save, the pass started over.

A save is written at the end of the first group that ends SAVE_MINUTES or
more after the pass's start or its last save, and not after the last
group: a stop loses at most SAVE_MINUTES and one group. It holds the total
and the sums so far, the groups done, the loss scale, and the seconds and
the peak memory up to it (`save_progress`). The groups after it are
computed as they would have been. A save that another pass made is
refused (`pass_identity`), and the pass removes its save once its result
is written.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Sequence, Tuple

import torch

from wesnoth_ai import __version__
from wesnoth_ai.host_copy import to_host

if TYPE_CHECKING:
    from tools.pg_loss_scale import LossScale
    from wesnoth_ai.sequence_streams import GameSide

log = logging.getLogger("pg_game_pass")      # the pass's lines

# Between two partial saves, the teaching's legs' interval. A save is made at a group's end, so a stop
# loses at most this and one group.
SAVE_MINUTES = 30.0


def partial_of(out: Path) -> Path:
    """Where the pass writing `out` keeps its partial saves."""
    return out.with_name(f"{out.stem}.partial.pt")


def _tmp(partial: Path) -> Path:
    return partial.with_name(partial.name + ".tmp")


def pass_identity(checkpoint_sha256: Optional[str], device: torch.device, config: Dict,
                  groups: Sequence[Sequence["GameSide"]], lengths: Dict["GameSide", int],
                  z: Dict["GameSide", float]) -> Dict:
    """What a partial save was made by: the checkpoint, each entry of the
    config, the kind of device, a digest of the groups (each game-side's
    [file, side, decisions, result], in the groups' order), the code's
    version and torch's. So a save made before a run's pin moved, or before
    torch was changed, is refused rather than finished by other code. The
    version numbers `main`'s states: two commits of one topic branch are
    not told apart."""
    dealt = [[[g.file, g.side, lengths[g], z[g]] for g in group] for group in groups]
    return {"checkpoint_sha256": checkpoint_sha256, "device": device.type,
            "groups_sha256": hashlib.sha256(json.dumps(dealt).encode("utf-8")).hexdigest(),
            "code_version": __version__, "torch": str(torch.__version__),     # a str subclass torch.load refuses
            **{f"config.{k}": v for k, v in config.items()}}


def start_state(named: Sequence[Tuple[str, torch.Tensor]]) -> Dict:
    """The pass's state before its first group. The total is kept in
    main memory, wherever the network is: on a card it would take as
    much of it as the network's float32 weights."""
    return {"done": 0, "total": {n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in named},
            "sums": torch.zeros(6, dtype=torch.float64), "decisions": 0, "shadow": 0,
            "squares": [0.0, 0.0], "groups": [], "loss_scale": None, "seconds": 0.0, "peak_memory_mb": None}


def pass_state(partial: Optional[Path], identity: Dict, named: Sequence[Tuple[str, torch.Tensor]],
               groups: int) -> Dict:
    """The state the pass goes on from: the save at `partial` if there is
    one (a save another pass made is refused: `load_partial`), else
    `start_state`."""
    s = load_partial(partial, identity) if partial is not None else None
    if s is None:
        return start_state(named)
    log.info("going on from %s: %d of %d groups done", partial, s["done"], groups)
    return s


def peak_mb(device: torch.device, s: Dict) -> Optional[float]:
    """The most the pass has held on a CUDA device, over this start and
    the starts before (`s`); None on another device."""
    if device.type != "cuda":
        return None
    return max(s["peak_memory_mb"] or 0.0, torch.cuda.max_memory_allocated(device) / 2 ** 20)


def save_progress(partial: Path, s: Dict, identity: Dict, sums: torch.Tensor, loss_scale: Optional["LossScale"],
                  t0: float, device: torch.device, groups: int) -> None:
    """The pass's state `s` saved at `partial`, with the sums where they
    stand, the loss scale, and the seconds and peak memory up to now (this
    start began at `t0`, a time.time())."""
    began = time.monotonic()
    save_partial(partial, {**s, "identity": identity, "sums": to_host(sums),
                           "loss_scale": None if loss_scale is None else loss_scale.summary(),
                           "seconds": s["seconds"] + time.time() - t0, "peak_memory_mb": peak_mb(device, s)})
    log.info("the pass saved at %s after %d of %d groups (%.1f s)", partial, s["done"], groups,
             time.monotonic() - began)


def save_partial(partial: Path, state: Dict) -> None:
    """`state` at `partial`: a temporary file, then a rename."""
    partial.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, _tmp(partial))
    os.replace(_tmp(partial), partial)


def load_partial(partial: Path, mine: Dict) -> Optional[Dict]:
    """The state saved at `partial`, without its identity; None without a
    save. A save whose identity is not `mine` is refused, and so is any
    save for a pass with no checkpoint (a network held in memory, which
    nothing ties a save to)."""
    if mine["checkpoint_sha256"] is None:
        raise ValueError("a pass over a network held in memory has no checkpoint to tie a partial save to")
    if not partial.is_file():
        return None
    state = torch.load(partial, map_location="cpu", weights_only=True)
    held = state.pop("identity")
    differ = sorted(k for k in set(held) | set(mine) if held.get(k) != mine.get(k))
    if differ:
        raise ValueError(f"{partial} was saved by another pass ({', '.join(differ)} differ): "
                         f"remove it to run this pass from its start")
    return state


def drop_partial(partial: Path) -> None:
    """A partial save, and one cut short while it was written: the pass
    they were of has ended, with its result or refused. One that another
    program holds open is left where it is. After a result nothing reads
    it. After a refusal the pass's next start would go on from it: it is to
    be deleted first."""
    for path in (partial, _tmp(partial)):
        try:
            path.unlink(missing_ok=True)
        except OSError as e:
            log.error("a partial save is left behind, to be deleted before this pass is run again: %s", e)
