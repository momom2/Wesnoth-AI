"""The partial saves of the loop's gradient pass (tools/pg_game_pass.py,
"A pass that is stopped"): what the pass has summed after some of its
groups, written atomically, and taken up again only by a pass of the same
checkpoint, config, kind of device, groups, code version and torch.

The pass's runner stops it while the user's programs hold the card and
runs the same command again (scripts/local_machine.py, `run_match`); a
restart of the machine ends it too. Without a save, the pass started over.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import torch

from wesnoth_ai import __version__

# Between two partial saves, the teaching's legs' interval. A save is made at a group's end, so a stop
# loses at most this and one group.
SAVE_MINUTES = 30.0


def partial_of(out: Path) -> Path:
    """Where the pass writing `out` keeps its partial saves."""
    return out.with_name(f"{out.stem}.partial.pt")


def _tmp(partial: Path) -> Path:
    return partial.with_name(partial.name + ".tmp")


def pass_identity(checkpoint_sha256: Optional[str], device: torch.device, config: Dict,
                  groups: List[List[list]]) -> Dict:
    """What a partial save was made by: the checkpoint, each entry of the
    config, the kind of device, a digest of the groups (each game-side's
    [file, side, decisions, result], in the groups' order), the code's
    version and torch's. So a save made before a run's pin moved, or before
    torch was changed, is refused rather than finished by other code. The
    version numbers `main`'s states: two commits of one topic branch are
    not told apart."""
    return {"checkpoint_sha256": checkpoint_sha256, "device": device.type,
            "groups_sha256": hashlib.sha256(json.dumps(groups).encode("utf-8")).hexdigest(),
            "code_version": __version__, "torch": str(torch.__version__),     # a str subclass torch.load refuses
            **{f"config.{k}": v for k, v in config.items()}}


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
    they were of has its result."""
    for path in (partial, _tmp(partial)):
        path.unlink(missing_ok=True)
