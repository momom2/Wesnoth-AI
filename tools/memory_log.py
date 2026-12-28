"""The memories the raw player's decisions read, kept beside the game's
record (`--log-memories`) for the policy-gradient pass
(tools/pg_game_pass.py, `--played-memories`), which otherwise runs a
forward over every game only to have them again.

`<game's stem>.side<1|2>.memory.npy`: float16 [decisions, slots, width],
row t what the side's t-th logged decision read, a refused one's too. A
decision that read the learned initial memory has a row of zeros: that
memory is the network's own parameter, and the pass reads it there. The
trunk reads a float16 cast of the state, so a row in float16 loses of it
about what the trunk does. A round of 128 games of the larger network (64
slots, 1,024 wide) holds about 8 GB, and the loop deletes it once the
round's step is done.

A network that reads a side's turn as one sequence reads a memory once a turn:
its file holds [turns, slots, width], the learned initial memory for a side's
first turn, and a round about 0.6 GB.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


def memory_path(folder: Path, game: str, side: int) -> Path:
    """Where the memories of `side` stand, `game` being the record's stem
    in `folder`."""
    return Path(folder) / f"{game}.side{int(side)}.memory.npy"


def memory_row(read, written) -> np.ndarray:
    """A decision's row: the state it `read`, float16, or zeros of the
    shape it wrote when it read none."""
    if not isinstance(written, torch.Tensor):
        raise ValueError("the server keeps the memory states: a player logs them only where they travel "
                         "with the replies (--no-server-memory)")
    state = torch.zeros_like(written) if read is None else read
    return state.detach().to("cpu", torch.float16, copy=True).numpy()


def write_memories(folder: Path, game: str, side: int, rows: np.ndarray) -> None:
    """Atomic: a temporary file, then a rename."""
    path = memory_path(folder, game, side)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, rows, allow_pickle=False)
    os.replace(tmp, path)


def read_memories(folder: Path, game: str, side: int, shape: Sequence[int]) -> np.ndarray:
    """The rows of `side`, mapped from their file: refused when they are
    not float16 of `shape` (decisions, or turns; slots; width)."""
    path = memory_path(folder, game, side)
    if not path.exists():
        raise FileNotFoundError(f"{path}: the game was not played with --log-memories")
    rows = np.load(path, mmap_mode="r", allow_pickle=False)
    if rows.dtype != np.float16 or rows.shape != tuple(shape):
        raise ValueError(f"{path} holds {rows.dtype} {rows.shape}, not float16 {tuple(shape)}")
    return rows
