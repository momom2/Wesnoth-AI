"""A checkpoint's settings, read without torch.

The driver of a match (tools/run_elo_batch.py) asks four settings of each
side's checkpoint before it starts anything, and holds no torch itself.
Reading them in a process that does took 3 s a checkpoint, at each set of
games; here it takes milliseconds.

What torch.save writes is a zip archive, whose `data.pkl` is the pickle of
the checkpoint without its tensors' numbers. Nothing that the pickle names
is looked up: an ordered dictionary is read as a table, and every other
class or function as a stand-in that does nothing. So a file runs no code
here, as under torch.load's `weights_only`.
"""
from __future__ import annotations

import pickle
import zipfile
from pathlib import Path
from typing import Any, Dict


class _Table(dict):
    """An ordered dictionary, which may carry attributes (a state dict's `_metadata`)."""


class _StandIn:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return self

    def __setstate__(self, state):
        pass


class _Settings(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        return _Table if (module, name) == ("collections", "OrderedDict") else _StandIn

    def persistent_load(self, pid):
        return None                        # a tensor's storage


def checkpoint_settings(path: Path) -> Dict[str, Any]:
    """The checkpoint's top level: its settings as they were saved, each
    tensor in it a stand-in. ValueError where the file is no such checkpoint."""
    try:
        with zipfile.ZipFile(path) as z:
            (name,) = [n for n in z.namelist() if n.count("/") == 1 and n.endswith("/data.pkl")]
            with z.open(name) as f:
                raw = _Settings(f).load()
    except (OSError, zipfile.BadZipFile, pickle.UnpicklingError, EOFError, ValueError, TypeError, AttributeError) as e:
        raise ValueError(f"{path} does not read as a checkpoint: {e!r}") from e
    if not isinstance(raw, dict):
        raise ValueError(f"{path} does not hold a checkpoint's table")
    return raw
