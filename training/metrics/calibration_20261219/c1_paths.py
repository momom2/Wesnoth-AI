"""Where this folder's scripts find the players' KL reading, whose code they
reuse: training/metrics/players_kl_20261219 under the repository.

No script here holds an absolute path. The repository comes from K1_REPO
(the .cmd wrappers set it, as the players' KL folder's own wrappers do), or
from `--repo` on the command line of a script that imports no torch. The
runs' folder comes from K1_RUNS, read by that folder's k1_paths.py.

`k1_folder` puts the players' KL folder on sys.path, so `import k1_pair`,
`import k1_read`, `import k1_sum` and `import k1_paths` load that folder's
own modules: the probe pass read here is the same code that read
`readings.jsonl` there. Nothing here writes in that folder (the wrappers set
PYTHONDONTWRITEBYTECODE=1, so not even a bytecode cache).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

REPO_VAR = "K1_REPO"
# The players' KL reading, relative to the repository (main at 0abf6d64 holds it).
K1_PARTS = ("training", "metrics", "players_kl_20261219")


def repo(given: Optional[str] = None) -> Path:
    """The repository: `given` (a --repo argument) or K1_REPO."""
    value = given or os.environ.get(REPO_VAR)
    if not value:
        raise SystemExit(f"{REPO_VAR} is not set: run through this folder's .cmd wrapper, or pass --repo")
    path = Path(value)
    if not path.is_dir():
        raise SystemExit(f"{REPO_VAR}: {value} is not a folder")
    return path


def k1_folder(given: Optional[str] = None) -> Path:
    """The players' KL folder, put on sys.path (after this folder) so its
    modules import by name. It also sets K1_REPO when `given` named the
    repository, since k1_read.py reads K1_REPO when it is imported."""
    root = repo(given)
    if given:
        os.environ[REPO_VAR] = str(root)
    folder = root.joinpath(*K1_PARTS)
    if not (folder / "k1_pair.py").is_file():
        raise SystemExit(f"{folder} holds no k1_pair.py: the players' KL reading is not in this repository")
    if str(folder) not in sys.path:
        sys.path.insert(1, str(folder))
    return folder
