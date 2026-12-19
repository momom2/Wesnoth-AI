"""Where this folder's scripts read: the repository's code and the runs' folder.

No script here holds an absolute path. The two roots come from:
- the environment, K1_REPO (the repository, whose code the torch scripts
  import) and K1_RUNS (the folder that holds simple_loop/ and
  large_network/teaching/), which each .cmd wrapper sets;
- or, for the scripts that import no torch and read no game (k1_sum.py,
  k1_table.py, k2_rows.py, k3_record.py), `--runs` on their command line.

Everything below the runs' folder is named relative to it.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

REPO_VAR = "K1_REPO"
RUNS_VAR = "K1_RUNS"


@dataclass(frozen=True)
class Runs:
    """The runs' folder and the places read below it."""
    root: Path

    @property
    def loop(self) -> Path:
        """The simple loop's run: its rounds, their games and matches."""
        return self.root / "simple_loop"

    @property
    def run(self) -> Path:
        """The larger network's run: config.json, probe.jsonl, legs.json,
        legs/, and the guard's markers LEG_OPEN and STOP."""
        return self.root / "large_network" / "teaching"

    @property
    def pause(self) -> Path:
        """Pause F's folder: work waits while it exists without ENDED."""
        return self.root / "pause_f_20261219"


def _folder(var: str, given: Optional[str]) -> Path:
    value = given or os.environ.get(var)
    if not value:
        raise SystemExit(f"{var} is not set: run through this folder's .cmd wrapper"
                         + (", or pass --runs" if var == RUNS_VAR else ""))
    path = Path(value)
    if not path.is_dir():
        raise SystemExit(f"{var}: {value} is not a folder")
    return path


def runs(given: Optional[str] = None) -> Runs:
    """The runs' folder: `given` (a --runs argument) or K1_RUNS."""
    return Runs(_folder(RUNS_VAR, given))


def code_on_path() -> Path:
    """The repository (K1_REPO), put on sys.path with its tools/ folder in
    front of it, as the repository's own scripts do."""
    repo = _folder(REPO_VAR, None)
    for path in (repo, repo / "tools"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return repo
