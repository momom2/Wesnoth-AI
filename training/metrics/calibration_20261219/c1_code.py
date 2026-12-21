"""What code a calibration reading runs on (stdlib only, no torch).

The reading imports the repository's working tree at K1_REPO. Since the
change of 2026-12-20 that is a detached worktree at main's 159da4b0
(C:/Users/momom2/wt/c1code, set by the .cmd wrappers), which no session
moves: main's own checkout takes records during the night, each bumping
wesnoth_ai/__init__.py's version line, which the digest below covers, and
may take a merge. The check stays as a barrier. `identity` reads, without writing anything in the repository:
- HEAD (recorded, not compared: records on main move it without touching
  the code);
- a digest of the git blobs the reading can import at HEAD: every file
  under tools/, wesnoth_ai/ and configs/, and the players' KL folder's .py
  files (not its records, which other readings may append to);
- the working tree's changes to those files against HEAD
  (`git status --porcelain`, without its optional index write); and
- the sha256 of each file of the installed Rust core (`wesnoth_core`, found
  without importing it). rust/'s sources are not read: what runs is the
  installed wheel.

Two identities are the same code when their digests and core files match
and neither has changes (`same`).
"""
from __future__ import annotations

import hashlib
import importlib.util
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

CODE_DIRS = ("tools", "wesnoth_ai", "configs")
K1_DIR = "training/metrics/players_kl_20261219"
CORE = "wesnoth_core"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args], capture_output=True, text=True,
                          timeout=60, check=True).stdout


def _ours(path: str) -> bool:
    """A path the reading can import: under the code folders, or a .py
    file of the players' KL folder."""
    path = path.strip().strip('"')
    return path.split("/", 1)[0] in CODE_DIRS or (path.startswith(K1_DIR + "/") and path.endswith(".py"))


def core_files() -> Dict[str, str]:
    """The installed core's files (not its bytecode cache) and their sha256."""
    spec = importlib.util.find_spec(CORE)
    if spec is None or not spec.submodule_search_locations:
        return {"missing": CORE}
    folder = Path(list(spec.submodule_search_locations)[0])
    out = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            out[path.relative_to(folder).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def identity(repo: Path) -> Dict[str, object]:
    """The code a reading run now would import (the module docstring)."""
    head = _git(repo, "rev-parse", "HEAD").strip()
    listing = [line for line in _git(repo, "ls-tree", "-r", "HEAD", "--", *CODE_DIRS, K1_DIR).splitlines()
               if "\t" in line and _ours(line.split("\t", 1)[1])]
    status = _git(repo, "status", "--porcelain", "--untracked-files=no", "--", *CODE_DIRS, K1_DIR)
    dirty: List[str] = []
    for line in status.splitlines():
        path = line[3:].split(" -> ")[-1]
        if line.strip() and _ours(path):
            dirty.append(line.strip())
    digest = hashlib.sha256("\n".join(sorted(listing)).encode("utf-8")).hexdigest()
    return {"head": head, "digest": digest, "files": len(listing), "dirty": sorted(dirty), "core": core_files()}


def same(a: Optional[Dict], b: Optional[Dict]) -> Optional[str]:
    """None when `a` and `b` are the same clean code; else what differs."""
    if not a or not b:
        return "an identity is missing"
    if a.get("dirty") or b.get("dirty"):
        return f"the working tree's code differs from HEAD: {a.get('dirty') or b.get('dirty')}"
    if a.get("digest") != b.get("digest"):
        return f"the code at HEAD changed ({a.get('head')} to {b.get('head')})"
    if a.get("core") != b.get("core"):
        return "the installed Rust core changed"
    return None
