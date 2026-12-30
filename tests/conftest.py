"""Path bootstrap for the test suite.

The tests moved out of the repo root into tests/ (2026-07-23). Core
library code now lives in the `wesnoth_ai` package at the repo root and
the scripts under `tools/`; both are imported as top-level names by the
tests (`from wesnoth_ai.model import ...`, `import mcts`). Put the repo
root, `tools/`, and this tests/ dir on sys.path so those imports resolve
no matter how pytest is invoked. The per-file `sys.path.insert` lines
remain for running a test file directly as a script; this makes them
redundant under pytest, not required.

The repo-root conftest.py stays responsible for `collect_ignore_glob`
(vendored trees that must not be collected).
"""
import os
import sys
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent
_ROOT = _TESTS.parent

for _p in (_ROOT, _ROOT / "tools", _TESTS):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

# A view of the Rust core edited in place after its binding is refused
# where its core is read (`wesnoth_ai.game_core.core_of`), not silently
# encoded from the core's unedited state.
os.environ.setdefault("WESNOTH_CHECK_VIEWS", "1")


@pytest.fixture(autouse=True, scope="session")
def _game_records_in_tmp(tmp_path_factory):
    """Self-play entry points record every game under
    training/game_records by default (tools/game_record.py); the suite's
    games go to a temporary directory instead, subprocesses included."""
    old = os.environ.get("WESNOTH_GAME_RECORD_DIR")
    os.environ["WESNOTH_GAME_RECORD_DIR"] = str(tmp_path_factory.mktemp("game_records"))
    yield
    if old is None:
        os.environ.pop("WESNOTH_GAME_RECORD_DIR", None)
    else:
        os.environ["WESNOTH_GAME_RECORD_DIR"] = old


@pytest.fixture(scope="session")
def pass_inputs(tmp_path_factory):
    """The sequence trainer's test pass (tests/helpers/sequence_pass.py),
    pre-encoded once per session for every module that trains on it."""
    from wesnoth_ai import game_core as gc
    if gc.game_core_class() is None:
        pytest.skip("wesnoth_core.GameCore not available")
    from helpers.sequence_pass import pass_arguments
    return pass_arguments(tmp_path_factory.mktemp("pass"))


@pytest.fixture(scope="session")
def own_pass_inputs(pass_inputs, tmp_path_factory):
    """The test pass with the player's own game-sides beside the corpus's
    (tests/helpers/own_pass.py), half the streams theirs as in production,
    over a pass of 24 positions."""
    from helpers.own_pass import own_arguments
    return [*own_arguments(tmp_path_factory.mktemp("own_pass"), pass_inputs), "--pass-positions", "24"]


@pytest.fixture(scope="session")
def columnar(pass_inputs, own_pass_inputs, tmp_path_factory):
    """The test passes' sequence directories copied and given their columns
    by the converter's command line (tools/columnize_sequences.py): the two
    passes' arguments on the copies, {"corpus": args, "own": args}."""
    import shutil
    from tools import columnize_sequences

    def option(args, flag):
        return Path(args[args.index(flag) + 1])

    def replaced(args, flag, value):
        out = list(args)
        out[out.index(flag) + 1] = str(value)
        return out
    root = tmp_path_factory.mktemp("columns")
    for name, args, flag in (("corpus", pass_inputs, "--sequences"), ("own", own_pass_inputs, "--own-sequences")):
        shutil.copytree(option(args, flag), root / name)
        assert columnize_sequences.main(["--sequences", str(root / name), "--workers", "1",
                                         "--log-level", "WARNING"]) == 0
    corpus = replaced(pass_inputs, "--sequences", root / "corpus")
    return {"corpus": corpus,
            "own": replaced(replaced(own_pass_inputs, "--sequences", root / "corpus"), "--own-sequences", root / "own")}


def _source_phase() -> int:
    """`__phase__` as declared in the Rust source, or 0."""
    import re
    src = _ROOT / "rust" / "wesnoth_core" / "src" / "lib.rs"
    try:
        text = src.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    m = re.search(r'__phase__[^0-9]{0,40}?(\d+)', text)
    return int(m.group(1)) if m else 0


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Say out loud when the installed Rust wheel is behind the source.

    Every rule runs in the Rust core, and the tests run on the INSTALLED
    wheel: one behind the source tests old Rust, and the tests that need
    a newer phase skip, quietly. That turns "1,050 passed" into a
    statement about another build while reading like full coverage --
    the same silence that let a hand-rolled terrain table go wrong for
    months. This makes the gap impossible to miss without failing a run
    that is legitimately green for what it covers.
    """
    try:
        import wesnoth_core
        have = int(getattr(wesnoth_core, "__phase__", 0))
    except Exception:                        # noqa: BLE001 -- absence is the point
        have, exports, built_from = 0, (), None
    else:
        exports = tuple(sorted(n for n in dir(wesnoth_core)
                               if not n.startswith("_")))
        built_from = getattr(wesnoth_core, "__source_hash__", None)
    from wesnoth_ai.core_source import source_hash
    here = source_hash()
    want = _source_phase()
    if want and have >= want and (here is None or built_from == here):
        return
    w = terminalreporter.write_line
    w("")
    if not want:
        # The banner's own parser failed. Going quiet here would make
        # the guard against silence silent, which is the one thing it
        # must not do.
        w("!! could not read __phase__ from rust/wesnoth_core/src/lib.rs, so "
          "the Rust-wheel check did not run.", yellow=True, bold=True)
        w(f"   installed wheel reports phase {have}. Check it by hand.")
        return
    if not have:
        w("!! wesnoth_core is NOT INSTALLED: the simulator cannot run, and every",
          yellow=True, bold=True)
        w("   test that needs it skipped or failed.")
    elif have >= want:
        w(f"!! wesnoth_core wheel is phase {have}, the source's, but was built from another source",
          yellow=True, bold=True)
        w(f"   (wheel {(built_from or 'without a source hash')[:12]}, source {here[:12]}).")
        w("   So this run tested the installed wheel's Rust, not the source's.")
    else:
        w(f"!! wesnoth_core wheel is phase {have}; the source declares {want}.",
          yellow=True, bold=True)
        w(f"   installed exports: {', '.join(exports) or 'none'}")
        w("   So this run tested the installed wheel's Rust, not the source's, and")
        w("   the tests that need a newer phase skipped.")
    w("   Rebuild the wheel (pip install ./rust/wesnoth_core) or let CI certify")
    w("   the Rust (CLAUDE.md, Testing).")


@pytest.fixture(autouse=True)
def _copies_wait_again():
    """What a tool run inside a test said of its process's copies (host_copy.let_copies_run) ends with the test."""
    yield
    copies = sys.modules.get("wesnoth_ai.host_copy")
    if copies is not None:
        copies._copies_run = False
