"""A tool started before its turn (tools/early.py; scripts/local_machine.py, `start_early`)."""
import subprocess
import sys
import time
from pathlib import Path

import pytest

import scripts.local_machine as lm
from scripts.windows_api import open_appending

REPO = Path(__file__).resolve().parent.parent
TOOL = f"""import sys
sys.path.insert(0, {str(REPO)!r})
from tools.early import started_early, wait_for_turn
print("ready", started_early(), *sys.argv[1:], flush=True)
wait_for_turn()
print("on its way", started_early(), *sys.argv[1:], flush=True)
"""


@pytest.fixture
def tool(tmp_path):
    (tmp_path / "tool.py").write_text(TOOL, encoding="utf-8")
    yield str(tmp_path / "tool.py")
    lm.end_early(tmp_path)


def _said(out, words, within=60.0):
    """The log once it holds `words`."""
    until = time.monotonic() + within
    while words not in (text := (out / "log.txt").read_text(encoding="utf-8")):
        assert time.monotonic() < until, text
        time.sleep(0.02)
    return text


def _waiting(out, tool, *args):
    lm.start_early(out, "part", [tool, *args], "log.txt", sys.executable)
    _said(out, f"ready True {args[0]}")
    return lm._early[str(out), "part"][1]


def test_a_tool_started_early_goes_on_at_its_turn(tmp_path, tool):
    """run_tool gives it the word and sees it to its end. The log stays whole though the tool before it goes on
    writing there while it waits."""
    lm.start_early(tmp_path, "part", [tool, "a"], "log.txt", sys.executable)
    with open_appending(tmp_path / "log.txt") as f:
        _said(tmp_path, "ready True a")
        subprocess.run([sys.executable, "-c", "print('the part before it')"], stdout=f, check=True)
    assert lm.run_tool(tmp_path, "part", [tool, "a"], "log.txt", 1.0, sys.executable) == 0
    lines = [line for line in (tmp_path / "log.txt").read_text(encoding="utf-8").splitlines() if line]
    assert [line.split()[0] for line in lines] == ["----", "ready", "the", "====", "on"]
    assert lines[-1] == "on its way False a"            # what it starts itself has not been started early
    assert "started early" in (tmp_path / "runner.log").read_text(encoding="utf-8")


def test_a_tool_asked_for_otherwise_or_ended_starts_as_ever(tmp_path, tool):
    other = _waiting(tmp_path, tool, "a")
    assert lm.run_tool(tmp_path, "part", [tool, "b"], "log.txt", 1.0, sys.executable) == 0
    assert other.poll() is not None
    gone = _waiting(tmp_path, tool, "c")
    lm.kill_tree(gone)
    assert lm.run_tool(tmp_path, "part", [tool, "c"], "log.txt", 1.0, sys.executable) == 0
    text = (tmp_path / "log.txt").read_text(encoding="utf-8")
    assert "on its way False b" in text and "on its way False c" in text and "on its way False a" not in text
    assert "started early" not in (tmp_path / "runner.log").read_text(encoding="utf-8")


def test_a_tool_started_early_gives_way_before_it_starts_processes(monkeypatch):
    from tools import early
    waits = []
    monkeypatch.setattr(early.time, "sleep", waits.append)
    monkeypatch.setenv(early.EARLY, str(lm.GIVE_WAY))
    early.give_way()
    monkeypatch.delenv(early.EARLY)
    early.give_way()
    assert waits == [lm.GIVE_WAY, 0]


def test_a_tool_whose_turn_never_comes_ends(tmp_path, tool):
    """The runner ends those that wait; and one whose runner is gone, its input closed, ends by itself."""
    ended = _waiting(tmp_path, tool, "a")
    lm.end_early(tmp_path)
    assert ended.poll() is not None
    alone = _waiting(tmp_path, tool, "b")
    alone.stdin.close()
    assert alone.wait(timeout=60) != 0
    assert "never came" in _said(tmp_path, "never came") and "on its way" not in (tmp_path / "log.txt").read_text(encoding="utf-8")
