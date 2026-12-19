"""A run's STOP written while the step after the one asked is taken
(scripts/stop_at_step.py), on a made-up run's log: no card, no torch."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import stop_at_step  # noqa: E402

TEXT = "departure 16, 2026-12-19: the copies-in-queue mode"


@pytest.fixture(scope="module")
def stopper():
    return stop_at_step


def _run(tmp_path: Path, *steps: int) -> Path:
    run = tmp_path / "teaching"
    run.mkdir(parents=True, exist_ok=True)
    for step in steps:
        _log(run, step)
    return run


def _log(run: Path, step: int) -> None:
    with open(run / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": step, "time": "2026-12-19 18:00:00", "seconds": 90.0}) + "\n")


def _args(run: Path, step: int = 5399):
    return ["--run", str(run), "--step", str(step), "--text", TEXT]


def test_the_stop_lands_after_the_rows_step_and_not_before(stopper, tmp_path):
    """No STOP while the steps before are logged; once the asked step's
    row is there, the STOP holds the text, and the tool ends at the next
    step."""
    run, seen = _run(tmp_path, 5396), []

    def sleep(s):
        seen.append((s, (run / "STOP").exists()))
        _log(run, 5397 + len(seen) - 1)
    assert stopper.main(_args(run), sleep=sleep, priority=lambda: None) == 0
    assert seen == [(5.0, False)] * 3
    assert (run / "STOP").read_text(encoding="utf-8") == TEXT + "\n"
    assert not list(run.glob("*.tmp"))


def test_a_stop_seen_late_says_so_and_one_written_by_another_is_left(stopper, tmp_path):
    run = _run(tmp_path, 5396)
    assert stopper.main(_args(run), sleep=lambda s: [_log(run, 5397), _log(run, 5398), _log(run, 5399),
                                                     _log(run, 5400)], priority=lambda: None) == stopper.EXIT_LATE
    assert (run / "STOP").read_text(encoding="utf-8") == TEXT + "\n"

    other = _run(tmp_path / "other", 5396)
    assert stopper.main(_args(other), sleep=lambda s: (other / "STOP").write_text("pause G\n", encoding="utf-8"),
                        priority=lambda: None) == 0
    assert (other / "STOP").read_text(encoding="utf-8") == "pause G\n"


def test_it_refuses_too_late_a_standing_stop_no_log_or_no_text(stopper, tmp_path, capsys):
    late = _run(tmp_path / "late", 5399)
    assert stopper.main(_args(late), priority=lambda: None) == 2 and "too late" in capsys.readouterr().out
    standing = _run(tmp_path / "standing", 5300)
    (standing / "STOP").write_text("x\n", encoding="utf-8")
    assert stopper.main(_args(standing), priority=lambda: None) == 2
    assert stopper.main(_args(tmp_path / "none"), priority=lambda: None) == 2
    empty = _run(tmp_path / "empty", 5300)
    assert stopper.main(["--run", str(empty), "--step", "5399", "--text", " "], priority=lambda: None) == 2
    assert not (empty / "STOP").exists() and not (late / "STOP").exists()


def test_it_imports_no_torch():
    code = f"import sys; sys.path.insert(0, {str(ROOT)!r}); import scripts.stop_at_step; print('torch' in sys.modules)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip() == "False"
