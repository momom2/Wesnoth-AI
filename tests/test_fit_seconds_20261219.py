"""The fit of a teaching step's seconds (training/metrics/step_tokens_20261219/fit_seconds.py):
the flags read from a teaching's logs (the process of record of a step taken
again, its code and wait mode, the overflow run again inside a step, the
probe before one), and the adjusted speed reading, which reads a known
slowdown between two windows of unlike groups where the plain ratio cannot."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "training" / "metrics" / "step_tokens_20261219"
sys.path.insert(0, str(FOLDER))

import fit_seconds as fs  # noqa: E402 -- from FOLDER, by the name the program has there

CMD = "C:\\venv\\python.exe -u scripts/teach_local.py {flag}-- --start x.pt --run r --rounds 609 1027"


def _teaching(tmp_path: Path, copies_flag: str = "--wait-copies-only ") -> Path:
    t = tmp_path / "teaching"
    t.mkdir()
    (t / "runner.log").write_text(
        "2026-12-17 14:54:44 leg to step 4000: scripts/teach_local.py --wait-copies-only ... "
        "(cut at 5334 min, teach.log; code 698442d7, copies waited for)\n"
        "2026-12-17 16:00:00 match at step 4000: scripts/match_local.py --label ... "
        "(cut at 480 min, matches.log; code 698442d7, unserialized)\n"
        "2026-12-18 00:06:41 leg to step 4000: scripts/teach_local.py -- ... "
        "(cut at 5334 min, teach.log; code b4717c21, serialized)\n", encoding="utf-8")
    log = [
        f"==== 2026-12-17 14:54:44 {CMD.format(flag=copies_flag)}",
        "2026-12-17 14:56:00,100 pg_teach INFO step 1: 4 game-sides, 700 decisions in 60 s; policy CE 1.6",
        "2026-12-17 14:58:00,100 pg_teach INFO probe at step 1: 15 game-sides, 4956 decisions in 130 s",
        "2026-12-17 14:59:00,100 pg_teach INFO step 2: 4 game-sides, 900 decisions in 61 s; policy CE 1.6",
        "2026-12-17 15:00:00,100 pg_game_pass INFO a group's gradient overflowed: run again at loss scale 2048",
        "2026-12-17 15:01:00,100 pg_teach INFO step 3: 4 game-sides, 800 decisions in 62 s; policy CE 1.6",
        "",
        f"==== 2026-12-18 00:06:41 {CMD.format(flag='')}",
        "2026-12-18 00:08:00,100 pg_teach INFO step 3: 4 game-sides, 800 decisions in 30 s; policy CE 1.6",
        "2026-12-18 00:09:00,100 pg_teach INFO step 4: 4 game-sides, 600 decisions in 31 s; policy CE 1.6",
    ]
    (t / "teach.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    rows = [{"step": 1, "time": "2026-12-17 14:56:00", "apply_seconds": 1.0},
            {"step": 2, "time": "2026-12-17 14:59:00", "apply_seconds": 1.1},
            {"step": 3, "time": "2026-12-18 00:07:59", "apply_seconds": 0.7},
            {"step": 4, "time": "2026-12-18 00:09:00", "apply_seconds": 0.8}]
    (t / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return t


def test_flags_follow_the_step_of_record(tmp_path):
    flags = {f.step: f for f in fs.step_flags(_teaching(tmp_path))}
    assert [flags[k].code for k in (1, 2, 3, 4)] == ["698442d7", "698442d7", "b4717c21", "b4717c21"]
    assert [flags[k].mode for k in (1, 2)] == [fs.COPIES] * 2
    assert flags[3].mode == "serialized"
    # step 3 was taken again by the second process: its row is that taking's, with no overflow
    assert (flags[3].process, flags[3].ordinal, flags[3].overflow) == ("2026-12-18 00:06:41", 1, False)
    assert flags[2].after_probe and not flags[1].after_probe and not flags[4].after_probe
    assert [flags[k].apply_seconds for k in (1, 2, 3, 4)] == [1.0, 1.1, 0.7, 0.8]


def test_flags_refuse_a_mode_the_command_line_denies(tmp_path):
    with pytest.raises(SystemExit):
        fs.step_flags(_teaching(tmp_path, copies_flag=""))


def _steps(rng, n, slow=1.0, heavy=1.0) -> fs.Steps:
    """Synthetic steps whose seconds follow the hypothesis' form exactly, up
    to 1% noise, times a machine factor `slow`; `heavy` scales the tokens a
    decision (unlike groups)."""
    d = rng.integers(100, 2600, n).astype(float)
    t = np.ceil(d / rng.uniform(3.0, 4.0, n))
    staged = d * rng.uniform(200, 500, n) * heavy
    q = staged ** 2 / t * rng.uniform(0.2, 0.4, n)
    s1, s2 = staged + 66 * d, (staged + 66 * d) ** 2 / t
    seconds = (2 + 0.005 * d + 0.07 * t + 1.5e-4 * s1 + 2.5e-9 * s2) * slow * rng.normal(1, 0.01, n)
    zero = np.zeros(n)
    return fs.Steps(step=np.arange(n), seconds=seconds, decisions=d, time_steps=t, tokens_sum=s1, tokens_sq_sum=s2,
                    staged_sum=staged, side_sq_sum=q, rows_longest_sq_sum=q, chunk_first=zero, process_first=zero,
                    after_probe=zero, overflow=zero, apply_seconds=zero + 1.0)


def test_adjusted_reading_sees_a_slowdown_the_plain_ratio_misreads():
    rng = np.random.default_rng(20261219)
    train = _steps(rng, 600)
    light, heavy = _steps(rng, 100, heavy=0.8), _steps(rng, 100, slow=1.03, heavy=1.25)
    r = fs.reading(train, [light, heavy], fs.HEADLINE, "none")
    assert abs(r["adjusted"]["pct"] - 3.0) < 3 * r["adjusted"]["se_pct"] < 1.0
    assert r["plain"]["pct"] > 10.0            # the heavier groups' tokens, read as slowness
    # a step whose gradient overflowed ran its group twice: predicted twice
    f = fs.fit(train, fs.HEADLINE)
    twice = fs.Steps(**{k: v.copy() for k, v in vars(light).items()})
    twice.overflow[:] = 1.0
    assert np.allclose(f.predict(twice), 2 * f.predict(light))


def test_window_ratio_is_departure_11s_estimator():
    s, d = np.array([90.0, 120.0, 60.0, 200.0]), np.array([900.0, 1300.0, 650.0, 2000.0])
    a, se = fs.window_ratio(s, d)
    r = s.sum() / d.sum()
    assert a == pytest.approx(r)
    assert se == pytest.approx(np.sqrt(((s - r * d) ** 2).sum() / (4 * 3)) / d.mean())


def test_load_steps_keeps_copies_only_steps(tmp_path):
    t = _teaching(tmp_path)
    flags = tmp_path / "flags.csv"
    fs.write_flags(t, flags)
    table = tmp_path / "steps.csv"
    cols = ["step", "chunk", "group", "decisions", "time_steps", "tokens_sum", "tokens_sq_sum", "staged_sum",
            "side_sq_sum", "rows_longest_sq_sum", "seconds_logged", "layers_together", "agrees"]
    with open(table, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for k in (1, 2, 3, 4):
            w.writerow([k, 0, k - 1, 700, 200, 3e5, 5e8, 2e5, 1e8, 2e8, 60.0, True, k != 2])
    s = fs.load_steps(table, flags, None, 1, 4)
    assert s.step.tolist() == [1]               # 2 disagrees with its row; 3 and 4 ran serialized
    assert s.chunk_first.tolist() == [1.0] and s.process_first.tolist() == [1.0]
