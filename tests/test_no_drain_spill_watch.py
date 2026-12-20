"""The copies-in-queue mode's spill reading beside the run
(training/metrics/no_drain_20261219/spill_watch.py), on made-up counters
and a made-up run's log: no card, no Windows, no torch."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from helpers.no_drain import FOLDER, load  # noqa: E402

CARD = "luid_0x00000000_0x0000aaaa_phys_0"
TOOL, CHILD, OTHER = 10, 11, 20


@pytest.fixture(scope="module")
def spill():
    return load("spill_watch")


def _counters(shared_mb, copy=0.0, pid=CHILD):
    """One Get-Counter reading as card_sampler.counter_text gives it: the
    tool's interpreter `pid` holds `shared_mb` of shared memory and keeps
    the copy engine `copy` percent busy; another program holds 900 MB."""
    rows = [(r"\\pc\gpu adapter memory({a})\dedicated usage", CARD, 8 << 30),
            (r"\\pc\gpu process memory({a})\dedicated usage", f"pid_{pid}_{CARD}", 3000 << 20),
            (r"\\pc\gpu process memory({a})\dedicated usage", f"pid_{OTHER}_{CARD}", 900 << 20),
            (r"\\pc\gpu process memory({a})\shared usage", f"pid_{pid}_{CARD}", int(shared_mb * (1 << 20))),
            (r"\\pc\gpu engine({a})\utilization percentage", f"pid_{pid}_{CARD}_eng_0_engtype_compute 0", 99.0),
            (r"\\pc\gpu engine({a})\utilization percentage", f"pid_{pid}_{CARD}_eng_1_engtype_copy", copy)]
    return "\n".join(f"{p.format(a=i)}|{i}={v}" for p, i, v in rows)


class Run:
    """A teaching's folder whose tool logs a step at `log(step, t)`."""

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.log(4724, time.time() - 3600)

    def log(self, step: int, t: float) -> None:
        row = {"step": step, "decisions": 100, "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))}
        with open(self.folder / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def _watch(spill, tmp_path, texts, roots):
    """A Watch on stand-ins: the counters' texts and the tool's roots in the
    order asked (each list's last again after)."""
    run, out = Run(tmp_path / "teaching"), tmp_path / "spill"
    out.mkdir()

    def next_of(values):
        return lambda *a: values.pop(0) if len(values) > 1 else values[0]
    return run, out, spill.Watch(run.folder, out, read=next_of(texts), roots=next_of(roots),
                                 tree=lambda root: {root, CHILD})


def test_a_spill_is_two_readings_in_a_row_past_the_process_baseline(spill, tmp_path):
    """The baseline is the tool's shared memory at its first reading once
    its process has logged a step. One reading past the margin and then
    back is no spill; two in a row are, and SPILL holds both. A new process
    takes a baseline of its own. A reading that gave no counters is
    written as such and changes nothing."""
    started = time.time() - 60
    texts = [_counters(80.0), _counters(116.0), _counters(190.0), _counters(117.0), None,
             _counters(190.0), _counters(200.0), _counters(300.0), _counters(310.0)]
    roots = [[(TOOL, started)]] * 7 + [[(30, time.time() + 5)]] * 2
    run, out, watch = _watch(spill, tmp_path, texts, roots)
    first = watch.once()                                  # no step logged since the process began: no baseline
    assert first["tool_pid"] == TOOL and first["baseline_shared_mb"] is None and first["own_shared_mb"] == 80.0
    run.log(4725, time.time())
    rows = [watch.once() for _ in range(6)]
    assert [r.get("baseline_shared_mb") for r in rows] == [116.0, 116.0, 116.0, None, 116.0, 116.0]
    assert "error" in rows[3] and rows[0]["engines"]["copy"] == 0.0 and rows[0]["own_mb"] == 3000.0
    lines = (out / spill.SPILL).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1                                # 190 then 117 is not one; 190 and 200 are
    line = json.loads(lines[0])
    assert line["baseline_shared_mb"] == 116.0 and [r["own_shared_mb"] for r in line["readings"]] == [190.0, 200.0]
    again = [watch.once() for _ in range(2)]              # a new process, started after the last step logged
    assert [r["tool_pid"] for r in again] == [30, 30] and all(r["baseline_shared_mb"] is None for r in again)
    assert len((out / spill.SPILL).read_text(encoding="utf-8").splitlines()) == 1
    assert len((out / spill.READINGS).read_text(encoding="utf-8").splitlines()) == 9


def test_with_no_tool_running_the_reading_is_written_for_nothing_of_the_runs(spill, tmp_path):
    run, out, watch = _watch(spill, tmp_path, [_counters(500.0)], [[]])
    row = watch.once()
    assert row["tool_pid"] is None and row["own_shared_mb"] == 0.0 and "baseline_shared_mb" not in row
    assert not (out / spill.SPILL).exists()


def test_the_tools_root_is_the_launcher_and_the_run_s_other_programs_are_not_it(spill, monkeypatch):
    """A venv's python.exe is a launcher whose child runs the same command
    line: the root is the one whose parent does not. The legs' runner and
    the chain are not the tool."""
    procs = [(5, 1, ["python", "scripts/teach_legs_local.py", "--copies-in-queue"], 100.0),
             (10, 5, ["python.exe", "-u", "scripts/teach_local.py", "--copies-in-queue", "--"], 200.0),
             (11, 10, ["python.exe", "-u", "scripts\\teach_local.py", "--copies-in-queue", "--"], 200.5),
             (12, 1, ["python", "training/metrics/large_network_20261204/chain_20261207.py"], 50.0),
             (13, 1, None, 10.0)]
    fake = types.SimpleNamespace(process_iter=lambda attrs: [
        types.SimpleNamespace(info={"pid": pid, "ppid": ppid, "cmdline": cmd, "create_time": t})
        for pid, ppid, cmd, t in procs])
    monkeypatch.setitem(sys.modules, "psutil", fake)
    assert spill.tool_roots() == [(10, 200.0)]


def test_it_refuses_a_folder_in_the_run_and_ends_at_its_step_or_its_stop(spill, tmp_path, capsys):
    run = Run(tmp_path / "teaching")
    for out, word in ((run.folder / "spill", "in the run's folder"), (run.folder, "in the run's folder")):
        assert spill.main(["--run", str(run.folder), "--out", str(out)], priority=lambda: None) == 2
        assert word in capsys.readouterr().out
    full = tmp_path / "full"
    full.mkdir()
    (full / "x").write_text("x", encoding="utf-8")
    assert spill.main(["--run", str(run.folder), "--out", str(full)], priority=lambda: None) == 2
    assert spill.main(["--run", str(tmp_path / "none"), "--out", str(tmp_path / "a")], priority=lambda: None) == 2

    out, slept = tmp_path / "spill", []
    watch = spill.Watch(run.folder, out, read=lambda: _counters(100.0), roots=lambda: [], tree=lambda r: {r})

    def sleep(s):
        slept.append(s)
        run.log(4724 + len(slept), time.time())
    assert spill.main(["--run", str(run.folder), "--out", str(out), "--every-min", "10", "--until-step", "4727"],
                      watch=watch, sleep=sleep, priority=lambda: None) == 0
    assert slept == [600.0] * 3 and len((out / spill.READINGS).read_text().splitlines()) == 4

    out2 = tmp_path / "stopped"
    watch2 = spill.Watch(run.folder, out2, read=lambda: None, roots=lambda: [], tree=lambda r: {r})
    assert spill.main(["--run", str(run.folder), "--out", str(out2)], watch=watch2,
                      sleep=lambda s: (out2 / spill.STOP).write_text("done\n", encoding="utf-8"),
                      priority=lambda: None) == 0
    assert len((out2 / spill.READINGS).read_text().splitlines()) == 1


def test_the_reading_imports_no_torch():
    code = (f"import sys; sys.path.insert(0, {str(FOLDER)!r}); import spill_watch; "
            f"print('torch' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip() == "False"
