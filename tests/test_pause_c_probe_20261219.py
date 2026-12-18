"""Pause C's card probe (training/metrics/pause_c_20261219/card_probe.py,
checks.run_probe) and its relaunch check (checks.relaunch_status,
run_pause_c.py --check-relaunch) on the CPU: the probe's computation with
--device cpu in a fresh isolated process, a wrong value, its refusal of
the card without the waits, a probe that hangs or ends with no reading,
--check-relaunch's exits 0, 4 and 6, and what the process list matches
while the pause runs. Nothing runs on a card."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training" / "metrics" / "pause_c_20261219"))

import card_probe as P  # noqa: E402
import checks  # noqa: E402
import run_pause_c as R  # noqa: E402

torch = pytest.importorskip("torch")
NAMES = {f"{op}_{t}" for op in ("matmul", "elementwise", "row_sums") for t in ("float32", "float16")}


def test_the_probe_reads_right_on_the_cpu_isolated_and_serialized(tmp_path, monkeypatch):
    """A fresh process, `-I`, from an empty temporary folder, with every
    launch waited for whatever the caller's environment holds."""
    monkeypatch.setenv("AMD_SERIALIZE_COPY", "3")
    monkeypatch.setenv("AMD_LOG_LEVEL", "4")
    monkeypatch.delenv("AMD_SERIALIZE_KERNEL", raising=False)
    env = checks.probe_env()
    assert env["AMD_SERIALIZE_KERNEL"] == "3" and env["HIP_VISIBLE_DEVICES"] == "1"
    assert "AMD_SERIALIZE_COPY" not in env and "AMD_LOG_LEVEL" not in env
    r = checks.run_probe(Path(sys.executable), tmp_path / "probe.log", device="cpu")
    assert r["ok"] and r["rc"] == 0 and r["why"] is None, r
    line = r["reading"]
    assert line["isolated"] and line["device"] == "cpu"
    assert line["waits"] == {"AMD_SERIALIZE_KERNEL": "3", "AMD_SERIALIZE_COPY": None, "HIP_VISIBLE_DEVICES": "1"}
    cwd = Path(line["cwd"])
    assert cwd.name.startswith("pause_c_probe_") and ROOT not in cwd.parents and not cwd.exists()
    assert set(line["checks"]) == NAMES and all(c["equal"] and c["differ"] == 0 for c in line["checks"].values())


def test_every_value_is_an_exact_nonzero_integer():
    """So any order of summation and any width of accumulation gives the
    same bits, in float16 as in float32, and no -0.0 arises."""
    want = P.expected(torch)
    assert set(want) == NAMES
    for name, v in want.items():
        x = v.to(torch.float64)
        assert bool((x == x.round()).all() and (x >= 1).all() and (x < 2048).all()), name
    for op in ("matmul", "elementwise", "row_sums"):
        assert torch.equal(want[f"{op}_float16"].double(), want[f"{op}_float32"].double())


def test_the_probe_names_a_wrong_value(monkeypatch, capsys):
    real = P.compute

    def wrong(torch_, device):
        got = real(torch_, device)
        got["matmul_float16"][3, 5] += 1
        return got

    monkeypatch.setattr(P, "compute", wrong)
    assert P.main(["--device", "cpu"]) == 1
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert not line["ok"] and line["why"] == "differ: matmul_float16"
    assert line["checks"]["matmul_float16"]["differ"] == 1 and line["checks"]["matmul_float32"]["equal"]


def test_compare_reads_bits_dtypes_and_shapes():
    want = P.expected(torch)
    got = {k: v.clone() for k, v in want.items()}
    got["row_sums_float32"] = got["row_sums_float32"].to(torch.float64)
    del got["elementwise_float16"]
    c = P.compare(torch, got, want)
    assert not c["row_sums_float32"]["equal"] and not c["elementwise_float16"]["equal"]
    assert c["matmul_float16"]["equal"]
    zero = P.compare(torch, {"x": torch.tensor([-0.0])}, {"x": torch.tensor([0.0])})
    assert zero["x"] == {"equal": False, "elements": 1, "differ": 1}


@pytest.mark.parametrize("env, refused", [({}, True), ({"AMD_SERIALIZE_KERNEL": "3"}, False),
                                          ({"AMD_SERIALIZE_KERNEL": "3", "AMD_SERIALIZE_COPY": "3"}, True),
                                          ({"AMD_SERIALIZE_COPY": "3"}, True)])
def test_the_probe_refuses_the_card_unless_every_launch_waits(monkeypatch, capsys, env, refused):
    for k in ("AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert bool(P.waits_refused("cuda")) == refused and P.waits_refused("cpu") is None
    if refused:
        assert P.main(["--device", "cuda"]) == 2
        line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert line["why"].startswith("not run: AMD_SERIALIZE_KERNEL") and "torch" not in line


HANG = "import os, time\nprint(os.getpid(), flush=True)\ntime.sleep(120)\n"
SILENT = "import sys\nsys.exit(3)\n"


@pytest.mark.parametrize("body, why", [(HANG, "did not finish in 3 s: its process tree was killed"),
                                       (SILENT, "ended rc=3: with no line of its reading")])
def test_a_probe_that_hangs_or_ends_without_its_reading_does_not_read_right(tmp_path, body, why):
    psutil = pytest.importorskip("psutil")
    script = tmp_path / "fake_probe.py"
    script.write_text(body, encoding="utf-8")
    t0 = time.monotonic()
    r = checks.run_probe(Path(sys.executable), tmp_path / "probe.log", device="cpu", timeout_s=3, script=script)
    assert not r["ok"] and r["why"] == why, r
    assert time.monotonic() - t0 < 3 + 2 * checks.PROBE_GRACE_S + 10
    if body == HANG:
        pid = int(next(x for x in (tmp_path / "probe.log").read_text().splitlines() if x.strip().isdigit()))
        assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


@pytest.fixture
def relaunch(tmp_path, monkeypatch):
    """--check-relaunch with the probe stood in for (it reads right unless
    `s.ok` is False; `s.probes` counts its runs), the process list
    (`s.alive`, matched by the names asked) and the card's counters
    (`s.theirs`, checks.card_theirs)."""
    s = SimpleNamespace(ok=True, alive=[], probes=0, out=tmp_path / "out", run=tmp_path / "run", theirs=None)
    s.out.mkdir()
    s.run.mkdir()

    def probe(python, log, device="cuda", timeout_s=checks.PROBE_TIMEOUT_S, script=checks.PROBE):
        s.probes += 1
        return {"ok": s.ok, "rc": 0 if s.ok else None, "seconds": 0.1, "reading": {}, "log": str(log),
                "why": None if s.ok else f"did not finish in {timeout_s:g} s: its process tree was killed"}

    monkeypatch.setattr(checks, "run_probe", probe)
    monkeypatch.setattr(checks, "tools_alive",
                        lambda names=checks.RUN_TOOLS: [x for x in s.alive if any(t in x for t in names)])

    def theirs(timeout_s=checks.COUNTERS_TIMEOUT_S):
        if isinstance(s.theirs, Exception):
            raise s.theirs
        return s.theirs

    monkeypatch.setattr(checks, "card_theirs", theirs)
    return s


def check(s, capsys):
    code = R.main(["--check-relaunch", "--out", str(s.out), "--run", str(s.run)])
    return code, capsys.readouterr().out


def test_check_relaunch_clear_and_launch_wait(relaunch, capsys):
    assert check(relaunch, capsys)[0] == 0 and relaunch.probes == 1
    (relaunch.out / checks.OPEN).write_text("2026-12-19 10:00:00\ndq: fix/dq-serialized at 79c2da0e, on the card\n")
    code, text = check(relaunch, capsys)
    assert code == 4 and "Write LAUNCH_WAIT" in text and "the card probe read right" in text
    (relaunch.run / "LAUNCH_WAIT").write_text("pause C: OPEN stood\n")
    assert check(relaunch, capsys)[0] == 0


def test_check_relaunch_is_6_when_the_probe_does_not_read_right_whatever_else_stands(relaunch, capsys):
    relaunch.ok = False
    code, text = check(relaunch, capsys)
    assert code == 6 and text.startswith("the card is not shown to compute: the card probe did not finish in 120 s")
    assert "the restart of the machine is the run's session's to order" in text
    (relaunch.out / checks.FAULT).write_text("2026-12-19 10:05:00 dq: the check's own fault (exit 5)\n")
    code, text = check(relaunch, capsys)
    lines = text.splitlines()
    assert code == 6 and lines[0].startswith("the card is not shown to compute")
    assert any(x.startswith("also standing: FAULT") and "LAUNCH_WAIT" in x for x in lines[1:])


@pytest.mark.parametrize("theirs, why", [
    ("python.exe (pid 7) at 90% of a GPU engine", "python.exe (pid 7) at 90% of a GPU engine"),
    ("its counters could not be read (the engines' time), so it is taken as the user's", "the engines' time"),
    (OSError("no answer"), "its counters could not be read (OSError: no answer), so it is taken as the user's"),
])
def test_check_relaunch_does_not_probe_on_the_users_card(relaunch, capsys, theirs, why):
    """The relaunch's probe is a part of the pause on the card: Windows'
    counters are read before it, and it does not start while the user's
    programs work on the card or the counters cannot be read."""
    relaunch.theirs = theirs
    code, text = check(relaunch, capsys)
    assert code == 4 and relaunch.probes == 0
    assert "the card probe was not run: the card is the user's (" in text and why in text
    relaunch.theirs = None
    assert check(relaunch, capsys)[0] == 0 and relaunch.probes == 1


RUNNER_LINE = "pid 9: python -u training/metrics/pause_c_20261219/run_pause_c.py --out x"


@pytest.mark.parametrize("alive", [RUNNER_LINE,
                                   "pid 11: python -I training/metrics/pause_c_20261219/card_probe.py --device cuda"])
def test_check_relaunch_does_not_probe_beside_a_program_of_the_pause(relaunch, capsys, monkeypatch, alive):
    """The runner counts until ENDED: after CARD_DONE it still reads the
    last part's end, which may be a fault. While it lives, OPEN is its part
    and asks for no LAUNCH_WAIT. A probe left alive counts always."""
    monkeypatch.setattr(checks, "ENDED_WAIT_S", 0.5)
    relaunch.alive = [alive]
    (relaunch.out / checks.OPEN).write_text("2026-12-19 10:00:00\nfp16: feature/fp16-trunk-weights at 1b213ef2\n")
    code, text = check(relaunch, capsys)
    assert code == 4 and relaunch.probes == 0 and "the card probe was not run" in text
    assert ("Write LAUNCH_WAIT" in text) == (alive != RUNNER_LINE)
    (relaunch.out / checks.CARD_DONE).write_text("2026-12-19 10:30:00 the pause has let the card go\n")
    code, text = check(relaunch, capsys)
    assert code == 4 and relaunch.probes == 0
    assert ("Run --check-relaunch again once ENDED stands" in text) == (alive == RUNNER_LINE)
    (relaunch.out / checks.OPEN).unlink()
    (relaunch.out / checks.ENDED).write_text("0 read\n")
    code, text = check(relaunch, capsys)
    assert (code, relaunch.probes) == ((0, 1) if alive == RUNNER_LINE else (4, 0))


def test_check_relaunch_waits_for_the_runners_end_after_card_done(relaunch, capsys, monkeypatch):
    """Run as soon as CARD_DONE stands, it waits for ENDED while the runner
    reads the last part's end, then probes."""
    monkeypatch.setattr(checks, "ENDED_WAIT_S", 20.0)
    relaunch.alive = [RUNNER_LINE]
    (relaunch.out / checks.CARD_DONE).write_text("2026-12-19 10:30:00 the pause has let the card go\n")
    timer = threading.Timer(1.0, lambda: (relaunch.out / checks.ENDED).write_text("0 read\n"))
    timer.start()
    try:
        t0 = time.monotonic()
        code, text = check(relaunch, capsys)
    finally:
        timer.cancel()
    assert (code, relaunch.probes) == (0, 1) and 0.9 <= time.monotonic() - t0 < 10.0, text


def test_a_probe_that_would_not_end_does_not_hold_the_check(tmp_path, monkeypatch):
    """A probe stuck in the driver may not end when it is killed: the
    probe's every wait is bounded (checks.end_tree, where kill_tree's last
    wait has none), and it does not read right, naming the processes left."""
    psutil = pytest.importorskip("psutil")
    terminate, kill = psutil.Process.terminate, psutil.Process.kill
    monkeypatch.setattr(psutil.Process, "terminate", lambda self: None)
    monkeypatch.setattr(psutil.Process, "kill", lambda self: None)
    monkeypatch.setattr(checks, "PROBE_GRACE_S", 0.5)
    script = tmp_path / "fake_probe.py"
    script.write_text(HANG, encoding="utf-8")
    t0 = time.monotonic()
    r = checks.run_probe(Path(sys.executable), tmp_path / "probe.log", device="cpu", timeout_s=2, script=script)
    took = time.monotonic() - t0
    monkeypatch.setattr(psutil.Process, "terminate", terminate)
    monkeypatch.setattr(psutil.Process, "kill", kill)
    try:
        assert took < 2 + 2 * 0.5 + 5, took
        assert not r["ok"] and r["rc"] is None and r["survivors"], r
        assert r["why"].startswith(f"did not finish in 2 s, and its processes {r['survivors']} could not be ended")
    finally:
        for pid in r["survivors"]:
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass


# Its child holds none of the parent's pipes, so that the parent's output ends when the parent does.
ORPHAN = ("import subprocess, sys; d = subprocess.DEVNULL; p = subprocess.Popen([sys.executable, '-c', "
          "'import time; time.sleep(60)', *sys.argv[1:]], stdin=d, stdout=d, stderr=d); print(p.pid)")


def orphan(*args: str) -> int:
    """A python process that sleeps with `args` in its command line, outside
    this process's tree (its parent has exited)."""
    out = subprocess.run([sys.executable, "-c", ORPHAN, *args], capture_output=True, text=True, timeout=60).stdout
    return int(out.split()[-1])


def family(pid: int) -> set:
    psutil = pytest.importorskip("psutil")
    try:
        return {pid} | {c.pid for c in psutil.Process(pid).children(recursive=True)}
    except psutil.NoSuchProcess:
        return set()


def test_commands_in_the_pinned_worktree_do_not_stop_the_pause():
    """checks.tools_alive, which the runner reads before each part, takes
    python processes only (git is never one), outside the asking process's
    tree, by the names in their command line: a CPU command that names the
    pinned worktree, kernel_status.py or git names none; the teaching's
    runner does."""
    psutil = pytest.importorskip("psutil")
    pinned = r"C:\Users\momom2\wesnoth_runs\worktrees\run-20261207"
    quiet = orphan(pinned + r"\tools\kernel_status.py", "--json", "git", "-C", pinned, "status")
    named = orphan("scripts/teach_legs_local.py", "--run", "x")
    try:
        time.sleep(1.0)                             # a venv's launcher starts the interpreter as its child
        mine_quiet, mine_named = family(quiet), family(named)
        listed = {int(line.split(":")[0].split()[1]) for line in checks.tools_alive()}
        assert mine_quiet and not listed & mine_quiet
        assert listed & mine_named
    finally:
        for pid in family(quiet) | family(named):
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass


def test_the_relaunch_check_counts_a_process_that_names_the_pauses_folder(tmp_path):
    """A part's process whose parent died (the dq tests' pytest names none
    of RUN_TOOLS) is still the pause's: every process of a part names its
    folder. The runner's own line counts only until ENDED."""
    psutil = pytest.importorskip("psutil")
    out = tmp_path / "pause_out"
    out.mkdir()
    stray = orphan("-m", "pytest", "tests/test_hip_kernels.py", "--dq-bounds-out", str(out / "dq" / "guard_tests"))
    try:
        time.sleep(1.0)
        pids = family(stray)
        listed = {int(line.split(":")[0].split()[1]) for line in checks.pause_alive(out)}
        assert pids and listed & pids
        (out / checks.ENDED).write_text("5 FAULT: x\n")
        listed = {int(line.split(":")[0].split()[1]) for line in checks.pause_alive(out)}
        assert listed & pids
    finally:
        for pid in family(stray):
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass


# A launcher's shape (a venv's python.exe, Git's cmd\git.exe): a process whose child holds its output.
HOLDER = ("import subprocess, sys, time\n"
          "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
          "open('child.pid', 'w').write(str(child.pid))\n"
          "time.sleep(60)\n")


def test_a_call_before_the_pause_whose_child_hangs_is_ended_with_its_tree(tmp_path, monkeypatch):
    """The checks' git calls and runs of kernel_status.py end with their
    process tree past their timeout (checks.bounded_run). On Windows,
    subprocess.run's timeout kills the process alone and then reads its
    pipes with no bound: against this process, under the venv's launcher,
    a timeout of 3 s returned after 40 s on 2026-12-18."""
    psutil = pytest.importorskip("psutil")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "kernel_status.py").write_text(HOLDER, encoding="utf-8")
    monkeypatch.setattr(checks, "WHEEL_TIMEOUT_S", 3.0)
    t0 = time.monotonic()
    got = checks.wheel_status(Path(sys.executable), tmp_path)
    took = time.monotonic() - t0
    pid = int((tmp_path / "child.pid").read_text())
    try:
        assert got["error"].startswith("TimeoutExpired") and took < 3 + 2 * checks.CALL_GRACE_S + 5, (got, took)
        assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    finally:
        for q in family(pid):
            try:
                psutil.Process(q).kill()
            except psutil.NoSuchProcess:
                pass


def test_a_call_before_the_pause_gives_its_output():
    rc, out, err = checks.bounded_run([sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr)"],
                                      ROOT, 30.0)
    assert (rc, out.strip(), err.strip()) == (0, "out", "err")
    assert checks.git(["rev-parse", "--is-inside-work-tree"], ROOT) == "true"
