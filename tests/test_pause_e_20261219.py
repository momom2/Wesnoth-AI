"""Pause E's runner (training/metrics/pause_e_20261219) on the CPU: its
refusals before anything runs, and its order, markers, environment, bound
and records with note 3's order test replaced by a fake that does as it is
told (writes its LEG_OPEN in the run's folder and its OPEN, its records,
its FAULT with the run's LAUNCH_WAIT, logs; prints, touches a file,
sleeps, exits), and the card probe stood in for. Nothing runs on a card:
Windows' readings and the process list are stood in for. How each of the
order test's ends is read, and the probe's before it, is in
test_pause_e_ends_20261219.py, which uses this harness
(`stand_in_machine`, `stand_in_windows`, `pause`, `environ_kept`);
--check-relaunch, the process lists and the STOP check are in
test_pause_e_relaunch_20261219.py."""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import gpu_yield, local_machine  # noqa: E402
from training.metrics.pause_c_20261219 import checks as C  # noqa: E402
from training.metrics.pause_c_20261219 import watch  # noqa: E402
from training.metrics.pause_e_20261219 import e_checks as checks  # noqa: E402
from training.metrics.pause_e_20261219 import run_pause_e as R  # noqa: E402

REAL_THEIRS = R.Pause.theirs

# The order test's stand-in, put at its own path in a fake worktree: it does what behaviour.json at the worktree's
# root says, and notes what it saw in seen.json in its --out. "marks" writes its LEG_OPEN in --run as
# run_order_tests.py does (check_marks.open_marks: created, its second line naming the test and its folder) and its
# OPEN, and removes both at its end (close_marks) unless "leave" (its LEG_OPEN alone with "leave_leg"); "fault" writes its FAULT and appends the same text
# to the run's LAUNCH_WAIT (fault_marks), before its sleep with "fault_early"; "run_files" writes in --run.
FAKE = """
import json, os, sys, time
from pathlib import Path
root = Path(__file__).resolve().parents[3]
do = json.loads((root / "behaviour.json").read_text())
args = sys.argv[1:]
out, run = (Path(args[args.index(k) + 1]) for k in ("--out", "--run"))
out.mkdir(parents=True, exist_ok=True)
seen = {"t": time.time(), "argv": args, "open": (out.parent / "OPEN").exists(), "cwd": os.getcwd(),
        "env": {k: os.environ.get(k) for k in ("HIP_VISIBLE_DEVICES", "HIP_PATH", "PYTHONDONTWRITEBYTECODE")},
        "names": sorted(os.environ)}
(out / "seen.json").write_text(json.dumps(seen))
leg = f"2026-12-19 11:00:00\\nthe extended order test (training/metrics/no_drain_20261219/run_order_tests.py, out {out})\\n"
def close():
    (out / "OPEN").unlink(missing_ok=True)
    p = run / "LEG_OPEN"
    if p.is_file() and p.read_bytes() == leg.encode() and not do.get("leave_leg"):
        p.unlink()
def fault():
    (out / "FAULT").write_text(do["fault"] + "\\n")
    with open(run / "LAUNCH_WAIT", "a") as f:
        f.write(do["fault"] + "\\n")
    if not do.get("leave"):
        close()
if do.get("marks"):
    with open(run / "LEG_OPEN", "xb") as f:
        f.write(leg.encode())
    (out / "OPEN").write_text("2026-12-19 11:00:00 the order test runs on the card\\n")
for name, body in do.get("logs", {}).items():
    (out / name).write_text(body)
for name, body in do.get("run_files", {}).items():
    (run / name).write_text(body)
if "labels" in do:
    (out / "labels.json").write_text(json.dumps(do["labels"]))
if "fault" in do and do.get("fault_early"):
    fault()
for name in do.get("touch", []):
    (out.parent / name).write_text("x")
time.sleep(do.get("sleep", 0))
if do.get("crash"):              # a status a process dies with: Windows' access violation, a signal elsewhere
    sys.exit(0xC0000005) if sys.platform == "win32" else os.kill(os.getpid(), 9)
if "fault" in do and not do.get("fault_early"):
    fault()
elif do.get("marks") and not do.get("leave"):
    close()
if "verdict" in do:
    (out / "verdict.json").write_text(json.dumps(do["verdict"]))
print(do.get("print", ""), flush=True)
sys.exit(do.get("rc", 0))
"""
DRIVERS = [{"key": "0001", "DriverDesc": "AMD Radeon RX 6600", "DriverVersion": "1.0", "DriverDate": "1-1-2026"}]
HELD = {"PASS": {"P1": True, "P2": True, "P3": True, "P4": True},
        "NOT INFORMATIVE": {"P1": True, "P2": False, "P3": True, "P4": True},
        "FAIL": {"P1": False, "P2": True, "P3": True, "P4": True}}
P2_CASE = "late:temporary:marker:torch:1 KiB and over"


def row(ms: float) -> dict:
    return {"to_card_ms": ms, "to_card_max_ms": ms * 1.5, "to_card_gb_per_s": 3.9, "to_host_ms": ms * 1.1,
            "to_host_max_ms": ms * 1.6, "to_host_gb_per_s": 3.6}


def speed_rows(big: dict) -> dict:
    """order_test_more.py's `speed`: the copies each way at 64 KiB, 1 MiB and 16 MiB (`big`)."""
    return {"65536": row(0.05), "1048576": row(0.4), "16777216": big}


def verdict(word: str = "PASS", held: dict = None, big: dict = None) -> dict:
    """order_verdict.py's verdict on the records, with run_order_tests.py's start, end and display driver."""
    held = held or HELD[word]
    big = big or row(5.0)
    bar = {"bytes": 16 << 20, "bar_ms": 200.0}
    bar.update({"under_the_bar": False, "not_timed": big} if big.get("skipped") else
               {**{f"{w}_{k}": big[f"{w}_{k}"] for w in ("to_card", "to_host") for k in ("ms", "max_ms")},
                "under_the_bar": big["to_card_max_ms"] < 200 and big["to_host_max_ms"] < 200})
    return {"verdict": word, "held": held,
            "P1_k0nosdma_wrong": {"order_test": {} if held["P1"] else {"late:pinned:marker:torch:1 KiB and over": 3},
                                  "more": {}},
            "P2_k0_case_wrong": 109 if held["P2"] else 0, "P3_k0_wrong": {} if held["P3"] else {"early:fill:x": 1},
            "P4_wrong": {"k3 order_test": {}, "k3 more": {}, "k0c3 order_test": {},
                         "k0c3 more": {} if held["P4"] else {"late:copy:x": 2}},
            "k0_reads_predicted_wrong": {"read:cpu:marker:big1:1 KiB and over": [4, 20]}, "k0_reads_others_wrong": {},
            "reduce_fills_shown": "shown", "speed": {k: speed_rows(big) for k in ("k3", "k0c3", "k0nosdma", "k0")},
            "bar_for_pause_f": bar, "began": 1_766_000_000.0, "ended": 1_766_000_600.0,
            "display_drivers_began": DRIVERS, "display_drivers": DRIVERS}


LABELS = {"k3": {"order_test": {"exit": 0, "seconds": 36.0, "stopped": None, "cut": False, "resets": 0, "starts": 0}}}
# labels.json as run_order_tests.py writes it after each program (its lines 263 to 273 at 51280120) once k3's and
# k0c3's programs ended ordinarily.
RAN = {label: {program: dict(LABELS["k3"]["order_test"]) for program in ("order_test", "more")}
       for label in ("k3", "k0c3")}
SETTINGS = {"k3": {"AMD_SERIALIZE_KERNEL": "3"}, "k0c3": {"AMD_SERIALIZE_COPY": "3"}}


def p4_record(label: str = "k3", program: str = "more", wrong: int = 0, event: int = 0, **extra) -> str:
    """A record of order_test.py's form (`program` "order_test") or order_test_more.py's under `label`, with what
    order_verdict.py checks of one (its settings, the others None; order_test_more.py's every case run): `wrong` of
    its cases' trials, and `event` of its events, read wrong; `extra` laid over it."""
    settings = {k: SETTINGS[label].get(k) for k in ("AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY", "PAL_DISABLE_SDMA")}
    r = {"label": label, "settings": settings, "display_resets": 0,
         "cases": {"late:copy:marker:torch:1 KiB and over": {"trials": 20, "wrong": wrong},
                   "early:fill:none:torch:under 1 KiB": {"trials": 20, "wrong": 0}},
         "event": {"marker:16x64": {"trials": 20, "of_those_the_copy_had_not_been_made": event}}}
    if program == "more":
        r["cases_run"] = ["fill", "copy", "clone", "reduce", "read", "speed"]
    return json.dumps({**r, **extra})


def ended(word: str = "PASS", **kw) -> dict:
    """run_order_tests.py's end with a verdict: its marks opened and closed, its programs' logs, labels.json and
    verdict.json, the verdict printed, exit 0 for PASS and 1 for another."""
    v = verdict(word, **kw)
    return {"marks": True, "verdict": v, "labels": LABELS, "rc": 0 if word == "PASS" else 1,
            "logs": {f"{k}.log": "ok\n" for k in ("k3", "k3.more", "k0c3", "k0nosdma", "k0nosdma.reduce_log", "k0")},
            "print": json.dumps({"verdict": word})}


ORDER_READ = ended("PASS")
RESET = "RESET_SEEN"           # a fake that touches this in --out stands for a display reset logged while it ran
EVENT = "EVENT_SEEN"           # one that only the runner's poll reads (card_events_now), not the reading after
STOP_TEXT = "pause E, 2026-12-19: the registered pause\n"


@pytest.fixture(autouse=True)
def environ_kept():
    """The runner takes the GPU runtimes' variables out of its process's
    environment (e_checks.clean_environ): the test's process gets its own
    back after each test."""
    kept = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(kept)


def stand_in_machine(monkeypatch) -> SimpleNamespace:
    """Windows' readings and the process list stood in for: a display
    reset is counted once a file RESET_SEEN stands in the pause's folder
    (`w.out`), `w.starts` starts of the driver, `w.alive` the tools
    alive, `w.theirs` the card's counters (card_theirs); `w.reads` notes,
    at each reading of the resets, whether CARD_DONE stood. Pause C's
    card_history, which pause E's checks call, reads them in pause C's
    module. The poll's reading while the order test runs (card_events_now)
    sees RESET_SEEN or EVENT_SEEN; `w.events` notes when it was asked."""
    w = SimpleNamespace(unread=[], out=None, starts=0, alive=[], reads=[], theirs=None, events=[])

    def resets(t0, strict=False):
        if w.out is None:
            return 0
        w.reads.append((w.out / checks.CARD_DONE).exists())
        return 1 if (w.out / RESET).exists() else 0

    def events(since, timeout_s=checks.EVENTS_QUERY_S, unread=None):
        w.events.append(time.monotonic())
        if unread is not None and w.unread:
            unread.extend(w.unread)
        if w.out is not None and ((w.out / RESET).exists() or (w.out / EVENT).exists()):
            return "1 display reset(s) since 11:00 (read while it ran)"
        return None

    monkeypatch.setattr(checks, "card_events_now", events)
    monkeypatch.setattr(C, "display_resets_since", resets)
    monkeypatch.setattr(C, "display_driver_starts_since", lambda t0: w.starts)
    monkeypatch.setattr(checks, "tools_alive", lambda names=checks.RUN_TOOLS: list(w.alive))
    monkeypatch.setattr(checks, "card_theirs", lambda timeout_s=checks.COUNTERS_TIMEOUT_S: w.theirs)
    return w


@pytest.fixture
def machine(monkeypatch):
    return stand_in_machine(monkeypatch)


def stand_in_windows(machine, monkeypatch) -> SimpleNamespace:
    """`machine`, with the checks before the pause passed, the card free
    of the user's programs, no settling, and the card probe stood in for:
    it reads right unless `w.probe_ok` is False (then it ends 1, or as
    `w.probe_end` says: its rc, why, survivors and the text of its log),
    and notes in `w.probes` whether OPEN stood while it ran; it takes
    `w.probe_s` seconds."""
    machine.probe_ok, machine.probes, machine.probe_end, machine.probe_s = True, [], {}, 0.0

    def probe(python, log, device="cuda", timeout_s=checks.PROBE_TIMEOUT_S, script=checks.PROBE):
        machine.probes.append({"log": log.name, "open": (log.parent / checks.OPEN).exists(), "t": time.time()})
        time.sleep(machine.probe_s)
        log.parent.mkdir(parents=True, exist_ok=True)
        end = {"rc": 1, "why": "ended rc=1: differ: matmul_float16", "survivors": [], "log_text": "x\n",
               **machine.probe_end}
        log.write_text(f"\n==== 2026-12-19 11:00:00 python -I card_probe.py\n{end['log_text']}")
        ok = machine.probe_ok
        return {"ok": ok, "rc": 0 if ok else end["rc"], "seconds": 0.1, "reading": {}, "log": str(log),
                "why": None if ok else end["why"], "survivors": [] if ok else end["survivors"]}

    monkeypatch.setattr(checks, "run_probe", probe)
    monkeypatch.setattr(checks, "preflight", lambda *args, **kw: {"refused": None})
    monkeypatch.setattr(R, "SETTLE_S", 0.0)
    monkeypatch.setattr(R, "POLL_S", 0.2)
    monkeypatch.setattr(R, "SURVIVOR_WAIT_S", 0.5)
    monkeypatch.setattr(R.Pause, "theirs", lambda self: None)
    return machine


@pytest.fixture
def windows(machine, monkeypatch):
    return stand_in_windows(machine, monkeypatch)


def pause(tmp_path: Path, w, order=ORDER_READ, **args):
    """The run's folder with the pause's STOP, a fake worktree whose order
    test does as `order` says, and the runner's arguments."""
    run = tmp_path / "run"
    run.mkdir(parents=True)
    (run / "STOP").write_text(STOP_TEXT, encoding="utf-8")
    part = R.registered_part(tmp_path / "wt_note3")
    script = part.worktree / part.script
    script.parent.mkdir(parents=True)
    script.write_text(FAKE, encoding="utf-8")
    (part.worktree / "behaviour.json").write_text(json.dumps(order), encoding="utf-8")
    w.out = tmp_path / "out"
    w.out.mkdir()
    a = SimpleNamespace(out=w.out, run=run, python=Path(sys.executable), pause_min=R.PAUSE_MIN)
    for k, v in args.items():
        setattr(a, k, v)
    return a, part


def seen(a):
    path = a.out / checks.ORDER / "seen.json"
    return json.loads(path.read_text()) if path.is_file() else None


def results(a):
    return json.loads((a.out / "results.json").read_text(encoding="utf-8"))


RUNTIME = {"AMD_SERIALIZE_KERNEL": "3", "AMD_SERIALIZE_COPY": "3", "PAL_DISABLE_SDMA": "1", "GPU_CP_DMA_COPY_SIZE": "1",
           "AMD_LOG_LEVEL": "4", "HSA_ENABLE_SDMA": "0", "ROC_ACTIVE_WAIT_TIMEOUT": "0", "HIP_LAUNCH_BLOCKING": "1",
           "CUDA_LAUNCH_BLOCKING": "1", "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True"}


def test_the_probe_then_the_order_test_under_its_own_settings(tmp_path, windows, monkeypatch):
    """The probe once, then the order test from note 3's worktree with no
    wait of the runner's and none of the GPU runtimes' variables the runner
    inherits (the card's pick and the SDK's location aside), OPEN standing
    around each; CARD_DONE as soon as its processes are gone, then Windows
    read once; its verdict, the copies' time and the bar for pause F in the
    summary."""
    for k, v in {**RUNTIME, "HIP_VISIBLE_DEVICES": "1", "HIP_PATH": "C:/hip"}.items():
        monkeypatch.setenv(k, v)
    a, part = pause(tmp_path, windows)
    assert R.Pause(a, part).run() == 0
    r, order = results(a), seen(a)
    p = r["parts"]["order"]
    assert p["verdict"] == "PASS" and p["held"] == HELD["PASS"] and p["rc"] == 0
    assert [x["log"] for x in windows.probes] == [checks.BASELINE_PROBE_LOG]
    assert windows.probes[0]["open"] and order["open"] and windows.probes[0]["t"] < order["t"]
    assert order["env"] == {"HIP_VISIBLE_DEVICES": "1", "HIP_PATH": "C:/hip", "PYTHONDONTWRITEBYTECODE": "1"}
    left = [n for n in order["names"] if n.upper().startswith(checks.RUNTIME_PREFIXES)
            and n.upper() not in checks.KEEP and not n.upper().startswith(checks.KEEP_PREFIXES)]
    assert left == [], left
    assert set(RUNTIME) <= set(r["environment_removed"]) and "HIP_VISIBLE_DEVICES" not in r["environment_removed"]
    assert Path(order["cwd"]).resolve() == part.worktree.resolve()
    assert order["argv"] == ["--run", str(a.run), "--out", str(a.out / "order"), "--log-reduce", "--stop-prefix",
                             "pause E"]
    assert p["cut_min"] == R.ORDER_BOUND_MIN == 29.0
    assert p["run_folder_before"] == {"stop": STOP_TEXT.strip(), "launch_wait": None, "leg_open": None}
    assert p["run_folder_after"]["not_ordinary"] == [] and p["run_folder_after"]["leg_open"] is None
    for name in (checks.OPEN, checks.NOT_ORDINARY, checks.FAULT):
        assert not (a.out / name).exists(), name
    assert not (a.run / checks.LEG_OPEN).exists() and not (a.run / checks.LAUNCH_WAIT).exists()
    assert windows.reads == [False, True], windows.reads     # before the order test, then once after CARD_DONE
    assert "no process of its parts lives" in (a.out / checks.CARD_DONE).read_text()
    log = (a.out / "runner.log").read_text()
    clock_line = next(x for x in log.splitlines() if "pause E started at" in x)
    assert f"CARD_DONE must stand by {r['card_done_by']}" in clock_line and f"ENDED by {r['ended_by']}" in clock_line
    started, done_by, ended_by = (time.mktime(time.strptime(r[k], "%Y-%m-%d %H:%M:%S"))
                                  for k in ("started", "card_done_by", "ended_by"))
    assert done_by - started == 60 * 36 and ended_by - done_by == 120
    assert "unserialized" in next(x for x in log.splitlines() if "order: training/metrics" in x)
    assert (a.out / checks.ENDED).read_text().startswith("0 read")
    summary = (a.out / "summary.txt").read_text()
    assert "order (exp/no-drain-mode at 51280120, rc=0" in summary and ": PASS: P1 to P4" in summary
    assert "16 MiB: to the card 5.00 ms mean, 7.50 slowest; to the host 5.50 mean, 8.00 slowest" in summary
    assert "(PASS, and the 16 MiB copy under 200 ms each way under k0nosdma): met" in summary
    assert "sizes not timed or cut by the guard" in summary and "(order_test_more.py, SKIP_MS): none" in summary
    assert "the display driver the same before its first program and after its last" in summary
    assert "schedules pause F" in summary and "Nothing of this pause asks for LAUNCH_WAIT" in summary
    assert checks.relaunch_check(a.out, a.run) == [] and checks.run_folder_notes(a.out, a.run) == []


def test_counts_not_read_while_it_runs_are_recorded_not_faults(tmp_path, windows, monkeypatch):
    """A count the poll's reading of Windows could not read is passed over,
    the reading after CARD_DONE covering the pause: it is counted in the
    part's record, with why (at most UNREAD_KEPT of them)."""
    monkeypatch.setattr(R, "EVENTS_EVERY_S", 0.0)
    windows.unread = [f"display reset(s): TimeoutError: no answer within 5 s ({k})" for k in range(7)]
    a, part = pause(tmp_path, windows, order={**ORDER_READ, "sleep": 1.5})       # lives through a few polls
    assert R.Pause(a, part).run() == 0
    r = results(a)["parts"]["order"]
    assert r["verdict"] == "PASS" and r["windows_reads"] >= 1
    assert r["windows_unread"] == 7 * r["windows_reads"]
    assert len(r["windows_unread_why"]) == min(R.UNREAD_KEPT, 7 * r["windows_reads"])
    ended_line = next(x for x in (a.out / "runner.log").read_text().splitlines() if "order: ended rc=0" in x)
    assert f"{r['windows_unread']} count(s) not read" in ended_line


def test_the_order_test_is_registered_from_note3_at_51280120():
    a = R.parser().parse_args([])
    assert a.note3_worktree == R.HOME / "wt" / "note3" and a.out == R.HOME / "wesnoth_runs" / "pause_e_20261219"
    assert a.python == R.HOME / "venvs" / "wesnoth_rocm" / "Scripts" / "python.exe"
    assert a.run == R.HOME / "wesnoth_runs" / "large_network" / "teaching"
    part = R.registered_part(a.note3_worktree)
    assert (part.branch, part.commit, part.name) == ("exp/no-drain-mode", "51280120", "order")
    assert part.script == "training/metrics/no_drain_20261219/run_order_tests.py"
    assert part.argv(R.RUN, a.out) == [part.script, "--run", str(R.RUN), "--out", str(a.out / "order"),
                                       "--log-reduce", "--stop-prefix", "pause E"]
    assert "--python" not in part.argv(R.RUN, a.out) and "--labels" not in part.argv(R.RUN, a.out)


def test_a_display_reset_while_it_ran_is_a_fault(tmp_path, windows):
    a, part = pause(tmp_path, windows, order={**ORDER_READ, "touch": [RESET]})
    assert R.Pause(a, part).run() == 5
    assert results(a)["parts"]["order"]["verdict"] == "FAULT"
    assert "Windows since the pause began: 1 display reset(s)" in (a.out / checks.FAULT).read_text()
    assert (a.out / checks.NOT_ORDINARY).is_file() and (a.out / checks.CARD_DONE).is_file()
    assert any("LAUNCH_WAIT" in b for b in checks.relaunch_check(a.out, a.run))


def test_a_hip_error_seen_while_it_runs_ends_it_at_once(tmp_path, windows):
    """A HIP error's text in what a program's log gained ends the order
    test at once, as a fault, where it would go on to its next program;
    the runtime's API log is not read for it (its lines name statuses as
    answers)."""
    logs = {"k0c3.log": "RuntimeError: HIP error: an illegal memory access was encountered\n",
            "reduce_api.log": "hipErrorInvalidValue returned by a query\n"}
    a, part = pause(tmp_path, windows, order={**ORDER_READ, "logs": logs, "sleep": 60})
    t0 = time.monotonic()
    assert R.Pause(a, part).run() == 5
    assert time.monotonic() - t0 < 20
    assert "k0c3.log names a HIP error" in (a.out / checks.FAULT).read_text()
    assert "names a HIP error" in results(a)["parts"]["order"]["hip_seen"]
    assert (a.run / checks.LEG_OPEN).is_file()      # killed with its programs running: its own, left
    a2, part2 = pause(tmp_path / "api", windows, order={**ORDER_READ, "logs": {"reduce_api.log": logs["reduce_api.log"]}})
    assert R.Pause(a2, part2).run() == 0


def test_a_display_reset_read_while_it_runs_ends_it_at_once(tmp_path, windows, monkeypatch):
    """Windows' resets and starts of the driver, read in the runner's
    process while the order test runs, end it at once as a fault; also when
    the reading after CARD_DONE does not see it."""
    monkeypatch.setattr(R, "EVENTS_EVERY_S", 0.2)
    a, part = pause(tmp_path, windows, order={**ORDER_READ, "touch": [EVENT], "sleep": 60})
    t0 = time.monotonic()
    assert R.Pause(a, part).run() == 5
    assert time.monotonic() - t0 < 20 and windows.events
    assert "(read while it ran)" in (a.out / checks.FAULT).read_text()
    assert "display reset(s)" in results(a)["parts"]["order"]["reset_seen"]
    assert results(a)["card_since_the_pause_began"]["display_resets"] == 0


CHILD = ("import subprocess, sys, time; d = subprocess.DEVNULL; "
         "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)', sys.argv[1]], stdin=d, stdout=d, "
         "stderr=d); time.sleep(60)")


def end_naming(folder: Path) -> None:
    """Kills every python process that names `folder` (a test's leftovers)."""
    psutil = pytest.importorskip("psutil")
    for line in watch.survivors({}, (str(folder),), "\0"):
        try:
            psutil.Process(int(line.split(":")[0].split()[1])).kill()
        except psutil.NoSuchProcess:
            pass


def test_a_process_of_it_that_outlives_it_leaves_no_card_done(tmp_path, windows, monkeypatch):
    """A process of the order test that does not end when its tree is
    killed (stood in for: only the root is killed) is a fault, and
    CARD_DONE is not written."""
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(local_machine, "kill_tree", lambda p, grace_s=10.0: (p.kill(), p.wait()))
    a, part = pause(tmp_path, windows, order={"rc": 0})
    (part.worktree / part.script).write_text(f"import sys\nsys.argv[1:] = [{str(a.out)!r}]\n" + CHILD,
                                             encoding="utf-8")
    try:
        assert R.Pause(a, dataclasses.replace(part, bound_min=0.05)).run() == 5
        r = results(a)
        left = [int(x.split(":")[0].split()[1]) for x in r["parts"]["order"]["alive_after_its_end"]]
        assert left and all(psutil.pid_exists(pid) for pid in left)
        assert "still alive after its end" in (a.out / checks.FAULT).read_text()
        assert not (a.out / checks.CARD_DONE).exists() and r["parts"]["order"]["verdict"] == "FAULT"
    finally:
        end_naming(a.out)


def test_the_reading_after_card_done_is_bounded(tmp_path, windows, monkeypatch):
    """ENDED stands within AFTER_MIN of CARD_DONE: Windows' reading after
    it is given up past AFTER_READ_S, and a count of the resets not read is
    counted as one."""
    monkeypatch.setattr(R, "AFTER_READ_S", 0.5)
    real = C.card_history

    def history(since):
        if (windows.out / checks.CARD_DONE).exists():
            time.sleep(3)
            return {"display_resets": 0, "driver_starts": 0, "why": None}
        return real(since)

    monkeypatch.setattr(checks, "card_history", history)
    a, part = pause(tmp_path, windows)
    assert R.Pause(a, part).run() == 5
    done, end = ((a.out / n).stat().st_mtime for n in (checks.CARD_DONE, checks.ENDED))
    assert end - done < 2.5
    assert "not read within 0.5 s" in (a.out / checks.FAULT).read_text()


@pytest.mark.parametrize("when", ["start", "before the order test"])
def test_counters_that_cannot_be_read_take_the_card_for_the_users(tmp_path, windows, monkeypatch, when):
    """A counter that timed out or failed reads in gpu_yield as no use and
    no memory: the runner's reading (pause C's card_theirs) takes that for
    the user's card, and starts nothing on it."""
    monkeypatch.setattr(R.Pause, "theirs", REAL_THEIRS)
    monkeypatch.setattr(checks, "card_theirs", C.card_theirs)
    monkeypatch.setattr(R, "THEIRS_AGAIN_S", 0.0)
    a, part = pause(tmp_path, windows)
    reads = []

    def engines(timeout_s=60.0):
        reads.append(1)
        return {} if when == "start" or len(reads) > 1 else {1: 0.0}

    monkeypatch.setattr(gpu_yield, "gpu_use_by_pid", engines)
    monkeypatch.setattr(gpu_yield, "gpu_memory", lambda timeout_s=60.0: ({"0x0_0x1": 100.0}, {}))
    assert R.Pause(a, part).run() == 2
    could_not = "its counters could not be read (the engines' time)"
    assert seen(a) is None and not (a.run / checks.LEG_OPEN).exists()
    if when == "start":
        assert (a.out / checks.ENDED).read_text().startswith(f"2 not started: the card is the user's ({could_not}")
        assert not windows.probes and "pause E waits for a later stop" in results(a)["why"]
    else:
        r = results(a)
        assert windows.probes and r["parts"]["order"]["verdict"] == "NOT STARTED"
        assert could_not in r["parts"]["order"]["why"] and (a.out / checks.CARD_DONE).is_file()
        assert not (a.out / checks.NOT_ORDINARY).exists()


@pytest.mark.parametrize("while_programs_ran", [False, True])
def test_abort_stops_the_order_test(tmp_path, windows, while_programs_ran):
    """ABORT is the runner's stop. Before the order test's marks (no OPEN of
    its own) it is an ordinary end; once its programs ran, it was killed
    with its OPEN and its LEG_OPEN standing, an end of its programs it did
    not read: recorded as not ordinary, so LAUNCH_WAIT goes in."""
    order = {"touch": ["ABORT"], "sleep": 60, "marks": while_programs_ran}
    a, part = pause(tmp_path, windows, order=order)
    assert R.Pause(a, part).run() == 2
    r = results(a)["parts"]["order"]
    assert r["verdict"] == "STOPPED" and "an ABORT file" in r["why"]
    assert not (a.out / checks.FAULT).exists() and not (a.out / checks.OPEN).exists()
    assert (a.out / checks.NOT_ORDINARY).exists() == while_programs_ran
    assert (a.run / checks.LEG_OPEN).exists() == while_programs_ran
    assert bool(checks.relaunch_check(a.out, a.run)) == while_programs_ran
    if while_programs_ran:
        assert r["run_folder_after"]["leg_open_own"] is True and r["run_folder_after"]["not_ordinary"] == []
        assert "its LEG_OPEN in the run's folder" in (a.out / checks.NOT_ORDINARY).read_text()


def test_alive_at_its_bound_is_killed_as_a_fault(tmp_path, windows):
    """Cut at its bound: a fault, its LEG_OPEN left in the run's folder for
    the legs' next start (and LAUNCH_WAIT asked for). The poll reads Windows
    only until two of its queries' time before the cut: with a cut of 1.2 s,
    never."""
    a, part = pause(tmp_path, windows, order={**ORDER_READ, "sleep": 60})
    assert R.Pause(a, dataclasses.replace(part, bound_min=0.02)).run() == 5
    fault = (a.out / checks.FAULT).read_text()
    assert "its bound of 0.02 min): killed, it may have hung; its LEG_OPEN stays" in fault
    assert (a.out / checks.NOT_ORDINARY).exists() and not (a.out / checks.OPEN).exists()
    assert results(a)["parts"]["order"]["verdict"] == "FAULT" and (a.run / checks.LEG_OPEN).is_file()
    assert 60 * 0.02 < 2 * checks.EVENTS_QUERY_S and windows.events == []
    blockers = checks.relaunch_check(a.out, a.run)
    assert any("the order test's own LEG_OPEN" in b for b in blockers)
    assert any("the order test's own" in n for n in checks.run_folder_notes(a.out, a.run))


def test_alive_at_the_pauses_bound_is_killed_as_a_fault(tmp_path, windows, monkeypatch):
    """Cut at what is left of the pause less KILL_RESERVE_MIN when that
    comes first; CARD_DONE stands within the pause's bound."""
    monkeypatch.setattr(R, "PROBE_MIN", 0.0)
    monkeypatch.setattr(R, "KILL_RESERVE_MIN", 0.5)
    a, part = pause(tmp_path, windows, order={**ORDER_READ, "sleep": 60}, pause_min=0.6)
    t0 = time.time()
    assert R.Pause(a, dataclasses.replace(part, needs_min=0.0)).run() == 5
    assert "what was left of the pause's 0.6 min): killed, it may have hung" in (a.out / checks.FAULT).read_text()
    done = time.mktime(time.strptime((a.out / checks.CARD_DONE).read_text()[:19], "%Y-%m-%d %H:%M:%S"))
    assert done - t0 < 0.6 * 60


@pytest.mark.parametrize("pause_min, probed, ran", [(32.5, False, False), (33.0, True, True)])
def test_it_starts_only_with_its_minutes_left(tmp_path, windows, pause_min, probed, ran):
    """The probe and the order test need 32.8 minutes from the probe's
    start: in 32.5 nothing runs on the card, not even the probe, and
    CARD_DONE stands at once; in 33 both run."""
    assert 32.5 < R.PROBE_MIN + R.ORDER_NEEDS_MIN < 33.0
    a, part = pause(tmp_path, windows, pause_min=pause_min)
    assert R.Pause(a, part).run() == (0 if ran else 2)
    assert bool(windows.probes) == probed and (seen(a) is not None) == ran
    r = results(a)
    if not ran:
        assert r["parts"]["order"]["verdict"] == "NOT STARTED" and "min left of the pause's" in r["parts"]["order"]["why"]
        assert windows.reads == [True]                  # once, after CARD_DONE
    assert (a.out / checks.CARD_DONE).is_file()


def test_its_minutes_are_read_again_after_the_probe(tmp_path, windows, monkeypatch):
    monkeypatch.setattr(R, "PROBE_MIN", 0.0)
    windows.probe_s = 4.0
    a, part = pause(tmp_path, windows, pause_min=0.05)
    assert R.Pause(a, dataclasses.replace(part, needs_min=0.04)).run() == 2
    assert windows.probes and seen(a) is None
    r = results(a)["parts"]["order"]
    assert r["verdict"] == "NOT STARTED" and "min left of the pause's 0.05 where it needs 0.04" in r["why"]
    assert (a.out / checks.CARD_DONE).is_file() and not (a.out / checks.NOT_ORDINARY).exists()


def test_the_users_programs_at_the_start_end_it_at_once(tmp_path, windows, monkeypatch):
    """Nothing runs, not even the probe; the start is a refusal, whose
    folder the next start may take."""
    monkeypatch.setattr(R.Pause, "theirs", lambda self: "a game at 90% of a GPU engine")
    a, part = pause(tmp_path, windows)
    assert R.Pause(a, part).run() == 2
    assert (a.out / checks.ENDED).read_text().startswith("2 not started: the card is the user's (a game at 90%")
    assert not windows.probes and seen(a) is None and not (a.out / checks.CARD_DONE).exists()
    windows.theirs = "a game at 90% of a GPU engine"
    assert R.main(["--check-relaunch", "--out", str(a.out), "--run", str(a.run)]) == 0 and not windows.probes
    assert checks.prepare_out(a.out) is None and list(a.out.glob("refused_*"))


def refuse(*args, **kw):
    return {"refused": "no STOP file"}


def hang(*args, **kw):
    raise subprocess.TimeoutExpired(["git", "status"], 20)


@pytest.mark.parametrize("preflight, why", [(refuse, "no STOP file"), (hang, "the checks before the pause failed")])
def test_a_refused_start_runs_nothing_and_leaves_out_reusable(tmp_path, windows, monkeypatch, preflight, why):
    monkeypatch.setattr(checks, "preflight", preflight)
    a, part = pause(tmp_path, windows)
    assert R.Pause(a, part).run() == 2
    assert (a.out / checks.ENDED).read_text().startswith(f"2 not started: {why}")
    assert seen(a) is None and not windows.probes and not (a.out / checks.CARD_DONE).exists()
    assert R.main(["--check-relaunch", "--out", str(a.out), "--run", str(a.run)]) == 0
    assert checks.prepare_out(a.out) is None and list(a.out.glob("refused_*"))
