"""Pause F's runner (training/metrics/pause_f_20261219) on the CPU: its
order, markers, environment, cut and records with note 3's speed check
replaced by a fake that does as it is told (writes its LEG_OPEN in the
run's folder and its OPEN, its takes, its result, its FAULT with the run's
LAUNCH_WAIT, logs; prints, touches a file, sleeps, exits), and the card
probe stood in for. Nothing runs on a card: Windows' readings and the
process list are stood in for. How each of the speed check's ends is read,
and the probe's before it, is in test_pause_f_ends_20261219.py, which uses
this harness (`stand_in_machine`, `stand_in_windows`, `pause`,
`environ_kept`); --check-relaunch, the process lists and the STOP check are
in test_pause_f_relaunch_20261219.py; the bound, the checks before the
pause and note 3's code in test_pause_f_bound_20261219.py."""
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
from training.metrics.pause_f_20261219 import f_checks as checks  # noqa: E402
from training.metrics.pause_f_20261219 import f_readings  # noqa: E402
from training.metrics.pause_f_20261219 import run_pause_f as R  # noqa: E402

REAL_THEIRS = R.Pause.theirs

# The speed check's stand-in, put at its own path in a fake worktree: it does what behaviour.json at the worktree's
# root says, and notes what it saw in seen.json in its --out. "marks" writes its LEG_OPEN in --run as speed_check.py
# does (check_marks.open_marks: created, its second line naming the check and its folder) and its OPEN, and removes
# both at its end (close_marks) unless "leave" (its LEG_OPEN alone with "leave_leg"); "fault" writes its FAULT and
# appends the same text to the run's LAUNCH_WAIT (fault_marks), before its sleep with "fault_early"; "drop_open"
# removes its OPEN right after its marks; "takes" appends rows to takes.jsonl (a string as it stands); "result"
# writes result.json; "run_files" writes in --run.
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
leg = (f"2026-12-19 11:00:00\\nthe copies-in-queue speed check (training/metrics/no_drain_20261219/speed_check.py, "
       f"out {out})\\n")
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
    (out / "OPEN").write_text("2026-12-19 11:00:00 the takes run on the card\\n")
    if do.get("drop_open"):        # killed later with its OPEN gone and its LEG_OPEN standing (close_marks' order)
        (out / "OPEN").unlink()
for name, body in do.get("logs", {}).items():
    (out / name).write_text(body)
for name, body in do.get("run_files", {}).items():
    (run / name).write_text(body)
with open(out / "takes.jsonl", "a") as f:
    for r in do.get("takes", []):
        f.write((r if isinstance(r, str) else json.dumps(r)) + "\\n")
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
if "result" in do:
    (out / "result.json").write_text(json.dumps(do["result"]))
print(do.get("print", ""), flush=True)
sys.exit(do.get("rc", 0))
"""
WAYS = {"old": {"AMD_SERIALIZE_COPY": "3"}, "new": {"PAL_DISABLE_SDMA": "1"}}


def take(n: int, way: str, seconds: float = None, **extra) -> dict:
    """A row of takes.jsonl as speed_check.py's take writes it (its `worker`, lines 239 to 248 at c1744274), with its
    comparison with the first take of each way before it."""
    seconds = seconds if seconds is not None else (70.0 if way == "old" else 62.0) + 0.01 * n
    r = {"take": n, "way": way, "settings": dict(WAYS[way]), "reads_wait": "drained", "hip": "6.2.41512-db3292736",
         "device": "cuda", "state_step": 4520, "chunk": 151, "group": 7, "game_sides": 4, "decisions": 640,
         "time_steps": 170, "parameters": 412, "loss": 1.25, "loss_hex": "3ff4000000000000", "sums": [1.0],
         "sums_hex": ["3ff0000000000000"], "scale": 1024.0, "finite": True, "replay_seconds": 2.5, "warm_up_s": 66.0,
         "gradient_s": seconds - 2.0, "reads_s": 1.2, "writes_s": 0.8, "seconds": seconds, "gradient_t0": 1.0,
         "gradient_t1": 2.0, "others_mb": 3100.0, "time": "2026-12-19 11:02:00"}
    for other in ("old", "new"):
        if other in [w for w in f_readings.ORDER[:n - 1]]:
            r[f"against_the_first_{other}"] = {"parameters": [], "bits_differ": []}
    return {**r, **extra}


TAKES = [take(n, w) for n, w in enumerate(f_readings.ORDER, start=1)]


def decision(word: str = "ADOPT", **extra) -> dict:
    """speed_rule.decide's result (its `exact`, `acts` and `speed` laid together) for the six takes."""
    d = {"decision": word, "exact": "yes", "differ_where_the_old_way_repeats": [], "past_the_old_ways_spread": [],
         "not_repeated_by_the_old_way": {"encoder.end_turn_token": 8.0}, "new_against_the_first_old": {},
         "differ_in_any_take": [], "loss_and_sums_the_same": True, "acts": "yes",
         "copy_engine_busy_pct": {"old": [12.0, 11.5, 12.5], "new": [0.0, 0.0, 0.0]},
         "shared_rise_mb": {"old": [0.0, 0.0, 0.0], "new": [0.0, 0.0, 0.0]}, "old_take_spilled": False,
         "speed": "faster", "seconds": {"old": [70.01, 70.04, 70.05], "new": [62.02, 62.03, 62.06]},
         "seconds_old": 70.03, "seconds_new": 62.04, "seconds_within_a_way": 0.04, "time_saved": 0.1141,
         "min_gain": 0.02, "parts": {"old_gradient_s": 68.0, "new_gradient_s": 60.0}}
    return {**d, **extra}


def decided(word: str = "ADOPT", **extra) -> dict:
    """speed_check.py's end with a decision: its marks opened and closed, its six takes, takes.log and runner.log,
    result.json, its lines and the decision printed, exit 0."""
    d = decision(word, **extra)
    return {"marks": True, "takes": TAKES, "result": {"decision": d, "takes": TAKES}, "rc": 0,
            "logs": {"takes.log": "\n".join(json.dumps(t)[:1200] for t in TAKES) + "\n",
                     "runner.log": "2026-12-19 11:00:01 take 1 (old): training/metrics/... (cut at 15 min)\n"},
            "print": f"exact: {d['exact']}\nacts: {d['acts']}\nspeed: {d['speed']}\n{word}"}


SPEED_READ = decided("ADOPT")
RESET = "RESET_SEEN"           # a fake that touches this in --out stands for a display reset logged while it ran
EVENT = "EVENT_SEEN"           # one that only the runner's poll reads (card_events_now), not the reading after
STOP_TEXT = "pause F, 2026-12-19: the registered pause\n"


@pytest.fixture(autouse=True)
def environ_kept():
    """The runner takes the GPU runtimes' variables out of its process's
    environment (f_checks.clean_environ): the test's process gets its own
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
    card_history, which pause F's checks call, reads them in pause C's
    module. The poll's reading while the speed check runs (card_events_now)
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
    and notes in `w.probes` whether OPEN stood while it ran and the
    environment pause C's card_probe.py would be started with; it takes
    `w.probe_s` seconds, and calls `w.probe_then` (when set) as it ends:
    what changed on the machine while it ran."""
    machine.probe_ok, machine.probes, machine.probe_end, machine.probe_s = True, [], {}, 0.0
    machine.probe_then = None

    def probe(python, log, device="cuda", timeout_s=checks.PROBE_TIMEOUT_S, script=checks.PROBE):
        machine.probes.append({"log": log.name, "open": (log.parent / checks.OPEN).exists(), "t": time.time(),
                               "env": C.probe_env()})
        time.sleep(machine.probe_s)
        if machine.probe_then is not None:
            machine.probe_then()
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


def pause(tmp_path: Path, w, speed=SPEED_READ, **args):
    """The run's folder with the pause's STOP, a fake worktree whose speed
    check does as `speed` says, and the runner's arguments."""
    run = tmp_path / "run"
    run.mkdir(parents=True)
    (run / "STOP").write_text(STOP_TEXT, encoding="utf-8")
    games, order = tmp_path / "simple_loop", tmp_path / "pause_e" / "order"
    part = R.registered_part(tmp_path / "wt_note3", games, order)
    script = part.worktree / part.script
    script.parent.mkdir(parents=True)
    script.write_text(FAKE, encoding="utf-8")
    (part.worktree / "behaviour.json").write_text(json.dumps(speed), encoding="utf-8")
    w.out = tmp_path / "out"
    w.out.mkdir()
    a = SimpleNamespace(out=w.out, run=run, python=Path(sys.executable), pause_min=R.PAUSE_MIN, games_run=games,
                        order_test=order)
    for k, v in args.items():
        setattr(a, k, v)
    return a, part


def seen(a):
    path = a.out / f_readings.SPEED / "seen.json"
    return json.loads(path.read_text()) if path.is_file() else None


def results(a):
    return json.loads((a.out / "results.json").read_text(encoding="utf-8"))


# The GPU runtimes' variables the session that launches the pause may hold (speed_check.py's takes refuse any of
# note 3's RUNTIME_MODE_SETTINGS but their way's: `settings_refusal`), and others the runtimes read.
RUNTIME = {"AMD_SERIALIZE_KERNEL": "3", "AMD_SERIALIZE_COPY": "3", "PAL_DISABLE_SDMA": "1", "GPU_CP_DMA_COPY_SIZE": "1",
           "AMD_LOG_LEVEL": "4", "AMD_LOG_MASK": "1", "AMD_LOG_LEVEL_FILE": "x.log", "AMD_DIRECT_DISPATCH": "0",
           "HSA_ENABLE_SDMA": "0", "ROC_ACTIVE_WAIT_TIMEOUT": "0", "HIP_LAUNCH_BLOCKING": "1",
           "CUDA_LAUNCH_BLOCKING": "1", "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True"}


def test_the_probe_then_the_speed_check_under_its_own_settings(tmp_path, windows, monkeypatch):
    """The probe once, every launch waited for and no other runtime
    variable, then the speed check from note 3's worktree with no wait of
    the runner's and none of the GPU runtimes' variables the runner
    inherits (the card's pick and the SDK's location aside), OPEN standing
    around each; CARD_DONE as soon as its processes are gone, then Windows
    read once; its decision and its takes in the records and the summary."""
    for k, v in {**RUNTIME, "HIP_VISIBLE_DEVICES": "1", "HIP_PATH": "C:/hip"}.items():
        monkeypatch.setenv(k, v)
    a, part = pause(tmp_path, windows)
    # Begun 30 s before: the speed check starts with about 35.5 minutes left.
    assert R.Pause(a, part, begun=(time.monotonic() - 30.0, time.time() - 30.0)).run() == 0
    r, speed = results(a), seen(a)
    p = r["parts"]["speed"]
    assert p["verdict"] == "ADOPT" and p["speed_decision"] == "ADOPT" and p["rc"] == 0
    assert (p["exact"], p["acts"], p["speed"]) == ("yes", "yes", "faster")
    assert [x["log"] for x in windows.probes] == [checks.BASELINE_PROBE_LOG]
    assert windows.probes[0]["open"] and speed["open"] and windows.probes[0]["t"] < speed["t"]
    held = {k for k in windows.probes[0]["env"] if k.upper().startswith(checks.RUNTIME_PREFIXES)}
    assert held == {"AMD_SERIALIZE_KERNEL", "HIP_VISIBLE_DEVICES"} | {k for k in held if k.upper().startswith("HIP_PATH")}
    assert (windows.probes[0]["env"]["AMD_SERIALIZE_KERNEL"], windows.probes[0]["env"]["HIP_VISIBLE_DEVICES"]) == \
        ("3", "1")
    assert speed["env"] == {"HIP_VISIBLE_DEVICES": "1", "HIP_PATH": "C:/hip", "PYTHONDONTWRITEBYTECODE": "1"}
    left = [n for n in speed["names"] if n.upper().startswith(checks.RUNTIME_PREFIXES)
            and n.upper() not in checks.KEEP and not n.upper().startswith(checks.KEEP_PREFIXES)]
    assert left == [], left
    assert set(RUNTIME) <= set(r["environment_removed"]) and "HIP_VISIBLE_DEVICES" not in r["environment_removed"]
    assert Path(speed["cwd"]).resolve() == part.worktree.resolve()
    assert speed["argv"] == ["--run", str(a.run), "--out", str(a.out / "speed"), "--stop-prefix", "pause F",
                             "--games-run", str(a.games_run), "--rounds", "609", "1027", "--order-test",
                             str(a.order_test)]
    # Started with about 35.5 minutes left: cut at what is left less the reserve, under its bound (the pause's whole
    # length less the reserve), which comes first only for a part bound tighter (test_alive_at_its_bound_...).
    assert 33.4 < p["cut_min"] <= 33.5 < R.SPEED_BOUND_MIN == 34.0
    assert p["run_folder_before"] == {"stop": STOP_TEXT.strip(), "launch_wait": None, "leg_open": None}
    assert p["run_folder_after"]["not_ordinary"] == [] and p["run_folder_after"]["leg_open"] is None
    for name in (checks.OPEN, checks.NOT_ORDINARY, checks.FAULT):
        assert not (a.out / name).exists(), name
    assert not (a.run / checks.LEG_OPEN).exists() and not (a.run / checks.LAUNCH_WAIT).exists()
    assert windows.reads == [False, True], windows.reads     # before the speed check, then once after CARD_DONE
    assert "no process of its parts lives" in (a.out / checks.CARD_DONE).read_text()
    log = (a.out / "runner.log").read_text()
    clock_line = next(x for x in log.splitlines() if "pause F started at" in x)
    assert f"CARD_DONE must stand by {r['card_done_by']}" in clock_line and f"ENDED by {r['ended_by']}" in clock_line
    started, done_by, ended_by = (time.mktime(time.strptime(r[k], "%Y-%m-%d %H:%M:%S"))
                                  for k in ("started", "card_done_by", "ended_by"))
    assert done_by - started == 60 * 36 and ended_by - done_by == 120
    assert "unserialized" in next(x for x in log.splitlines() if "speed: training/metrics" in x)
    assert (a.out / checks.ENDED).read_text().startswith("0 read")
    assert len(p["takes"]) == 6 and p["takes_in_order"] and p["takes_unread"] is None
    assert all(t["under_its_ways_settings"] for t in p["takes"]) and p["takes"][5]["bits_differ_from_the_first_old"] == 0
    summary = (a.out / "summary.txt").read_text()
    assert "speed (exp/no-drain-mode at c1744274, rc=0" in summary and ": ADOPT: exact: yes; acts: yes" in summary
    assert "speed: exact yes (loss and sums the same in all six takes: True" in summary
    assert "speed: speed faster: seconds a take old [70.01, 70.04, 70.05]" in summary and "+11.41% saved" in summary
    assert "the group: chunk 151, group 7, 170 time steps" in summary
    assert "the takes recorded (6 of 6)" in summary and "in the registered order: yes" in summary
    assert "Each under its way's settings alone: yes" in summary
    assert "the mode's departure" in summary and "Nothing of this pause asks for LAUNCH_WAIT" in summary
    assert checks.relaunch_check(a.out, a.run) == [] and checks.run_folder_notes(a.out, a.run) == []


def test_counts_not_read_while_it_runs_are_recorded_not_faults(tmp_path, windows, monkeypatch):
    """A count the poll's reading of Windows could not read is passed over,
    the reading after CARD_DONE covering the pause: it is counted in the
    part's record, with why (at most UNREAD_KEPT of them)."""
    monkeypatch.setattr(R, "EVENTS_EVERY_S", 0.0)
    windows.unread = [f"display reset(s): TimeoutError: no answer within 5 s ({k})" for k in range(7)]
    a, part = pause(tmp_path, windows, speed={**SPEED_READ, "sleep": 1.5})       # lives through a few polls
    assert R.Pause(a, part).run() == 0
    r = results(a)["parts"]["speed"]
    assert r["verdict"] == "ADOPT" and r["windows_reads"] >= 1
    assert r["windows_unread"] == 7 * r["windows_reads"]
    assert len(r["windows_unread_why"]) == min(R.UNREAD_KEPT, 7 * r["windows_reads"])
    ended_line = next(x for x in (a.out / "runner.log").read_text().splitlines() if "speed: ended rc=0" in x)
    assert f"{r['windows_unread']} count(s) not read" in ended_line


def test_the_speed_check_is_registered_from_note3_at_c1744274():
    """The command the run session's task names: speed_check.py from note
    3's worktree, the run's folder, the STOP prefix "pause F", the simple
    loop's rounds 609 to 1027, pause E's order test, and a new folder."""
    a = R.parser().parse_args([])
    home = R.HOME / "wesnoth_runs"
    assert a.note3_worktree == R.HOME / "wt" / "note3" and a.out == home / "pause_f_20261219"
    assert a.python == R.HOME / "venvs" / "wesnoth_rocm" / "Scripts" / "python.exe"
    assert a.run == home / "large_network" / "teaching" and a.games_run == home / "simple_loop"
    assert a.order_test == home / "pause_e_20261219" / "order"
    part = R.registered_part(a.note3_worktree, a.games_run, a.order_test)
    assert (part.branch, part.commit, part.name) == ("exp/no-drain-mode", "c1744274", "speed")
    assert part.script == "training/metrics/no_drain_20261219/speed_check.py" == f_readings.TOOL
    assert part.argv(R.RUN, a.out) == [part.script, "--run", str(R.RUN), "--out", str(a.out / "speed"),
                                       "--stop-prefix", "pause F", "--games-run", str(home / "simple_loop"),
                                       "--rounds", "609", "1027", "--order-test", str(home / "pause_e_20261219" /
                                                                                       "order")]
    for flag in ("--python", "--keep-gradients", "--chunk", "--group", "--device", "--part"):
        assert flag not in part.argv(R.RUN, a.out), flag
    assert (part.bound_min, part.needs_min) == (R.SPEED_BOUND_MIN, R.SPEED_NEEDS_MIN)


def test_a_display_reset_while_it_ran_is_a_fault(tmp_path, windows):
    a, part = pause(tmp_path, windows, speed={**SPEED_READ, "touch": [RESET]})
    assert R.Pause(a, part).run() == 5
    assert results(a)["parts"]["speed"]["verdict"] == "FAULT"
    assert "Windows since the pause began: 1 display reset(s)" in (a.out / checks.FAULT).read_text()
    assert (a.out / checks.NOT_ORDINARY).is_file() and (a.out / checks.CARD_DONE).is_file()
    assert any("LAUNCH_WAIT" in b for b in checks.relaunch_check(a.out, a.run))


def test_a_hip_error_seen_while_it_runs_ends_it_at_once(tmp_path, windows):
    """A HIP error's text in what a take's log gained ends the speed check
    at once, as a fault, where it would go on to its next take; a take's
    row, which names the HIP version, is no error."""
    logs = {"takes.log": "RuntimeError: HIP error: an illegal memory access was encountered\n"}
    a, part = pause(tmp_path, windows, speed={**SPEED_READ, "logs": logs, "sleep": 60})
    t0 = time.monotonic()
    assert R.Pause(a, part).run() == 5
    assert time.monotonic() - t0 < 20
    assert "takes.log names a HIP error" in (a.out / checks.FAULT).read_text()
    assert "names a HIP error" in results(a)["parts"]["speed"]["hip_seen"]
    assert (a.run / checks.LEG_OPEN).is_file()      # killed with its takes running: its own, left
    assert '"hip": "6.2.41512' in SPEED_READ["logs"]["takes.log"]
    a2, part2 = pause(tmp_path / "rows", windows)
    assert R.Pause(a2, part2).run() == 0


def test_a_display_reset_read_while_it_runs_ends_it_at_once(tmp_path, windows, monkeypatch):
    """Windows' resets and starts of the driver, read in the runner's
    process while the speed check runs, end it at once as a fault; also
    when the reading after CARD_DONE does not see it."""
    monkeypatch.setattr(R, "EVENTS_EVERY_S", 0.2)
    a, part = pause(tmp_path, windows, speed={**SPEED_READ, "touch": [EVENT], "sleep": 60})
    t0 = time.monotonic()
    assert R.Pause(a, part).run() == 5
    assert time.monotonic() - t0 < 20 and windows.events
    assert "(read while it ran)" in (a.out / checks.FAULT).read_text()
    assert "display reset(s)" in results(a)["parts"]["speed"]["reset_seen"]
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
    """A process of the speed check that does not end when its tree is
    killed (stood in for: only the root is killed) is a fault, and
    CARD_DONE is not written."""
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(local_machine, "kill_tree", lambda p, grace_s=10.0: (p.kill(), p.wait()))
    a, part = pause(tmp_path, windows, speed={"rc": 0})
    (part.worktree / part.script).write_text(f"import sys\nsys.argv[1:] = [{str(a.out)!r}]\n" + CHILD,
                                             encoding="utf-8")
    try:
        assert R.Pause(a, dataclasses.replace(part, bound_min=0.05)).run() == 5
        r = results(a)
        left = [int(x.split(":")[0].split()[1]) for x in r["parts"]["speed"]["alive_after_its_end"]]
        assert left and all(psutil.pid_exists(pid) for pid in left)
        assert "still alive after its end" in (a.out / checks.FAULT).read_text()
        assert not (a.out / checks.CARD_DONE).exists() and r["parts"]["speed"]["verdict"] == "FAULT"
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


@pytest.mark.parametrize("when", ["start", "before the speed check"])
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
        assert not windows.probes and "pause F waits for a later stop" in results(a)["why"]
    else:
        r = results(a)
        assert windows.probes and r["parts"]["speed"]["verdict"] == "NOT STARTED"
        assert could_not in r["parts"]["speed"]["why"] and (a.out / checks.CARD_DONE).is_file()
        assert not (a.out / checks.NOT_ORDINARY).exists()


@pytest.mark.parametrize("while_takes_ran", [False, True])
def test_abort_stops_the_speed_check(tmp_path, windows, while_takes_ran):
    """ABORT is the runner's stop. Before the speed check's marks (no OPEN
    of its own) it is an ordinary end; once its takes ran, it was killed
    with its OPEN and its LEG_OPEN standing, an end of its takes it did not
    read: recorded as not ordinary, so LAUNCH_WAIT goes in."""
    speed = {"touch": ["ABORT"], "sleep": 60, "marks": while_takes_ran}
    a, part = pause(tmp_path, windows, speed=speed)
    assert R.Pause(a, part).run() == 2
    r = results(a)["parts"]["speed"]
    assert r["verdict"] == "STOPPED" and "an ABORT file" in r["why"]
    assert not (a.out / checks.FAULT).exists() and not (a.out / checks.OPEN).exists()
    assert (a.out / checks.NOT_ORDINARY).exists() == while_takes_ran
    assert (a.run / checks.LEG_OPEN).exists() == while_takes_ran
    assert bool(checks.relaunch_check(a.out, a.run)) == while_takes_ran
    summary = (a.out / "summary.txt").read_text()
    assert ("LAUNCH_WAIT before the teaching goes on" in summary) == while_takes_ran
    assert ("Nothing of this pause asks for LAUNCH_WAIT" in summary) != while_takes_ran
    if while_takes_ran:
        assert r["run_folder_after"]["leg_open_own"] is True and r["run_folder_after"]["not_ordinary"] == []
        assert "its LEG_OPEN in the run's folder" in (a.out / checks.NOT_ORDINARY).read_text()
        assert f"the speed check's own LEG_OPEN in {a.run}" in summary


def test_abort_with_only_its_leg_open_left_is_not_ordinary(tmp_path, windows):
    """Killed by ABORT with its OPEN gone and its own LEG_OPEN standing (a
    kill between check_marks.open_marks' two writes, or close_marks' two
    removals): an end of its takes it did not read, recorded as not
    ordinary, as --check-relaunch reads it."""
    speed = {"touch": ["ABORT"], "sleep": 60, "marks": True, "drop_open": True}
    a, part = pause(tmp_path, windows, speed=speed)
    assert R.Pause(a, part).run() == 2
    r = results(a)["parts"]["speed"]
    assert r["verdict"] == "STOPPED" and r["run_folder_after"]["leg_open_own"] is True
    marks = (a.out / checks.NOT_ORDINARY).read_text()
    assert "its OPEN is gone and its LEG_OPEN in the run's folder" in marks
    assert (a.run / checks.LEG_OPEN).is_file() and not (a.out / "speed" / checks.OPEN).exists()
    assert any("the speed check's own LEG_OPEN" in b for b in checks.relaunch_check(a.out, a.run))
    summary = (a.out / "summary.txt").read_text()
    assert f"LAUNCH_WAIT before the teaching goes on: NOT_ORDINARY in {a.out}; the speed check's own LEG_OPEN" in summary


def test_alive_at_its_bound_is_killed_as_a_fault(tmp_path, windows):
    """Cut at its bound: a fault, its LEG_OPEN left in the run's folder for
    the legs' next start (and LAUNCH_WAIT asked for). The poll reads Windows
    only until two of its queries' time before the cut: with a cut of 1.2 s,
    never."""
    a, part = pause(tmp_path, windows, speed={**SPEED_READ, "sleep": 60})
    assert R.Pause(a, dataclasses.replace(part, bound_min=0.02)).run() == 5
    fault = (a.out / checks.FAULT).read_text()
    assert "its bound of 0.02 min): killed, it may have hung; its LEG_OPEN stays" in fault
    assert (a.out / checks.NOT_ORDINARY).exists() and not (a.out / checks.OPEN).exists()
    assert results(a)["parts"]["speed"]["verdict"] == "FAULT" and (a.run / checks.LEG_OPEN).is_file()
    assert 60 * 0.02 < 2 * checks.EVENTS_QUERY_S and windows.events == []
    blockers = checks.relaunch_check(a.out, a.run)
    assert any("the speed check's own LEG_OPEN" in b for b in blockers)
    assert any("the speed check's own" in n for n in checks.run_folder_notes(a.out, a.run))


def test_alive_at_the_pauses_bound_is_killed_as_a_fault(tmp_path, windows, monkeypatch):
    """Cut at what is left of the pause less KILL_RESERVE_MIN when that
    comes first; CARD_DONE stands within the pause's bound."""
    monkeypatch.setattr(R, "PROBE_MIN", 0.0)
    monkeypatch.setattr(R, "KILL_RESERVE_MIN", 0.5)
    a, part = pause(tmp_path, windows, speed={**SPEED_READ, "sleep": 60}, pause_min=0.6)
    t0 = time.time()
    assert R.Pause(a, dataclasses.replace(part, needs_min=0.0)).run() == 5
    assert "what was left of the pause's 0.6 min): killed, it may have hung" in (a.out / checks.FAULT).read_text()
    done = time.mktime(time.strptime((a.out / checks.CARD_DONE).read_text()[:19], "%Y-%m-%d %H:%M:%S"))
    assert done - t0 < 0.6 * 60


@pytest.mark.parametrize("pause_min, probed, ran", [(33.0, False, False), (33.5, True, True)])
def test_it_starts_only_with_its_minutes_left(tmp_path, windows, pause_min, probed, ran):
    """The probe and the speed check need 33.3 minutes from the probe's
    start: in 33 nothing runs on the card, not even the probe, and
    CARD_DONE stands at once; in 33.5 both run, the speed check cut at what
    is left less the reserve, 31.5 minutes, before its bound of 34."""
    assert 33.0 < R.PROBE_MIN + R.SPEED_NEEDS_MIN < 33.5
    a, part = pause(tmp_path, windows, pause_min=pause_min)
    assert R.Pause(a, part).run() == (0 if ran else 2)
    assert bool(windows.probes) == probed and (seen(a) is not None) == ran
    r = results(a)
    if not ran:
        assert r["parts"]["speed"]["verdict"] == "NOT STARTED" and "min left of the pause's" in r["parts"]["speed"]["why"]
        assert windows.reads == [True]                  # once, after CARD_DONE
    else:
        assert 31.4 < r["parts"]["speed"]["cut_min"] <= 31.5 < R.SPEED_BOUND_MIN
    assert (a.out / checks.CARD_DONE).is_file()


def test_its_minutes_are_read_again_after_the_probe(tmp_path, windows, monkeypatch):
    monkeypatch.setattr(R, "PROBE_MIN", 0.0)
    windows.probe_s = 4.0
    a, part = pause(tmp_path, windows, pause_min=0.05)
    assert R.Pause(a, dataclasses.replace(part, needs_min=0.04)).run() == 2
    assert windows.probes and seen(a) is None
    r = results(a)["parts"]["speed"]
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


def test_the_preflight_is_given_the_simple_loop_and_the_order_test(tmp_path, windows, monkeypatch):
    """The runner hands the checks before the pause the simple loop's folder
    and pause E's order test's, beside note 3's worktree at c1744274."""
    got = []
    monkeypatch.setattr(checks, "preflight", lambda *args: got.append(args) or {"refused": "seen"})
    a, part = pause(tmp_path, windows)
    assert R.Pause(a, part).run() == 2
    assert got == [(a.run, a.python, a.games_run, a.order_test, [("speed", part.worktree, "c1744274")])]
