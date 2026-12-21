"""The calibration reading's gates tested on stand-ins (plain Python, no torch).

Each guard case builds a stand-in run folder under c1_test/ (a temporary
folder, removed after). Its log.jsonl is made of copies of one row of the
run's log with the step, "time" and "layers_together" changed: rows of an
older teaching process (before LEG_OPEN's time) and rows of the current one.
LEG_OPEN's file time is set to the current process's start; STOP,
LAUNCH_WAIT and a pause folder are made or not. Nothing is read from or
written to the run's folder. It checks:
- the three outcomes of `Guard.state` at the window's edges (the last
  logged step 5,299, 5,300, 5,579 and 5,580), and how `blocked` and
  `wait_clear` act on each (WAIT sleeps and asks again, END raises at once);
- END read first, and only from a step read while the log was safe;
- WAIT on a STOP, no LEG_OPEN, LAUNCH_WAIT, a pause folder without ENDED,
  a process that has not yet written log.jsonl (the log then not opened at
  all), no step, the averages' probe step 5,400 and the step before it, no probe_ema.jsonl
  (departure 15's averages not yet probed), and a process with fewer
  than 100 counting steps (rows of an older process, and rows whose layers
  were not kept together, do not count);
- the summary's reading (`state(end=False)`): no END, and WAIT while the
  last logged step is 5,580 to 5,600;
- log.jsonl read from its end: a row being written, a row with no step,
  a tail with no step in it, no file;
- c1_read.lock: taken, refused while a live reading holds it, taken over
  from a process that no longer lives, refused when not whole, released;
- the probe's gate on the one-game check (c1_checks.jsonl).
Its report goes to stdout (c1_tests.cmd writes c1_guardtest.log).
With --repo <the repository> it also reads the code's identity there
(c1_code.py: git, read only), and with --runs <the runs' folder> the
guard's reading of the real run, read only.

    python c1_guardtest.py [--repo <the repository>] [--runs <the runs' folder>]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import c1_guard as G  # noqa: E402
import c1_record as REC  # noqa: E402

# A row of the run's log.jsonl (step 4,890, 2026-12-19 20:56), its update norms left out.
ROW = {"step": 4890, "chunk": 166, "group": 21, "game_sides": 4, "decisions": 874, "shadow": 0, "time_steps": 222,
       "policy_ce": 1.358295914295579, "teacher_kl": 0.751130386081392, "value_ce": 0.29924601978980414,
       "value_se": 0.3514848871866411, "teacher_value_se": 0.46037356012891956, "lr": 0.0001,
       "grad_norm": 2.701199944885538, "update_norm": 0.21852594126574187, "loss_scale": 2048.0,
       "seconds": 74.20346799999243, "layers_together": True, "others_mb": 922.640625,
       "own_mb": 3820.38671875, "apply_seconds": 0.7328081000014208, "time": "2026-12-19 20:56:10"}
# The current process's start in the stand-ins: a day ago, so every row's time and file time are in the past.
T0 = float(int(time.time()) - 86400)


def rows_text(steps: List[int], begin: float, apart=(), pad: int = 0) -> str:
    """One row per step, 90 s apart from `begin`; the steps in `apart` did
    not keep their layers together."""
    out = []
    for i, s in enumerate(steps):
        row = {**ROW, "step": s, "time": G.stamp(begin + 90.0 * (i + 1)), "layers_together": s not in apart}
        if pad:
            row["pad"] = "x" * pad
        out.append(json.dumps(row) + "\n")
    return "".join(out)


def stand_in(root: Path, steps: List[int], old: List[int] = (), leg_open: bool = True, stop: bool = False,
             pause: Optional[str] = None, tail: str = "", apart=(), launch_wait: bool = False,
             written: bool = True, pad: int = 0, averages: bool = True) -> G.Guard:
    """A stand-in run folder: `old` steps of an older process, then `steps`
    of the current one (begun at T0, LEG_OPEN's file time), then `tail` as
    written. `written` False: log.jsonl's file time is before LEG_OPEN's.
    `averages`: probe_ema.jsonl stands (departure 15's averages probed)."""
    root.mkdir(parents=True, exist_ok=True)
    if averages:
        (root / G.AVERAGES).write_text('{"step": 5200, "decay": 0.99}\n', encoding="utf-8")
    text = rows_text(list(old), T0 - 90.0 * (len(old) + 5)) + rows_text(steps, T0, apart, pad) + tail
    log_path = root / "log.jsonl"
    log_path.write_text(text, encoding="utf-8")
    if leg_open:
        (root / "LEG_OPEN").write_text(f"{G.stamp(T0)}\nleg to step 6000\n", encoding="utf-8")
        os.utime(root / "LEG_OPEN", (T0, T0))
    if not written:
        os.utime(log_path, (T0 - 10.0, T0 - 10.0))
    if stop:
        (root / "STOP").write_text("a stand-in STOP\n", encoding="utf-8")
    if launch_wait:
        (root / "LAUNCH_WAIT").write_text("a stand-in\n", encoding="utf-8")
    pause_dir = None
    if pause is not None:
        pause_dir = root / "pause"
        pause_dir.mkdir()
        if pause == "ended":
            (pause_dir / "ENDED").write_text("", encoding="utf-8")
    return G.Guard(root, pause_dir, sleep=lambda s: None, step_cache_s=0.0)


def upto(last: int, n: int = 120) -> List[int]:
    """The current process's steps: n of them, ending at `last`."""
    return list(range(last - n + 1, last + 1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", default=None, help="also print the guard's reading of the real run (read only)")
    ap.add_argument("--repo", default=None, help="the repository: its code's identity, and k1_paths.py for --runs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    (HERE / "c1_test").mkdir(exist_ok=True)
    results = []

    def case(name: str, got, want) -> None:
        ok = got == want
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: got {got!r}, want {want!r}")

    with tempfile.TemporaryDirectory(dir=HERE / "c1_test") as tmp:
        base = Path(tmp)
        n = [0]

        def fresh(**kw) -> G.Guard:
            n[0] += 1
            return stand_in(base / f"run{n[0]}", **kw)

        # The window's edges.
        case("last logged 5,299 (5,300 being taken)", fresh(steps=upto(5299)).state()[0], G.WAIT)
        case("last logged 5,300 (5,301 being taken)", fresh(steps=upto(5300)).state()[0], G.GO)
        case("last logged 5,579 (5,580 being taken)", fresh(steps=upto(5579)).state()[0], G.GO)
        case("last logged 5,580 (5,581 being taken)", fresh(steps=upto(5580)).state()[0], G.END)
        case("last logged 5,580 with a STOP", fresh(steps=upto(5580), stop=True).state()[0], G.END)
        g = fresh(steps=upto(5580))
        g.state()
        (g.run / "LEG_OPEN").unlink()
        case("5,580 read, then LEG_OPEN gone: END from the step read", g.state()[0], G.END)
        g = fresh(steps=upto(5580), leg_open=False)
        case("5,580 never read (no LEG_OPEN): WAIT, not END", (g.state()[0], g.step()), (G.WAIT, None))

        # WAIT on each other cause.
        case("5,450 without LEG_OPEN", fresh(steps=upto(5450), leg_open=False).state()[0], G.WAIT)
        case("5,450 with a STOP", fresh(steps=upto(5450), stop=True).state()[0], G.WAIT)
        case("5,450 with LAUNCH_WAIT", fresh(steps=upto(5450), launch_wait=True).state()[0], G.WAIT)
        case("5,450, pause folder without ENDED", fresh(steps=upto(5450), pause="open").state()[0], G.WAIT)
        case("5,450, pause folder with ENDED", fresh(steps=upto(5450), pause="ended").state()[0], G.GO)
        opened = []
        original = G._rows_from_end

        def counting(path, tail):
            opened.append(path)
            return original(path, tail)

        G._rows_from_end = counting
        try:
            g = fresh(steps=upto(5450), written=False)
            got = (g.state()[0], g.step(), len(opened))
        finally:
            G._rows_from_end = original
        case("5,450 not yet written by the process: WAIT, log.jsonl never opened", got, (G.WAIT, None, 0))
        root = base / "nolog"
        root.mkdir()
        (root / "LEG_OPEN").write_text("", encoding="utf-8")
        case("LEG_OPEN and no log.jsonl", G.Guard(root, None, step_cache_s=0.0).state()[0], G.WAIT)
        case("log.jsonl with no step", fresh(steps=[], tail='{"event": "leg"}\n').state()[0], G.WAIT)
        case("last logged 5,400 (the averages' probe)", fresh(steps=upto(5400)).state()[0], G.WAIT)
        # Departure 15's averages (change of 2026-12-20).
        case("5,450 without probe_ema.jsonl", fresh(steps=upto(5450), averages=False).state()[0], G.WAIT)
        case("5,580 without probe_ema.jsonl: END first", fresh(steps=upto(5580), averages=False).state()[0], G.END)
        case("the old window's first step (5,100 logged) with the averages", fresh(steps=upto(5100)).state()[0],
             G.WAIT)
        case("5,349 logged, the relaunch's process of 49 steps since a start at 5,300",
             fresh(steps=upto(5349, 49), old=list(range(5001, 5301))).state()[0], G.WAIT)
        case("5,300 logged, the relaunch's 100 steps with one of them apart",
             fresh(steps=upto(5300, 100), old=list(range(5001, 5201)), apart={5250}).state()[0], G.WAIT)
        case("5,300 logged, the relaunch's process with its first 100 steps",
             fresh(steps=upto(5300, 100), old=list(range(5001, 5201))).state()[0], G.GO)
        case("5,300 logged, the stop missed: one process since 5,001, no averages",
             fresh(steps=upto(5300, 300), averages=False).state()[0], G.WAIT)
        root = base / "run_averages"
        g = stand_in(root, steps=upto(5450), averages=False)
        sleeps_a = []

        def sleep_averages(s: float) -> None:  # the averages' first probe lands while the guard sleeps
            sleeps_a.append(s)
            (root / G.AVERAGES).write_text("{}\n", encoding="utf-8")

        g.sleep = sleep_averages
        case("wait_clear without the averages: sleeps once, goes on once they are probed", g.wait_clear("a group"),
             60.0)
        case("last logged 5,401", fresh(steps=upto(5401)).state()[0], G.GO)
        case("last logged 5,399 (the step before the averages' probe)", fresh(steps=upto(5399)).state()[0], G.WAIT)
        case("last logged 5,398", fresh(steps=upto(5398)).state()[0], G.GO)

        # The process's first 100 counting steps.
        g = fresh(steps=upto(5350, 10), old=list(range(5201, 5341)))
        case("a new process at 5,350 with 10 steps", (g.state()[0], g.counted(T0)), (G.WAIT, 10))
        case("a new process with 99 counting steps", fresh(steps=upto(5450, 99), old=list(range(5201, 5352))).state()[0],
             G.WAIT)
        case("a new process with 100 counting steps", fresh(steps=upto(5450, 100), old=list(range(5201, 5351))).state()[0],
             G.GO)
        case("100 steps, one with its layers apart", fresh(steps=upto(5450, 100), apart={5390}).state()[0], G.WAIT)
        case("101 steps, one with its layers apart", fresh(steps=upto(5450, 101), apart={5390}).state()[0], G.GO)
        case("50 old steps and 60 new ones", fresh(steps=upto(5450, 60), old=list(range(5341, 5391))).state()[0], G.WAIT)
        case("100 counting steps 150 KB from the end (the tail read again, longer)",
             fresh(steps=upto(5450, 100), pad=1500).state()[0], G.GO)
        root = base / "run_grow"
        g = stand_in(root, steps=upto(5380, 99))
        first = g.state()[0]
        with open(root / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**ROW, "step": 5381, "time": G.stamp(T0 + 90.0 * 100)}) + "\n")
        case("the 100th counting step logged: WAIT, then GO", (first, g.state()[0]), (G.WAIT, G.GO))

        # The summary's reading: no END.
        case("summary at 5,651, its process past its 100 steps", fresh(steps=upto(5651)).state(end=False)[0], G.GO)
        case("summary at 5,651, a new process of 50 steps",
             fresh(steps=upto(5651, 50), old=list(range(5500, 5601))).state(end=False)[0], G.WAIT)
        case("summary at 5,299", fresh(steps=upto(5299)).state(end=False)[0], G.WAIT)
        case("summary at 5,580 (the steps before the stop)", fresh(steps=upto(5580)).state(end=False)[0], G.WAIT)
        case("summary at 5,600", fresh(steps=upto(5599) + [5600]).state(end=False)[0], G.WAIT)
        case("summary at 5,579", fresh(steps=upto(5579)).state(end=False)[0], G.GO)

        # log.jsonl read from its end.
        case("a row being written after step 5,450", fresh(steps=upto(5450), tail='{"step": 5451, "chunk"').step(),
             5450)
        case("a last row with no step", fresh(steps=upto(5450), tail='{"event": "leg"}\n').step(), 5450)
        rows = "".join(json.dumps({"event": i, "pad": "x" * 1500}) + "\n" for i in range(60))
        case("the last step 90 KB from the end (the tail read again, longer)", fresh(steps=upto(5350), tail=rows).step(),
             5350)
        case("an empty log.jsonl", fresh(steps=[]).step(), None)

        # blocked and wait_clear on each outcome.
        case("blocked() at GO", fresh(steps=upto(5450)).blocked(), None)
        case("blocked() at WAIT gives why", isinstance(fresh(steps=upto(5200)).blocked(), str), True)
        try:
            fresh(steps=upto(5600)).blocked()
            case("blocked() at END raises WindowOver", "returned", "raised")
        except G.WindowOver:
            case("blocked() at END raises WindowOver", "raised", "raised")
        root = base / "run_wait"
        g = stand_in(root, steps=upto(5299))
        sleeps = []

        def sleep(s: float) -> None:          # the run moves on while the guard sleeps
            sleeps.append(s)
            if len(sleeps) == 2:
                with open(root / "log.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({**ROW, "step": 5300, "time": G.stamp(T0 + 90.0 * 121)}) + "\n")

        g.sleep = sleep
        waited = g.wait_clear("a stand-in group")
        case("wait_clear before the window: sleeps 60 s twice, then goes on at 5,300 logged", (waited, sleeps),
             (120.0, [60.0, 60.0]))
        root = base / "run_stop"
        g = stand_in(root, steps=upto(5450), stop=True)
        sleeps.clear()

        def sleep_stop(s: float) -> None:     # the STOP is taken away while the guard sleeps
            sleeps.append(s)
            (root / "STOP").unlink()

        g.sleep = sleep_stop
        case("wait_clear with a STOP: sleeps once, goes on once it is gone", g.wait_clear("a group"), 60.0)
        root = base / "run_end"
        g = stand_in(root, steps=upto(5579))
        sleeps.clear()
        g.sleep = sleeps.append                # must not be called: END does not wait
        with open(root / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**ROW, "step": 5580, "time": G.stamp(T0 + 90.0 * 121)}) + "\n")
        try:
            g.wait_clear("a group")
            case("wait_clear past the window raises WindowOver without sleeping", ("returned", sleeps), ("raised", []))
        except G.WindowOver as e:
            case("wait_clear past the window raises WindowOver without sleeping", ("raised", sleeps), ("raised", []))
            print(f"      why: {e}")
        clock = [0.0]
        g = stand_in(base / "run_cache", steps=upto(5450))
        g.step_cache_s, g.clock = 10.0, (lambda: clock[0])
        first = g.step()
        with open(base / "run_cache" / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**ROW, "step": 5451, "time": G.stamp(T0 + 90.0 * 121)}) + "\n")
        clock[0] = 5.0
        cached = g.step()
        clock[0] = 10.0
        case("the step read again only after 10 s", (first, cached, g.step()), (5450, 5450, 5451))

        # c1_read.lock.
        REC.LOCK = base / "c1_read.lock"
        case("the lock taken", REC.take_lock(["--game", "s0678"]), None)
        case("the lock holds this process", (REC.lock_state() or {}).get("pid"), os.getpid())
        case("the lock refused while a live reading holds it", isinstance(REC.take_lock([]), str), True)
        REC.release_lock()
        case("the lock released", REC.LOCK.exists(), False)
        REC.LOCK.write_text(json.dumps({"pid": 2147483644, "started": "a stand-in", "args": []}), encoding="utf-8")
        case("a lock of a process no longer alive: taken over", REC.take_lock([]), None)
        REC.release_lock()
        REC.LOCK.write_text("", encoding="utf-8")
        case("a lock not whole: refused", isinstance(REC.take_lock([]), str), True)
        REC.LOCK.unlink()

        # The probe's gate on the one-game check.
        REC.HERE = base

        def check_row(net: str, verdict: Optional[str], status: str = "read") -> None:
            row = {"net": net, "mode": "game", "status": status}
            if verdict:
                row["sanity"] = {"verdict": verdict}
            REC.append("game", row)

        nets = ("s1040", "s1024", "leg4000")
        case("no one-game check: refused", REC.game_checks(nets)[0] is not None, True)
        for net in nets:
            check_row(net, "PASS" if net != "leg4000" else "FAIL")
        why = REC.game_checks(nets)[0]
        case("leg4000's check FAIL: refused", "not PASS: leg4000" in (why or ""), True)
        check_row("leg4000", "PASS")
        check_row("leg4000", None, status="not read")
        case("all PASS, a later 'not read' row: open", REC.game_checks(nets)[0], None)
        check_row("s1024", "FAIL")
        case("a later FAIL of s1024: refused", "not PASS: s1024" in (REC.game_checks(nets)[0] or ""), True)

    if args.repo:
        import c1_code as CODE
        t = time.perf_counter()
        ident = CODE.identity(Path(args.repo))
        took = time.perf_counter() - t
        print(f"      the code at {args.repo}: HEAD {ident['head']}, digest {ident['digest'][:12]}, {ident['files']} "
              f"files, changes {ident['dirty']}, core {sorted(ident['core'])}, read in {took:.2f} s")
        case("the code's identity: a digest of its files, and the installed core",
             (len(str(ident["digest"])), ident["files"] > 100, "wesnoth_core.pyd" in ident["core"]), (64, True, True))
        case("the same code reads the same", CODE.same(ident, ident) if not ident["dirty"] else "changes", None)
        case("a changed digest reads as changed", isinstance(CODE.same(ident, dict(ident, digest="0")), str), True)
    case("torch was not imported", "torch" in sys.modules, False)
    print(f"{sum(results)} of {len(results)} cases pass")
    if args.runs:
        from c1_paths import k1_folder
        os.environ["K1_RUNS"] = args.runs           # k1_paths.py reads it
        try:
            k1_folder(args.repo)
            g = G.from_runs()
            print(f"the real run, read only: {g.state()}; the summary: {g.state(end=False)}; step {g.step()}")
        except SystemExit as e:
            print(f"the real run not read: {e}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
