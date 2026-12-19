"""run_order_tests.py: the extended order test, the copies-in-queue mode's
first registered reading on the card (README.md, "The order test,
extended"). Torch-free: the programs it runs load torch, each in a fresh
process.

For each setting of LABELS in turn (k3, k0c3, k0nosdma, k0, in that order
whatever order --labels gives), it runs
training/metrics/wait_cause_20261216/order_test.py (the copies from the
host) and then order_test_more.py (fills, card-to-card copies, clones,
torch's reduction, reads to the host, the copies' speed), each with the
setting's runtime variables and no other of SETTINGS. Copies, products,
additions, sums and comparisons only: no kernel reads through an index.

    set HIP_VISIBLE_DEVICES=1
    <the ROCm venv>\\python training\\metrics\\no_drain_20261219\\run_order_tests.py --run <the teaching's folder> --stop-prefix "pause E" --out <a new folder>

With --log-reduce, one more process runs order_test_more.py's reduction
alone under k0nosdma with the runtime's API log (AMD_LOG_LEVEL=3,
AMD_LOG_MASK=1), right after k0nosdma's two programs, and counts its
hipMemsetAsync calls by size: whether the sums made the fills the pass
makes (informative, not a pass rule). k0's two programs are the last
processes (`parts`): nothing follows them on the card (the run session's
rulings of 2026-12-19, 03:10, (a)).

It refuses to start (exit 2) unless this checkout does not lie under
--pinned-root, --out lies neither there nor in the run's folder and is
new or empty, the run is stopped under the pause's own STOP file (it
stands, its text begins with --stop-prefix, and no tool of the run, nor
another card check, is alive: check_marks.py, RUN_TOOLS), no LEG_OPEN
stands in the run's folder, the card is visible, the display driver can be
read from Windows' registry (the speed check starts only on the driver
this test ran on) and the machine's user's programs do not hold it
(scripts/gpu_yield.py, whose reading takes a counter it cannot read for a
free card: read once before the first program, and every 30 s while a
program runs). LAUNCH_WAIT may stand:
after a start of the display driver this test is what is run before it is
removed. It stops (exit 2) if the user's programs take the card, a program
could not run (order_test_more.py's 3), or before a program the STOP file
is no longer the pause's or LEG_OPEN not its own (check_marks.marks_hold).
It holds the machine awake.

While the programs run, OPEN stands in the out folder and LEG_OPEN in the
run's (check_marks.py: created only under the pause's STOP and where none
stands, removed only when it holds the text this test wrote); an ordinary
end removes both. A fault replaces OPEN with FAULT, writes its text in the
run's LAUNCH_WAIT, and no later program is run (exit 5): a program that
failed or was cut (CUT_MIN), a health check that failed, a display reset
or a reset count that could not be read, a start of the display driver,
each read after a program whatever ended it, a stop for the user's
programs included; and a program stopped past half its cut
(check_marks.SUSPECT_SHARE). A test killed, or a machine that went down,
leaves LEG_OPEN, which the legs' next start turns into LAUNCH_WAIT. Nothing
here removes LAUNCH_WAIT or the STOP file.

At the end it writes order_verdict.py's verdict in verdict.json, with the
test's start and end (`began`, `ended`, epoch seconds) and the display
driver read before the first program and after the last
(`display_drivers_began`, `display_drivers`: check_marks.display_drivers),
which the speed check reads, and prints it (exit 0 when it reads PASS, 1
otherwise).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WAIT_CAUSE = REPO / "training" / "metrics" / "wait_cause_20261216"
PAUSE_A = REPO / "training" / "metrics" / "pause_a_20261218"
for _p in (REPO, WAIT_CAUSE, PAUSE_A, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import order_verdict  # noqa: E402
from amd_api_log import ENTRY, LINE, _args  # noqa: E402
from check_marks import (SETTLE_S, NotStarted, close_marks, display_drivers, fault_marks,  # noqa: E402
                         marks_hold, marks_refusal, open_marks, safe_stdout, suspect_stop, tools_alive)
from scripts.gpu_yield import GpuYield, tree_pids  # noqa: E402
from scripts.local_machine import (display_driver_starts_since, display_resets_since, keep_awake,  # noqa: E402
                                   kill_tree, require_visible_gpu)
from two_steps_both_ways import OTHERS_MB  # noqa: E402

LABELS = order_verdict.LABELS
# Every variable the runtime reads that a setting sets or that changes what the programs read: none is inherited.
SETTINGS = ("AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY", "PAL_DISABLE_SDMA", "ROC_ACTIVE_WAIT_TIMEOUT",
            "HIP_LAUNCH_BLOCKING", "AMD_DIRECT_DISPATCH", "AMD_LOG_LEVEL", "AMD_LOG_MASK", "AMD_LOG_LEVEL_FILE")
PROGRAMS = {"order_test": WAIT_CAUSE / "order_test.py", "more": HERE / "order_test_more.py"}
API_LOG = {"AMD_LOG_LEVEL": "3", "AMD_LOG_MASK": "1"}
LOGGED = ("k0nosdma", "reduce_log")  # the reduction under the API log: k0nosdma's setting, after its two programs
CUT_MIN = 6.0                     # a program at most: order_test.py took under 3 minutes a setting on 2026-12-16
EXIT_NOT_RUN = 3                  # order_test_more.py: the fill's call not bound, or not the null stream
PINNED_ROOT = Path.home() / "wesnoth_runs" / "worktrees"


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def label_env(label: str, base: Optional[Dict[str, str]] = None, extra: Optional[Dict[str, str]] = None) -> Dict:
    """`base` (this process's environment) without any of SETTINGS, with
    the label's and `extra`."""
    env = {k: v for k, v in (os.environ if base is None else base).items() if k not in SETTINGS}
    env.update(LABELS[label])
    env.update(extra or {})
    return env


def parts(labels: Sequence[str], log_reduce: bool) -> List[Tuple[str, str]]:
    """The processes, (label, program), in their order: the settings in
    LABELS' order (k3, k0c3, k0nosdma, k0) whatever order `labels` gives,
    each setting's two programs, and with `log_reduce` the reduction under
    the API log at k0nosdma's place, after its programs. k0's programs,
    when run, are the last: nothing follows them on the card (the run
    session's rulings of 2026-12-19, 03:10, (a))."""
    out: List[Tuple[str, str]] = []
    for label in LABELS:
        if label in labels:
            out += [(label, program) for program in PROGRAMS]
        if label == LOGGED[0] and log_reduce:
            out.append(LOGGED)
    return out


def memsets_by_size(folder: Path, stem: str) -> Dict[str, int]:
    """hipMemsetAsync calls in the API logs `stem`* in `folder` (the runtime
    adds its process id to the name), by their bytes: the third argument
    of a call's line, `hipMemsetAsync ( <pointer>, <value>, <bytes>,
    <stream> )` (read as pause A's amd_api_log.py reads it, the whole line
    where it has no thread's prefix)."""
    sizes: Counter = Counter()
    for path in sorted(folder.glob(stem + "*")):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = LINE.search(line)
                e = ENTRY.search(m.group(3) if m else line)
                if e is None or e.group(1) != "hipMemsetAsync":
                    continue
                args = _args(e.group(2))
                if len(args) > 2:
                    sizes[args[2]] += 1
    return {k: n for k, n in sorted(sizes.items())}


def refusal(a: argparse.Namespace) -> Optional[str]:
    """Why the test must not start, or None (module docstring)."""
    if _inside(REPO, a.pinned_root):
        return f"this checkout ({REPO}) lies under {a.pinned_root}: run it from a checkout of the branch"
    if _inside(a.out, a.run) or _inside(a.out, a.pinned_root):
        return f"{a.out} lies in the run's folder or under {a.pinned_root}: a folder of its own"
    why = marks_refusal(a.run, a.stop_prefix)
    if why:
        return why
    alive = tools_alive()
    if alive:
        return f"the run is not stopped, or a check is on the card: {alive[0]}"
    if a.out.exists() and any(a.out.iterdir()):
        return f"{a.out} is not empty"
    return None


def run_one(out: Path, name: str, cmd: List[str], env: Dict[str, str], poll: Callable[[], Optional[str]],
            poll_s: float = 30.0) -> Dict:
    """One program to its end, its cut or the user's programs: {exit (None
    when cut or stopped), seconds, stopped}, its output in out/<name>.log."""
    t0 = time.monotonic()
    with open(out / f"{name}.log", "a", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env)
        try:
            while True:
                left = CUT_MIN * 60 - (time.monotonic() - t0)
                if left <= 0:
                    kill_tree(p)
                    return {"exit": None, "seconds": time.monotonic() - t0, "stopped": None, "cut": True}
                try:
                    rc = p.wait(timeout=min(left, poll_s))
                    return {"exit": rc, "seconds": time.monotonic() - t0, "stopped": None, "cut": False}
                except subprocess.TimeoutExpired:
                    why = poll()
                    if why and p.poll() is None:
                        kill_tree(p)
                        return {"exit": None, "seconds": time.monotonic() - t0, "stopped": why, "cut": False}
        finally:
            if p.poll() is None:
                kill_tree(p)


def _said(line: str, note: Optional[str]) -> None:
    print(line + (f" ({note})" if note else ""))


def main(argv: Optional[List[str]] = None, runner=run_one, resets=display_resets_since,
         starts=display_driver_starts_since, drivers=display_drivers) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True,
                    help="the teaching's directory: read, and LEG_OPEN while the programs run (check_marks.py)")
    ap.add_argument("--stop-prefix", required=True,
                    help="how the pause's STOP file in --run begins (\"pause E\"): the test runs under no other")
    ap.add_argument("--out", type=Path, required=True, help="a new folder")
    ap.add_argument("--labels", nargs="+", choices=list(LABELS), default=list(LABELS))
    ap.add_argument("--log-reduce", action="store_true", help="the reduction once more, under the API log")
    ap.add_argument("--python", default=sys.executable, help="the programs' interpreter (the ROCm venv's)")
    ap.add_argument("--pinned-root", type=Path, default=PINNED_ROOT)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="cpu only for the tests")
    a = ap.parse_args(argv)
    safe_stdout()
    why = refusal(a)
    if why is None and a.device != "cpu":
        try:
            require_visible_gpu()
        except SystemExit as e:
            why = str(e)
    drivers_began = drivers() if why is None else None
    if why is None and drivers_began is None:
        why = ("the display driver cannot be read from Windows' registry (check_marks.display_drivers): a PASS "
               "could not open the speed check, which starts only on the driver the order test ran on")
    if why:
        print(f"not started: {why}")
        return 2
    policy = GpuYield(threshold=25.0, memory_mb=OTHERS_MB)

    def theirs() -> Optional[str]:
        return policy.busy_now(tree_pids(os.getpid()))
    why = theirs()
    if why:
        print(f"not started, the card is the user's ({why})")
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    keep_awake()
    began = time.time()
    try:
        leg = open_marks(a.out, a.run, a.stop_prefix,
                         f"the extended order test (training/metrics/no_drain_20261219/run_order_tests.py, out {a.out})",
                         "the order test runs on the card. Left standing with no test alive: it was killed or the "
                         "machine went down, a fault (README.md, 'After a fault')")
    except NotStarted as e:
        print(f"not started: {e}")
        return 2
    runs: Dict[str, Dict] = {}
    for label, program in parts(a.labels, a.log_reduce):
        stem = f"{label}" if program == "order_test" else f"{label}.{program}"
        why = marks_hold(a.run, a.stop_prefix, leg)
        if why:
            _said(f"stopped before {stem}: {why}", close_marks(a.out, a.run, leg))
            return 2
        extra = {**API_LOG, "AMD_LOG_LEVEL_FILE": str(a.out / "reduce_api.log")} if program == "reduce_log" else {}
        script = PROGRAMS["more" if program == "reduce_log" else program]
        cmd = [a.python, "-u", str(script), "--label", label, "--out", str(a.out / f"{stem}.json"),
               "--device", a.device]
        cmd += ["--only", "reduce"] if program == "reduce_log" else []
        t0 = time.time()
        run = runner(a.out, stem, cmd, label_env(label, extra=extra), theirs)
        if "AMD_SERIALIZE_KERNEL" not in LABELS[label]:
            time.sleep(SETTLE_S)                  # its launches did not wait
        # Read after every program, a stop included: a reset is not lost behind one.
        run["resets"], run["starts"] = resets(t0, strict=True), starts(t0)
        if program == "reduce_log":
            run["memsets_by_size"] = memsets_by_size(a.out, "reduce_api.log")
            runs["reduce_log"] = run
        else:
            runs.setdefault(label, {})[program] = run
        (a.out / "labels.json").write_text(json.dumps(runs, indent=1) + "\n", encoding="utf-8")
        failed = run["exit"] not in (0, EXIT_NOT_RUN) and run["stopped"] is None
        late = run["stopped"] is not None and suspect_stop(run["seconds"], CUT_MIN)
        if run["resets"] or run["starts"] > 0 or failed or late:
            if run["cut"]:
                end = "cut"
            elif run["stopped"] is not None:
                end = f"a stop ({run['stopped']}) after {run['seconds'] / 60:.1f} min" + (
                    f", past half its cut of {CUT_MIN:.0f} min" if late else "")
            else:
                end = f"exit status {run['exit']}"
            end += f", display resets {run['resets']}, display driver starts {run['starts']}"
            note = fault_marks(a.out, a.run, f"{time.strftime('%Y-%m-%d %H:%M:%S')} the extended order test ({stem}, "
                                             f"out {a.out}) ended in a fault: {end}", leg)
            _said(f"FAULT: {stem} ended {end}. LAUNCH_WAIT is written in {a.run} with the text of "
                  f"{a.out / 'FAULT'}: leave the run's STOP file standing and tell the run's session (README.md, "
                  f"'After a fault')", note)
            return 5
        if run["stopped"] is not None or run["exit"] == EXIT_NOT_RUN:
            _said(f"{stem}: {'stopped (' + run['stopped'] + ')' if run['stopped'] else 'not run'} ({stem}.log)",
                  close_marks(a.out, a.run, leg))
            return 2
    note = close_marks(a.out, a.run, leg)
    v = {**order_verdict.verdict(a.out), "began": began, "ended": time.time(),
         "display_drivers_began": drivers_began, "display_drivers": drivers()}
    (a.out / "verdict.json").write_text(json.dumps(v, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(v, indent=1))
    if note:
        print(note)
    return 0 if v["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
