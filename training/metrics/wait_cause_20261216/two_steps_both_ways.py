"""two_steps_both_ways.py: departure 11's check 1
(docs/large_network_prereg_20261204.md).

The teaching's next two steps are taught twice from a copy of its state:
with the wait for the card at each launch, as the run has had them, and
with the wait at each copy between the host and the card only
(scripts/teach_local.py --wait-copies-only). The two ways run the same
operations in the same order, so each step should read the same.

    set HIP_VISIBLE_DEVICES=1
    <.venv>/python two_steps_both_ways.py --out <a new folder>

The tool's arguments are those of the run's last start (the last `====`
line of its teach.log), with the layers in turn as its
--recompute-layers-from says (every time step's to step 9,000 of the run,
those of 2,750 tokens or more after it): the choice between the two ways of
the layers goes by what the other programs hold, and would differ between
the two runs.

`--ways launches` runs one way alone, `--state` copies the state of
another folder than the run's (with `--after-step`, the step it holds),
and `--layers-as-the-run` leaves the layers' choice to the run's own rule:
together they take again, as the run would, steps whose readings are kept
(the third taking of steps 2,475 to 2,490, 2026-12-16). `--code` runs the
tool of another checkout than this file's (the run's pinned worktree).

The run must be stopped first (a STOP file in its directory, and its tool
gone): one job is on the card at a time. Nothing is written in the run's
directory. It does not start while the machine's user's programs have the
card, and ends its tool if they take it. `--dry-run` prints the two
commands and copies nothing.

Exit status: 0 the same readings, 1 different ones, 2 not run, 5 a tool
failed or a display reset happened.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.gpu_yield import GpuYield, tree_pids  # noqa: E402
from scripts.local_machine import (  # noqa: E402
    WAIT_COPIES_ONLY, ToolStopped, display_resets_since, require_visible_gpu, run_tool,
)

TOOL = "scripts/teach_local.py"
RUNNERS_SET = {"--out": 1, "--until-step": 1, "--save-minutes": 1}                 # flag: its values
BY_THE_OTHERS = {"--keep-layers-under-mb": 1, "--keep-layers-until-mb": 1}
STATE = ("config.json", "log.jsonl", "state.pt", "pi.pt", "probe.jsonl")
READINGS = ("decisions", "policy_ce", "value_ce", "grad_norm")
RUN_TOOLS = ("chain_20261207", "teach_legs_local", "teach_local", "pg_teach", "match_local")
# The level of the order test's registration: nothing runs without the
# launches' wait while the other programs hold this much of the card. One way
# alone that waits at each launch may take the run's own level (--others-mb).
OTHERS_MB = 3600.0


def last_start(teach_log: Path, layers_as_the_run: bool = False) -> Tuple[str, List[str]]:
    """(the interpreter, the tool's own arguments) of the run's last start,
    without what its runner sets and, unless `layers_as_the_run`, what goes
    by the other programs."""
    starts = [line for line in teach_log.read_text(encoding="utf-8", errors="replace").splitlines()
              if line.startswith("==== ") and f" -u {TOOL} " in line]
    if not starts:
        raise SystemExit(f"{teach_log}: no start of {TOOL}")
    tokens = starts[-1].split()
    python = tokens[3]                                   # ==== <date> <time> <python> -u <tool> ...
    args = tokens[tokens.index("--") + 1:]
    kept, i = [], 0
    while i < len(args):
        skip = RUNNERS_SET.get(args[i], None if layers_as_the_run else BY_THE_OTHERS.get(args[i]))
        if skip is None:
            kept.append(args[i])
            i += 1
        else:
            i += 1 + skip
    return python, kept


def last_step(run: Path) -> int:
    lines = (run / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return int(json.loads(lines[-1])["step"])


def tools_alive() -> List[str]:
    """The command lines of the run's programs that are alive."""
    if sys.platform != "win32":
        return []
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\").CommandLine"],
        capture_output=True, text=True, timeout=120).stdout
    mine = f"{Path(__file__).name} "
    return [line.strip() for line in out.splitlines()
            if any(t in line for t in RUN_TOOLS) and mine not in line]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, default=Path.home() / "wesnoth_runs" / "large_network" / "teaching")
    ap.add_argument("--out", type=Path, required=True, help="a new folder: the two copies and their logs")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--cut-min", type=float, default=45.0, help="a run is cut past this")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ways", choices=("both", "launches", "copies"), default="both")
    ap.add_argument("--state", type=Path, default=None,
                    help="the folder whose state is copied (default: the run's)")
    ap.add_argument("--after-step", type=int, default=None,
                    help="the step that state holds (default: the last line of its log.jsonl)")
    ap.add_argument("--layers-as-the-run", action="store_true",
                    help="the run's own choice between the two ways of the layers (default: in turn)")
    ap.add_argument("--code", type=Path, default=REPO, help="the checkout whose tool runs (default: this file's)")
    ap.add_argument("--others-mb", type=float, default=OTHERS_MB,
                    help="nothing starts or goes on while the other programs hold this much of the card")
    a = ap.parse_args(argv)
    state = a.state or a.run
    python, tool_args = last_start(a.run / "teach.log", a.layers_as_the_run)
    step = last_step(state) if a.after_step is None else a.after_step
    ways = tuple(w for w in (("launches", []), ("copies", [WAIT_COPIES_ONLY])) if a.ways in ("both", w[0]))
    cmds = {label: [TOOL] + own + ["--"] + tool_args
            + ["--out", str(a.out / label), "--until-step", str(step + a.steps), "--save-minutes", "600"]
            for label, own in ways}
    if a.dry_run:
        print(f"the run is at step {step}; the interpreter: {python}")
        for label, cmd in cmds.items():
            print(f"{label}: {' '.join(cmd)}")
        return 2
    if not (a.run / "STOP").exists() or tools_alive():
        print("the run is not stopped: a STOP file in its directory first, and its tool gone")
        return 2
    if a.out.exists() and any(a.out.iterdir()):
        print(f"{a.out} is not empty")
        return 2
    require_visible_gpu()
    policy = GpuYield(threshold=25.0, memory_mb=a.others_mb)

    def theirs() -> Optional[str]:
        return policy.busy_now(tree_pids(os.getpid()))

    lines = {}

    def taken_one_way(label: str) -> None:
        """What one way alone took, on disk however it ended: the run takes the same steps later."""
        (a.out / "result.json").write_text(json.dumps({"step": step, "way": label, "steps": lines[label]}, indent=1)
                                           + "\n", encoding="utf-8")

    for label, _ in ways:
        why = theirs()
        if why:
            print(f"{label}: not started, the card is the user's ({why})")
            return 2
        d = a.out / label
        d.mkdir(parents=True)
        for name in STATE:
            if (state / name).exists():
                shutil.copyfile(state / name, d / name)
        t0, stopped = time.time(), None
        try:
            # Two samples in a row, as the run's own steps ask before they give the card up.
            rc = run_tool(a.out, label, cmds[label], f"{label}.log", a.cut_min, python,
                          poll=lambda: policy.step_aside(tree_pids(os.getpid())), poll_s=30.0, cwd=a.code)
        except ToolStopped as e:
            rc, stopped = 2, e
        rows = [json.loads(line) for line in (d / "log.jsonl").read_text(encoding="utf-8").splitlines()]
        lines[label] = [r for r in rows if int(r["step"]) > step]
        if len(ways) == 1:
            taken_one_way(label)
        if stopped is not None:
            print(f"{label}: stopped ({stopped})")
            return 2
        resets = display_resets_since(t0)
        if rc != 0 or resets:
            print(f"{label}: the tool ended rc={rc}, display resets {resets}: nothing more is run")
            return 5
        (d / "state.pt").unlink()                        # 2 GB each: the readings are what is kept
    if len(ways) == 1:
        (label, rows), = lines.items()
        print(f"{len(rows)} steps taken one way ({label}): nothing is compared here")
        return 0 if len(rows) == a.steps else 1
    same = True
    result = {"step": step, "steps": []}
    for one, other in zip(lines["launches"], lines["copies"]):
        row = {"step": one["step"]}
        for k in READINGS:
            row[k] = {"launches": one[k], "copies": other[k], "same": one[k] == other[k]}
            same = same and one[k] == other[k]
        row["seconds"] = {"launches": one["seconds"], "copies": other["seconds"]}
        result["steps"].append(row)
        print(json.dumps(row))
    same = same and len(lines["launches"]) == len(lines["copies"]) == a.steps
    result["same"] = same
    (a.out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("the same readings" if same else "DIFFERENT readings")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
