"""The turn form's test on the small network, and the average's matches, at a stop of the run
(docs/turn_sequence_prereg_20261228.md; training/metrics/small_average_20261228/README.md).

    <rocm python> run_test.py OUT [--parts kernels laws teach match ...] [--most-hours 4.5]

Started by scripts/move_pin.py between the run's end and its start, from a clean checkout. The parts run in the order
of PARTS, each once (its marker <part>.done in OUT), so the same command goes on where a stop left it. The teacher's
laws, the teaching and the matches resume from their own files. The laws and the teaching run in the mode the run's
legs do, their copies in the kernels' queue (scripts/unwaited.py), and go back to waiting at each launch under the
same rules. Every tool steps aside for the user's programs as the run's do.

It ends, and the run starts again, when every part is done; when a part fails or a display reset is logged; after
--most-hours by the clock; when the card stays the user's for MOST_WAIT_MIN; or at a STOP file in OUT. The match of the
taught network is left out while its held-out KL is over MATCH_KL. Exit status 0 when every part asked for is done.

The second test (the registration's "Second test"): `forms` teaches each of FORMS to step FIRST of the first test's
schedule, on the same games in the same order, and names the one that goes on; `finish` teaches it to the last step;
`form_match` and `plain_match` play it and the first test's network, whatever their KL.

The third test (the registration's "Third test"): `wide` teaches the form that reads the hexes again farther from a
changed unit, without the refresh, and `wide_match` plays it, whatever its KL."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from scripts.gpu_yield import GpuYield  # noqa: E402
from scripts.local_machine import (  # noqa: E402
    COPIES_IN_QUEUE, DriverRideout, ToolStopped, WatchedRunner, code_version, display_driver_starts_since,
    display_drivers, display_resets_since, keep_awake, log, reset_reason, run_match, run_tool,
)
from scripts.mode_driver import ModeDriver  # noqa: E402
from scripts.unwaited import GuardedTool, LaunchWaits  # noqa: E402

RUNS = Path("C:/Users/momom2/wesnoth_runs")
LOOP = RUNS / "simple_loop"
TEACHER = LOOP / "round_1040" / "pi.pt"
GAMES = [LOOP / f"round_{k:04d}" / "games_self" for k in range(1028, 1041)]
AVERAGE = RUNS / "small_average_20261228" / "avg_0736_1024.pt"
ORDER_TEST = REPO / "training" / "metrics" / "pause_e_20261219" / "result" / "order"
TOOLS_PYTHON = "C:/Users/momom2/Desktop/perso/projects/wesnoth_ai/.venv/Scripts/python.exe"

STEPS = 1000
MATCH_KL = 0.15                   # nats: the taught network plays its match from here down
PLAIN = "taught"                  # the first test's folder
FORMS = {"refresh": ["--refresh"], "refresh_near2": ["--refresh", "--near", "2"]}      # the cheaper one first
FIRST = 300                       # the step at which they are compared
WORTH = 0.9                       # a form that costs more goes on when its KL is under this share of the cheaper one's
REMEDY = 0.75                     # and the one that goes on has a KL under this share of the plain form's
WIDE = "near5"                    # the third test's folder: the hexes within 5 of a changed unit are read again
WIDE_HOW = ["--near", "5", "--lr", "3e-5"]
MOST_WAIT_MIN = 20.0
CARD_MB, SPARE_MB = 8176, 500     # the card, and what the levels leave free (chain_20261207.py)
SMALL_MB = 4000                   # what others may hold beside the small network's tools (the chain's LOOP_MB)


class Ended(Exception):
    """The test ends here, before its last part."""


class Test:
    def __init__(self, out: Path, hours: float):
        self.out, self.end, self.waiting = out, time.time() + 3600 * hours, None
        self.driver = DriverRideout(out, display_driver_starts_since)
        self.waits = LaunchWaits(out, COPIES_IN_QUEUE, "part",
                                 ModeDriver(out, ORDER_TEST, display_drivers, display_driver_starts_since))

    def over(self) -> Optional[str]:
        if (self.out / "STOP").exists():
            return "a STOP file"
        return "the test's hours are spent" if time.time() > self.end else None

    def waited(self) -> Optional[str]:
        """Asked at each sample of a wait for the card."""
        self.waiting = self.waiting or time.time()
        if time.time() - self.waiting > 60 * MOST_WAIT_MIN:
            return f"the card was the user's for {MOST_WAIT_MIN:.0f} minutes"
        return self.over()

    def tool(self, part: str, cmd: List[str], cut_min: float, unwaited: bool) -> None:
        text = self.out / f"{part}.log"
        if unwaited:
            runner = GuardedTool(self.waits, run_tool, display_resets_since,
                                 lambda t0: display_resets_since(t0, strict=True),
                                 progress=lambda: text.stat().st_size if text.exists() else None, unit="line",
                                 did="wrote", stall_min=15.0, ordinary=(0,), driver=self.driver)
            cmd = [*cmd, *self.waits.options()]
        else:
            runner = WatchedRunner(run_tool, display_resets_since)
        self.waiting = None
        try:
            rc = run_match(self.out, part, cmd, text.name, cut_min, sys.executable, runner=runner, poll=self.over,
                           while_waiting=self.waited, poll_s=30.0,
                           gpu_yield=GpuYield(threshold=25.0, memory_mb=float(SMALL_MB)))
        except ToolStopped as e:
            raise Ended(f"{part}: {e}") from e
        why = runner.halt if unwaited else reset_reason(runner.n, part) if runner.n else None
        if why or rc != 0:
            raise Ended(why or f"{part} ended rc={rc}")

    # ---- the parts ---------------------------------------------------------
    def kernels(self) -> str:
        self.tool("kernels", ["tools/check_turn_kernels.py"], 20, unwaited=False)
        return "the turn kernels' check passed, each launch waited for"

    def laws(self) -> str:
        out = self.out / "laws"
        self.tool("laws", ["tools/turn_laws.py", "--teacher", str(TEACHER), "--games", *map(str, GAMES),
                           "--out", str(out), "--streams", "64"], 75, unwaited=True)
        return (out / "summary.jsonl").read_text(encoding="utf-8").splitlines()[-1]

    def teach(self) -> str:
        self.taught("teach", PLAIN, [])
        return json.dumps(self.probe("average"))

    def taught(self, part: str, folder: str, options: List[str]) -> None:
        self.tool(part, ["tools/turn_teach.py", "--start", str(TEACHER), "--games", *map(str, GAMES),
                         "--laws", str(self.out / "laws"), "--out", str(self.out / folder),
                         "--steps", str(STEPS), "--held-out", "32", "--save-minutes", "15", *options], 180, unwaited=True)

    def probe(self, of: str, folder: str = PLAIN, step: Optional[int] = None) -> Dict:
        rows = [json.loads(x) for x in (self.out / folder / "probe.jsonl").read_text(encoding="utf-8").splitlines()]
        return [r for r in rows if r["of"] == of and step in (None, r["step"])][-1]

    def match(self) -> str:
        kl = self.probe("average")["kl"]
        if kl > MATCH_KL:
            raise Ended(f"the taught network's held-out KL is {kl:.3f}, over {MATCH_KL}: no match")
        return self.play("match", "turn1040", self.out / PLAIN / "pi_ema.pt", ["--sampled-candidate"])

    # ---- the second test's -------------------------------------------------
    def forms(self) -> str:
        for name, options in FORMS.items():
            self.taught(name, name, [*options, "--until", str(FIRST)])
        kl = {name: self.probe("weights", name, FIRST)["kl"] for name in (PLAIN, *FORMS)}
        chosen, *dearer = FORMS
        for name in dearer:
            if kl[name] < WORTH * kl[chosen]:
                chosen = name
        read = f"held-out KL at step {FIRST}: " + ", ".join(f"{n} {x:.4f}" for n, x in kl.items())
        if kl[chosen] > REMEDY * kl[PLAIN]:
            raise Ended(f"no remedy; {read}")
        (self.out / "chosen.json").write_text(json.dumps({"chosen": chosen, "kl": kl}, indent=1), encoding="utf-8")
        return f"{chosen} goes on; {read}"

    def chosen(self) -> str:
        return json.loads((self.out / "chosen.json").read_text(encoding="utf-8"))["chosen"]

    def finish(self) -> str:
        name = self.chosen()
        self.taught("finish", name, FORMS[name])
        return json.dumps(self.probe("average", name))

    def form_match(self) -> str:
        name = self.chosen()
        return self.play("form_match", f"turn1040-{name}", self.out / name / "pi_ema.pt", ["--sampled-candidate"])

    def plain_match(self) -> str:
        return self.play("plain_match", "turn1040-plain", self.out / PLAIN / "pi_ema.pt", ["--sampled-candidate"])

    # ---- the third test's --------------------------------------------------
    def wide(self) -> str:
        self.taught("wide", WIDE, WIDE_HOW)
        return json.dumps(self.probe("average", WIDE))

    def wide_match(self) -> str:
        return self.play("wide_match", "turn1040-near5", self.out / WIDE / "pi_ema.pt", ["--sampled-candidate"])

    def average(self) -> str:
        return self.play("average", "avg0736-1024", AVERAGE, ["--t1", "--against", "s1040", str(TEACHER)])

    def average_reference(self) -> str:
        return self.play("average_reference", "avg0736-1024r", AVERAGE, ["--sampled-candidate"])

    def play(self, part: str, label: str, checkpoint: Path, how: List[str]) -> str:
        folder = self.out / part
        self.tool(part, ["scripts/match_local.py", "--label", label, "--checkpoint", str(checkpoint), "--out",
                         str(folder), "--games", "800", *how, "--python", sys.executable, "--tools-python",
                         TOOLS_PYTHON, "--jobs", "96", "--worker-games", "8"], 90, unwaited=False)
        return f"{folder}: see its fit"


FIRST_TEST = ("kernels", "laws", "teach", "match", "average", "average_reference")
SECOND_TEST = ("forms", "finish", "form_match", "plain_match")
THIRD_TEST = ("wide", "wide_match")
PARTS = FIRST_TEST + SECOND_TEST + THIRD_TEST


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(FIRST_TEST))
    ap.add_argument("--most-hours", type=float, default=4.5)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    keep_awake()
    test = Test(args.out, args.most_hours)
    test.waits.close_open()
    log(args.out, f"the test at {code_version()}: {' '.join(args.parts)}")
    try:
        for part in (p for p in PARTS if p in args.parts):
            done = args.out / f"{part}.done"
            if done.exists():
                continue
            t0 = time.time()
            run: Callable[[], str] = getattr(test, part)
            what = run()
            done.write_text(what + "\n", encoding="utf-8")
            log(args.out, f"{part}: done in {(time.time() - t0) / 60:.1f} min: {what}")
    except Ended as e:
        log(args.out, f"the test ends: {e}")
        return 1
    log(args.out, "every part is done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
