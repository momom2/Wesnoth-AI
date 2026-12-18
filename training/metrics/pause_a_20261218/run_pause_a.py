"""run_pause_a.py: pause A of 2026-12-18 (README.md in this folder, its
registration's detail), run once the teaching has stopped at a step's
edge on a STOP file of the pause's own and before it is started again.
It never writes in the run's folder, and never in the run's pinned
worktree. Start it detached (launch_pause_a.ps1) and wait for ENDED in
--out: a runner killed mid-part leaves its tools running unwatched.

    set HIP_VISIBLE_DEVICES=1
    <.venv>/python training/metrics/pause_a_20261218/run_pause_a.py --out C:/Users/<you>/wesnoth_runs/pause_a_20261218
    <.venv>/python training/metrics/pause_a_20261218/run_pause_a.py --check-relaunch --out <the same>

In order, each part only if the one before it ended without a fault:
1. the checks (checks.py, preflight): the pause's own STOP file in the
   run's folder, no LAUNCH_WAIT nor LEG_OPEN there, no tool of the run
   alive, no display reset nor start of the display driver in the last
   hour, the two code trees, the wheel, the room on the disk;
2. (a) the profile (profile_group.py, the run's code and mode): the timing
   take, then the counting take under the runtime's API log;
3. (b) the replay identity: the latest leg's network plays games in the
   loop's form, and the loop's pass reads them (main's code), every
   kernel serialized;
4. CARD_DONE in --out: nothing of the pause is on the card from here on.
   Then, on the CPU at Idle priority, the API log's counts
   (amd_api_log.py, bounded), the take against the run's own steps, and
   results.json, summary.txt and ENDED.
Windows' counters are read in a side thread throughout (card_sampler.py):
every 3 s in (a), every 10 s in (b). The machine is kept awake while the
runner lives (the chain's request ends with the chain).

Before each part the run's folder and processes are read again (checks.py,
run_problems and tools_alive) and the card must be free of the user's
programs (25% of an engine, or the part's memory level held by the
others), waiting up to --card-wait-min. During a part the same reading,
twice in a row, stops it: the card is theirs. So does a file ABORT in
--out.

A fault ends the pause at once: a display reset or a start of the display
driver since the part began, or since the pause began when read between
parts; a HIP error in a tool's output; a tool ended by a crash; the timing
take past its cut; the counting take past its cut with no call in its log
for its last poll. FAULT in --out says what happened. A take whose launches
are not waited for leaves OPEN in --out while it runs; an end of one that
is not ordinary (README.md, "Stops") is recorded in NOT_ORDINARY. Either
means LAUNCH_WAIT in the run's folder before the teaching goes on:
`--check-relaunch` says so.

Exit status: 0 every part asked was read; 2 not started, or stopped for
the user or by ABORT; 3 a part could not be read (summary.txt says why);
5 a fault. --check-relaunch: 0 the teaching may start again, 4 not yet
(it prints why and what to do).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import re
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import card_sampler  # noqa: E402
import checks  # noqa: E402
from amd_api_log import parse_log, read_labels, summarize  # noqa: E402
from readings import counts_reading, decisions, run_steps_like, summary_lines, timing_reading  # noqa: E402
from scripts.gpu_yield import GpuYield, tree_pids  # noqa: E402
from scripts.local_machine import (  # noqa: E402
    WAIT_COPIES_ONLY, ToolStopped, display_driver_starts_since, display_resets_since, keep_awake, log, run_tool,
)
from scripts.simple_loop_local import count_results, play_argv  # noqa: E402

HOME = Path.home()
RUN = HOME / "wesnoth_runs" / "large_network" / "teaching"
PINNED = HOME / "wesnoth_runs" / "worktrees" / "run-20261207"
GAMES_RUN = HOME / "wesnoth_runs" / "simple_loop"
ROCM = HOME / "venvs" / "wesnoth_rocm" / "Scripts" / "python.exe"
PINNED_COMMIT, MAIN_COMMIT = "698442d7", "d14dfc12"
CODE_DIRS = ("tools", "wesnoth_ai", "scripts", "rust")
NOT_CODE = ":(exclude)wesnoth_ai/__init__.py"     # the version alone, bumped by records landing on main
ROUNDS = (609, 1027)                     # the teaching's games (its command: --rounds 609 1027)
CHUNK, GROUP = 75, 2                     # the group the profile of 2026-12-15 timed
# What holds a part back, and stops it: the user's programs on the card.
ENGINE_PCT = 25.0                        # of one engine (the chain's and the runners' level)
LEVEL_A_MB = 3400.0                      # the others' MB under which the run keeps a step's layers together
LEVEL_B_MB = 3300.0                      # step 7's level for the larger network's own games (chain_20261207.py)
SAMPLE_A_S, SAMPLE_B_S = 3.0, 10.0       # Windows' counters: one Get-Counter call (about 1 s) every so often
# Part (a): its two takes and their cuts (about 3.5 and 4 minutes expected).
A_TIMING_TAKES, A_TIMING_CUT_MIN, A_COUNTS_CUT_MIN = 2, 6.0, 7.0
A_PARSE_MAX_MIN = 10.0                   # the API log's reading, on the CPU after the card is let go
SETTLE_S = 10.0                          # after a take whose launches did not wait, before the resets are read
# The runtime's log: LOG_API (0x1) alone (clr's rocclr/utils/debug.hpp); every line carries its stamp and thread.
AMD_LOG = {"AMD_LOG_LEVEL": "3", "AMD_LOG_MASK": "1"}
# Part (b): the loop's play and pass at the larger network's settings (chain_20261207.py, step 7).
# Forwards of at most 8 positions, the legs' matches' cap (--match-max-batch 8, departure 7): the run's
# session's condition for the pause, so that no call is longer than the matches have shown on this card.
B_GAMES, B_JOBS, B_WORKER_GAMES, B_MAX_BATCH = 16, 64, 8, 8
B_PLAY_BUDGET_MIN, B_PLAY_CUT_MIN, B_PASS_CUT_MIN = 16.0, 20.0, 15.0
B_PASS_GAMES, B_PASS_GAMES_LEAST = 6, 4            # 12 game-sides; at least 8 (2 groups of 4 at most)
B_SEED_BASE = 960_000_000                          # clear of the loop's (100M + 1,000 a round) and the matches'
B_PASS_ARGS = ["--device", "cuda", "--fp16", "--packed-trunk", "--workers", "6", "--streams", "4",
               "--group-decisions", "2600", "--lam", "0.99"]
# A game's record and its result beside it (tools/pg_positions.py, RECORD_SUFFIX and result_path; not
# imported, since that module brings torch into this runner).
RECORD_SUFFIX = ".game.jsonl.gz"
DISK_GB = 6.0                                      # the state's copy, the network's, the log, a gradient
FAULT_TEXT = re.compile(r"HIP error|hipError(?!NotReady|Success)\w+|Memory access fault|HSA_STATUS_ERROR|"
                        r"launch failure|illegal (memory )?address", re.IGNORECASE)
ROCTRACER_TEXT = b"roctracer isn't available on Windows"


class Fault(Exception):
    """The card faulted, or may have: the pause ends here."""


class Halted(Exception):
    """The pause stops without a fault: the user's programs took the card,
    ABORT, the pause's length, or the run's folder changed."""


@contextmanager
def environment(**values: str) -> Iterator[None]:
    """os.environ with `values` set (run_tool copies it for its tool)."""
    before = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def result_path(record: Path) -> Path:
    return record.with_name(record.name[:-len(RECORD_SUFFIX)] + ".json")


def largest_games(games: Path, n: int, dest: Path) -> List[str]:
    """The n largest game records of `games` (by their file's size: the
    longest games, so the pass's groups come near its 2,600 decisions and
    its peak near the largest a round meets), each with its result, linked
    into `dest` (copied where a link cannot be made). Their stems."""
    found = [p for p in games.glob("*" + RECORD_SUFFIX) if result_path(p).is_file()]
    chosen = sorted(found, key=lambda p: p.stat().st_size, reverse=True)[:n]
    dest.mkdir(parents=True, exist_ok=True)
    for record in chosen:
        for src in (record, result_path(record)):
            try:
                os.link(src, dest / src.name)
            except OSError:
                shutil.copyfile(src, dest / src.name)
    return sorted(p.name[:-len(RECORD_SUFFIX)] for p in chosen)


def latest_leg(run: Path) -> Optional[Path]:
    """legs/step_004000/pi.pt when it is there, else the latest leg's."""
    wanted = run / "legs" / "step_004000" / "pi.pt"
    if wanted.is_file():
        return wanted
    legs = sorted(run.glob("legs/step_*/pi.pt"))
    return legs[-1] if legs else None


class Growth:
    """A file's size at each poll of a tool: whether it grew between the
    last two (the counting take's log, at its cut: still making calls, or
    not)."""

    def __init__(self, path: Path):
        self.path, self.sizes = path, []

    def note(self) -> None:
        try:
            self.sizes.append(self.path.stat().st_size)
        except OSError:
            self.sizes.append(-1)

    def growing(self) -> bool:
        return len(self.sizes) >= 2 and self.sizes[-1] > self.sizes[-2]


class Pause:
    def __init__(self, a: argparse.Namespace):
        self.a, self.out = a, a.out
        self.results: Dict = {"registration": "training/metrics/pause_a_20261218/README.md",
                              "started": time.strftime("%Y-%m-%d %H:%M:%S"), "a": {}, "b": {}, "not_ordinary": []}
        self.sampler = card_sampler.CardSampler(self.out / "card_samples.jsonl")
        self.inputs = self.out / "inputs"
        self.begun, self.begun_epoch = time.monotonic(), time.time()

    def note(self, msg: str) -> None:
        log(self.out, msg)

    # ---- the card ------------------------------------------------------------
    def theirs(self, level_mb: float) -> Optional[str]:
        policy = GpuYield(threshold=ENGINE_PCT, memory_mb=level_mb)
        why = policy.busy_now(tree_pids(os.getpid()))
        if why:                                   # a tool that has just ended may not have left the counters yet
            time.sleep(10)
            why = policy.busy_now(tree_pids(os.getpid()))
        return why

    def left_min(self) -> float:
        """Minutes left of the pause (--pause-min from the checks' end)."""
        return self.a.pause_min - (time.monotonic() - self.begun) / 60.0

    def recheck(self, part: str) -> None:
        """Before a part: the run's folder as the checks found it, no tool
        of the run or of another job alive, and no display reset nor start
        of the driver since the pause began."""
        problems = checks.run_problems(self.a.run) + [f"alive: {x}" for x in checks.tools_alive()]
        if problems:
            raise Halted(f"{part}: not started, {'; '.join(problems)}")
        history = checks.card_history(self.begun_epoch)
        if history["display_resets"] > 0 or history["driver_starts"] > 0:
            raise Fault(f"before {part}: {history['why']} since the pause began")
        if history["why"]:                        # a count that could not be read: nothing more is started
            raise Halted(f"{part}: not started, {history['why']}")

    def wait_for_card(self, part: str, level_mb: float, need_min: float) -> None:
        """Returns once the run's folder and processes are as the checks
        found them, the card is free of the user's programs and the pause
        has `need_min` minutes left (the part's cuts); else Halted."""
        self.recheck(part)
        begun = time.monotonic()
        while True:
            if (self.out / "ABORT").exists():
                raise Halted(f"{part}: an ABORT file")
            if self.left_min() < need_min:
                raise Halted(f"{part}: not started, {self.left_min():.0f} min left of the pause where its cuts "
                             f"need {need_min:g}")
            why = self.theirs(level_mb)
            if not why:
                return
            if time.monotonic() - begun > 60 * self.a.card_wait_min:
                raise Halted(f"{part}: not started, the card is the user's after {self.a.card_wait_min:g} min "
                             f"({why})")
            self.note(f"{part}: waiting, the card is the user's ({why})")
            time.sleep(30)

    def poll(self, level_mb: float, growth: Optional[Growth] = None):
        policy = GpuYield(threshold=ENGINE_PCT, memory_mb=level_mb, busy_samples=2)

        def check() -> Optional[str]:
            if growth is not None:
                growth.note()
            if (self.out / "ABORT").exists():
                return "an ABORT file"
            return policy.step_aside(tree_pids(os.getpid()))
        return check

    def not_ordinary(self, why: str) -> None:
        self.results["not_ordinary"].append(why)
        with open(self.out / checks.NOT_ORDINARY, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {why}\n")
        self.note(f"NOT ORDINARY: {why}")

    def tool(self, part: str, cmd: List[str], log_name: str, cut_min: float, level_mb: float,
             extra_logs: Callable[[], Iterable[Path]] = tuple, serialize: Optional[bool] = None,
             growth: Optional[Growth] = None) -> int:
        """One tool on the card (run_tool), then the fault checks over its
        output and the logs `extra_logs` names once it has ended, whatever
        ended it. A tool whose launches do not wait (WAIT_COPIES_ONLY in its
        command) has OPEN in --out while it runs; it is removed once its end
        is read, and an end not read as an ordinary one is recorded
        (`not_ordinary`): ordinary is status 0 or 2, or a stop of this
        runner's (the user's programs, ABORT), with no display reset, no
        start of the driver and no HIP error."""
        copies_only = WAIT_COPIES_ONLY in cmd
        path = self.out / log_name
        offset = path.stat().st_size if path.exists() else 0
        t0 = time.time()
        if copies_only:
            tmp = self.out / (checks.OPEN + ".tmp")
            tmp.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0))}\n{part}\n", encoding="utf-8")
            os.replace(tmp, self.out / checks.OPEN)
        bad: Optional[str] = f"{part} ended in a way the runner did not read"
        try:
            rc, stopped = None, None
            try:
                rc = run_tool(self.out, part, cmd, log_name, cut_min, str(self.a.python),
                              poll=self.poll(level_mb, growth), poll_s=15.0, cwd=REPO, serialize=serialize)
            except ToolStopped as e:
                stopped = e
            if copies_only:
                time.sleep(SETTLE_S)
            resets = display_resets_since(t0, strict=True)
            if resets:
                bad = f"{part}: {resets} display reset(s) since it began (-1: the count could not be read)"
                raise Fault(bad)
            starts = display_driver_starts_since(t0)
            if starts > 0:
                bad = f"{part}: the display driver was started {starts} time(s) since it began (a driver update)"
                raise Fault(bad)
            for p, start in [(path, offset)] + [(x, 0) for x in extra_logs()]:
                if not Path(p).is_file():
                    continue
                with open(p, encoding="utf-8", errors="replace") as f:
                    f.seek(start)
                    for line in f:
                        # The runtime's own log lines (":3:...") name statuses like hipErrorNotReady as answers.
                        if not line.startswith(":") and FAULT_TEXT.search(line):
                            bad = f"{part}: {Path(p).name} names a HIP error: {line.strip()[:300]}"
                            raise Fault(bad)
            if stopped is not None:
                bad = None                        # read: the runner stopped it, nothing faulted
                raise Halted(f"{part}: stopped, {stopped}")
            if rc > 255 or rc < 0:
                bad = f"{part}: the tool ended with status {rc} (a crash)"
                raise Fault(bad)
            bad = None
            if copies_only and rc == 124:
                if growth is None or not growth.growing():
                    bad = (f"{part}: past its cut of {cut_min:g} min"
                           + (" with no call in its log since the poll before" if growth is not None else "")
                           + ": it may have hung")
                    raise Fault(bad)
                bad = f"{part}: cut at {cut_min:g} min while its log still grew (the log's host time, or slower work)"
            elif copies_only and rc not in (0, 2):
                bad = f"{part}: ended rc={rc}"
            self.note(f"{part}: ended rc={rc} in {time.time() - t0:.0f} s, no display reset, no driver start")
            return rc
        except (Fault, Halted):
            raise
        except BaseException as e:
            bad = f"{part}: the runner's own error while the tool ran ({type(e).__name__}: {e})"
            raise
        finally:
            if copies_only:
                if bad:
                    self.not_ordinary(bad)
                (self.out / checks.OPEN).unlink(missing_ok=True)

    # ---- (a) -----------------------------------------------------------------
    def part_a(self) -> None:
        res = self.results["a"]
        self.inputs.mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "state.pt"):
            shutil.copyfile(self.a.run / name, self.inputs / name)
        res["state_sha256"] = sha256(self.inputs / "state.pt")
        common = [str(HERE / "profile_group.py"), WAIT_COPIES_ONLY, "--code", str(self.a.pinned),
                  "--state", str(self.inputs / "state.pt"), "--config", str(self.inputs / "config.json"),
                  "--games-run", str(self.a.games_run), "--rounds", str(ROUNDS[0]), str(ROUNDS[1]),
                  "--chunk", str(CHUNK), "--group", str(GROUP), "--workers", "3"]
        try:
            for mode, takes, cut in (("timing", A_TIMING_TAKES, A_TIMING_CUT_MIN), ("counts", 1, A_COUNTS_CUT_MIN)):
                if self.results["not_ordinary"]:
                    # As in the run after such an end: nothing more runs with its launches not waited for.
                    res[mode] = {"why_not": "not run: a take before it ended in a way not read as ordinary "
                                            "(NOT_ORDINARY)"}
                    continue
                d = self.out / f"a_{mode}"
                d.mkdir(parents=True, exist_ok=True)
                self.wait_for_card(f"(a) {mode}", LEVEL_A_MB,
                                   cut + (B_PLAY_CUT_MIN + B_PASS_CUT_MIN if "b" in self.a.parts else 0.0))
                extra = {"PYTHONDONTWRITEBYTECODE": "1"}
                growth = None
                if mode == "counts":
                    extra.update(AMD_LOG, AMD_LOG_LEVEL_FILE=str(d / "amd_api.log"))
                    growth = Growth(d / "amd_api.log")
                self.sampler.set_part(f"a_{mode}", SAMPLE_A_S)
                try:
                    with environment(**extra):
                        rc = self.tool(f"(a) {mode}", common + ["--mode", mode, "--takes", str(takes), "--out",
                                                                str(d)],
                                       f"a_{mode}.log", cut, LEVEL_A_MB, serialize=True, growth=growth)
                finally:
                    self.sampler.set_part("between", 5.0)
                takes_path = d / "takes.jsonl"
                takes_rows = [json.loads(x) for x in takes_path.read_text(encoding="utf-8").splitlines()] \
                    if takes_path.is_file() else []
                if mode == "timing":
                    if rc != 0 or not takes_rows:
                        res["timing"] = {"why_not": f"the timing take ended rc={rc} with {len(takes_rows)} take(s) "
                                                    f"(a_timing.log)"}
                        continue
                    rows = card_sampler.load(self.out / "card_samples.jsonl")
                    res["timing"] = timing_reading(takes_rows, rows, d / "head.json")
                    read = res["timing"]["takes"][-1]
                    res["timing"]["run_steps_like"] = run_steps_like(self.a.run / "log.jsonl", read["time_steps"],
                                                                     read["seconds"])
                else:
                    res["counts_take"] = {"rc": rc, "takes": takes_rows}     # read once the card is let go
        finally:
            (self.inputs / "state.pt").unlink(missing_ok=True)       # 1.9 GB; its sha256 is recorded
            self.note("(a): the state's copy removed (its sha256 is in results.json)")

    def read_counts(self) -> None:
        """The counting take's log read into counts, on the CPU (after the
        card is let go), bounded by A_PARSE_MAX_MIN."""
        res, d = self.results["a"], self.out / "a_counts"
        take = res.pop("counts_take", None)
        if take is None:
            return
        rc, takes_rows = take["rc"], take["takes"]
        markers_path = d / "markers.json"
        labels = read_labels(d / "markers.txt")
        if not markers_path.is_file() or not labels:
            res["counts"] = {"why_not": f"the counting take ended rc={rc} before its first marker (a_counts.log)"}
            return
        markers = json.loads(markers_path.read_text(encoding="utf-8"))
        logs = sorted((p for p in d.glob("amd_api*") if p.stat().st_size > 0), key=lambda p: p.stat().st_size)
        source = logs[-1] if logs else self.out / "a_counts.log"    # without the file setting, on the tool's stderr
        self.note(f"(a) counts: reading {source} ({source.stat().st_size / 2 ** 20:.0f} MB), rc={rc}, "
                  f"{len(labels)} labels")
        t = time.monotonic()
        parsed = parse_log(source, labels, markers["marker"], markers.get("marker_arg"),
                           deadline=t + 60 * A_PARSE_MAX_MIN)
        summary = summarize(parsed)
        (d / "counts.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        self.note(f"(a) counts: read in {time.monotonic() - t:.0f} s, {summary['markers']} of "
                  f"{summary['expected_markers']} markers"
                  + (f", cut at line {summary['cut_at_line']:,}" if summary.get("cut_at_line") else ""))
        res["counts"] = counts_reading(summary, takes_rows, rc, str(source))

    # ---- (b) -----------------------------------------------------------------
    def part_b(self) -> None:
        res = self.results["b"]
        leg = latest_leg(self.a.run)
        if leg is None:
            res["why_not"] = f"no leg's network in {self.a.run / 'legs'}"
            return
        self.inputs.mkdir(parents=True, exist_ok=True)
        ckpt = self.inputs / f"pi_{leg.parent.name}.pt"
        shutil.copyfile(leg, ckpt)
        res.update({"checkpoint": str(leg), "checkpoint_sha256": sha256(ckpt)})
        step = int(leg.parent.name.split("_")[1])
        games = self.out / "b_play" / "games_self"
        self.wait_for_card("(b) play", LEVEL_B_MB, B_PLAY_CUT_MIN + B_PASS_CUT_MIN)
        cmd = play_argv(f"t{step}a", ckpt, f"t{step}b", ckpt, games, B_GAMES, B_SEED_BASE, B_JOBS, B_WORKER_GAMES,
                        B_MAX_BATCH) + ["--time-budget-min", f"{B_PLAY_BUDGET_MIN:g}"]
        self.sampler.set_part("b_play", SAMPLE_B_S)
        t0 = time.time()
        try:
            # Serialized, as the registration has every kernel of (b) (prereg entry of 2026-12-18, 16:05).
            rc = self.tool("(b) play", cmd, "b_play.log", B_PLAY_CUT_MIN, LEVEL_B_MB, serialize=True,
                           extra_logs=lambda: sorted(games.glob(".inference_server_*.log")))
        finally:
            self.sampler.set_part("between", 5.0)
        server = sorted(games.glob(".inference_server_*.json"))
        stats = json.loads(server[0].read_text(encoding="utf-8")) if server else {}
        hist = {int(k): v for k, v in (stats.get("batch_hist") or {}).items()}
        records = [p for p in games.glob("*" + RECORD_SUFFIX) if result_path(p).is_file()]
        res["play"] = {"rc": rc, "seconds": time.time() - t0, "results": count_results(games),
                       "records": len(records), "servers": len(server),
                       "batches": stats.get("batches"), "mean_batch": stats.get("mean_batch"),
                       "largest_batch": max(hist) if hist else None, "batch_hist": hist or None,
                       "infer_s_per_batch": (stats["infer_s"] / stats["batches"]) if stats.get("batches") else None,
                       **card_sampler.summary([r for r in card_sampler.load(self.out / "card_samples.jsonl")
                                               if r["part"] == "b_play"])}
        if len(records) < B_PASS_GAMES_LEAST:
            res["why_not"] = f"the play left {len(records)} game records, under {B_PASS_GAMES_LEAST}"
            return
        chosen = largest_games(games, B_PASS_GAMES, self.out / "b_pass" / "games")
        grad = self.out / "b_pass" / "grad.pt"
        tokens = self.out / "b_pass" / "tokens.json"
        self.wait_for_card("(b) pass", LEVEL_B_MB, B_PASS_CUT_MIN)
        cmd = ([str(HERE / "pass_tokens.py"), "--tokens-out", str(tokens), "--", "--checkpoint", str(ckpt),
                "--games", str(self.out / "b_pass" / "games"), "--out", str(grad)] + B_PASS_ARGS)
        self.sampler.set_part("b_pass", SAMPLE_B_S)
        t0 = time.time()
        try:
            rc = self.tool("(b) pass", cmd, "b_pass.log", B_PASS_CUT_MIN, LEVEL_B_MB, serialize=True)
        finally:
            self.sampler.set_part("between", 5.0)
        summary_path = grad.with_suffix(".json") if rc == 0 else grad.with_name("grad.refused.json")
        refusal = [line.split("PG_GAME_PASS_REFUSED", 1)[1].strip()
                   for line in (self.out / "b_pass.log").read_text(encoding="utf-8", errors="replace").splitlines()
                   if "PG_GAME_PASS_REFUSED" in line]
        tok = json.loads(tokens.read_text(encoding="utf-8")) if tokens.is_file() else {}
        res["pass"] = {"rc": rc, "seconds": time.time() - t0, "games": len(chosen), "game_names": chosen,
                       "refusal": refusal[-1] if refusal else None, "most_tokens": tok.get("most_tokens"),
                       "tokens_by_group": tok.get("groups"),
                       **card_sampler.summary([r for r in card_sampler.load(self.out / "card_samples.jsonl")
                                               if r["part"] == "b_pass"])}
        if rc not in (0, 3) or not summary_path.is_file():
            res["why_not"] = f"the pass ended rc={rc} without its summary (b_pass.log)"
            return
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        groups = s.get("groups") or []
        res["pass"].update({"refused": rc == 3, "replay": s.get("replay"), "game_sides": s.get("game_sides"),
                            "decisions": s.get("decisions"), "groups": len(groups),
                            "largest_group": max(groups, key=lambda g: g.get("decisions", 0), default=None),
                            "torch_peak_allocated_mb": s.get("peak_memory_mb"), "rate": s.get("rate"),
                            "value": s.get("value"), "finite": s.get("finite")})
        for p in (grad, grad.with_name("grad.refused.pt")):
            p.unlink(missing_ok=True)                                 # 640 MB; the .json holds the readings
        ckpt.unlink(missing_ok=True)                                  # the leg's own file stays in the run
        self.note("(b): the gradient and the network's copy removed (the leg's file and its sha256 remain)")

    # ---- after the card ------------------------------------------------------
    def card_done(self) -> None:
        """CARD_DONE: nothing of the pause holds the card from here on."""
        left = sorted(tree_pids(os.getpid()) - {os.getpid()})
        text = (f"{time.strftime('%Y-%m-%d %H:%M:%S')} the pause has let the card go"
                + (f"; processes still in the runner's tree: {left}" if left else ""))
        (self.out / checks.CARD_DONE).write_text(text + "\n", encoding="utf-8")
        self.note(text)

    def after_card(self) -> None:
        """On the CPU at Idle priority, the teaching possibly running again:
        the API log's counts, and what the ROCm build's torch says of its
        profiler (README.md, "Why not torch.profiler")."""
        checks.set_priority(idle=True)
        self.read_counts()
        dll = Path(self.a.python).resolve().parents[1] / "Lib" / "site-packages" / "torch" / "lib" / "torch_hip.dll"
        try:
            with open(dll, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
                self.results["a"]["profiler"] = {"dll": str(dll), "roctracer_text": m.find(ROCTRACER_TEXT) >= 0}
        except (OSError, ValueError) as e:
            self.results["a"]["profiler"] = {"dll": str(dll), "error": repr(e)}

    # ---- the whole -----------------------------------------------------------
    def finish(self, code: int, why: str) -> int:
        self.results.update({"ended": time.strftime("%Y-%m-%d %H:%M:%S"), "exit": code, "why": why})
        self.results["decisions"] = decisions(self.results)
        (self.out / "results.json").write_text(json.dumps(self.results, indent=1, default=str) + "\n",
                                               encoding="utf-8")
        lines = summary_lines(self.results)
        (self.out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for line in lines:
            self.note(line)
        (self.out / checks.ENDED).write_text(f"{code} {why}\n", encoding="utf-8")
        return code

    def run(self) -> int:
        pre = checks.preflight(self.a.run, self.a.pinned, self.out, REPO, self.a.python, PINNED_COMMIT,
                               MAIN_COMMIT, CODE_DIRS, NOT_CODE, DISK_GB, latest_leg(self.a.run))
        self.results["preflight"] = pre
        (self.out / "preflight.json").write_text(json.dumps(pre, indent=1) + "\n", encoding="utf-8")
        if pre["refused"]:
            return self.finish(2, f"not started: {pre['refused']}")
        self.begun, self.begun_epoch = time.monotonic(), time.time()
        self.sampler.start()
        code, why = None, "read"
        try:
            if "a" in self.a.parts:
                self.part_a()
            if "b" in self.a.parts:
                self.part_b()
        except Fault as e:
            (self.out / checks.FAULT).write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {e}\n", encoding="utf-8")
            code, why = 5, f"FAULT: {e}"
            self.note(why)
        except Halted as e:
            code, why = 2, f"stopped: {e}"
        except Exception as e:                    # the runner's own error: its readings so far are kept
            import traceback
            self.note(traceback.format_exc())
            code, why = 3, f"the runner failed: {e!r}"
        finally:
            self.sampler.stop()
            self.card_done()
        try:
            self.after_card()
        except Exception as e:                    # the readings on the CPU: the card's parts are already recorded
            import traceback
            self.note(traceback.format_exc())
            if code is None:
                code, why = 3, f"the readings after the card failed: {e!r}"
        if code is None:
            rules = decisions(self.results)
            # A part is read when it ran to its readings and its rules could be applied to them.
            verdicts = {"a": [rules["copies"]["design"], rules["copies"]["ceiling"]],
                        "b": [rules["replay"]["verdict"], rules["memory"]["verdict"]]}
            unread = [p for p in self.a.parts if self.results[p].get("why_not")
                      or any(isinstance(v, dict) and v.get("why_not") for v in self.results[p].values())
                      or any(v.startswith("not read") for v in verdicts[p])]
            code, why = (3, f"parts not read: {', '.join(unread)}") if unread else (0, "read")
            if self.results["not_ordinary"] and code == 0:
                why = "read, with an end not read as ordinary (NOT_ORDINARY: LAUNCH_WAIT before the teaching)"
        return self.finish(code, why)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=HOME / "wesnoth_runs" / "pause_a_20261218")
    ap.add_argument("--run", type=Path, default=RUN, help="the teaching's folder (read only)")
    ap.add_argument("--pinned", type=Path, default=PINNED, help="the run's pinned worktree (read only)")
    ap.add_argument("--games-run", type=Path, default=GAMES_RUN)
    ap.add_argument("--python", type=Path, default=ROCM, help="the ROCm venv's interpreter")
    ap.add_argument("--parts", nargs="+", choices=("a", "b"), default=["a", "b"])
    ap.add_argument("--card-wait-min", type=float, default=10.0,
                    help="how long a part waits for the user's programs to leave the card")
    ap.add_argument("--pause-min", type=float, default=58.0,
                    help="the pause's length from the checks' end: a part whose cuts do not fit in what is left "
                         "does not start")
    ap.add_argument("--check-relaunch", action="store_true",
                    help="say whether the teaching may start again after the pause in --out (exit 0), or what "
                         "stands first (exit 4); runs nothing")
    a = ap.parse_args(argv)
    if a.check_relaunch:
        blockers = checks.relaunch_check(a.out, a.run)
        for line in blockers or ["clear: remove the STOP file and start the chain (launch_chain_20261207.ps1)"]:
            print(line, flush=True)
        return 4 if blockers else 0
    if a.out.resolve().is_relative_to(a.run.resolve()) or a.out.resolve().is_relative_to(a.pinned.resolve()):
        ap.error("--out lies in the run's folder or its worktree")
    why = checks.prepare_out(a.out)
    if why:
        ap.error(why)
    # The tools' waits are set part by part (run_tool's tool_env); nothing of the runtime's log from outside.
    for k in [k for k in os.environ if k.startswith("AMD_LOG")]:
        log(a.out, f"{k}={os.environ.pop(k)} was set in the runner's environment: removed")
    checks.set_priority()                         # below normal, as the run's runner: its tools inherit the class
    keep_awake()                                  # the chain's request ended with the chain
    return Pause(a).run()


if __name__ == "__main__":
    raise SystemExit(main())
