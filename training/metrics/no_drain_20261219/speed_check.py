"""speed_check.py: is a teaching step faster with the copies in the kernels'
queue than with the copies waited for, and is its gradient the same?

The copies-in-queue mode (README.md) against the run's mode (departure 11,
`--wait-copies-only`), on one group of the teaching: six takes, each in a
fresh process started with its mode's settings (scripts/local_machine.py,
`tool_env`), in the order old, new, new, old, old, new (speed_rule.ORDER),
so that neither mode always runs first or last. Each take:
- loads the network the teaching's state holds (state.pt and config.json,
  read only) and replays the group's games and the following group's
  before anything is timed, so no take runs beside a replay;
- takes the group's gradient once untimed (it warms the process), then
  once timed, layers kept together as the run keeps them;
- times the step's reads and writes of the weights as tools/pg_teach.py's
  `_apply` makes them: each parameter's mean gradient read to main memory
  (`to_host(g / decisions, torch.float32)`), and each weight written back
  to the card (`copy_into`), with the values it held, so nothing changes;
- compares its mean gradient with the first take of each way, saved in
  the out folder by that take (first_old.pt, first_new.pt; removed at the
  end unless --keep-gradients).
The group is the one the teaching takes next, or the first after it in its
chunk of at most MAX_TIME_STEPS time steps (or --chunk and --group); the
first take names it to the others. While the takes run, the runner reads
which of the card's engines its processes keep busy (engine_share.py).

    set HIP_VISIBLE_DEVICES=1
    <the ROCm venv>\\python training\\metrics\\no_drain_20261219\\speed_check.py --run <the teaching's folder> --stop-prefix "pause F" --games-run <the simple loop's folder> --rounds 609 1027 --order-test <the extended order test's out folder> --out <a new folder>

It refuses to start (exit 2) unless:
- this checkout does not lie under --pinned-root, and --out lies neither
  there nor in the run's folder, and is new or empty;
- the run is stopped under the pause's own STOP file: it stands, its text
  begins with --stop-prefix, and no tool of the run, nor another card
  check, is alive (check_marks.py, RUN_TOOLS);
- neither LAUNCH_WAIT nor LEG_OPEN stands in the run's folder (their cause
  is the run session's to find first);
- the extended order test on --order-test read PASS on this driver (the
  run session's rulings of 2026-12-19, 03:10, (c); `order_test_refusal`):
  its records read PASS again (order_verdict.py) and its verdict.json reads
  PASS, with its end; the display driver now is the one it recorded before
  its first program and after its last (check_marks.display_drivers; one
  that could not be read refuses); no start of the display driver has been
  logged since its end (a count that could not be read refuses too); and
  its 16 MiB copy under k0nosdma took less than 200 ms each way, the run
  session's bar for this check (order_verdict.bar_for_pause_f). The order
  test may have run in an earlier stop of the run;
- the card is visible, and the machine's user's programs do not hold it
  (scripts/gpu_yield.py, GpuYield).
It ends (exit 2) if they take the card while it runs, a take refuses, or
before a take the STOP file is no longer the pause's or LEG_OPEN not its
own (check_marks.marks_hold). It holds the machine awake while it lives.
Nothing is read from the pinned worktree.

While the takes run, OPEN stands in the out folder and LEG_OPEN in the
run's (check_marks.py: created only under the pause's STOP and where none
stands, removed only when it holds the text this check wrote); an ordinary
end removes both. A fault replaces OPEN with FAULT and writes its text in
the run's LAUNCH_WAIT, so that the legs run with the wait at each launch
until its cause is found (exit 5): a take that failed or was cut, a
display reset or a reset count that could not be read, a start of the
display driver (a driver count that could not be read is no start), each
read after a take whatever ended it, a stop for the user's programs
included; and a take stopped past half its cut
(check_marks.SUSPECT_SHARE). A check killed, or a machine that went down,
leaves LEG_OPEN, which the legs' next start turns into LAUNCH_WAIT. Nothing
here removes LAUNCH_WAIT or the STOP file.

It prints ADOPT, OPEN or DO NOT ADOPT (speed_rule.py) and writes
out/result.json (exit 0).
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WAIT_CAUSE = REPO / "training" / "metrics" / "wait_cause_20261216"
for _p in (REPO, WAIT_CAUSE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import order_verdict  # noqa: E402
from check_marks import (SETTLE_S, NotStarted, close_marks, display_drivers, fault_marks,  # noqa: E402
                         marks_hold, marks_refusal, open_marks, safe_stdout, suspect_stop, tools_alive)
from engine_share import EngineSampler, load, window  # noqa: E402
from same_group_again import compare  # noqa: E402
from scripts.gpu_yield import GpuYield, tree_pids  # noqa: E402
from scripts.local_machine import (COPIES_IN_QUEUE, COPIES_IN_QUEUE_ENV, COPIES_WAIT_ENV,  # noqa: E402
                                   RUNTIME_MODE_SETTINGS, WAIT_COPIES_ONLY, ToolStopped,
                                   display_driver_starts_since, display_resets_since, keep_awake,
                                   require_visible_gpu, run_tool)
from speed_rule import ORDER, decide  # noqa: E402
from two_steps_both_ways import OTHERS_MB  # noqa: E402

TOOL = "training/metrics/no_drain_20261219/speed_check.py"
FLAG = {"old": WAIT_COPIES_ONLY, "new": COPIES_IN_QUEUE}
ENV = {"old": COPIES_WAIT_ENV, "new": COPIES_IN_QUEUE_ENV}
# The runtime's settings a take's process must hold exactly its mode's of: the waits, the copy engine, direct
# dispatch (which changes where a command waits: wesnoth_ai/host_copy.py), and the runtime's own logging, which writes
# at each call and so changes the host's time. The same that scripts/teach_local.py holds the mode to.
WATCHED = RUNTIME_MODE_SETTINGS
# A take is two gradients of one group: about 0.44 s a time step with the wait at each launch and the layers
# together (fp16_weights_20261218), less without it, so at most 3 card-minutes at this many time steps, with the
# loading and the replay about 5; six takes about 30 minutes.
MAX_TIME_STEPS = 200
CUT_MIN = 15.0                    # one take at most, its loading and replay included
PINNED_ROOT = Path.home() / "wesnoth_runs" / "worktrees"


def _hex(x: float) -> str:
    """A float64's bits, so that -0.0 and 0.0 read apart."""
    return struct.pack("<d", float(x)).hex()


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def bits_differ(first: Dict, other: Dict) -> List[str]:
    """The parameters whose float32 gradients differ in any bit between two
    takes. `compare` compares values, which reads -0.0 and 0.0 alike."""
    import torch
    return sorted(n for n, a in first.items() if not torch.equal(a.view(torch.int32), other[n].view(torch.int32)))


def settings_refusal(way: str, env) -> Optional[str]:
    """Why a take of `way` must not run in `env`, or None: the runtime reads
    its settings once, at its start, so they must be the mode's exactly."""
    held = {k: env.get(k) for k in WATCHED if env.get(k)}
    if held != ENV[way]:
        return f"the runtime's settings are {held}, not {ENV[way]} alone ({way})"
    return None


def worker(a: argparse.Namespace) -> int:
    way = "old" if a.wait_copies_only else "new"
    why = settings_refusal(way, os.environ)
    if why:
        print(f"refused: {why}", flush=True)
        return 2
    if a.device != "cpu" and "torch" in sys.modules:
        print("refused: torch was loaded before the settings were checked", flush=True)
        return 2
    import random

    import torch

    from tools.pg_game_pass import GamePassConfig
    from tools.pg_loss_scale import LossScale
    from tools.pg_pass import network_of
    from tools.pg_teach import TeachPass, card_memory, round_games
    from wesnoth_ai.host_copy import copy_into, reads_wait, to_host

    c = json.loads((a.run / "config.json").read_text(encoding="utf-8"))
    state = torch.load(a.run / "state.pt", map_location="cpu", weights_only=True)
    chunk = int(state["chunk"]) if a.chunk is None else a.chunk
    group = int(state["group"]) if a.group is None else a.group
    device = torch.device(a.device)
    encoder, model = network_of(state["checkpoint"], device)
    records, players = round_games(a.games_run, *a.rounds)
    if len(records) != c["games"]:
        print(f"refused: {len(records)} games where the teaching holds {c['games']}", flush=True)
        return 2
    order = sorted(records)
    random.Random(c["seed"]).shuffle(order)
    games = order[c["probe_games"]:][chunk * c["chunk_games"]:(chunk + 1) * c["chunk_games"]]
    config = GamePassConfig(streams=c["streams"], group_decisions=c["group_decisions"], slots=c["slots"],
                            workers=a.workers, fp16=c["fp16"], packed=c["packed"], verify=True, recompute=True,
                            recompute_layers_from=0)
    p = TeachPass((encoder, model), {g: records[g] for g in games}, {g: players[g] for g in games}, device,
                  config, f"{c['seed']}:{chunk}")

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    try:
        def time_steps(k: int) -> int:
            return max(p.lengths[g] for g in p.groups[k])
        if a.group is None:
            group = next((k for k in range(group, len(p.groups)) if time_steps(k) <= MAX_TIME_STEPS),
                         len(p.groups))
        if group >= len(p.groups):
            print(f"chunk {chunk}'s {len(p.groups)} groups hold none to take (--group, or of at most "
                  f"{MAX_TIME_STEPS} time steps from the teaching's next on): pass --chunk and --group", flush=True)
            return 2
        scale = None if state.get("loss_scale") is None else float(state["loss_scale"])
        p.loss_scale = LossScale() if c["fp16"] else None
        p.keep_layers_together(True)
        following = p.groups[min(group + 1, len(p.groups) - 1)]
        t0 = time.perf_counter()
        p.loader.prefetch({g.file for g in p.groups[group]} | {g.file for g in following})
        for f in sorted({g.file for g in p.groups[group]} | {g.file for g in following}):
            p.loader.game(f)
        replayed_s = time.perf_counter() - t0
        weights = [to_host(q.detach(), torch.float32, copy=True) for _, q in p.named]

        def gradient():
            if p.loss_scale is not None and scale is not None:
                p.loss_scale.scale = p.loss_scale.smallest = scale        # the same scale at each take
                p.loss_scale.finite_run = 0
            sync()
            gradients = p.group_gradients(group)
            try:
                return next(gradients)
            finally:
                gradients.close()
        k, sides, grad, r, warm_s = gradient()
        del grad, r
        began = time.time()
        k, sides, grad, r, seconds = gradient()
        ended = time.time()
        decisions = int(r["decisions"])
        sync()
        t0 = time.perf_counter()
        host = {n: to_host(g / decisions, torch.float32) for n, g in grad.items()}
        sync()
        reads_s = time.perf_counter() - t0
        del grad
        t0 = time.perf_counter()
        with torch.no_grad():
            for (_, q), w in zip(p.named, weights):
                copy_into(q, w)
        sync()
        writes_s = time.perf_counter() - t0
        p.model.weights_changed()
        reading = card_memory() if device.type == "cuda" else None
        sums = [float(x) for x in r["sums"]]
        row = {"take": a.take, "way": way, "settings": {k_: os.environ.get(k_) for k_ in WATCHED
                                                         if os.environ.get(k_)},
               "reads_wait": reads_wait(device), "hip": torch.version.hip, "device": a.device,
               "state_step": int(state["step"]), "chunk": chunk, "group": k, "game_sides": len(sides),
               "decisions": decisions, "time_steps": int(r["steps"]), "parameters": len(host),
               "loss": r["loss"], "loss_hex": _hex(r["loss"]), "sums": sums, "sums_hex": [_hex(x) for x in sums],
               "scale": r["scale"], "finite": r["finite"], "replay_seconds": replayed_s, "warm_up_s": warm_s,
               "gradient_s": seconds, "reads_s": reads_s, "writes_s": writes_s,
               "seconds": seconds + reads_s + writes_s, "gradient_t0": began, "gradient_t1": ended,
               "others_mb": None if reading is None else reading[0], "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        del r
        for other in ("old", "new"):
            path = a.out / f"first_{other}.pt"
            if path.is_file():
                first = torch.load(path, map_location="cpu", weights_only=True)
                row[f"against_the_first_{other}"] = {**compare(first, host), "bits_differ": bits_differ(first, host)}
                del first
        if not (a.out / f"first_{way}.pt").is_file():
            torch.save(host, a.out / f"first_{way}.pt.tmp")
            os.replace(a.out / f"first_{way}.pt.tmp", a.out / f"first_{way}.pt")
        with open(a.out / "takes.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row)[:1200], flush=True)
    finally:
        p.loader.close()
    return 0


def order_test_refusal(a: argparse.Namespace, starts=display_driver_starts_since,
                       drivers=display_drivers) -> Optional[str]:
    """Why the order test on --order-test does not stand for this check, or
    None: PASS on this driver, no start of the display driver logged since
    its end, and its 16 MiB copy under the run session's bar (module
    docstring). LAUNCH_WAIT is read by `refusal`."""
    v = order_verdict.verdict(a.order_test)
    if v.get("verdict") != "PASS":
        return f"the extended order test on {a.order_test} reads {v.get('verdict')}, not PASS (order_verdict.py)"
    done = a.order_test / "verdict.json"
    record = json.loads(done.read_text(encoding="utf-8")) if done.is_file() else {}
    if record.get("verdict") != "PASS":
        return f"{done} reads {record.get('verdict')}, not PASS (run_order_tests.py writes it at the test's end)"
    ended = record.get("ended")
    if not isinstance(ended, (int, float)):
        return f"{done} records no end of the order test (run_order_tests.py writes it): run it again"
    bar = v.get("bar_for_pause_f") or {}
    if not bar.get("under_the_bar"):
        return (f"the order test's 16 MiB copy under k0nosdma was not timed under {order_verdict.F_BAR_MS:.0f} ms each "
                f"way, the run session's bar for this check: {bar}")
    held, began, now = record.get("display_drivers"), record.get("display_drivers_began"), drivers()
    if not held or not now:
        return (f"the display driver could not be read ({'now' if held else 'by the order test'}): the check runs "
                f"only on the driver the order test read PASS on")
    if began != held or now != held:
        return (f"the display driver is not the one the order test ran on (before its first program {began}, after "
                f"its last {held}, now {now}): run it again on this driver")
    n = starts(float(ended))
    if n != 0:
        return (f"{n} start(s) of the display driver logged since the order test ended (-1: the count could not be "
                f"read): run it again on this driver")
    return None


def refusal(a: argparse.Namespace, starts=display_driver_starts_since, drivers=display_drivers) -> Optional[str]:
    """Why the check must not start, or None (module docstring)."""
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
    if (a.run / "LAUNCH_WAIT").exists():
        return f"LAUNCH_WAIT stands in {a.run}: its cause is to be found and recorded first"
    if a.out.exists() and any(a.out.iterdir()):
        return f"{a.out} is not empty"
    return order_test_refusal(a, starts, drivers)


def fault(a: argparse.Namespace, end: str, leg: str) -> int:
    """FAULT in the out folder and its text in the run's LAUNCH_WAIT
    (check_marks.py), OPEN and the check's own LEG_OPEN (`leg`) gone."""
    note = fault_marks(a.out, a.run, f"{time.strftime('%Y-%m-%d %H:%M:%S')} the copies-in-queue speed check ({TOOL}, "
                                     f"out {a.out}) ended in a fault: {end}", leg)
    print(f"FAULT: {end}. LAUNCH_WAIT is written in {a.run} with the text of {a.out / 'FAULT'}: leave the run's STOP "
          f"file standing and tell the run's session (README.md, 'After a fault')" + (f" ({note})" if note else ""))
    return 5


def _closed(a: argparse.Namespace, leg: str, line: str) -> int:
    """An end of exit 2 after the takes began: OPEN and the check's own
    LEG_OPEN gone, `line` said."""
    note = close_marks(a.out, a.run, leg)
    print(line + (f" ({note})" if note else ""))
    return 2


def take_cmd(a: argparse.Namespace, way: str, take: int, chunk: Optional[int], group: Optional[int]) -> List[str]:
    cmd = [TOOL, "--part", "take", FLAG[way], "--take", str(take), "--run", str(a.run), "--stop-prefix",
           a.stop_prefix, "--games-run", str(a.games_run), "--rounds", str(a.rounds[0]), str(a.rounds[1]),
           "--workers", str(a.workers), "--out", str(a.out), "--order-test", str(a.order_test), "--pinned-root",
           str(a.pinned_root), "--device", a.device]
    cmd += ["--chunk", str(chunk)] if chunk is not None else []
    cmd += ["--group", str(group)] if group is not None else []
    return cmd


def main(argv: Optional[List[str]] = None, runner=run_tool, resets=display_resets_since,
         starts=display_driver_starts_since, sampler=EngineSampler, drivers=display_drivers) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True,
                    help="the teaching's directory: read, and LEG_OPEN while the takes run (check_marks.py)")
    ap.add_argument("--stop-prefix", required=True,
                    help="how the pause's STOP file in --run begins (\"pause F\"): the check runs under no other")
    ap.add_argument("--games-run", type=Path, required=True, help="the simple-loop run whose rounds hold the games")
    ap.add_argument("--rounds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    ap.add_argument("--order-test", type=Path, required=True, help="the extended order test's out folder")
    ap.add_argument("--chunk", type=int, default=None, help="default: the state's, the group the teaching takes next")
    ap.add_argument("--group", type=int, default=None)
    ap.add_argument("--workers", type=int, default=3, help="replay processes")
    ap.add_argument("--out", type=Path, required=True, help="a new folder")
    ap.add_argument("--pinned-root", type=Path, default=PINNED_ROOT,
                    help="the pinned worktrees' folder, which the code must not be read from")
    ap.add_argument("--python", default=sys.executable, help="the takes' interpreter (the ROCm venv's)")
    ap.add_argument("--keep-gradients", action="store_true")
    ap.add_argument("--device", default="cuda", help="cpu only for the tests")
    ap.add_argument("--part", choices=("take",), help="(a take's own process)")
    ap.add_argument("--take", type=int, default=0, help="(a take's number)")
    ways = ap.add_mutually_exclusive_group()
    ways.add_argument(WAIT_COPIES_ONLY, action="store_true", help="(a take of the old way)")
    ways.add_argument(COPIES_IN_QUEUE, action="store_true", help="(a take of the new way)")
    a = ap.parse_args(argv)
    if a.part:
        if not (a.wait_copies_only or a.copies_in_queue):
            print(f"refused: a take is given {WAIT_COPIES_ONLY} or {COPIES_IN_QUEUE}", flush=True)
            return 2
        return worker(a)
    safe_stdout()
    why = refusal(a, starts, drivers)
    if why is None and a.device != "cpu":
        try:
            require_visible_gpu()
        except SystemExit as e:
            why = str(e)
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
    keep_awake()                         # the teaching's chain, which held the machine awake, is stopped
    try:
        leg = open_marks(a.out, a.run, a.stop_prefix, f"the copies-in-queue speed check ({TOOL}, out {a.out})",
                         "the takes run on the card, their launches not waited for. Left standing with no check "
                         "alive: the check was killed or the machine went down, a fault (README.md, 'After a fault')")
    except NotStarted as e:
        print(f"not started: {e}")
        return 2
    engines = sampler(a.out / "engines.jsonl")
    engines.start()
    chunk, group = a.chunk, a.group
    try:
        for take, way in enumerate(ORDER, start=1):
            why = marks_hold(a.run, a.stop_prefix, leg)
            if why:
                return _closed(a, leg, f"stopped before take {take}: {why}")
            t0, began = time.time(), time.monotonic()
            rc, stopped = None, None
            try:
                rc = runner(a.out, f"take {take} ({way})", take_cmd(a, way, take, chunk, group), "takes.log",
                            CUT_MIN, a.python, poll=theirs, poll_s=30.0, cwd=REPO, serialize=True)
            except ToolStopped as e:
                stopped = e
            ran_s = time.monotonic() - began
            time.sleep(SETTLE_S)                        # both ways' launches do not wait
            # Read after every take, a stop included: a reset is not lost behind one. A reset count that could not
            # be read is nonzero (RESET_CHECK_TIMED_OUT); a driver count that could not be read is no start
            # (DRIVER_CHECK_FAILED, -1: scripts/local_machine.py).
            n_resets, n_starts = resets(t0, strict=True), starts(t0)
            ended = f"exit status {rc}" if stopped is None else f"a stop ({stopped}) after {ran_s / 60:.1f} min"
            late = stopped is not None and suspect_stop(ran_s, CUT_MIN)
            if n_resets or n_starts > 0 or late or (stopped is None and rc not in (0, 2)):
                return fault(a, f"take {take} ({way}) ended with {ended}, display resets {n_resets}, display driver "
                                f"starts {n_starts}" + (f", past half its cut of {CUT_MIN:.0f} min" if late else ""),
                             leg)
            if stopped is not None:
                return _closed(a, leg, f"stopped at take {take} ({stopped})")
            if rc == 2:
                return _closed(a, leg, f"take {take} ({way}) was not run (takes.log)")
            rows = [json.loads(x) for x in (a.out / "takes.jsonl").read_text(encoding="utf-8").splitlines()]
            chunk, group = rows[-1]["chunk"], rows[-1]["group"]           # the first take names the group
    finally:
        engines.stop()
        engines.join(timeout=60)
    samples = load(a.out / "engines.jsonl")
    for r in rows:
        r["engines"] = window(samples, r["gradient_t0"], r["gradient_t1"])
    d = decide(rows)
    result = {"decision": d, "takes": rows}
    (a.out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    if not a.keep_gradients:
        for way in ("old", "new"):
            (a.out / f"first_{way}.pt").unlink(missing_ok=True)
    note = close_marks(a.out, a.run, leg)
    if note:
        print(note)
    print(f"exact: {d['exact']} (loss and sums the same: {d['loss_and_sums_the_same']}; differ where the old way "
          f"repeats: {d['differ_where_the_old_way_repeats'] or 'none'}; past the old way's spread: "
          f"{d['past_the_old_ways_spread'] or 'none'})")
    print(f"acts: {d['acts']} (the copy engine's busiest share in each take: {d['copy_engine_busy_pct']}; the "
          f"tree's rise in the main memory the card reads through, MB: {d['shared_rise_mb']})")
    print(f"speed: {d['speed']}: seconds a take old {d['seconds']['old']}, new {d['seconds']['new']} "
          f"({100 * d['time_saved']:+.2f}% saved, the bar {100 * d['min_gain']:.0f}%; takes of one way within "
          f"{d['seconds_within_a_way']:.2f} s)")
    print(d["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
