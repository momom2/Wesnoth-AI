"""one_group_old_new.py: do the pass's forms without a card-to-card copy give the card's gradient, and faster?

fix/exact-no-copies changes three forms of the whole-game pass, each a
card-to-card copy a time step or more on the card
(training/metrics/one_copy_staging_20261218/DESIGN.md, note 1):
- `own_loss._log_softmax_masked` selects its -inf entries with `where`
  where an out-of-place `masked_fill` cloned its input (12 copies a time
  step: 4 laws, in the forward, the recomputation and the backward);
- `pg_loss.action_log_probs` takes the one action's column as a view
  where `[:, 0]`'s backward copied the gradient into a zeroed [n, 1];
- `pg_game_pass._add_readings` writes the running maximum into `sums[1]`
  with `out=` where an assignment copied it there.

On the CPU the loss, the readings and every gradient are the same to the
bit (tests/test_exact_no_copies.py). This program reads them on the card,
with the time each way takes.

One group of the teaching is differentiated from its saved state in both
ways, layers kept together as the run keeps them, with the wait at each
launch (AMD_SERIALIZE_KERNEL=3, asserted in the worker before torch is
imported). The group is the one the teaching takes next, or the first
after it in its chunk of at most MAX_TIME_STEPS time steps (or --chunk and
--group). Its games and the following group's are replayed before the
first take, so no take runs beside a replay. One process takes it five
times: old (which also warms the process), new, old, old, new, the old
forms swapped in by this program (tests/helpers/copy_forms.py). Each
take's gradient is compared on the host, by value and by its bits, with
the first take of its way and with the other way's. Readings: the loss,
the six sums and the seconds of each take.

    set HIP_VISIBLE_DEVICES=1
    <the ROCm venv>\\python training\\metrics\\exact_copies_20261219\\one_group_old_new.py --run <the teaching's folder> --games-run <the simple loop's folder> --rounds 609 1027 --out <a new folder>

The run must be stopped first (a STOP file in its directory, and its tool
gone). Nothing is written in the run's directory, and nothing is read from
the pinned worktree: the code is this checkout's, which must not lie
under --pinned-root. It does not start while the machine's user's
programs hold the card, and ends if they take it. It holds the machine
awake while it lives. README.md beside it holds the decision rule, and
what follows a fault.

While the takes run, the file OPEN stands in the out folder; an ordinary
end removes it. A fault replaces it with FAULT, whose text is the one
LAUNCH_WAIT takes in the run's folder before the teaching goes on (the
session writes it there: this program does not). OPEN left standing with
no check alive means the check was killed or the machine went down.

It prints ADOPT, OPEN or DO NOT ADOPT. Exit status: 0 read (out/result.json),
2 not run, refused or stopped for the user's programs, 5 a fault: a take
failed or was cut, or a display reset or a start of the display driver
happened (a driver count that could not be read is no start).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WAIT_CAUSE = REPO / "training" / "metrics" / "wait_cause_20261216"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(WAIT_CAUSE))

from scripts.gpu_yield import GpuYield, tree_pids  # noqa: E402
from scripts.local_machine import (ToolStopped, display_driver_starts_since, display_resets_since,  # noqa: E402
                                   keep_awake, require_visible_gpu, run_tool)
from same_group_again import compare  # noqa: E402
from two_steps_both_ways import OTHERS_MB, tools_alive  # noqa: E402

TOOL = "training/metrics/exact_copies_20261219/one_group_old_new.py"
ORDER = ("old", "new", "old", "old", "new")
# A take is one group's pass: about 0.44 s a time step with the wait at each launch and the layers together (the
# run's log.jsonl, steps 1,813 to 2,504, median: fp16_weights_20261218), so at most 88 s at this many time steps,
# and the five takes about 7.3 card-minutes, with the loading about 10.
MAX_TIME_STEPS = 200
CUT_MIN = 15.0                    # the five takes at most, and the loading
# What the card does not repeat by itself in one way, and the most float32 spacings between two takes it was
# read at: the one token row every position reads (training/metrics/wait_cause_20261216/README.md,
# same_group_again.py: about 30 of its 1,024 elements, at most 32 spacings, in three takes against a first).
UNREPEATED_ULPS = {"encoder.end_turn_token": 32.0}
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


def replay_ahead(loader, files) -> float:
    """Every game in `files` replayed and held before the takes: the group's
    and the following group's, which `group_gradients` hands to the replay's
    processes at each take without waiting for them. So no take runs beside
    a replay. The seconds it took."""
    t0 = time.perf_counter()
    loader.prefetch(files)
    for f in sorted(files):
        loader.game(f)
    return time.perf_counter() - t0


def worker(a: argparse.Namespace) -> int:
    if os.environ.get("AMD_SERIALIZE_KERNEL") != "3":
        print("refused: AMD_SERIALIZE_KERNEL is not 3 (every launch is to be waited for)", flush=True)
        return 2
    if a.device != "cpu" and "torch" in sys.modules:
        print("refused: torch was loaded before the wait was checked", flush=True)
        return 2
    import torch

    from helpers.copy_forms import old_forms
    from tools.pg_game_pass import GamePassConfig
    from tools.pg_loss_scale import LossScale
    from tools.pg_pass import network_of
    from tools.pg_teach import TeachPass, card_memory, round_games

    forms = old_forms()
    new_forms = {key: getattr(*key) for key in forms}

    def use(way: str) -> Dict[str, str]:
        """The forms of `way` in place; the module each comes from."""
        for (module, name), form in (forms if way == "old" else new_forms).items():
            setattr(module, name, form)
        return {f"{module.__name__}.{name}": getattr(module, name).__module__ for module, name in forms}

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
    order = order[c["probe_games"]:]
    games = order[chunk * c["chunk_games"]:(chunk + 1) * c["chunk_games"]]
    config = GamePassConfig(streams=c["streams"], group_decisions=c["group_decisions"], slots=c["slots"],
                            workers=a.workers, fp16=c["fp16"], packed=c["packed"], verify=True, recompute=True,
                            recompute_layers_from=0)
    p = TeachPass((encoder, model), {g: records[g] for g in games}, {g: players[g] for g in games}, device,
                  config, f"{c['seed']}:{chunk}")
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
        ahead = {g.file for g in p.groups[group]} | {g.file for g in following}
        replayed_s = replay_ahead(p.loader, ahead)
        print(json.dumps({"state_step": int(state["step"]), "chunk": chunk, "group": group,
                          "time_steps": time_steps(group), "groups": len(p.groups), "loss_scale": scale,
                          "games_replayed_before_the_takes": len(ahead), "replay_seconds": replayed_s,
                          "hip": torch.version.hip, "device": a.device}), flush=True)
        firsts: Dict[str, Dict] = {}
        for take, way in enumerate(ORDER, start=1):
            live = use(way)
            if p.loss_scale is not None and scale is not None:
                p.loss_scale.scale = p.loss_scale.smallest = scale       # the same scale at each take
                p.loss_scale.finite_run = 0
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            gradients = p.group_gradients(group)
            k, sides, grad, r, seconds = next(gradients)
            host = {n: g.to("cpu", torch.float32) for n, g in grad.items()}
            del grad
            gradients.close()
            reading = card_memory() if device.type == "cuda" else None
            sums = [float(x) for x in r["sums"]]
            row = {"take": take, "way": way, "forms": live, "chunk": chunk, "group": k, "game_sides": len(sides),
                   "decisions": int(r["decisions"]), "time_steps": int(r["steps"]), "loss": r["loss"],
                   "loss_hex": _hex(r["loss"]), "sums": sums, "sums_hex": [_hex(x) for x in sums],
                   "scale": r["scale"], "finite": r["finite"], "seconds": seconds,
                   "others_mb": None if reading is None else reading[0],
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            del r
            for other, first in firsts.items():
                row[f"against_the_first_{other}"] = {**compare(first, host), "bits_differ": bits_differ(first, host)}
            firsts.setdefault(way, host)
            del host
            with open(a.out / "takes.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row)[:1200], flush=True)
    finally:
        use("new")
        p.loader.close()
    return 0


def _differing(c: Dict) -> Dict[str, float]:
    """One comparison's parameters that differ in any bit, each with its
    largest difference in float32 spacings (0 where only a zero's sign
    differs)."""
    out = {n: 0.0 for n in c["bits_differ"]}
    for d in c["parameters"]:
        out[d["parameter"]] = max(out.get(d["parameter"], 0.0), d["largest_ulps"])
    return out


def decide(rows: List[Dict]) -> Dict:
    """The decision rule of README.md on the five takes' rows."""
    if [r["way"] for r in rows] != list(ORDER):
        raise ValueError(f"the takes ran {[r['way'] for r in rows]}, not {list(ORDER)}")
    # The parameters that differ in any bit in any comparison; and per parameter, its widest difference in float32
    # spacings against the first take (an old one): in the old way's two later takes, what the card does not repeat
    # by itself, and in the new way's two, so that like is weighed against like.
    anywhere: set = set()
    against_first: Dict[str, Dict[str, float]] = {"old": {}, "new": {}}
    for r in rows:
        for key, c in r.items():
            if not key.startswith("against_the_first_"):
                continue
            differ = _differing(c)
            anywhere |= set(differ)
            if key == "against_the_first_old":
                held = against_first[r["way"]]
                for n, u in differ.items():
                    held[n] = max(held.get(n, 0.0), u)
    card, new = against_first["old"], against_first["new"]
    # A parameter the old way repeats to the bit must not differ in any bit anywhere. One it does not repeat, and the
    # token row, may differ in the new way's takes as much as in the old way's (the token row: or as much as it was
    # read to before, UNREPEATED_ULPS). Past that is open, not failed: chance most likely, since a change in the
    # arithmetic would show in the gradients the card repeats.
    unlike = sorted(n for n in anywhere if n not in card and n not in UNREPEATED_ULPS)
    past = sorted(n for n, u in new.items()
                  if (n in card or n in UNREPEATED_ULPS) and u > max(card.get(n, 0.0), UNREPEATED_ULPS.get(n, 0.0)))
    readings = {w: {(r["loss_hex"], tuple(r["sums_hex"])) for r in rows if r["way"] == w} for w in ("old", "new")}
    repeated = all(len(v) == 1 for v in readings.values())
    same = repeated and readings["old"] == readings["new"]
    exact = "no" if unlike or not same else "open" if past else "yes"
    timed = rows[1:]                                     # the first take warms the process
    seconds = {w: [r["seconds"] for r in timed if r["way"] == w] for w in ("old", "new")}
    mean = {w: sum(v) / len(v) for w, v in seconds.items()}
    # Faster or slower only by more than the two takes of one way differ.
    noise = max(max(v) - min(v) for v in seconds.values())
    gap = mean["old"] - mean["new"]
    speed = "faster" if gap > noise else "slower" if -gap > noise else "not resolved"
    if exact == "no":
        decision = "DO NOT ADOPT"
    elif exact == "yes" and speed == "faster":
        decision = "ADOPT"
    else:
        decision = "OPEN"
    return {"decision": decision, "exact": exact, "speed": speed,
            "differ_where_the_old_way_repeats": unlike, "past_the_old_ways_spread": past,
            "not_repeated_by_the_old_way": card, "new_against_the_first_take": new,
            "differ_in_any_take": sorted(anywhere),
            "loss_and_sums_repeated_within_each_way": repeated, "loss_and_sums_the_same": same,
            "seconds": seconds, "seconds_old": mean["old"], "seconds_new": mean["new"],
            "seconds_within_a_way": noise, "time_saved": 1.0 - mean["new"] / mean["old"]}


def _refusal(a: argparse.Namespace) -> Optional[str]:
    """Why the check must not start, or None."""
    if _inside(REPO, a.pinned_root):
        return f"this checkout ({REPO}) lies under {a.pinned_root}: run it from a checkout of the branch"
    if _inside(a.out, a.run) or _inside(a.out, a.pinned_root):
        return f"{a.out} lies in the run's folder or under {a.pinned_root}: a folder of its own"
    if not (a.run / "STOP").exists() or tools_alive():
        return "the run is not stopped: a STOP file in its directory first, and its tool gone"
    if a.out.exists() and any(a.out.iterdir()):
        return f"{a.out} is not empty"
    return None


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="the teaching's directory (read only)")
    ap.add_argument("--games-run", type=Path, required=True, help="the simple-loop run whose rounds hold the games")
    ap.add_argument("--rounds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    ap.add_argument("--chunk", type=int, default=None, help="default: the state's, the group the teaching takes next")
    ap.add_argument("--group", type=int, default=None)
    ap.add_argument("--workers", type=int, default=3, help="replay processes")
    ap.add_argument("--out", type=Path, required=True, help="a new folder")
    ap.add_argument("--pinned-root", type=Path, default=PINNED_ROOT,
                    help="the pinned worktrees' folder, which the code must not be read from")
    ap.add_argument("--device", default="cuda", help="cpu only for the tests")
    ap.add_argument("--part", choices=("paired",), help="(the program's own second process)")
    a = ap.parse_args(argv)
    if a.part:
        return worker(a)
    why = _refusal(a)
    if why:
        print(why)
        return 2
    if a.device != "cpu":
        try:
            require_visible_gpu()
        except SystemExit as e:
            print(e)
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
    t0 = time.time()
    cmd = [TOOL, "--part", "paired", "--run", str(a.run), "--games-run", str(a.games_run), "--rounds",
           str(a.rounds[0]), str(a.rounds[1]), "--workers", str(a.workers), "--out", str(a.out),
           "--pinned-root", str(a.pinned_root), "--device", a.device]
    cmd += ["--chunk", str(a.chunk)] if a.chunk is not None else []
    cmd += ["--group", str(a.group)] if a.group is not None else []
    opened = a.out / "OPEN"
    opened.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} the takes run on the card. Left standing with no "
                      f"check alive: the check was killed or the machine went down, a fault (README.md, 'After a "
                      f"fault')\n", encoding="utf-8")
    stopped = None
    try:
        rc = run_tool(a.out, "paired", cmd, "takes.log", CUT_MIN, sys.executable, poll=theirs, poll_s=30.0,
                      cwd=REPO, serialize=True)
    except ToolStopped as e:
        rc, stopped = None, str(e)
    resets, starts = display_resets_since(t0), display_driver_starts_since(t0)
    # A reset count that could not be read stops a run (RESET_CHECK_TIMED_OUT, nonzero); a driver count that could
    # not be read is no start (DRIVER_CHECK_FAILED, -1: scripts/local_machine.py).
    if resets or starts > 0 or (stopped is None and rc not in (0, 2)):
        end = (f"{'stopped (' + stopped + ')' if stopped else f'exit status {rc}'}, display resets {resets}, "
               f"display driver starts {starts}")
        (a.out / "FAULT").write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} the card check of fix/exact-no-copies "
                                     f"({TOOL}, out {a.out}) ended in a fault: {end}\n", encoding="utf-8")
        opened.unlink()
        print(f"FAULT: the takes ended {end}. Leave the run's STOP file standing, write LAUNCH_WAIT in {a.run} "
              f"with the text of {a.out / 'FAULT'} before the teaching goes on, and tell the run's session "
              f"(README.md, 'After a fault')")
        return 5
    if stopped is not None or rc == 2:
        opened.unlink()
        print(f"stopped ({stopped})" if stopped is not None else "not run (takes.log)")
        return 2
    rows = [json.loads(line) for line in (a.out / "takes.jsonl").read_text(encoding="utf-8").splitlines()]
    try:
        decision = decide(rows)
    except ValueError as e:
        opened.unlink()
        print(f"not read: {e}")
        return 2
    driver = starts if starts >= 0 else "not read"
    result = {"decision": decision, "display_resets": resets, "display_driver_starts": driver, "takes": rows}
    (a.out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    opened.unlink()
    d = decision
    print(f"exact: {d['exact']} (loss and sums the same: {d['loss_and_sums_the_same']}; differ where the old way "
          f"repeats: {d['differ_where_the_old_way_repeats'] or 'none'}; past the old way's spread: "
          f"{d['past_the_old_ways_spread'] or 'none'}; not repeated by the old way: "
          f"{d['not_repeated_by_the_old_way'] or 'none'})")
    print(f"speed: {d['speed']}: seconds a take old {d['seconds']['old']}, new {d['seconds']['new']} "
          f"({100 * d['time_saved']:+.2f}% saved, takes of one way within {d['seconds_within_a_way']:.2f} s)")
    if driver == "not read":
        print("the starts of the display driver could not be read (no start is taken for one)")
    print(d["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
