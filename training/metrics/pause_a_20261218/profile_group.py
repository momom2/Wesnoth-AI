"""profile_group.py: part (a) of pause A (README.md): one fixed group of
the teaching differentiated in the run's own mode, from the run's saved
state, with the run's code. Run by run_pause_a.py on the ROCm venv; it
refuses to run in another mode than the one asked.

The group is the one the profile of 2026-12-15 timed (group 2 of chunk 75:
4 game-sides, 702 decisions, 178 time steps; docs/large_network_prereg_20261204.md,
"2026-12-15, 08:57 to 10:38"), dealt as the teaching deals it (tools/pg_teach.py:
the games shuffled by the run's seed, the probe's games left out, the
chunk's groups in their shuffled order), its layers kept together as the
run keeps them while the other programs hold under 3,400 MB. The code is
imported from --code, the run's pinned worktree, and nothing is written
there (no bytecode). Nothing is applied between two takes.

    --mode timing   --takes 2: per time step, the wall time of its forward
                    and of its recomputation with its backward (stamps at
                    each call of the pass's step, no wait added), and the
                    calls of wesnoth_ai/host_copy.py's to_device with their
                    bytes and the time spent in them, which holds the two
                    waits for the card each one makes;
    --mode counts   --takes 1, under the runtime's API log (the runner sets
                    AMD_LOG_*): the same, and a marker call into the HIP
                    runtime at each of those points, so that amd_api_log.py
                    can cut the log into time steps (markers.json). A small
                    probe of torch.profiler's device activity after the
                    take.

Each take writes a row to <out>/takes.jsonl: the group, its decisions and
time steps, its seconds (the pass's own clock, which waits for the card
at both ends), its loss, loss scale and finiteness, the gradient's sum of
absolute values, epoch times of its start and end (for Windows' busy
share, read by the runner), the stamps and the copies by segment.

Exit status: 0 measured; 2 not run (the mode's environment is not the one
asked, or the inputs are not the run's).
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

EXPECTED_GROUP = {"game_sides": 4, "decisions": 702}      # the 2026-12-15 profile's (log.jsonl, step 2,206)
LOG_SETTINGS = ("AMD_LOG_LEVEL", "AMD_LOG_MASK", "AMD_LOG_LEVEL_FILE")


def warm_products(device) -> None:
    """A float16 product under autocast and its backward on `device`: the
    BLAS library's start (its handle, its own calls into the runtime) is
    made before any marker, as in the run, where it is made at its first
    step."""
    import torch
    x = torch.ones(64, 64, device=device, requires_grad=True)
    with torch.autocast(device.type, dtype=torch.float16):
        y = (x @ x).float().sum()
    y.backward()


class Stamps:
    """Where the take stands (`label`), the stamps of the points it passed
    and the host copies made in each segment. `marker` is called at each
    point (the counting take's call into the runtime); None in the timing
    take, which adds no call."""

    def __init__(self, marker: Optional[Callable[[], None]] = None):
        self.marker = marker
        self.label = "before"
        self.labels: List[str] = []                   # every point passed, in order
        self.stamps: List[Tuple[str, int]] = []       # (label, perf_counter_ns)
        self.copies: Dict[str, List[int]] = {}        # label -> [calls, bytes, ns inside]
        self.attempt = 0
        self.phase = "f"
        self.forward = self.recomputed = 0

    def mark(self, label: str) -> None:
        if self.marker is not None:
            self.marker()
        self.label = label
        self.labels.append(label)
        self.stamps.append((label, time.perf_counter_ns()))

    def forward_begins(self) -> None:
        self.attempt += 1
        self.phase, self.forward, self.recomputed = "f", 0, 0

    def step(self) -> None:
        if self.phase == "f":
            self.mark(f"{self.attempt}:f{self.forward}")
            self.forward += 1
        else:
            self.mark(f"{self.attempt}:r{self.recomputed}")
            self.recomputed += 1

    def copied(self, nbytes: int, ns: int) -> None:
        c = self.copies.setdefault(self.label, [0, 0, 0])
        c[0] += 1
        c[1] += nbytes
        c[2] += ns

    def take_rows(self) -> Dict:
        """The stamps since the last `start`, as offsets in seconds from it,
        and the copies by segment."""
        start = max(i for i, (label, _) in enumerate(self.stamps) if label == "start")
        t0 = self.stamps[start][1]
        return {"stamps": [[label, (ns - t0) / 1e9] for label, ns in self.stamps[start:]],
                "copies": {k: v for k, v in self.copies.items()}}


def hip_marker() -> Tuple[str, Optional[int], Callable[[], None]]:
    """A call into the HIP runtime torch has loaded (hipRuntimeGetVersion),
    with a pointer of its own that the log prints, so that rocBLAS's or
    torch's own calls of it are told apart: its name, that pointer and the
    call. torch's hipMemGetInfo, with no pointer of its own, where the
    runtime cannot be reached through ctypes."""
    import torch
    names = ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"]
    names += sorted(glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "_rocm_sdk_core", "bin",
                                           "amdhip64*.dll")))
    for name in names:
        try:
            lib = ctypes.CDLL(name)          # a module already loaded is handed back, not loaded twice
            fn = lib.hipRuntimeGetVersion
        except (OSError, AttributeError):
            continue
        fn.argtypes = [ctypes.POINTER(ctypes.c_int)]
        fn.restype = ctypes.c_int
        version = ctypes.c_int(0)

        def call(fn=fn, version=version) -> None:
            fn(ctypes.byref(version))
        return "hipRuntimeGetVersion", ctypes.addressof(version), call
    device = torch.device("cuda")
    return "hipMemGetInfo", None, lambda: torch.cuda.mem_get_info(device)


def instrument(stamps: Stamps) -> None:
    """The pass's step, its forward and the host copies, wrapped to tell
    `stamps` (module docstring). Only this process's modules change."""
    import tools.pg_game_pass as pass_module
    import wesnoth_ai.host_copy as host_copy

    real_step, real_forward = pass_module.GamePass._step, pass_module.GamePass._forward_group

    def step(self, *args, **kwargs):
        stamps.step()
        return real_step(self, *args, **kwargs)

    def forward_group(self, group):
        stamps.forward_begins()
        try:
            return real_forward(self, group)
        finally:
            stamps.phase = "r"

    pass_module.GamePass._step = step
    pass_module.GamePass._forward_group = forward_group
    real_copy = host_copy.to_device

    def to_device(host, device, pin=True):
        t = time.perf_counter_ns()
        try:
            return real_copy(host, device, pin)
        finally:
            stamps.copied(host.numel() * host.element_size(), time.perf_counter_ns() - t)

    for name, module in list(sys.modules.items()):
        if (name.startswith("wesnoth_ai") or name.startswith("tools")) and module is not None \
                and module.__dict__.get("to_device") is real_copy:
            module.to_device = to_device


def profiler_probe() -> Dict:
    """Whether torch.profiler sees the card's work on this build: a fill, a
    copy each way and a product under it, and the events it records on
    the device (the build's own text says "roctracer isn't available on
    Windows")."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    from wesnoth_ai.host_copy import to_device
    out: Dict = {"supported": [str(a) for a in torch.profiler.supported_activities()]}
    device = torch.device("cuda")
    try:
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA]
                                         if ProfilerActivity.CUDA in torch.profiler.supported_activities() else [])
        with profile(activities=acts) as prof:
            x = torch.ones(4096, device=device)
            y = to_device(torch.arange(4096, dtype=torch.float32), device)
            z = (x[:64, None] * y[None, :64]).sum()
            float(z.cpu())
            torch.cuda.synchronize(device)
        events = prof.events()
        device_events = [e for e in events if str(getattr(e, "device_type", "")).endswith("CUDA")]
        out.update({"events": len(events), "device_events": len(device_events),
                    "device_names": sorted({e.name for e in device_events})[:20]})
    except Exception as e:  # noqa: BLE001 - a probe: what failed is the reading
        out["error"] = repr(e)
    return out


def worker(a: argparse.Namespace) -> int:
    code = Path(a.code).resolve()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(code))
    sys.path.insert(1, str(code / "tools"))
    serialize = os.environ.get("AMD_SERIALIZE_KERNEL")
    copies = os.environ.get("AMD_SERIALIZE_COPY")
    if serialize or copies != "3":
        print(f"not the run's mode: AMD_SERIALIZE_KERNEL={serialize!r}, AMD_SERIALIZE_COPY={copies!r} (wanted none "
              f"and '3')", flush=True)
        return 2
    if a.mode == "counts" and not os.environ.get("AMD_LOG_LEVEL"):
        print("the counting take runs under the runtime's API log: AMD_LOG_LEVEL is not set", flush=True)
        return 2
    import torch

    import tools.pg_teach as pg_teach
    from tools.pg_game_pass import GamePassConfig
    from tools.pg_loss_scale import LossScale
    from tools.pg_pass import network_of
    from tools.pg_teach import TeachPass, round_games
    if not Path(pg_teach.__file__).resolve().is_relative_to(code):
        print(f"the teaching's code came from {pg_teach.__file__}, not {code}", flush=True)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    head: Dict = {"mode": a.mode, "code": str(code), "torch": torch.__version__, "hip": torch.version.hip,
                  "env": {k: v for k, v in os.environ.items() if k.startswith(("AMD_", "HIP_", "PAL_"))}}
    t = time.perf_counter()
    c = json.loads(Path(a.config).read_text(encoding="utf-8"))
    state = torch.load(a.state, map_location="cpu", weights_only=True)
    device = torch.device("cuda")
    encoder, model = network_of(state["checkpoint"], device)
    warm_products(device)                             # rocBLAS starts here, not inside the take
    torch.cuda.synchronize(device)
    # The runtime has read its settings. The replay processes spawned from
    # here on get none of the log's: they never use the card, and one that
    # opened the log's file would write over this process's lines.
    head["log_settings"] = {k: os.environ.pop(k) for k in LOG_SETTINGS if k in os.environ}
    records, players = round_games(a.games_run, *a.rounds)
    if len(records) != c["games"]:
        print(f"{len(records)} games where the teaching holds {c['games']}", flush=True)
        return 2
    order = sorted(records)
    random.Random(c["seed"]).shuffle(order)
    order = order[c["probe_games"]:]
    games = order[a.chunk * c["chunk_games"]:(a.chunk + 1) * c["chunk_games"]]
    config = GamePassConfig(streams=c["streams"], group_decisions=c["group_decisions"], slots=c["slots"],
                            workers=a.workers, fp16=c["fp16"], packed=c["packed"], verify=True,
                            recompute_layers_from=0)
    p = TeachPass((encoder, model), {g: records[g] for g in games}, {g: players[g] for g in games}, device,
                  config, f"{c['seed']}:{a.chunk}")
    scale = float(state["loss_scale"])
    p.loss_scale = LossScale()
    p.keep_layers_together(True)
    group = p.groups[a.group]
    decisions = sum(p.lengths[g] for g in group)
    head.update({"state_step": int(state["step"]), "loss_scale": scale, "chunk": a.chunk, "group": a.group,
                 "groups_in_chunk": len(p.groups), "game_sides": len(group), "decisions": decisions,
                 "the_2026_12_15_group": {"game_sides": len(group), "decisions": decisions} == EXPECTED_GROUP,
                 "load_seconds": time.perf_counter() - t})
    del state
    t = time.perf_counter()
    p.loader.prefetch({g.file for g in group})
    for g in group:                                   # replayed before the take: its clock reads the card's work
        p.loader.side(g.file, g.side)
    head["replay_seconds"] = time.perf_counter() - t
    marker_name, marker_arg, marker = hip_marker() if a.mode == "counts" else (None, None, None)
    head.update({"marker": marker_name, "marker_arg": marker_arg})
    stamps = Stamps(marker)
    instrument(stamps)
    if marker is not None:
        stamps.mark("init")                           # the first marker: the runtime answers through ctypes
    (a.out / "head.json").write_text(json.dumps(head, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(head), flush=True)
    try:
        for take in range(1, a.takes + 1):
            p.loss_scale.scale = p.loss_scale.smallest = scale       # the same scale at each take
            p.loss_scale.finite_run = 0
            gradients = p.group_gradients(a.group)
            epoch_start = time.time()
            stamps.mark("start")
            k, grp, grad, r, seconds = next(gradients)
            stamps.mark("end")
            epoch_end = time.time()
            gradients.close()
            sum_abs = float(torch.stack([g.double().abs().sum() for g in grad.values()]).sum().cpu())
            del grad
            row = {"take": take, "mode": a.mode, "group": k, "game_sides": len(grp), "decisions": int(r["decisions"]),
                   "time_steps": int(r["steps"]), "seconds": seconds, "loss": r["loss"], "scale": r["scale"],
                   "finite": r["finite"], "attempts": stamps.attempt, "grad_sum_abs": sum_abs,
                   "epoch_start": epoch_start, "epoch_end": epoch_end,
                   "peak_allocated_mb": torch.cuda.max_memory_allocated(device) / 2 ** 20,
                   "peak_reserved_mb": torch.cuda.max_memory_reserved(device) / 2 ** 20, **stamps.take_rows()}
            stamps.attempt, stamps.copies = 0, {}
            with open(a.out / "takes.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps({k: v for k, v in row.items() if k not in ("stamps", "copies")}), flush=True)
            if marker is not None:
                (a.out / "markers.json").write_text(json.dumps({"marker": marker_name, "marker_arg": marker_arg,
                                                                "labels": stamps.labels}) + "\n",
                                                    encoding="utf-8")
    finally:
        p.loader.close()
    if a.mode == "counts":
        probe = profiler_probe()
        (a.out / "profiler_probe.json").write_text(json.dumps(probe, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(probe), flush=True)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("timing", "counts"), required=True)
    ap.add_argument("--wait-copies-only", action="store_true",
                    help="(read by the runner's tool_env, which sets the run's mode; checked here)")
    ap.add_argument("--code", type=Path, required=True, help="the run's code (its pinned worktree), read only")
    ap.add_argument("--state", type=Path, required=True, help="a copy of the run's state.pt")
    ap.add_argument("--config", type=Path, required=True, help="a copy of the run's config.json")
    ap.add_argument("--games-run", type=Path, required=True, help="the simple-loop run whose rounds hold the games")
    ap.add_argument("--rounds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--group", type=int, required=True)
    ap.add_argument("--takes", type=int, default=1)
    ap.add_argument("--workers", type=int, default=3, help="replay processes (the run's)")
    ap.add_argument("--out", type=Path, required=True)
    return worker(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
