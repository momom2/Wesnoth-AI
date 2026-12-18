"""dq_bins.py: the dq kernel's distance bins with their rows padded, read on
one group of the teaching (plan R5 of the audit of 2026-12-18; branch
fix/dq-bins-padding).

The dq kernel with the distance term (wesnoth_ai/hip_attention_grad.py,
`attn_bwd_dq`) sums the table's gradient in bins of shared memory, a row of
them a thread: 64 floats at --old-ref, 65 now, and 67 in a layout that
exists only here (README, "What changed" and "The banks on a real group").

  build  On the CPU, beside the run (it sets itself at Idle priority, and
         torch on 4 threads). One step's group of the teaching (--step: its
         chunk and group in log.jsonl; default the last step), rebuilt from
         the stored games as tools/pg_teach.py builds it, and the places and
         offsets of every time step's tokens as the packed trunk lays them out
         (WesnothModel._forward_embedded_packed): <out>/group.npz. From the
         places alone, the banks of the bins' read-modify-writes under each
         layout: <out>/banks.json.

  card   On the RX 6600, in a registered pause: the run stopped (a STOP
         file in --run and its programs gone). Every condition of the
         README's decision rule, in order: same_code.py (no GPU); the
         kernels' tests, every launch waited for (a failure ends the check
         there); then the dq kernel with the term compiled at each layout
         (--old-ref's template, the checked-out one, and the checked-out one
         with rows of 67), its resources, the checked-out backward's
         self-test, and over the group's time steps dq, D and the table's
         gradient compared bit for bit with the old kernel's and each kernel
         timed --repeats times (`measure`). Nothing is written in --run.
         <out>/result.json holds every condition and the verdict,
         `adopt_new`.

    .venv/Scripts/python dq_bins.py build --run <the teaching's folder> \
        --games-run <the simple loop's folder> --rounds 609 1027 --network <a checkpoint of the network> \
        --step 3880 --out <a folder>
    set HIP_VISIBLE_DEVICES=1
    <the ROCm venv>/python dq_bins.py card --run <the teaching's folder> --group-dir <build's folder> \
        --out <a new folder>

The timing's launches wait for nothing but the copies, as the teaching's
do (AMD_SERIALIZE_COPY=3, departure 11), unless LAUNCH_WAIT stands in
--run: then every launch waits, and the times carry the waits.

Exit status of card: 0 every condition read (the verdict in result.json,
either way); 2 not run, or stopped for the user's programs; 3 the launch
bound stopped the timing (not a fault: no verdict); 4 the kernels' tests
failed (rejected, the timing not run); 5 a part failed or a display reset
happened.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import random
import subprocess
import sys
import sysconfig
import time
import types
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

TOOL = "training/metrics/dq_bins_20261218/dq_bins.py"
OLD_REF = "1b4a86c5"            # the commit fix/dq-bins-padding was cut from: rows of DIST_ENTRIES floats
# The bins' row length (floats) of each layout: thread t's bin e is word
# ROW * t + e. "new" is the checked-out kernel's. Below, each layout's
# declaration of the bins in the kernel's source.
ROWS = {"old": 64, "new": 65, "pad3": 67}
OLD_DECLARATION = "Bn[DIST ? NT : 1][DIST ? DIST_ENTRIES : 1]"
NEW_DECLARATION = "Bn[DIST ? NT : 1][DIST ? DIST_ENTRIES + 1 : 1]"
PAD3_DECLARATION = "Bn[DIST ? NT : 1][DIST ? DIST_ENTRIES + 3 : 1]"
NT = 32                         # threads a block, one wave32 (the kernels' _NT)
BANKS = 32                      # the LDS's banks of 4 bytes on RDNA2
SHARED_SIZE_BYTES = 1           # hipFunction_attribute's HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES (hip/driver_types.h)
LAUNCH_WAIT = "LAUNCH_WAIT"     # scripts/teach_legs_local.py: while it stands, the run's launches wait
SEED = 20261218
BOUND_EXIT = 3                  # the timing stopped at --bound-ms (the module docstring's exit statuses)
SAME_CODE = "training/metrics/large_network_20261204/same_code.py"
HIP_TESTS = ("tests/test_hip_kernels.py", "tests/test_hip_distance.py")
PYTEST_LOCKED = Path.home() / "wesnoth_runs" / "tools" / "pytest_locked.py"     # the machine's one pytest lock
# The teaching's head size and heads (1024 wide, 16 heads), and the simple
# loop's (384 wide, 12 heads).
SHAPES = ("64x16", "32x12")


# ---------------------------------------------------------------------------
# build: a group's places, and the bins' banks on them
# ---------------------------------------------------------------------------

def teaching_group(a: argparse.Namespace):
    """(the step's line of log.jsonl, the teaching's config, its group's
    game-sides' positions in play order, the encoder)."""
    import torch

    from tools.pg_game_pass import GamePassConfig
    from tools.pg_pass import load_network
    from tools.pg_teach import TeachPass, _rows, games_digest, round_games

    c = json.loads((a.run / "config.json").read_text(encoding="utf-8"))
    rows = _rows(a.run / "log.jsonl")
    step = int(rows[-1]["step"]) if a.step is None else a.step
    row = next((r for r in rows if int(r["step"]) == step), None)
    if row is None:
        raise SystemExit(f"step {step} is not in {a.run / 'log.jsonl'}")
    records, players = round_games(a.games_run, *a.rounds)
    if len(records) != c["games"] or games_digest(players) != c["games_digest"]:
        raise SystemExit("these rounds' games are not the teaching's (config.json's count and digest)")
    order = sorted(records)
    random.Random(c["seed"]).shuffle(order)
    order = order[c["probe_games"]:]
    chunk = int(row["chunk"])
    games = order[chunk * c["chunk_games"]:(chunk + 1) * c["chunk_games"]]
    cpu = torch.device("cpu")
    encoder, model = load_network(a.network, cpu)
    if not model.attention_distance:
        raise SystemExit(f"{a.network}: a network without the distance term")
    config = GamePassConfig(streams=c["streams"], group_decisions=c["group_decisions"], slots=c["slots"],
                            workers=0, packed=True)
    p = TeachPass((encoder, model), {g: records[g] for g in games}, {g: players[g] for g in games}, cpu, config,
                  f"{c['seed']}:{chunk}")
    try:
        sides = [p.loader.side(g.file, g.side) for g in p.groups[int(row["group"])]]
    finally:
        p.loader.close()
    lengths = [len(s) for s in sides]
    if sum(lengths) != int(row["decisions"]) or max(lengths) != int(row["time_steps"]):
        raise SystemExit(f"step {step}'s group rebuilt with {sum(lengths)} decisions over {max(lengths)} time "
                         f"steps; log.jsonl has {row['decisions']} over {row['time_steps']}")
    return row, c, sides, encoder


def time_step_places(encoder, raws: Sequence, slots: int) -> Tuple[np.ndarray, np.ndarray]:
    """(the packed tokens' places, int32 [total]; the segments' lengths) of
    one time step, as WesnothModel._forward_embedded_packed builds them:
    each row's hexes, units, recruit rows and sightings, then its `slots`
    memory tokens, its global token and the end_turn token, which stand
    nowhere."""
    import torch

    from wesnoth_ai.attention_distance import NO_PLACE_CODE, stream_places
    from wesnoth_ai.model_output import ActorKind, TokenKind
    from wesnoth_ai.packed_trunk import build_packed_layout
    from wesnoth_ai.padded_streams import stream_widths

    staged = encoder.stage_raws(list(raws), device=torch.device("cpu"))
    sizes, sightings = staged.sizes, staged.sighting_counts
    B = len(sizes)
    H_max, U_max, R_max, S_max, _ = stream_widths(sizes, sightings)
    n_rows = sum(u + r + h for u, r, h in sizes) + sum(sightings or ()) + B * slots + B + 1
    codes = stream_places(staged.views, sizes, sightings, n_rows).numpy()
    layout = build_packed_layout(sizes, H_max, U_max, R_max, TokenKind, ActorKind, source="streams",
                                 sightings=sightings, memory=[slots] * B, S_max=S_max, K_max=slots)
    places = np.ascontiguousarray(codes[layout.src], dtype=np.int32)
    cu = layout.cu_seqlens
    for b in range(B):
        if not (places[cu[b + 1] - slots - 2:cu[b + 1]] == NO_PLACE_CODE).all():
            raise RuntimeError(f"a segment's last {slots + 2} tokens are not its memory, global and end_turn")
    return places, np.diff(cu).astype(np.int32)


def wave_entries(codes: np.ndarray) -> np.ndarray:
    """The entries the lanes of a wave bin into at each read-modify-write of
    one segment's dq blocks: [accesses, NT]. A wave's lanes hold NT
    consecutive query rows (head size 64: a block's rows; 32: each half of
    them), and at each key of each tile of _DQ_BK keys every lane bins one
    pair; a row or a key past the segment bins into the nowhere entry, as
    the kernel computes it."""
    import torch

    from wesnoth_ai.attention_distance import NO_PLACE, pair_entries
    from wesnoth_ai.hip_attention_grad import _DQ_BK

    n = len(codes)
    rows, keys = -(-n // NT) * NT, -(-n // _DQ_BK) * _DQ_BK
    full = np.full((rows, keys), NO_PLACE, dtype=np.int64)
    full[:n, :n] = pair_entries(torch.from_numpy(codes)).numpy()
    return full.reshape(rows // NT, NT, keys).transpose(0, 2, 1).reshape(-1, NT)


def most_on_one_bank(entries: np.ndarray, row: int) -> np.ndarray:
    """[accesses]: the most lanes of an access in one bank, with rows of
    `row` floats: the access's cycles in the LDS (no two lanes share a
    word)."""
    n = entries.shape[0]
    banks = (np.arange(NT)[None, :] * row + entries) % BANKS
    counts = np.bincount((np.arange(n)[:, None] * BANKS + banks).ravel(), minlength=n * BANKS)
    return counts.reshape(n, BANKS).max(axis=1)


def bank_readings(places: np.ndarray, lengths: np.ndarray) -> Dict:
    """Over every segment's accesses, per layout: the mean of
    `most_on_one_bank` and the shares of accesses at 1 lane and at NT lanes
    in one bank; and the share of lanes in the nowhere entry."""
    from wesnoth_ai.attention_distance import NO_PLACE

    sums = {name: np.zeros(3) for name in ROWS}
    accesses = nowhere = 0
    starts = np.concatenate([[0], np.cumsum(lengths)])
    for lo, hi in zip(starts[:-1], starts[1:]):
        e = wave_entries(places[lo:hi])
        accesses += e.shape[0]
        nowhere += int((e == NO_PLACE).sum())
        for name, row in ROWS.items():
            m = most_on_one_bank(e, row)
            sums[name] += (m.sum(), (m == 1).sum(), (m == NT).sum())
    out = {f"{name} (rows of {ROWS[name]})": {"mean_lanes_in_one_bank": s[0] / accesses,
                                              "share_conflict_free": s[1] / accesses,
                                              f"share_all_{NT}_in_one_bank": s[2] / accesses}
           for name, s in sums.items()}
    return {"accesses": accesses, "share_of_lanes_in_the_nowhere_entry": nowhere / (accesses * NT), **out}


def build(a: argparse.Namespace) -> int:
    import psutil
    import torch

    # Beside the run: Idle priority, torch on 4 threads (CLAUDE.md, "The desktop's GPU").
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if sys.platform == "win32" else 19)
    torch.set_num_threads(4)
    row, c, sides, encoder = teaching_group(a)
    places, lengths, segments = [], [], []
    for t in range(max(len(s) for s in sides)):
        p, n = time_step_places(encoder, [s[t].raw for s in sides if t < len(s)], int(c["slots"]))
        places.append(p)
        lengths.append(n)
        segments.append(len(n))
    places, lengths = np.concatenate(places), np.concatenate(lengths)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "group.npz", places=places, lengths=lengths,
                        segments=np.array(segments, dtype=np.int32))
    readings = {"step": int(row["step"]), "chunk": int(row["chunk"]), "group": int(row["group"]),
                "decisions": int(row["decisions"]), "time_steps": len(segments), "segments": int(len(lengths)),
                "tokens": int(lengths.sum()), "longest_segment": int(lengths.max()),
                "banks": bank_readings(places, lengths)}
    (a.out / "banks.json").write_text(json.dumps(readings, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(readings, indent=1))
    return 0


# ---------------------------------------------------------------------------
# card: the kernels on the group's places
# ---------------------------------------------------------------------------

def old_template(ref: str) -> str:
    """hip_attention_grad.py's backward_template() as it stood at `ref`."""
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{ref}:wesnoth_ai/hip_attention_grad.py"],
                         check=True, capture_output=True, text=True, encoding="utf-8").stdout
    module = types.ModuleType("hip_attention_grad_old")
    exec(compile(src, module.__name__, "exec"), module.__dict__)
    return module.backward_template()


class NotTheLayouts(Exception):
    """The checked-out backward, or --old-ref's, is not what this program compares."""


def code_lines(src: str) -> List[str]:
    """A kernel source's lines without their // comments and trailing blanks,
    the lines left empty dropped (the templates hold no string literals)."""
    lines = (ln.split("//")[0].rstrip() for ln in src.splitlines())
    return [ln for ln in lines if ln.strip()]


def layout_sources(old_ref: str) -> Dict[str, str]:
    """The source of hip_distance's backward module with each layout's
    template: --old-ref's, the checked-out one, and the checked-out one
    with rows of ROWS["pad3"]. Refused unless --old-ref's template is the
    checked-out one but for the bins' declaration and comments, so that
    what the card reads between the two is the padding alone."""
    import wesnoth_ai.hip_attention_grad as hga
    import wesnoth_ai.hip_distance as hd

    new_template = hga.backward_template()
    instances = hd._backward_source()
    if not instances.startswith(new_template) or new_template.count(NEW_DECLARATION) != 1:
        raise NotTheLayouts("the checked-out backward is not the one this program was written for")
    old = old_template(old_ref)
    if old.count(OLD_DECLARATION) != 1:
        raise NotTheLayouts(f"{old_ref}'s backward does not declare the bins once as rows of DIST_ENTRIES floats")
    if code_lines(old.replace(OLD_DECLARATION, NEW_DECLARATION)) != code_lines(new_template):
        raise NotTheLayouts(f"{old_ref}'s backward differs from the checked-out one in more than the bins' "
                            f"declaration and comments: the card would credit that to the padding")
    pad3 = new_template.replace(NEW_DECLARATION, PAD3_DECLARATION).replace("dS, padded by one", "dS, padded by three")
    templates = {"old": old, "new": new_template, "pad3": pad3}
    return {name: t + instances[len(new_template):] for name, t in templates.items()}


def kernel_resources(hip, fn) -> Dict:
    """A kernel's registers and scratch bytes a thread, its shared bytes a
    block, and the blocks of NT threads a multiprocessor holds at once."""
    from wesnoth_ai.hip_kernels import check_hip, function_resources

    out = function_resources(hip, fn)
    value = ctypes.c_int()
    check_hip(hip.hipFuncGetAttribute(ctypes.byref(value), SHARED_SIZE_BYTES, fn), "hipFuncGetAttribute")
    out["shared_bytes"] = int(value.value)
    blocks = ctypes.c_int()
    r = hip.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(blocks), fn, NT, ctypes.c_size_t(0))
    out["resident_blocks"] = int(blocks.value) if r == 0 else f"hipError {r}"
    return out


def same_bits(x, y) -> bool:
    import torch

    view = torch.int16 if x.dtype == torch.float16 else torch.int32
    return torch.equal(x.view(view), y.view(view))


def group_steps(group_dir: Path) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Each time step's (places, segment lengths), from build's group.npz."""
    z = np.load(group_dir / "group.npz")
    places, lengths, segments = z["places"], z["lengths"], z["segments"]
    steps, p, s = [], 0, 0
    for b in segments:
        n = lengths[s:s + b]
        steps.append((places[p:p + int(n.sum())], n))
        p, s = p + int(n.sum()), s + int(b)
    return steps


class LaunchBound(RuntimeError):
    """The timing stopped at --bound-ms: a launch it would not make, or one
    that took longer (a display reset is read apart, by the first process)."""


def measure(kernels: Dict, fwd, steps, d: int, heads: int, repeats: int, bound_ms: float) -> Dict:
    """The dq kernels at head size `d` with `heads` heads over every time
    step (module docstring): the time steps where a kernel's outputs differ
    from the old one's, and each kernel's milliseconds over the group at
    each repeat. The time steps run from the fewest pairs to the most, each
    kernel launched once untimed first, and every launch is waited for:
    none starts whose time, extrapolated from the time steps before it,
    would pass `bound_ms` (LaunchBound)."""
    import torch

    import wesnoth_ai.hip_distance as hd
    from wesnoth_ai.attention_distance import DISTANCE_ENTRIES
    from wesnoth_ai.hip_kernels import launch
    from wesnoth_ai.host_copy import to_device

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    scale = 1.0 / math.sqrt(d)
    bq = hd._NT * hd._DQ_QPT[d]
    names = list(kernels)
    work = [float((n.astype(np.float64) ** 2).sum()) for _, n in steps]

    def problem(i: int) -> Dict:
        """Time step i's seeded inputs on the card, after the forward with
        the term, and each kernel's outputs."""
        places, lengths = steps[i]
        cu_host = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
        total, max_len, segments = int(cu_host[-1]), int(lengths.max()), len(lengths)
        pos, cu = (to_device(torch.from_numpy(np.ascontiguousarray(x)), device) for x in (places, cu_host))
        gen.manual_seed(SEED + i)
        q, k, v, g = (torch.randn((total, heads, d), generator=gen, device=device, dtype=torch.float16)
                      for _ in range(4))
        tab = (torch.randn((heads, DISTANCE_ENTRIES), generator=gen, device=device) * hd._LOG2E).contiguous()
        out = torch.empty_like(q)
        lse = torch.empty((heads, total), dtype=torch.float32, device=device)
        fwd.launch(q, k, v, out, cu, max_len, pos, tab, lse=lse)
        blocks = -(-max_len // bq)
        outs = {name: (torch.zeros_like(q), torch.zeros_like(lse),
                       torch.zeros((segments, heads, blocks, DISTANCE_ENTRIES), dtype=torch.float32, device=device))
                for name in names}
        return {"inputs": (q, k, v, out, g, lse, cu, pos, tab), "grid": (blocks, heads, segments), "outs": outs}

    def run(name: str, x: Dict, i: int) -> float:
        """One launch of kernel `name` on time step i's problem x, waited
        for: its milliseconds."""
        q, k, v, out, g, lse, cu, pos, tab = x["inputs"]
        dq, delta, dtab = x["outs"][name]
        for t in (dq, delta, dtab):
            t.zero_()
        kern = kernels[name]
        args = [q, k, v, out, g, lse, delta, dq, cu, q.stride(0), k.stride(0), v.stride(0), out.stride(0),
                g.stride(0), dq.stride(0), lse.stride(0), hd._LOG2E * scale, scale, pos, tab, dtab]
        start.record()
        launch(kern.hip, kern.functions["dq"][d], x["grid"], hd._NT, args, device)
        end.record()
        end.synchronize()
        took = start.elapsed_time(end)
        if took > bound_ms:
            raise LaunchBound(f"a launch of {took:.0f} ms at time step {i}, past {bound_ms} ms")
        return took

    order = sorted(range(len(steps)), key=lambda j: work[j])    # the time steps by their pairs, fewest first
    # Each kernel once, untimed, on the fewest pairs: a module's first launch and the card's clocks after the
    # pause would otherwise weigh on the first repeat and on the extrapolation below.
    first = problem(order[0])
    for name in names:
        run(name, first, order[0])
    del first
    ms = {name: np.zeros((len(steps), repeats)) for name in names}
    differ: List[Dict] = []
    ms_a_work = 0.0
    for i in order:
        if ms_a_work * work[i] > bound_ms:
            raise LaunchBound(f"time step {i} would take about {ms_a_work * work[i]:.0f} ms a launch: not run")
        x = problem(i)
        for r in range(repeats):
            turn = (i + r) % len(names)
            for name in names[turn:] + names[:turn]:
                ms[name][i, r] = run(name, x, i)
            if r == 0:
                for name in names[1:]:
                    unlike = [what for what, was, now in zip(("dq", "delta", "dtab"), x["outs"][names[0]],
                                                             x["outs"][name]) if not same_bits(was, now)]
                    if unlike:
                        differ.append({"time_step": i, "layout": name, "differ": unlike})
        ms_a_work = max(ms_a_work, max(ms[name][i].max() for name in names) / work[i])
    totals = {name: ms[name].sum(axis=0) for name in names}
    out = {"time_steps": len(steps), "repeats": repeats, "differ": differ[:16],
           "ms_by_repeat": {name: t.tolist() for name, t in totals.items()},
           "longest_launch_ms": float(max(ms[name].max() for name in names))}
    for name in names[1:]:
        out[name] = {"time_steps_that_differ_from_old": sum(1 for x in differ if x["layout"] == name),
                     "over_old_by_repeat": (totals[name] / totals["old"]).tolist(),
                     "faster_than_old_at_every_repeat": bool((totals[name] < totals["old"]).all())}
    out["pad3_faster_than_new_at_every_repeat"] = bool((totals["pad3"] < totals["new"]).all())
    return out


def card_worker(a: argparse.Namespace) -> int:
    import torch

    import wesnoth_ai.hip_distance as hd

    device = torch.device("cuda")
    kernels = {name: hd._Kernels(device, src, "wesnoth_dist_bwd.hip", {"dq": "dist_attn_bwd_dq_f16"})
               for name, src in layout_sources(a.old_ref).items()}
    result = {"rows": ROWS, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
              "waits": {k: os.environ.get(k) for k in ("AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY")},
              "resources": {name: {f"d{d}": kernel_resources(kern.hip, kern.functions["dq"][d]) for d in hd.HEAD_DIMS}
                            for name, kern in kernels.items()},
              # The checked-out backward's own check against the closed form (hip_distance._self_test_backward).
              "checked_out_backward_self_test": bool(hd.hip_distance_backward_applies(device, torch.float16, 64)),
              "shapes": {}}
    print(json.dumps(result["resources"]), flush=True)
    fwd = hd._forward_for(device)
    if fwd is None:
        raise SystemExit("the forward with the term is not served on this device")
    steps = group_steps(a.group_dir)
    try:
        for shape in a.shapes:
            d, heads = (int(x) for x in shape.split("x"))
            result["shapes"][shape] = measure(kernels, fwd, steps, d, heads, a.repeats, a.bound_ms)
            print(shape, json.dumps(result["shapes"][shape]), flush=True)
    except LaunchBound as e:
        print(f"stopped at the launch bound: {e}", flush=True)
        return BOUND_EXIT
    shapes = result["shapes"].values()
    teaching = result["shapes"].get(SHAPES[0])
    for name in ("new", "pad3"):
        result[f"{name}_bit_identical"] = all(s[name]["time_steps_that_differ_from_old"] == 0 for s in shapes)
    result["pad3_better_than_new"] = bool(result["pad3_bit_identical"] and teaching
                                          and teaching["pad3_faster_than_new_at_every_repeat"])
    (a.out / "measured.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


def card(a: argparse.Namespace) -> int:
    from scripts.gpu_yield import GpuYield, tree_pids
    from scripts.local_machine import (WAIT_COPIES_ONLY, ToolStopped, display_resets_since, require_visible_gpu,
                                       reset_reason, run_tool)

    sys.path.insert(0, str(HERE.parent / "wait_cause_20261216"))
    from two_steps_both_ways import OTHERS_MB, tools_alive

    objdump = Path(sysconfig.get_paths()["purelib"]) / "_rocm_sdk_core" / "lib" / "llvm" / "bin" / "llvm-objdump.exe"
    if not (a.run / "STOP").exists() or tools_alive():
        print("the run is not stopped: a STOP file in its directory first, and its programs gone")
        return 2
    for what, path in (("build's group.npz", a.group_dir / "group.npz"), ("the SDK's llvm-objdump", objdump),
                       ("the machine's pytest lock", PYTEST_LOCKED)):
        if not path.is_file():
            print(f"{what} is not at {path}")
            return 2
    if a.out.exists() and any(a.out.iterdir()):
        print(f"{a.out} is not empty")
        return 2
    try:
        layout_sources(a.old_ref)
    except (NotTheLayouts, subprocess.CalledProcessError) as e:
        print(f"not run: {e}")
        return 2
    require_visible_gpu()
    policy = GpuYield(threshold=25.0, memory_mb=OTHERS_MB)

    def theirs() -> Optional[str]:
        return policy.busy_now(tree_pids(os.getpid()))

    why = theirs()
    if why:
        print(f"not started, the card is the user's ({why})")
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    record: Dict = {"ended": None, "old_ref": a.old_ref}

    def finish(status: int, ended: str) -> int:
        record["ended"] = ended
        (a.out / "result.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        print(ended)
        return status

    def on_the_card(name: str, cmd: List[str], log_name: str) -> Tuple[Optional[int], int]:
        """A part on the card: run_tool's status (None when stopped for the user's programs), and the
        display resets logged while it ran."""
        t0 = time.time()
        try:
            rc = run_tool(a.out, name, cmd, log_name, a.cut_min, sys.executable, poll=theirs, poll_s=30.0,
                          cwd=REPO, serialize=True)
        except ToolStopped as e:
            print(f"{name}: stopped, the card is the user's ({e})")
            rc = None
        return rc, display_resets_since(t0)

    # 1. The kernels without the term (no card).
    rc = run_tool(a.out, "same_code", [SAME_CODE, "--root", str(REPO), "--objdump", str(objdump), "--old-ref",
                                       a.old_ref, "--out", str(a.out / "same_code.json")],
                  "same_code.log", a.cut_min, sys.executable, cwd=REPO, serialize=False)
    if not (a.out / "same_code.json").is_file():
        return finish(2, f"not run: same_code.py ended rc={rc} with no reading (same_code.log)")
    same = json.loads((a.out / "same_code.json").read_text(encoding="utf-8"))
    record["same_code"] = {"rc": rc, "kernels": len(same["kernels"]), "all_identical": bool(same["all_identical"])}
    # 2. The kernels' tests, every launch waited for: no WAIT_COPIES_ONLY, so AMD_SERIALIZE_KERNEL=3.
    rc, resets = on_the_card("tests", [str(PYTEST_LOCKED), *HIP_TESTS, "-q", "-rfEs", "-p", "no:cacheprovider"],
                             "tests.log")
    record["tests"] = {"rc": rc, "display_resets": resets, "waits": "AMD_SERIALIZE_KERNEL=3"}
    if resets:
        return finish(5, reset_reason(resets, "the kernels' tests") + " (tests.log)")
    if rc is None:
        return finish(2, "stopped during the kernels' tests: the card is the user's")
    if rc != 0:
        return finish(4, f"the kernels' tests ended rc={rc} (tests.log): rejected, the timing not run")
    # 3. The layouts on the group, the launches waiting as the teaching's do.
    cmd = [TOOL, "card", "--worker", "--run", str(a.run), "--group-dir", str(a.group_dir), "--out", str(a.out),
           "--old-ref", a.old_ref, "--repeats", str(a.repeats), "--bound-ms", str(a.bound_ms),
           "--shapes", *a.shapes] + ([] if (a.run / LAUNCH_WAIT).exists() else [WAIT_COPIES_ONLY])
    rc, resets = on_the_card("dq_bins", cmd, "card.log")
    record["timing"] = {"rc": rc, "display_resets": resets}
    if resets:
        return finish(5, reset_reason(resets, "the timing") + " (card.log)")
    if rc is None:
        return finish(2, "stopped during the timing: the card is the user's")
    if rc == BOUND_EXIT:
        return finish(BOUND_EXIT, "the launch bound stopped the timing (card.log): no verdict")
    if rc != 0:
        return finish(5, f"the timing ended rc={rc} (card.log)")
    record.update(json.loads((a.out / "measured.json").read_text(encoding="utf-8")))
    for shape, s in record["shapes"].items():
        for name in ("new", "pad3"):
            print(f"{shape} {name}: {s['time_steps'] - s[name]['time_steps_that_differ_from_old']} of "
                  f"{s['time_steps']} time steps the old kernel's to the bit; over old by repeat "
                  f"{', '.join(f'{x:.4f}' for x in s[name]['over_old_by_repeat'])}")
    # The README's decision rule, condition by condition: the checked-out kernel is adopted when every one holds.
    teaching = record["shapes"].get(SHAPES[0])
    record["conditions"] = {
        "1 the kernels' tests pass": record["tests"]["rc"] == 0,
        "1 same_code: the kernels without the term compile as at --old-ref": record["same_code"]["all_identical"],
        "2 new_bit_identical": record["new_bit_identical"],
        "2 checked_out_backward_self_test": record["checked_out_backward_self_test"],
        f"3 below the old kernel at {SHAPES[0]} at every repeat":
            bool(teaching and teaching["new"]["faster_than_old_at_every_repeat"])}
    record["adopt_new"] = all(record["conditions"].values())
    for condition, holds in record["conditions"].items():
        print(f"{condition}: {holds}")
    return finish(0, f"adopt the checked-out kernel: {record['adopt_new']}; rows of {ROWS['pad3']} better "
                     f"still: {record['pad3_better_than_new']}")


def main(argv: Optional[List[str]] = None) -> int:
    from scripts.local_machine import WAIT_COPIES_ONLY

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="part", required=True)
    b = sub.add_parser("build", help="the group's places and the bins' banks (CPU)")
    b.add_argument("--run", type=Path, required=True, help="the teaching's folder (read only)")
    b.add_argument("--games-run", type=Path, required=True, help="the simple-loop run whose rounds hold the games")
    b.add_argument("--rounds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    b.add_argument("--network", type=Path, required=True, help="a checkpoint of the teaching's network (its encoder)")
    b.add_argument("--step", type=int, default=None, help="the step whose group is read (default: the last)")
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("card", help="the kernels on the card (a registered pause)")
    c.add_argument("--run", type=Path, required=True, help="the teaching's folder (read only)")
    c.add_argument("--group-dir", type=Path, required=True, help="build's --out")
    c.add_argument("--out", type=Path, required=True, help="a new folder")
    c.add_argument("--old-ref", default=OLD_REF)
    c.add_argument("--repeats", type=int, default=5)
    c.add_argument("--shapes", nargs="+", default=list(SHAPES), help="head size x heads; the first is the teaching's")
    c.add_argument("--bound-ms", type=float, default=100.0, help="the longest launch allowed (the display resets at 2 s)")
    c.add_argument("--cut-min", type=float, default=20.0)
    c.add_argument("--worker", action="store_true", help="(the program's own second process)")
    c.add_argument(WAIT_COPIES_ONLY, action="store_true", help="(set by the first process: see the docstring)")
    a = ap.parse_args(argv)
    if a.part == "build":
        return build(a)
    return card_worker(a) if a.worker else card(a)


if __name__ == "__main__":
    raise SystemExit(main())
