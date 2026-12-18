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
         layout: <out>/banks.json (dq_group.py). Then `bounds` on that group.

  bounds On the CPU (Idle priority, torch on 4 threads): the bounds check
         (dq_bounds.host_check) over --group-dir's group at every shape, for
         every dq kernel the card launches, to --out. Exit 2 if any index is
         out of bounds.

  card   On the RX 6600, in a registered pause: the run stopped (a STOP
         file in --run and its programs gone). First the bounds check, as
         `bounds` runs it, before anything is compiled or launched: any
         index out of bounds and nothing runs (exit 2, the index in
         result.json's `bounds`). Then every condition of the README's
         decision rule, in order: same_code.py (no GPU); the kernels' tests
         (a failure ends the check there); then the dq kernel with the term
         compiled at each layout (--old-ref's template, the checked-out one,
         and the checked-out one with rows of 67), its resources (refused
         unless its static shared memory holds the arrays its source
         declares: lds_short), the checked-out backward's self-test, and
         over the group's time steps dq, D and the table's gradient compared
         bit for bit with the old kernel's and each kernel timed --repeats
         times (`measure`). Nothing is written in --run. <out>/result.json holds every condition and
         the verdict, `adopt_new`.

    .venv/Scripts/python dq_bins.py build --run <the teaching's folder> \
        --games-run <the simple loop's folder> --rounds 609 1027 --network <a checkpoint of the network> \
        --step 3880 --out <a folder>
    .venv/Scripts/python dq_bins.py bounds --group-dir <build's folder> --out <a file>
    set HIP_VISIBLE_DEVICES=1
    <the ROCm venv>/python dq_bins.py card --run <the teaching's folder> --group-dir <build's folder> \
        --out <a new folder>

Every part of card runs with every launch waited for: run_tool gives each
AMD_SERIALIZE_KERNEL=3 (scripts/local_machine.py, tool_env, with no
--wait-copies-only), card refuses before the first part unless that is so
for all three, and the timing's process and the tests' plugin refuse to
run in any other mode. On the card, each launch of a dq kernel is checked
again on its own arguments just before it is made (dq_bounds.Guard): in
the kernels' tests through dq_guard_plugin.py, in the timing's process
through the library (dq_bounds.install: the backward's self-test) and in
`measure`.

Exit status of card: 0 every condition read (the verdict in result.json,
either way); 2 not run (refused before the card, a launch refused by the
bounds check, a part not in the serialized mode, a compiled kernel's
shared memory under its source's, the layouts or the mirror refused in
the timing's process) or stopped for the user's programs; 3 the launch
bound stopped the timing (not a fault: no verdict); 4 the kernels' tests
failed (rejected, the timing not run); 5 a part failed or a display reset
happened.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import subprocess
import sys
import sysconfig
import time
import types
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import dq_bounds
import dq_group
import dq_mirror
from dq_group import NT, ROWS

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

TOOL = "training/metrics/dq_bins_20261218/dq_bins.py"
OLD_REF = "1b4a86c5"            # the commit fix/dq-bins-padding was cut from: rows of DIST_ENTRIES floats
# Each layout's declaration of the bins in the kernel's source (dq_group.ROWS: their rows' floats).
OLD_DECLARATION = "Bn[DIST ? NT : 1][DIST ? DIST_ENTRIES : 1]"
NEW_DECLARATION = "Bn[DIST ? NT : 1][DIST ? DIST_ENTRIES + 1 : 1]"
PAD3_DECLARATION = "Bn[DIST ? NT : 1][DIST ? DIST_ENTRIES + 3 : 1]"
SHARED_SIZE_BYTES = 1           # hipFunction_attribute's HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES (hip/driver_types.h)
SEED = 20261218
BOUND_EXIT = 3                  # the timing stopped at --bound-ms (the module docstring's exit statuses)
SAME_CODE = "training/metrics/large_network_20261204/same_code.py"
HIP_TESTS = ("tests/test_hip_kernels.py", "tests/test_hip_distance.py")
PYTEST_LOCKED = Path.home() / "wesnoth_runs" / "tools" / "pytest_locked.py"     # the machine's one pytest lock
GUARD_PLUGIN = "training.metrics.dq_bins_20261218.dq_guard_plugin"   # the tests' pytest loads it (-p)
# Where each part on the card writes a refusal (refused.json).
GUARD_DIRS = {"tests": "guard_tests", "timing": "guard_timing"}
# The teaching's head size and heads (1024 wide, 16 heads), and the simple
# loop's (384 wide, 12 heads).
SHAPES = ("64x16", "32x12")


def idle() -> None:
    """Beside the run: Idle priority, torch on 4 threads (CLAUDE.md, "The desktop's GPU")."""
    import psutil
    import torch

    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if sys.platform == "win32" else 19)
    torch.set_num_threads(4)


def build(a: argparse.Namespace) -> int:
    idle()
    dq_group.write_group(a)
    return write_bounds(a.out, list(SHAPES), OLD_REF, a.out / "bounds.json")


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
    if dq_mirror.code_lines(old.replace(OLD_DECLARATION, NEW_DECLARATION)) != dq_mirror.code_lines(new_template):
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


def lds_short(resources: Dict, specs: Dict[str, Dict[int, dq_mirror.Kernel]]) -> List[Dict]:
    """The compiled dq kernels whose static shared memory, as the runtime
    reads it (`resources`, kernel_resources' by layout and head size), is
    under what the arrays the mirror read from their source take
    (`specs`): there the bounds check's shared dimensions would not be the
    card's. In dq_bounds' violation form."""
    return [{"site": "static shared memory", "kernel": k.name, "launch": "compiled, before any launch",
             "detail": f"the runtime's {resources[name][f'd{d}']['shared_bytes']} bytes, under the "
                       f"{k.shared_bytes} its source declares"}
            for name, by_d in specs.items() for d, k in sorted(by_d.items())
            if resources[name][f"d{d}"]["shared_bytes"] < k.shared_bytes]


def same_bits(x, y) -> bool:
    import torch

    view = torch.int16 if x.dtype == torch.float16 else torch.int32
    return torch.equal(x.view(view), y.view(view))


def host_bounds(group_dir: Path, shapes: Sequence[str], old_ref: str) -> Dict:
    """The bounds check over the group at `shapes` (dq_bounds.host_check):
    every layout's dq kernel with the term, and the kernel without it, on
    each time step and on the backward's self-test. Raises
    dq_mirror.NotMirrored for a source the mirror was not written against."""
    import wesnoth_ai.hip_attention_grad as hga

    report = dq_bounds.host_check(dq_bounds.group_steps(group_dir), shapes, layout_sources(old_ref), hga._source())
    digest = hashlib.sha256((group_dir / "group.npz").read_bytes()).hexdigest()
    return {"group_npz_sha256": digest, "shapes": list(shapes), "old_ref": old_ref, **report}


def write_bounds(group_dir: Path, shapes: Sequence[str], old_ref: str, out: Path) -> int:
    """host_bounds to `out`: 0 when every index is in bounds, else 2."""
    report = host_bounds(group_dir, shapes, old_ref)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"bounds: {report['launches']} launches, {report['checks']} checks over {len(report['kernels'])} kernels, "
          f"{report['violations']} indices out of bounds: {out}")
    for v in report["first_violations"]:
        print("  " + dq_bounds.describe(v))
    return 2 if report["violations"] else 0


def bounds(a: argparse.Namespace) -> int:
    idle()
    return write_bounds(a.group_dir, a.shapes, a.old_ref, a.out)


def objdump_path() -> Path:
    """The ROCm SDK's llvm-objdump in this venv (same_code.py's disassembler)."""
    return Path(sysconfig.get_paths()["purelib"]) / "_rocm_sdk_core" / "lib" / "llvm" / "bin" / "llvm-objdump.exe"


class LaunchBound(RuntimeError):
    """The timing stopped at --bound-ms: a launch it would not make, or one
    that took longer (a display reset is read apart, by the first process)."""


def measure(kernels: Dict, fwd, steps, d: int, heads: int, repeats: int, bound_ms: float,
            guard: dq_bounds.Guard, specs: Dict[str, dq_mirror.Kernel]) -> Dict:
    """The dq kernels at head size `d` with `heads` heads over every time
    step (module docstring): the time steps where a kernel's outputs differ
    from the old one's, and each kernel's milliseconds over the group at
    each repeat. The time steps run from the fewest pairs to the most, each
    kernel launched once untimed first, and every launch is waited for:
    none starts whose time, extrapolated from the time steps before it,
    would pass `bound_ms` (LaunchBound). Before each launch, `guard` checks
    it as `specs[name]` on its own arguments, and that they are the launch
    the bounds check read on the host (dq_bounds.group_launch)."""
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
        expected = dq_bounds.group_launch(f"time step {i} at {d}x{heads}", places, lengths, d, heads, hd._NT,
                                          hd._DQ_QPT[d])
        return {"inputs": (q, k, v, out, g, lse, cu, pos, tab), "grid": (blocks, heads, segments), "outs": outs,
                "expected": expected, "host": {"cu": cu_host, "pos": np.ascontiguousarray(places)}}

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
        guard.before(specs[name], x["grid"], hd._NT, args, x["expected"].what, expected=x["expected"], host=x["host"])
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
           "longest_launch_ms": float(max(ms[name].max() for name in names)),
           # What a serialized launch's events can carry beside the kernel is under the shortest (README).
           "shortest_launch_ms": {name: float(ms[name].min()) for name in names}}
    for name in names[1:]:
        out[name] = {"time_steps_that_differ_from_old": sum(1 for x in differ if x["layout"] == name),
                     "over_old_by_repeat": (totals[name] / totals["old"]).tolist(),
                     "faster_than_old_at_every_repeat": bool((totals[name] < totals["old"]).all())}
    out["pad3_faster_than_new_at_every_repeat"] = bool((totals["pad3"] < totals["new"]).all())
    return out


def card_worker(a: argparse.Namespace) -> int:
    """card's third part, in its own process. Refused (exit 2, with
    <out>/guard_timing/refused.json) before anything else unless every
    launch waits (AMD_SERIALIZE_KERNEL=3, as run_tool sets it); and so, if
    the layouts or the mirror refuse here (`card` read both before, so only
    a checkout changed in between can do that). Every dq launch it makes is
    checked first (dq_bounds.Guard): the self-test's through the library
    (dq_bounds.install), the timing's in `measure`."""
    guard = dq_bounds.Guard(a.out / GUARD_DIRS["timing"], "the timing")
    mode = os.environ.get("AMD_SERIALIZE_KERNEL")
    if mode != "3":
        why = f"not run: AMD_SERIALIZE_KERNEL is {mode!r}, not '3': every launch of pause C waits"
        guard.record(why)
        print(why, flush=True)
        return 2
    undo = None
    try:
        undo = dq_bounds.install(guard)
        return timing(a, guard)
    except dq_bounds.Refused as e:
        print(e, flush=True)
        return 2
    except (NotTheLayouts, dq_mirror.NotMirrored, subprocess.CalledProcessError) as e:
        why = f"not run: {e}"
        guard.record(why)
        print(why, flush=True)
        return 2
    finally:
        if undo is not None:
            undo()


def timing(a: argparse.Namespace, guard: dq_bounds.Guard) -> int:
    import torch

    import wesnoth_ai.hip_distance as hd

    device = torch.device("cuda")
    sources = layout_sources(a.old_ref)
    # Each layout's instances as the mirror reads them, before anything is compiled.
    specs = {name: {k.d: k for k in dq_mirror.kernels(src, name)} for name, src in sources.items()}
    kernels = {name: hd._Kernels(device, src, "wesnoth_dist_bwd.hip", {"dq": "dist_attn_bwd_dq_f16"})
               for name, src in sources.items()}
    resources = {name: {f"d{d}": kernel_resources(kern.hip, kern.functions["dq"][d]) for d in hd.HEAD_DIMS}
                 for name, kern in kernels.items()}
    print(json.dumps(resources), flush=True)
    # Compiled, none launched yet: their shared memory must hold the arrays the bounds check read.
    short = lds_short(resources, specs)
    if short:
        guard.refuse(f"not run: {dq_bounds.describe(short[0])}", short)
    result = {"rows": ROWS, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
              "waits": {k: os.environ.get(k) for k in ("AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY")},
              "resources": resources,
              "shared_bytes_of_the_source": {name: {f"d{d}": k.shared_bytes for d, k in by_d.items()}
                                             for name, by_d in specs.items()},
              "spilled": {name: {key: r["scratch_bytes"] > 0 for key, r in by_d.items()} for name, by_d in resources.items()},
              # The checked-out backward's own check against the closed form (hip_distance._self_test_backward).
              "checked_out_backward_self_test": bool(hd.hip_distance_backward_applies(device, torch.float16, 64)),
              "shapes": {}}
    fwd = hd._forward_for(device)
    if fwd is None:
        raise SystemExit("the forward with the term is not served on this device")
    steps = dq_bounds.group_steps(a.group_dir)
    try:
        for shape in a.shapes:
            d, heads = (int(x) for x in shape.split("x"))
            result["shapes"][shape] = measure(kernels, fwd, steps, d, heads, a.repeats, a.bound_ms, guard,
                                              {name: by_d[d] for name, by_d in specs.items()})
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
    result["bounds_on_the_card"] = {"checks": guard.bounds.checks, "violations": len(guard.bounds.violations)}
    (a.out / "measured.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


def card(a: argparse.Namespace) -> int:
    from scripts.gpu_yield import GpuYield, tree_pids
    from scripts.local_machine import (ToolStopped, display_resets_since, require_visible_gpu, reset_reason,
                                       run_tool, tool_env, tool_waits)

    sys.path.insert(0, str(HERE.parent / "wait_cause_20261216"))
    from two_steps_both_ways import OTHERS_MB, tools_alive

    objdump = objdump_path()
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
    # The three parts, each with every launch waited for (run_tool's tool_env, serialize=True).
    parts = {
        "same_code": [SAME_CODE, "--root", str(REPO), "--objdump", str(objdump), "--old-ref", a.old_ref,
                      "--out", str(a.out / "same_code.json")],
        "tests": [str(PYTEST_LOCKED), *HIP_TESTS, "-q", "-rfEs", "-p", "no:cacheprovider", "-p", GUARD_PLUGIN,
                  "--dq-bounds-out", str(a.out / GUARD_DIRS["tests"])],
        "timing": [TOOL, "card", "--worker", "--run", str(a.run), "--group-dir", str(a.group_dir), "--out",
                   str(a.out), "--old-ref", a.old_ref, "--repeats", str(a.repeats), "--bound-ms", str(a.bound_ms),
                   "--shapes", *a.shapes]}
    waits = {name: tool_waits(tool_env(cmd, serialize=True)) for name, cmd in parts.items()}
    if set(waits.values()) != {"serialized"}:
        print(f"not run: every part waits for every launch, and these would not: {waits}")
        return 2
    # The bounds check, before anything is compiled or launched (README, "The bounds check").
    try:
        checked = host_bounds(a.group_dir, a.shapes, a.old_ref)
    except dq_mirror.NotMirrored as e:
        checked = {"refused": str(e)}
    record: Dict = {"ended": None, "old_ref": a.old_ref, "waits": waits, "bounds": checked}

    def finish(status: int, ended: str) -> int:
        a.out.mkdir(parents=True, exist_ok=True)
        record["ended"] = ended
        (a.out / "result.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        print(ended)
        return status

    if "refused" in checked:
        return finish(2, f"not run: bounds: {checked['refused']}")
    if checked["violations"]:
        return finish(2, f"not run: bounds: {dq_bounds.describe(checked['first_violations'][0])} "
                         f"({checked['violations']} in all, result.json's bounds)")
    require_visible_gpu()
    policy = GpuYield(threshold=25.0, memory_mb=OTHERS_MB)

    def theirs() -> Optional[str]:
        return policy.busy_now(tree_pids(os.getpid()))

    why = theirs()
    if why:
        print(f"not started, the card is the user's ({why})")
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "bounds.json").write_text(json.dumps(checked, indent=1) + "\n", encoding="utf-8")

    def refused(part: str) -> Optional[str]:
        """Why a part's guard refused (its refused.json), if it did."""
        path = a.out / GUARD_DIRS[part] / "refused.json"
        return json.loads(path.read_text(encoding="utf-8"))["why"] if path.is_file() else None

    def on_the_card(name: str, log_name: str) -> Tuple[Optional[int], int]:
        """A part on the card: run_tool's status (None when stopped for the user's programs), and the
        display resets logged while it ran."""
        t0 = time.time()
        try:
            rc = run_tool(a.out, name, parts[name], log_name, a.cut_min, sys.executable, poll=theirs, poll_s=30.0,
                          cwd=REPO, serialize=True)
        except ToolStopped as e:
            print(f"{name}: stopped, the card is the user's ({e})")
            rc = None
        return rc, display_resets_since(t0)

    # 1. The kernels without the term (no card).
    rc = run_tool(a.out, "same_code", parts["same_code"], "same_code.log", a.cut_min, sys.executable, cwd=REPO,
                  serialize=True)
    if not (a.out / "same_code.json").is_file():
        return finish(2, f"not run: same_code.py ended rc={rc} with no reading (same_code.log)")
    same = json.loads((a.out / "same_code.json").read_text(encoding="utf-8"))
    record["same_code"] = {"rc": rc, "kernels": len(same["kernels"]), "all_identical": bool(same["all_identical"])}
    # 2. The kernels' tests, each dq launch checked first (dq_guard_plugin.py).
    rc, resets = on_the_card("tests", "tests.log")
    record["tests"] = {"rc": rc, "display_resets": resets, "refused": refused("tests")}
    if resets:
        return finish(5, reset_reason(resets, "the kernels' tests") + " (tests.log)")
    if record["tests"]["refused"]:
        return finish(2, f"{record['tests']['refused']} (the kernels' tests; tests.log)")
    if rc is None:
        return finish(2, "stopped during the kernels' tests: the card is the user's")
    if rc != 0:
        return finish(4, f"the kernels' tests ended rc={rc} (tests.log): rejected, the timing not run")
    # 3. The layouts on the group.
    rc, resets = on_the_card("timing", "card.log")
    record["timing"] = {"rc": rc, "display_resets": resets, "refused": refused("timing")}
    if resets:
        return finish(5, reset_reason(resets, "the timing") + " (card.log)")
    if record["timing"]["refused"]:
        return finish(2, f"{record['timing']['refused']} (the timing; card.log)")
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
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="part", required=True)
    b = sub.add_parser("build", help="the group's places and the bins' banks (CPU)")
    b.add_argument("--run", type=Path, required=True, help="the teaching's folder (read only)")
    b.add_argument("--games-run", type=Path, required=True, help="the simple-loop run whose rounds hold the games")
    b.add_argument("--rounds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    b.add_argument("--network", type=Path, required=True, help="a checkpoint of the teaching's network (its encoder)")
    b.add_argument("--step", type=int, default=None, help="the step whose group is read (default: the last)")
    b.add_argument("--out", type=Path, required=True)
    h = sub.add_parser("bounds", help="the bounds check over a group (CPU)")
    h.add_argument("--group-dir", type=Path, required=True, help="build's --out")
    h.add_argument("--old-ref", default=OLD_REF)
    h.add_argument("--shapes", nargs="+", default=list(SHAPES))
    h.add_argument("--out", type=Path, required=True, help="the reading's file (a group's own: <group-dir>/bounds.json)")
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
    a = ap.parse_args(argv)
    if a.part == "build":
        return build(a)
    if a.part == "bounds":
        return bounds(a)
    return card_worker(a) if a.worker else card(a)


if __name__ == "__main__":
    raise SystemExit(main())
