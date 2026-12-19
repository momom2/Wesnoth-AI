"""Pause C's card check (training/metrics/dq_bins_20261218/dq_bins.py card)
in its modes and its order, on the CPU: every part runs with every launch
waited for (AMD_SERIALIZE_KERNEL=3), the timing's process and the tests'
plugin refuse any other mode, and the bounds check runs before the first
part and stops the check on an index out of bounds. The parts themselves
are stand-ins here: nothing compiles or launches."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO / "training" / "metrics" / "dq_bins_20261218"
sys.path.insert(0, str(FOLDER))

import dq_bins  # noqa: E402 -- from FOLDER, by the names the program imports them
import dq_bounds  # noqa: E402

import scripts.gpu_yield as gpu_yield  # noqa: E402
import scripts.local_machine as local_machine  # noqa: E402
import wesnoth_ai.hip_attention_grad as hga  # noqa: E402


def small_group(folder: Path, steps: int = 3, short: int = 0) -> Path:
    """The first `steps` time steps of step 3,880's group in folder/group.npz;
    `short`: that many places dropped from the end (a corrupted group)."""
    z = np.load(FOLDER / "step3880" / "group.npz")
    segments = z["segments"][:steps]
    lengths = z["lengths"][:int(segments.sum())]
    places = z["places"][:int(lengths.sum()) - short]
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "group.npz", places=places, lengths=lengths, segments=segments)
    return folder


@pytest.mark.parametrize("mode", [None, "1", "0"])
def test_the_timing_refuses_launches_that_do_not_wait(tmp_path, monkeypatch, mode):
    monkeypatch.delenv("AMD_SERIALIZE_KERNEL", raising=False)
    monkeypatch.setenv("AMD_SERIALIZE_COPY", "3")          # the copies' wait alone is not the mode
    if mode is not None:
        monkeypatch.setenv("AMD_SERIALIZE_KERNEL", mode)
    out = tmp_path / "out"
    rc = dq_bins.main(["card", "--worker", "--run", str(tmp_path), "--group-dir", str(FOLDER / "step3880"),
                       "--out", str(out)])
    assert rc == 2
    refused = json.loads((out / dq_bins.GUARD_DIRS["timing"] / "refused.json").read_text(encoding="utf-8"))
    assert "AMD_SERIALIZE_KERNEL" in refused["why"] and refused["why"].startswith("not run")


def test_the_copies_only_flag_is_gone():
    with pytest.raises(SystemExit):
        dq_bins.main(["card", "--run", ".", "--group-dir", ".", "--out", ".", local_machine.WAIT_COPIES_ONLY])


def test_bounds_writes_only_where_it_is_told():
    """No default --out: a pre-read on a committed group rewrites none of its files."""
    with pytest.raises(SystemExit):
        dq_bins.main(["bounds", "--group-dir", str(FOLDER / "step3880")])


class Reached(Exception):
    """The timing went past the point a test reads."""


def worker(tmp_path: Path) -> int:
    return dq_bins.main(["card", "--worker", "--run", str(tmp_path), "--group-dir", str(FOLDER / "step3880"),
                         "--out", str(tmp_path / "out")])


def worker_refused(tmp_path: Path) -> dict:
    path = tmp_path / "out" / dq_bins.GUARD_DIRS["timing"] / "refused.json"
    return json.loads(path.read_text(encoding="utf-8"))


def compiled_nowhere(monkeypatch, runtime_less: dict) -> list:
    """The timing's process up to its first launch, on the CPU: the three
    layouts "compiled" (hip_distance._Kernels faked), each dq function's
    static shared bytes as the runtime would read them, the mirror's less
    runtime_less[(layout, head size)]; the self-test, where the first
    launch would be, raises Reached. Returns the self-tests started."""
    import wesnoth_ai.hip_distance as hd

    layout_of = {rows: name for name, rows in dq_bins.ROWS.items()}
    started = []

    class Kernels:
        def __init__(self, device, source, name, functions):
            self.hip = None
            self.functions = {"dq": {k.d: types.SimpleNamespace(layout=layout_of[k.shared["Bn"][2][1]], d=k.d,
                                                                bytes=k.shared_bytes)
                                     for k in dq_bins.dq_mirror.kernels(source, "compiled nowhere")}}

    def resources(hip, fn):
        less = runtime_less.get((fn.layout, fn.d), 0)
        return {"registers": 128, "scratch_bytes": 0, "shared_bytes": fn.bytes - less, "resident_blocks": 8}

    def self_test(*args):
        started.append(args)
        raise Reached()

    monkeypatch.setenv("AMD_SERIALIZE_KERNEL", "3")
    monkeypatch.setattr(dq_bins, "old_template", lambda ref: hga.backward_template().replace(
        dq_bins.NEW_DECLARATION, dq_bins.OLD_DECLARATION))
    monkeypatch.setattr(hd, "_Kernels", Kernels)
    monkeypatch.setattr(dq_bins, "kernel_resources", resources)
    monkeypatch.setattr(hd, "hip_distance_backward_applies", self_test)
    return started


def test_the_timing_refuses_a_kernel_whose_shared_memory_is_short(tmp_path, monkeypatch):
    """Compiled, before any launch: the runtime's static shared memory of
    each layout's dq kernel holds at least the arrays the bounds check read."""
    started = compiled_nowhere(monkeypatch, {("new", 32): 4})
    assert worker(tmp_path) == 2
    assert started == []
    refused = worker_refused(tmp_path)
    assert refused["why"].startswith("not run: static shared memory")
    assert [v["kernel"] for v in refused["violations"]] == ["new d32"]


def test_the_timing_goes_on_when_the_shared_memory_holds_the_arrays(tmp_path, monkeypatch):
    started = compiled_nowhere(monkeypatch, {("pad3", 64): -16})    # more than declared (padding) is no harm
    with pytest.raises(Reached):
        worker(tmp_path)
    assert len(started) == 1
    assert not (tmp_path / "out" / dq_bins.GUARD_DIRS["timing"] / "refused.json").exists()


@pytest.mark.parametrize("refusal", ["the layouts", "the mirror"])
def test_the_timing_refuses_a_checkout_changed_under_it(tmp_path, monkeypatch, refusal):
    """`card` reads the layouts and the mirror first; were the checkout to
    change before the timing's process reads them again, that process
    refuses (exit 2, refused.json), launches nothing and patches nothing."""
    import wesnoth_ai.hip_distance as hd

    monkeypatch.setenv("AMD_SERIALIZE_KERNEL", "3")
    kept = (hd.launch, hd._Backward.__init__, hga.launch, hga._BackwardKernels.__init__)

    def refuse(*args):
        raise (dq_bins.NotTheLayouts if refusal == "the layouts" else dq_bins.dq_mirror.NotMirrored)("changed")

    monkeypatch.setattr(dq_bins, "layout_sources", refuse)
    if refusal == "the mirror":
        monkeypatch.setattr(dq_bounds, "kernels", refuse)
    assert worker(tmp_path) == 2
    assert worker_refused(tmp_path)["why"] == "not run: changed"
    assert (hd.launch, hd._Backward.__init__, hga.launch, hga._BackwardKernels.__init__) == kept


class Machine:
    """card's view of the machine, faked: the run stopped, the card free, no
    display reset, and each part a stand-in that records how it was run."""

    def __init__(self, tmp_path: Path, monkeypatch, tests_refuse: bool = False):
        self.calls = []
        self.tests_refuse = tests_refuse
        run = tmp_path / "run"
        run.mkdir()
        (run / "STOP").write_text("pause C\n", encoding="utf-8")
        for name in ("objdump.exe", "pytest_locked.py"):
            (tmp_path / name).write_text("", encoding="utf-8")
        self.run, self.out = run, tmp_path / "out"
        monkeypatch.setitem(sys.modules, "two_steps_both_ways",
                            types.SimpleNamespace(OTHERS_MB=3600.0, tools_alive=lambda: []))
        monkeypatch.setattr(dq_bins, "objdump_path", lambda: tmp_path / "objdump.exe")
        monkeypatch.setattr(dq_bins, "PYTEST_LOCKED", tmp_path / "pytest_locked.py")
        # CI's checkout has no 1b4a86c5: its template is the checked-out one with the old declaration.
        monkeypatch.setattr(dq_bins, "old_template", lambda ref: hga.backward_template().replace(
            dq_bins.NEW_DECLARATION, dq_bins.OLD_DECLARATION))
        monkeypatch.setattr(gpu_yield, "GpuYield", lambda **kw: types.SimpleNamespace(busy_now=lambda pids: None))
        monkeypatch.setattr(local_machine, "require_visible_gpu", lambda: None)
        monkeypatch.setattr(local_machine, "display_resets_since", lambda t0, strict=False: 0)
        monkeypatch.setattr(local_machine, "run_tool", self.run_tool)
        monkeypatch.setenv("AMD_SERIALIZE_COPY", "3")      # tool_env must take it away from every part

    def run_tool(self, out, name, cmd, log_name, timeout_min, python, *, poll=None, poll_s=60.0, cwd=None,
                 serialize=None):
        self.calls.append({"name": name, "cmd": list(cmd), "serialize": serialize,
                           "env": local_machine.tool_env(cmd, serialize),
                           "bounds_read_first": (out / "bounds.json").is_file()})
        if name == "same_code":
            (out / "same_code.json").write_text(json.dumps({"kernels": ["k"] * 10, "all_identical": True}),
                                                encoding="utf-8")
        if name == "tests" and self.tests_refuse:
            dq_bounds.Guard(Path(cmd[cmd.index("--dq-bounds-out") + 1]), "the kernels' tests").record(
                "not run: bounds: Bn[tid][e] += (Bn dimension 1) reaches 64, bound 64")
            return 1
        if name == "timing":
            reading = {"time_steps": 3, "new": {"time_steps_that_differ_from_old": 0, "over_old_by_repeat": [0.9] * 5,
                                                "faster_than_old_at_every_repeat": True},
                       "pad3": {"time_steps_that_differ_from_old": 0, "over_old_by_repeat": [0.95] * 5,
                                "faster_than_old_at_every_repeat": True}}
            measured = {"checked_out_backward_self_test": True, "new_bit_identical": True, "pad3_bit_identical": True,
                        "pad3_better_than_new": False, "shapes": {"64x16": reading, "32x12": reading}}
            (out / "measured.json").write_text(json.dumps(measured), encoding="utf-8")
        return 0

    def card(self, group: Path) -> int:
        return dq_bins.main(["card", "--run", str(self.run), "--group-dir", str(group), "--out", str(self.out)])

    def result(self) -> dict:
        return json.loads((self.out / "result.json").read_text(encoding="utf-8"))


def test_every_part_waits_for_every_launch_after_the_bounds_check(tmp_path, monkeypatch):
    machine = Machine(tmp_path, monkeypatch)
    assert machine.card(small_group(tmp_path / "group")) == 0
    assert [c["name"] for c in machine.calls] == ["same_code", "tests", "timing"]
    for c in machine.calls:
        assert c["serialize"] is True and c["bounds_read_first"], c["name"]
        assert c["env"]["AMD_SERIALIZE_KERNEL"] == "3" and "AMD_SERIALIZE_COPY" not in c["env"], c["name"]
        assert local_machine.WAIT_COPIES_ONLY not in c["cmd"], c["name"]
    tests = machine.calls[1]["cmd"]
    assert tests[tests.index("-p", tests.index("no:cacheprovider")) + 1] == dq_bins.GUARD_PLUGIN
    result = machine.result()
    assert set(result["waits"].values()) == {"serialized"}
    assert result["bounds"]["violations"] == 0 and result["bounds"]["launches"] == 3 * 2 + 2
    assert result["adopt_new"] is True


def test_a_group_out_of_bounds_runs_nothing(tmp_path, monkeypatch):
    machine = Machine(tmp_path, monkeypatch)
    assert machine.card(small_group(tmp_path / "group", short=1)) == 2
    assert machine.calls == []
    result = machine.result()
    assert result["ended"].startswith("not run: bounds")
    first = result["bounds"]["first_violations"][0]
    assert first["site"] == "pos[start + qi]" and first["index"] >= first["bound"]


def test_a_launch_refused_in_the_tests_ends_the_check(tmp_path, monkeypatch):
    machine = Machine(tmp_path, monkeypatch, tests_refuse=True)
    assert machine.card(small_group(tmp_path / "group")) == 2
    assert [c["name"] for c in machine.calls] == ["same_code", "tests"]
    result = machine.result()
    assert result["ended"].startswith("not run: bounds") and result["tests"]["refused"]


# ---------------------------------------------------------------------------
# The tests' plugin, in a pytest of its own
# ---------------------------------------------------------------------------

REFUSED_LAUNCH = '''
import ctypes

import numpy as np
import torch

from training.metrics.dq_bins_20261218 import dq_guard_plugin as plugin
import dq_mirror
import wesnoth_ai.hip_distance as hd


def test_a_launch_out_of_bounds():
    kernel = {k.d: k for k in dq_mirror.kernels(hd._backward_source(), "a test")}[32]
    fn = ctypes.c_void_p(4242)
    plugin.GUARD.register(fn, kernel)
    q = torch.zeros((45, 2, 32), dtype=torch.float16)
    lse = torch.zeros((2, 45))
    cu = torch.tensor([0, 5, 45], dtype=torch.int32)
    args = [q, q, q, q, q, lse, lse, q, cu, 64, 64, 64, 64, 64, 64, 45, 0.25, 0.17,
            torch.zeros(45, dtype=torch.int32), torch.zeros((2, 64)), torch.zeros((2, 2, 1, 64))]
    hd.launch(None, fn, (1, 3, 2), 32, args, None)     # three heads in the grid, two in the tensors


def test_not_reached():
    pass
'''


def plugin_pytest(tmp_path: Path, serialized: bool):
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_launch.py").write_text(REFUSED_LAUNCH, encoding="utf-8")
    env = dict(os.environ)
    env.pop("AMD_SERIALIZE_KERNEL", None)
    if serialized:
        env["AMD_SERIALIZE_KERNEL"] = "3"
    out = tmp_path / "guard"
    done = subprocess.run([sys.executable, "-m", "pytest", str(tmp_path / "test_launch.py"), "-c",
                           str(tmp_path / "pytest.ini"), "-p", "no:cacheprovider", "-q", "-p", dq_bins.GUARD_PLUGIN,
                           "--dq-bounds-out", str(out)], cwd=REPO, env=env, capture_output=True, text=True,
                          timeout=300)
    refused = out / "refused.json"
    return done, json.loads(refused.read_text(encoding="utf-8")) if refused.is_file() else None


def test_the_tests_plugin_refuses_launches_that_do_not_wait(tmp_path):
    done, refused = plugin_pytest(tmp_path, serialized=False)
    assert done.returncode == 4, done.stdout + done.stderr          # pytest's usage error
    assert refused and "AMD_SERIALIZE_KERNEL" in refused["why"]


def test_the_tests_plugin_stops_at_a_launch_out_of_bounds(tmp_path):
    done, refused = plugin_pytest(tmp_path, serialized=True)
    assert done.returncode == 2, done.stdout + done.stderr          # interrupted
    lines = done.stdout.strip().splitlines()
    assert "Interrupted: dq_bounds refused a launch" in lines[-2]
    assert lines[-1].startswith("1 failed in "), lines[-1]          # test_not_reached did not run
    assert refused and refused["part"] == "the kernels' tests"
    assert refused["violations"][0]["site"] == "q: layout"
