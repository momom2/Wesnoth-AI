"""The passes' copies of host data (wesnoth_ai/host_copy.py): on a ROCm
build a copy waits for the device before and after; on a CUDA build a
staging copy is pinned and not waited for; and no pass's module makes a
pinned or non-waiting copy by itself."""
import re
from pathlib import Path

import pytest
import torch

from wesnoth_ai import host_copy
from wesnoth_ai.host_copy import copies_wait, copy_into, host_buffer, to_device

REPO = Path(__file__).resolve().parents[1]
CUDA = torch.device("cuda")

# The modules that still make their own pinned or non-waiting copies: the
# match server (it waits for the device once a batch and has served every
# desktop match so) and the imitation training (run on CUDA boxes).
OWN_COPIES = {
    "tools/inference_seam.py", "tools/serve_stage.py", "wesnoth_ai/graphed_serve.py",
    "wesnoth_ai/server_priors.py",
    "tools/sequence_inputs.py", "wesnoth_ai/imitation_loss.py", "wesnoth_ai/sequence_loss.py",
    "wesnoth_ai/trainer.py",
}


class _Host:
    """A stand-in host tensor that records what is asked of it."""

    def __init__(self, calls, pinned=False):
        self.calls, self.pinned = calls, pinned

    def is_pinned(self):
        return self.pinned

    def pin_memory(self):
        self.calls.append("pin")
        return _Host(self.calls, pinned=True)

    def to(self, device, non_blocking=False):
        self.calls.append(("copy", "pinned" if self.pinned else "ordinary",
                           "not waited for" if non_blocking else "waited for"))
        return "on the device"


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: seen.append("wait"))
    return seen


def test_on_the_cpu_the_tensor_itself():
    host = host_buffer(16, torch.device("cpu"), zeroed=True)
    assert not host.is_pinned() and host.dtype == torch.uint8 and not host.any()
    assert to_device(host, torch.device("cpu")) is host


def test_on_a_rocm_build_the_copy_waits_before_and_after(monkeypatch, calls):
    monkeypatch.setattr(torch.version, "hip", "7.0")
    assert copies_wait(CUDA) and not copies_wait(torch.device("cpu"))
    assert not host_buffer(16, CUDA).is_pinned()
    assert to_device(_Host(calls), CUDA) == "on the device"
    assert calls == ["wait", ("copy", "ordinary", "waited for"), "wait"]


def test_a_rocm_process_whose_copies_run_in_the_kernels_queue_waits_for_none(monkeypatch, calls):
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(host_copy, "_copies_run", False)                        # put back after the test
    assert not host_copy.let_copies_run({}) and copies_wait(CUDA)
    assert host_copy.let_copies_run({"PAL_DISABLE_SDMA": "1"})
    assert not copies_wait(CUDA) and not host_copy.reads_wait(CUDA, {})
    to_device(_Host(calls), CUDA)
    to_device(_Host(calls), CUDA, pin=False)               # from ordinary memory the runtime would wait
    copy_into(_Dst(calls, CUDA), "the host's values")
    assert calls == ["pin", ("copy", "pinned", "not waited for")] * 2 + [("copy into", "the host's values")]


def test_on_a_cuda_build_the_copy_is_pinned_and_not_waited_for(monkeypatch, calls):
    monkeypatch.setattr(torch.version, "hip", None)
    assert not copies_wait(CUDA)
    assert to_device(_Host(calls), CUDA) == "on the device"
    assert calls == ["pin", ("copy", "pinned", "not waited for")]
    del calls[:]
    to_device(_Host(calls, pinned=True), CUDA)
    to_device(_Host(calls), CUDA, pin=False)
    assert calls == [("copy", "pinned", "not waited for"), ("copy", "ordinary", "not waited for")]


class _Dst:
    """A stand-in tensor on a device that records what is copied into it."""

    def __init__(self, calls, device):
        self.calls, self.device = calls, device

    def copy_(self, host):
        self.calls.append(("copy into", host))


def test_a_copy_into_a_tensor_on_the_device_waits_as_a_staging_copy_does(monkeypatch, calls):
    monkeypatch.setattr(torch.version, "hip", "7.0")
    copy_into(_Dst(calls, CUDA), "the host's values")
    assert calls == ["wait", ("copy into", "the host's values"), "wait"]
    del calls[:]
    monkeypatch.setattr(torch.version, "hip", None)
    copy_into(_Dst(calls, CUDA), "the host's values")
    assert calls == [("copy into", "the host's values")]
    del calls[:]
    weight, host = torch.zeros(2, 3, dtype=torch.float16), torch.arange(6, dtype=torch.float32).reshape(2, 3)
    copy_into(weight, host)
    assert calls == [] and weight.dtype == torch.float16 and torch.equal(weight.float(), host)


def test_no_other_module_of_the_passes_copies_by_itself():
    """A new pinned or non-waiting copy goes through host_copy, or joins
    OWN_COPIES with its reason."""
    found = set()
    for folder in ("wesnoth_ai", "tools", "scripts"):
        for path in (REPO / folder).rglob("*.py"):
            code = "\n".join(line.split("#")[0] for line in path.read_text(encoding="utf-8").splitlines())
            if re.search(r"non_blocking\s*=|pin_memory\s*=|\.pin_memory\(", code):
                found.add(path.relative_to(REPO).as_posix())
    assert found == OWN_COPIES | {Path(host_copy.__file__).relative_to(REPO).as_posix()}


def test_the_pass_puts_host_data_on_the_device_through_the_helper():
    """tools/pg_game_pass.py, tools/pg_teach.py and tools/pg_ema.py build no
    tensor from Python data straight on the device, and copy into none by
    themselves (the teaching's weights go from the host to the device each
    step, and its averages and weights of record at the averages' probes).

    What these two guards do not read: a copy from ordinary memory that
    torch waits for, made by another module. The kernels' self-tests make
    such copies at a process's first use of them, and the padded trunk
    (wesnoth_ai/model.py) makes two: the runs' passes carry --packed-trunk
    and do not reach it."""
    for name in ("pg_game_pass.py", "pg_teach.py", "pg_ema.py"):
        code = (REPO / "tools" / name).read_text(encoding="utf-8")
        assert not re.search(r"torch\.(tensor|as_tensor)\([^\n]*device\s*=", code), name
        assert not re.search(r"\.copy_\(", code), name


# Windows' default (no direct dispatch: AMD_DIRECT_DISPATCH is on by default on Linux only) made explicit, so that
# the readings below hold on the CI's Linux too.
WINDOWS = {"AMD_DIRECT_DISPATCH": "0"}


class _OnDevice:
    """A stand-in tensor on a device that records what is read from it."""

    def __init__(self, calls, device):
        self.calls, self.device = calls, device

    def to(self, device=None, dtype=None, copy=False):
        self.calls.append(("read", device, dtype, copy))
        return "in main memory"


@pytest.mark.parametrize("env, drains", [
    ({}, False),                                                  # k0: nothing set
    ({"PAL_DISABLE_SDMA": "1"}, False),                           # the copies-in-queue mode
    ({"AMD_SERIALIZE_COPY": "3"}, True),                          # departure 11: copies waited for
    ({"AMD_SERIALIZE_COPY": "1"}, True),                          # the wait before each memory command
    ({"AMD_SERIALIZE_COPY": "2"}, False),                         # the wait after it only
    ({"AMD_SERIALIZE_KERNEL": "3"}, True),                        # each launch waited for
    ({"AMD_SERIALIZE_KERNEL": "2"}, True),
    ({"AMD_SERIALIZE_KERNEL": "1"}, False),                       # before each launch only
    ({"HIP_LAUNCH_BLOCKING": "1"}, True),
    ({"AMD_SERIALIZE_COPY": "3", "AMD_DIRECT_DISPATCH": "1"}, False),   # direct dispatch skips `append`
    ({"AMD_SERIALIZE_COPY": "not a number"}, False),
    # As the runtime reads them, with C's atoi (rocclr/utils/flags.cpp:174, :179):
    ({"AMD_SERIALIZE_COPY": "0x3"}, False),                        # "0x3" reads 0
    ({"AMD_SERIALIZE_COPY": " 3"}, True), ({"AMD_SERIALIZE_COPY": "+3"}, True),
    ({"AMD_SERIALIZE_COPY": "3 waits"}, True),                     # the digits up to the first other character
    ({"AMD_SERIALIZE_COPY": "-1"}, True),                          # every bit
    ({"AMD_SERIALIZE_COPY": "99999999999"}, True),                 # held at INT_MAX, odd
    ({"AMD_SERIALIZE_KERNEL": "0x2"}, False), ({"HIP_LAUNCH_BLOCKING": "1x"}, True),
    ({"AMD_SERIALIZE_COPY": "3", "AMD_DIRECT_DISPATCH": "2"}, False),    # on: a nonzero number
    ({"AMD_SERIALIZE_COPY": "3", "AMD_DIRECT_DISPATCH": "true"}, False),
    ({"AMD_SERIALIZE_COPY": "3", "AMD_DIRECT_DISPATCH": "TRUE"}, True),  # off: neither "true" nor a number
    ({"AMD_SERIALIZE_COPY": "3", "AMD_DIRECT_DISPATCH": "yes"}, True),
])
def test_the_runtime_drains_before_a_read_under_the_runs_modes_only(env, drains):
    """Read off the runtime's settings as the runtime reads them: the wait
    before a memory command (AMD_SERIALIZE_COPY bit 1, off direct dispatch)
    or the wait after each launch drains the queue before a read; nothing
    else does."""
    assert host_copy.runtime_drains_before_reads({**WINDOWS, **env}) is drains


def test_direct_dispatch_is_the_platforms_default(monkeypatch):
    """Unset, AMD_DIRECT_DISPATCH is on on Linux and off elsewhere, as the
    runtime's flag defaults (flags.hpp:174, IS_LINUX). Set, even to
    nothing, it is read: empty reads off."""
    monkeypatch.setattr(host_copy.sys, "platform", "linux")
    assert not host_copy.runtime_drains_before_reads({"AMD_SERIALIZE_COPY": "3"})
    assert host_copy.runtime_drains_before_reads({"AMD_SERIALIZE_COPY": "3", "AMD_DIRECT_DISPATCH": ""})
    monkeypatch.setattr(host_copy.sys, "platform", "win32")
    assert host_copy.runtime_drains_before_reads({"AMD_SERIALIZE_COPY": "3"})


@pytest.mark.parametrize("env, waits", [
    ({"PAL_DISABLE_SDMA": "1"}, True), ({}, True),
    ({"AMD_SERIALIZE_COPY": "3"}, False), ({"AMD_SERIALIZE_KERNEL": "3"}, False),
])
def test_a_read_to_the_host_waits_where_the_runtime_does_not(monkeypatch, calls, env, waits):
    """On a ROCm build's device, `to_host` drains the queue before the read
    in the copies-in-queue mode (and with nothing set), and leaves the read
    to torch alone under the runs' modes, which drain it already. The read
    is torch's own, with the dtype and the copy asked."""
    monkeypatch.setattr(torch.version, "hip", "7.0")
    for k in ("AMD_SERIALIZE_COPY", "AMD_SERIALIZE_KERNEL", "HIP_LAUNCH_BLOCKING", "PAL_DISABLE_SDMA"):
        monkeypatch.delenv(k, raising=False)
    for k, v in {**WINDOWS, **env}.items():
        monkeypatch.setenv(k, v)
    assert host_copy.reads_wait(CUDA) is waits
    assert host_copy.to_host(_OnDevice(calls, CUDA), torch.float32, copy=True) == "in main memory"
    assert calls == (["wait"] if waits else []) + [("read", "cpu", torch.float32, True)]


def test_a_read_waits_on_no_other_device(monkeypatch, calls):
    """A CUDA build's GPU and the processor: the read is torch's alone, and
    on the processor the tensor itself comes back."""
    for k in ("AMD_SERIALIZE_COPY", "AMD_SERIALIZE_KERNEL", "HIP_LAUNCH_BLOCKING"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(torch.version, "hip", None)
    host_copy.to_host(_OnDevice(calls, CUDA))
    assert calls == [("read", "cpu", None, False)]
    monkeypatch.setattr(torch.version, "hip", "7.0")
    t = torch.arange(4.0)
    assert host_copy.to_host(t) is t and not host_copy.reads_wait(torch.device("cpu"))
    assert host_copy.to_host(t, copy=True) is not t and host_copy.to_host(t, torch.float64).dtype == torch.float64
    assert calls == [("read", "cpu", None, False)]


def test_the_pass_reads_from_the_device_through_the_helper():
    """tools/pg_game_pass.py, tools/pg_partial.py and tools/pg_teach.py read
    no tensor to main memory by themselves (`.cpu()`, `.to("cpu")`,
    `.numpy()`, `.tolist()`): their reads go through `to_host`, which waits
    where the runtime does not. Scalars (`float(...)`, `bool(...)`) are under 1 KiB, which the
    runtime copies in the kernels' own queue in every mode
    (training/metrics/no_drain_20261219/README.md, "The guards"). Three
    such reads lie elsewhere, none in the teaching's step: the earlier
    rounds' `pg_loss.compact_laws`; the processor's attention in
    `packed_trunk._packed_attention_impl`, which the card's own kernels
    replace; and the EMA reading's check of the card's weights at its
    probes, `tools/pg_ema.py` `_differ`, which drains the queue itself
    before it reads (the next test)."""
    reads = re.compile(r"\.cpu\(\)|\.to\(\s*(device\s*=\s*)?[\"']cpu[\"']|\.numpy\(\)|\.tolist\(\)")
    for name in ("pg_game_pass.py", "pg_partial.py", "pg_teach.py"):
        code = "\n".join(line.split("#")[0] for line in (REPO / "tools" / name).read_text(encoding="utf-8")
                         .splitlines())
        assert not reads.search(code), name
        assert "to_host(" in code, name


class _Parameter:
    """A stand-in parameter on a device that records each read of it to
    main memory, by torch's `.cpu()` or by `to_host`'s `.to`."""

    def __init__(self, calls, device, held):
        self.calls, self.device, self.held = calls, device, held

    def detach(self):
        return self

    def cpu(self):
        self.calls.append("read")
        return self.held

    def to(self, device=None, dtype=None, copy=False):
        self.calls.append("read")
        return self.held


@pytest.mark.parametrize("env", [
    {"PAL_DISABLE_SDMA": "1"},                                    # the copies-in-queue mode
    {"AMD_SERIALIZE_COPY": "3"},                                  # departure 11: copies waited for
    {},                                                           # nothing set
])
def test_the_emas_check_drains_the_queue_before_it_reads_the_card(monkeypatch, calls, env):
    """tools/pg_ema.py `_differ` reads each parameter from the card at the
    EMA's probes, outside the scan of the pass files' reads. On a ROCm
    build it drains the queue before its first read in every mode, the
    copies-in-queue mode included, so its reads follow every write queued
    before them (with the EMA on, a read that overtook them would stop the
    teaching on a false difference). On a CUDA build its reads are
    torch's alone."""
    from tools.pg_ema import _differ
    for k in ("AMD_SERIALIZE_COPY", "AMD_SERIALIZE_KERNEL", "HIP_LAUNCH_BLOCKING", "PAL_DISABLE_SDMA"):
        monkeypatch.delenv(k, raising=False)
    for k, v in {**WINDOWS, **env}.items():
        monkeypatch.setenv(k, v)
    master = [torch.zeros(2), torch.arange(3.0)]

    def named():
        return [(name, _Parameter(calls, CUDA, m.clone())) for name, m in zip(("a", "b"), master)]

    monkeypatch.setattr(torch.version, "hip", "7.0")
    assert _differ(named(), master) is None
    assert calls[0] == "wait" and calls.count("read") == 2
    del calls[:]
    held = named()
    held[1][1].held[2] = -1.0
    assert _differ(held, master) == "b"
    assert calls[0] == "wait" and calls.count("read") == 2
    del calls[:]
    monkeypatch.setattr(torch.version, "hip", None)
    assert _differ(named(), master) is None
    assert calls == ["read", "read"]
