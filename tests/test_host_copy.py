"""The passes' staging copies (wesnoth_ai/host_copy.py): on a ROCm build the
copy waits for the device before and after; on a CUDA build it is pinned
and not waited for; and no pass's module makes such a copy by itself."""
import re
from pathlib import Path

import pytest
import torch

from wesnoth_ai import host_copy
from wesnoth_ai.host_copy import copies_wait, host_buffer, to_device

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


def test_on_a_cuda_build_the_copy_is_pinned_and_not_waited_for(monkeypatch, calls):
    monkeypatch.setattr(torch.version, "hip", None)
    assert not copies_wait(CUDA)
    assert to_device(_Host(calls), CUDA) == "on the device"
    assert calls == ["pin", ("copy", "pinned", "not waited for")]
    del calls[:]
    to_device(_Host(calls, pinned=True), CUDA)
    to_device(_Host(calls), CUDA, pin=False)
    assert calls == [("copy", "pinned", "not waited for"), ("copy", "ordinary", "not waited for")]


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
    """tools/pg_game_pass.py and tools/pg_teach.py build no tensor from
    Python data straight on the device."""
    for name in ("pg_game_pass.py", "pg_teach.py"):
        code = (REPO / "tools" / name).read_text(encoding="utf-8")
        assert not re.search(r"torch\.(tensor|as_tensor)\([^\n]*device\s*=", code), name
