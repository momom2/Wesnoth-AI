"""Host data onto the device: the one place the passes' copies of it are made.

On a CUDA build the host buffer is pinned and the copy does not wait, so
the host goes on staging while the device works.

On a ROCm build the copy waits: the device's queue is drained, the copy
is made from ordinary memory, and the call returns once it has landed.
A walk whose copies were not waited for faulted the RX 6600 once its
launches did not wait either; with each copy waited for, the rest of the
walk ran without waiting. The runtime's source gives the way: on Windows
a copy runs on an engine of its own, and what makes a kernel wait for it
is cleared when torch drops a pinned tensor that a non-waiting copy read
(training/metrics/wait_cause_20261216/README.md). So no pinned tensor is
made here on such a build, and nothing is left to that wait.

The match server stages its own buffers (tools/serve_stage.py,
wesnoth_ai/server_priors.py): it waits for the device once a batch and
has served every desktop match that way.
"""
from __future__ import annotations

import torch


def copies_wait(device: torch.device) -> bool:
    """Whether a staging copy to `device` waits for it: a ROCm build's GPU."""
    return device.type == "cuda" and torch.version.hip is not None


def host_buffer(nbytes: int, device: torch.device, zeroed: bool = False) -> torch.Tensor:
    """A host byte buffer to fill and hand to `to_device`: pinned where the
    copy will not wait, ordinary memory elsewhere."""
    make = torch.zeros if zeroed else torch.empty
    return make(nbytes, dtype=torch.uint8, pin_memory=device.type == "cuda" and not copies_wait(device))


def to_device(host: torch.Tensor, device: torch.device, pin: bool = True) -> torch.Tensor:
    """`host` on `device`: the tensor itself on the CPU. `pin`: where the
    copy does not wait, pin a tensor that is not pinned yet (False for a
    few elements, whose pinning costs more than their copy)."""
    if device.type == "cpu":
        return host
    if device.type != "cuda":
        return host.to(device)
    if copies_wait(device):
        torch.cuda.synchronize(device)     # nothing queued still reads the memory the copy lands in
        dev = host.to(device)
        torch.cuda.synchronize(device)     # and nothing reads it before the copy has landed
        return dev
    if pin and not host.is_pinned():
        host = host.pin_memory()
    return host.to(device, non_blocking=True)


def copy_into(dst: torch.Tensor, host: torch.Tensor) -> None:
    """`host`'s values into `dst`, which stays the tensor it is (a
    network's weight on the device, say). Where a staging copy waits
    (`copies_wait`), this one does too, before and after; elsewhere it is
    torch's own copy, which returns once it has landed."""
    wait = copies_wait(dst.device)
    if wait:
        torch.cuda.synchronize(dst.device)
    dst.copy_(host)
    if wait:
        torch.cuda.synchronize(dst.device)
