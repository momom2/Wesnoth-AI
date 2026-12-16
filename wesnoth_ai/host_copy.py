"""Host data onto the device: the one place the passes' staging copies are made.

On a CUDA build the host buffer is pinned and the copy does not wait, so
the host goes on staging while the device works.

On a ROCm build the copy waits: the device's queue is drained, the copy
is made from ordinary memory, and the call returns once it has landed.
There a copy from a pinned buffer is not carried out when it is asked
for, only when something forces the queue, and a walk whose copies are
not waited for faults the RX 6600 once its launches do not wait either.
With each copy waited for, the rest of the walk runs without waiting
(training/metrics/wait_cause_20261216/README.md).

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
