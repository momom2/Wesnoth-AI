"""Data between the host and the device: the one place the passes' copies
of it are made.

On a CUDA build the host buffer is pinned and the copy does not wait, so
the host goes on staging while the device works.

On a ROCm build a copy to the device waits: the device's queue is drained,
the copy is made from ordinary memory, and the call returns once it has
landed. A walk whose copies were not waited for faulted the RX 6600 once
its launches did not wait either; with each copy waited for, the rest of
the walk ran without waiting. The runtime's source gives the way: on
Windows a copy runs on an engine of its own, and what makes a kernel wait
for it is cleared when torch drops a pinned tensor that a non-waiting copy
read (training/metrics/wait_cause_20261216/README.md). So no pinned tensor
is made here on such a build, and nothing is left to that wait.

A read from the device (`to_host`) waits for the device's queue first on a
ROCm build whose runtime does not drain it before a read by itself
(`reads_wait`): neither `AMD_SERIALIZE_COPY` nor the wait after each launch
is set, as in the copies-in-queue mode that the teaching's legs run in
(training/metrics/no_drain_20261219/README.md). Under either setting the
runtime drains it, and the read is torch's alone.

The match server stages its own buffers (tools/serve_stage.py,
wesnoth_ai/server_priors.py): it waits for the device once a batch and
has served every desktop match that way.
"""
from __future__ import annotations

import os
import sys
from typing import Mapping, Optional

import torch


def copies_wait(device: torch.device) -> bool:
    """Whether a staging copy to `device` waits for it: a ROCm build's GPU."""
    return device.type == "cuda" and torch.version.hip is not None


def _atoi(text: str) -> int:
    """C's `atoi`, as the runtime reads a number from a setting
    (`rocclr/utils/flags.cpp:179`, "*(int*)value_ = atoi(value);"): leading
    white space, a sign, then the decimal digits up to the first other
    character; 0 when there are none ("0x3" reads 0, "3 waits" reads 3). Out
    of an int's range it is held at the range's end, as Windows' atoi does."""
    s = text.lstrip(" \t\n\v\f\r")
    sign = -1 if s[:1] == "-" else 1
    s = s[1:] if s[:1] in ("-", "+") else s
    digits = len(s) - len(s.lstrip("0123456789"))
    n = sign * int(s[:digits]) if digits else 0
    return max(-(1 << 31), min((1 << 31) - 1, n))


def _flag(env: Mapping[str, str], name: str) -> int:
    """A runtime setting's number, read as the runtime reads it (`_atoi`);
    0 when unset."""
    value = env.get(name)
    return 0 if value is None else _atoi(value)


def _switch(env: Mapping[str, str], name: str, default: bool) -> bool:
    """A runtime on/off setting, read as the runtime reads it: "true", or a
    number that `atoi` reads as other than 0 (`rocclr/utils/flags.cpp:174`,
    "(strcmp(value, "true") == 0 || atoi(value) != 0)"); `default` when
    unset. So "yes" and "TRUE" read off, and "2" on."""
    value = env.get(name)
    return default if value is None else value == "true" or _atoi(value) != 0


def runtime_drains_before_reads(env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether the HIP runtime drains the device's queue by itself before a
    read from the device is queued. `env`: this process's environment,
    which the runtime reads at its start. At rocm-systems 7da43026
    (projects/clr), it does under:
    - `AMD_SERIALIZE_COPY` bit 0x1, which every read, write, fill and copy
      command carries (`rocclr/platform/command.hpp:585` and `:625`) and
      on which `HostQueue::append` finishes the queue first ("if
      ((command.getWaitBits() & 0x1) != 0) { finish(); }",
      `commandqueue.cpp:318-320`). Only off direct dispatch, which submits
      a command without `append` (`command.cpp:394-433`) and is on by
      default on Linux only (`flags.hpp:174`, "IS_LINUX");
    - the wait after each launch: a launch's wait bits are
      "AMD_SERIALIZE_KERNEL | (HIP_LAUNCH_BLOCKING << 1)"
      (`command.cpp:457-458`), and bit 0x2 finishes the queue once the
      command is queued (`:439-442`), so no launch is pending when the
      read is.
    Each setting is read as the runtime reads it (`_flag`, `_switch`)."""
    env = os.environ if env is None else env
    direct = _switch(env, "AMD_DIRECT_DISPATCH", sys.platform.startswith("linux"))
    before_copies = bool(_flag(env, "AMD_SERIALIZE_COPY") & 0x1) and not direct
    after_launches = bool(_flag(env, "AMD_SERIALIZE_KERNEL") & 0x2) or bool(_flag(env, "HIP_LAUNCH_BLOCKING") & 0x1)
    return before_copies or after_launches


def reads_wait(device: torch.device, env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether `to_host` drains `device`'s queue before a read: on a ROCm
    build's GPU whose runtime does not (`runtime_drains_before_reads`)."""
    return copies_wait(device) and not runtime_drains_before_reads(env)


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


def to_host(t: torch.Tensor, dtype: Optional[torch.dtype] = None, copy: bool = False) -> torch.Tensor:
    """`t` in main memory, as `t.to("cpu", dtype, copy=copy)` (the tensor
    itself when it is there already and nothing else is asked). Where the
    runtime does not drain the device's queue before a read (`reads_wait`),
    this does, so every operation queued before the read is done when it
    is made. The read is torch's, into ordinary memory, and the call
    returns once it has landed: on Windows the runtime waits for such a
    copy (`hipamd/src/hip_memory.cpp:766`, "isHostAsync &=
    AMD_DIRECT_DISPATCH ? true : false;", then `:798-799`,
    `finishCommand`)."""
    if reads_wait(t.device):
        torch.cuda.synchronize(t.device)
    return t.to(device="cpu", dtype=dtype, copy=copy)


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
