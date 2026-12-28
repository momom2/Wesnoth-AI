"""The attention kernels of a turn read as one sequence
(wesnoth_ai/hip_turns.py), checked and timed on the card. For a stop of the
training: nothing else may run on the card.

    set HIP_VISIBLE_DEVICES=1
    set AMD_SERIALIZE_KERNEL=3
    python tools/check_turn_kernels.py

Three parts, in under two minutes. The first that fails ends the run with the
exit code 1:

1. The four modules are built (the forward and the backward, without the
   distance term and with it), and each kernel's registers and scratch bytes
   a thread printed, as the runtime reports them. Scratch means that the
   compiler spilled registers, which makes a kernel several times slower: it
   fails the check.
2. Each error of the modules' self-tests is printed beside its bound, then
   the same errors on turns shaped like the games' (`game_turn`), the ones
   the next part times. The library must then serve the kernels, which runs
   its self-tests again its own way.
3. The forward with its log-sum-exp and the backward are timed on batches of
   such turns through the trainable entry points: the kernels in use, which
   compute every pair of a segment's rows, and the turns'. Each time is the
   best of ROUNDS interleaved rounds, the mean of REPS calls.

The rates count 4 flops a pair, head and dimension in the forward (Q.K^T and
P.V) and 2.5 times that in the backward (FlashAttention-2's count), as
training/metrics/hip_backward_20261029 does. The turns' kernels have two: over
the pairs that count, which is the work asked for, and over the pairs their
blocks compute, which compares with the rate of the kernels in use.

No launch may come near the 2 s that reset the display: each call is first
made on one turn, and the check stops if a batch would then take LIMIT_MS.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wesnoth_ai.attention_distance import DistanceTerm
from wesnoth_ai.hip_attention_grad import (
    _DQ_BK, _DQ_QPT, _KV_BQ, _KV_KPT, hip_varlen_attention_trainable, hip_varlen_backward_applies,
)
from wesnoth_ai.hip_distance import (
    _SELF_TEST_REL, _SELF_TEST_TOL, hip_distance_attention_trainable, hip_distance_backward_applies,
)
from wesnoth_ai.hip_kernels import _BK, _NT, _QPT, HEAD_DIMS
from wesnoth_ai.hip_turns import (
    TurnBackward, TurnForward, Turns, backward_errors, fixed_turns, forward_errors, hip_turn_attention_trainable,
    hip_turn_backward_applies, turn_problem,
)
from wesnoth_ai.turn_attention import NEVER, read_blocks, turn_blocks

SHAPES = ((12, 32), (16, 64))        # (heads, head size): the small network's and the larger one's
TURNS = (3, 5)                       # turns a batch, the fewest and the most
ROUNDS, REPS = 5, 10
LIMIT_MS = 200.0


def game_turn(rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """The rows' births and deaths in a turn shaped like the games', whose
    hexes are read again within 5 of a unit that changed: the whole board at
    the first decision (380 hexes and about 95 other rows), about 13 decisions
    of about 105 rows each, then a last one of 64. A later decision reads a
    stretch of the board's hexes again, whose rows it replaces, and brings 30
    others that die at the next one."""
    hexes, others, decisions = 380, 30, int(rng.integers(12, 15))
    births, deaths = [np.zeros(hexes, dtype=np.int64)], [np.full(hexes, NEVER)]
    at = np.stack([np.zeros(hexes, dtype=np.int64), np.arange(hexes)])                  # where each hex's row in force is
    for t in range(1, decisions + 1):
        n = int(rng.integers(50, 101))
        first = int(rng.integers(0, hexes - n))
        for b, i in at[:, first:first + n].T:
            deaths[b][i] = t
        at[:, first:first + n] = np.stack([np.full(n, t), np.arange(n)])
        births.append(np.full(n + others, t))
        deaths.append(np.where(np.arange(n + others) < n, NEVER, t + 1))
    births[0], deaths[0] = np.zeros(hexes + others + 64, dtype=np.int64), np.concatenate(
        [deaths[0], np.full(others, 1), np.full(64, decisions + 1)])                    # the units, and the memory's rows
    births.append(np.full(64, decisions + 1))
    deaths.append(np.full(64, NEVER))
    return np.concatenate(births), np.concatenate(deaths)


def game_turns(count: int, heads: int, d: int, device: torch.device, seed: int = 0) -> Turns:
    """A batch of `count` such turns."""
    rng = np.random.default_rng(seed)
    births, deaths = zip(*(game_turn(rng) for _ in range(count)))
    return turn_problem(births, deaths, heads, d, device, seed)


@dataclass
class Pairs:
    """Pairs of rows a head: all of the turns', those that count, and those
    that the turns' kernels compute (a block computes its threads' rows over
    whole tiles, there or not)."""
    total: float = 0
    counted: float = 0
    forward: float = 0
    backward: float = 0


def pairs_of(turns: Turns, d: int) -> Pairs:
    """`turns`' pairs. The backward's are the mean of its two kernels', by
    their work a pair (dq sums S, dP and dQ, dkdv S, dP, dK and dV)."""
    life, cu_host = turns.lives.host, turns.cu_host

    def computed(rows: int, others: np.ndarray, tile: int) -> int:
        return rows * int((-(-others // tile) * tile).sum())

    def by_queries(rows: int, tile: int) -> int:
        return computed(rows, turn_blocks(life, cu_host, rows).table[:, 3], tile)

    def by_keys(rows: int, tile: int) -> int:
        table = read_blocks(life, cu_host, rows).table
        return computed(rows, table[:, 3] - table[:, 2], tile)

    asked = turn_blocks(life, cu_host, 1).table
    return Pairs(total=float((np.diff(cu_host) ** 2).sum()), counted=float(asked[:, 3].sum()),
                 forward=by_queries(_NT * _QPT[d], _BK),
                 backward=(3 * by_queries(_NT * _DQ_QPT[d], _DQ_BK) + 4 * by_keys(_NT * _KV_KPT[d], _KV_BQ[d])) / 7)


# ---------------------------------------------------------------------
# The kernels and their errors
# ---------------------------------------------------------------------

def _resources_pass(kernels, what: str) -> bool:
    print(f"  {what}:")
    spills = False
    for name, r in kernels.resources().items():
        spills |= r["scratch_bytes"] > 0
        print(f"    {name:10s} {r['registers']:4d} registers, {r['scratch_bytes']} scratch bytes"
              + ("   SPILLS" if r["scratch_bytes"] else ""), flush=True)
    return not spills


def _errors_pass(errors: Dict[str, float], bound: float, what: str) -> bool:
    ok = all(e <= bound for e in errors.values())                 # a not-a-number is above any bound
    print(f"  {what}: " + ", ".join(f"{name} {e:.1e}" for name, e in errors.items())
          + f"   (bound {bound:.0e}{'' if ok else ', FAILED'})", flush=True)
    return ok


def check(device: torch.device) -> bool:
    """Parts 1 and 2 (module docstring); True when everything passes."""
    ok = True
    for distance in (False, True):
        print(f"The turns' kernels {'with' if distance else 'without'} the distance term", flush=True)
        fwd, bwd = TurnForward(device, distance), TurnBackward(device, distance)
        ok &= _resources_pass(fwd, "the forward") & _resources_pass(bwd, "the backward")
        problems = [(f"head size {d}, the self-test's turns", fixed_turns(d, device)) for d in HEAD_DIMS]
        problems += [(f"head size {d}, turns like the games'", game_turns(min(TURNS), heads, d, device))
                     for heads, d in SHAPES]
        for what, turns in problems:
            ok &= _errors_pass(forward_errors(fwd, turns), _SELF_TEST_TOL, f"{what}, absolute")
            ok &= _errors_pass(backward_errors(fwd, bwd, turns), _SELF_TEST_REL, f"{what}, relative")
        served = all(hip_turn_backward_applies(device, torch.float16, d, distance) for d in HEAD_DIMS)
        print(f"  the library {'serves them' if served else 'does not serve them: FAILED'}", flush=True)
        ok &= served
    return ok


# ---------------------------------------------------------------------
# The times
# ---------------------------------------------------------------------

Attention = Callable[..., torch.Tensor]


def _attentions(turns: Turns, distance: bool) -> Tuple[Dict[str, Attention], List[torch.Tensor]]:
    """The trainable attention of `turns` by the kernels in use and by the
    turns', and the tensors to take its gradient in."""
    leaves = [t.detach().requires_grad_(True) for t in (turns.q, turns.k, turns.v)]
    rows, longest = turns.cu_host[-1], int(np.diff(turns.cu_host).max())
    if not distance:
        return {"in use": lambda: hip_varlen_attention_trainable(*leaves, turns.cu, longest, rows),
                "turns'": lambda: hip_turn_attention_trainable(*leaves, turns.lives)}, leaves
    term = DistanceTerm(turns.table.detach().requires_grad_(True), turns.places)
    return {"in use": lambda: hip_distance_attention_trainable(*leaves, turns.cu, longest, term, rows),
            "turns'": lambda: hip_turn_attention_trainable(*leaves, turns.lives, term)}, leaves + [term.table]


def _call_ms(attention: Attention, leaves: List[torch.Tensor], g: torch.Tensor, reps: int) -> Tuple[float, float]:
    """Milliseconds a call of the forward and of the backward, `reps` calls of
    each between two synchronizations."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = [attention() for _ in range(reps)]
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for out in outs:
        torch.autograd.grad(out, leaves, g)
    torch.cuda.synchronize()
    return 1000 * (t1 - t0) / reps, 1000 * (time.perf_counter() - t1) / reps


def time_batch(count: int, heads: int, d: int, distance: bool, device: torch.device) -> None:
    """Part 3 for one batch of `count` turns."""
    one = game_turns(1, heads, d, device)
    attentions, leaves = _attentions(one, distance)
    for name, attention in attentions.items():
        _call_ms(attention, leaves, one.g, 1)                      # the first call also loads the code
        slowest = max(_call_ms(attention, leaves, one.g, 1))
        if slowest * count > LIMIT_MS:
            raise RuntimeError(f"the kernels {name} take {slowest:.0f} ms on one turn: a batch of {count} is not launched")
    turns = game_turns(count, heads, d, device)
    attentions, leaves = _attentions(turns, distance)
    best = {name: (float("inf"), float("inf")) for name in attentions}
    for _ in range(ROUNDS):
        for name, attention in attentions.items():
            best[name] = tuple(min(a, b) for a, b in zip(best[name], _call_ms(attention, leaves, turns.g, REPS)))
    pairs = pairs_of(turns, d)
    print(f"{heads} heads of {d}, {'with' if distance else 'without'} the distance term, {count} turns of "
          f"{turns.cu_host[-1] / count:.0f} rows: {pairs.counted / pairs.total:.0%} of the pairs count")
    for i, (what, flops, computed) in enumerate((("forward", 4, pairs.forward), ("backward", 10, pairs.backward))):
        used, own = best["in use"][i], best["turns'"][i]

        def rate(pairs_a_head: float, ms: float) -> float:
            return flops * d * heads * pairs_a_head / ms / 1e9     # Tflop/s

        print(f"    {what:8s}  in use {used:6.2f} ms, {rate(pairs.total, used):4.1f} Tflop/s   turns' {own:6.2f} ms, "
              f"{rate(pairs.counted, own):4.1f} on the pairs that count, {rate(computed, own):4.1f} on the "
              f"{computed / pairs.counted:.2f} times as many computed   {own / used:.2f} of the time", flush=True)


def run(device: torch.device) -> int:
    """The three parts (module docstring); the exit code."""
    start = time.perf_counter()
    if not check(device):
        print("FAILED: a check above, so nothing was timed")
        return 1
    for d in HEAD_DIMS:
        if not (hip_varlen_backward_applies(device, torch.float16, d)
                and hip_distance_backward_applies(device, torch.float16, d)):
            print("FAILED: the kernels in use are not served")
            return 1
    for heads, d in SHAPES:
        for distance in (False, True):
            for count in TURNS:
                time_batch(count, heads, d, distance, device)
    print(f"All checks pass ({time.perf_counter() - start:.0f} s)")
    return 0


def main() -> int:
    if torch.version.hip is None or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        print("This needs the ROCm build of torch and one visible card: HIP_VISIBLE_DEVICES=1 on the desktop.")
        return 2
    logging.basicConfig(level=logging.INFO, format="  %(message)s")          # the library says what it does not serve, and why
    device = torch.device("cuda", 0)
    print(f"{torch.cuda.get_device_name(device)} ({torch.cuda.get_device_properties(device).gcnArchName}), torch "
          f"{torch.__version__}, AMD_SERIALIZE_KERNEL={os.environ.get('AMD_SERIALIZE_KERNEL', 'unset')}", flush=True)
    return run(device)


if __name__ == "__main__":
    sys.exit(main())
