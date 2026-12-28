"""The HIP kernels built for the processor (tests/host_kernels.py): their
self-tests and the turns' entry points with no card, and that the harness sees
the faults it is there for. Each check has a process of its own, which a fault
ends."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import host_kernels
from wesnoth_ai import hip_attention_grad, hip_distance, hip_elementwise, hip_kernels, hip_turns
from wesnoth_ai.attention_distance import DistanceTerm

CPU = torch.device("cpu")


# ---------------------------------------------------------------------
# The checks, by name: `python test_host_kernels.py NAME`
# ---------------------------------------------------------------------

def the_kernels_in_use():
    with host_kernels.on_the_host():
        for bias in (False, True):
            hip_kernels._self_test(hip_kernels._kernels_for(CPU), CPU, bias=bias)
            hip_elementwise._self_test(hip_elementwise._kernels_for(CPU), CPU, with_bias=bias)
        hip_attention_grad._self_test(hip_attention_grad._BackwardKernels(CPU), CPU)
        assert hip_distance._backward_for(CPU) is not None


def the_turns_kernels():
    """Their self-tests, then both entry points on turns shaped like the
    games' against autograd's through the reference."""
    from tools.check_turn_kernels import game_turns
    from wesnoth_ai.turn_attention import reference_turn_attention, segment_masks
    with host_kernels.on_the_host():
        for d, distance in ((32, False), (64, True)):                       # the small network's heads, the larger one's
            t = game_turns(1, 2, d, CPU)
            got, want = ([x.detach().clone().to(dtype).requires_grad_() for x in (t.q, t.k, t.v, t.table)]
                         for dtype in (torch.float16, torch.float32))
            got[3] = got[3].detach().float().requires_grad_()
            out = hip_turns.hip_turn_attention_trainable(
                *got[:3], t.lives, DistanceTerm(got[3], t.places) if distance else None)
            term = DistanceTerm(want[3], t.places) if distance else None
            right = reference_turn_attention(*want[:3], t.cu_host,
                                             segment_masks(t.lives.codes, t.cu_host, torch.float32, term))
            out.backward(t.g)
            right.backward(t.g.float())
            for a, b in ((out, right), *((x.grad, y.grad) for x, y in list(zip(got, want))[:3 + distance])):
                assert (a.float() - b).abs().max() < hip_distance._SELF_TEST_REL * b.abs().max()
            kernels = hip_turns._forward_for(CPU, distance)
            assert hip_turns.forward_errors(kernels, t)["decision by decision"] == 0.0


def _forward(change=lambda source: source, spoil=lambda blocks: None):
    t = hip_turns.fixed_turns(32, CPU, seed=1)
    assert hip_turns.tables_of(t.lives, 32).forward.table[-1, 3] % 2, "the last list ends with one row of a pair"
    with host_kernels.on_the_host(change), torch.no_grad():
        with host_kernels.mock.patch.object(hip_turns, "_self_test_forward", lambda *_: None):
            spoil(hip_turns.tables_of(t.lives, 32).forward)
            hip_turns.hip_turn_attention(t.q, t.k, t.v, t.lives, DistanceTerm(t.table, t.places))


def _tiled(change):
    """The attention over whole segments, whose tiles go through shared
    memory; one segment has fewer rows than a block has threads."""
    (q, k, v), _, places, table, cu_host, cu = hip_distance.fixed_problem([150, 20], 3, 32, CPU, 1)
    with host_kernels.on_the_host(change), torch.no_grad():
        with host_kernels.mock.patch.object(hip_distance, "_self_test_forward", lambda *_: None):
            hip_distance.hip_distance_attention(q, k, v, cu, 150, DistanceTerm(table, places))


def _replaced(old: str, new: str):
    def change(source: str) -> str:
        assert old in source
        return source.replace(old, new, 1)
    return change


def a_list_that_names_the_row_after_the_last():
    def spoil(blocks):
        blocks.rows[-1] = int(blocks.rows.max()) + 1
    _forward(spoil=spoil)


def a_list_that_names_the_row_before_the_first():
    def spoil(blocks):
        blocks.rows[0] = -1
    _forward(spoil=spoil)


def a_list_read_past_its_end():
    _forward(_replaced("b = list[two ? j + 1 : j];", "b = list[j + 1];"))


def a_tile_wider_than_its_shared_memory():
    _tiled(_replaced("__shared__ int Kn[DIST ? BK : 1];", "__shared__ int Kn[DIST ? BK - 1 : 1];"))


def a_missing_barrier():
    _tiled(_replaced("DIST_NOWHERE;\n        }\n        __syncthreads();", "DIST_NOWHERE;\n        }"))


def threads_that_part_at_a_barrier():
    _tiled(_replaced("if (q0 >= n) return;", "if (q0 >= n || tid >= n) return;"))


# ---------------------------------------------------------------------
# The tests
# ---------------------------------------------------------------------

def _run(check, folder: Path) -> subprocess.CompletedProcess:
    """`check` in a process of its own, whose temporary files go to `folder`:
    one that dies leaves them."""
    if host_kernels.clang_path() is None:
        pytest.skip("needs clang")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent),
           **{name: str(folder) for name in ("TMPDIR", "TEMP", "TMP")}}
    return subprocess.run([sys.executable, __file__, check.__name__], capture_output=True, text=True, timeout=300, env=env)


@pytest.mark.slow                                            # 10 to 12 s each on CI; a new kernel runs them by hand
@pytest.mark.parametrize("check", [the_kernels_in_use, the_turns_kernels], ids=lambda f: f.__name__)
def test_the_kernels_are_right_on_the_processor(check, tmp_path):
    done = _run(check, tmp_path)
    assert done.returncode == 0, f"{done.returncode}: {done.stderr[-3000:]}"


@pytest.mark.parametrize("fault, said", [
    (a_list_that_names_the_row_after_the_last, None), (a_list_that_names_the_row_before_the_first, None),
    (a_list_read_past_its_end, None), (a_tile_wider_than_its_shared_memory, None),
    (a_missing_barrier, "depends on the order"), (threads_that_part_at_a_barrier, "do not come to the same barrier"),
], ids=lambda x: getattr(x, "__name__", ""))
def test_a_fault_ends_the_check(fault, said, tmp_path):
    """Outside memory, by the page nobody may touch or clang's trap: the
    process dies with no word of Python's. The rest: by an assertion."""
    done = _run(fault, tmp_path)
    assert done.returncode != 0
    if said is None:
        assert "Traceback" not in done.stderr, done.stderr[-3000:]
    else:
        assert said in done.stderr


if __name__ == "__main__":
    globals()[sys.argv[1]]()
