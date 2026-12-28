"""The packed trunk's float16 weights read from a copy (wesnoth_ai/fp16_weights.py,
WesnothModel.autocast_with_copy), on the CPU under its float16 autocast: every
parameter's gradient is autocast's to the bit, over several steps with the
weights moved between them, however the forwards fall into autocast blocks; the
copy is not read where it would not be (inside another autocast block, outside a
recomputation); a recomputed step casts no weight of the trunk; a server's
network, whose float32 weights were released, answers from the copy alone; and
the teaching reads the copy, takes the same steps and saves the same state."""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import fp16_weights  # noqa: E402
from wesnoth_ai import game_core as gc  # noqa: E402
from wesnoth_ai.attention_distance import DistanceTerm, place_codes  # noqa: E402
from wesnoth_ai.model import WesnothModel  # noqa: E402
from wesnoth_ai.packed_trunk import PackedIndex, PackedTrunkWeights  # noqa: E402

CPU = torch.device("cpu")
LENGTHS = (7, 11, 5)
STEPS, TIME_STEPS = 3, 3
needs_core = pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")


def _model(seed: int = 0) -> WesnothModel:
    torch.manual_seed(seed)
    return WesnothModel(d_model=32, num_layers=2, num_heads=4, d_ff=64).eval()


def _index() -> PackedIndex:
    cu = np.concatenate([[0], np.cumsum(LENGTHS)]).astype(np.int64)
    return PackedIndex(src=None, kind=None, actor=None, hex=None, unit=None, glob=None,
                       cu_seqlens=torch.tensor(cu, dtype=torch.int32), cu_host=cu.tolist(), max_len=max(LENGTHS))


class _TrunkCasts(TorchDispatchMode):
    """Counts the float32 to float16 casts of the trunk's parameters:
    autocast's, and the copy's when it is made (`.to`) or made again in
    place (`copy_`)."""

    def __init__(self, model: WesnothModel):
        super().__init__()
        self.storages = {p.untyped_storage().data_ptr() for p in model.encoder.parameters()}
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten._to_copy.default:
            src, half = args[0], kwargs.get("dtype") == torch.float16
        elif func is torch.ops.aten.copy_.default:
            src, half = args[1], args[0].dtype == torch.float16
        else:
            src, half = None, False
        if half and src.dtype == torch.float32 and src.untyped_storage().data_ptr() in self.storages:
            self.count += 1
        return func(*args, **kwargs)


def _steps(copy: bool, shape: str, watch: bool = False):
    """STEPS steps of a two-layer trunk, each the sum of TIME_STEPS forwards'
    losses, one backward and an Adam step that writes the weights in place:
    each step's gradients and the casts of the trunk's weights counted."""
    model = _model()
    trunk = list(model.encoder.parameters())
    opt = torch.optim.Adam(trunk, lr=1e-2)
    model.recompute_layers_from = 0 if shape == "recomputed, layers in turn" else None
    grads, casts = [], 0

    def block():
        return (model.autocast_with_copy("cpu", torch.float16, True) if copy
                else torch.autocast("cpu", dtype=torch.float16))

    def loss_of(x, w):
        return (model._packed_layers(x, _index()).float() * w).sum()

    def step(x, w):
        with block():
            return loss_of(x, w)

    for s in range(STEPS):
        torch.manual_seed(100 + s)
        xs = [torch.randn(sum(LENGTHS), 32) for _ in range(TIME_STEPS)]
        ws = [torch.randn(sum(LENGTHS), 32) for _ in range(TIME_STEPS)]
        opt.zero_grad(set_to_none=True)
        counter = _TrunkCasts(model) if watch else None
        with counter if watch else contextlib.nullcontext():
            if shape == "each forward its own block":
                loss = sum(step(x, w) for x, w in zip(xs, ws))
            elif shape == "every forward in one block":
                with block():
                    loss = sum(loss_of(x, w) for x, w in zip(xs, ws))
            elif shape.startswith("recomputed"):
                loss = sum(checkpoint(step, x, w, use_reentrant=False) for x, w in zip(xs, ws))
            elif shape == "inside an enabled autocast":
                with torch.autocast("cpu", dtype=torch.float16):
                    loss = sum(checkpoint(step, x, w, use_reentrant=False) for x, w in zip(xs, ws))
            elif shape == "inside a disabled autocast":
                with torch.autocast("cpu", enabled=False):
                    loss = sum(step(x, w) for x, w in zip(xs, ws))
            loss.backward()
        casts += counter.count if watch else 0
        grads.append([p.grad.clone() for p in trunk])
        opt.step()                      # in place, without weights_changed: the copy must see it
    return grads, casts, model


SHAPES = ["each forward its own block", "every forward in one block", "recomputed, layers together",
          "recomputed, layers in turn", "inside an enabled autocast", "inside a disabled autocast"]
INSIDE = ("inside an enabled autocast", "inside a disabled autocast")    # where the copy is not read


@pytest.mark.parametrize("shape", SHAPES)
def test_the_copy_gives_each_parameter_autocasts_gradient_to_the_bit(shape):
    """Under autocast a weight is cast once a block, and the gradients of
    its reads in the block are added in float16 before the cast back:
    whether a step's forwards stand in one block or several, are
    recomputed with their layers together or in turn, or stand inside
    another autocast block, enabled or not (where the copy is not read),
    the copy's gradients are autocast's to the bit, step after step, the
    weights written in place by the optimizer between two steps."""
    ref, _, _ = _steps(False, shape)
    got, _, model = _steps(True, shape)
    for k, (a, b) in enumerate(zip(ref, got)):
        assert len(a) == len(b) == 2 * 12
        assert all(torch.equal(x, y) for x, y in zip(a, b)), f"step {k + 1}"
    # The copy is the fused fp16 loop's: one copy is held, not a second.
    held = list(model._weight_copies)
    assert held == ([] if shape in INSIDE else [(torch.float16, torch.float32)])


def test_inside_a_disabled_autocast_the_copy_would_not_be_autocasts(monkeypatch):
    """Inside a disabled autocast block autocast keeps a weight's cast from
    one of its blocks to the next, so one cast takes the gradients of all
    of them, added in float16: a copy read in each block would add them in
    float32 and give another gradient. That is why the copy is read only
    in a block opened outside any other, or in a recomputation."""
    ref, _, _ = _steps(False, "inside a disabled autocast")
    monkeypatch.setattr(fp16_weights, "reads_copy", lambda device_type, dtype, enabled: (
        enabled and dtype == torch.float16 and not torch.is_autocast_enabled(device_type)))
    got, _, model = _steps(True, "inside a disabled autocast")
    assert list(model._weight_copies) == [(torch.float16, torch.float32)]       # the copy was read
    assert not all(torch.equal(x, y) for a, b in zip(ref, got) for x, y in zip(a, b))


def test_a_recomputed_step_casts_the_trunks_weights_once_a_step():
    """Autocast casts every linear weight and bias of the trunk in each of a
    recomputed step's two forwards, at every time step. With the copy each
    is cast once a step, when the copy is made again after the optimizer
    moved the weights, and in neither forward where a step keeps its layers
    together. With its layers in turn, each layer's own recomputation casts
    them as well, in the block autocast opens for it after the step's block
    has closed."""
    per_forward = 2 * 8                       # two layers, four linears with a bias each
    _, old, _ = _steps(False, "recomputed, layers together", watch=True)
    assert old == STEPS * TIME_STEPS * 2 * per_forward
    _, together, _ = _steps(True, "recomputed, layers together", watch=True)
    assert together == STEPS * per_forward
    _, in_turn, _ = _steps(True, "recomputed, layers in turn", watch=True)
    assert in_turn == STEPS * per_forward + STEPS * TIME_STEPS * per_forward


def test_the_copy_follows_the_weights_however_they_are_written():
    """The block makes the copy again where the weight version moved
    (load_state_dict, weights_changed) or any parameter of the trunk was
    written in place or replaced since: what a forward reads is the
    parameters' cast, never an older one."""
    model, x = _model(), torch.randn(sum(LENGTHS), 32)

    def both():
        with torch.no_grad():
            with torch.autocast("cpu", dtype=torch.float16):
                ref = model._packed_layers(x, _index())
            with model.autocast_with_copy("cpu", torch.float16, True):
                got = model._packed_layers(x, _index())
        return torch.equal(ref, got)

    assert both()
    w = model._weight_copies[(torch.float16, torch.float32)]
    linear1 = model.encoder.layers[1].linear1
    with torch.no_grad():
        linear1.weight.add_(0.25)                                         # in place, nothing told
    assert not w.holds(model.encoder) and both() and w.holds(model.encoder)
    state = {k: v + 0.5 for k, v in model.state_dict().items()}
    model.load_state_dict(state, assign=True)                              # new tensors
    assert not w.holds(model.encoder) and both() and w.holds(model.encoder)
    assert model._weight_copies[(torch.float16, torch.float32)] is w


def test_the_block_reads_the_copy_only_where_autocast_would_cast():
    """Outside a float16 autocast (another dtype, or switched off inside
    the block) the linears read their parameters, as autocast leaves them
    then; a block opened with autocast off is torch's own."""
    model, x = _model(), torch.randn(sum(LENGTHS), 32)
    with model.autocast_with_copy("cpu", torch.bfloat16, True):
        assert model._trunk_casts is None
    with model.autocast_with_copy("cpu", None, False):
        assert model._trunk_casts is None and not torch.is_autocast_enabled("cpu")
    assert not model._weight_copies
    with model.autocast_with_copy("cpu", torch.float16, True):
        assert model._trunk_casts is not None
        with torch.autocast("cpu", enabled=False):
            assert model._packed_layers(x, _index()).dtype == torch.float32
    assert model._trunk_casts is None


@pytest.mark.parametrize("term", [False, True], ids=["without the distance term", "with it"])
def test_a_released_network_answers_from_the_copy_alone(term):
    """WesnothModel.release_trunk_weights: the packed trunk's rows are
    autocast's to the bit with every float32 weight of its linears made
    unreadable, they follow a load of other weights, and a gradient is
    refused."""
    def network(seed):
        torch.manual_seed(seed)
        return WesnothModel(d_model=32, num_layers=2, num_heads=4, d_ff=64, attention_distance=term).eval()
    x, index = torch.randn(sum(LENGTHS), 32, generator=torch.Generator().manual_seed(7)), _index()
    places = torch.from_numpy(place_codes(np.arange(len(x)) % 5, np.arange(len(x)) // 5))

    def rows(model):
        with torch.autocast("cpu", dtype=torch.float16):
            return (model._distance_layers(x, index, DistanceTerm(model.distance_table, places)) if term
                    else model._inference_layers(x, index))
    model, other = network(0), network(1)
    with torch.no_grad():
        plain, others = rows(model), rows(other)
        model.release_trunk_weights(CPU)
        for name, p in model.encoder.named_parameters():
            if "norm" not in name:
                p.data.fill_(float("nan"))
        assert torch.equal(rows(model), plain) and not torch.equal(plain, others)
        model.load_state_dict(other.state_dict())
        assert torch.equal(rows(model), others)
    with pytest.raises(RuntimeError, match="no gradient"):
        rows(model)


def test_a_released_networks_blocks_read_one_copy(monkeypatch):
    """The float32 weights of a served network go to the processor and its
    copy stays on the card: a block must not make it again for where the
    weights are, nor the forward in it for where the copy was (each batch of
    the turn form's server did both, 2026-12-28). `cpu:0` stands for the card."""
    model, x, card = _model(), torch.randn(sum(LENGTHS), 32), torch.device("cpu:0")
    model.release_trunk_weights(CPU)
    model._released_on = card
    made, build = [], PackedTrunkWeights.build.__func__
    monkeypatch.setattr(PackedTrunkWeights, "build", classmethod(
        lambda cls, encoder, dtype, device, *a, **kw: made.append(device) or build(cls, encoder, dtype, device, *a, **kw)))
    for _ in range(3):
        with torch.no_grad(), model.autocast_with_copy("cpu", torch.float16, True):
            model._packed_layers(x, _index())
    assert made == [card]                               # the first one of this test's own making


@needs_core
@pytest.mark.parametrize("in_turn", [False, True], ids=["layers together", "layers in turn"])
def test_the_teaching_takes_the_same_steps_and_saves_the_same_state(tmp_path, monkeypatch, in_turn):
    """The teaching on the CPU as it runs on the card, its steps recomputed
    under the float16 autocast and its loss scaled: six steps, each step's
    gradient and every saved entry the same to the bit with the copy as
    with autocast's casts. Nothing of the copy is saved, so a teaching goes
    on from a state either made."""
    from test_pg_teach import _fresh, _run_dir, _teaching

    from tools.pg_game_pass import GamePass
    from tools.pg_teach import Teaching

    init, apply = GamePass.__init__, Teaching._apply

    def card_like(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.autocast = torch.float16
        self.recompute = True
        self.model.recompute_layers_from = self.config.recompute_layers_from

    def autocast_alone(self, device_type, dtype, enabled):
        return torch.autocast(device_type, dtype=dtype, enabled=enabled)

    games, run = _run_dir(tmp_path, 2)
    start = _fresh(tmp_path, games)
    called = fp16_weights.RegionCasts.__call__

    def taught(name, copy):
        grads, reads = [], []

        def counted(self, p):
            out = called(self, p)
            if out is not p:
                reads.append(1)
            return out

        def recorded(self, grad, decisions):
            grads.append({n: g.clone() for n, g in grad.items()})
            return apply(self, grad, decisions)

        with monkeypatch.context() as m:
            m.setattr(GamePass, "__init__", card_like)
            m.setattr(Teaching, "_apply", recorded)
            m.setattr(fp16_weights.RegionCasts, "__call__", counted)
            if not copy:
                m.setattr(WesnothModel, "autocast_with_copy", autocast_alone)
            out = tmp_path / name
            teaching = _teaching(out, start, run, 2, recompute_layers_from=0 if in_turn else None, streams=2,
                                 fp16=True)
            assert teaching.run() == 0
        # The step's forwards read the copy, or none do where autocast alone is the way.
        assert bool(reads) == copy
        return grads, torch.load(out / "state.pt", map_location="cpu", weights_only=True)

    ref, ref_state = taught("autocast", False)
    got, state = taught("copy", True)
    assert len(ref) == len(got) >= 6
    for k, (a, b) in enumerate(zip(ref, got)):
        assert set(a) == set(b) and all(torch.equal(a[n], b[n]) for n in a), f"step {k + 1}"
    assert state.keys() == ref_state.keys()
    _assert_same(state, ref_state)


def _assert_same(a, b, path="state") -> None:
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            _assert_same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for k, (x, y) in enumerate(zip(a, b)):
            _assert_same(x, y, f"{path}[{k}]")
    else:
        assert a == b, path
