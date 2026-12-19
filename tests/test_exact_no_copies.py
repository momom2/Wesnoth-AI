"""The pass's forms without a card-to-card copy
(training/metrics/one_copy_staging_20261218/DESIGN.md, note 1): the masked
log laws select their -inf entries with `where` (wesnoth_ai/own_loss.py),
the one action's column is a view (wesnoth_ai/pg_loss.py) and the running
maximum is written into its element (tools/pg_game_pass.py).

With the forms main had before swapped in (helpers.copy_forms), the loop's
pass, the teaching's steps and probes, and the laws' other readings give
the same bits: every loss, reading and gradient, -inf and zeros included.
A trace of the operations that become a card-to-card copy on the card finds
the old forms' 14 a recomputed time step at the three sites, and none left
there."""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import struct
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from helpers.copy_forms import CopyTrace, swapped_in  # noqa: E402
from wesnoth_ai import game_core as gc  # noqa: E402

needs_core = pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
CPU = torch.device("cpu")
WAYS = ("old", "new")


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.detach().reshape(-1).contiguous().view(torch.uint8)


def _bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """The same tensor to the bit: dtype, shape and every byte (so -0.0 is
    not 0.0, and -inf and NaN are compared as stored)."""
    return (a.dtype == b.dtype and a.shape == b.shape
            and torch.equal(_bytes(a), _bytes(b)))


def _float_bits(x: float, y: float) -> bool:
    return struct.pack("<d", x) == struct.pack("<d", y)


def _tensors(obj, prefix: str = ""):
    """(path, tensor) of every tensor in a nested state, in a fixed order."""
    if isinstance(obj, torch.Tensor):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            yield from _tensors(obj[k], f"{prefix}/{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _tensors(v, f"{prefix}/{i}")


def _traced(fn, anomaly: bool = False):
    """(fn(), its CopyTrace): the copies of a node's backward named by the
    node, and under `anomaly` by the forward's functions too."""
    trace = CopyTrace()
    with trace, (torch.autograd.detect_anomaly(check_nan=False) if anomaly else contextlib.nullcontext()):
        out = fn()
    return out, trace


def _fewer(old: Counter, new: Counter) -> dict:
    """What the old trace's counts hold beyond the new's, where they differ."""
    return {k: old[k] - new[k] for k in old.keys() | new.keys() if old[k] != new[k]}


def _group_takes(games, records, **config):
    """Every group of the loop's pass (tools/pg_game_pass.py) on `records`:
    [(its gradient, its sums, its loss)] and the time steps run."""
    from tools.pg_game_pass import GamePass, GamePassConfig
    p = GamePass(games.checkpoint, records, CPU, GamePassConfig(**config))
    takes, steps = [], 0
    try:
        for _, _, grad, r, _ in p.group_gradients():
            takes.append((grad, r["sums"].clone(), r["loss"]))
            steps += int(r["steps"])
    finally:
        p.loader.close()
    return takes, steps


def _unlike_takes(a, b) -> list:
    """Where two lists of `_group_takes` differ by a bit: [] when nowhere."""
    if len(a) != len(b):
        return [f"{len(a)} groups against {len(b)}"]
    out = []
    for k, ((g_a, s_a, l_a), (g_b, s_b, l_b)) in enumerate(zip(a, b)):
        if g_a.keys() != g_b.keys():
            out.append((k, "the parameters"))
        out += [(k, n) for n in g_a if n in g_b and not _bits(g_a[n], g_b[n])]
        out += [(k, "sums")] if not _bits(s_a, s_b) else []
        out += [(k, "loss")] if not _float_bits(l_a, l_b) else []
    return out


def _both_ways(fn, anomaly: bool = False):
    """{(way, traced): (fn(way, traced) under the way's forms, its CopyTrace
    or None)}: each way once plain and once traced."""
    out = {}
    for way in WAYS:
        for traced in (False, True):
            with swapped_in(way == "old"):
                out[way, traced] = (_traced(lambda: fn(way, traced), anomaly) if traced
                                    else (fn(way, traced), None))
    return out


@needs_core
@pytest.mark.parametrize("recompute, packed, a_step", [(True, True, 14), (False, False, 10)])
def test_the_loops_pass_reads_the_same_bits_with_no_copy_left_at_the_sites(tmp_path, recompute, packed, a_step):
    """The loop's pass (step 7's), each step recomputed in the backward on
    the packed trunk as on the card, and with every activation kept: each
    group's gradient, its six sums and its loss are the old forms' to the
    bit. A time step made 4 clones in masked_fill's forward, 4 in its
    recomputation and 4 in its backward, the copy of select's backward and
    the copy of the assigned maximum: 14, or 10 without the recomputation.
    The new forms make none of them and no other. The trace itself changes
    no bit."""
    from test_pg_game_pass import _games_with_results
    games, records, _ = _games_with_results(tmp_path)
    run = _both_ways(lambda way, traced: _group_takes(games, records, streams=2, group_decisions=40,
                                                      recompute=recompute, packed=packed))
    (old, steps), _ = run["old", False]
    (new, new_steps), _ = run["new", False]
    assert steps == new_steps > 0 and len(old) == len(new) > 2
    assert _unlike_takes(old, new) == []
    assert all(float(s[0]) > 0 and float(s[4]) > 0 for _, s, _ in old)      # the readings are read, not zeros
    assert _unlike_takes(run["old", True][0][0], old) == [] and _unlike_takes(run["new", True][0][0], new) == []
    old_trace, new_trace = run["old", True][1], run["new", True][1]
    forwards = 2 if recompute else 1
    assert old_trace.at_sites() == Counter({("masked_fill", "log_softmax_masked"): 4 * forwards * steps,
                                            ("copy_", "add_readings"): steps})
    assert new_trace.at_sites() == Counter()
    assert _fewer(old_trace.in_backward(), new_trace.in_backward()) == {
        ("masked_fill", "MaskedFillBackward0"): 4 * steps, ("select_backward", "SelectBackward0"): steps}
    assert len(old_trace.rows) - len(new_trace.rows) == a_step * steps


@needs_core
def test_the_teachings_steps_and_probes_read_the_same_bits_with_no_copy_left_at_the_sites(tmp_path, monkeypatch):
    """The teaching (tools/pg_teach.py) on the packed trunk, each step
    recomputed as on the card, with a held-out game probed every second
    step: every step's gradient, every line of log.jsonl and probe.jsonl
    but its times, and the saved state (the network, Adam's moments) are
    the old forms' to the bit. The old forms copied 14 times a time step
    of a step and 5 a time step of a probe (forward only); the new ones
    copy none of them and no other. The trace itself changes no bit."""
    import tools.pg_teach as pt
    from test_pg_teach import _fresh, _log, _run_dir, _teaching
    from tools.pg_game_pass import GamePassConfig
    games, run = _run_dir(tmp_path, 1)
    start = _fresh(tmp_path, games)
    monkeypatch.setattr(pt, "GamePassConfig", functools.partial(GamePassConfig, recompute=True))
    grads = {}
    apply = pt.Teaching._apply

    def kept(self, grad, decisions):
        grads.setdefault(self.out.name, []).append({n: g.clone() for n, g in grad.items()})
        return apply(self, grad, decisions)
    monkeypatch.setattr(pt.Teaching, "_apply", kept)

    def name(way, traced):
        return way + ("_traced" if traced else "")

    def teach(way, traced):
        t = _teaching(tmp_path / name(way, traced), start, run, 1, streams=2, packed=True, probe_games=1,
                      probe_every=2)
        return t.run(steps=6)
    runs = _both_ways(teach)
    assert all(status == 0 for status, _ in runs.values())

    def lines(folder, log):
        return [json.dumps({k: v for k, v in r.items() if k not in ("seconds", "apply_seconds", "time")},
                           sort_keys=True) for r in _log(tmp_path / folder, log)]

    def state(folder):
        return list(_tensors(torch.load(tmp_path / folder / "state.pt", weights_only=True)))

    def unlike(a, b) -> list:
        out = [] if len(grads[a]) == len(grads[b]) else ["the steps"]
        for k, (x, y) in enumerate(zip(grads[a], grads[b])):
            out += [(k, "the parameters")] if x.keys() != y.keys() else []
            out += [(k, n) for n in x if n in y and not _bits(x[n], y[n])]
        out += [log for log in ("log.jsonl", "probe.jsonl") if lines(a, log) != lines(b, log)]
        sa, sb = state(a), state(b)
        out += ["the state's entries"] if [p for p, _ in sa] != [p for p, _ in sb] else []
        return out + [p for (p, x), (_, y) in zip(sa, sb) if not _bits(x, y)]
    assert len(grads["new"]) >= 2 and len(lines("new", "probe.jsonl")) >= 2 and len(state("new")) > 10
    assert unlike("old", "new") == []
    assert unlike("old_traced", "old") == [] and unlike("new_traced", "new") == []

    steps = sum(r["time_steps"] for r in _log(tmp_path / "new"))
    old, new = runs["old", True][1], runs["new", True][1]
    probed = old.at_sites()[("copy_", "add_readings")] - steps            # the probes' time steps
    assert steps > 0 and probed > 0
    assert old.at_sites() == Counter({("masked_fill", "log_softmax_masked"): 8 * steps + 4 * probed,
                                      ("copy_", "add_readings"): steps + probed})
    assert new.at_sites() == Counter()
    assert _fewer(old.in_backward(), new.in_backward()) == {
        ("masked_fill", "MaskedFillBackward0"): 4 * steps, ("select_backward", "SelectBackward0"): steps}
    assert len(old.rows) - len(new.rows) == 14 * steps + 5 * probed


def _leaves(padded):
    """`padded` with each floating tensor a fresh leaf that asks for a
    gradient."""
    fields = {}
    for f in dataclasses.fields(padded):
        v = getattr(padded, f.name)
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            fields[f.name] = v.detach().clone().requires_grad_(True)
    return dataclasses.replace(padded, **fields)


def _readings(padded, other, packs, actions, compacts):
    """Every reading the laws give, with its gradient on `padded`'s
    leaves: the factor laws (their -inf entries kept), the class masses,
    the head scores, the KL to `other`, the probes' offsets, the loss at
    one action a row and at a teacher's top actions (the own rows'
    imitation, several actions a row), and log pi at several actions a
    row's first."""
    from test_pg_loss import _batch
    from wesnoth_ai import own_loss, pg_loss
    U = max(u for u, _, _ in padded.sizes)
    R = max(r for _, r, _ in padded.sizes)
    H = max(h for _, _, h in padded.sizes)
    T, W = padded.type_logits.shape[2], padded.weapon_logits.shape[2]
    batch = _batch(padded, packs, actions)
    targets = [own_loss.top_target(c.actor, c.kind, c.target, c.weapon, c.prior) for c in compacts]
    assert max(len(t.prior) for t in targets) > 1
    own = own_loss.stage_own_batch(list(range(len(packs))), list(packs), targets, U + R + 1, H, T, W, CPU)
    laws = pg_loss.factor_laws(padded, batch.views, batch.rows)
    offsets = torch.zeros(3, requires_grad=True)
    out = {f"law_{k}": getattr(laws, k) for k in pg_loss.LAW_KEYS}
    out.update({"class_masses": pg_loss.class_masses(padded, batch), "head_scores": pg_loss.head_scores(padded, batch),
                "legal_kl": pg_loss.legal_kl(padded, other, batch.views, batch.rows),
                "probed": pg_loss.action_log_probs(pg_loss.probe_offsets(padded, batch, offsets), batch),
                "pg_loss": pg_loss.pg_loss(padded, batch, torch.linspace(-1.0, 1.0, len(packs))),
                "own_loss": own_loss.own_policy_loss(padded, own),
                "first_of_several": pg_loss.action_log_probs(padded, own)})
    leaves = [getattr(padded, f.name) for f in dataclasses.fields(padded)
              if isinstance(getattr(padded, f.name), torch.Tensor) and getattr(padded, f.name).requires_grad]
    grads = {}
    for name, value in out.items():
        finite = torch.where(torch.isfinite(value), value, torch.zeros_like(value))
        weights = torch.linspace(0.5, 1.5, finite.numel()).view(finite.shape)
        grads[name] = torch.autograd.grad((finite * weights).sum(), leaves + [offsets], allow_unused=True,
                                          retain_graph=True)
    return out, grads


@needs_core
@pytest.mark.filterwarnings("ignore:Anomaly Detection has been enabled")
def test_the_laws_other_readings_are_the_same_bits_with_no_copy_left_at_the_sites():
    """The other callers of the masked log law and of log pi (the step
    search's and the evaluator's readings, wesnoth_ai/pg_loss.py; the own
    rows' imitation, wesnoth_ai/own_loss.py) on the suite's positions: each
    reading and its gradient on every logit is the old forms' to the bit,
    the laws' -inf entries and the gradients' zeros included. The new
    forms copy at the sites only where a batch holds several actions a
    row, whose first column `action_log_probs` still selects."""
    from test_pg_loss import _setup
    _, _, packs, padded, compacts, actions = _setup()
    other = dataclasses.replace(padded, **{f: getattr(padded, f) * 1.25 + 0.5
                                           for f in ("actor_logits", "type_logits", "target_logits")})
    run = _both_ways(lambda way, traced: _readings(_leaves(padded), other, packs, actions, compacts),
                     anomaly=True)

    def unlike(a, b) -> list:
        (values_a, grads_a), (values_b, grads_b) = a, b
        out = [k for k in values_a if not _bits(values_a[k].detach(), values_b[k].detach())]
        for name in grads_a:
            for i, (x, y) in enumerate(zip(grads_a[name], grads_b[name])):
                if (x is None) != (y is None) or (x is not None and not _bits(x, y)):
                    out.append((name, i))
        return out
    (old, old_grads), (new, new_grads) = run["old", False][0], run["new", False][0]
    assert old.keys() == new.keys() and old_grads.keys() == new_grads.keys()
    assert unlike((old, old_grads), (new, new_grads)) == []
    assert unlike(run["old", True][0], (old, old_grads)) == [] and unlike(run["new", True][0], (new, new_grads)) == []
    assert any(bool(torch.isneginf(old[k]).any()) for k in old)
    assert any(bool((g == 0).any()) for g in old_grads["own_loss"] if g is not None)
    # Under anomaly mode the backward's copies are named by the forward's functions too: select's backward
    # ran once for each of the three readings of log pi; the batch of several actions a row keeps `[:, 0]`.
    old_trace, new_trace = run["old", True][1], run["new", True][1]
    assert old_trace.at_sites()[("masked_fill", "log_softmax_masked")] > 0
    assert old_trace.at_sites()[("select_backward", "action_log_probs")] == 3
    assert new_trace.at_sites() == Counter({("select_backward", "action_log_probs"): 1})


def test_out_of_place_masked_fill_clones_inside_itself_and_where_does_not():
    """The trace's rule for `masked_fill` (helpers.copy_forms), read with
    torch's profiler, which records every operation a kernel calls: the
    old form's out-of-place `masked_fill` calls a clone, forward and
    backward, and the live form calls none."""
    from torch.profiler import ProfilerActivity, profile

    from helpers.copy_forms import log_softmax_masked
    from wesnoth_ai.own_loss import _log_softmax_masked
    torch.manual_seed(0)
    x = torch.randn(4, 1, 7, requires_grad=True)
    valid = torch.rand(4, 1, 7) > 0.3

    def clones(form) -> Counter:
        """The form's clones and copies, forward and backward, by the
        operation that called them."""
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            out = form(x, valid)
            torch.autograd.grad(out, x, grad_outputs=torch.ones_like(out))
        return Counter((e.name, e.cpu_parent.name if e.cpu_parent else None) for e in prof.events()
                       if e.name in ("aten::clone", "aten::copy_"))
    assert clones(log_softmax_masked) == Counter({("aten::clone", "aten::masked_fill"): 2,
                                                  ("aten::copy_", "aten::clone"): 2})
    assert clones(_log_softmax_masked) == Counter()
