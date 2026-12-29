"""The whole-game gradient pass (tools/pg_game_pass.py): its sum is the
uncut gradient of sum (z - v_t) log pi with the value head's cross-entropy
on the head alone, however the game-sides are grouped, and so is its walk
back over the memories the play kept; under a lambda below 1 each
game-side's later estimates stand in for part of its result; another
network's game-sides are left out; a log it does not reproduce is refused."""
from __future__ import annotations

import json
import math
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import game_core as gc  # noqa: E402
from wesnoth_ai.model_output import VALUE_N_ATOMS  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402

needs_core = pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
CPU = torch.device("cpu")
# Side A's result by the suite's names (helpers.pg_games.SUITE): a win, a
# loss and a game without a winner.
OUTCOMES = {"g0": "win", "g1": "loss", "g2": "cap"}


def _games_with_results(tmp_path, outcomes=OUTCOMES):
    """The suite's games with side A's results rewritten: (the suite,
    {game: record path}, {(game, side): z})."""
    from helpers.pg_games import played_games
    games = played_games()
    return games, *with_results(games.records, {games.names[n]: o for n, o in outcomes.items()}, tmp_path / "games")


def with_results(played, outcomes, dst):
    """The games of `played` ({game: record path}) copied to `dst` with side
    A's results `outcomes` ({game: result}) in place of their own, the
    records' winners with them: ({game: record path}, {(game, side): z})."""
    from tools.game_record import GameRecordLog
    from tools.pg_positions import read_record, result_path
    dst.mkdir(parents=True)
    for f in next(iter(played.values())).parent.iterdir():
        shutil.copy(f, dst / f.name)
    records = {stem: dst / path.name for stem, path in played.items()}
    z = {}
    for stem, outcome in outcomes.items():
        path = records[stem]
        res = json.loads(result_path(path).read_text(encoding="utf-8"))
        res["outcome_a"] = outcome
        result_path(path).write_text(json.dumps(res), encoding="utf-8")
        side_a = int(res["side_a"])
        z_a = {"win": 1.0, "loss": -1.0}.get(outcome, 0.0)
        if z_a:
            rec = read_record(path)
            rec["winner"] = side_a if z_a > 0 else 3 - side_a
            path.unlink()
            GameRecordLog(path).write(rec)
        z[(stem, side_a)], z[(stem, 3 - side_a)] = z_a, -z_a
    return records, z


def _run(games, records, scale=None, **config):
    """`scale`: the loss scale an fp16 pass starts at."""
    from tools.pg_game_pass import GamePass, GamePassConfig
    from tools.pg_loss_scale import LossScale
    made = GamePass(games.checkpoint, records, CPU, GamePassConfig(**config))
    if scale is not None:
        made.loss_scale = LossScale(scale=scale)
    return made.run()


def _blend(v, z, lam):
    """The lambda weight of each decision of one game-side, written as a
    comparison by code of its own: the later estimates and the result
    blended, less the present estimate. The estimate k decisions later takes
    (1 - lam) lam^(k-1) of the blend and the result what is left, lam to the
    power of the decisions still to come."""
    last = len(v) - 1
    return [(1.0 - lam) * sum(lam ** (k - 1) * v[t + k] for k in range(1, last - t + 1))
            + lam ** (last - t) * z - v[t] for t in range(len(v))]


def _both(rows, others):
    """Each decision's estimate averaged with minus the last one the other
    side logged before it, by code of its own; the first ones, with none
    before them, alone."""
    out = []
    for p in rows:
        before = [o for o in others if o.index < p.index]
        out.append((p.v - before[-1].v) / 2 if before else p.v)
    return out


def _reference(games, records, z, leave_out=(), lam=1.0, both=False):
    """Each game-side walked alone, its memory's gradient never cut, by code
    of its own (helpers.pg_games.side_forwards): the gradient of
    sum w_t log pi on every parameter, w_t the side's `_blend` (z - v_t at
    lam = 1; with `both`, over `_both`'s estimates), and on the value head's
    parameters that of minus the cross-entropy of its law against z; divided
    by the game-sides."""
    from helpers.pg_games import side_forwards
    from tools.pg_pass import load_network
    from tools.pg_positions import positions_of, read_record
    from wesnoth_ai.param_groups import group_of, named_model_parameters
    from wesnoth_ai.pg_loss import action_log_probs, value_cross_entropy
    encoder, model = load_network(games.checkpoint, CPU)
    policy, value, sides = torch.zeros(()), torch.zeros(()), 0
    for game, path in records.items():
        pos = positions_of(read_record(path), *games.vocab, game=game)
        for side, rows in pos.sides.items():
            if (game, side) in leave_out:
                continue
            sides += 1
            v = _both(rows, pos.sides[3 - side]) if both else [p.v for p in rows]
            weights = _blend(v, z[(game, side)], lam)
            for w, (out, batch) in zip(weights, side_forwards(encoder, model, rows)):
                policy = policy + w * action_log_probs(out, batch)[0]
                value = value - value_cross_entropy(out.value_logits.float(), torch.tensor([z[(game, side)]]))[0]
    named = named_model_parameters(model, encoder)
    params = [p for _, p in named]
    g_policy = torch.autograd.grad(policy, params, allow_unused=True, retain_graph=True)
    g_value = torch.autograd.grad(value, params, allow_unused=True)
    out = {}
    for (n, p), a, b in zip(named, g_policy, g_value):
        g = torch.zeros_like(p) if a is None else a
        if group_of(n) == "value_head" and b is not None:
            g = g + b
        out[n] = g / sides
    return out


def _flat(d, names):
    return torch.cat([d[n].flatten() for n in names])


def _memories_read(games, records):
    """{(game, side): float32 [decisions, slots, width]}: what each decision
    reads of its memory, each game-side forwarded alone in order; zeros
    until its first write, as in the play's files (tools/memory_log.py)."""
    from helpers.pg_games import SLOTS, side_forwards
    from tools.pg_pass import load_network
    from tools.pg_positions import positions_of, read_record
    encoder, model = load_network(games.checkpoint, CPU)
    out = {}
    with torch.no_grad():
        for game, path in records.items():
            for side, rows in positions_of(read_record(path), *games.vocab, game=game).sides.items():
                held, read = torch.zeros(SLOTS, model.d_model), []
                for p, (forward, _) in zip(rows, side_forwards(encoder, model, rows)):
                    read.append(held)
                    held = held if p.shadow else forward.memory_padded[0, :SLOTS]
                out[(game, side)] = torch.stack(read).numpy()
    return out


@needs_core
def test_the_pass_is_the_uncut_gradient_however_the_game_sides_are_grouped(tmp_path):
    """One group holding every game-side gives the gradient of the whole sum
    taken at once, each side weighted by its result less the logged value
    estimate. Small groups, each step recomputed in the backward, give the
    same sum: nothing is cut at a group's edge, since a group holds whole
    game-sides."""
    from tools.pg_positions import read_record
    from wesnoth_ai.pg_records import decisions_of
    games, records, z = _games_with_results(tmp_path)
    one = _run(games, records, streams=8, group_decisions=10 ** 6)
    names = one["names"]
    ref = _flat(_reference(games, records, z), names)
    total = _flat(one["total"], names)
    assert ref.norm() > 0
    assert torch.allclose(total, ref, rtol=1e-4, atol=1e-6 * float(ref.abs().max()))
    assert len(one["groups"]) == 1 and one["game_sides"] == 6 and one["skipped_sides"] == 0
    assert one["decisions"] == sum(len(decisions_of(read_record(p))) for p in records.values())
    assert one["shadow"] == 2 and one["finite"]
    assert one["replay"]["max_abs"] < 1e-4 and abs(one["replay"]["kl"]) < 1e-6
    assert one["norm"] == pytest.approx(float(total.norm()), rel=1e-5)
    assert math.sqrt(sum(x * x for x in one["norm_by_group"].values())) == pytest.approx(one["norm"], rel=1e-6)
    assert {"trunk", "actor_head", "value_head", "memory_write"} <= set(one["norm_by_group"])
    small = _run(games, records, streams=2, group_decisions=40, recompute=True)
    assert len(small["groups"]) > 2
    assert torch.allclose(_flat(small["total"], names), total, rtol=1e-4, atol=1e-6 * float(ref.abs().max()))
    assert sum(g["decisions"] for g in small["groups"]) == one["decisions"]


@needs_core
def test_the_walk_back_over_the_memories_the_play_kept_is_the_uncut_gradient(tmp_path, monkeypatch):
    """Each decision forwarded once, at the memory it read, from each
    side's last to its first: from the exact memories the sum is the whole
    graph's gradient, refused decisions and the learned initial memory
    included, however the game-sides are grouped, with the trunk's layers
    recomputed in turn, and under a loss scale, a group run again at a
    smaller one included. From the float16 rows the play kept it is that
    gradient to a thousandth of its norm. The readings are the other
    form's."""
    import tools.pg_game_pass as pgp
    games, records, z = _games_with_results(tmp_path)
    whole = _run(games, records, streams=8, group_decisions=10 ** 6)
    names = whole["names"]
    ref = _flat(_reference(games, records, z), names)
    played = _run(games, records, streams=8, group_decisions=10 ** 6, played_memories=True)
    assert float((_flat(played["total"], names) - ref).norm()) < 1e-3 * float(ref.norm())
    assert played["replay"]["memory_gap"] < pgp.MEMORY_GAP_LIMIT / 100 and played["replay"]["max_abs"] < 1e-3

    exact = _memories_read(games, records)
    monkeypatch.setattr(pgp, "read_memories", lambda folder, game, side, shape: exact[(game, side)])
    for config in ({"streams": 8, "group_decisions": 10 ** 6}, {"streams": 8, "fp16": True, "scale": 2.0 ** 127},
                   {"streams": 8, "recompute": True, "recompute_layers_from": 0},
                   {"streams": 2, "group_decisions": 40, "fp16": True}):
        walked = _run(games, records, played_memories=True, **config)
        assert "scale" not in config or walked["loss_scale"]["overflows"] > 0
        assert torch.allclose(_flat(walked["total"], names), ref, rtol=1e-4, atol=1e-6 * float(ref.abs().max()))
        for key in ("game_sides", "decisions", "shadow", "finite"):
            assert walked[key] == whole[key], key
        for key in ("value", "weight", "norm_by_group"):
            assert walked[key] == pytest.approx(whole[key], rel=1e-4), key
    assert whole["shadow"] == 2 and whole["norm_by_group"]["memory_write"] > 0
    assert len(walked["groups"]) > 2 and walked["loss_scale"]["scale"] > 1


@needs_core
def test_a_pass_goes_on_from_the_loss_scale_the_one_before_ended_at(tmp_path):
    """So a run of passes looks for its scale once, not once a pass; after
    enough finite groups in a row, counted across passes, it doubles."""
    from tools.pg_game_pass import main
    from tools.pg_loss_scale import GROWTH_INTERVAL
    games, records, _ = _games_with_results(tmp_path)
    found = _run(games, records, streams=2, fp16=True, scale=2.0 ** 127)["loss_scale"]
    assert found["overflows"] > 0
    after = _run(games, records, streams=2, fp16=True, loss_scale=found)
    assert after["loss_scale"]["overflows"] == 0
    assert {g["scale"] for g in after["groups"]} == {found["scale"]}

    def told(out, *more):
        folder = next(iter(records.values())).parent
        assert main(["--checkpoint", str(games.checkpoint), "--games", str(folder), "--out", str(tmp_path / f"{out}.pt"),
                     "--device", "cpu", "--fp16", "--streams", "2", *more]) == 0
        return json.loads((tmp_path / f"{out}.json").read_text(encoding="utf-8"))
    first = told("first")
    report = {"loss_scale": {**first["loss_scale"], "scale": 64.0, "finite_run": GROWTH_INTERVAL - 1}}
    (tmp_path / "before.json").write_text(json.dumps(report), encoding="utf-8")
    second = told("second", "--loss-scale-from", str(tmp_path / "before.json"))
    assert [g["scale"] for g in second["groups"]] == [64.0] + [128.0] * (len(first["groups"]) - 1)
    assert second["loss_scale"]["growths"] == 1 and second["norm"] == pytest.approx(first["norm"], rel=1e-5)


@needs_core
def test_the_walk_refuses_memories_that_are_not_the_plays(tmp_path):
    """One side's rows a decision late, or one of its rows the one before
    it: what the pass writes at a decision is not what the file has the next
    one read, and the pass is refused, though it replays every probability.
    A refused decision whose row is not the next one's, or a file short of a
    row, stops it."""
    from tools.memory_log import memory_path
    from tools.pg_game_pass import MEMORY_GAP_LIMIT, GamePassRefused

    def pass_over(name, order):
        """The pass over a copy of the games in which side 1 of `name` has its rows in `order`."""
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        games, records, _ = _games_with_results(folder)
        path = memory_path(folder / "games", games.names[name], 1)
        rows = np.load(path)
        np.save(path, rows[order(list(range(len(rows))))])
        return _run(games, records, streams=8, played_memories=True)

    for order in (lambda at: at[-1:] + at[:-1], lambda at: at[:5] + at[4:5] + at[6:]):
        with pytest.raises(GamePassRefused, match="memories kept by the play") as caught:
            pass_over("g0", order)
        replay = caught.value.result["replay"]
        assert replay["memory_gap"] > 10 * MEMORY_GAP_LIMIT and replay["half_mean_square"] <= replay["limit"]
    with pytest.raises(ValueError, match="decision 2 was refused"):
        pass_over("g1", lambda at: at[:2] + at[1:2] + at[3:])
    with pytest.raises(ValueError, match="not float16"):
        pass_over("g0", lambda at: at[1:])


@needs_core
def test_a_group_whose_memories_the_play_did_not_keep_has_two_forwards(tmp_path, caplog):
    """A round played partly with --log-memories: the groups that hold all
    their game-sides' memories are walked back, the others have today's
    two forwards, and the pass says how many and sums one gradient."""
    from tools.memory_log import memory_path
    games, records, _ = _games_with_results(tmp_path)
    config = {"streams": 2, "group_decisions": 40}
    whole = _run(games, records, **config)
    memory_path(tmp_path / "games", games.names["g2"], 1).unlink()
    mixed = _run(games, records, played_memories=True, **config)
    n = len(mixed["groups"])
    assert n > 2 and sum("memory_gap" in g for g in mixed["groups"]) == n - 1
    assert f"the memories of {n - 1} of {n} groups" in caplog.text
    ref = _flat(whole["total"], whole["names"])
    assert float((_flat(mixed["total"], whole["names"]) - ref).norm()) < 1e-3 * float(ref.norm())


@needs_core
@pytest.mark.parametrize("packed", [True, False])
def test_a_row_read_twice_gets_its_whole_gradient_in_a_fixed_order(tmp_path, packed):
    """On a GPU index_select's backward adds a row's gradients in the order
    it reaches them, and an embedding's may lose some of a long call's, so
    that a step taken again from a save would not come out the same. The
    end-turn row is read once for each game-side, a kind's once for each of
    its tokens, a map column's once for each of its hexes. The heads' padded
    indices read rows twice too, but those reads carry no gradient."""
    from tools.pg_game_pass import GamePass, GamePassConfig
    games, records, _ = _games_with_results(tmp_path)
    p = GamePass(games.checkpoint, records, CPU, GamePassConfig(streams=4, group_decisions=10 ** 6, packed=packed))
    loss, _ = p._forward_group(p.groups[0])
    p.loader.close()
    twice = []

    def count_repeats_of(index):
        def hook(grads):
            read = index[grads[0].flatten(1).any(1)]
            twice.append(len(read) - len(read.unique()))
        return hook

    seen, todo, names = set(), [loss.grad_fn], set()
    while todo:
        node = todo.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        todo += [n for n, _ in node.next_functions]
        names.add(node.name())
        if node.name() == "IndexSelectBackward0":
            node.register_prehook(count_repeats_of(node._saved_index))
    loss.backward()
    assert len(p.groups[0]) > 1 and twice and not any(twice)
    assert "_TakeOfFewBackward" in names and "EmbeddingBackward0" not in names


@pytest.mark.parametrize("rows, reads", [(7, 1114), (7, 3072), (700, 90), (4000, 1114)])
def test_a_long_lookup_reads_what_index_select_reads(rows, reads):
    from wesnoth_ai.tables import BLOCK, SHORT, SMALL, look_up
    by_products = rows <= SHORT or rows * reads <= SMALL                       # the two ways a gradient is summed
    assert by_products == (rows != 4000) and reads // BLOCK == {90: 0, 1114: 1, 3072: 3}[reads]
    rng = torch.Generator().manual_seed(7)
    index = torch.randint(0, rows, (reads,), generator=rng)
    weigh = torch.randn(len(index), 5, generator=rng)
    ours, plain = (torch.randn(rows, 5, generator=torch.Generator().manual_seed(8), requires_grad=True) for _ in range(2))
    assert torch.equal(look_up(ours, index), plain.index_select(0, index))
    assert torch.equal(look_up(ours, index.view(2, -1)), look_up(ours.detach(), index).view(2, -1, 5))
    (look_up(ours, index) * weigh).sum().backward()
    (plain.index_select(0, index) * weigh).sum().backward()
    torch.testing.assert_close(ours.grad, plain.grad, atol=1e-5, rtol=1e-5)
    assert look_up(ours, index[:0]).shape == (0, 5)


def test_rows_read_once_each_give_index_selects_gradient_to_the_bit():
    from wesnoth_ai.tables import take_each
    gen = torch.Generator().manual_seed(3)
    index = torch.randperm(50, generator=gen)
    back = torch.empty_like(index)
    back[index] = torch.arange(50)
    x, weigh = torch.randn(50, 5, generator=gen), torch.randn(50, 5, generator=gen)
    a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
    for of, got in ((a, take_each(a, index, back)), (b, b.index_select(0, index))):
        assert torch.equal(got, x[index])
        got.backward(weigh)
        assert torch.equal(of.grad[index], weigh)


@needs_core
def test_rows_added_in_a_fixed_order_are_index_adds():
    from wesnoth_ai.tables import add_rows
    gen = torch.Generator().manual_seed(0)
    index = torch.randint(0, 40, (900,), generator=gen)
    index[index == 7] = 8                                             # a row that nothing adds to
    x, y = torch.randn(41, 5, generator=gen), torch.randn(900, 5, generator=gen)
    a, b = y.clone().requires_grad_(), y.clone().requires_grad_()
    got, want = add_rows(a, index, 41), torch.zeros(41, 5).index_add(0, index, b)
    assert torch.allclose(got, want, atol=1e-5)
    got.backward(x)
    want.backward(x)
    assert torch.allclose(a.grad, b.grad, atol=1e-5) and a.grad.dtype == a.dtype
    assert add_rows(y[:, 0].half(), index, 41).shape == (41,) and add_rows(y[:0], index[:0], 3).eq(0).all()


def test_recomputing_each_step_in_the_backward_pass_changes_no_bit_of_the_gradient(tmp_path):
    """The same groups with each step's forward recomputed in the backward
    pass, its inputs staged a second time and the memories it read copied
    back, and with every activation kept instead: the two gradients are
    equal bit for bit, and so are the readings."""
    games, records, _ = _games_with_results(tmp_path)
    kept = _run(games, records, streams=2, group_decisions=40, recompute=False)
    again = _run(games, records, streams=2, group_decisions=40, recompute=True)
    assert len(kept["groups"]) > 2 and kept["norm"] > 0
    assert all(torch.equal(again["total"][n], kept["total"][n]) for n in kept["names"])
    assert again["replay"] == kept["replay"] and again["value"] == kept["value"]


@needs_core
def test_a_recomputed_step_keeps_neither_its_staging_nor_the_memories_it_read(tmp_path, monkeypatch):
    """With every step of a group run forward and none yet run backward,
    no step's staged inputs and no tensor of the memories a step read is
    still alive: on a card, that is the card's memory, which then holds one
    step at a time however long the group. The backward pass stages each
    step once more."""
    import gc as collector
    import weakref

    from tools.pg_game_pass import GamePass, GamePassConfig
    from tools.pg_schedule import PGMemoryRouter
    games, records, _ = _games_with_results(tmp_path)
    p = GamePass(games.checkpoint, records, CPU, GamePassConfig(streams=2, group_decisions=40, recompute=True))
    stagings, staged, read = [], [], []
    stage_raws, batch = p.encoder.stage_raws, PGMemoryRouter.batch

    def staging(raws, **kw):
        s = stage_raws(raws, **kw)
        stagings.append(len(raws))
        staged.extend(weakref.ref(v) for v in s.views.values())
        return s

    def reading(self, steps):
        m = batch(self, steps)
        read.append(weakref.ref(m.padded))
        return m

    monkeypatch.setattr(p.encoder, "stage_raws", staging)
    monkeypatch.setattr(PGMemoryRouter, "batch", reading)
    try:
        loss, r = p._forward_group(p.groups[0])
        collector.collect()
        assert len(stagings) == len(read) == r["steps"] > 2 and sum(stagings) == r["decisions"]
        assert staged and not any(ref() is not None for ref in staged)
        assert not any(ref() is not None for ref in read)
        loss.backward()
        assert len(stagings) == 2 * r["steps"] and sum(stagings) == 2 * r["decisions"]
    finally:
        p.loader.close()


@needs_core
def test_the_total_waits_in_main_memory_and_each_group_lets_its_gradient_go(tmp_path, monkeypatch, caplog):
    """The pass's total is the one the device summed before 2026-12-18,
    bit for bit: float32, group by group in the groups' order, divided by
    the game-sides where the network is. It waits in main memory wherever
    the network is (parameters on the meta device stand for a card's), and
    no group's gradient is alive while the next group's is computed, so the
    device holds one gradient at a time. The log has what the replay
    counted, every count that should read 0 at 0."""
    import gc as collector
    import logging
    import weakref

    from tools.pg_game_pass import GamePass, GamePassConfig
    from tools.pg_partial import start_state
    games, records, _ = _games_with_results(tmp_path)
    config = GamePassConfig(streams=2, group_decisions=40)
    old = GamePass(games.checkpoint, records, CPU, config)
    try:                                    # run()'s summing before 2026-12-18, on the pass's device
        total = {n: torch.zeros_like(q, dtype=torch.float32) for n, q in old.named}
        norms = []
        for _, group, grad, _, _ in old.group_gradients():
            square = torch.zeros((), dtype=torch.float64, device=old.device)
            for n, g in grad.items():
                total[n] += g
                square += (g.double() ** 2).sum()
            norms.append(float(square.sqrt()) / len(group))
    finally:
        old.loader.close()
    sides = sum(len(g) for g in old.groups)
    before = {n: (t / sides).cpu() for n, t in total.items()}

    p = GamePass(games.checkpoint, records, CPU, config)
    compute, held, alive = p._group_gradient, [], []

    def computing(group):
        collector.collect()
        alive.append(sum(ref() is not None for ref in held))
        grad, r = compute(group)
        held.extend(weakref.ref(g) for g in grad.values())
        return grad, r

    monkeypatch.setattr(p, "_group_gradient", computing)
    with caplog.at_level(logging.INFO, logger="pg_game_pass"):
        result = p.run()
    [counted] = [r for r in caplog.records if r.getMessage().startswith("the replay of this start's games counted")]
    assert counted.levelno == logging.INFO and f'"decisions": {result["decisions"]}' in counted.getMessage()
    assert len(p.groups) > 2 and alive == [0] * len(p.groups)
    assert sorted(result["total"]) == sorted(before) and result["norm"] > 0
    assert all(torch.equal(result["total"][n], before[n]) for n in before)
    assert [g["norm_per_side"] for g in result["groups"]] == norms

    p.named = [(n, torch.nn.Parameter(torch.empty_like(q, device="meta"))) for n, q in p.named]
    start = start_state(p.named)["total"]
    assert {t.device.type for t in start.values()} == {"cpu"}
    assert all(start[n].shape == q.shape and start[n].dtype == torch.float32 for n, q in p.named)


@needs_core
@pytest.mark.parametrize("played", [False, True], ids=["two_forwards", "walk_back"])
def test_a_stopped_pass_goes_on_from_its_partial_save_to_the_same_result(tmp_path, monkeypatch, played):
    """A pass stopped after two groups, its partial save written after
    each, then run again from the command line: the second run computes
    only the groups left and writes the grad.pt of a pass run straight
    through, bit for bit, the times aside, its loss scale (moving every
    two groups here) taken up where it stood. It removes the partial save.
    A save is refused, its differing entry named, by a pass of another
    config or set of groups, and when it was made from another checkpoint,
    on another kind of device, by other code or by another torch."""
    import wesnoth_ai
    from tools.pg_game_pass import GamePass, GamePassConfig, main
    from tools.pg_loss_scale import LossScale
    from tools.pg_partial import drop_partial, partial_of
    games, records, _ = _games_with_results(tmp_path)
    out = tmp_path / "grad.pt"
    partial = partial_of(out)

    def made(games_of=records, **weight):
        p = GamePass(games.checkpoint, games_of, CPU, GamePassConfig(streams=2, group_decisions=40, fp16=True,
                                                                     played_memories=played, **weight))
        p.loss_scale = LossScale(growth_interval=2)
        return p

    straight = made().run()
    assert len(straight["groups"]) > 2 and len({g["scale"] for g in straight["groups"]}) > 1

    class Stop(Exception):
        pass

    stopped = made()
    compute, calls = stopped._group_gradient, []

    def stopping(group):
        if len(calls) == 2:
            raise Stop
        calls.append(group)
        return compute(group)

    monkeypatch.setattr(stopped, "_group_gradient", stopping)
    try:
        with pytest.raises(Stop):
            stopped.run(partial, save_every_s=0.0)
    finally:
        stopped.loader.close()
    saved = torch.load(partial, weights_only=True)
    assert saved["done"] == 2 and not partial.with_name(partial.name + ".tmp").exists()
    assert saved["loss_scale"]["scale"] == straight["groups"][2]["scale"]
    assert saved["identity"]["code_version"] == wesnoth_ai.__version__ and saved["identity"]["device"] == "cpu"
    assert saved["identity"]["torch"] == torch.__version__

    for changed, differs in (({"lam": 0.9}, "config.lam"),
                             ({"both_estimates": True}, "config.both_estimates"),
                             ({"games_of": dict(list(records.items())[1:])}, "groups_sha256")):
        other = made(**changed)
        try:
            with pytest.raises(ValueError, match=rf"\({differs} differ\)"):
                other.run(partial)
        finally:
            other.loader.close()
    other = made()
    try:
        for key in ("checkpoint_sha256", "device", "code_version", "torch"):
            torch.save({**saved, "identity": {**saved["identity"], key: "another"}}, tmp_path / "other.partial.pt")
            with pytest.raises(ValueError, match=rf"\({key} differ\)"):
                other.run(tmp_path / "other.partial.pt")
    finally:
        other.loader.close()

    counted = []
    group_gradient = GamePass._group_gradient
    monkeypatch.setattr(GamePass, "_group_gradient", lambda self, group: counted.append(group) or
                        group_gradient(self, group))
    assert main(["--checkpoint", str(games.checkpoint), "--games", str(tmp_path / "games"), "--out", str(out),
                 "--device", "cpu", "--streams", "2", "--group-decisions", "40", "--fp16",
                 *(["--played-memories"] if played else [])]) == 0
    assert len(counted) == len(straight["groups"]) - 2 and not partial.exists()
    again = torch.load(out, weights_only=True)
    assert all(torch.equal(again["total"][n], straight["total"][n]) for n in straight["names"])
    for key in ("names", "norm", "norm_by_group", "finite", "game_sides", "games", "decisions", "shadow",
                "skipped_sides", "replay", "value", "weight", "loss_scale", "checkpoint_sha256", "config"):
        assert again[key] == straight[key], key

    def timeless(groups):
        return [{k: v for k, v in g.items() if k != "seconds"} for g in groups]
    assert timeless(again["groups"]) == timeless(straight["groups"])
    # A save that cannot be deleted (Windows, where another program has it open) ends no pass: a folder is as good.
    partial.mkdir()
    drop_partial(partial)


def test_a_partial_save_is_tied_to_the_kind_of_device_and_to_the_groups_as_dealt(tmp_path):
    """A save made on a card is refused on the CPU, and taken up on
    another card; the groups' digest, and it alone, differs when a
    game-side moves to another group, the groups come in another order, or
    a game-side's decisions or result differ."""
    from tools.pg_partial import load_partial, pass_identity, save_partial
    a, b, c = GameSide("g0", 1), GameSide("g0", 2), GameSide("g1", 1)
    lengths, z = {a: 5, b: 4, c: 3}, {a: 1.0, b: -1.0, c: 0.0}

    def identity(device="cuda:0", groups=((a, b), (c,)), lengths=lengths, z=z):
        return pass_identity("f" * 64, torch.device(device), {"streams": 2, "lam": 1.0}, groups, lengths, z)
    partial = tmp_path / "grad.partial.pt"
    save_partial(partial, {"identity": identity(), "done": 1})
    assert load_partial(partial, identity("cuda:1")) == {"done": 1}
    for mine, differs in ((identity("cpu"), "device"), (identity(groups=((a,), (b, c))), "groups_sha256"),
                          (identity(groups=((c,), (a, b))), "groups_sha256"),
                          (identity(lengths={**lengths, c: 4}), "groups_sha256"),
                          (identity(z={**z, c: 1.0}), "groups_sha256")):
        with pytest.raises(ValueError, match=rf"\({differs} differ\)"):
            load_partial(partial, mine)


@needs_core
def test_under_lambda_each_game_side_is_weighted_by_its_own_later_estimates(tmp_path):
    """At lambda 0.9, in small groups: the pass is the uncut gradient of
    sum a_t log pi, a_t the blend of the game-side's own later logged
    estimates and its result, less the present estimate, refused decisions
    in the chain; the value head's gradient is still its cross-entropy's
    against the result. The pass records the weights' mean square and what
    it is at lambda 1."""
    from tools.pg_positions import positions_of, read_record
    games, records, z = _games_with_results(tmp_path)
    lam = 0.9
    result = _run(games, records, streams=2, group_decisions=40, recompute=True, lam=lam)
    names = result["names"]
    ref = _flat(_reference(games, records, z, lam=lam), names)
    assert len(result["groups"]) > 2 and result["shadow"] == 2 and ref.norm() > 0
    assert torch.allclose(_flat(result["total"], names), ref, rtol=1e-4, atol=1e-6 * float(ref.abs().max()))
    faded, today = [], []
    for game, path in records.items():
        for side, rows in positions_of(read_record(path), *games.vocab, game=game).sides.items():
            v = [p.v for p in rows]
            faded += _blend(v, z[(game, side)], lam)
            today += [z[(game, side)] - x for x in v]
    weight = result["weight"]
    assert weight["lam"] == lam and len(faded) == result["decisions"]
    assert weight["mean_square"] == pytest.approx(sum(a * a for a in faded) / len(faded))
    assert weight["mean_square_at_1"] == pytest.approx(sum(a * a for a in today) / len(today))
    assert weight["mean_square"] < 0.9 * weight["mean_square_at_1"]     # the games are long enough to tell the two


@needs_core
def test_the_weight_can_read_both_sides_estimates(tmp_path):
    """With `both_estimates` the estimate of a decision is the mean of its
    side's own and minus the other side's latest one, in the games against
    itself and in one where the other side is not trained: the pass is the
    uncut gradient under those weights. It records the option, the
    weights' mean square, and what it is at lambda 1 over the own
    estimates, as without the option."""
    from tools.game_record import GameRecordLog
    from tools.pg_positions import positions_of, read_record
    games, records, z = _games_with_results(tmp_path)
    rng = np.random.default_rng(3)
    for path in records.values():                    # a fresh network's estimates are all near 0
        rec = read_record(path)
        for d in rec["decisions"]:
            d["v"] = float(rng.uniform(-0.9, 0.9))
        path.unlink()
        GameRecordLog(path).write(rec)
    lam = 0.9
    config = {"streams": 2, "group_decisions": 40, "recompute": True, "lam": lam}
    result = _run(games, records, both_estimates=True, **config)
    alone = _run(games, records, **config)
    names = result["names"]
    ref = _flat(_reference(games, records, z, lam=lam, both=True), names)
    assert torch.allclose(_flat(result["total"], names), ref, rtol=1e-4, atol=1e-6 * float(ref.abs().max()))
    assert float((_flat(alone["total"], names) - ref).norm()) > 0.05 * float(ref.norm())
    weights = []
    for game, path in records.items():
        sides = positions_of(read_record(path), *games.vocab, game=game).sides
        for side, rows in sides.items():
            weights += _blend(_both(rows, sides[3 - side]), z[(game, side)], lam)
    weight = result["weight"]
    assert weight["both_estimates"] is True and alone["weight"]["both_estimates"] is False
    assert weight["mean_square"] == pytest.approx(sum(a * a for a in weights) / len(weights))
    assert weight["mean_square_at_1"] == pytest.approx(alone["weight"]["mean_square_at_1"])


@needs_core
def test_in_a_game_against_another_network_the_estimates_know_the_opponent(tmp_path):
    """With `opponent_edge` the weights of a game against another network are
    those of its estimates moved by the edge that these games' results tell,
    turn by turn, and so is an estimate that stands for a result. A game of the
    network against itself keeps its weights. The pass records the edge."""
    from tools.game_record import GameRecordLog
    from tools.pg_game_pass import GamePass, GamePassConfig
    from tools.pg_positions import read_record, result_path
    from wesnoth_ai.pg_loss import EDGE_TURNS, fitted_edge
    games, records, z = _games_with_results(tmp_path)
    for name in ("g1", "g2"):                                    # their sides B are another network's
        told = result_path(records[games.names[name]])
        told.write_text(json.dumps({**json.loads(told.read_text(encoding="utf-8")), "checkpoint_sha256_b": "0" * 64}),
                        encoding="utf-8")
    rng = np.random.default_rng(4)
    for path in records.values():
        rec = read_record(path)
        for d in rec["decisions"]:
            d["v"] = float(rng.uniform(-0.9, 0.9))
        path.unlink()
        GameRecordLog(path).write(rec)
    lam = 0.9
    plain, knows = (GamePass(games.checkpoint, records, CPU, GamePassConfig(both_estimates=True, lam=lam, opponent_edge=on))
                    for on in (False, True))
    try:
        apart = [g for g in knows.sides if (g.file, 3 - g.side) not in {(s.file, s.side) for s in knows.sides}]
        assert len(apart) == 2 and len(knows.sides) == 4 and not plain.edges
        said, turns, won, counts, moved = [], [], [], [], {}
        for g in apart:                                          # the edge, by code of the test's own
            rows, others = knows.loader.side(g.file, g.side), knows.loader.side(g.file, 3 - g.side)
            turn = [0]                                           # one more wherever the other side decided in between
            for before, p in zip(rows, rows[1:]):
                turn.append(turn[-1] + any(before.index < o.index < p.index for o in others))
            v = _both(rows, others)
            first = [i for i in range(len(rows)) if i == 0 or turn[i] != turn[i - 1]]
            said += [v[i] for i in first]
            turns += [turn[i] for i in first]
            won += [(1 + z[(g.file, g.side)]) / 2] * len(first)
            counts += [1 / len(first)] * len(first)
            moved[g] = (v, turn)
        edge = fitted_edge(said, turns, won, counts)
        assert abs(edge) > 0.01 and list(knows.opponents.values()) == [{"edge": pytest.approx(edge), "games": len(apart)}]

        def by_hand(v, turn):
            return [math.tanh(math.atanh(a) + 0.5 * edge * math.exp(-t / EDGE_TURNS)) for a, t in zip(v, turn)]
        for g in knows.sides:
            rows = knows.loader.side(g.file, g.side)
            mine = knows._weights(g, rows)
            if g not in moved:
                assert mine == plain._weights(g, rows)
                continue
            v = by_hand(*moved[g])
            assert mine == pytest.approx(_blend(v, z[(g.file, g.side)], lam))
            assert mine != pytest.approx(plain._weights(g, rows), abs=1e-3)
            knows.z[g] = 0.93                                    # as if the game had ended as decided
            assert knows._weights(g, rows) == pytest.approx(_blend(v, by_hand([0.93], moved[g][1][-1:])[0], lam))
    finally:
        plain.loader.close()
        knows.loader.close()


def test_an_estimate_is_averaged_with_the_other_sides_latest_one():
    """The own estimate alone before the other side has decided anything,
    then the mean with the other side's last one before the decision, its
    sign turned, whatever came after it."""
    from wesnoth_ai.pg_loss import both_sides_estimates
    own = [(0, 0.2), (1, 0.4), (4, 0.6), (5, 0.0), (9, -0.5)]
    other = [(2, 0.1), (3, -0.2), (6, 0.3), (7, 0.5), (10, 1.0)]
    assert both_sides_estimates(own, other) == pytest.approx([0.2, 0.4, 0.4, 0.1, -0.5])
    assert both_sides_estimates(own, []) == [v for _, v in own] and both_sides_estimates([], other) == []


def test_the_lambda_weight_fades_each_later_change_of_the_estimate():
    """At 1 the weight is the result less the estimate. At 0 it is the
    estimate's next change alone, the last decision's being to the result.
    Between, each later change counts for lambda times the one before it,
    which is the blend of the later estimates and the result less the
    present estimate."""
    from tools.pg_game_pass import lambda_weights
    v, z = [0.2, 0.4, -0.1], 1.0
    assert lambda_weights(v, z, 1.0) == pytest.approx([0.8, 0.6, 1.1])
    assert lambda_weights(v, z, 0.0) == pytest.approx([0.2, -0.5, 1.1])
    assert lambda_weights(v, z, 0.5) == pytest.approx([0.2 + 0.5 * 0.05, -0.5 + 0.5 * 1.1, 1.1])
    rng = random.Random(0)
    for lam in (1.0, 0.99, 0.5, 0.0):
        for z in (1.0, -1.0, 0.0):
            v = [rng.uniform(-1.0, 1.0) for _ in range(40)]
            assert lambda_weights(v, z, lam) == pytest.approx(_blend(v, z, lam), abs=1e-12)
    assert lambda_weights([], 1.0, 0.9) == []


@needs_core
def test_the_value_loss_trains_the_value_head_and_nothing_else(tmp_path):
    """With and without the value loss every parameter outside the value
    head has the same gradient to the bit; the value head has one only with
    it."""
    from wesnoth_ai.param_groups import group_of
    games, records, _ = _games_with_results(tmp_path)
    with_value = _run(games, records, streams=8)
    without = _run(games, records, streams=8, value_loss=False)
    head = [n for n in with_value["names"] if group_of(n) == "value_head"]
    assert head
    for n in with_value["names"]:
        if n in head:
            assert float(without["total"][n].abs().max()) == 0.0, n
        else:
            assert torch.equal(with_value["total"][n], without["total"][n]), n
    assert sum(float(with_value["total"][n].abs().sum()) for n in head) > 0
    head_norm = math.sqrt(sum(float((with_value["total"][n].double() ** 2).sum()) for n in head))
    assert with_value["norm_by_group"]["value_head"] == pytest.approx(head_norm, rel=1e-6)
    assert without["norm_by_group"]["value_head"] == 0.0
    assert {g: x for g, x in with_value["norm_by_group"].items() if g != "value_head"} == {
        g: x for g, x in without["norm_by_group"].items() if g != "value_head"}
    assert with_value["value"]["cross_entropy"] > 0 and without["value"]["cross_entropy"] == 0.0


@needs_core
def test_another_networks_game_side_is_left_out_and_a_misplayed_own_one_is_refused(tmp_path):
    """A game-side another checkpoint played (a past self) is not trained
    and is counted; the sum is the other game-sides'. A game-side of the
    pass's own checkpoint played at another memory size stops the pass, and
    so does a result the record's winner contradicts."""
    from tools.game_record import GameRecordLog
    from tools.pg_game_pass import GamePass
    from tools.pg_positions import ForeignGameError, read_record, result_path
    games, records, z = _games_with_results(tmp_path)
    stem = games.names["g1"]
    path = records[stem]
    res = json.loads(result_path(path).read_text(encoding="utf-8"))
    side_b = 3 - int(res["side_a"])
    res["checkpoint_sha256_b"] = "0" * 64
    result_path(path).write_text(json.dumps(res), encoding="utf-8")
    result = _run(games, records, streams=8)
    assert result["skipped_sides"] == 1 and result["game_sides"] == 5
    names = result["names"]
    ref = _flat(_reference(games, records, z, leave_out={(stem, side_b)}), names)
    assert torch.allclose(_flat(result["total"], names), ref, rtol=1e-4, atol=1e-6 * float(ref.abs().max()))

    rec = read_record(path)
    rec["players"]["a"]["memory"] = 0
    path.unlink()
    GameRecordLog(path).write(rec)
    with pytest.raises(ForeignGameError, match=f"{stem} side {3 - side_b}"):
        GamePass(games.checkpoint, records, CPU)

    games, records, _ = _games_with_results(tmp_path / "again")
    won = records[games.names["g0"]]
    rec = read_record(won)
    rec["winner"] = 3 - int(rec["winner"])
    won.unlink()
    GameRecordLog(won).write(rec)
    with pytest.raises(ForeignGameError, match="contradicts"):
        GamePass(games.checkpoint, records, CPU)


@needs_core
def test_a_log_the_pass_does_not_reproduce_is_refused_and_its_sums_kept_aside(tmp_path):
    """Logged log probabilities 0.05 above the network's on one game: the
    replay's mean difference is 0.05 times that game's share of the
    decisions and its second-order KL half of 0.05 squared times the share,
    above the limit. The command line keeps the sums aside, exits 3 and
    writes no grad.pt; on the games as played it writes grad.pt and its
    scalars."""
    from tools.game_record import GameRecordLog
    from tools.pg_game_pass import EXIT_REFUSED, GamePassRefused, main
    from tools.pg_positions import read_record
    from wesnoth_ai.pg_records import decisions_of
    games, records, _ = _games_with_results(tmp_path)
    out = tmp_path / "grad.pt"
    argv = ["--checkpoint", str(games.checkpoint), "--games", str(tmp_path / "games"), "--out", str(out),
            "--device", "cpu", "--streams", "4"]
    assert main(argv) == 0
    kept = torch.load(out, weights_only=True)
    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert kept["game_sides"] == summary["game_sides"] == 6 and "total" not in summary
    assert summary["weight"]["lam"] == summary["config"]["lam"] == 1.0
    assert summary["weight"]["mean_square"] == pytest.approx(summary["weight"]["mean_square_at_1"])
    with pytest.raises(SystemExit):
        main(argv + ["--lam", "1.5"])
    assert math.isfinite(summary["norm"]) and summary["norm"] > 0
    out.unlink()

    shifted = records[games.names["g2"]]
    rec = read_record(shifted)
    for d in rec["decisions"]:
        d["logp"] += 0.05
    shifted.unlink()
    GameRecordLog(shifted).write(rec)
    total = sum(len(decisions_of(read_record(p))) for p in records.values())
    with pytest.raises(GamePassRefused) as caught:
        _run(games, records, streams=4)
    share = len(rec["decisions"]) / total
    assert caught.value.result["replay"]["kl"] == pytest.approx(0.05 * share, rel=1e-3)
    assert caught.value.result["replay"]["half_mean_square"] == pytest.approx(0.5 * 0.05 ** 2 * share, rel=1e-2)
    assert main(argv) == EXIT_REFUSED and not out.exists()
    aside = torch.load(tmp_path / "grad.refused.pt", weights_only=True)
    assert aside["replay"]["half_mean_square"] > aside["replay"]["limit"]


def test_under_copies_in_queue_the_pass_starts_only_with_the_modes_settings(tmp_path, monkeypatch, caplog):
    """The runtime reads its settings from the process's environment, which
    the runner makes from the flag (scripts/local_machine.py, `tool_env`).
    In any other environment the pass ends with status 1, which the loop's
    guard reads as a failed pass, and never with a refusal's 3; in the
    mode's it goes on to its checkpoint."""
    from scripts.local_machine import COPIES_IN_QUEUE, RUNTIME_MODE_SETTINGS, tool_env
    from tools.pg_game_pass import main
    from wesnoth_ai import host_copy
    monkeypatch.setattr(host_copy, "_copies_run", False)                        # put back after the test
    argv = ["--checkpoint", str(tmp_path / "none.pt"), "--games", str(tmp_path), "--out", str(tmp_path / "grad.pt"),
            "--device", "cpu", COPIES_IN_QUEUE]
    for k in RUNTIME_MODE_SETTINGS:
        monkeypatch.delenv(k, raising=False)
    for wrong in ({}, {"AMD_SERIALIZE_KERNEL": "3"}, {"PAL_DISABLE_SDMA": "1", "AMD_SERIALIZE_COPY": "3"}):
        with monkeypatch.context() as m:
            for k, v in wrong.items():
                m.setenv(k, v)
            assert main(argv) == 1, wrong
    assert caplog.text.count("PG_GAME_PASS_NOT_STARTED") == 3
    for k, v in tool_env(["tools/pg_game_pass.py", *argv]).items():
        if k in RUNTIME_MODE_SETTINGS:
            monkeypatch.setenv(k, v)
    with pytest.raises(FileNotFoundError):
        main(argv)
    assert list(tmp_path.iterdir()) == []


def test_groups_are_dealt_longest_first_within_both_caps():
    """Game-sides go to groups longest first; a group closes at its
    game-sides or when the next would pass its decisions; a game-side longer
    than the cap is a group of its own; one without a decision is left
    out."""
    from tools.pg_game_pass import deal_groups
    lengths = {GameSide("a", 1): 50, GameSide("a", 2): 5, GameSide("b", 1): 30, GameSide("b", 2): 30,
               GameSide("c", 1): 0, GameSide("c", 2): 12}
    groups = deal_groups(lengths, streams=2, group_decisions=60)
    assert groups == [[GameSide("a", 1)], [GameSide("b", 1), GameSide("b", 2)], [GameSide("c", 2), GameSide("a", 2)]]
    assert deal_groups(lengths, streams=8, group_decisions=10 ** 6) == [
        [GameSide("a", 1), GameSide("b", 1), GameSide("b", 2), GameSide("c", 2), GameSide("a", 2)]]
    assert deal_groups(lengths, streams=8, group_decisions=20)[0] == [GameSide("a", 1)]
    with pytest.raises(ValueError):
        deal_groups(lengths, streams=0, group_decisions=60)


def test_the_value_cross_entropy_projects_the_result_on_the_atoms():
    """A result on an atom puts all its mass there (+1 the last, -1 the
    first, 0 the middle of an odd count); one between two atoms shares it in
    proportion. Lowering the cross-entropy moves the law's expectation
    toward the result."""
    from wesnoth_ai.pg_loss import value_cross_entropy
    K = VALUE_N_ATOMS
    torch.manual_seed(0)
    logits = torch.randn(4, K)
    logp = torch.log_softmax(logits, dim=-1)
    z = torch.tensor([1.0, -1.0, 0.0, 1.0 - 3.0 / (K - 1)])
    ce = value_cross_entropy(logits, z)
    assert ce[0] == pytest.approx(-float(logp[0, K - 1]))
    assert ce[1] == pytest.approx(-float(logp[1, 0]))
    assert K % 2 == 1 and ce[2] == pytest.approx(-float(logp[2, (K - 1) // 2]))
    assert ce[3] == pytest.approx(-0.5 * float(logp[3, K - 3] + logp[3, K - 2]), rel=1e-5)
    logits = torch.zeros(1, K, requires_grad=True)
    value_cross_entropy(logits, torch.tensor([1.0])).sum().backward()
    atoms = torch.linspace(-1.0, 1.0, K)
    assert float((-logits.grad[0] * atoms).sum()) > 0
