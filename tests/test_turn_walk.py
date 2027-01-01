"""Self-play's pass for a network that reads a side's turn as one sequence
(tools/turn_walk.py): its gradient is that of each decision taken as the
player took it, however the game-sides are grouped and the turns split into
forwards, and the command makes the file the Adam step reads."""
from __future__ import annotations

import itertools
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import game_core as gc  # noqa: E402

pytestmark = pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
CPU = torch.device("cpu")


@pytest.fixture(scope="module", params=[1, 2])
def games(request, tmp_path_factory):
    """The two games with a winner each, so that every side has a result."""
    from helpers.pg_games import played_turn_games
    from test_pg_game_pass import with_results
    played = played_turn_games(request.param)
    records, z = with_results(played.records, dict(zip(sorted(played.records), ("win", "loss"))),
                              tmp_path_factory.mktemp("turn_walk") / "games")
    return played, records, z


def _pass(played, records, rows=None, **config):
    from tools.pg_game_pass import GamePass, GamePassConfig
    made = GamePass(played.checkpoint, records, CPU, GamePassConfig(**config))
    if rows is not None:
        made.turns.rows = rows
    return made.run()


def blended(z, lam):
    """For `_reference`: each decision's one action with its lambda weight, from the players' own estimates."""
    from test_pg_game_pass import _blend
    return lambda game, side, rows: [[(p.action, w)] for p, w in zip(rows, _blend([p.v for p in rows], z[(game, side)], lam))]


def _reference(played, records, z, weigh):
    """The same gradient with every decision forwarded as the player did,
    alone at the end of its turn so far, by code of its own; divided by the
    game-sides. `weigh(game, side, rows)`: per decision its actions, each with
    its weight."""
    from tools.pg_pass import head_shapes, load_network
    from tools.pg_positions import positions_of, read_record
    from wesnoth_ai.memory import MemoryBatch
    from wesnoth_ai.param_groups import group_of, named_model_parameters
    from wesnoth_ai.pg_loss import action_log_probs, stage_actions, value_cross_entropy
    from wesnoth_ai.turn_form import layout_of, turn_index, whole_turn
    encoder, model = load_network(played.checkpoint, CPU)
    policy, value, sides = torch.zeros(()), torch.zeros(()), 0

    def read(turn, memory, closing):
        rows = [whole_turn([p.raw for p in turn], model.turn_form)]
        layout = layout_of(rows, 64, closing=closing, last_only=True)
        out, written = model.forward_turns(encoder.embed_staged(encoder.stage_raws(rows[0].raws, device=CPU)),
                                           turn_index(layout, CPU), MemoryBatch(padded=memory, counts=[64]))
        return out, written, layout

    for game, path in records.items():
        for side, rows in positions_of(read_record(path), *played.vocab, game=game).sides.items():
            sides += 1
            weights = iter(weigh(game, side, rows))
            memory = model.initial_memory(64)[None]
            for _, group in itertools.groupby(rows, key=lambda p: p.turn):
                turn = list(group)
                for d, p in enumerate(turn):
                    out, _, layout = read(turn[:d + 1], memory, closing=False)
                    for action, w in next(weights):
                        batch = stage_actions([0], [p.masks], [action], layout.A_max, layout.H_max, *head_shapes(model), CPU)
                        policy = policy + w * action_log_probs(out, batch)[0]
                    value = value - value_cross_entropy(out.value_logits.float(), torch.tensor([z[(game, side)]]))[0]
                memory = read(turn, memory, closing=True)[1]
    named = named_model_parameters(model, encoder)
    params = [p for _, p in named]
    of_policy = torch.autograd.grad(policy, params, allow_unused=True, retain_graph=True)
    of_value = torch.autograd.grad(value, params, allow_unused=True)
    out = {}
    for (n, p), a, b in zip(named, of_policy, of_value):
        g = torch.zeros_like(p) if a is None else a
        out[n] = (g + b if group_of(n) == "value_head" and b is not None else g) / sides
    return out


def test_the_pass_is_the_gradient_of_each_decision_as_it_was_played(games):
    from test_pg_game_pass import _flat
    played, records, z = games
    whole = _pass(played, records, lam=0.95, streams=8, group_decisions=10 ** 6)
    names = whole["names"]
    want = _flat(_reference(played, records, z, blended(z, 0.95)), names)
    got = _flat(whole["total"], names)
    near = dict(rtol=2e-4, atol=2e-6 * float(want.abs().max()))
    assert want.norm() > 0 and torch.allclose(got, want, **near)
    assert "turn_age_embed.weight" in " ".join(names) and len(whole["groups"]) == 1
    assert whole["game_sides"] == 4 and whole["shadow"] == 2 and whole["finite"]
    assert whole["replay"]["max_abs"] < 1e-3 and whole["replay"]["kl"] < 1e-5
    assert {"trunk", "actor_head", "value_head", "memory_write"} <= set(whole["norm_by_group"])
    # A side a group, each turn taken again in the backward pass; then every turn of the group in a forward of its own.
    for split in (dict(streams=1, group_decisions=1, recompute=True), dict(rows=1, streams=8, recompute=True)):
        other = _pass(played, records, lam=0.95, **split)
        assert torch.allclose(_flat(other["total"], names), got, **near)
        assert other["decisions"] == whole["decisions"] and other["replay"]["max_abs"] < 1e-3
    assert len(other["groups"]) == 1 and other["groups"][0]["steps"] > 2 * whole["groups"][0]["steps"]


def _memories(played, records, whole_pass):
    """Per game-side the memories its turns read in the pass's own forward, and the pass's result."""
    from tools.pg_game_pass import GamePass, GamePassConfig
    made = GamePass(played.checkpoint, records, CPU, GamePassConfig(**whole_pass))
    step, read = made.turns._step, []
    made.turns._step = lambda staged, index, batch, laws, memory, *rest: (
        read.append(memory.detach().clone()) or step(staged, index, batch, laws, memory, *rest))
    (group,) = made.groups
    result = made.run()
    turns = [len({p.turn for p in made.loader.side(g.file, g.side)}) for g in group]
    live = [[i for i, n in enumerate(turns) if t < n] for t in range(max(turns))]
    assert [len(x) for x in live] == [len(m) for m in read]
    return {(g.file, g.side): np.stack([read[t][live[t].index(i)].numpy() for t in range(turns[i])])
            for i, g in enumerate(group)}, result


def test_the_walk_back_over_the_memories_the_play_kept_is_the_same_gradient(games, monkeypatch):
    """From each side's last turn to its first, each forwarded once at the
    memory it read: from the exact memories the whole pass's gradient, however
    the turns are split into forwards, with the layers in turn and under a loss
    scale; from the play's float16 rows the same to a thousandth of its norm."""
    import tools.pg_game_pass as pgp
    from test_pg_game_pass import _flat
    played, records, _ = games
    alike = dict(lam=0.95, streams=8, group_decisions=10 ** 6)
    exact, whole = _memories(played, records, alike)
    names = whole["names"]
    ref = _flat(whole["total"], names)
    kept = _pass(played, records, played_memories=True, **alike)
    assert float((_flat(kept["total"], names) - ref).norm()) < 1e-3 * float(ref.norm())
    assert kept["replay"]["memory_gap"] < pgp.MEMORY_GAP_LIMIT / 100 and kept["replay"]["max_abs"] < 1e-3

    monkeypatch.setattr(pgp, "read_memories", lambda folder, game, side, shape: exact[(game, side)])
    for config in ({}, {"rows": 1}, {"recompute": True, "recompute_layers_from": 0},
                   {"streams": 1, "group_decisions": 1, "fp16": True}):
        walked = _pass(played, records, **{**alike, "played_memories": True, **config})
        assert torch.allclose(_flat(walked["total"], names), ref, rtol=2e-4, atol=2e-6 * float(ref.abs().max()))
        for key in ("game_sides", "decisions", "shadow", "finite"):
            assert walked[key] == whole[key], key
        for key in ("value", "weight", "norm_by_group"):
            assert walked[key] == pytest.approx(whole[key], rel=1e-4), key
    assert whole["norm_by_group"]["memory_write"] > 0 and len(walked["groups"]) == 4


def test_the_value_head_is_taught_on_what_it_read_in_the_play(games, tmp_path):
    """Under --value-sweeps the rows that the pass keeps give the estimates that the play logged, decision by decision,
    whichever way the group is walked; the policy's gradient stays as it was; and the step tool adds what the teaching
    moved to the value head."""
    import tools.pg_game_pass as pgp
    from test_pg_game_pass import _flat
    from tools.pg_adam_step import adam_step
    from tools.pg_positions import positions_of, read_record
    from wesnoth_ai.value_teaching import _expectation
    played, records, z = games
    alike = dict(lam=0.95, both_estimates=True, streams=2)
    plain, held = _pass(played, records, **alike), {}
    keep = pgp.GamePass._teach_value
    for config in ({}, {"recompute": True, "rows": 1}, {"played_memories": True}):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(pgp.GamePass, "_teach_value", lambda self, read: held.update(read=read, z=self.z) or keep(self, read))
            got = _pass(played, records, value_sweeps=2, value_lam=0.95, value_lr=1e-3, **{**alike, **config})
        names = [n for n in plain["names"] if not n.startswith("model.value_head")]
        near = 1e-3 if "played_memories" in config else 1e-5
        assert float((_flat(got["total"], names) - _flat(plain["total"], names)).norm()) < near * float(_flat(plain["total"], names).norm())
        assert len(held["read"]) == 4 and held["z"] == got_z(z)
        for game, path in records.items():
            for side, rows in positions_of(read_record(path), *played.vocab, game=game).sides.items():
                kept = held["read"][f"{side} {game}"]
                assert kept["places"].tolist() == [p.index for p in rows]
                read = _expectation(played.model.value_head(kept["rows"].float()), played.model._value_atoms)
                assert torch.allclose(read, torch.tensor([p.v for p in rows], dtype=torch.float32), rtol=0, atol=2e-3)
    assert set(got["value_step"]) == {n for n in got["names"] if n.startswith("model.value_head")}
    assert got["value"]["taught"]["decisions"] == got["decisions"] and got["value"]["taught"]["moved"] > 0
    pgp.save_grad(got, tmp_path / "grad.pt")
    adam_step(played.checkpoint, tmp_path / "grad.pt", None, 1e-3, tmp_path / "pi.pt", tmp_path / "adam.pt")
    old, new = (torch.load(p, map_location="cpu", weights_only=True)["model_state"] for p in (played.checkpoint, tmp_path / "pi.pt"))
    for n, d in got["value_step"].items():
        assert torch.allclose(new[n[len("model."):]] - old[n[len("model."):]], d, rtol=0, atol=1e-6) and float(d.abs().max()) > 0


def got_z(z):
    """The results by the pass's own names of the game-sides."""
    from wesnoth_ai.sequence_streams import GameSide
    return {GameSide(*side): result for side, result in z.items()}


def test_a_stopped_pass_teaches_the_value_head_what_the_whole_one_does(games, tmp_path, monkeypatch):
    from tools.pg_game_pass import GamePass, GamePassConfig
    played, records, _ = games
    config = GamePassConfig(lam=0.95, both_estimates=True, value_sweeps=2, streams=1, group_decisions=1)
    whole = GamePass(played.checkpoint, records, CPU, config).run()
    stopped, partial = GamePass(played.checkpoint, records, CPU, config), tmp_path / "grad.partial.pt"
    compute, taken = stopped._group_gradient, []

    def stopping(group):
        if len(taken) == 3:
            raise InterruptedError
        taken.append(group)
        return compute(group)

    monkeypatch.setattr(stopped, "_group_gradient", stopping)
    with pytest.raises(InterruptedError):
        stopped.run(partial, save_every_s=0.0)
    stopped.loader.close()
    again = GamePass(played.checkpoint, records, CPU, config).run(partial)
    assert len(whole["groups"]) == 4 and torch.load(partial, weights_only=True)["done"] == 3
    assert all(torch.equal(d, whole["value_step"][n]) for n, d in again["value_step"].items())


def test_a_pass_that_should_draw_rows_says_so_where_the_kernels_do_not_run(games):
    played, records, _ = games
    with pytest.raises(RuntimeError, match="no row was drawn"):
        _pass(played, records, rows_under=1.0)


def test_the_walk_refuses_memories_that_are_not_the_plays(games, tmp_path):
    from tools.memory_log import memory_path
    from tools.pg_game_pass import MEMORY_GAP_LIMIT, GamePassRefused
    played, records, _ = games
    folder = tmp_path / "games"
    shutil.copytree(next(iter(records.values())).parent, folder)
    mine = {g: folder / p.name for g, p in records.items()}
    game = max(mine, key=lambda g: len(np.load(memory_path(folder, g, 1))))
    path = memory_path(folder, game, 1)
    rows = np.load(path)
    np.save(path, np.concatenate([rows[:1], rows[2:], rows[1:2]]))                  # each turn's but the first, one early
    with pytest.raises(GamePassRefused, match="memories kept by the play") as caught:
        _pass(played, mine, streams=8, played_memories=True)
    assert caught.value.result["replay"]["memory_gap"] > 10 * MEMORY_GAP_LIMIT
    np.save(path, rows[1:])
    with pytest.raises(ValueError, match="not float16"):
        _pass(played, mine, streams=8, played_memories=True)


def test_the_command_writes_what_the_adam_step_reads(games, tmp_path):
    from tools.pg_adam_step import main as adam_step
    from tools.pg_game_pass import main
    played, records, _ = games
    folder = next(iter(records.values())).parent
    grad, taught = tmp_path / "grad.pt", tmp_path / "pi.pt"
    common = ["--checkpoint", str(played.checkpoint), "--games", str(folder), "--out", str(grad), "--device", "cpu"]
    assert main([*common, "--lam", "0.95", "--both-estimates", "--played-memories"]) == 0
    assert json.loads(grad.with_suffix(".json").read_text(encoding="utf-8"))["decisions"] > 0
    assert adam_step(["--checkpoint", str(played.checkpoint), "--grad", str(grad), "--out", str(taught),
                      "--state-out", str(tmp_path / "adam.pt"), "--lr", "1e-3"]) == 0
    old, new = (torch.load(p, map_location="cpu", weights_only=True) for p in (played.checkpoint, taught))
    assert new["turn_form"] == played.model.turn_form
    assert not torch.equal(old["model_state"]["turn_age_embed.weight"], new["model_state"]["turn_age_embed.weight"])


# ---- the larger network's teaching, in this form -----------------------------

@pytest.fixture(scope="module")
def taught(tmp_path_factory):
    """(a simple-loop run's folder, the teacher, a fresh network of the larger
    one's structure): the teacher is the network that played the games, given the
    larger one's unit rows and made to read a side's turn as one sequence."""
    from test_pg_teach import _fresh, _run_dir
    from tools.widen_unit_rows import widen
    from wesnoth_ai.turn_form import turn_form_of
    tmp = tmp_path_factory.mktemp("taught")
    games, run = _run_dir(tmp, 2)
    start, path = _fresh(tmp, games), games.checkpoint
    rows, ck = (torch.load(x, map_location="cpu", weights_only=True) for x in (start, path))
    while ck["unit_row_version"] < rows["unit_row_version"]:
        wider = tmp / f"rows{ck['unit_row_version'] + 1}.pt"
        widen(path, wider)
        path, ck = wider, torch.load(wider, map_location="cpu", weights_only=True)
    torch.save(turn_form_of(ck, 2), tmp / "teacher.pt")
    return run, tmp / "teacher.pt", start


def _teach(taught, out, *more):
    from tools.pg_teach import main
    run, teacher, start = taught
    return main(["--start", str(start), "--run", str(run), "--rounds", "1", "2", "--out", str(out), "--lr", "3e-3",
                 "--warmup", "0", "--seed", "3", "--device", "cpu", "--workers", "0", "--chunk-games", "2",
                 "--streams", "2", "--probe-games", "1", "--probe-every", "2", "--turn-form", "2",
                 "--teacher", str(teacher), *more])


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _kls_alone(network, teachers, sides, slots, boards=None):
    """(the two KLs from the teachers' laws, summed over the decisions of `sides`; the win estimate's squared error, summed;
    the decisions), with each game-side walked by itself. `boards`: what lays each side's for its other end, whence the teachers
    read it too."""
    from wesnoth_ai.board_turn import laid
    from wesnoth_ai.law_loss import law_kl, stage_choices, taught_by, value_kl
    from wesnoth_ai.memory import MemoryBatch
    from wesnoth_ai.turn_form import layout_of, turn_index
    kls, squares, n = torch.zeros(2), 0.0, 0
    readers = [(network, False)] + [(t, other) for t in teachers for other in ((False,) if boards is None else (False, True))]
    for j, side in enumerate(sides):
        held = [model.initial_memory(slots)[None] for (_, model), _ in readers]
        for turn in side.turns:
            layout, outs = layout_of([turn.rows], slots, closing=True), []
            for i, ((encoder, model), other) in enumerate(readers):
                staged = encoder.stage_raws(turn.rows.raws, device=CPU)
                streams = encoder.embed_staged(laid(staged, [boards[j]] * len(turn.rows.raws)) if other else staged)
                out, held[i] = model.forward_turns(streams, turn_index(layout, CPU), MemoryBatch(padded=held[i], counts=[slots]))
                outs.append(out.float32())
            laws = taught_by(outs[1], stage_choices(turn.choices, layout.A_max, layout.H_max, CPU), *outs[2:])
            kls = kls + torch.stack([law_kl(outs[0], laws).sum(), value_kl(outs[0].value_logits, laws).sum()])
            v = outs[0].value_logits.detach().softmax(-1) @ network[1]._value_atoms.float()
            squares, n = squares + float(((v - side.z) ** 2).sum()), n + len(turn.choices)
    return kls, squares, n


@pytest.mark.parametrize("several", (False, True))
def test_taught_whole_laws_a_step_is_the_gradient_of_the_kls(taught, several):
    """pg_teach.py's pass, the teacher beside the network it teaches, against
    each game-side walked by itself; the played moves' readings beside it. With
    `several`, two teachers who read each board from both ends."""
    from tools.pg_game_pass import GamePassConfig
    from tools.pg_pass import network_of
    from tools.pg_teach import TeachPass, round_games, step_readings, teacher_beside
    from tools.turn_data import TurnLoader
    from wesnoth_ai.param_groups import named_model_parameters
    from wesnoth_ai.turn_form import turn_form_of
    run, path, start = taught
    ck = turn_form_of(torch.load(start, map_location="cpu", weights_only=True), 2)
    network, teachers = network_of(ck, CPU), [teacher_beside(path, ck, CPU)] + [network_of(ck, CPU)] * several
    records, players = round_games(run, 1, 1)
    config = GamePassConfig(streams=8, recompute=True)
    made = TeachPass(network, records, players, CPU, config, "order", teachers, both_ends=several)
    (group,) = made.groups
    grad, r = made._group_gradient(group)
    named = named_model_parameters(network[1], network[0])
    loader = TurnLoader(records, ck)
    boards = [made.loader.side(g.file, g.side)[0].board for g in group]
    assert all(b.way == -1 for b in boards) if several else not any(boards)
    kls, squares, n = _kls_alone(network, teachers, [loader.take((g.file, g.side)) for g in group], config.slots,
                                 boards if several else None)
    want = torch.autograd.grad(-kls.sum(), [p for _, p in named], allow_unused=True)
    kls = kls.detach()
    size = max(float(w.abs().max()) for w in want if w is not None)
    for (name, _), w in zip(named, want):
        got = grad.get(name)
        assert (got is None or not got.any()) if w is None else torch.allclose(got, w, rtol=1e-4, atol=1e-5 * size), name
    readings = step_readings(r)
    assert r["decisions"] == n and r["loss"] == pytest.approx(float(kls.sum()), rel=1e-6)
    assert readings["law_kl"] > 0.01 and [readings["law_kl"], readings["value_law_kl"], readings["value_se"]] == pytest.approx(
        [float(kls[0]) / n, float(kls[1]) / n, squares / n], rel=1e-5)
    rows = [p for g in group for p in made.loader.side(g.file, g.side)]
    assert readings["policy_ce"] == pytest.approx(readings["teacher_kl"] - sum(p.logp for p in rows) / n, rel=1e-9)
    # A network taught its own laws has nothing to learn from them.
    own = TeachPass(network, records, players, CPU, config, "order", [network]).read()
    assert abs(own["law_kl"]) < 1e-6 and abs(own["value_law_kl"]) < 1e-6


def test_a_teaching_that_should_draw_rows_says_so_where_the_kernels_do_not_run(taught, tmp_path):
    with pytest.raises(RuntimeError, match="no row was drawn"):
        _teach(taught, tmp_path / "drawn", "--steps", "1", "--rows-under", "1e-3")


def test_the_teaching_of_whole_laws_goes_on_where_it_stopped_and_keeps_its_teacher(taught, tmp_path):
    from tools.eval_provenance import file_sha256
    _, teacher, _ = taught
    assert _teach(taught, tmp_path / "whole") == 0
    assert _teach(taught, tmp_path / "cut", "--steps", "2") == 0 and _teach(taught, tmp_path / "cut") == 0
    a, b = (torch.load(tmp_path / d / "pi.pt", map_location="cpu", weights_only=True) for d in ("whole", "cut"))
    assert a["turn_form"] == 2 and a["teaching"]["step"] > 3 and a["model_state"]["turn_age_embed.weight"].any()
    for part in ("model_state", "encoder_state"):
        assert all(torch.equal(x, b[part][name]) for name, x in a[part].items())
    probes = _rows(tmp_path / "whole" / "probe.jsonl")
    assert 0 < probes[-1]["law_kl"] < 0.9 * probes[0]["law_kl"]
    assert probes[-1]["value_law_kl"] < probes[0]["value_law_kl"] and probes[-1]["policy_ce"] < probes[0]["policy_ce"]
    held = json.loads((tmp_path / "whole" / "config.json").read_text(encoding="utf-8"))
    assert held["turn_form"] == 2 and held["teacher_sha256"] == file_sha256(teacher)
    ck = torch.load(teacher, map_location="cpu", weights_only=True)
    torch.save({**ck, "turn_form": 1}, tmp_path / "another.pt")
    with pytest.raises(ValueError, match="teacher_sha256 differ"):
        _teach(taught, tmp_path / "whole", "--teacher", str(tmp_path / "another.pt"))
    with pytest.raises(ValueError, match="teachers_both_ends differ"):
        _teach(taught, tmp_path / "whole", "--teachers-both-ends")
    both = ["--teacher", str(teacher), str(teacher), "--teachers-both-ends", "--steps", "1"]
    assert _teach(taught, tmp_path / "both", *both) == 0
    held = json.loads((tmp_path / "both" / "config.json").read_text(encoding="utf-8"))
    assert held["teacher_sha256"] == "+".join([file_sha256(teacher)] * 2) and held["teachers_both_ends"] is True
    with pytest.raises(ValueError, match="does not read a turn as the network it would teach: turn_form differ"):
        _teach(taught, tmp_path / "other", "--teacher", str(tmp_path / "another.pt"))


def test_a_run_from_before_the_turn_form_goes_on(taught, tmp_path):
    """Its config.json lacks the new fields; whole laws need the new form."""
    from tools.pg_teach import main
    run, teacher, start = taught
    out = tmp_path / "out"
    args = ["--start", str(start), "--run", str(run), "--rounds", "1", "2", "--out", str(out), "--lr", "1e-3", "--warmup",
            "0", "--seed", "3", "--device", "cpu", "--workers", "0", "--chunk-games", "2", "--streams", "2",
            "--probe-games", "0", "--probe-every", "0", "--steps", "1"]
    assert main(args) == 0
    held = json.loads((out / "config.json").read_text(encoding="utf-8"))
    del held["fall_until"], held["turn_form"], held["teacher_sha256"], held["teachers_both_ends"]
    (out / "config.json").write_text(json.dumps(held), encoding="utf-8")
    assert main(args) == 0 and len(_rows(out / "log.jsonl")) == 2
    assert not torch.load(out / "pi.pt", map_location="cpu", weights_only=True).get("turn_form")
    with pytest.raises(ValueError, match="turn as one sequence"):
        main([*args, "--out", str(tmp_path / "other"), "--teacher", str(teacher)])
