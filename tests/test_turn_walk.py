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


def _reference(played, records, z, lam):
    """The same gradient with every decision forwarded as the player did,
    alone at the end of its turn so far, by code of its own; divided by the
    game-sides."""
    from test_pg_game_pass import _blend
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
            weights = iter(_blend([p.v for p in rows], z[(game, side)], lam))
            memory = model.initial_memory(64)[None]
            for _, group in itertools.groupby(rows, key=lambda p: p.turn):
                turn = list(group)
                for d, p in enumerate(turn):
                    out, _, layout = read(turn[:d + 1], memory, closing=False)
                    batch = stage_actions([0], [p.masks], [p.action], layout.A_max, layout.H_max, *head_shapes(model), CPU)
                    policy = policy + next(weights) * action_log_probs(out, batch)[0]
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
    want = _flat(_reference(played, records, z, 0.95), names)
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


def test_the_pass_reads_how_far_the_last_step_moved_the_policy(games, tmp_path):
    """--moved-from: over the middle group's decisions, the mean of x + exp(-x) - 1, x the log probability a decision was
    played at less the one that the network before gives it. The gradient is the same."""
    from tools.eval_provenance import file_sha256
    from tools.pg_game_pass import GamePass, GamePassConfig, own_sides
    played, records, _ = games
    ck = torch.load(played.checkpoint, map_location="cpu", weights_only=True)
    torch.manual_seed(3)
    for name, t in ck["model_state"].items():
        if t.is_floating_point() and t.dim() == 2:
            t += 0.05 * t.std() * torch.randn_like(t)
    before = tmp_path / "before.pt"
    torch.save(ck, before)
    alike = dict(lam=0.95, streams=1, group_decisions=1)
    plain, read = _pass(played, records, **alike), _pass(played, records, moved_from=str(before), **alike)
    assert plain["moved"] is None and len(plain["groups"]) == 4
    assert all(torch.equal(t, read["total"][n]) for n, t in plain["total"].items())

    class Others(GamePass):
        def _sides(self, facts):
            return own_sides(facts, file_sha256(played.checkpoint), self.config.slots, self.config.procedure)

    made, diffs = Others(before, records, CPU, GamePassConfig(**alike)), []
    step = made.turns._step
    made.turns._step = lambda *a: (lambda done: diffs.append(done.diff) or done)(step(*a))
    group = made.groups[2]
    made.turns.forward([made.loader.side(g.file, g.side) for g in group], [[0.0] * made.lengths[g] for g in group], [0.0])
    x = torch.cat(diffs)
    assert read["moved"] == {"from": file_sha256(before), "decisions": len(x),
                             "kl": pytest.approx(float((x + torch.exp(-x) - 1).mean()), rel=1e-4)}
    assert read["moved"]["kl"] > 0 and float(x.abs().max()) > 1e-3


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
    """(a simple-loop run's folder, its games, the folder of the laws of the
    network that played them, a fresh network of the larger one's structure)."""
    from test_pg_teach import _fresh, _run_dir
    from tools import turn_laws
    tmp = tmp_path_factory.mktemp("taught")
    games, run = _run_dir(tmp, 2)
    folders = [str(d) for d in sorted(run.glob("round_*/games_*"))]
    assert turn_laws.main(["--teacher", str(games.checkpoint), "--games", *folders, "--out", str(tmp / "laws"),
                           "--streams", "4", "--workers", "1", "--device", "cpu"]) == 0
    return run, games, tmp / "laws", _fresh(tmp, games)


def _teach(taught, out, *more):
    from tools.pg_teach import main
    run, _, laws, start = taught
    return main(["--start", str(start), "--run", str(run), "--rounds", "1", "2", "--out", str(out), "--lr", "3e-3",
                 "--warmup", "0", "--seed", "3", "--device", "cpu", "--workers", "0", "--chunk-games", "2",
                 "--streams", "2", "--probe-games", "1", "--probe-every", "2", "--turn-form", "2",
                 "--laws", str(laws), *more])


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_taught_whole_laws_a_step_is_the_gradient_of_the_kls(taught):
    """pg_teach.py's pass against turn_teach.py's, which has a walk and a
    loader of its own; the played moves' readings beside it."""
    from tools.pg_game_pass import GamePassConfig
    from tools.pg_pass import network_of
    from tools.pg_teach import TeachPass, round_games, step_readings
    from tools.turn_data import TurnLoader
    from tools.turn_teach import TeachConfig, TurnPass
    from wesnoth_ai.param_groups import named_model_parameters
    from wesnoth_ai.turn_form import turn_form_of
    run, _, laws, start = taught
    ck = turn_form_of(torch.load(start, map_location="cpu", weights_only=True))
    network = network_of(ck, CPU)
    records, players = round_games(run, 1, 1)
    made = TeachPass(network, records, players, CPU, GamePassConfig(streams=8, recompute=True), "order", laws)
    (group,) = made.groups
    grad, r = made._group_gradient(group)
    named = named_model_parameters(network[1], network[0])
    loader = TurnLoader(records, ck, laws=laws)
    total, sums, n = TurnPass(*network, CPU, TeachConfig(steps=1)).forward(
        [loader.take((g.file, g.side)) for g in group], recompute=False)
    want = torch.autograd.grad(-total, [p for _, p in named], allow_unused=True)
    size = max(float(w.abs().max()) for w in want if w is not None)
    for (name, _), w in zip(named, want):
        got = grad.get(name)
        assert (got is None or not got.any()) if w is None else torch.allclose(got, w, rtol=1e-4, atol=1e-5 * size), name
    readings = step_readings(r)
    assert r["decisions"] == n and r["loss"] == pytest.approx(float(total.detach()), rel=1e-6)
    assert [readings["law_kl"], readings["value_law_kl"], readings["value_se"]] == pytest.approx(
        [float(x) / n for x in sums[:3]], rel=1e-5)
    rows = [p for g in group for p in made.loader.side(g.file, g.side)]
    assert readings["policy_ce"] == pytest.approx(readings["teacher_kl"] - sum(p.logp for p in rows) / n, rel=1e-9)


def test_the_teaching_of_whole_laws_goes_on_where_it_stopped_and_keeps_its_teacher(taught, tmp_path):
    from tools.eval_provenance import file_sha256
    run, games, laws, _ = taught
    assert _teach(taught, tmp_path / "whole") == 0
    assert _teach(taught, tmp_path / "cut", "--steps", "2") == 0 and _teach(taught, tmp_path / "cut") == 0
    a, b = (torch.load(tmp_path / d / "pi.pt", map_location="cpu", weights_only=True) for d in ("whole", "cut"))
    assert a["turn_form"] == 2 and a["teaching"]["step"] > 3 and a["model_state"]["turn_age_embed.weight"].any()
    for part in ("model_state", "encoder_state"):
        assert all(torch.equal(x, b[part][name]) for name, x in a[part].items())
    # The laws written on the way, a chunk's before its first step, are the ones written before.
    on_the_way = tmp_path / "laws_on_the_way"
    assert _teach(taught, tmp_path / "way", "--laws", str(on_the_way), "--teacher", str(games.checkpoint), "--steps",
                  "1") == 0
    written = sorted(p.name for p in on_the_way.glob("*.npz"))
    assert len(written) == 6 and all((laws / name).exists() for name in written)       # a probe's game, a chunk of two
    probes = _rows(tmp_path / "whole" / "probe.jsonl")
    assert _rows(tmp_path / "way" / "probe.jsonl")[0]["law_kl"] == pytest.approx(probes[0]["law_kl"], rel=1e-3)
    assert 0 < probes[-1]["law_kl"] < 0.9 * probes[0]["law_kl"]
    assert probes[-1]["value_law_kl"] < probes[0]["value_law_kl"] and probes[-1]["policy_ce"] < probes[0]["policy_ce"]
    held = json.loads((tmp_path / "whole" / "config.json").read_text(encoding="utf-8"))
    assert held["turn_form"] == 2 and held["teacher_sha256"] == file_sha256(games.checkpoint)
    other = tmp_path / "laws"
    other.mkdir()
    (other / "teacher.json").write_text(json.dumps({"checkpoint_sha256": "another"}), encoding="utf-8")
    with pytest.raises(ValueError, match="teacher_sha256 differ"):
        _teach(taught, tmp_path / "whole", "--laws", str(other))
    with pytest.raises(SystemExit, match="another teacher"):
        _teach(taught, tmp_path / "whole", "--laws", str(other), "--teacher", str(games.checkpoint))


def test_a_run_from_before_the_turn_form_goes_on(taught, tmp_path):
    """Its config.json lacks the new fields; whole laws need the new form."""
    from tools.pg_teach import main
    run, _, laws, start = taught
    out = tmp_path / "out"
    args = ["--start", str(start), "--run", str(run), "--rounds", "1", "2", "--out", str(out), "--lr", "1e-3", "--warmup",
            "0", "--seed", "3", "--device", "cpu", "--workers", "0", "--chunk-games", "2", "--streams", "2",
            "--probe-games", "0", "--probe-every", "0", "--steps", "1"]
    assert main(args) == 0
    held = json.loads((out / "config.json").read_text(encoding="utf-8"))
    del held["turn_form"], held["teacher_sha256"]
    (out / "config.json").write_text(json.dumps(held), encoding="utf-8")
    assert main(args) == 0 and len(_rows(out / "log.jsonl")) == 2
    assert not torch.load(out / "pi.pt", map_location="cpu", weights_only=True).get("turn_form")
    with pytest.raises(ValueError, match="turn as one sequence"):
        main([*args, "--out", str(tmp_path / "other"), "--laws", str(laws)])
