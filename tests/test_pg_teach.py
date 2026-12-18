"""The teaching (tools/pg_teach.py): the loop's pass at weight 1 over the
game-sides each round's own network played, one Adam step a group, a state
it goes on from, and the fresh network it starts from
(tools/fresh_network.py)."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import game_core as gc  # noqa: E402

needs_core = pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
CPU = torch.device("cpu")
OTHER_PLAYER = "f" * 64


def _run_dir(tmp_path, rounds: int, past_is_another: bool = True):
    """A simple-loop run's rounds made of the suite's games (helpers.pg_games),
    each round a copy of the three under names of its own: g0 and g1 in
    games_self, g2 in games_past with its side B given to another network,
    and a grad.json naming the suite's network as the round's player."""
    from helpers.pg_games import played_games
    from tools.pg_positions import RECORD_SUFFIX, result_path
    games = played_games()
    run = tmp_path / "run"
    for n in range(1, rounds + 1):
        d = run / f"round_{n:04d}"
        (d / "games_self").mkdir(parents=True)
        (d / "games_past").mkdir()
        (d / "grad.json").write_text(json.dumps({"checkpoint_sha256": games.sha256}), encoding="utf-8")
        for name, stem in games.names.items():
            sub = "games_past" if name == "g2" else "games_self"
            record = d / sub / f"{stem}_r{n}{RECORD_SUFFIX}"
            shutil.copy(games.records[stem], record)
            res = json.loads(result_path(games.records[stem]).read_text(encoding="utf-8"))
            if name == "g2" and past_is_another:
                res["checkpoint_sha256_b"] = OTHER_PLAYER
            result_path(record).write_text(json.dumps(res), encoding="utf-8")
    return games, run


def _fresh(tmp_path, games, seed: int = 9, name: str = "fresh.pt") -> Path:
    """A tiny fresh network of the new structure: unit rows 3, a weapon
    pointer and the distance term, on the suite's vocabularies."""
    from helpers.pg_games import TINY_ARCH
    from tools.fresh_network import fresh_checkpoint
    path = tmp_path / name
    torch.save(fresh_checkpoint(games.checkpoint, TINY_ARCH, seed, unit_row_version=3, weapon_target=8,
                                attention_distance=True), path)
    return path


def _teaching(out: Path, start: Path, run: Path, rounds: int, recompute_layers_from=None,
              keep_layers_under_mb: float = 0.0, keep_layers_until_mb: float = 0.0, card=None, **config):
    from tools.eval_provenance import file_sha256
    from tools.pg_teach import TeachConfig, Teaching, games_digest, round_games
    records, players = round_games(run, 1, rounds)
    settings = {"seed": 3, "lr": 3e-3, "warmup": 0, "chunk_games": 3, "streams": 6, "probe_games": 0,
                "probe_every": 0, **config}
    cfg = TeachConfig(start_sha256=file_sha256(start), games=len(records), games_digest=games_digest(players),
                      **settings)
    reading = {} if card is None else {"card": card}
    return Teaching(out, start, records, players, cfg, CPU, recompute_layers_from=recompute_layers_from,
                    keep_layers_under_mb=keep_layers_under_mb, keep_layers_until_mb=keep_layers_until_mb,
                    **reading)


def _log(out: Path, name: str = "log.jsonl"):
    return [json.loads(line) for line in (out / name).read_text(encoding="utf-8").splitlines()]


@needs_core
def test_the_teaching_pass_is_the_gradient_of_the_played_actions_log_probability(tmp_path):
    """Over the game-sides the round's own network played, the pass's
    direction is the gradient of sum log pi(action played), every decision
    at weight 1 and the memory's gradient never cut, with the value head's
    cross-entropy against the result on the head alone: checked against
    each game-side walked alone by code of its own. The side another
    network played is left out. Read on the network that played, the KL
    estimate from the players is 0 and the cross-entropy is minus the mean
    log probability."""
    from helpers.pg_games import side_forwards
    from tools.pg_game_pass import GamePassConfig, value_cross_entropy
    from tools.pg_pass import load_network
    from tools.pg_positions import positions_of, read_record, result_path
    from tools.pg_teach import TeachPass, round_games, step_readings
    from wesnoth_ai.param_groups import group_of, named_model_parameters
    from wesnoth_ai.pg_loss import action_log_probs
    games, run = _run_dir(tmp_path, 1)
    records, players = round_games(run, 1, 1)
    assert len(records) == 3 and set(players.values()) == {games.sha256}
    teach = TeachPass(load_network(games.checkpoint, CPU), records, players, CPU,
                      GamePassConfig(streams=8, group_decisions=10 ** 6), "order")
    assert len(teach.sides) == 5 and teach.skipped == 1 and len(teach.groups) == 1
    [(_, group, grad, r, _)] = list(teach.group_gradients())
    teach.loader.close()

    encoder, model = load_network(games.checkpoint, CPU)
    policy, value, n = torch.zeros(()), torch.zeros(()), 0
    for game, path in records.items():
        res = json.loads(result_path(path).read_text(encoding="utf-8"))
        pos = positions_of(read_record(path), *games.vocab, game=game)
        for side, rows in pos.sides.items():
            if res["checkpoint_sha256_b"] == OTHER_PLAYER and side != int(res["side_a"]):
                continue
            z = torch.tensor([{"win": 1.0, "loss": -1.0}.get(res["outcome_a"], 0.0)
                              * (1.0 if side == int(res["side_a"]) else -1.0)])
            for out, batch in side_forwards(encoder, model, rows):
                policy = policy + action_log_probs(out, batch)[0]
                value = value - value_cross_entropy(out.value_logits.float(), z)[0]
                n += 1
    named = named_model_parameters(model, encoder)
    params = [p for _, p in named]
    g_policy = torch.autograd.grad(policy, params, allow_unused=True, retain_graph=True)
    g_value = torch.autograd.grad(value, params, allow_unused=True)
    worst = scale = 0.0
    for (name, p), a, b in zip(named, g_policy, g_value):
        ref = torch.zeros_like(p) if a is None else a
        if group_of(name) == "value_head" and b is not None:
            ref = ref + b
        got = grad.get(name, torch.zeros_like(p))
        worst, scale = max(worst, float((got - ref).abs().max())), max(scale, float(ref.abs().max()))
    assert scale > 0 and worst < 1e-4 * scale + 1e-6
    assert r["decisions"] == n and len(group) == 5
    read = step_readings(r)
    assert read["policy_ce"] == pytest.approx(-float(policy.detach()) / n, rel=1e-5)
    assert read["value_ce"] == pytest.approx(-float(value.detach()) / n, rel=1e-5)
    assert abs(read["teacher_kl"]) < 1e-6


@needs_core
def test_recomputing_each_layer_in_turn_changes_the_gradient_by_no_bit(tmp_path, monkeypatch):
    """A three-layer network of the new structure on the packed trunk, each
    step recomputed in the backward pass: with each layer of a step
    recomputed in turn as well (in every step, or in the steps of at least
    a given number of tokens), every parameter's gradient is equal bit for
    bit to the one with a step's layers kept together. The one exception is
    the distance table under a CPU's reference attention, which builds the
    term's bias once a layer under the recomputation: the table's gradient
    is then the same sum in another order (the card's kernel returns the
    table's gradient a layer either way). A layer runs three times where it
    is recomputed in turn: the step's forward, the step's recomputation,
    its own."""
    import wesnoth_ai.packed_trunk as trunk
    from helpers.pg_games import TINY_ARCH
    from tools.fresh_network import fresh_checkpoint
    from tools.pg_game_pass import GamePassConfig
    from tools.pg_pass import load_network
    from tools.pg_teach import TeachPass, round_games
    games, run = _run_dir(tmp_path, 1)
    records, players = round_games(run, 1, 1)
    start = tmp_path / "three_layers.pt"
    torch.save(fresh_checkpoint(games.checkpoint, {**TINY_ARCH, "num_layers": 3}, 9, unit_row_version=3,
                                weapon_target=8, attention_distance=True), start)
    in_turn, together = [], []
    layer_from_tensors, layer = trunk._layer_from_tensors, trunk._layer

    def counted_in_turn(*args):
        in_turn.append(int(args[1].shape[0]))
        return layer_from_tensors(*args)

    def counted(module, x, index, distance=None):
        if not isinstance(index, trunk.Segments):      # not the call a layer recomputed in turn makes
            together.append(int(x.shape[0]))
        return layer(module, x, index, distance)

    monkeypatch.setattr(trunk, "_layer_from_tensors", counted_in_turn)
    monkeypatch.setattr(trunk, "_layer", counted)

    def gradients(recompute_layers_from):
        del in_turn[:], together[:]
        teach = TeachPass(load_network(start, CPU), records, players, CPU,
                          GamePassConfig(streams=2, group_decisions=40, recompute=True, packed=True,
                                         recompute_layers_from=recompute_layers_from), "order")
        try:
            out = [(grad, r["loss"]) for _, _, grad, r, _ in teach.group_gradients()]
        finally:
            teach.loader.close()
        return out, list(in_turn), list(together)

    kept, none_in_turn, steps = gradients(None)
    assert len(kept) > 2 and not none_in_turn and len(steps) % 6 == 0     # 3 layers, a forward and a recomputation
    sizes = sorted(set(steps))
    assert len(sizes) > 2
    middle = sizes[len(sizes) // 2]
    for threshold in (0, middle):
        got, turned, kept_together = gradients(threshold)
        assert len(turned) == 3 * sum(1 for n in steps if n >= threshold) // 2
        assert all(n >= threshold for n in turned)
        assert sorted(kept_together) == sorted(n for n in steps if n < threshold)
        assert len(got) == len(kept)
        for (grad, loss), (ref, ref_loss) in zip(got, kept):
            assert loss == ref_loss and set(grad) == set(ref)
            for name, g in ref.items():
                if name.endswith("distance_table"):
                    # Rounding's size: 7.6e-7 at most beside a largest entry of 0.217 when this was written.
                    assert float((grad[name] - g).abs().max()) <= 1e-5 * float(g.abs().max())
                else:
                    assert torch.equal(grad[name], g), name
    assert any(name.endswith("distance_table") for name in kept[0][0])


@needs_core
def test_the_layers_setting_reaches_the_teachings_passes_and_is_no_part_of_its_config(tmp_path):
    """The token count from which a step's layers are recomputed in turn
    is how the pass computes, not what is taught: the teaching hands it to
    its passes, and a teaching begun without it goes on with it, its
    config.json the same."""
    games, run = _run_dir(tmp_path, 1)
    start, out = _fresh(tmp_path, games), tmp_path / "teach"
    begun = _teaching(out, start, run, 1)
    config = (out / "config.json").read_text(encoding="utf-8")
    without = begun._pass(begun.order[:1], "x", 0)
    without.loader.close()
    assert without.config.recompute_layers_from is None
    gone_on = _teaching(out, start, run, 1, recompute_layers_from=0)
    with_it = gone_on._pass(gone_on.order[:1], "x", 0)
    with_it.loader.close()
    assert with_it.config.recompute_layers_from == 0
    assert (out / "config.json").read_text(encoding="utf-8") == config and "recompute_layers" not in config


@needs_core
def test_a_pass_told_to_keep_its_layers_together_takes_none_in_turn_until_told_otherwise(tmp_path, monkeypatch):
    """`keep_layers_together`: a pass set to recompute every step's layers
    in turn takes none in turn in a group it is told to keep together, and
    takes them in turn again once told so. Its losses are those of a pass
    left alone. A pass that does not recompute its steps has no layer to
    take in turn, whatever it is told."""
    import wesnoth_ai.packed_trunk as trunk
    from helpers.pg_games import TINY_ARCH
    from tools.fresh_network import fresh_checkpoint
    from tools.pg_game_pass import GamePassConfig
    from tools.pg_pass import load_network
    from tools.pg_teach import TeachPass, round_games
    games, run = _run_dir(tmp_path, 1)
    records, players = round_games(run, 1, 1)
    start = tmp_path / "three_layers.pt"
    torch.save(fresh_checkpoint(games.checkpoint, {**TINY_ARCH, "num_layers": 3}, 9, unit_row_version=3,
                                weapon_target=8, attention_distance=True), start)
    in_turn = []
    layer_from_tensors = trunk._layer_from_tensors

    def counted(*args):
        in_turn.append(int(args[1].shape[0]))
        return layer_from_tensors(*args)

    monkeypatch.setattr(trunk, "_layer_from_tensors", counted)

    def passed(choices, recompute=True):
        teach = TeachPass(load_network(start, CPU), records, players, CPU,
                          GamePassConfig(streams=2, group_decisions=40, recompute=recompute, packed=True,
                                         recompute_layers_from=0), "order")
        counts, losses = [], []
        try:
            gradients = teach.group_gradients()
            for k in range(len(teach.groups)):
                if choices is not None:
                    teach.keep_layers_together(choices[k % len(choices)])
                del in_turn[:]
                _, _, _, r, _ = next(gradients)
                counts.append(len(in_turn))
                losses.append(r["loss"])
        finally:
            teach.loader.close()
        return counts, losses

    alone, losses = passed(None)
    assert len(alone) > 2 and all(alone)
    chosen, same = passed([True, False])
    assert same == losses
    assert chosen == [0 if k % 2 == 0 else n for k, n in enumerate(alone)]
    assert not any(passed([False, True], recompute=False)[0])


@needs_core
def test_a_step_keeps_its_layers_together_while_the_other_programs_leave_the_room(tmp_path, monkeypatch):
    """With the two levels, the teaching reads before each step what the
    card's other programs hold. Under the first it tells the pass to keep
    the step's layers together, and it goes on doing so while the reading
    stays under the second. At the second, or with no reading, a process
    that kept its layers together ends with status 7 before taking the
    step, its state saved and no checkpoint written: the teaching begun
    again from that state takes its layers in turn, and keeps them
    together again once the reading is under the first level. The step's
    line records the choice, the reading and what the tool's own process
    held. With no level, or with no layers setting to choose from, no
    reading is taken and the lines carry nothing of it."""
    from scripts import teach_legs_local
    from tools.pg_teach import EXIT_ROOM, TeachPass
    assert teach_legs_local.EXIT_ROOM == EXIT_ROOM == 7
    games, run = _run_dir(tmp_path, 8)
    start = _fresh(tmp_path, games)
    readings, asked, told = [], [], []
    keep = TeachPass.keep_layers_together

    def card():
        asked.append(readings[len(asked)])
        return None if asked[-1] is None else (asked[-1], 2400.0 + len(asked))

    def spy(self, together):
        told.append(together)
        return keep(self, together)

    monkeypatch.setattr(TeachPass, "keep_layers_together", spy)
    out = tmp_path / "teach"

    def taught(*mb):
        del asked[:], told[:]
        readings[:] = mb
        status = _teaching(out, start, run, 8, recompute_layers_from=0, keep_layers_under_mb=3400.0,
                           keep_layers_until_mb=3700.0, card=card).run()
        return status, len(asked), list(told)

    assert taught(3399.0, 3650.0, 3700.0) == (EXIT_ROOM, 3, [True, True])
    assert not (out / "pi.pt").exists()
    assert taught(3400.0, None, 3399.0, None) == (EXIT_ROOM, 4, [False, False, True])
    assert [(r["step"], r["layers_together"], r["others_mb"], r["own_mb"]) for r in _log(out)] == [
        (1, True, 3399.0, 2401.0), (2, True, 3650.0, 2402.0), (3, False, 3400.0, 2401.0), (4, False, None, None),
        (5, True, 3399.0, 2403.0)]
    for name, more in (("no_level", {"recompute_layers_from": 0}),
                       ("no_setting", {"keep_layers_under_mb": 3400.0})):
        del asked[:], told[:]
        plain = _teaching(tmp_path / name, start, run, 8, card=card, **more)
        assert plain.run(steps=1) == 0
        assert not asked and not told and "layers_together" not in _log(tmp_path / name)[0]


def test_the_cards_reading_tells_the_teachings_own_process_from_the_others(monkeypatch):
    """`card_memory`: the card's total less what this process holds on it,
    and what this process holds; None when Windows' counters give
    nothing."""
    import scripts.gpu_yield as gpu_yield
    from tools.pg_teach import card_memory
    card = "0x0_0x1"
    monkeypatch.setattr(gpu_yield, "gpu_memory", lambda timeout_s=60.0: (
        {card: 5000.0, "0x0_0x2": 300.0}, {(card, os.getpid()): 2400.0, (card, 1): 900.0}))
    assert card_memory() == (2600.0, 2400.0)
    monkeypatch.setattr(gpu_yield, "gpu_memory", lambda timeout_s=60.0: ({}, {}))
    assert card_memory() is None


@pytest.mark.parametrize("levels, names", [
    (["--keep-layers-under-mb", "3400"], "--recompute-layers-from"),
    (["--recompute-layers-from", "0", "--keep-layers-until-mb", "3700"], "--keep-layers-until-mb"),
    (["--recompute-layers-from", "0", "--keep-layers-under-mb", "3400", "--keep-layers-until-mb", "3399"],
     "--keep-layers-until-mb"),
])
def test_levels_that_have_nothing_to_choose_from_are_refused(tmp_path, capsys, levels, names):
    """The first level needs the layers setting it chooses the way of, and
    the second needs the first and is at least as large."""
    from tools.pg_teach import main
    with pytest.raises(SystemExit) as refused:
        main(["--start", str(tmp_path / "x.pt"), "--run", str(tmp_path), "--rounds", "1", "1", "--out",
              str(tmp_path / "out"), "--lr", "1e-4", "--warmup", "0", "--seed", "1", *levels])
    assert refused.value.code == 2 and names in capsys.readouterr().err


@needs_core
def test_taught_the_same_play_again_and_again_a_fresh_network_comes_to_reproduce_it(tmp_path):
    """Thirteen rounds that are copies of three games, read by a fresh
    network of the new structure (other unit rows than the player's, a
    weapon pointer, the distance term): its cross-entropy on the play
    falls, the KL estimate from the players falls below 0 (the same samples
    come back, so it ends above the players' own probability of them), and
    the value head's cross-entropy falls. One step a group; the learning
    rate rises over the warm-up; the table of the distance term is
    trained. The probe reads the same held-out games before the first
    step, every five steps and at the end, and they are never taught."""
    games, run = _run_dir(tmp_path, 13, past_is_another=False)
    start = _fresh(tmp_path, games)
    t = _teaching(tmp_path / "teach", start, run, 13, warmup=4, probe_games=3, probe_every=5)
    assert len(t.probe_games) == 3 and len(t.order) == 36 and set(t.probe_games).isdisjoint(t.order)
    assert t.run() == 0
    probes = _log(tmp_path / "teach", "probe.jsonl")
    assert [p["step"] for p in probes] == [0, 5, 10, 12]
    assert len({(p["game_sides"], p["decisions"]) for p in probes}) == 1 and probes[0]["decisions"] > 0
    assert probes[-1]["policy_ce"] < probes[0]["policy_ce"] - 0.2
    assert probes[-1]["teacher_kl"] < probes[0]["teacher_kl"] - 0.2
    assert probes[-1]["value_ce"] < 0.7 * probes[0]["value_ce"]
    rows = _log(tmp_path / "teach")
    assert [r["step"] for r in rows] == list(range(1, 13)) and t.step == 12
    assert all(r["game_sides"] == 6 for r in rows) and sum(r["decisions"] for r in rows) == t.decisions
    assert [r["lr"] for r in rows[:5]] == pytest.approx([0.75e-3, 1.5e-3, 2.25e-3, 3e-3, 3e-3])

    def mean(key, part):
        return sum(r[key] for r in part) / len(part)
    assert mean("teacher_kl", rows[:2]) > 0.05
    assert mean("teacher_kl", rows[-3:]) < mean("teacher_kl", rows[:2]) - 0.3
    assert mean("policy_ce", rows[-3:]) < mean("policy_ce", rows[:3]) - 0.2
    assert rows[-1]["value_ce"] < 0.7 * rows[0]["value_ce"]
    taught = torch.load(tmp_path / "teach" / "pi.pt", map_location="cpu", weights_only=True)
    assert float(taught["model_state"]["distance_table"].abs().max()) > 0
    assert taught["teaching"]["step"] == 12 and taught["unit_row_version"] == 3 and taught["attention_distance"]


@needs_core
def test_a_stopped_teaching_goes_on_from_its_state_to_the_same_network(tmp_path):
    """Four steps in one go, and two steps, a new process's worth of
    loading, and two more: the same network and the same log, the cut
    falling inside a chunk. The taught checkpoint loads as the players load
    one. A STOP file stops the run before anything, and another
    configuration in the same directory is refused."""
    from tools.eval_players import peek_checkpoint_arch
    from tools.pg_pass import load_network
    from tools.pg_teach import EXIT_STOP
    games, run = _run_dir(tmp_path, 3)
    start = _fresh(tmp_path, games)
    probe = {"streams": 2, "probe_games": 2, "probe_every": 2}
    whole = _teaching(tmp_path / "whole", start, run, 3, **probe)
    assert whole.run(steps=4) == 0 and whole.step == 4
    first = _teaching(tmp_path / "cut", start, run, 3, **probe)
    assert first.run(steps=2) == 0 and (first.chunk, first.group) == (0, 2)
    again = _teaching(tmp_path / "cut", start, run, 3, **probe)
    assert (again.step, again.chunk, again.group, again.decisions) == (2, 0, 2, first.decisions)
    assert sorted(again.probes) == [0, 2]
    assert again.run(steps=2) == 0
    cut_probes, whole_probes = _log(tmp_path / "cut", "probe.jsonl"), _log(tmp_path / "whole", "probe.jsonl")
    assert [p["step"] for p in cut_probes] == [p["step"] for p in whole_probes] == [0, 2, 4]
    assert [p["policy_ce"] for p in cut_probes] == pytest.approx([p["policy_ce"] for p in whole_probes], abs=1e-6)
    a = torch.load(tmp_path / "whole" / "pi.pt", map_location="cpu", weights_only=True)
    b = torch.load(tmp_path / "cut" / "pi.pt", map_location="cpu", weights_only=True)
    for part in ("model_state", "encoder_state"):
        assert set(a[part]) == set(b[part])
        for k in a[part]:
            assert torch.allclose(a[part][k], b[part][k], rtol=0, atol=1e-7), k
    assert a["teaching"] == b["teaching"] and a["teaching"]["step"] == 4
    assert [r["policy_ce"] for r in _log(tmp_path / "cut")] == pytest.approx(
        [r["policy_ce"] for r in _log(tmp_path / "whole")], abs=1e-6)
    moved = torch.load(start, map_location="cpu", weights_only=True)["model_state"]
    assert not torch.equal(a["model_state"]["actor_head.weight"], moved["actor_head.weight"])
    arch = peek_checkpoint_arch(tmp_path / "cut" / "pi.pt")
    assert arch["unit_row_version"] == 3 and arch["attention_distance"] is True
    encoder, model = load_network(tmp_path / "cut" / "pi.pt", CPU)
    assert encoder.unit_row_version == 3 and model.attention_distance

    (tmp_path / "cut" / "STOP").write_text("the user's\n", encoding="utf-8")
    stopped = _teaching(tmp_path / "cut", start, run, 3, **probe)
    assert stopped.run(steps=1) == EXIT_STOP and stopped.step == 4
    with pytest.raises(ValueError, match="another teaching: lr differ"):
        _teaching(tmp_path / "cut", start, run, 3, lr=1e-3, **probe)


@needs_core
def test_a_guards_reason_stops_the_run_with_the_step_not_taken(tmp_path):
    """The caller's guard names a reason after the second group's gradient:
    the step is not taken, the state of the step before is saved, and a
    STOP file holds the reason, so a plain restart runs nothing."""
    from tools.pg_teach import EXIT_FAILED, EXIT_STOP
    games, run = _run_dir(tmp_path, 2)
    start = _fresh(tmp_path, games)
    t = _teaching(tmp_path / "teach", start, run, 2, streams=2)
    asked = []

    def guard():
        asked.append(t.step)
        return "a display reset" if len(asked) == 2 else None
    assert t.run(guard=guard) == EXIT_FAILED
    assert asked == [0, 1] and t.step == 1 and len(_log(tmp_path / "teach")) == 1
    assert (tmp_path / "teach" / "STOP").read_text(encoding="utf-8").strip() == "a display reset"
    again = _teaching(tmp_path / "teach", start, run, 2, streams=2)
    assert (again.step, again.group) == (1, 1) and again.run() == EXIT_STOP


@needs_core
def test_a_probe_above_the_first_stops_the_run(tmp_path, monkeypatch):
    """The barrier: the probes read 3.0, 2.9 and then 3.1 nats. The third
    is above the first, so the run stops there with its state saved, and a
    STOP file holds the reason."""
    from tools.pg_teach import EXIT_BARRIER, EXIT_STOP, TeachPass
    games, run = _run_dir(tmp_path, 3)
    start = _fresh(tmp_path, games)
    reads = iter([3.0, 2.9, 3.1])
    monkeypatch.setattr(TeachPass, "read", lambda self: {
        "game_sides": 1, "decisions": 1, "policy_ce": next(reads), "teacher_kl": 0.0, "value_ce": 0.0,
        "value_se": 0.0, "teacher_value_se": 0.0})
    t = _teaching(tmp_path / "teach", start, run, 3, streams=2, probe_games=2, probe_every=1)
    assert t.run() == EXIT_BARRIER and t.step == 2
    assert "above the first probe's 3.0000" in (tmp_path / "teach" / "STOP").read_text(encoding="utf-8")
    again = _teaching(tmp_path / "teach", start, run, 3, streams=2, probe_games=2, probe_every=1)
    assert again.step == 2 and sorted(again.probes) == [0, 1, 2] and again.run() == EXIT_STOP


def test_round_games_names_each_rounds_player_and_refuses_a_round_without_one(tmp_path):
    from tools.pg_positions import RECORD_SUFFIX
    from tools.pg_teach import games_digest, round_games
    for n, sha in ((7, "a" * 64), (8, "b" * 64)):
        d = tmp_path / f"round_{n:04d}"
        for sub, stem in (("games_self", f"game_s{n}_x"), ("games_past", f"game_s{n}_p")):
            (d / sub).mkdir(parents=True)
            (d / sub / (stem + RECORD_SUFFIX)).write_bytes(b"")
        (d / "grad.json").write_text(json.dumps({"checkpoint_sha256": sha}), encoding="utf-8")
    records, players = round_games(tmp_path, 7, 8)
    assert players == {"game_s7_x": "a" * 64, "game_s7_p": "a" * 64, "game_s8_x": "b" * 64, "game_s8_p": "b" * 64}
    assert records["game_s8_p"] == tmp_path / "round_0008" / "games_past" / ("game_s8_p" + RECORD_SUFFIX)
    assert games_digest(players) != games_digest({**players, "game_s8_p": "a" * 64})
    (tmp_path / "round_0008" / "grad.json").unlink()
    with pytest.raises(FileNotFoundError, match="its player is not known"):
        round_games(tmp_path, 7, 8)
    shutil.copy(tmp_path / "round_0007" / "grad.json", tmp_path / "round_0008" / "grad.json")
    (tmp_path / "round_0008" / "games_self" / ("game_s7_x" + RECORD_SUFFIX)).write_bytes(b"")
    with pytest.raises(ValueError, match="two records answer to game_s7_x"):
        round_games(tmp_path, 7, 8)


def test_a_fresh_network_has_the_shape_asked_and_nothing_of_its_source(tmp_path):
    """The vocabularies are the source's and nothing else is: the shape and
    the structure are the ones asked, the weights follow the seed alone,
    the distance table starts at zero, and the tool does not write over a
    file."""
    from helpers.pg_games import save_network, tiny_network
    from tools.fresh_network import fresh_checkpoint, main
    from tools.pg_pass import load_network
    from wesnoth_ai.constants import OBSERVATION_EPOCH
    vocab, encoder, model = tiny_network()
    source = save_network(tmp_path / "source.pt", vocab, encoder, model)
    arch = {"d_model": 48, "num_layers": 2, "num_heads": 4, "d_ff": 96}
    a = fresh_checkpoint(source, arch, 5, unit_row_version=3, weapon_target=8, attention_distance=True)
    assert a["arch"] == arch and a["observation_epoch"] == OBSERVATION_EPOCH
    assert (a["unit_row_version"], a["weapon_target"], a["attention_distance"], a["memory_slots"]) == (3, 8, True, 64)
    assert a["unit_type_to_id"] == vocab[0] and a["faction_to_id"] == vocab[1]
    assert set(a) == {"observation_epoch", "arch", "relevant_set_hexes", "fog_hides_enemy_villages",
                      "terrain_multi_hot", "observation_parity", "memory_slots", "relevant_set_version",
                      "unit_row_version", "weapon_target", "attention_distance", "model_state", "encoder_state",
                      "unit_type_to_id", "faction_to_id", "fresh"}
    assert a["fresh"]["seed"] == 5 and len(a["fresh"]["vocabulary_sha256"]) == 64
    assert float(a["model_state"]["distance_table"].abs().max()) == 0.0
    assert a["model_state"]["distance_table"].shape[0] == 4
    same = fresh_checkpoint(source, arch, 5, unit_row_version=3, weapon_target=8, attention_distance=True)
    other = fresh_checkpoint(source, arch, 6, unit_row_version=3, weapon_target=8, attention_distance=True)
    key = "encoder.layers.0.linear1.weight"
    assert torch.equal(a["model_state"][key], same["model_state"][key])
    assert not torch.equal(a["model_state"][key], other["model_state"][key])
    plain = fresh_checkpoint(source, arch, 5)                # the source's own structure
    assert (plain["unit_row_version"], plain["weapon_target"], plain["attention_distance"]) == (1, 0, False)

    out = tmp_path / "fresh.pt"
    argv = ["--vocabulary", str(source), "--out", str(out), "--seed", "5", "--d-model", "48", "--layers", "2",
            "--heads", "4", "--d-ff", "96", "--unit-row-version", "3", "--weapon-target", "8", "--attention-distance"]
    assert main(argv) == 0
    enc, net = load_network(out, CPU)
    assert net.d_model == 48 and enc.unit_row_version == 3 and net.attention_distance
    counted = sum(p.numel() for p in net.parameters()) + sum(p.numel() for p in enc.parameters())
    saved = torch.load(out, map_location="cpu", weights_only=True)["fresh"]["parameters"]
    assert saved["model"] + saved["encoder"] == counted
    with pytest.raises(SystemExit):
        main(argv)


def test_the_desktops_guard_names_a_display_reset_and_the_runner_needs_the_gpu_picked(monkeypatch):
    from scripts.teach_local import ResetGuard, main
    assert ResetGuard(resets=lambda since: 0)() is None
    why = ResetGuard(resets=lambda since: 2)()
    assert "2 display-driver reset(s)" in why and "the teaching" in why
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(SystemExit, match="HIP_VISIBLE_DEVICES"):
        main(["--keep-awake", "--", "--start", "x"])


def test_the_guard_reads_the_resets_in_this_process_with_the_runners_answers(monkeypatch):
    """`display_resets`, the guard's reading unless it is given another,
    asks the System log for event 4101 since the guard began, to the second
    in UTC. Its answers are display_resets_since's when not strict: the
    count; none for a query that gives no count; a query that hangs asked
    again once, and RESET_CHECK_TIMED_OUT after two."""
    import scripts.teach_local as tl
    from scripts.local_machine import RESET_CHECK_TIMED_OUT
    asked, answers = [], []

    def count(channel, query, timeout_s):
        asked.append((channel, query, timeout_s))
        answer = answers.pop(0)
        if answer == "hang":
            raise TimeoutError("no answer")
        return answer
    monkeypatch.setattr(tl, "event_count", count)
    t0 = 1_800_000_000.7
    answers[:] = [3]
    assert tl.display_resets(t0) == 3
    assert asked == [("System", "*[System[(EventID=4101) and TimeCreated[@SystemTime>='2027-01-15T08:00:00.000Z']]]",
                      120.0)]
    for given, read in (([None], 0), (["hang", 2], 2), (["hang", "hang"], RESET_CHECK_TIMED_OUT)):
        answers[:] = given
        assert tl.display_resets(t0) == read and not answers
    assert tl.ResetGuard()._resets is tl.display_resets


def test_a_reset_query_refused_while_two_hang_reads_as_hung_and_stops_the_teaching(monkeypatch):
    """Through windows_api's bound on hung calls: a query that hangs once
    is asked again and counts. A later check whose query hangs too, the
    first not having ended, has its second asking refused without being
    made: RESET_CHECK_TIMED_OUT, a reason for the guard, after two hangs
    in the process's life where display_resets_since needs two in one
    check. Once the hung queries end, the check counts again."""
    import threading

    import scripts.teach_local as tl
    from scripts import windows_api
    from scripts.local_machine import RESET_CHECK_TIMED_OUT
    kind, release, answers, made = "test-reset-query", threading.Event(), [], []

    def query():
        made.append(answer := answers.pop(0))
        return release.wait(30.0) if answer == "hang" else answer
    monkeypatch.setattr(tl, "event_count", lambda channel, xpath, timeout_s: windows_api.answer_within(query, 0.1, kind))
    try:
        answers[:] = ["hang", 0]
        assert tl.display_resets(0.0) == 0 and made == ["hang", 0]
        answers[:], made[:] = ["hang", 1], []
        assert tl.display_resets(0.0) == RESET_CHECK_TIMED_OUT and made == ["hang"] and answers == [1]
        assert tl.ResetGuard()() == "the display-reset check gave no count twice after the teaching"
        assert made == ["hang"]                     # refused twice, neither made
    finally:
        release.set()
        for t in [t for t in threading.enumerate() if t.name == kind]:
            t.join(5.0)
    answers[:] = [1]
    assert windows_api.stuck_calls(kind) == 0 and tl.display_resets(0.0) == 1


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' System log")
def test_the_guards_reading_counts_what_get_winevent_counts():
    """On the desktop: the display resets of the last year, read in this
    process and through PowerShell, are the same count."""
    import time

    from scripts.local_machine import display_resets_since
    from scripts.teach_local import display_resets
    t0 = time.time() - 365 * 86400
    assert display_resets(t0) == display_resets_since(t0)


def test_the_desktops_runner_sets_the_waits_before_the_tool_loads(monkeypatch):
    """Each launch waits for the card (SERIALIZE_ENV), or under
    --wait-copies-only each copy does and a launch does not; a setting of
    the caller's does not stand beside either."""
    import os

    import scripts.teach_local as runner
    import tools.pg_teach as tool
    from scripts.local_machine import WAIT_COPIES_ONLY
    seen = []
    monkeypatch.setattr(runner, "require_visible_gpu", lambda: None)
    monkeypatch.setattr(tool, "main", lambda argv, guard=None: seen.append(
        (argv, os.environ.get("AMD_SERIALIZE_KERNEL"), os.environ.get("AMD_SERIALIZE_COPY"))) or 0)
    monkeypatch.delenv("AMD_SERIALIZE_KERNEL", raising=False)
    monkeypatch.setenv("AMD_SERIALIZE_COPY", "3")
    assert runner.main(["--", "--start", "x"]) == 0
    monkeypatch.setenv("AMD_SERIALIZE_KERNEL", "3")
    monkeypatch.delenv("AMD_SERIALIZE_COPY", raising=False)
    assert runner.main([WAIT_COPIES_ONLY, "--", "--start", "x"]) == 0
    assert seen == [(["--start", "x"], "3", None), (["--start", "x"], None, "3")]
    with pytest.raises(SystemExit):                       # the flag cut short is refused, not read as no flag
        runner.main([WAIT_COPIES_ONLY[:-5], "--", "--start", "x"])
    assert len(seen) == 2


def test_the_copies_in_queue_mode_is_set_whole_before_the_tool_loads_or_refused(monkeypatch, capsys):
    """Under --copies-in-queue the tool runs with PAL_DISABLE_SDMA=1 and
    neither the copies' wait nor the launches', whatever the caller set of
    those. A setting the runtime would read beside it (HIP_LAUNCH_BLOCKING)
    refuses the start before the tool loads (EXIT_REFUSED, which the legs'
    runner reads as a failed leg); so does a device runtime started already.
    One way of waiting at a time."""
    import os

    import scripts.teach_local as runner
    import tools.pg_teach as tool
    from scripts.local_machine import COPIES_IN_QUEUE, WAIT_COPIES_ONLY
    names = ("AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY", "PAL_DISABLE_SDMA", "HIP_LAUNCH_BLOCKING")
    seen = []
    monkeypatch.setattr(runner, "require_visible_gpu", lambda: None)
    monkeypatch.setattr(tool, "main", lambda argv, guard=None: seen.append(
        (argv, {k: os.environ.get(k) for k in names if os.environ.get(k)})) or 0)
    for k in names:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AMD_SERIALIZE_KERNEL", "3")
    monkeypatch.setenv("AMD_SERIALIZE_COPY", "3")
    assert runner.main([COPIES_IN_QUEUE, "--", "--start", "x"]) == 0
    assert seen == [(["--start", "x"], {"PAL_DISABLE_SDMA": "1"})]
    assert runner.main(["--", "--start", "x"]) == 0                     # the flag gone, the mode with it
    assert seen[-1] == (["--start", "x"], {"AMD_SERIALIZE_KERNEL": "3"})
    monkeypatch.setenv("HIP_LAUNCH_BLOCKING", "1")
    assert runner.main([COPIES_IN_QUEUE, "--", "--start", "x"]) == runner.EXIT_REFUSED
    assert len(seen) == 2 and "HIP_LAUNCH_BLOCKING" in capsys.readouterr().out
    monkeypatch.delenv("HIP_LAUNCH_BLOCKING")
    with pytest.raises(SystemExit):
        runner.main([COPIES_IN_QUEUE, WAIT_COPIES_ONLY, "--", "--start", "x"])
    assert len(seen) == 2

    class _Started:
        class cuda:
            @staticmethod
            def is_initialized():
                return True
    assert runner.copies_in_queue_refusal({"PAL_DISABLE_SDMA": "1"}) is None
    assert "started" in runner.copies_in_queue_refusal({"PAL_DISABLE_SDMA": "1"}, _Started)
    assert runner.copies_in_queue_refusal({"PAL_DISABLE_SDMA": "1", "AMD_SERIALIZE_COPY": "3"})
    assert runner.copies_in_queue_refusal({})


@needs_core
def test_the_steps_reads_to_the_host_go_through_the_guard(tmp_path, monkeypatch):
    """Every read of a teaching step from the device to main memory goes
    through `to_host`, which drains the device's queue first in the
    copies-in-queue mode and leaves the read to torch under the runs'
    modes (tests/test_host_copy.py): the memories a recomputed step holds
    for its second forward, one read a recomputed time step, and each
    parameter's mean gradient in the step's apply, one read a parameter;
    and at the start, the weights of record and the state's other entries.
    Their values are torch's own."""
    import functools

    import tools.pg_game_pass as game_pass
    import tools.pg_teach as teach
    from wesnoth_ai.host_copy import to_host
    read = []

    def recorded(where):
        def to_host_(t, dtype=None, copy=False):
            read.append((where, tuple(t.shape), dtype))
            return to_host(t, dtype, copy)
        return to_host_
    monkeypatch.setattr(game_pass, "to_host", recorded("pass"))
    monkeypatch.setattr(teach, "to_host", recorded("teaching"))
    monkeypatch.setattr(teach, "GamePassConfig", functools.partial(game_pass.GamePassConfig, recompute=True))
    games, run = _run_dir(tmp_path, 1)
    start = _fresh(tmp_path, games)
    t = _teaching(tmp_path / "teach", start, run, 1, streams=2)
    fixed = sum(len(v) for v in t._fixed.values())
    assert len(read) == fixed + len(t.named) and {w for w, _, _ in read} == {"teaching"}
    assert [d for _, _, d in read[fixed:]] == [torch.float32] * len(t.named)
    del read[:]
    stepped = []
    apply = t._apply
    monkeypatch.setattr(t, "_apply", lambda grad, decisions: stepped.append(len(grad)) or apply(grad, decisions))
    assert t.run(steps=1) == 0 and len(stepped) == 1
    row = _log(tmp_path / "teach")[0]
    memories = [s for w, s, _ in read if w == "pass"]
    assert len(memories) == row["time_steps"] and all(len(s) == 3 for s in memories)
    means = [(s, d) for w, s, d in read if w == "teaching"]
    assert len(means) == stepped[0] and {d for _, d in means} == {torch.float32}


@needs_core
def test_a_teaching_ended_from_outside_goes_on_from_its_last_save(tmp_path):
    """--until-step ends a start at a count of steps in all, and a start
    already there teaches nothing. A teaching ended from outside after its
    last save has a step in its log that no state holds, and a last line
    cut short: the next start takes both out of the log, keeps the step's
    line apart, teaches the step again, and leaves the network of a
    teaching never ended."""
    games, run = _run_dir(tmp_path, 3)
    start = _fresh(tmp_path, games)
    whole = _teaching(tmp_path / "whole", start, run, 3, streams=2)
    assert whole.run(until_step=3) == 0 and whole.step == 3
    first = _teaching(tmp_path / "cut", start, run, 3, streams=2)
    assert first.run(until_step=2) == 0 and first.step == 2
    there = _teaching(tmp_path / "cut", start, run, 3, streams=2)
    assert there.run(until_step=2) == 0 and there.step == 2 and len(_log(tmp_path / "cut")) == 2
    with open(tmp_path / "cut" / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": 3, "decisions": 1}) + "\n" + '{"step": 4, "deci')
    again = _teaching(tmp_path / "cut", start, run, 3, streams=2)
    assert again.step == 2 and [r["step"] for r in _log(tmp_path / "cut")] == [1, 2]
    [kept] = _log(tmp_path / "cut", "log.retaken.jsonl")
    assert kept["step"] == 3 and kept["decisions"] == 1 and kept["retaken"]["from_step"] == 2
    assert again.run(until_step=3) == 0 and again.step == 3
    rows = _log(tmp_path / "cut")
    assert [r["step"] for r in rows] == [1, 2, 3] and rows[-1]["decisions"] > 1
    a = torch.load(tmp_path / "whole" / "pi.pt", map_location="cpu", weights_only=True)
    b = torch.load(tmp_path / "cut" / "pi.pt", map_location="cpu", weights_only=True)
    assert a["teaching"] == b["teaching"] and a["teaching"]["step"] == 3
    for part in ("model_state", "encoder_state"):
        for k in a[part]:
            assert torch.allclose(a[part][k], b[part][k], rtol=0, atol=1e-7), k


@needs_core
def test_the_lines_of_steps_taken_again_are_kept_apart_and_read_as_the_first_ones(tmp_path, caplog):
    """A teaching ended from outside after its save at step 2 had taken
    steps 3 and 4 and probed at both. The next start keeps their lines
    apart (log.retaken.jsonl, probe.retaken.jsonl), each marked with step
    2, and leaves the two logs as a teaching never ended has them: the
    runner's reading of the log is the state's. Taken again, the steps
    read the same groups and the probes the same games: on the CPU, the
    same numbers. A start ended between keeping the lines and writing the
    log again does not keep them twice. Each chunk's replay is counted in
    teach.log, with nothing that disagrees with the logs."""
    import logging

    from scripts.teach_legs_local import taught
    games, run = _run_dir(tmp_path, 3)
    start, out = _fresh(tmp_path, games), tmp_path / "teach"
    probe = {"streams": 2, "probe_games": 2, "probe_every": 3}
    assert _teaching(out, start, run, 3, **probe).run(until_step=2) == 0
    shutil.copy(out / "state.pt", tmp_path / "state_at_2.pt")
    assert _teaching(out, start, run, 3, **probe).run(until_step=4) == 0
    first, first_probes = _log(out), _log(out, "probe.jsonl")
    assert [r["step"] for r in first] == [1, 2, 3, 4] and [p["step"] for p in first_probes] == [0, 2, 3, 4]
    whole = (out / "log.jsonl").read_text(encoding="utf-8")
    shutil.copy(tmp_path / "state_at_2.pt", out / "state.pt")          # ended after the save at step 2

    again = _teaching(out, start, run, 3, **probe)
    assert again.step == 2 and _log(out) == first[:2] and _log(out, "probe.jsonl") == first_probes[:2]
    assert taught(out) == (2, sum(r["decisions"] for r in first[:2]))
    kept, kept_probes = _log(out, "log.retaken.jsonl"), _log(out, "probe.retaken.jsonl")

    def bare(rows, drop=("retaken",)):
        return [{k: v for k, v in r.items() if k not in drop} for r in rows]
    assert bare(kept) == first[2:] and bare(kept_probes) == first_probes[2:]
    assert {r["retaken"]["from_step"] for r in kept + kept_probes} == {2}
    (out / "log.jsonl").write_text(whole, encoding="utf-8")            # as if that start ended before writing it
    _teaching(out, start, run, 3, **probe)
    assert _log(out, "log.retaken.jsonl") == kept and _log(out) == first[:2]

    with caplog.at_level(logging.INFO, logger="pg_teach"):
        assert _teaching(out, start, run, 3, **probe).run(until_step=4) == 0
    clock = ("time", "seconds", "apply_seconds")
    assert bare(_log(out), clock) == bare(first, clock)
    assert bare(_log(out, "probe.jsonl"), clock) == bare(first_probes, clock)
    replayed = [r for r in caplog.records if "replayed in this process" in r.getMessage()]
    assert replayed and all(r.levelno == logging.INFO and '"decisions"' in r.getMessage() for r in replayed)
    assert sum(r.getMessage().startswith("the probe's games ") for r in replayed) == 1       # its first probe


def test_a_replay_that_disagrees_with_its_log_is_a_warning(caplog):
    """The chunk's line names a count that should read 0; the tallies alone
    (tools/pg_positions.py, `REPLAY_TALLIES`) make an ordinary line."""
    import logging
    from collections import Counter
    from types import SimpleNamespace

    from tools.pg_positions import REPLAY_TALLIES
    from tools.pg_teach import Teaching
    t = Teaching.__new__(Teaching)
    loader = SimpleNamespace(counts=Counter(dict.fromkeys(REPLAY_TALLIES, 20)), wait_seconds=1.25)
    with caplog.at_level(logging.INFO, logger="pg_teach"):
        t._replayed("chunk 7", loader)
        loader.counts.update(legal_count_mismatch=2, v_nonfinite=1)
        t._replayed("chunk 7", loader)
    plain, off = caplog.records[-2:]
    assert plain.levelno == logging.INFO and plain.getMessage().startswith("chunk 7 replayed in this process: ")
    assert "1.2 s waiting" in plain.getMessage()
    assert off.levelno == logging.WARNING and off.getMessage().endswith("(not 0: legal_count_mismatch, v_nonfinite)")


@needs_core
def test_a_chunks_replay_workers_end_before_its_line_is_written(tmp_path, monkeypatch):
    """The chunk's loader is closed before its replay's line is written: a
    line that fails leaves no replay process behind, and its error is the
    one raised."""
    from tools.pg_positions import PositionLoader
    from tools.pg_teach import Teaching
    games, run = _run_dir(tmp_path, 1)
    t = _teaching(tmp_path / "teach", _fresh(tmp_path, games), run, 1, streams=2)
    events, close = [], PositionLoader.close
    monkeypatch.setattr(PositionLoader, "close", lambda self: events.append("closed") or close(self))

    def failing(self, what, loader):
        events.append(what)
        raise RuntimeError("the line")
    monkeypatch.setattr(Teaching, "_replayed", failing)
    with pytest.raises(RuntimeError, match="the line"):
        t.run(steps=1)
    assert events == ["closed", "chunk 0"] and t.step == 1


def test_a_probes_row_is_kept_before_its_replay_line_is_written(tmp_path, monkeypatch):
    """The first probe's row is in probe.jsonl and in the run's probes
    before the line of what its replay counted is written: a line that
    fails loses no row, and its error is the one raised."""
    from tools.pg_teach import Teaching, TeachPass
    games, run = _run_dir(tmp_path, 1)
    monkeypatch.setattr(TeachPass, "read", lambda self: {
        "game_sides": 1, "decisions": 1, "policy_ce": 3.0, "teacher_kl": 0.0, "value_ce": 0.0,
        "value_se": 0.0, "teacher_value_se": 0.0})
    t = _teaching(tmp_path / "teach", _fresh(tmp_path, games), run, 1, streams=2, probe_games=2, probe_every=1)
    lines = []

    def failing(self, what, loader):
        lines.append((what, _log(tmp_path / "teach", "probe.jsonl"), sorted(self.probes)))
        raise RuntimeError("the line")
    monkeypatch.setattr(Teaching, "_replayed", failing)
    with pytest.raises(RuntimeError, match="the line"):
        t.probe()
    [(what, rows, probes)] = lines
    assert what == "the probe's games" and [r["step"] for r in rows] == [0] and probes == [0]


def test_a_logs_rewriting_says_what_it_moved_and_what_it_dropped(tmp_path, caplog):
    """At a start, a log of the run holding rows of steps after the state's,
    a last line cut short, both, or neither but another layout, is written
    again and the line says which; a log as the tool wrote it is left."""
    import logging

    from tools.pg_teach import Teaching
    t = Teaching.__new__(Teaching)
    t.out, t.step = tmp_path, 2
    rows = "".join(json.dumps({"step": k}) + "\n" for k in (1, 2))
    for held, said in ((rows + json.dumps({"step": 3}) + "\n", "1 of its rows, of steps after the last save, moved "
                        "to log.retaken.jsonl"),
                       (rows + '{"step": 3, "deci', "a last line cut short dropped"),
                       (rows + json.dumps({"step": 3}) + "\n" + '{"st', "1 of its rows, of steps after the last "
                        "save, moved to log.retaken.jsonl; a last line cut short dropped"),
                       (rows.replace("\n", "\n\n"), "the same rows, laid out as the tool writes them"),
                       (rows, None)):
        (tmp_path / "log.jsonl").write_text(held, encoding="utf-8")
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="pg_teach"):
            assert [r["step"] for r in t._trim("log.jsonl")] == [1, 2]
        assert (tmp_path / "log.jsonl").read_text(encoding="utf-8") == rows
        assert [r.getMessage() for r in caplog.records] == ([] if said is None else [f"log.jsonl written again: {said}"])


@needs_core
def test_a_step_is_torchs_adam_and_its_readings_the_float64_forms_to_the_bit(tmp_path):
    """`_apply` on a saved gradient, twice: the weights of record, Adam's
    moments and step are torch.optim.Adam's stepped by hand on copies, and
    the step's readings (the gradient's norm, the update's, each group's)
    are the float64 forms the tool read before `squares`, bit for bit. The
    network the pass reads holds the weights of record. One parameter has
    no gradient and keeps its weight."""
    import copy

    from test_pg_adam_step import _old_group_norms, _old_norm
    from tools.pg_adam_step import BETA1, BETA2, EPS
    games, run = _run_dir(tmp_path, 1)
    t = _teaching(tmp_path / "teach", _fresh(tmp_path, games), run, 1)
    torch.manual_seed(4)
    for k, decisions in enumerate((37, 11)):
        grad = {n: torch.randn_like(m) * 10.0 ** -k for n, m in zip(t.names[1:], t.master[1:])}
        master = [torch.nn.Parameter(m.detach().clone()) for m in t.master]
        opt = torch.optim.Adam(master, lr=1.0, betas=(BETA1, BETA2), eps=EPS, maximize=True)
        opt.load_state_dict(copy.deepcopy(t.opt.state_dict()))
        opt.param_groups[0]["lr"] = t.learning_rate(t.step + 1)
        mean = {}
        for n, m in zip(t.names, master):
            m.grad = None if n not in grad else (grad[n] / decisions).to("cpu", torch.float32)
            if m.grad is not None:
                mean[n] = m.grad
        before = [m.detach().clone() for m in master]
        opt.step()
        update = {n: m.detach() - b for n, m, b in zip(t.names, master, before)}

        read = t._apply(grad, decisions)
        assert all(torch.equal(m, ref) for m, ref in zip(t.master, master))
        assert torch.equal(t.master[0], before[0])
        state, ref_state = t.opt.state_dict()["state"], opt.state_dict()["state"]
        assert state.keys() == ref_state.keys() and len(state) == len(t.names) - 1
        assert all(torch.equal(state[i][key], ref_state[i][key]) for i in state for key in state[i])
        assert (read["grad_norm"], read["update_norm"]) == (_old_norm(mean), _old_norm(update))
        assert read["update_norms"] == _old_group_norms(update)
        assert all(torch.equal(p.detach(), m.detach()) for (_, p), m in zip(t.named, t.master))
