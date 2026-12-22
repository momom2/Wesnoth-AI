"""The value's lesson (tools/pg_teach.py, "The value's lesson"): the loss on
the odds the players logged, the share of its gradient let into the network,
and a run that takes the lesson at a restart and leaves it at another."""
import pytest
import torch

from test_pg_teach import CPU, _fresh, _log, _run_dir, _teaching, needs_core

NAMED = {"value_odds": True, "value_through": 0.5}


def test_the_loss_at_odds_is_the_results_loss_averaged_at_those_odds():
    """At an estimate of +1 or -1 it is the cross-entropy against that
    result; between, the average of the two at the odds the estimate gives.
    So a head that says those odds is at rest, where a drawn result still
    pushes it."""
    from wesnoth_ai.model_output import VALUE_N_ATOMS
    from wesnoth_ai.pg_loss import value_cross_entropy, value_cross_entropy_at_odds
    torch.manual_seed(0)
    logits = torch.randn(4, VALUE_N_ATOMS)
    v = torch.tensor([1.0, -1.0, 0.0, 0.5])
    got = value_cross_entropy_at_odds(logits, v)
    win, loss = value_cross_entropy(logits, torch.ones(4)), value_cross_entropy(logits, -torch.ones(4))
    share = torch.tensor([1.0, 0.0, 0.5, 0.75])
    assert torch.allclose(got, share * win + (1 - share) * loss)
    sure = torch.full((1, VALUE_N_ATOMS), -40.0)
    sure[0, 0], sure[0, -1] = torch.log(torch.tensor(0.25)), torch.log(torch.tensor(0.75))
    sure.requires_grad_(True)
    [at_rest] = torch.autograd.grad(value_cross_entropy_at_odds(sure, torch.tensor([0.5])).sum(), sure)
    [pushed] = torch.autograd.grad(value_cross_entropy(sure, torch.tensor([1.0])).sum(), sure)
    assert float(at_rest.abs().max()) < 1e-6 and float(pushed.abs().max()) > 0.2


@needs_core
@pytest.mark.parametrize("as_on_the_card", [False, True])
def test_the_lesson_trains_the_head_whole_and_the_network_by_the_share_let_through(tmp_path, as_on_the_card):
    """On the players' odds with all of the gradient let through, the pass's
    direction is the gradient of sum log pi(action played) less the
    cross-entropies at those odds, through the whole network: checked
    against each game-side walked alone. With a tenth let through, the
    head's gradient is the same and everything below it hears the moves and
    a tenth of the rest; with none, the moves alone, to the bit what it
    hears when the lesson is the results. Again with the steps and their
    layers recomputed and the trunk packed, as the card runs it."""
    from helpers.pg_games import side_forwards
    from tools.pg_game_pass import GamePassConfig
    from tools.pg_pass import load_network
    from tools.pg_positions import positions_of, read_record
    from tools.pg_teach import TeachPass, round_games, step_readings
    from wesnoth_ai.param_groups import group_of, named_model_parameters
    from wesnoth_ai.pg_loss import action_log_probs, value_cross_entropy_at_odds
    games, run = _run_dir(tmp_path, 1)
    records, players = round_games(run, 1, 1)
    start = _fresh(tmp_path, games)
    mode = {"recompute": True, "packed": True, "recompute_layers_from": 0} if as_on_the_card else {}
    got = {}
    for name, lesson in (("results", {}), ("none", {"value_odds": True}),
                         ("tenth", {"value_odds": True, "value_through": 0.1}),
                         ("all", {"value_odds": True, "value_through": 1.0})):
        teach = TeachPass(load_network(start, CPU), records, players, CPU,
                          GamePassConfig(streams=8, group_decisions=10 ** 6, **mode, **lesson), "order")
        [(_, _, got[name], r, _)] = list(teach.group_gradients())
        teach.loader.close()
    encoder, model = load_network(start, CPU)
    policy, value, n = torch.zeros(()), torch.zeros(()), 0
    for game, path in records.items():
        pos = positions_of(read_record(path), *games.vocab, game=game, unit_row_version=encoder.unit_row_version)
        for side, rows in pos.sides.items():
            if not any(g.file == game and g.side == side for g in teach.sides):
                continue
            for row, (out, batch) in zip(rows, side_forwards(encoder, model, rows)):
                policy = policy + action_log_probs(out, batch)[0]
                value = value - value_cross_entropy_at_odds(out.value_logits.float(), torch.tensor([float(row.v)]))[0]
                n += 1
    named = named_model_parameters(model, encoder)
    reference = torch.autograd.grad(policy + value, [p for _, p in named], allow_unused=True)
    scale = max(float(a.abs().max()) for a in reference if a is not None)
    below = 0.0
    for (name, p), a in zip(named, reference):
        a = torch.zeros_like(p) if a is None else a
        none, tenth, every = (got[k].get(name, torch.zeros_like(p)) for k in ("none", "tenth", "all"))
        assert float((every - a).abs().max()) < 1e-4 * scale + 1e-6, name
        if group_of(name) == "value_head":
            assert torch.equal(none, every) and torch.equal(tenth, every), name
        else:
            assert torch.equal(none, got["results"].get(name, torch.zeros_like(p))), name
            assert float((tenth - none - 0.1 * (every - none)).abs().max()) < 1e-4 * scale + 1e-6, name
            below = max(below, float((every - none).abs().max()))
    assert below > 1e-2 * scale                            # the network does hear it when it is let through
    read = step_readings(r)
    assert r["decisions"] == n
    assert read["policy_ce"] == pytest.approx(-float(policy.detach()) / n, rel=1e-5)
    assert read["value_ce"] == pytest.approx(-float(value.detach()) / n, rel=1e-5)


@needs_core
def test_a_run_takes_the_lesson_at_a_restart_and_leaves_it_at_another(tmp_path):
    """A run goes on from its state with the lesson, and later without it.
    Each step's line names the lesson it was taught, the others' lines are
    a plain run's, and config.json is as a plain run writes it, so an older
    tool goes on with the run too. Under the odds with nothing let through
    the network learns the moves as the plain run does; with a share let
    through it does not. The probe reads the value against the results
    whatever is taught."""
    games, run = _run_dir(tmp_path, 2)
    start = _fresh(tmp_path, games)
    settings = {"streams": 1, "probe_games": 1, "probe_every": 1}
    plain, taking = tmp_path / "plain", tmp_path / "taking"
    assert _teaching(plain, start, run, 2, **settings).run(steps=3) == 0
    assert _teaching(taking, start, run, 2, **settings).run(steps=1) == 0
    assert _teaching(taking, start, run, 2, value_odds=True, **settings).run(steps=1) == 0
    with_share = _teaching(taking, start, run, 2, **NAMED, **settings)
    assert not with_share._pass(with_share.probe_games, "probe", 0).config.value_odds
    assert with_share.run(steps=1) == 0
    a, b = _log(plain), _log(taking)
    assert (taking / "config.json").read_bytes() == (plain / "config.json").read_bytes()
    assert [{k: r[k] for k in NAMED if k in r} for r in b] == [{}, {"value_odds": True, "value_through": 0.0}, NAMED]
    assert not any(k in r for r in a for k in NAMED)
    # A step is read before it is taken: its reading of the moves is that of the steps before it.
    assert [r["teacher_kl"] for r in a] == [r["teacher_kl"] for r in b]
    assert a[0]["value_ce"] == b[0]["value_ce"] and a[1]["value_ce"] != b[1]["value_ce"]
    moves = [[r["teacher_kl"] for r in _log(out, "probe.jsonl")] for out in (plain, taking)]
    assert moves[0][:3] == moves[1][:3] and moves[0][3] != moves[1][3]      # after steps 0 to 3
    assert _teaching(taking, start, run, 2, **settings).run(steps=1) == 0
    last = _log(taking)[-1]
    assert last["step"] == 4 and not any(k in last for k in NAMED)


@needs_core
def test_the_command_line_takes_the_lesson(tmp_path):
    from tools.pg_teach import main
    games, run = _run_dir(tmp_path, 1)
    argv = ["--start", str(_fresh(tmp_path, games)), "--run", str(run), "--rounds", "1", "1",
            "--out", str(tmp_path / "out"), "--lr", "0.003", "--warmup", "0", "--seed", "3", "--streams", "1",
            "--probe-games", "0", "--probe-every", "0", "--workers", "0", "--device", "cpu", "--steps", "1"]
    assert main(argv + ["--value-odds", "--value-through", "0.5"]) == 0
    [row] = _log(tmp_path / "out")
    assert {k: row[k] for k in NAMED} == NAMED
    with pytest.raises(SystemExit):
        main(argv + ["--value-through", "1.5"])
