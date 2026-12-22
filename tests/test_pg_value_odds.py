"""The value's lesson on the players' odds (tools/pg_teach.py, "The value's
lesson from --value-odds-from on"): its loss, its gradient through the whole
network, and a run that takes it while it goes on."""
import json

import pytest
import torch

from test_pg_teach import CPU, _fresh, _log, _run_dir, _teaching, needs_core


def test_the_loss_at_odds_is_the_results_loss_averaged_at_those_odds():
    """At an estimate of +1 or -1 it is the cross-entropy against that
    result; between, the average of the two at the odds the estimate gives.
    Its gradient is the average gradient of results drawn at those odds, so
    a head that says those odds is at rest, where a drawn result still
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
def test_the_odds_lesson_reaches_every_layer_and_is_the_gradient_of_its_loss(tmp_path):
    """With `value_at_odds` the pass's direction is the gradient of sum log
    pi(action played) less the cross-entropies against the players' logged
    estimates, through the whole network: checked against each game-side
    walked alone. Without it the shared layers get the moves' part alone."""
    from helpers.pg_games import side_forwards
    from tools.pg_game_pass import GamePassConfig
    from tools.pg_pass import load_network
    from tools.pg_positions import positions_of, read_record, result_path
    from tools.pg_teach import TeachPass, round_games, step_readings
    from wesnoth_ai.param_groups import named_model_parameters
    from wesnoth_ai.pg_loss import action_log_probs, value_cross_entropy_at_odds
    games, run = _run_dir(tmp_path, 1)
    records, players = round_games(run, 1, 1)
    teach = TeachPass(load_network(games.checkpoint, CPU), records, players, CPU,
                      GamePassConfig(streams=8, group_decisions=10 ** 6), "order")
    try:
        [(_, _, cut, _, _)] = list(teach.group_gradients())
        teach.value_at_odds = True
        [(_, _, grad, r, _)] = list(teach.group_gradients())
    finally:
        teach.loader.close()
    taught = {(g.file, g.side) for g in teach.sides}
    encoder, model = load_network(games.checkpoint, CPU)
    policy, value, n = torch.zeros(()), torch.zeros(()), 0
    for game, path in records.items():
        assert result_path(path).is_file()
        pos = positions_of(read_record(path), *games.vocab, game=game)
        for side, rows in pos.sides.items():
            if (game, side) not in taught:
                continue
            for row, (out, batch) in zip(rows, side_forwards(encoder, model, rows)):
                policy = policy + action_log_probs(out, batch)[0]
                value = value - value_cross_entropy_at_odds(out.value_logits.float(), torch.tensor([float(row.v)]))[0]
                n += 1
    named = named_model_parameters(model, encoder)
    ref = torch.autograd.grad(policy + value, [p for _, p in named], allow_unused=True)
    worst = scale = moved = 0.0
    for (name, p), a in zip(named, ref):
        a = torch.zeros_like(p) if a is None else a
        got = grad.get(name, torch.zeros_like(p))
        worst, scale = max(worst, float((got - a).abs().max())), max(scale, float(a.abs().max()))
        if name.startswith("model.encoder."):
            moved = max(moved, float((got - cut.get(name, torch.zeros_like(p))).abs().max()))
    assert scale > 0 and worst < 1e-4 * scale + 1e-6
    assert moved > 1e-3 * scale                            # the trunk hears it, and did not before
    read = step_readings(r)
    assert r["decisions"] == n
    assert read["policy_ce"] == pytest.approx(-float(policy.detach()) / n, rel=1e-5)
    assert read["value_ce"] == pytest.approx(-float(value.detach()) / n, rel=1e-5)


@needs_core
def test_a_run_takes_the_odds_at_a_step_not_yet_taken_and_holds_to_it(tmp_path):
    """A run begun without the setting goes on with it: the steps before
    the named one are those of a run without it, and the ones from it on are
    not. config.json then holds the step. A step already taken is refused,
    and so is another step, or none, once the run holds one."""
    games, run = _run_dir(tmp_path, 1)
    start = _fresh(tmp_path, games)
    settings = {"streams": 1, "probe_games": 1, "probe_every": 1}
    plain, taking = tmp_path / "plain", tmp_path / "taking"
    assert _teaching(plain, start, run, 1, **settings).run(steps=3) == 0
    assert _teaching(taking, start, run, 1, **settings).run(steps=1) == 0
    held = json.loads((taking / "config.json").read_text(encoding="utf-8"))
    del held["value_odds_from"]                           # as a run begun before the setting was written
    (taking / "config.json").write_text(json.dumps(held), encoding="utf-8")
    with pytest.raises(ValueError, match="has taken step 1"):
        _teaching(taking, start, run, 1, value_odds_from=1, **settings)
    assert _teaching(taking, start, run, 1, value_odds_from=3, **settings).run(steps=2) == 0
    a, b = _log(plain), _log(taking)
    assert [r["step"] for r in b] == [1, 2, 3]
    same = ("policy_ce", "value_ce", "grad_norm", "update_norm")
    assert [[r[k] for k in same] for r in a[:2]] == [[r[k] for k in same] for r in b[:2]]
    # Step 3 is read before it is taken, on the same weights: the same moves' reading and squared error (policy_ce
    # is what the float32 loss leaves beside the value's, so its last digits move with the value's loss).
    assert a[2]["teacher_kl"] == b[2]["teacher_kl"] and a[2]["value_se"] == b[2]["value_se"]
    assert a[2]["policy_ce"] == pytest.approx(b[2]["policy_ce"], rel=1e-5)
    assert a[2]["value_ce"] != b[2]["value_ce"] and a[2]["grad_norm"] != b[2]["grad_norm"]
    probes = [_log(d, "probe.jsonl") for d in (plain, taking)]
    assert probes[0][2]["value_ce"] == probes[1][2]["value_ce"]      # after step 2: still on the results
    assert probes[0][3]["value_ce"] != probes[1][3]["value_ce"]      # after step 3: on the odds
    assert json.loads((taking / "config.json").read_text(encoding="utf-8"))["value_odds_from"] == 3
    for other in (0, 5):
        with pytest.raises(ValueError, match="value_odds_from differ"):
            _teaching(taking, start, run, 1, value_odds_from=other, **settings)
