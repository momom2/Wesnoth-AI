"""The value's lesson (tools/pg_teach.py, "The value's lesson"): the loss on
the players' odds, the share of its gradient let into the network, and a run
that takes another lesson while it goes on."""
import json

import pytest
import torch

from test_pg_teach import CPU, _fresh, _log, _run_dir, _teaching, needs_core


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
def test_a_lesson_trains_the_head_whole_and_the_network_by_the_share_let_through(tmp_path):
    """On the players' odds with all of the gradient let through, the pass's
    direction is the gradient of sum log pi(action played) less the
    cross-entropies at those odds, through the whole network: checked
    against each game-side walked alone, as is the reading of the estimate's
    distance from the players'. With a tenth let through, the head's
    gradient is the same and everything below it hears the moves and a tenth
    of the rest; with none, the moves alone, to the bit what it hears when
    the lesson is the results."""
    from helpers.pg_games import side_forwards
    from tools.pg_game_pass import GamePassConfig, ValueLesson
    from tools.pg_pass import load_network
    from tools.pg_positions import positions_of, read_record
    from tools.pg_teach import TeachPass, round_games, step_readings
    from wesnoth_ai.param_groups import group_of, named_model_parameters
    from wesnoth_ai.pg_loss import action_log_probs, value_cross_entropy_at_odds
    games, run = _run_dir(tmp_path, 1)
    records, players = round_games(run, 1, 1)
    start = _fresh(tmp_path, games)
    teach = TeachPass(load_network(start, CPU), records, players, CPU,
                      GamePassConfig(streams=8, group_decisions=10 ** 6), "order")
    got = {}
    try:
        for name, lesson in (("results", ValueLesson()), ("none", ValueLesson(odds=True)),
                             ("tenth", ValueLesson(odds=True, through=0.1)),
                             ("all", ValueLesson(odds=True, through=1.0))):
            teach.lesson = lesson
            [(_, _, grad, r, _)] = list(teach.group_gradients())
            got[name] = grad
    finally:
        teach.loader.close()
    encoder, model = load_network(start, CPU)
    policy, value, gap, n = torch.zeros(()), torch.zeros(()), 0.0, 0
    for game, path in records.items():
        pos = positions_of(read_record(path), *games.vocab, game=game, unit_row_version=encoder.unit_row_version)
        for side, rows in pos.sides.items():
            if not any(g.file == game and g.side == side for g in teach.sides):
                continue
            for row, (out, batch) in zip(rows, side_forwards(encoder, model, rows)):
                v = torch.tensor([float(row.v)])
                policy = policy + action_log_probs(out, batch)[0]
                value = value - value_cross_entropy_at_odds(out.value_logits.float(), v)[0]
                gap, n = gap + float((out.value.detach().squeeze() - v) ** 2), n + 1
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
    assert read["value_gap"] == pytest.approx(gap / n, rel=1e-4)


@needs_core
def test_a_run_takes_a_lesson_at_a_step_not_yet_taken_and_holds_to_it(tmp_path):
    """A run begun without a lesson goes on with two: the steps before the
    first are those of a run without them. Under the odds with nothing let
    through the network still learns the moves as that run does, and once a
    share is let through it does not. config.json then holds both. A lesson
    from a step already taken is refused, and so is a run that changes or
    drops one it holds."""
    games, run = _run_dir(tmp_path, 1)
    start = _fresh(tmp_path, games)
    settings = {"streams": 1, "probe_games": 0}
    plain, taking = tmp_path / "plain", tmp_path / "taking"
    assert _teaching(plain, start, run, 1, **settings).run(steps=4) == 0
    assert _teaching(taking, start, run, 1, **settings).run(steps=1) == 0
    held = json.loads((taking / "config.json").read_text(encoding="utf-8"))
    del held["value_lessons"]                             # as a run begun before the setting was
    (taking / "config.json").write_text(json.dumps(held), encoding="utf-8")
    with pytest.raises(ValueError, match="has taken step 1"):
        _teaching(taking, start, run, 1, value_lessons=((1, "odds", 0.0),), **settings)
    lessons = ((2, "odds", 0.0), (3, "odds", 0.5))
    assert _teaching(taking, start, run, 1, value_lessons=lessons, **settings).run(steps=2) == 0
    assert _teaching(taking, start, run, 1, value_lessons=lessons, **settings).run(steps=1) == 0
    a, b = _log(plain), _log(taking)
    assert [r["step"] for r in b] == [1, 2, 3, 4]
    # Each step is read before it is taken: its reading of the moves is that of the steps before it.
    assert [r["teacher_kl"] for r in a[:3]] == [r["teacher_kl"] for r in b[:3]]
    assert a[3]["teacher_kl"] != b[3]["teacher_kl"]
    assert a[0]["value_ce"] == b[0]["value_ce"] and a[1]["value_ce"] != b[1]["value_ce"]
    assert a[1]["value_gap"] == b[1]["value_gap"] and a[2]["value_gap"] != b[2]["value_gap"]
    assert json.loads((taking / "config.json").read_text(encoding="utf-8"))["value_lessons"] == [
        list(row) for row in lessons]
    for other in ((), lessons[:1], ((2, "odds", 0.0), (3, "odds", 0.1))):
        with pytest.raises(ValueError, match="value_lessons differ"):
            _teaching(taking, start, run, 1, value_lessons=other, **settings)


@pytest.mark.parametrize("lessons", [((5, "odds", 0.0), (5, "odds", 0.1)), ((9, "odds", 0.0), (5, "odds", 0.1)),
                                     ((0, "odds", 0.0),), ((5, "score", 0.0),), ((5, "odds", 1.5),)])
def test_lessons_that_make_no_schedule_are_refused(lessons):
    from tools.pg_teach import TeachConfig
    with pytest.raises(ValueError, match="lesson"):
        TeachConfig("", 0, "", 0, 0.0, 0, value_lessons=lessons)
