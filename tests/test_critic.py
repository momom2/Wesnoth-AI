"""The critic (tools/critic.py, tools/critic_teach.py): what it reads of a
stored game, what it answers, and its teaching."""
from __future__ import annotations

import functools
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import game_core as gc  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.pg_records import Decision, decisions_of  # noqa: E402
from wesnoth_ai.server_priors import KIND_END_TURN, KIND_MOVE  # noqa: E402

pytestmark = pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
CPU = torch.device("cpu")


@functools.lru_cache(maxsize=None)
def _suite():
    """Two games of a turn-form network with a winner each, the network's
    checkpoint, and every turn of both as a critic reads it."""
    from helpers.pg_games import played_turn_games
    from test_pg_game_pass import with_results
    from tools.critic import OfSides, turns_in_order
    played = played_turn_games(2)
    records, z = with_results(played.records, dict(zip(sorted(played.records), ("win", "loss"))), played.root / "with_winners")
    ck = torch.load(played.checkpoint, map_location="cpu", weights_only=True)
    paths = sorted(records.values())
    return SimpleNamespace(played=played, ck=ck, paths=paths, z=z, turns=list(turns_in_order(paths, OfSides(), ck)))


def _decision(side: int, v: float = 0.0, kind: int = KIND_MOVE, cmd: int = 0) -> Decision:
    return Decision(side=side, cmd=cmd, refused=cmd < 0, action=(0, kind, 0, -1), n=1, mass=1.0, logp=0.0, H=0.0,
                    p_end=0.0, p_att=0.0, p_rec=0.0, p_att_actor=float("nan"), cdf=(0.0, 1.0), v=v)


def test_an_open_view_shows_every_unit_and_the_other_faction_and_leaves_the_game_alone():
    from tools.critic import open_view
    from tools.pg_positions import read_record, replayed
    from tools.preencode_sequences import ENCODING
    s = _suite()
    types, factions = s.ck["unit_type_to_id"], s.ck["faction_to_id"]
    hidden = 0
    for path in s.paths:
        rec = read_record(path)
        for _, cs in replayed(rec, decisions_of(rec)):
            before, state = cs.state_key(), cs.to_state()
            raw = open_view(cs, types, factions, 3)
            fogged = cs.encode_raw(type_to_id=types, faction_to_id=factions, unit_row_version=3, **ENCODING)
            assert cs.state_key() == before and bool(cs.core.globals_export()["fog_on"])
            side = state.global_info.current_side
            on_board = sorted((u.position.x, u.position.y, u.side == side) for u in state.map.units)
            assert sorted(zip(raw.unit_xs, raw.unit_ys, raw.unit_is_ours == 1.0)) == on_board
            their = state.sides[2 - side].faction
            assert raw.their_faction_probs[factions[their]] == 1.0 == raw.their_faction_probs.sum()
            assert raw.sight_type_ids is None or len(raw.sight_type_ids) == 0
            hidden += len(on_board) - len(fogged.unit_xs)
    assert hidden > 0                                       # the player did not see them all


def test_a_games_turns_hold_each_decision_once_in_the_order_played():
    from tools.critic import side_turns
    from tools.pg_positions import positions_of, read_record
    s = _suite()
    for path, turns in zip(s.paths, s.turns):
        rec, game = read_record(path), path.name.split(".")[0]
        decisions = decisions_of(rec)
        assert [i for t in side_turns(decisions) for i in t] == list(range(len(decisions)))
        of = positions_of(rec, s.ck["unit_type_to_id"], s.ck["faction_to_id"])
        want = sorted(([p.index for p in g], side, turn) for side, rows in of.sides.items()
                      for turn, g in itertools.groupby(rows, key=lambda p: p.turn))
        got = [(list(range(t.first, t.first + t.rows.decisions)), t.side, t.turn) for t in turns]
        assert got == want
        for t in turns:
            assert (t.game, t.z) == (game, s.z[(game, t.side)])
            assert t.own.tolist() == pytest.approx([decisions[t.first + i].v for i in range(t.rows.decisions)])


def test_a_turn_ends_with_its_side_or_at_an_end_turn_that_was_carried_out():
    from tools.critic import side_turns
    end = KIND_END_TURN
    decisions = [_decision(1), _decision(1, kind=end, cmd=-1), _decision(1, kind=end), _decision(2), _decision(2), _decision(1),
                 _decision(1, kind=end), _decision(1)]      # the other side had no decision between the last two
    assert side_turns(decisions) == [range(0, 3), range(3, 5), range(5, 7), range(7, 8)]


def test_both_sides_estimate_is_the_mean_with_the_other_sides_latest():
    from tools.critic import estimates_of_both
    decisions = [_decision(1, 0.2), _decision(1, 0.4), _decision(2, -0.6), _decision(2, 0.0), _decision(1, 0.5)]
    assert estimates_of_both(decisions).tolist() == pytest.approx([0.2, 0.4, -0.5, -0.2, 0.25])


def test_the_draw_of_a_games_turns_repeats_and_differs_between_games():
    from tools.critic import Draw
    turns = [range(i, i + 1) for i in range(40)]
    drawn = {g: Draw(3, "seed")(g, turns, []) for g in ("a", "b", "c")}
    assert drawn == {g: Draw(3, "seed")(g, turns, []) for g in drawn} and drawn != {g: Draw(3, "other")(g, turns, []) for g in drawn}
    assert all(len(set(d)) == 3 for d in drawn.values()) and len({tuple(d) for d in drawn.values()}) == 3
    assert sorted(Draw(3, "seed")("a", turns[:2], [])) == [0, 1]


def _alone(reader, turn, i):
    """The network's value at decision `i`, read as a player reads it: the turn so far, nothing after it."""
    from wesnoth_ai.turn_form import layout_of, turn_index
    rows = turn.rows
    layout = layout_of([rows], reader.slots, closing=True)
    streams = reader.encoder.embed_staged(reader.encoder.stage_raws(rows.raws, device=CPU))
    with torch.no_grad():
        out, _ = reader.model.forward_turns(streams, turn_index(layout, CPU),
                                            MemoryBatch(padded=reader.model.initial_memory(reader.slots)[None], counts=[reader.slots]))
    return float(out.value[i])


def test_a_critics_estimates_are_the_networks_whatever_the_batches():
    from tools.critic import CriticReader
    s = _suite()
    turns = [t for ts in s.turns for t in ts]
    want = [[_alone(CriticReader(s.ck, CPU), t, i) for i in range(t.rows.decisions)] for t in turns[:4]]
    for rows in (12_000, 700):
        got = CriticReader(s.ck, CPU, rows).values(turns)
        assert [len(v) for v in got] == [t.rows.decisions for t in turns]
        for a, b in zip(got, want):
            assert a.tolist() == pytest.approx(b, abs=1e-5)


def test_a_pass_weighs_its_decisions_by_the_critics_estimates(tmp_path):
    """The pass with a critic is the pass over the same games whose players had logged the critic's estimates."""
    import shutil
    from helpers.pg_games import save_network, tiny_network
    from tools.critic import CriticReader
    from tools.eval_provenance import file_sha256
    from tools.game_record import GameRecordLog
    from tools.pg_game_pass import GamePass, GamePassConfig
    from tools.pg_positions import read_record
    s = _suite()
    vocab, encoder, model = tiny_network(9, turn_form=1)
    with torch.no_grad():
        model.value_head[-1].weight.normal_(0, 5.0, generator=torch.Generator().manual_seed(5))    # estimates that differ
    critic = save_network(tmp_path / "critic.pt", vocab, encoder, model)
    reader = CriticReader(torch.load(critic, map_location="cpu", weights_only=True), CPU)
    said = shutil.copytree(s.paths[0].parent, tmp_path / "said")
    errors = []
    for path, turns in zip(s.paths, s.turns):
        rec = read_record(path)
        for t in turns:
            for i in range(t.rows.decisions):
                v = rec["decisions"][t.first + i]["v"] = _alone(reader, t, i)
                errors.append((v - t.z) ** 2)
        (said / path.name).unlink()
        GameRecordLog(said / path.name).write(rec)

    def run(paths, **config):
        return GamePass(s.played.checkpoint, {p.name.split(".")[0]: p for p in paths}, CPU, GamePassConfig(lam=0.9, **config)).run()

    a, b, own = run(s.paths, critic=str(critic)), run([said / p.name for p in s.paths]), run(s.paths)
    size = max(float(x.abs().max()) for x in b["total"].values())
    assert all(torch.allclose(a["total"][n], x, rtol=1e-3, atol=1e-5 * size) for n, x in b["total"].items())
    assert a["weight"]["mean_square"] == pytest.approx(b["weight"]["mean_square"], rel=1e-4)
    apart, long = (sum(float((x ** 2).sum()) for x in xs) ** 0.5
                   for xs in ([a["total"][n] - x for n, x in own["total"].items()], a["total"].values()))
    assert apart > 0.1 * long                              # the players' own estimates give another gradient
    assert a["critic"] == {"sha256": file_sha256(critic), "squared_error": pytest.approx(np.mean(errors), rel=1e-4)}
    assert own["critic"] is None


def test_a_batch_holds_at_most_its_rows_and_every_turn_once():
    from tools.critic import batches_of
    turns = [t for ts in _suite().turns for t in ts]
    batches = batches_of(turns, 900, 64)
    assert sorted(id(t) for b in batches for t in b) == sorted(map(id, turns)) and len(batches) > 1
    assert all(len(b) == 1 or sum(t.rows.rows + 64 for t in b) <= 900 for b in batches)


def _teach(out, *more):
    from tools.critic_teach import main
    s = _suite()
    folder = str(s.paths[0].parent)
    return main(["--start", str(s.played.checkpoint), "--games", folder, "--held-out", folder, "--out", str(out),
                 "--steps", "4", "--step-games", "1", "--warmup", "2", "--lr", "3e-3", "--workers", "0", "--probe-every", "2",
                 "--device", "cpu", *more])


def test_a_step_is_the_mean_cross_entropys_gradient_over_the_turns_decisions(tmp_path, monkeypatch):
    from tools.critic import CriticReader
    from tools.critic_teach import CriticConfig, CriticTeaching
    from wesnoth_ai.pg_loss import value_cross_entropy
    s = _suite()
    turns = [t for ts in s.turns for t in ts]
    made = CriticTeaching(tmp_path, s.played.checkpoint, s.paths, s.paths[:1], 0, CPU, CriticConfig(steps=1, step_games=2, rows=900))
    taken = {}
    monkeypatch.setattr(made.opt, "step", lambda: taken.update({i: p.grad.clone() for i, p in enumerate(made.params) if p.grad is not None}))
    row = made._teach(turns)
    fresh = CriticReader(s.ck, CPU)
    params = [p for m in (fresh.model, fresh.encoder) for p in m.parameters() if p.requires_grad]
    logits = fresh.logits(turns)
    z = torch.tensor([t.z for t in turns for _ in range(t.rows.decisions)])
    loss = value_cross_entropy(logits, z).mean()
    want = torch.autograd.grad(loss, params, allow_unused=True)
    size = max(float(w.abs().max()) for w in want if w is not None)
    assert row["ce"] == pytest.approx(float(loss.detach()), rel=1e-5) and set(z.tolist()) == {1.0, -1.0}
    for i, w in enumerate(want):
        assert (i not in taken or not taken[i].any()) if w is None else torch.allclose(taken[i], w, rtol=1e-4, atol=1e-5 * size)
    assert sum(w is not None and bool(w.any()) for w in want) > len(want) // 2            # through the trunk and the encoder


def test_steps_on_the_same_turns_bring_the_estimates_to_their_results(tmp_path):
    from tools.critic_teach import CriticConfig, CriticTeaching
    s = _suite()
    turns = [t for ts in s.turns for t in ts]
    made = CriticTeaching(tmp_path, s.played.checkpoint, s.paths, s.paths[:1], 0, CPU,
                          CriticConfig(steps=1, step_games=2, lr=3e-3, warmup=1, last_rate=1.0))
    errors = [made._teach(turns)["se"] for _ in range(100)]
    assert errors[0] > 0.9 and errors[-1] < 0.3


def test_a_target_blends_the_later_estimates_and_the_result_over_both_sides_decisions():
    from tools.critic import lambda_targets
    seen, sides = [0.2, 0.4, 0.5, -0.1], [1, 1, 2, 1]                        # in side 1's view 0.2, 0.4, -0.5, -0.1; it wins
    assert lambda_targets(seen, sides, 1.0, 1.0).tolist() == pytest.approx([1.0, 1.0, -1.0, 1.0])
    assert lambda_targets(seen, sides, 1.0, 0.0).tolist() == pytest.approx([0.4, -0.5, 0.1, 1.0])
    assert lambda_targets(seen, sides, 1.0, 0.5).tolist() == pytest.approx([0.1875, -0.025, -0.45, 1.0])


def test_every_game_is_read_before_one_is_read_again_and_its_turns_carry_their_targets(tmp_path):
    from tools.critic import lambda_targets
    from tools.critic_teach import CriticConfig, CriticTeaching, targets_of
    s = _suite()
    folder, sides = s.paths[0].parent, [np.concatenate([np.full(t.rows.decisions, t.side) for t in ts]) for ts in s.turns]
    seen = [np.random.default_rng(g).uniform(-1, 1, len(x)).astype(np.float32) for g, x in enumerate(sides)]
    z = [np.concatenate([np.full(t.rows.decisions, t.z) for t in ts]) for ts in s.turns]
    np.savez(tmp_path / f"{folder.parent.name}_{folder.name}.npz", critic=np.concatenate(seen), side=np.concatenate(sides),
             z=np.concatenate(z), game=np.repeat([0, 1], [len(x) for x in sides]))
    want = {ts[0].game: lambda_targets(seen[g], sides[g], z[g][0] * (1 if sides[g][0] == 1 else -1), 0.9) for g, ts in enumerate(s.turns)}
    made = CriticTeaching(tmp_path / "run", s.played.checkpoint, s.paths, s.paths[:1], 0, CPU, CriticConfig(steps=1, target_lam=0.9),
                          targets_of([folder], tmp_path, 0.9))
    drawn = list(itertools.islice(made.drawn(0), 4))
    first = [[t.first for t in ts] for ts in drawn]
    assert {drawn[0][0].game, drawn[1][0].game} == {drawn[2][0].game, drawn[3][0].game} == set(want)
    assert sorted(first[:2]) != sorted(first[2:]) and [t.first for t in next(made.drawn(3))] == first[3]
    for t in (t for ts in drawn for t in ts):
        assert t.target.tolist() == want[t.game][t.first:t.first + t.rows.decisions].tolist()


def test_a_step_teaches_a_turns_targets_in_its_results_place(tmp_path):
    import dataclasses

    from tools.critic import CriticReader
    from tools.critic_teach import CriticConfig, CriticTeaching
    from wesnoth_ai.pg_loss import value_cross_entropy
    s = _suite()
    turns = [dataclasses.replace(t, target=np.linspace(-0.9, 0.7, t.rows.decisions, dtype=np.float32)) for t in s.turns[0]]
    win = torch.from_numpy(np.concatenate([(1 + t.target) / 2 for t in turns]))
    with torch.no_grad():
        logits = CriticReader(s.ck, CPU).logits(turns)
        won, lost = (value_cross_entropy(logits, torch.full_like(win, z)) for z in (1.0, -1.0))
    made = CriticTeaching(tmp_path, s.played.checkpoint, s.paths, s.paths[:1], 0, CPU, CriticConfig(steps=1), {})
    assert made._teach(turns)["ce"] == pytest.approx(float((win * won + (1 - win) * lost).mean()), rel=1e-5)


def test_the_teaching_goes_on_where_it_stopped(tmp_path):
    from tools.critic import CriticReader
    assert _teach(tmp_path / "whole") == 0
    (tmp_path / "cut").mkdir()
    (tmp_path / "cut" / "STOP").write_text("after the first step", encoding="utf-8")
    assert _teach(tmp_path / "cut") == 0
    assert len((tmp_path / "cut" / "log.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    (tmp_path / "cut" / "STOP").unlink()
    assert _teach(tmp_path / "cut") == 0
    for name in ("critic.pt", "critic_ema.pt"):
        a, b = (torch.load(tmp_path / d / name, map_location="cpu", weights_only=True) for d in ("whole", "cut"))
        assert a["critic"]["step"] == 4 and a["turn_form"] == 2
        for part in ("model_state", "encoder_state"):
            assert all(torch.equal(x, b[part][k]) for k, x in a[part].items())
    probes = [json.loads(x) for x in (tmp_path / "whole" / "probe.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(p["step"], p["of"]) for p in probes] == [(k, w) for k in (0, 2, 4) for w in ("weights", "average")]
    # The last probe's reading is the written network's own.
    s = _suite()
    from tools.critic import Draw, turns_in_order
    held = [t for ts in turns_in_order(s.paths, Draw(2, "held out"), s.ck) for t in ts]
    v = CriticReader(torch.load(tmp_path / "whole" / "critic.pt", map_location="cpu", weights_only=True), CPU).values(held)
    assert probes[-2]["se"] == pytest.approx(float(np.concatenate([(x - t.z) ** 2 for x, t in zip(v, held)]).mean()), rel=1e-4)


def test_a_network_that_reads_each_decision_alone_starts_no_critic(tmp_path):
    from helpers.pg_games import played_games
    from tools.critic_teach import CriticConfig, CriticTeaching
    with pytest.raises(SystemExit, match="one sequence"):
        CriticTeaching(tmp_path, played_games().checkpoint, [], [], 0, CPU, CriticConfig(steps=1))
