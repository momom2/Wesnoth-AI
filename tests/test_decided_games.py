"""Self-play games ended once they are decided (tools/decided_games.py): the
watch over a game's estimates, whole games of a tiny network with it, and what
the learning reads of them."""
from __future__ import annotations

import atexit
import functools
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.decided_games import DecidedGame, played_out, tally, too_sure, worth  # noqa: E402

SLOT = (2, 13)                              # side A plays side 2


def test_a_game_ends_with_the_first_decision_at_which_the_mean_of_both_estimates_calls_it():
    watch = DecidedGame(0.8)
    assert watch.winner(1, 0.99, 3) is None                             # the other side has said nothing yet
    assert watch.winner(2, -0.5, 4) is None and watch.passed is None
    assert watch.winner(2, -0.7, 6) == 1
    assert watch.passed == {"command": 6, "estimate": pytest.approx(0.845), "threshold": 0.8, "played_out": False}
    other = DecidedGame(0.8)
    assert other.winner(2, 0.9, 1) is None and other.winner(1, -0.9, 2) == 2
    assert other.passed["estimate"] == pytest.approx(-0.9)              # side 1's chances, whoever decided


def test_a_game_played_out_says_where_it_would_have_ended():
    watch = DecidedGame(0.8, play_out=True)
    assert watch.winner(1, 0.9, 3) is None and watch.winner(2, -0.9, 4) is None
    first = dict(watch.passed)
    assert first["played_out"] and watch.winner(2, -1.0, 5) is None and watch.passed == first


def test_an_estimate_that_is_no_number_ends_no_game():
    watch = DecidedGame(0.8)
    assert watch.winner(1, float("nan"), 0) is None and watch.winner(2, -1.0, 1) is None and watch.passed is None


def test_a_game_ends_at_any_estimate_once_it_has_the_commands_it_may():
    watch = DecidedGame(0.8, most=10)
    assert watch.winner(1, 0.2, 3) is None and watch.winner(2, -0.4, 9) is None and watch.passed is None
    assert watch.winner(1, 0.2, 10) == 1
    assert watch.passed == {"command": 10, "estimate": pytest.approx(0.3), "threshold": 0.8, "played_out": False}
    out = DecidedGame(0.8, play_out=True, most=10)                      # one that is played out ends there too,
    assert out.winner(1, 0.9, 3) is None and out.winner(2, -0.9, 4) is None and out.passed["played_out"]
    assert out.winner(2, 0.95, 12) == 2                                 # with what is said then
    assert out.passed == {"command": 12, "estimate": pytest.approx(-0.025), "threshold": 0.8, "played_out": False}
    still = DecidedGame(0.8, most=2)
    assert still.winner(1, 0.5, 5) is None                              # the other side has said nothing yet,
    assert still.winner(2, float("nan"), 6) is None and still.winner(2, -0.1, 7) == 1   # or nothing that counts


def _mean_of_both(decisions):
    """At each decision the mean of what each side last said, as side 1's chances."""
    said, out = {}, []
    for d in decisions:
        said[d.side] = float(d.v) if d.side == 1 else -float(d.v)
        out.append(sum(said.values()) / len(said))
    return out


@functools.lru_cache(maxsize=None)
def _games() -> SimpleNamespace:
    """One game of a tiny network as it is, ended as decided at the last
    of its highest estimates so far, and played out past that."""
    from helpers.pg_games import game_stem, save_network, selfplay_games, tiny_network
    from tools.pg_positions import read_record
    from wesnoth_ai.pg_records import decisions_of
    root = Path(tempfile.mkdtemp(prefix="decided_games_"))
    atexit.register(shutil.rmtree, root, True)
    vocab, encoder, model = tiny_network()
    checkpoint = save_network(root / "net.pt", vocab, encoder, model)

    def play(name, *extra):
        [path] = selfplay_games(checkpoint, root / name, [SLOT], extra=extra).values()
        return SimpleNamespace(dir=root / name, path=path, rec=read_record(path),
                               result=json.loads((root / name / f"{game_stem(*SLOT)}.json").read_text(encoding="utf-8")))

    whole = play("whole")
    decisions = decisions_of(whole.rec)
    both = [abs(x) for x in _mean_of_both(decisions)]
    spoken = next(i for i, d in enumerate(decisions) if d.side == 2)    # from here on both sides have
    at = max(i for i in range(spoken + 1, len(both) - 1) if both[i] > max(both[spoken:i]))
    threshold = (both[at] + max(both[spoken:at])) / 2
    return SimpleNamespace(whole=whole, cut=play("cut", "--stop-decided", str(threshold)), threshold=threshold, at=at,
                           full=play("full", "--stop-decided", str(threshold), "--play-out"), checkpoint=checkpoint,
                           decisions=decisions, both=both)


def test_the_game_is_the_same_up_to_its_end_and_a_game_played_out_is_the_same_throughout():
    g = _games()
    whole, cut, full = g.whole.rec, g.cut.rec, g.full.rec
    assert cut["decisions"] == whole["decisions"][:g.at + 1]
    assert cut["commands"] == whole["commands"][:len(cut["commands"])] and len(cut["commands"]) < len(whole["commands"])
    assert (full["commands"], full["final_digest"]) == (whole["commands"], whole["final_digest"])
    passed = cut["decided"]
    assert cut["ended_by"] == "decided" and g.whole.result["decided"] is None and "decided" not in whole
    assert passed["command"] == g.decisions[g.at].cmd and abs(passed["estimate"]) == pytest.approx(g.both[g.at])
    assert cut["winner"] == (1 if passed["estimate"] > 0 else 2) and not passed["played_out"]
    assert full["decided"] == {**passed, "played_out": True} == g.full.result["decided"]
    assert g.cut.result["outcome_a"] == ("win" if cut["winner"] == SLOT[0] else "loss")
    assert g.cut.result["ended_by"] == "decided" and g.cut.result["stop_decided"] == g.threshold


def test_a_real_game_ends_after_its_commands(tmp_path):
    from helpers.pg_games import selfplay_games
    from tools.pg_positions import read_record
    g = _games()
    spoken = next(i for i, d in enumerate(g.decisions) if d.side == 2)
    most = g.decisions[spoken + 5].cmd
    at = next(i for i, d in enumerate(g.decisions) if i > spoken and d.cmd >= most)
    [path] = selfplay_games(g.checkpoint, tmp_path / "long", [SLOT], extra=(
        "--stop-decided", "0.999", "--play-out", "--stop-after", str(most))).values()
    rec = read_record(path)
    assert rec["decisions"] == g.whole.rec["decisions"][:at + 1] and rec["ended_by"] == "decided"
    assert rec["decided"]["command"] == g.decisions[at].cmd and not rec["decided"]["played_out"]
    assert worth(rec) == pytest.approx(g.both[at])


def test_the_estimate_a_game_ended_with_stands_for_its_result():
    from tools.pg_game_pass import own_sides
    from tools.pg_positions import record_facts
    from helpers.pg_games import SLOTS
    g = _games()
    name = g.cut.path.name.split(".")[0]
    facts = record_facts({name: g.cut.path})
    estimate = g.cut.rec["decided"]["estimate"]
    assert facts[name][1]["z"] == pytest.approx(estimate) and facts[name][2]["z"] == pytest.approx(-estimate)
    mine, others = own_sides(facts, facts[name][1]["checkpoint_sha256"], SLOTS, facts[name][1]["procedure"])
    assert len(mine) == 2 and others == 0                               # the winner agrees with the estimate's sign
    assert worth(g.full.rec) == worth(g.whole.rec) == 1.0 and worth(g.cut.rec) == pytest.approx(abs(estimate))
    assert record_facts({name: g.full.path})[name][1]["z"] == 0.0       # no side had won at the turn limit


def test_an_outdirs_games_end_by_one_rule_and_make_no_match():
    from tools.elo_collect import main as collect
    from tools.elo_eval_game import main as play
    from tools.run_elo_batch import main as batch
    from helpers.pg_games import LABELS, SLOTS, selfplay_games
    g = _games()
    a, b = ([f"--label-{x}", label, f"--spec-{x}", str(g.checkpoint)] for x, label in zip("ab", LABELS))
    raw = ["--mcts-sims", "0", "--raw-temperature-a", "1", "--raw-temperature-b", "1", "--memory-a", str(SLOTS),
           "--memory-b", str(SLOTS), "--max-turns", str(g.cut.result["max_turns"]), "--device", "cpu", "--log-decisions"]
    slot = ["x", LABELS[0], str(g.checkpoint), LABELS[1], str(g.checkpoint), *map(str, SLOT), str(g.cut.dir)]
    with pytest.raises(SystemExit, match="--stop-decided"):
        selfplay_games(g.checkpoint, g.cut.dir, [SLOT])
    with pytest.raises(SystemExit, match="--stop-decided"):
        batch(["x", *a, *b, "--outdir", str(g.cut.dir), "--games", "1", *raw, "--time-budget-min", "0"])
    with pytest.raises(SystemExit, match="training games"):
        collect(["x", str(g.cut.dir), "--no-catalog"])
    for wrong in (["--play-out"], ["--stop-decided", "1.5"], ["--stop-after", "50"]):
        with pytest.raises(SystemExit, match="between 0 and 1"):
            play([*slot, *raw, *wrong])


def test_a_batch_plays_its_first_games_out(tmp_path, monkeypatch):
    """The share of the games that --play-out names, by a stand-in for the
    game that writes down its own options."""
    from tools import run_elo_batch
    from tests.helpers.selfplay_games import tiny_checkpoint
    script = tmp_path / "game.py"
    script.write_text("import json, pathlib, sys\n"
                      "a = sys.argv\n"
                      "out = pathlib.Path(a[7]) / f'game_{a[1]}_{a[3]}_s{a[5]}_{a[6]}.json'\n"
                      "out.write_text(json.dumps({'outcome_a': 'win', 'argv': a[8:]}))\n", encoding="utf-8")
    monkeypatch.setattr(run_elo_batch, "GAME_SCRIPT", script)
    spec, out = tiny_checkpoint(tmp_path / "net.pt"), tmp_path / "games"
    run_elo_batch.main(["x", "--label-a", "A", "--spec-a", spec, "--label-b", "B", "--spec-b", spec, "--outdir", str(out),
                        "--games", "5", "--max-extra-games", "0", "--jobs", "1", "--mcts-sims", "0", "--device", "cpu",
                        "--raw-temperature-a", "1", "--raw-temperature-b", "1", "--log-decisions", "--min-free-mb", "0",
                        "--seed-base", "100", "--stop-decided", "0.9", "--play-out", "0.3", "--stop-after", "50"])
    options = {int(p.stem.split("_")[-1]) - 100: json.loads(p.read_text(encoding="utf-8"))["argv"]
               for p in out.glob("game_*.json")}
    assert sorted(options) == [0, 1, 2, 3, 4]
    assert all(o[o.index("--stop-decided") + 1] == "0.9" for o in options.values())
    assert all(o[o.index("--stop-after") + 1] == "50" for o in options.values())
    assert [i for i in sorted(options) if "--play-out" in options[i]] == [0, 1]
    assert [played_out(n, 0.2) for n in (0, 1, 5, 6, 204)] == [0, 1, 1, 2, 41]


def test_a_chance_is_taught_as_one_and_a_result_as_before():
    from wesnoth_ai.pg_loss import result_cross_entropy, value_cross_entropy
    from wesnoth_ai.model_output import VALUE_N_ATOMS
    logits = torch.randn(5, VALUE_N_ATOMS, generator=torch.Generator().manual_seed(1), requires_grad=True)
    results, chances = torch.tensor([1.0, -1.0, 0.0, 1.0, -1.0]), torch.tensor([0.93, -0.5, 0.1, 1.0, -1.0])
    whole, plain = result_cross_entropy(logits, results), value_cross_entropy(logits, results)
    assert torch.equal(whole, plain)
    assert torch.equal(*(torch.autograd.grad(x.sum(), logits, retain_graph=True)[0] for x in (whole, plain)))
    won, lost = (value_cross_entropy(logits, torch.full((5,), z)) for z in (1.0, -1.0))
    want = (1 + chances) / 2 * won + (1 - chances) / 2 * lost
    assert result_cross_entropy(logits, chances).tolist() == pytest.approx(want.tolist(), rel=1e-6)


def _result(path, side_a, outcome, estimate=None, out=False):
    path.write_text(json.dumps({"side_a": side_a, "outcome_a": outcome, "decided": None if estimate is None else {
        "estimate": estimate, "played_out": out}}), encoding="utf-8")


def test_the_games_played_out_say_how_often_the_estimates_are_wrong(tmp_path):
    for i, args in enumerate([(1, "win", 0.95), (2, "win", -0.95, True), (2, "loss", -0.95, True), (1, "loss", 0.92, True),
                              (1, "timeout", 0.92, True), (1, "win")]):
        _result(tmp_path / f"game_{i}.json", *args)
    (tmp_path / "game_9.json").write_text("{", encoding="utf-8")
    assert tally(tmp_path.glob("game_*.json")) == {"ended": 1, "played_out": 4, "wrong": 2}
    row = {"ended": 200, "played_out": 50, "wrong": 2}
    assert too_sure([row] * 40, 0.9) is None                            # 2 in 50, where 0.9 claims 2.5 at most
    assert too_sure([row] * 24 + [{**row, "wrong": 4}] * 16, 0.9)       # 64 in the last 800, where it claims 40 at most
    claim = 800 * 0.05
    assert math.isclose(claim + 3 * math.sqrt(claim), 58.97, abs_tol=0.01)
