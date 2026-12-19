"""The step-token count (training/metrics/step_tokens_20261219/step_tokens.py):
a real teaching of the suite's games runs on the CPU with the packed trunk,
and the tool, given only the teaching's folder, rebuilds every logged step's
group and counts each of its time steps' tokens equal to the first
dimension of the packed trunk's input at that time step, with a stand-in
network of another width than the one taught. No stored corpus is needed:
the games are the suite's (tests/helpers/pg_games.py)."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO / "training" / "metrics" / "step_tokens_20261219"
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(FOLDER))

import step_tokens  # noqa: E402 -- from FOLDER, by the name the program has there

from wesnoth_ai import game_core as gc  # noqa: E402

needs_core = pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
CPU = torch.device("cpu")
# The taught network's width: not the stand-in's (step_tokens.TINY_WIDTH), so the count is shown not to read it.
TAUGHT_WIDTH = {"d_model": 48, "num_layers": 1, "num_heads": 4, "d_ff": 96}


def _one_round(tmp_path):
    """A simple-loop run of one round holding the suite's three games, its
    grad.json naming the suite's network as the round's player."""
    import shutil

    from helpers.pg_games import played_games
    from tools.pg_positions import RECORD_SUFFIX, result_path
    games = played_games()
    d = tmp_path / "run" / "round_0001"
    (d / "games_self").mkdir(parents=True)
    (d / "grad.json").write_text(json.dumps({"checkpoint_sha256": games.sha256}), encoding="utf-8")
    for stem in games.names.values():
        shutil.copy(games.records[stem], d / "games_self" / f"{stem}{RECORD_SUFFIX}")
        shutil.copy(result_path(games.records[stem]), result_path(d / "games_self" / f"{stem}{RECORD_SUFFIX}"))
    return games, tmp_path / "run"


@needs_core
def test_each_time_steps_count_is_the_packed_trunks_input(tmp_path, monkeypatch, caplog):
    import wesnoth_ai.model as model_module
    from tools.eval_provenance import file_sha256
    from tools.fresh_network import fresh_checkpoint
    from tools.pg_teach import TeachConfig, Teaching, games_digest, round_games
    games, run = _one_round(tmp_path)
    start = tmp_path / "fresh.pt"
    # The larger network's structure (its checkpoint's own: unit rows 3, the weapon pointer, the distance term).
    torch.save(fresh_checkpoint(games.checkpoint, TAUGHT_WIDTH, 9, unit_row_version=3, weapon_target=8,
                                attention_distance=True), start)
    records, players = round_games(run, 1, 1)
    config = TeachConfig(start_sha256=file_sha256(start), games=len(records), games_digest=games_digest(players),
                         seed=5, lr=1e-3, warmup=0, chunk_games=1, streams=2, group_decisions=26, packed=True,
                         probe_games=1, probe_every=0)
    staged = []
    real = model_module.packed_trunk

    def noted(encoder, x, index, *args, **kwargs):
        staged.append(int(x.shape[0]))
        return real(encoder, x, index, *args, **kwargs)

    monkeypatch.setattr(model_module, "packed_trunk", noted)
    out = tmp_path / "teaching"
    with caplog.at_level(logging.INFO, logger="pg_teach"):
        assert Teaching(out, start, records, players, config, CPU).run() == 0
    monkeypatch.setattr(model_module, "packed_trunk", real)
    # teach.log as the runner keeps it: its start line and the tool's own lines.
    (out / "teach.log").write_text(
        f"==== 2026-12-19 03:00:00 python -u scripts/teach_local.py -- --start {start} --run {run} --rounds 1 1 "
        f"--out {out}\n" + "".join(r.getMessage() + "\n" for r in caplog.records if r.name == "pg_teach"),
        encoding="utf-8")

    logged = step_tokens.read_jsonl(out / "log.jsonl")
    assert len(logged) >= 3 and {r["game_sides"] for r in logged} == {1, 2}      # groups of one and of two sides
    assert sum(r["time_steps"] for r in logged) == len(staged)                  # one trunk call a time step
    command = step_tokens.teaching_command(out)
    assert command == {"start": start, "run": run, "rounds": (1, 1)}
    seen = step_tokens.chunk_lines(out)
    assert sorted(seen) == [0, 1]
    sample = step_tokens.teaching_sample(json.loads((out / "config.json").read_text(encoding="utf-8")),
                                         command["run"], *command["rounds"])
    network = step_tokens.stand_in_network(command["start"])
    assert network[1].d_model != TAUGHT_WIDTH["d_model"]
    counted = tmp_path / "steps.jsonl"
    found = step_tokens.count_steps(sample, network, logged, counted, workers=0, chunks_seen=seen,
                                    say=lambda _: None)
    assert found["steps"] == len(logged) and not found["row_mismatches"] and not found["chunk_mismatches"]
    rows = step_tokens.read_jsonl(counted)
    at = 0
    for row, log_row in zip(rows, logged):
        assert row["step"] == log_row["step"] and row["agrees"]
        assert row["tokens"] == staged[at:at + log_row["time_steps"]], row["step"]
        assert row["tokens_sum"] == sum(row["tokens"]) and row["tokens_max"] == max(row["tokens"])
        assert row["tokens_sq_sum"] == sum(t * t for t in row["tokens"])
        # Each row adds its memory slots, its global and its end_turn tokens to the encoder's staged ones.
        assert row["tokens"] == [s + n * (config.slots + 2) for s, n in zip(row["staged"], row["rows"])]
        assert all(n * longest >= t for n, longest, t in zip(row["rows"], row["longest"], row["tokens"]))
        at += log_row["time_steps"]
    assert at == len(staged)
    # A start that finds its steps written counts nothing again.
    again = step_tokens.count_steps(sample, network, logged, counted, workers=0, say=lambda _: None)
    assert again["steps"] == 0 and len(step_tokens.read_jsonl(counted)) == len(logged)


def test_a_stop_holds_the_count_until_the_leg_opens_again(tmp_path, monkeypatch):
    """The tool waits while a STOP file stands or no LEG_OPEN, and goes on
    once the STOP file is gone and LEG_OPEN stands."""
    watch = tmp_path / "teaching"
    watch.mkdir()
    (watch / "LEG_OPEN").write_text("", encoding="utf-8")
    assert not step_tokens.leg_closed(watch) and not step_tokens.leg_closed(None)
    (watch / "STOP").write_text("", encoding="utf-8")
    assert step_tokens.leg_closed(watch)
    naps = []

    def nap(seconds):
        naps.append(seconds)
        if len(naps) == 2:
            (watch / "STOP").unlink()
            (watch / "LEG_OPEN").unlink()
        if len(naps) == 3:
            (watch / "LEG_OPEN").write_text("", encoding="utf-8")

    monkeypatch.setattr(step_tokens.time, "sleep", nap)
    said = []
    step_tokens.wait_for_leg(watch, said.append)
    assert len(naps) == 3 and len(said) == 2 and not step_tokens.leg_closed(watch)


def test_ranges():
    assert step_tokens.ranges("1-3,7") == {1, 2, 3, 7} and step_tokens.ranges(None) is None
