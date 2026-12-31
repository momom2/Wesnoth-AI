"""Persistent evaluation workers (tools/eval_workers.py, plan 1.5):
one elo_eval_game --worker process plays many games; the batch loop
drives them through the Popen-like handle."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))

SCRIPT = Path(__file__).parent.parent / "tools" / "elo_eval_game.py"


def _argv(out: Path, seed: int, turns: int = 2):
    return [str(SCRIPT), "A", "dummy", "B", "dummy", "1", str(seed), str(out),
            "--mcts-sims", "0", "--max-turns", str(turns), "--device", "cpu"]


def test_one_worker_plays_two_games(tmp_path):
    from tools.eval_workers import WorkerPool
    pool = WorkerPool([sys.executable, "-u", str(SCRIPT), "--worker"], 1, tmp_path)
    try:
        h1, errf = pool.submit(_argv(tmp_path, 7), game_tag="1_7")
        assert h1.wait(timeout=180) == 0
        h2, _ = pool.submit(_argv(tmp_path, 9), game_tag="2_9")
        assert h2.wait(timeout=180) == 0
        assert h1.pid == h2.pid, "the second game must reuse the worker"
        assert len(pool.workers) == 1 and pool.workers[0].games == 2
        for seed in (7, 9):
            r = json.loads((tmp_path / f"game_A_B_s1_{seed}.json").read_text(encoding="utf-8"))
            assert r["procedure_a"] == "raw" and r["max_turns"] == 2
        # the loop's stderr helpers see a shim whose name never exists
        assert not Path(errf.name).exists()
    finally:
        pool.shutdown()


def test_killed_worker_is_replaced(tmp_path):
    from tools.eval_workers import WorkerPool
    pool = WorkerPool([sys.executable, "-u", str(SCRIPT), "--worker"], 1, tmp_path)
    try:
        h1, _ = pool.submit(_argv(tmp_path, 11), game_tag="1_11")
        h1.kill()
        assert h1.poll() is not None and h1.returncode != 0
        h2, _ = pool.submit(_argv(tmp_path, 13), game_tag="2_13")
        assert h2.wait(timeout=180) == 0
        assert h2.pid != h1.pid
    finally:
        pool.shutdown()


def test_batch_driver_persistent_workers_end_to_end(tmp_path):
    from tools.run_elo_batch import EXIT_GUARD_SPENT, main
    out = tmp_path / "games"
    rc = main(["x", "--label-a", "A", "--spec-a", "dummy", "--label-b", "B",
               "--spec-b", "dummy", "--outdir", str(out), "--games", "2",
               "--mcts-sims", "0", "--max-turns", "2", "--device", "cpu",
               "--jobs", "1", "--persistent-workers", "--max-extra-games", "0",
               "--time-budget-min", "5", "--min-free-mb", "0"])
    # Both games play out; 2 turns decide nothing, and with no
    # replacement allowed the match ends short of its 2 decisive results.
    assert rc == EXIT_GUARD_SPENT
    files = sorted(out.glob("game_*.json"))
    assert len(files) == 2
    assert not list(out.glob(".stderr_*"))       # per-game shims never materialize
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        # The effective hex basis rides every result (dummy: full board).
        assert (r["basis_a"], r["basis_b"]) == ("full", "full")


def test_worker_cache_is_per_side(tmp_path):
    """Same spec on both sides of a match: each side keeps its own
    policy object (own decision counter, pending queue and forward
    counter -- a shared object left side A's counter at 0), while a
    later game with the same label reuses the cached object."""
    import torch
    from tools import elo_eval_game as g
    from wesnoth_ai.transformer_policy import TransformerPolicy
    spec = str(tmp_path / "tiny.pt")
    TransformerPolicy(device=torch.device("cpu"), d_model=32, num_layers=1,
                      num_heads=2, d_ff=64).save_checkpoint(spec)
    g._POLICY_CACHE.clear()
    g._WORKER_MODE = True
    try:
        cpu = torch.device("cpu")
        pa, ca = g._build_player(spec, "A", 0, cpu, raw_temperature=0.0, raw_seed=1)
        pb, cb = g._build_player(spec, "B", 0, cpu, raw_temperature=0.0, raw_seed=1)
        assert pa._base is not pb._base
        assert ca is not cb and pa._base._inference_model is ca and pb._base._inference_model is cb
        pa2, ca2 = g._build_player(spec, "A", 0, cpu, raw_temperature=0.0, raw_seed=1)
        assert pa2._base is pa._base and ca2 is not ca            # cached object, fresh counter
        assert ca2._inner is ca._inner                            # the counter never nests
    finally:
        g._WORKER_MODE = False
        g._POLICY_CACHE.clear()


def test_a_searched_player_takes_its_sides_seed(tmp_path):
    """A searched player is built with the side's per-game seed, so its
    search repeats from the game's slot like the raw player's sampler;
    it used to draw fresh entropy every game."""
    import torch
    from tools import elo_eval_game as g
    from wesnoth_ai.transformer_policy import TransformerPolicy
    spec = str(tmp_path / "tiny.pt")
    TransformerPolicy(device=torch.device("cpu"), d_model=32, num_layers=1,
                      num_heads=2, d_ff=64).save_checkpoint(spec)
    g._POLICY_CACHE.clear()

    def first_draws(seed):
        player, _ = g._build_player(spec, "A", 1, torch.device("cpu"), raw_seed=seed)
        assert player._rng_seeded
        return player._rng.integers(2 ** 62, size=3).tolist()
    try:
        assert first_draws(10) == first_draws(10)
        assert first_draws(10) != first_draws(11)
    finally:
        g._POLICY_CACHE.clear()


def test_random_reference_is_never_cached_and_refusals_keep_their_reason(capsys):
    """`random` draws a fresh net per game in worker mode too, and a
    refusal's reason reaches the worker's stderr."""
    import io
    import torch
    from tools import elo_eval_game as g
    g._POLICY_CACHE.clear()
    g._WORKER_MODE = True
    try:
        cpu = torch.device("cpu")
        a, _ = g._build_player("random", "A", 0, cpu, raw_temperature=0.0, raw_seed=1)
        b, _ = g._build_player("random", "A", 0, cpu, raw_temperature=0.0, raw_seed=1)
        assert a._base is not b._base and not g._POLICY_CACHE
    finally:
        g._WORKER_MODE = False
        g._POLICY_CACHE.clear()
    argv = ["x", "A", "dummy", "B", "dummy", "1", "3", "unused_dir",
            "--mcts-sims", "4", "--raw-temperature-a", "0"]        # refused: sims > 0
    old = sys.stdin
    sys.stdin = io.StringIO(json.dumps({"job": 7, "argv": argv}) + "\n")
    try:
        assert g.worker_loop() == 0
    finally:
        sys.stdin = old
    captured = capsys.readouterr()
    assert "__DONE__ 7 1" in captured.out
    assert "raw-temperature" in captured.err.lower() or "sims" in captured.err.lower()


def test_timeout_artifact_passes_the_resume_guards(tmp_path):
    """A game killed by the per-game timeout leaves an artifact that
    the next chunk's pre-scan accepts (it once lacked mcts_batch and
    the precision fields, so every resume of a cuda outdir aborted)."""
    from tools.run_elo_batch import EXIT_GUARD_SPENT, main
    out = tmp_path / "games"
    common = ["x", "--label-a", "A", "--spec-a", "dummy", "--label-b", "B",
              "--spec-b", "dummy", "--outdir", str(out), "--games", "1",
              "--mcts-sims", "0", "--max-turns", "2", "--device", "cpu",
              "--jobs", "1", "--max-extra-games", "0", "--time-budget-min", "5",
              "--min-free-mb", "0", "--mcts-batch-size", "4"]
    main(common + ["--per-game-timeout-min", "0.0001"])
    files = sorted(out.glob("game_*.json"))
    assert len(files) == 1
    art = json.loads(files[0].read_text(encoding="utf-8"))
    assert art["mcts_batch"] == 4 and art["infer_bf16"] is False and art["infer_compile"] is False
    assert (art["basis_a"], art["basis_b"]) == ("full", "full")
    # The resume must not raise SystemExit; the killed game was the one
    # slot, a no-result with no replacement allowed.
    rc = main(common)
    assert rc == EXIT_GUARD_SPENT


def test_a_timed_out_game_stops_its_worker_mates_who_play_again(tmp_path):
    """Two games in one worker: killing one (the per-game timeout) kills
    the process, and the other is reported as collateral, not as a
    failure, for the loop to play again."""
    from tools.eval_workers import COLLATERAL_RC, WorkerPool
    pool = WorkerPool([sys.executable, "-u", str(SCRIPT), "--worker"], 1, tmp_path, slots=2)
    try:
        h1, _ = pool.submit(_argv(tmp_path, 21, turns=200), game_tag="1_21")
        h2, _ = pool.submit(_argv(tmp_path, 23, turns=200), game_tag="2_23")
        assert h1.pid == h2.pid and pool.workers[0].in_flight == 2
        h1.kill()
        assert h2.wait(timeout=60) == COLLATERAL_RC and h2.collateral
        assert h1.returncode != 0 and not h1.collateral
        h3, _ = pool.submit(_argv(tmp_path, 25), game_tag="3_25")
        assert h3.wait(timeout=180) == 0 and h3.pid != h1.pid
    finally:
        pool.shutdown()


def _tiny_memory_checkpoint(path: Path) -> str:
    """A random tiny net with the parity observation and an 8-slot memory,
    its vocab holding the Ladder unit types."""
    import torch
    from sim_test_helpers import fresh_scenario_sim
    from wesnoth_ai.transformer_policy import TransformerPolicy
    torch.manual_seed(2)
    pol = TransformerPolicy(device=torch.device("cpu"), d_model=32, num_layers=1, num_heads=2,
                            d_ff=64, relevant_set_hexes=True, fog_hides_enemy_villages=True,
                            terrain_multi_hot=True, observation_parity=True, memory_slots=8,
                            relevant_set_version=2)
    for seed in range(3):
        pol._inference_encoder.register_names(fresh_scenario_sim(seed=seed).gs)
    pol.save_checkpoint(path)
    return str(path)


@pytest.mark.slow
def test_a_worker_plays_its_games_at_once_as_it_plays_them_alone(tmp_path):
    """Two games of a memory model through the shared server, played at
    once by one worker (two threads, two connections), one after the
    other by one worker, and at once by two workers on two server
    processes: each game's commands, seeds included, and result are the
    same. The server answers each leaf alone (max batch 1), so a leaf's
    outputs do not depend on what it is batched with."""
    from tools.game_record import read_records
    from tools.run_elo_batch import main
    spec = _tiny_memory_checkpoint(tmp_path / "tiny.pt")

    def play(out: Path, jobs: int, per_worker: int, servers: int = 1):
        main(["x", "--label-a", "A", "--spec-a", spec, "--label-b", "B", "--spec-b", spec,
              "--outdir", str(out), "--games", "2", "--mcts-sims", "0",
              "--raw-temperature-a", "0", "--raw-temperature-b", "0",
              "--raw-end-turn-offset-a", "-6", "--raw-end-turn-offset-b", "-6",
              "--memory-a", "8", "--memory-b", "8", "--max-turns", "3", "--device", "cpu",
              "--jobs", str(jobs), "--worker-games", str(per_worker), "--persistent-workers",
              "--shared-inference", "--inference-max-batch", "1", "--max-extra-games", "0",
              "--inference-servers", str(servers), "--time-budget-min", "5", "--min-free-mb", "0"])
        games = {}
        for f in sorted(out.glob("game_*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            rec = next(read_records(f.with_name(f.stem + ".game.jsonl.gz")))
            games[f.name] = (r["outcome_a"], r["turns"], r["forwards_a"], r["forwards_b"],
                             rec["commands"], rec["final_digest"])
        stats = sorted(out.glob(".inference_server_*.json"))
        assert len(stats) == servers
        server = json.loads(stats[0].read_text(encoding="utf-8"))
        workers = sorted(out.glob(".worker_stages_*.json"))
        return games, server, workers

    together, server_t, workers_t = play(tmp_path / "together", jobs=2, per_worker=2)
    alone, server_a, workers_a = play(tmp_path / "alone", jobs=1, per_worker=1)
    assert len(together) == 2 and together == alone
    two_servers, _, workers_s = play(tmp_path / "two_servers", jobs=2, per_worker=1, servers=2)
    assert two_servers == alone and len(workers_s) == 2
    assert all(len(g[4]) > 10 for g in together.values()), "the games played some commands"
    # One worker process in each run; together it held two connections.
    assert len(workers_t) == len(workers_a) == 1
    assert server_t["connections"] == 2 and server_a["connections"] == 1
    assert server_t["batches"] == server_t["requests"] == server_a["requests"]
    stages = json.loads(workers_t[0].read_text(encoding="utf-8"))
    assert stages["decisions"] == sum(g[2] + g[3] for g in together.values())


@pytest.mark.slow
def test_a_play_started_before_its_networks_are_written_plays_the_same_games(tmp_path):
    """Two sets at the same time, as the loop's next play starts while the pass still runs: the servers and the workers
    are up before there is a network, and the games are those of a play started afterwards."""
    from scripts.simple_loop_play import AT_ONCE, PLAY_ENDS, REPO
    from tools.early import EARLY
    from tools.game_record import read_records
    written, spec = _tiny_memory_checkpoint(tmp_path / "written.pt"), tmp_path / "later" / "pi.pt"
    spec.parent.mkdir()

    def argv(out: Path, seed: int) -> list:
        return ["--label-a", "A", "--spec-a", str(spec), "--label-b", "B", "--spec-b", str(spec), "--spec-like", written,
                "--outdir", str(out), "--games", "1", "--mcts-sims", "0", "--raw-temperature-a", "0", "--raw-temperature-b", "0",
                "--raw-end-turn-offset-a", "-6", "--raw-end-turn-offset-b", "-6", "--memory-a", "8", "--memory-b", "8",
                "--max-turns", "3", "--device", "cpu", "--jobs", "1", "--worker-games", "1", "--persistent-workers",
                "--shared-inference", "--inference-max-batch", "1", "--max-extra-games", "0", "--time-budget-min", "5",
                "--min-free-mb", "0", "--seed-base", str(seed)]

    def games(name: str, early: bool) -> list:
        sets = [tmp_path / f"{name}_{i}" for i in (0, 1)]
        cmd = [sys.executable, AT_ONCE, *argv(sets[0], 5), "--and", *argv(sets[1], 6)]
        with open(tmp_path / f"{name}.log", "w", encoding="utf-8") as log:
            p = subprocess.Popen(cmd, cwd=REPO, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, **({EARLY: "1"} if early else {})})
            if early:
                until = time.monotonic() + 120
                while not all((d / ".inference_server_0.log").exists() and (d / ".worker_1.log").exists() for d in sets):
                    assert p.poll() is None and time.monotonic() < until, (tmp_path / f"{name}.log").read_text(encoding="utf-8")
                    time.sleep(0.1)
                shutil.copyfile(written, spec)
                p.stdin.write(b"\n")
                p.stdin.flush()
            assert p.wait(timeout=300) in PLAY_ENDS, (tmp_path / f"{name}.log").read_text(encoding="utf-8")
        records = [next(read_records(f)) for d in sets for f in d.glob("*.game.jsonl.gz")]
        return [(rec["commands"], rec["final_digest"]) for rec in records]

    early = games("early", True)
    assert len(early) == 2 and all(len(commands) > 10 for commands, _ in early)
    assert games("after", False) == early


# The speed switches each arm of scripts/generation_speed_box.sh plays.
SPEED_SWITCHES = {
    "off": ["--no-rust-stage", "--no-server-memory", "--view-refresh", "full"],
    "rust": ["--rust-stage", "--no-server-memory", "--view-refresh", "full"],
    "memory": ["--no-rust-stage", "--server-memory", "--view-refresh", "full"],
    "view": ["--no-rust-stage", "--no-server-memory", "--view-refresh", "incremental"],
    "all": ["--rust-stage", "--server-memory", "--view-refresh", "incremental"],
    # The generation bench's round-5 levers that run on the CPU: the priors
    # alone, and the server's profile (its plumbing; the CPU has no kernels).
    "priors": ["--rust-stage", "--server-memory", "--view-refresh", "incremental", "--priors-only"],
    "profiled": ["--rust-stage", "--server-memory", "--view-refresh", "incremental",
                 "--inference-profile-batches", "2", "--inference-profile-after", "1"],
    # The self-play loop's under --played-memories: the memories kept, which takes them off the server.
    "kept": ["--rust-stage", "--view-refresh", "incremental", "--inference-pipelined", "--log-decisions",
             "--log-memories"],
}


@pytest.mark.slow
def test_every_speed_switch_plays_the_same_games(tmp_path):
    """Two games of a memory model, two at once in one worker, under each
    combination of the speed switches the generation bench plays (the
    server's Rust stage, the memory kept on the server, the view's
    refresh, the priors alone, a profiled server): the same commands, seeds
    included, and the same results. The server answers each leaf alone."""
    from tools.game_record import read_records
    from tools.run_elo_batch import main
    spec = _tiny_memory_checkpoint(tmp_path / "tiny.pt")
    games = {}
    for name, switches in SPEED_SWITCHES.items():
        out = tmp_path / name
        main(["x", "--label-a", "A", "--spec-a", spec, "--label-b", "B", "--spec-b", spec,
              "--outdir", str(out), "--games", "2", "--mcts-sims", "0",
              "--raw-temperature-a", "0", "--raw-temperature-b", "0",
              "--raw-end-turn-offset-a", "-6", "--raw-end-turn-offset-b", "-6",
              "--memory-a", "8", "--memory-b", "8", "--max-turns", "3", "--device", "cpu",
              "--jobs", "2", "--worker-games", "2", "--persistent-workers", "--shared-inference",
              "--inference-max-batch", "1", "--max-extra-games", "0", "--time-budget-min", "5",
              "--min-free-mb", "0", *switches])
        played = {}
        for f in sorted(out.glob("game_*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            rec = next(read_records(f.with_name(f.stem + ".game.jsonl.gz")))
            played[f.name] = (r["outcome_a"], r["turns"], r["forwards_a"], r["forwards_b"],
                              rec["commands"], rec["final_digest"])
        server = json.loads(next(out.glob(".inference_server_*.json")).read_text(encoding="utf-8"))
        assert server["rust_stage"] == ("--rust-stage" in switches)
        assert server["server_memory"] == ("--server-memory" in switches)
        assert len(list(out.glob("*.memory.npy"))) == (4 if "--log-memories" in switches else 0)
        assert server["priors_only"] == ("--priors-only" in switches)
        if name == "profiled":
            assert server["profile"]["batches"] == 2 and "error" not in server["profile"], server["profile"]
        assert not list(out.glob("failed_*.json")), name
        games[name] = played
    assert len(games["all"]) == 2 and all(len(g[4]) > 10 for g in games["all"].values())
    for name, played in games.items():
        assert played == games["all"], name


def test_a_game_thread_reports_a_game_that_dies_of_a_base_exception(capsys, monkeypatch):
    """A Rust panic reaches Python as a BaseException; in a worker playing
    several games the thread still answers its job (failed), so the driver
    does not wait for it until the game's timeout."""
    import io
    from tools import elo_eval_game as g

    class PanicException(BaseException):
        pass

    def fake_main(argv):
        if argv == ["boom"]:
            raise PanicException("the core panicked")
        return 0
    monkeypatch.setattr(g, "main", fake_main)
    monkeypatch.setattr(g, "_WORKER_MODE", False)
    jobs = [{"job": 3, "argv": ["boom"]}, {"job": 4, "argv": ["fine"]}]
    monkeypatch.setattr(sys, "stdin", io.StringIO("".join(json.dumps(j) + "\n" for j in jobs)))
    assert g.worker_loop(games=2) == 0
    out = capsys.readouterr()
    assert "__DONE__ 3 1" in out.out and "__DONE__ 4 0" in out.out
    assert "the core panicked" in out.err


def test_workers_start_and_end_together(tmp_path):
    """The loop hands every game out while the workers still load, more orders than a pipe holds, and a worker's long
    end does not hold up the others'. The first game to end wakes the loop."""
    import time

    from tools.eval_workers import WorkerPool
    script = tmp_path / "slow_worker.py"
    script.write_text("import json, sys, time\n"
                      "time.sleep(2)\n"
                      "for line in sys.stdin:\n"
                      "    print('__DONE__', json.loads(line)['job'], 0, flush=True)\n"
                      "time.sleep(2)\n", encoding="utf-8")
    pool = WorkerPool([sys.executable, "-u", str(script)], 4, tmp_path, slots=8)
    try:
        pool.start(32)
        assert len(pool.workers) == 4
        begun = time.monotonic()
        handles = [pool.submit(["x" * 16_000])[0] for _ in range(32)]
        assert time.monotonic() - begun < 1.0
        pool.wait(timeout=60)
        assert any(h.poll() == 0 for h in handles)
        assert [h.wait(timeout=60) for h in handles] == [0] * 32
        assert sorted(w.games for w in pool.workers) == [8] * 4
    finally:
        begun = time.monotonic()
        pool.shutdown()
        assert time.monotonic() - begun < 6.0, "one after the other they take 8 s"
