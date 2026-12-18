"""The card check of the pass's forms without a card-to-card copy
(training/metrics/exact_copies_20261219/one_group_old_new.py), on the CPU:
its decision rule on made-up takes, its refusals before a start and after
the takes, and its worker on the suite's games."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import game_core as gc  # noqa: E402

needs_core = pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
REPO = Path(__file__).resolve().parent.parent
CHECK = REPO / "training" / "metrics" / "exact_copies_20261219" / "one_group_old_new.py"
TOKEN = "encoder.end_turn_token"


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location("one_group_old_new", CHECK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _against(differ=None):
    """A `compare` reading: {parameter: float32 spacings} that differ."""
    return {"parameters": [{"parameter": n, "largest_ulps": u} for n, u in (differ or {}).items()]}


def _takes(seconds, sums=None, across=None, within_old=None, within_new=None):
    """Five takes in the registered order, with their seconds, the sums of
    each (all the same unless given), and what differs between the ways,
    within the old way and within the new way."""
    ways = ["old", "new", "old", "old", "new"]
    rows = []
    for i, (way, s) in enumerate(zip(ways, seconds)):
        row = {"part": "paired", "take": i + 1, "way": way, "seconds": s, "loss_hex": "00",
               "sums_hex": list((sums or {}).get(i, ["01"] * 6))}
        if i >= 1:
            row["against_the_first_old"] = _against(within_old if way == "old" else across)
        if i >= 2:
            row["against_the_first_new"] = _against(within_new if way == "new" else across)
        rows.append(row)
    return rows


def test_the_rule_adopts_only_what_is_exact_and_faster(check):
    """ADOPT: the same bits and the new way faster by more than one way's
    takes differ. OPEN: exact and the speed not resolved, or slower, or
    only the token row past its bar. DO NOT ADOPT: a sum or a parameter
    the card repeats differs, or one it does not repeat differs more than
    it does by itself. The takes must run in the registered order."""
    fast = [9.0, 9.0, 10.0, 10.1, 9.1]
    d = check.decide(_takes(fast))
    assert (d["decision"], d["exact"], d["speed"]) == ("ADOPT", "yes", "faster")
    assert d["seconds"] == {"old": [10.0, 10.1], "new": [9.0, 9.1]} and d["time_saved"] == pytest.approx(0.0995, abs=1e-3)
    assert check.decide(_takes([9.0, 10.0, 10.0, 10.1, 10.05]))["decision"] == "OPEN"          # within 0.1 s
    slower = check.decide(_takes([9.0, 11.0, 10.0, 10.1, 11.1]))
    assert (slower["decision"], slower["speed"]) == ("OPEN", "slower")
    sums = check.decide(_takes(fast, sums={4: ["01"] * 5 + ["02"]}))
    assert (sums["decision"], sums["loss_and_sums_the_same"], sums["loss_and_sums_repeated_within_each_way"]) \
        == ("DO NOT ADOPT", False, False)
    assert check.decide(_takes(fast, across={"model.actor_head.weight": 1.0}))["decision"] == "DO NOT ADOPT"
    wider = check.decide(_takes(fast, within_old={"model.layer": 2.0}, across={"model.layer": 3.0}))
    assert (wider["decision"], wider["differ_wider_than_the_old_way"]) == ("DO NOT ADOPT", ["model.layer"])
    as_the_card = check.decide(_takes(fast, within_old={"model.layer": 2.0, TOKEN: 8.0},
                                      across={"model.layer": 2.0, TOKEN: 30.0}, within_new={TOKEN: 12.0}))
    assert (as_the_card["decision"], as_the_card["exact"]) == ("ADOPT", "yes")
    token = check.decide(_takes(fast, within_old={TOKEN: 8.0}, across={TOKEN: 40.0}))
    assert (token["decision"], token["exact"], token["token_row_wider_than_its_bar"]) == ("OPEN", "open", [TOKEN])
    with pytest.raises(ValueError):
        check.decide(_takes(fast)[:4])


class _Card:
    """GpuYield's reading, made up: the user's programs hold the card or not."""
    busy = None

    def __init__(self, threshold, memory_mb):
        pass

    def busy_now(self, own):
        return _Card.busy


@pytest.fixture
def stopped_run(tmp_path, check, monkeypatch):
    """A teaching's folder with a STOP file, nothing of the run alive, the
    card free, a GPU picked; and the arguments the check takes."""
    run = tmp_path / "teaching"
    run.mkdir()
    (run / "STOP").write_text("", encoding="utf-8")
    (run / "state.pt").write_bytes(b"x")
    monkeypatch.setattr(check, "tools_alive", lambda: [])
    monkeypatch.setattr(check, "GpuYield", _Card)
    monkeypatch.setattr(check, "display_resets_since", lambda t0: 0)
    monkeypatch.setattr(check, "display_driver_starts_since", lambda t0: 0)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    _Card.busy = None
    pinned = tmp_path / "worktrees"
    args = ["--run", str(run), "--games-run", str(tmp_path / "loop"), "--rounds", "1", "2",
            "--pinned-root", str(pinned)]
    return run, args


def _listing(folder: Path):
    return sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in folder.iterdir())


def test_the_check_does_not_start_unless_the_run_is_stopped_and_the_card_free(tmp_path, check, monkeypatch,
                                                                             stopped_run):
    """Refused (2), with no take run and nothing written in the run's
    folder: the run without a STOP file, or its tool alive; an out folder
    that is not empty, in the run's folder or under the pinned worktrees;
    this checkout under the pinned worktrees; no GPU picked; the card the
    user's."""
    run, args = stopped_run
    ran = []
    monkeypatch.setattr(check, "run_tool", lambda *a, **k: ran.append(a) or 0)
    out = tmp_path / "out"

    def refused(extra) -> bool:
        before = _listing(run)
        return check.main(args + extra) == 2 and not ran and _listing(run) == before
    (run / "STOP").unlink()
    assert refused(["--out", str(out)])
    (run / "STOP").write_text("", encoding="utf-8")
    monkeypatch.setattr(check, "tools_alive", lambda: ["python tools/pg_teach.py ..."])
    assert refused(["--out", str(out)])
    monkeypatch.setattr(check, "tools_alive", lambda: [])
    assert refused(["--out", str(run / "check")])
    assert refused(["--out", str(tmp_path / "worktrees" / "check")])
    assert refused(["--out", str(out), "--pinned-root", str(REPO.parent)])
    out.mkdir()
    (out / "left.txt").write_text("", encoding="utf-8")
    assert refused(["--out", str(out)])
    fresh = tmp_path / "fresh"
    monkeypatch.delenv("HIP_VISIBLE_DEVICES")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert refused(["--out", str(fresh)])
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    _Card.busy = "a game at 80% of a GPU engine"
    assert refused(["--out", str(fresh)]) and not fresh.exists()


def test_a_failed_or_cut_take_or_a_display_reset_is_a_failure_and_full_takes_are_decided(tmp_path, check,
                                                                                         monkeypatch, stopped_run):
    """After the takes: the worker's own refusal is 2; a failure, a cut
    (124) or a display reset is 5; the user's programs taking the card is
    2; five takes in order are decided (0, result.json), run serialized
    with the worker's own arguments; five out of order are not read."""
    from scripts.local_machine import ToolStopped
    run, args = stopped_run
    calls = []

    def runner(rc, rows=(), stop=None):
        def run_tool(out, name, cmd, log_name, timeout_min, python, **kw):
            calls.append((cmd, kw))
            if stop:
                raise ToolStopped(stop)
            with open(out / "takes.jsonl", "a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            return rc
        return run_tool
    takes = _takes([9.0, 9.0, 10.0, 10.1, 9.1])
    for n, (rc, rows, stop, reset, want) in enumerate([(2, (), None, 0, 2), (1, (), None, 0, 5), (124, (), None, 0, 5),
                                                       (0, takes, None, 1, 5), (0, (), "the user's", 0, 2),
                                                       (0, takes[::-1], None, 0, 2), (0, takes, None, 0, 0)]):
        monkeypatch.setattr(check, "run_tool", runner(rc, rows, stop))
        monkeypatch.setattr(check, "display_resets_since", lambda t0, reset=reset: reset)
        out = tmp_path / f"out{n}"
        assert check.main(args + ["--out", str(out)]) == want
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["decision"]["decision"] == "ADOPT" and len(result["takes"]) == 5
    cmd, kw = calls[-1]
    assert cmd[:3] == [check.TOOL, "--part", "paired"] and kw["serialize"] is True and kw["cwd"] == check.REPO
    assert "--device" in cmd and cmd[cmd.index("--device") + 1] == "cuda"
    assert not (run / "result.json").exists()


def test_the_worker_refuses_without_the_wait_at_each_launch(tmp_path, check, monkeypatch):
    """The worker reads AMD_SERIALIZE_KERNEL=3 before it loads torch, and
    on the card refuses a process that loaded torch first."""
    args = ["--part", "paired", "--run", str(tmp_path), "--games-run", str(tmp_path), "--rounds", "1", "1",
            "--out", str(tmp_path)]
    monkeypatch.delenv("AMD_SERIALIZE_KERNEL", raising=False)
    assert check.main(args) == 2
    monkeypatch.setenv("AMD_SERIALIZE_KERNEL", "1")
    assert check.main(args + ["--device", "cpu"]) == 2
    monkeypatch.setenv("AMD_SERIALIZE_KERNEL", "3")
    assert "torch" in sys.modules and check.main(args) == 2
    assert list(tmp_path.iterdir()) == []


@needs_core
def test_the_worker_takes_the_teachings_next_group_both_ways_and_reads_it_exact_on_the_cpu(tmp_path, check,
                                                                                         monkeypatch):
    """On the suite's games, from a teaching's state after one step: the
    worker takes the group the teaching takes next five times, the old
    forms in place at the old way's takes (each row names where its forms
    came from), and reads the loss, the sums and every gradient the same
    across the ways. The new forms are in place after it, and nothing is
    written in the run's folder."""
    from test_pg_teach import _fresh, _run_dir, _teaching
    from wesnoth_ai import own_loss
    live = own_loss._log_softmax_masked
    games, run = _run_dir(tmp_path, 1)
    teach = tmp_path / "teach"
    t = _teaching(teach, _fresh(tmp_path, games), run, 1, streams=2, packed=True)
    assert t.run(steps=1) == 0
    state = torch.load(teach / "state.pt", weights_only=True)
    before = _listing(teach)
    out = tmp_path / "check"
    out.mkdir()
    monkeypatch.setenv("AMD_SERIALIZE_KERNEL", "3")
    assert check.main(["--part", "paired", "--run", str(teach), "--games-run", str(run), "--rounds", "1", "1",
                       "--workers", "0", "--out", str(out), "--device", "cpu"]) == 0
    rows = [json.loads(line) for line in (out / "takes.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["way"] for r in rows] == ["old", "new", "old", "old", "new"]
    assert {r["group"] for r in rows} == {int(state["group"])} and {r["chunk"] for r in rows} == {int(state["chunk"])}
    origin = {r["way"]: set(r["forms"].values()) for r in rows}
    assert origin == {"old": {"helpers.copy_forms"},
                      "new": {"wesnoth_ai.own_loss", "wesnoth_ai.pg_loss", "tools.pg_game_pass"}}
    d = check.decide(rows)
    assert d["exact"] == "yes" and d["loss_and_sums_the_same"] and d["not_repeated_by_the_old_way"] == {}
    assert all(r["time_steps"] > 0 and r["decisions"] > 0 for r in rows)
    assert own_loss._log_softmax_masked is live
    assert _listing(teach) == before
    assert os.environ["AMD_SERIALIZE_KERNEL"] == "3"
