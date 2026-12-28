"""The EMA reading of the teaching (tools/pg_ema.py): averages of the weights
of record, kept beside the teaching and probed on its held-out games, that
change nothing it teaches. On the CPU: every step, line, state and
checkpoint of the teaching is the same to the bit with the averages on, and
when they are switched on at a start; the averages follow their schedule as
float64 does; the probe writes each average and then the weights of record,
and a network found off them, in its first parameter or its last, stops the
teaching with its state whole; a teaching gone on from its state keeps the
same averages, and starts them again, saying why, when ema.pt cannot go on;
a file of the averages that cannot be written sets them aside and the
teaching goes on; the averages' lines fall at their steps; each average is a
checkpoint the players load, and card-like its line is the reading of a
network built from that checkpoint. The averages' decays here are 0.5 and 0.75,
which bind within a few updates (at the run's, an eight-step teaching stays
in the plain mean, where both are the same)."""
from __future__ import annotations

import json
import logging
import re
import shutil
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from test_exact_no_copies import _bits  # noqa: E402
from test_pg_teach import CPU, _fresh, _log, _run_dir, _teaching, needs_core  # noqa: E402

DECAYS = (0.5, 0.75)
ROUNDS = 4                                      # 11 games taught, 18 or more game-sides: 9 groups or more of 2
PROBES = {"streams": 2, "probe_games": 1, "probe_every": 2}
EMA = {"ema_decays": DECAYS, "ema_probe_every": 4}
CLOCK = ("seconds", "apply_seconds", "swap_seconds", "time")
READING = ("game_sides", "decisions", "policy_ce", "teacher_kl", "value_ce", "value_se", "teacher_value_se")


def _taught(out: Path, start: Path, run: Path, ema: bool = True, **config):
    return _teaching(out, start, run, ROUNDS, **PROBES, **(EMA if ema else {}), **config)


def _load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _bare(rows, drop=CLOCK):
    return [{k: v for k, v in r.items() if k not in drop} for r in rows]


def _lines(out: Path, name: str):
    """A log's lines with their times left out, each as sorted JSON."""
    return [json.dumps(r, sort_keys=True) for r in _bare(_log(out, name))]


def _unlike(a, b, path: str = "") -> list:
    """Where two nested states differ: tensors by their bits, other
    entries by equality. [] when nowhere."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        same = isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and _bits(a, b)
        return [] if same else [path]
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return [f"{path}: its keys"]
        return [p for k in a for p in _unlike(a[k], b[k], f"{path}/{k}")]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}: its length"]
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in _unlike(x, y, f"{path}/{i}")]
    return [] if a == b else [path]


def _holds(t, tensors) -> bool:
    """Whether the teaching's network holds `tensors` to the bit."""
    return all(_bits(p.detach(), x.detach()) for (_, p), x in zip(t.named, tensors))


def _carries(ck: dict, names, tensors) -> bool:
    """Whether a checkpoint's states hold `tensors` under `names` to the bit."""
    states = {"model": ck["model_state"], "encoder": ck["encoder_state"]}
    return all(_bits(states[n.partition(".")[0]][n.partition(".")[2]], x) for n, x in zip(names, tensors))


def _inside(monkeypatch) -> list:
    """A list that holds the step while TeachingEMA.probe runs, and is empty
    otherwise."""
    from tools.pg_ema import TeachingEMA
    inside, probe = [], TeachingEMA.probe

    def wrapped(self, step, *args, **kwargs):
        inside.append(step)
        try:
            return probe(self, step, *args, **kwargs)
        finally:
            inside.pop()
    monkeypatch.setattr(TeachingEMA, "probe", wrapped)
    return inside


def _nudge(p: torch.Tensor) -> None:
    """One element of `p` moved by one float32 spacing, in place."""
    with torch.no_grad():
        flat = p.view(-1)
        flat[0] = torch.nextafter(flat[0], torch.tensor(float("inf")))


def _index(master, which: str) -> int:
    """The first parameter, or the last that holds an element."""
    return 0 if which == "first" else max(i for i, m in enumerate(master) if m.numel())


@needs_core
@pytest.mark.parametrize("card_like", [False, True], ids=["cpu", "card-like"])
def test_the_teaching_is_the_same_to_the_bit_with_the_averages_on(tmp_path, monkeypatch, card_like):
    """Eight steps from one start with the averages off and on: every
    step's gradient, every line of log.jsonl and probe.jsonl but its times,
    state.pt, pi.pt and config.json are the same to the bit. Card-like: the
    pass as it runs on the card, its forwards under the float16 autocast
    reading the float16 copy of the trunk's weights, recomputed, and its loss
    scaled, so the copy is made again after each write of the probe. The
    averages are probed at steps 0, 4 and 8, each beside the probe of its
    step, and their lines carry their times; at step 0, with no update yet,
    an average reads as the weights of record to the bit. The averages are
    built over the host's weights of record themselves, not a copy of them
    or the device's."""
    from tools.pg_game_pass import GamePass
    from tools.pg_teach import Teaching
    games, run = _run_dir(tmp_path, ROUNDS)
    start = _fresh(tmp_path, games)
    grads, teachings = {}, {}
    init, apply = GamePass.__init__, Teaching._apply

    def card(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.autocast, self.recompute = torch.float16, True
        self.model.recompute_layers_from = self.config.recompute_layers_from

    def kept(self, grad, decisions):
        grads.setdefault(self.out.name, []).append({n: g.clone() for n, g in grad.items()})
        return apply(self, grad, decisions)
    monkeypatch.setattr(Teaching, "_apply", kept)
    if card_like:
        monkeypatch.setattr(GamePass, "__init__", card)
    for name, ema in (("off", False), ("on", True)):
        t = teachings[name] = _taught(tmp_path / name, start, run, ema, fp16=card_like)
        assert t.run(steps=8) == 0
    off, on = tmp_path / "off", tmp_path / "on"
    assert len(grads["off"]) == len(grads["on"]) == 8
    for k, (a, b) in enumerate(zip(grads["off"], grads["on"])):
        assert a.keys() == b.keys() and [n for n in a if not _bits(a[n], b[n])] == [], f"step {k + 1}"
    for name in ("log.jsonl", "probe.jsonl"):
        assert _lines(on, name) == _lines(off, name), name
    for name in ("state.pt", "pi.pt"):
        assert _unlike(_load(off / name), _load(on / name)) == [], name
    assert (on / "config.json").read_text(encoding="utf-8") == (off / "config.json").read_text(encoding="utf-8")
    made = ("ema.pt", "probe_ema.jsonl", "pi_ema_0.5.pt", "pi_ema_0.75.pt", "ema")
    assert all((on / f).exists() for f in made) and not any((off / f).exists() for f in made)
    t = teachings["on"]
    assert all(p is m for d in DECAYS for p, m in zip(t.ema.averages[d].params, t.master))

    raw = {r["step"]: r for r in _log(on, "probe.jsonl")}
    rows = _log(on, "probe_ema.jsonl")
    assert sorted(raw) == [0, 2, 4, 6, 8]
    assert [(r["step"], r["decay"]) for r in rows] == [(s, d) for s in (0, 4, 8) for d in DECAYS]
    assert all(r["updates"] == r["step"] - r["start_step"] and (r["start_step"], r["start"]) == (0, "no ema.pt")
               for r in rows)
    assert all(r["raw_teacher_kl"] == raw[r["step"]]["teacher_kl"] for r in rows)
    assert all(isinstance(r["seconds"], float) and r["seconds"] >= 0 and isinstance(r["swap_seconds"], float)
               and r["swap_seconds"] >= 0 and re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", r["time"])
               for r in rows)
    for r in rows[:2]:
        assert [r[k] for k in READING] == [raw[0][k] for k in READING], r["decay"]
    assert all(r["teacher_kl"] != raw[8]["teacher_kl"] for r in rows[-2:])      # other weights by then


@needs_core
def test_averages_switched_on_at_a_start_read_beside_the_probe_taken_before_it(tmp_path, monkeypatch, caplog):
    """The run's switch-in: four steps without the averages, then a new
    process's worth of loading with them, and four more. Against eight
    steps without them, every step's gradient, every line of log.jsonl and
    probe.jsonl but its times, state.pt and pi.pt are the same to the bit,
    and probe.jsonl holds one line a probe step. The first reading of the
    held-out games in the new process is the averages' probe at step 4,
    whose raw line the first part wrote: it builds the pass, writes the
    games' replay line, once, and reads each average, at no update yet, as
    that line to the bit."""
    from tools.pg_ema import EMA_FILE, ROWS
    from tools.pg_teach import Teaching
    games, run = _run_dir(tmp_path, ROUNDS)
    start, off, switched = _fresh(tmp_path, games), tmp_path / "off", tmp_path / "switched"
    grads = {}
    apply = Teaching._apply

    def kept(self, grad, decisions):
        grads.setdefault(self.out.name, []).append({n: g.clone() for n, g in grad.items()})
        return apply(self, grad, decisions)
    monkeypatch.setattr(Teaching, "_apply", kept)
    assert _taught(off, start, run, ema=False).run(steps=8) == 0
    assert _taught(switched, start, run, ema=False).run(until_step=4) == 0
    assert not (switched / EMA_FILE).exists() and not (switched / ROWS).exists()
    caplog.set_level(logging.INFO, logger="pg_teach")
    caplog.clear()
    on = _taught(switched, start, run)
    assert on.ema.starts == {d: (4, "no ema.pt") for d in DECAYS}
    assert on.run(until_step=8) == 0
    replayed = [r for r in caplog.records if r.getMessage().startswith("the probe's games replayed")]
    assert len(replayed) == 1

    assert len(grads["off"]) == len(grads["switched"]) == 8
    for k, (a, b) in enumerate(zip(grads["off"], grads["switched"])):
        assert a.keys() == b.keys() and [n for n in a if not _bits(a[n], b[n])] == [], f"step {k + 1}"
    for name in ("log.jsonl", "probe.jsonl"):
        assert _lines(switched, name) == _lines(off, name), name
    for name in ("state.pt", "pi.pt"):
        assert _unlike(_load(off / name), _load(switched / name)) == [], name
    assert [r["step"] for r in _log(switched, "probe.jsonl")] == [0, 2, 4, 6, 8]
    raw = {r["step"]: r for r in _log(switched, "probe.jsonl")}
    rows = _log(switched, ROWS)
    assert [(r["step"], r["decay"], r["updates"], r["start_step"], r["start"]) for r in rows] == [
        (s, d, s - 4, 4, "no ema.pt") for s in (4, 8) for d in DECAYS]
    for r in rows[:2]:
        assert r["raw_teacher_kl"] == raw[4]["teacher_kl"], r["decay"]
        assert [r[k] for k in READING] == [raw[4][k] for k in READING], r["decay"]


@needs_core
def test_the_averages_follow_their_schedule_as_float64_does(tmp_path, monkeypatch):
    """Over eight steps each average is the float64 recurrence
    e_{t+1} = d_t e_t + (1 - d_t) theta_{t+1} from the start's weights, with
    d_t = min(decay, (1 + t) / (2 + t)), within one float32 spacing of the
    weights' largest magnitude an update. At decay 0.75 the first two
    updates give the plain mean of the first two and three weights. The
    lines' mean age and effective count of weights are those of the
    average's shares of each weight."""
    from tools.pg_ema import schedule_facts
    from tools.pg_teach import Teaching
    games, run = _run_dir(tmp_path, ROUNDS)
    start = _fresh(tmp_path, games)
    thetas, averages = [], []
    apply = Teaching._apply

    def kept(self, grad, decisions):
        applied = apply(self, grad, decisions)
        thetas.append([m.detach().double() for m in self.master])
        averages.append({d: [a.double() for a in self.ema.averages[d].average] for d in DECAYS})
        return applied
    monkeypatch.setattr(Teaching, "_apply", kept)
    t = _taught(tmp_path / "teach", start, run)
    history = [[m.detach().double() for m in t.master]]
    assert t.run(steps=8) == 0
    history += thetas
    assert len(history) == 9
    eps = torch.finfo(torch.float32).eps

    def bound(updates: int, k: int) -> float:
        scale = max(float(h[k].abs().max()) for h in history[:updates + 1] if h[k].numel())
        return (updates + 1) * eps * scale

    def off(got, ref, updates: int) -> list:
        return [t.names[k] for k, (g, r) in enumerate(zip(got, ref))
                if g.numel() and float((g - r).abs().max()) > bound(updates, k)]

    for decay in DECAYS:
        ref = list(history[0])
        for u, theta in enumerate(history[1:]):
            d = min(decay, (1 + u) / (2 + u))
            ref = [d * e + (1 - d) * x for e, x in zip(ref, theta)]
            assert off(averages[u][decay], ref, u + 1) == [], (decay, u + 1)
        assert any(not torch.equal(a, h) for a, h in zip(averages[-1][decay], history[-1]))
    for u in (1, 2):
        mean = [sum(h[k] for h in history[:u + 1]) / (u + 1) for k in range(len(t.names))]
        assert off(averages[u - 1][0.75], mean, u) == [], u

    rows = _log(tmp_path / "teach", "probe_ema.jsonl")
    assert [r["step"] for r in rows] == [0, 0, 4, 4, 8, 8]
    for r in rows:
        n, shares = r["updates"], [1.0]
        for u in range(n):
            d = min(r["decay"], (1 + u) / (2 + u))
            shares = [d * s for s in shares] + [1 - d]
        assert r["mean_age"] == pytest.approx(sum(s * (n - i) for i, s in enumerate(shares)), rel=1e-12, abs=1e-12)
        assert r["effective_iterates"] == pytest.approx(1 / sum(s * s for s in shares), rel=1e-12)
    assert schedule_facts(0.99, 50) == pytest.approx((25.0, 51.0), rel=1e-12)        # the plain mean of 51
    assert schedule_facts(0.99, 5000) == pytest.approx((99.0, 199.0), rel=1e-9)      # beta/(1-beta), (1+beta)/(1-beta)


@needs_core
def test_the_probe_writes_each_average_then_the_weights_of_record(tmp_path, monkeypatch):
    """At each probe the network holds each average in turn, then the
    weights of record, told each time (WesnothModel.weights_changed), and
    holds the weights of record to the bit after every probe. The averages
    are read through the raw probe's own pass, and torch's generator is as
    it was after each probe, though the reading draws from it there."""
    from tools.pg_ema import TeachingEMA
    from tools.pg_teach import TeachPass
    from wesnoth_ai.model import WesnothModel
    games, run = _run_dir(tmp_path, ROUNDS)
    start = _fresh(tmp_path, games)
    holder, inside, seen, after, bound = {}, [], [], [], []
    changed, probe, read = WesnothModel.weights_changed, TeachingEMA.probe, TeachPass.read

    def spy(self):
        changed(self)
        if inside:
            t = holder["t"]
            seen.append((inside[-1], tuple(_holds(t, t.ema.averages[d].average) for d in DECAYS),
                         _holds(t, t.master)))

    def drawing(self):
        if inside:
            torch.rand(1)
        return read(self)

    def wrapped(self, step, *args, **kwargs):
        inside.append(step)
        state = torch.get_rng_state()
        bound.append(args[2].__self__ is holder["t"]._probe_pass)     # `read`: the raw probe's pass's
        try:
            return probe(self, step, *args, **kwargs)
        finally:
            inside.pop()
            after.append((step, _holds(holder["t"], self.master), torch.equal(torch.get_rng_state(), state)))
    monkeypatch.setattr(WesnothModel, "weights_changed", spy)
    monkeypatch.setattr(TeachingEMA, "probe", wrapped)
    monkeypatch.setattr(TeachPass, "read", drawing)
    t = holder["t"] = _taught(tmp_path / "teach", start, run)
    assert t.run(steps=8) == 0
    assert seen[:3] == [(0, (True, True), True)] * 3            # no update yet: each average is the weights of record
    for step in (4, 8):
        assert [s for s in seen if s[0] == step] == [(step, (True, False), False), (step, (False, True), False),
                                                     (step, (False, False), True)]
    assert len(seen) == 9 and after == [(0, True, True), (4, True, True), (8, True, True)] and _holds(t, t.master)
    assert bound == [True] * 3


@needs_core
@pytest.mark.parametrize("which", ["first", "last"])
def test_a_restore_that_misses_by_one_spacing_stops_the_teaching_with_its_state_whole(tmp_path, monkeypatch,
                                                                                       which):
    """The weights of record written back at step 4's probe with one
    element of the first parameter, or of the last, one float32 spacing
    off: the teaching stops (exit 5), its STOP file naming that parameter,
    the probe's lines kept, and its state saved from the host: the weights
    of record of step 4, and the whole state as a teaching without the
    averages saves it at step 4; the averages' checkpoints are the host's
    averages."""
    import tools.pg_ema as pg_ema
    from tools.pg_teach import EXIT_FAILED, Teaching
    games, run = _run_dir(tmp_path, ROUNDS)
    start, on, off = _fresh(tmp_path, games), tmp_path / "on", tmp_path / "off"
    holder, captured = {}, []
    real, apply = pg_ema.copy_into, Teaching._apply

    def off_by_one(dst, host):
        real(dst, host)
        t = holder["t"]
        if t.step == 4 and host is t.master[_index(t.master, which)]:
            _nudge(dst)

    def kept(self, grad, decisions):
        applied = apply(self, grad, decisions)
        captured.append([m.detach().clone() for m in self.master])
        return applied
    with monkeypatch.context() as m:
        m.setattr(pg_ema, "copy_into", off_by_one)
        m.setattr(Teaching, "_apply", kept)
        t = holder["t"] = _taught(on, start, run)
        assert t.run(steps=8) == EXIT_FAILED and t.step == 4
    why = (on / "STOP").read_text(encoding="utf-8")
    assert f"after the EMA's probe at step 4 the card's {t.names[_index(t.master, which)]} was not restored" in why
    assert [(r["step"], r["decay"]) for r in _log(on, "probe_ema.jsonl")] == [(s, d) for s in (0, 4) for d in DECAYS]
    state = _load(on / "state.pt")
    assert state["step"] == 4 and len(captured) == 4
    assert _carries(state["checkpoint"], t.names, captured[3])
    for d in DECAYS:
        assert _carries(_load(on / f"pi_ema_{d}.pt"), t.names, t.ema.averages[d].average), d
    assert _taught(off, start, run, ema=False).run(steps=4) == 0
    for name in ("log.jsonl", "probe.jsonl"):
        assert _lines(on, name) == _lines(off, name), name
    assert _unlike(_load(off / "state.pt"), state) == []


@needs_core
@pytest.mark.parametrize("which", ["first", "last"])
def test_a_network_off_its_weights_of_record_before_the_probe_stops_the_teaching_unwritten(tmp_path, monkeypatch,
                                                                                            which):
    """The first parameter of the network, or its last, moved by one spacing
    after step 4's copy: the averages' probe at step 4 finds it before
    writing anything and stops the teaching (exit 5), its STOP file naming
    that parameter."""
    import tools.pg_ema as pg_ema
    from tools.pg_teach import EXIT_FAILED, Teaching
    games, run = _run_dir(tmp_path, ROUNDS)
    start, out = _fresh(tmp_path, games), tmp_path / "teach"
    holder, writes = {}, []
    real, apply = pg_ema.copy_into, Teaching._apply

    def moved(self, grad, decisions):
        applied = apply(self, grad, decisions)
        if self.step == 4:
            _nudge(self.named[_index(self.master, which)][1])
        return applied
    monkeypatch.setattr(pg_ema, "copy_into", lambda dst, host: writes.append(holder["t"].step) or real(dst, host))
    monkeypatch.setattr(Teaching, "_apply", moved)
    t = holder["t"] = _taught(out, start, run)
    assert t.run(steps=8) == EXIT_FAILED and t.step == 4
    why = (out / "STOP").read_text(encoding="utf-8")
    name = t.names[_index(t.master, which)]
    assert f"before the EMA's probe at step 4 the card's {name} differs from the weights of record" in why
    assert writes and set(writes) == {0}                       # step 0's probe wrote; step 4's wrote nothing
    assert [r["step"] for r in _log(out, "probe_ema.jsonl")] == [0, 0]


def test_the_check_compares_the_weights_as_stored():
    """The same NaN reads the same; -0.0 against 0.0 does not, nor does
    another type or shape: the check reads bits, not values."""
    from tools.pg_ema import _differ
    nan = torch.tensor([float("nan"), 1.0])
    assert _differ([("a", nan.clone())], [nan.clone()]) is None
    assert _differ([("a", torch.tensor([0.0])), ("b", torch.tensor([0.0]))],
                   [torch.tensor([0.0]), torch.tensor([-0.0])]) == "b"
    assert _differ([("a", torch.zeros(2))], [torch.zeros(2, dtype=torch.float64)]) == "a"
    assert _differ([("a", torch.zeros(2))], [torch.zeros(2, 1)]) == "a"


@needs_core
def test_a_reading_that_fails_leaves_the_weights_of_record_in_the_network(tmp_path, monkeypatch):
    """The averages' reading raises at step 4, an average in the network:
    the error is the one raised, and the network holds the weights of record
    after it."""
    from tools.pg_teach import TeachPass
    games, run = _run_dir(tmp_path, ROUNDS)
    start, out = _fresh(tmp_path, games), tmp_path / "teach"
    inside, holder, read = _inside(monkeypatch), {}, TeachPass.read

    def failing(self):
        if inside and holder["t"].step == 4:
            raise RuntimeError("a reading that fails")
        return read(self)
    monkeypatch.setattr(TeachPass, "read", failing)
    t = holder["t"] = _taught(out, start, run)
    with pytest.raises(RuntimeError, match="a reading that fails"):
        t.run(steps=8)
    assert t.step == 4 and _holds(t, t.master) and not _holds(t, t.ema.averages[0.5].average)
    assert [r["step"] for r in _log(out, "probe_ema.jsonl")] == [0, 0]


@needs_core
def test_a_teaching_gone_on_from_its_state_keeps_the_same_averages(tmp_path):
    """Eight steps in one go, and four, a new process's worth of loading,
    and four more: the same weights of record, and so the same ema.pt,
    averages' checkpoints and lines. A decay added starts alone, and one no
    longer asked for is dropped."""
    from tools.pg_ema import EMA_FILE
    games, run = _run_dir(tmp_path, ROUNDS)
    start, whole, cut = _fresh(tmp_path, games), tmp_path / "whole", tmp_path / "cut"
    assert _taught(whole, start, run).run(steps=8) == 0
    assert _taught(cut, start, run).run(steps=4) == 0
    shutil.copytree(cut, tmp_path / "at_4")
    again = _taught(cut, start, run)
    assert again.ema.starts == {d: (0, "no ema.pt") for d in DECAYS}
    assert [again.ema.averages[d].updates for d in DECAYS] == [4, 4]
    assert again.run(steps=4) == 0
    assert _unlike(_load(whole / "state.pt")["checkpoint"], _load(cut / "state.pt")["checkpoint"]) == []
    assert _unlike(_load(whole / EMA_FILE), _load(cut / EMA_FILE)) == []
    for d in DECAYS:
        assert _unlike(_load(whole / f"pi_ema_{d}.pt"), _load(cut / f"pi_ema_{d}.pt")) == [], d
    assert _lines(whole, "probe_ema.jsonl") == _lines(cut, "probe_ema.jsonl")

    def started(case, decays):
        d = tmp_path / case
        shutil.copytree(tmp_path / "at_4", d)
        return _teaching(d, start, run, ROUNDS, **PROBES, ema_decays=decays, ema_probe_every=4).ema
    ema = started("added", DECAYS + (0.25,))
    assert ema.starts == {0.5: (0, "no ema.pt"), 0.75: (0, "no ema.pt"), 0.25: (4, "a new decay")}
    assert [ema.averages[d].updates for d in (0.5, 0.75, 0.25)] == [4, 4, 0]
    ema = started("dropped", (0.75,))
    assert list(ema.averages) == [0.75] and ema.averages[0.75].updates == 4
    ema.save(4)
    assert [a["decay"] for a in _load(tmp_path / "dropped" / EMA_FILE)["averages"]] == [0.75]


@needs_core
def test_an_ema_pt_that_cannot_go_on_starts_the_averages_again_saying_why(tmp_path):
    """From a teaching stopped at step 4, a start whose ema.pt cannot go on
    starts every average again at the state's step from its weights of
    record, and says why: no ema.pt; one of another step; one whose
    fingerprint differs, or whose state's weights do (a state.pt put back
    from another line of steps at the same step, ema.pt as it was); one
    that does not read; one of another warm-up or of other parameters; and
    one whose averages do not fit the weights."""
    from tools.pg_ema import EMA_FILE
    games, run = _run_dir(tmp_path, ROUNDS)
    start, at_4 = _fresh(tmp_path, games), tmp_path / "at_4"
    assert _taught(at_4, start, run).run(steps=4) == 0

    def resaved(**change):
        def edit(d):
            torch.save({**_load(d / EMA_FILE), **change}, d / EMA_FILE)
        return edit

    def other_weights(d):
        state = _load(d / "state.pt")
        model = state["checkpoint"]["model_state"]
        key = next(k for owner, _, k in (n.partition(".") for n in state["names"])
                   if owner == "model" and model[k].numel())
        model[key] = model[key].clone()
        _nudge(model[key])
        torch.save(state, d / "state.pt")

    def torn(d):
        whole = (d / EMA_FILE).read_bytes()
        (d / EMA_FILE).write_bytes(whole[:len(whole) // 2])

    def wide(d):
        saved = _load(d / EMA_FILE)
        for a in saved["averages"]:
            a["average"] = [x.double() for x in a["average"]]
        torch.save(saved, d / EMA_FILE)
    cases = (("gone", lambda d: (d / EMA_FILE).unlink(), "no ema.pt"),
             ("moved", resaved(step=3), "ema.pt at step 3, the state at 4"),
             ("other", resaved(fingerprint="0" * 64), "fingerprint differs"),
             ("weights", other_weights, "fingerprint differs"),
             ("torn", torn, "ema.pt does not read ("),
             ("warm-up", resaved(warmup=10.0), "ema.pt's warm-up is 10.0"),
             ("names", resaved(names=["model.other"]), "ema.pt holds other parameters"),
             ("wide", wide, "ema.pt's average does not fit the weights"))
    for case, edit, said in cases:
        d = tmp_path / case
        shutil.copytree(at_4, d)
        edit(d)
        ema = _teaching(d, start, run, ROUNDS, **PROBES, **EMA).ema
        assert set(ema.starts) == set(DECAYS), case
        for step, why in ema.starts.values():
            assert step == 4 and (why.startswith(said) if case == "torn" else why == said), (case, why)
        assert all(ema.averages[d].updates == 0 and all(_bits(a, m.detach()) for a, m in
                                                        zip(ema.averages[d].average, ema.master)) for d in DECAYS)


@needs_core
def test_every_save_of_the_state_saves_the_averages_beside_it(tmp_path, monkeypatch):
    """Saved after every step (--save-minutes 0) and ended from outside in
    step 6: ema.pt is of step 5, as state.pt is, and the next start goes on
    from it."""
    from tools.pg_ema import EMA_FILE
    from tools.pg_teach import Teaching
    games, run = _run_dir(tmp_path, ROUNDS)
    start, out = _fresh(tmp_path, games), tmp_path / "teach"
    apply = Teaching._apply

    class Ended(Exception):
        pass

    def ended(self, grad, decisions):
        if self.step == 5:
            raise Ended
        return apply(self, grad, decisions)
    with monkeypatch.context() as m:
        m.setattr(Teaching, "_apply", ended)
        with pytest.raises(Ended):
            _taught(out, start, run).run(save_minutes=0)
    assert _load(out / "state.pt")["step"] == _load(out / EMA_FILE)["step"] == 5
    again = _taught(out, start, run)
    assert again.ema.starts == {d: (0, "no ema.pt") for d in DECAYS}
    assert [again.ema.averages[d].updates for d in DECAYS] == [5, 5]


@needs_core
def test_the_averages_lines_of_steps_taught_again_are_kept_apart_and_read_as_the_first(tmp_path):
    """A teaching ended from outside after its save at step 2 (state.pt and
    ema.pt) had probed its averages at steps 4 and 8. The next start keeps
    those lines apart (probe_ema.retaken.jsonl), marked with step 2, and
    goes on from ema.pt's averages; taught again, the steps write the same
    lines, their times aside."""
    from tools.pg_ema import EMA_FILE
    games, run = _run_dir(tmp_path, ROUNDS)
    start, out = _fresh(tmp_path, games), tmp_path / "teach"
    assert _taught(out, start, run).run(until_step=2) == 0
    for name in ("state.pt", EMA_FILE):
        shutil.copy(out / name, tmp_path / f"{name}.at_2")
    assert _taught(out, start, run).run(until_step=8) == 0
    first = _log(out, "probe_ema.jsonl")
    assert [r["step"] for r in first] == [0, 0, 4, 4, 8, 8]
    for name in ("state.pt", EMA_FILE):
        shutil.copy(tmp_path / f"{name}.at_2", out / name)
    again = _taught(out, start, run)
    assert again.step == 2 and _log(out, "probe_ema.jsonl") == first[:2]
    assert [again.ema.averages[d].updates for d in DECAYS] == [2, 2]
    kept = _log(out, "probe_ema.retaken.jsonl")
    assert _bare(kept, ("retaken",)) == first[2:] and {r["retaken"]["from_step"] for r in kept} == {2}
    assert again.run(until_step=8) == 0
    assert _bare(_log(out, "probe_ema.jsonl")) == _bare(first)


@needs_core
def test_a_stop_between_the_averages_probes_reads_the_weights_of_record_alone(tmp_path, monkeypatch):
    """A STOP file after step 5: the last probe reads the weights of record
    at step 5 and no average, since 5 is no multiple of 4; ema.pt and the
    averages' checkpoints are of step 5, and no copy is kept at step 5,
    where no average was read."""
    from tools.pg_teach import EXIT_STOP, Teaching
    games, run = _run_dir(tmp_path, ROUNDS)
    start, out = _fresh(tmp_path, games), tmp_path / "teach"
    apply = Teaching._apply

    def stopped(self, grad, decisions):
        applied = apply(self, grad, decisions)
        if self.step == 5:
            (self.out / "STOP").write_text("the user's\n", encoding="utf-8")
        return applied
    monkeypatch.setattr(Teaching, "_apply", stopped)
    assert _taught(out, start, run).run() == EXIT_STOP
    assert [r["step"] for r in _log(out, "probe.jsonl")] == [0, 2, 4, 5]
    assert [(r["step"], r["decay"]) for r in _log(out, "probe_ema.jsonl")] == [(s, d) for s in (0, 4) for d in DECAYS]
    assert _load(out / "ema.pt")["step"] == 5
    assert [_load(out / f"pi_ema_{d}.pt")["teaching"]["ema"]["updates"] for d in DECAYS] == [5, 5]
    assert not (out / "ema").exists()


@needs_core
def test_with_no_probe_the_averages_are_kept_and_exported_but_not_read(tmp_path):
    """A teaching with no held-out games: the averages are moved, saved and
    exported, and never probed, so no line of theirs and no copy kept."""
    games, run = _run_dir(tmp_path, ROUNDS)
    start, out = _fresh(tmp_path, games), tmp_path / "teach"
    t = _teaching(out, start, run, ROUNDS, streams=2, probe_games=0, probe_every=2, **EMA)
    assert t.ema.probe_every == 0
    assert t.run(steps=4) == 0
    assert not any((out / f).exists() for f in ("probe.jsonl", "probe_ema.jsonl", "ema"))
    assert _load(out / "ema.pt")["step"] == 4
    assert [_load(out / f"pi_ema_{d}.pt")["teaching"]["ema"]["updates"] for d in DECAYS] == [4, 4]


@needs_core
def test_a_line_of_the_averages_that_cannot_be_written_sets_them_aside_and_the_teaching_goes_on(
        tmp_path, monkeypatch, caplog):
    """probe_ema.jsonl refuses step 4's first line (a full disk, say): the
    averages are set aside with an error in the log, nothing of theirs is
    moved or written after, and the teaching goes on to step 8 as it goes
    without them, to the bit."""
    import tools.pg_ema as pg_ema
    games, run = _run_dir(tmp_path, ROUNDS)
    start, on, off = _fresh(tmp_path, games), tmp_path / "on", tmp_path / "off"
    real = pg_ema._append_row

    def full(path, row):
        if row["step"] == 4:
            raise OSError(28, "No space left on device")
        real(path, row)
    monkeypatch.setattr(pg_ema, "_append_row", full)
    t = _taught(on, start, run)
    assert t.run(steps=8) == 0
    assert _taught(off, start, run, ema=False).run(steps=8) == 0
    for name in ("log.jsonl", "probe.jsonl"):
        assert _lines(on, name) == _lines(off, name), name
    for name in ("state.pt", "pi.pt"):
        assert _unlike(_load(off / name), _load(on / name)) == [], name
    assert [(r["step"], r["decay"]) for r in _log(on, "probe_ema.jsonl")] == [(0, d) for d in DECAYS]
    assert t.ema.off.startswith("writing probe_ema.jsonl at step 4 failed (OSError")
    assert [t.ema.averages[d].updates for d in DECAYS] == [4, 4]
    assert not (on / "ema.pt").exists() and not list(on.glob("pi_ema_*")) and not (on / "ema").exists()
    assert sum("PG_EMA_SET_ASIDE" in r.getMessage() for r in caplog.records) == 1


@needs_core
def test_a_checkpoint_of_the_averages_that_cannot_be_written_sets_them_aside_and_the_tool_ends_as_it_would(
        tmp_path, monkeypatch, caplog):
    """pi_ema_0.75.pt held open by another program as the tool ends (Windows
    refuses the rename): the tool ends with its own status, pi.pt, ema.pt and
    the other average written, the half-written file removed, and an error
    in the log."""
    import tools.pg_ema as pg_ema
    games, run = _run_dir(tmp_path, ROUNDS)
    start, out = _fresh(tmp_path, games), tmp_path / "teach"
    real = pg_ema.atomic_save

    def held(obj, path):
        if path.name == "pi_ema_0.75.pt":
            torch.save(obj, pg_ema._tmp(path))
            raise PermissionError(13, "the file is held open by another program")
        real(obj, path)
    monkeypatch.setattr(pg_ema, "atomic_save", held)
    t = _taught(out, start, run)
    assert t.run(steps=4) == 0
    assert t.ema.off.startswith("writing pi_ema_0.75.pt at step 4 failed (PermissionError")
    assert (out / "pi.pt").is_file() and _load(out / "ema.pt")["step"] == 4
    assert (out / "pi_ema_0.5.pt").is_file() and (out / "ema" / "step_000004" / "pi_ema_0.5.pt").is_file()
    assert not any(p.name.startswith("pi_ema_0.75") for p in out.rglob("*"))
    assert sum("PG_EMA_SET_ASIDE" in r.getMessage() for r in caplog.records) == 1


@needs_core
def test_the_barrier_stops_the_teaching_before_the_averages_probe(tmp_path, monkeypatch):
    """The probes read 3.0, 2.9 and then 3.1 nats, the averages 2.0: the
    barrier stops the teaching at step 4 (exit 6) before the averages are
    read there, and only its own probe's reading decides it."""
    from tools.pg_teach import EXIT_BARRIER, TeachPass
    games, run = _run_dir(tmp_path, ROUNDS)
    start, out = _fresh(tmp_path, games), tmp_path / "teach"
    inside, reads = _inside(monkeypatch), iter([3.0, 2.9, 3.1])
    monkeypatch.setattr(TeachPass, "read", lambda self: {
        "game_sides": 1, "decisions": 1, "policy_ce": 2.0 if inside else next(reads), "teacher_kl": 0.0,
        "value_ce": 0.0, "value_se": 0.0, "teacher_value_se": 0.0})
    t = _taught(out, start, run)
    assert t.run() == EXIT_BARRIER and t.step == 4
    assert "above the first probe's 3.0000" in (out / "STOP").read_text(encoding="utf-8")
    assert [r["step"] for r in _log(out, "probe.jsonl")] == [0, 2, 4]
    assert [(r["step"], r["decay"], r["policy_ce"]) for r in _log(out, "probe_ema.jsonl")] == [
        (0, d, 2.0) for d in DECAYS]


@needs_core
def test_an_average_is_a_checkpoint_the_players_load(tmp_path):
    """pi_ema_<decay>.pt is pi.pt's form with the average's weights: the
    pass's loader and the players' (tools/eval_players.py `_load_policy`)
    build the network from it with the average to the bit, its `teaching`
    names the average, and a copy of the same bytes is kept under the step.
    Read on the held-out games, each reads as its decay's line. pi.pt names
    none."""
    from tools.eval_players import _load_policy, peek_checkpoint_arch
    from tools.pg_ema import schedule_facts
    from tools.pg_game_pass import GamePassConfig
    from tools.pg_pass import load_network
    from tools.pg_teach import TeachPass
    from wesnoth_ai.param_groups import named_model_parameters
    games, run = _run_dir(tmp_path, ROUNDS)
    start, out = _fresh(tmp_path, games), tmp_path / "teach"
    t = _taught(out, start, run)
    assert t.run(steps=4) == 0
    pi = _load(out / "pi.pt")
    assert "ema" not in pi["teaching"]
    rows = {r["decay"]: r for r in _log(out, "probe_ema.jsonl") if r["step"] == 4}
    c = t.config
    config = GamePassConfig(streams=c.streams, group_decisions=c.group_decisions, slots=c.slots, workers=0,
                            fp16=c.fp16, packed=c.packed, verify=True, recompute_layers_from=None)
    for d in DECAYS:
        path = out / f"pi_ema_{d}.pt"
        ck = _load(path)
        assert set(ck) == set(pi) and {k: v for k, v in ck["teaching"].items() if k != "ema"} == pi["teaching"]
        age, iterates = schedule_facts(d, 4)
        assert ck["teaching"]["ema"] == {"decay": d, "warmup": 2.0, "updates": 4, "start_step": 0,
                                         "mean_age": age, "effective_iterates": iterates}
        encoder, model = load_network(path, CPU)
        named = named_model_parameters(model, encoder)
        assert [n for n, _ in named] == t.names
        assert all(_bits(p.detach(), a) for (_, p), a in zip(named, t.ema.averages[d].average))
        assert not all(_bits(p.detach(), m.detach()) for (_, p), m in zip(named, t.master))
        policy = _load_policy(path, CPU, "ema", infer_bf16=False, infer_compile=False)
        played = {"model_state": policy._model.state_dict(), "encoder_state": policy._encoder.state_dict()}
        assert _carries(played, t.names, t.ema.averages[d].average), d
        arch = peek_checkpoint_arch(path)
        assert arch["unit_row_version"] == 3 and arch["attention_distance"] is True
        assert (out / "ema" / "step_000004" / path.name).read_bytes() == path.read_bytes()
        reading = TeachPass((encoder, model), {g: t.records[g] for g in t.probe_games},
                            {g: t.players[g] for g in t.probe_games}, CPU, config, "probe").read()
        assert [reading[k] for k in READING] == [rows[d][k] for k in READING], d


@needs_core
def test_an_average_is_written_once_its_decay_binds(tmp_path, caplog):
    """An average that has only just begun is the plain mean of a few
    steps, not what its name says: at 0.75 it is written from its second
    update on (the decay binds), at 0.998 not at the fourth, with a warning.
    What an earlier end left stays, older than pi.pt, which the legs' runner
    does not take for this end's (scripts/teach_legs_local.py, `network`)."""
    games, run = _run_dir(tmp_path, ROUNDS)
    start, out = _fresh(tmp_path, games), tmp_path / "teach"
    out.mkdir()
    earlier = out / "pi_ema_0.998.pt"
    earlier.write_bytes(b"an earlier end's")
    t = _teaching(out, start, run, ROUNDS, **PROBES, ema_decays=(0.75, 0.998), ema_probe_every=4)
    with caplog.at_level(logging.WARNING):
        assert t.run(until_step=4) == 0
    assert "the average at decay 0.998 is not written at step 4: it has 4 updates, from step 0 on" in caplog.text
    assert "the average at decay 0.75" not in caplog.text
    assert earlier.read_bytes() == b"an earlier end's"
    assert earlier.stat().st_mtime_ns < (out / "pi.pt").stat().st_mtime_ns
    assert [p.name for p in (out / "ema" / "step_000004").iterdir()] == ["pi_ema_0.75.pt"]
    assert _load(out / "pi_ema_0.75.pt")["teaching"]["ema"]["updates"] == 4
    assert {r["decay"] for r in _log(out, "probe_ema.jsonl") if r["step"] == 4} == {0.75, 0.998}


@needs_core
def test_a_start_with_nothing_left_to_teach_writes_the_same_files_again(tmp_path):
    """A match that a restart cut goes on only on the same checkpoint, by
    its SHA-256 (scripts/match_local.py), and the restart starts the tool
    first, which leaves pi.pt and the averages again at the step it had
    reached: the same bytes. The averages are written after pi.pt, by which
    the legs' runner takes them for the same end's
    (scripts/teach_legs_local.py, `network`)."""
    games, run = _run_dir(tmp_path, ROUNDS)
    start, out = _fresh(tmp_path, games), tmp_path / "teach"
    names = ["pi.pt", *(f"pi_ema_{d}.pt" for d in DECAYS)]
    left = []
    for _ in range(2):
        t = _taught(out, start, run)
        assert t.run(until_step=4) == 0 and t.step == 4
        times = [(out / n).stat().st_mtime_ns for n in names]
        assert min(times) == times[0]
        left.append((times[0], [(out / n).read_bytes() for n in names]))
    assert left[1][0] > left[0][0]                      # written again
    assert left[1][1] == left[0][1]


@needs_core
@pytest.mark.parametrize("stale", [False, True], ids=["copy-made-again", "copy-left-stale"])
def test_card_like_an_averages_line_is_the_reading_of_a_network_built_from_it(tmp_path, monkeypatch, stale):
    """Card-like (the pass under the float16 autocast, its trunk reading the
    float16 copy of its weights, recomputed, the loss scaled), after updates:
    the line each average gave through the probe's writes is, to the bit, the
    reading of a network built anew from that average's kept checkpoint,
    which never held other weights, on the same games in a pass of its own.
    At step 4, and at step 8 in a teaching gone on from its state. So the
    float16 copy the trunk read while an average was read was that
    average's, made again after each write. Left stale: with the copy kept
    as the raw probe left it while the averages are read (the writes not
    told, and the copy's own check answering that it holds), no average's
    line is its network's reading. So the averages are read through the copy,
    and a copy not made again would show here."""
    from tools.pg_game_pass import GamePass, GamePassConfig
    from tools.pg_pass import load_network
    from tools.pg_teach import TeachPass
    from wesnoth_ai.model import WesnothModel
    from wesnoth_ai.packed_trunk import PackedTrunkWeights
    games, run = _run_dir(tmp_path, ROUNDS)
    start, out = _fresh(tmp_path, games), tmp_path / "teach"
    init, changed, holds = GamePass.__init__, WesnothModel.weights_changed, PackedTrunkWeights.holds
    inside = _inside(monkeypatch)

    def card(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.autocast, self.recompute = torch.float16, True
        self.model.recompute_layers_from = self.config.recompute_layers_from

    def untold(self):
        if not inside:
            changed(self)

    def unchecked(self, encoder):
        return True if inside else holds(self, encoder)
    monkeypatch.setattr(GamePass, "__init__", card)
    if stale:
        monkeypatch.setattr(WesnothModel, "weights_changed", untold)
        monkeypatch.setattr(PackedTrunkWeights, "holds", unchecked)
    t = _taught(out, start, run, fp16=True)
    assert t.run(steps=4) == 0
    steps = (4,)
    if not stale:
        assert _taught(out, start, run, fp16=True).run(steps=4) == 0
        steps = (4, 8)
    raw = {r["step"]: r for r in _log(out, "probe.jsonl")}
    lines = _log(out, "probe_ema.jsonl")
    rows = {(r["step"], r["decay"]): r for r in lines}
    assert [(r["step"], r["decay"]) for r in lines] == [(s, d) for s in (0, *steps) for d in DECAYS]
    c = t.config
    assert c.fp16
    config = GamePassConfig(streams=c.streams, group_decisions=c.group_decisions, slots=c.slots, workers=0,
                            fp16=c.fp16, packed=c.packed, verify=True, recompute_layers_from=None)
    for step in steps:
        for d in DECAYS:
            encoder, model = load_network(out / "ema" / f"step_{step:06d}" / f"pi_ema_{d}.pt", CPU)
            reading = TeachPass((encoder, model), {g: t.records[g] for g in t.probe_games},
                                {g: t.players[g] for g in t.probe_games}, CPU, config, "probe").read()
            line, built = [rows[step, d][k] for k in READING], [reading[k] for k in READING]
            assert (line != built) if stale else (line == built), (step, d)
            assert built != [raw[step][k] for k in READING], (step, d)       # other weights than those of record


def test_the_teaching_refuses_the_averages_settings_before_it_writes_anything(tmp_path):
    from tools.pg_teach import TeachConfig, Teaching
    config = TeachConfig("", 0, "", 0, 1e-4, 0, probe_every=2)
    for decays, every, said in (((0.5,), 3, "not a multiple of --probe-every 2"), ((0.5, 0.5), 4, "twice"),
                                ((1.5,), 4, "in (0, 1)")):
        with pytest.raises(ValueError, match=re.escape(said)):
            Teaching(tmp_path / "out", tmp_path / "x.pt", {}, {}, config, CPU, ema_decays=decays,
                     ema_probe_every=every)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("flags, said", [
    (["--ema-decays", "0.99", "1"], "a decay is in (0, 1), got 1.0"),
    (["--ema-decays", "0.99", "0.99"], "names a decay twice"),
    (["--ema-decays", "0.99", "--ema-probe-every", "150"], "not a multiple of --probe-every 100"),
    (["--ema-probe-every", "-200"], "not negative"),
])
def test_settings_the_averages_cannot_run_with_are_refused(tmp_path, capsys, flags, said):
    from tools.pg_teach import main
    with pytest.raises(SystemExit) as refused:
        main(["--start", str(tmp_path / "x.pt"), "--run", str(tmp_path), "--rounds", "1", "1", "--out",
              str(tmp_path / "out"), "--lr", "1e-4", "--warmup", "0", "--seed", "1", "--probe-every", "100", *flags])
    assert refused.value.code == 2 and said in capsys.readouterr().err


def test_the_averages_are_off_unless_their_decays_are_given(tmp_path, monkeypatch):
    """The tool hands the teaching no averages unless --ema-decays names
    some, so a move of a run's code that carries them changes nothing the
    run runs, and no probe cadence is refused for them; named, they are
    probed every EMA_PROBE_EVERY steps unless told otherwise."""
    import tools.eval_provenance as provenance
    import tools.pg_teach as pt
    from tools.pg_ema import EMA_PROBE_EVERY
    seen = []

    class Taught:
        def __init__(self, *args, **kwargs):
            seen.append(kwargs)

        def run(self, **kwargs):
            return 0
    monkeypatch.setattr(pt, "Teaching", Taught)
    monkeypatch.setattr(pt, "round_games", lambda run, first, last: ({}, {}))
    monkeypatch.setattr(provenance, "file_sha256", lambda path: "0" * 64)
    base = ["--start", "x.pt", "--run", str(tmp_path), "--rounds", "1", "1", "--out", str(tmp_path / "out"),
            "--lr", "1e-4", "--warmup", "0", "--seed", "1", "--probe-every", "100", "--device", "cpu"]
    assert pt.main(base) == pt.main(base + ["--ema-decays"]) == pt.main(base + ["--probe-every", "30"]) == 0
    assert pt.main(base + ["--ema-decays", "0.99", "0.998"]) == 0
    assert pt.main(base + ["--ema-decays", "0.9", "--ema-probe-every", "0"]) == 0
    assert [(k["ema_decays"], k["ema_probe_every"]) for k in seen] == [
        ([], EMA_PROBE_EVERY), ([], EMA_PROBE_EVERY), ([], EMA_PROBE_EVERY), ([0.99, 0.998], EMA_PROBE_EVERY),
        ([0.9], 0)]
    assert EMA_PROBE_EVERY % 100 == 0                          # the run's probe cadence divides it


def test_the_chains_teaching_takes_the_averages_up_through_both_runners(tmp_path, monkeypatch):
    """The chain's teaching command (training/metrics/large_network_20261204/
    chain_20261207.py, `teaching`) names the averages at 0.99 and 0.998, and
    the teaching gets them as named, probed at the cadence it names, which
    falls on every leg's end: the legs runner reserves none of the tool's
    flags and hands them on after its own `--` (scripts/teach_legs_local.py,
    `teach`), the desktop's runner hands the tool what follows its `--`
    (scripts/teach_local.py), and the tool refuses none of them. A refusal
    would end the leg with argparse's status 2, which the legs runner reads
    as the tool's stop on request. The 0.998 average, one of the two kept, is
    to play the legs' matches. The card's policy and the display resets are
    not this test's: the leg runs at once, in this process."""
    import os

    import scripts.teach_legs_local as legs_runner
    import scripts.teach_local as desk_runner
    import tools.eval_provenance as provenance
    import tools.pg_teach as pt
    from scripts.local_machine import COPIES_IN_QUEUE, COPIES_IN_QUEUE_ENV, COPIES_WAIT_ENV, SERIALIZE_ENV
    from training.metrics.large_network_20261204 import chain_20261207 as chain
    teach, chained, leg_cmds, tool_argvs, built, play = tmp_path / "teach", [], [], [], [], []

    class Taught:
        def __init__(self, *args, **kwargs):
            built.append((args, kwargs))

        def run(self, **kwargs):
            return 0

    def leg(out, name, cmd, log_name, timeout_min, python, **kw):
        leg_cmds.append((name, cmd, python))
        return desk_runner.main(cmd[1:])

    class OneLeg(legs_runner.Legs):
        settle_s = 0.0

        def __init__(self, args, tool_args):
            super().__init__(args, tool_args, runner=leg, resets=lambda t0: 0)
            play.append(args.match_average)

        def run(self):
            return self.teach(1000)

    def part(self, name, python, cmd, env=None):
        chained.append((name, python, cmd))
        return legs_runner.main(cmd[1:])
    real_main = pt.main
    monkeypatch.setattr(chain, "TEACH", teach)
    monkeypatch.setattr(chain, "BEFORE", tmp_path)
    monkeypatch.setattr(chain, "LAWS", tmp_path / "laws")
    (tmp_path / "pi_ema_0.998.pt").write_bytes(b"what the teaching before left")
    monkeypatch.setattr(chain.Chain, "run", part)
    for module in (legs_runner, desk_runner):
        monkeypatch.setattr(module, "require_visible_gpu", lambda: None)
    monkeypatch.setattr(legs_runner, "below_normal_priority", lambda: None)
    monkeypatch.setattr(legs_runner, "keep_awake", lambda: None)
    monkeypatch.setattr(legs_runner, "Legs", OneLeg)
    monkeypatch.setattr(legs_runner, "run_match", lambda out, name, cmd, log_name, cut, python, runner, **kw:
                        runner(out, name, cmd, log_name, cut, python))
    # Recorded, so that what the desktop's runner sets here is put back.
    for k in (*SERIALIZE_ENV, *COPIES_WAIT_ENV, *COPIES_IN_QUEUE_ENV):
        monkeypatch.setenv(k, os.environ.get(k, ""))
    monkeypatch.setattr(pt, "main", lambda argv, guard=None: tool_argvs.append(list(argv)) or real_main(argv, guard))
    monkeypatch.setattr(pt, "Teaching", Taught)
    monkeypatch.setattr(pt, "round_games", lambda run, first, last: ({}, {}))
    monkeypatch.setattr(provenance, "file_sha256", lambda path: "0" * 64)

    assert chain.Chain(tmp_path).teaching() == 0
    [(name, python, cmd)] = chained
    assert name == "6_teaching" and python == chain.TOOLS and cmd[0] == "scripts/teach_legs_local.py"
    tool_args = cmd[cmd.index("--") + 1:]
    [(name, leg_cmd, python)] = leg_cmds
    assert name == "leg to step 1000" and python == chain.ROCM
    assert leg_cmd[:leg_cmd.index("--")] == [legs_runner.TOOL, COPIES_IN_QUEUE]
    assert tool_argvs == [tool_args + ["--out", str(teach), "--until-step", "1000", "--save-minutes", "30.0"]]
    [(args, kwargs)] = built
    assert args[4].probe_every == 100
    every = int(tool_args[tool_args.index("--ema-probe-every") + 1])
    assert (kwargs["ema_decays"], kwargs["ema_probe_every"]) == ([0.99, 0.998], every)
    assert int(cmd[cmd.index("--leg-steps") + 1]) % every == 0
    assert play == [0.998]


def test_the_averages_lines_for_the_card_reach_torch_as_its_calls_take_them(tmp_path, monkeypatch):
    """The two lines of the averages' probe that run on the card alone, run
    here with torch's card calls stood in for: the drain before each check
    where copies wait (tools/pg_ema.py `_differ`: torch.cuda.synchronize on
    the parameters' device), and torch's own fork_rng over the card's
    generator (`fork_rng(devices=[device])`, which hands the torch.device to
    torch.cuda.get_rng_state and set_rng_state, both of which take one:
    torch/cuda/random.py). The card's generator is read once and put back
    once, around the reads; each average is in the network while it is
    read, and the weights of record are back after."""
    import tools.pg_ema as pg_ema
    from tools.pg_ema import TeachingEMA
    names = ["model.a", "model.b"]
    master = [torch.randn(3, 4), torch.randn(5)]
    params = [torch.nn.Parameter(m.clone()) for m in master]
    named = list(zip(names, params))
    ema = TeachingEMA(tmp_path, names, master, 0, (0.5,), 2, [])
    with torch.no_grad():
        for m, p in zip(master, params):
            m.add_(1.0)
            p.copy_(m)
    ema.update()
    average = [t.clone() for t in ema.averages[0.5].average]
    assert not all(torch.equal(a, m) for a, m in zip(average, master))
    card, calls, told, seen = torch.device("cuda"), [], [], []
    monkeypatch.setattr(pg_ema, "copies_wait", lambda device: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: calls.append(("drain", device)))
    monkeypatch.setattr(torch.cuda, "get_rng_state",
                        lambda device="cuda": calls.append(("read", device)) or torch.zeros(8, dtype=torch.uint8))
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, device="cuda": calls.append(("put", device)))

    class Network:
        def weights_changed(self):
            told.append(1)

    def read():
        seen.append(all(torch.equal(p.detach(), a) for p, a in zip(params, average)))
        calls.append(("reading", None))
        return {"teacher_kl": 0.5, "policy_ce": 1.0, "value_ce": 0.25}

    assert ema.probe(2, named, Network(), read, {"teacher_kl": 0.75}, card) is None
    cpu = params[0].device
    assert calls == [("drain", cpu), ("read", card), ("reading", None), ("put", card), ("drain", cpu)]
    assert seen == [True] and len(told) == 2
    assert all(torch.equal(p.detach().view(torch.int32), m.view(torch.int32)) for p, m in zip(params, master))
    row = json.loads((tmp_path / pg_ema.ROWS).read_text(encoding="utf-8").splitlines()[-1])
    assert (row["step"], row["decay"], row["teacher_kl"], row["raw_teacher_kl"]) == (2, 0.5, 0.5, 0.75)
