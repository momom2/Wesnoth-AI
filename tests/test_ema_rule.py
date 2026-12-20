"""Departure 15's rule tool (training/metrics/ema_reading_20261219/ema_rule.py)
on stand-in run folders whose answer is known by construction: a constant
update size leaves d unadjusted; a linear drift of update_norm^2 is
corrected by exactly 3.0 x its slope x the average's mean age; rows count
from 2/(1 - decay) updates; the rule is read once, on the first N counted
rows, with rho-hat's inflation above 0.5; rows of steps taken again after
a pin back are passed over; each refusal. And the centre
u-bar_P's weights against the averages' own update rule, re-implemented
here from wesnoth_ai/weight_ema.py's source (that module imports torch,
which this test does not). No torch, no card, no run folder of the live
run."""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.metrics.ema_reading_20261219 import ema_rule as R  # noqa: E402

PLAYERS_LOGP = -0.742   # teacher_kl - policy_ce on the probe's games: the players' own, the same at every probe
WARMUP = 2.0            # tools/pg_ema.py `WARMUP` (checked against its source below)


def scheduled_decay(decay, t, warmup=WARMUP):
    """wesnoth_ai/weight_ema.py:29-31, `min(decay, (1.0 + t) / (warmup + t))`."""
    return min(decay, (1.0 + t) / (warmup + t))


def average_by_its_rule(values, decay):
    """The average of `values` (the iterates S, S + 1, ...) after each
    update, by WeightEMA's rule: it starts as a copy of the weights
    (wesnoth_ai/weight_ema.py:47) and update t lerps it toward the weights
    by 1 - d_t (`torch._foreach_lerp_`, :52-57; lerp(a, b, w) = a + w (b - a))."""
    avg, out = float(values[0]), [float(values[0])]
    for t, v in enumerate(values[1:]):
        avg = avg + (1.0 - scheduled_decay(decay, t)) * (float(v) - avg)
        out.append(avg)
    return out


def row_facts(decay, updates):
    """(mean_age, effective_iterates) as tools/pg_ema.py `schedule_facts`
    (:132-143) writes them in a row."""
    age, square = 0.0, 1.0
    for t in range(updates):
        d = scheduled_decay(decay, t)
        age, square = d * (age + 1.0), d * d * square + (1.0 - d) ** 2
    return age, 1.0 / square


def raw_kl(s):
    """The raw probe's teacher_kl: an exponential trend and a wiggle, so the trend fits have something to read."""
    return 0.7 + 0.2 * math.exp(-(s - 4000) / 1500) + 0.01 * math.sin(s / 37.0)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_run(folder, last, start=5200, norm=lambda s: 0.25, raw=raw_kl, d=lambda p, decay: 0.01):
    """A teaching's folder as tools/pg_teach.py and tools/pg_ema.py write it:
    a log row a step, a raw probe every 100 steps, an average's row per
    decay every 200 steps from `start`, its teacher_kl `d` below the raw's
    (0 at 0 updates: the average is then the weights of record)."""
    folder.mkdir(parents=True, exist_ok=True)
    write_rows(folder / "log.jsonl", [{"step": s, "update_norm": norm(s)} for s in range(1, last + 1)])
    write_rows(folder / "probe.jsonl", [{"step": s, "teacher_kl": raw(s), "policy_ce": raw(s) - PLAYERS_LOGP,
                                         "value_ce": 0.5} for s in range(100, last + 1, 100)])
    ema = []
    for p in range(200 * math.ceil(start / 200), last + 1, 200):
        for decay in (0.99, 0.998):
            n = p - start
            age, eff = row_facts(decay, n)
            kl = raw(p) - (d(p, decay) if n else 0.0)
            ema.append({"step": p, "decay": decay, "updates": n, "start_step": start, "start": "no ema.pt",
                        "mean_age": age, "effective_iterates": eff, "raw_teacher_kl": raw(p), "teacher_kl": kl,
                        "policy_ce": kl - PLAYERS_LOGP, "value_ce": 0.49, "seconds": 130.0, "swap_seconds": 0.5})
    write_rows(folder / "probe_ema.jsonl", ema)
    return folder


def edit_rows(path, fn):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    write_rows(path, fn(rows))


def read(tmp_path, folder, *extra):
    out = tmp_path / "result.json"
    assert R.main(["--run", str(folder), "--json", str(out), *extra]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def decay_of(res, decay):
    return next(x for x in res["decays"] if x["decay"] == decay)


def rows_of(res, decay):
    return [x for x in res["rows"] if x["decay"] == decay]


def alternating(p, decay):
    return 0.02 + (0.005 if (p // 200) % 2 else -0.005)


# ---- the statistic -----------------------------------------------------------------
def test_a_constant_update_size_leaves_d_unadjusted_and_the_rule_waits_for_its_nth_row(tmp_path):
    res = read(tmp_path, make_run(tmp_path / "run", 6000, d=alternating))
    for x in res["rows"]:
        assert x["u_p"] == pytest.approx(0.0625, abs=1e-12)
        assert x["u_bar_p"] == pytest.approx(0.0625, abs=1e-12)
        assert x["d_adj"] == pytest.approx(x["d"], abs=1e-12)
    low = decay_of(res, 0.99)
    assert low["counted_steps"] == [5400, 5600, 5800, 6000]
    assert decay_of(res, 0.998)["counted_steps"] == []           # 6,000 is 800 updates from 5,200
    rule = low["rule"]
    assert not low["reached"] and rule["fires"] is None
    assert rule["status"].startswith("recorded, not acted on (4 of 16")
    sd = 0.005 * math.sqrt(4 / 3)                                 # two rows at +0.005 and two at -0.005
    assert rule["mean"] == pytest.approx(0.02, abs=1e-12)
    assert rule["sd"] == pytest.approx(sd, rel=1e-9)
    assert rule["se"] == pytest.approx(sd / 2, rel=1e-9)
    assert any("5200, decay 0.99: 0 updates" in n and "bit: yes" in n for n in res["notes"])
    assert any(n.startswith("step 5200: both decays hold the same average") for n in res["notes"])


def test_at_the_nth_row_the_rule_is_read_once_on_the_first_n_rows(tmp_path):
    def d(p, decay):
        return -1.0 if p > 8400 else alternating(p, decay)        # rows after the 16th change nothing
    res = read(tmp_path, make_run(tmp_path / "run", 8800, d=d))
    low = decay_of(res, 0.99)
    assert low["counted_steps"] == list(range(5400, 8801, 200))
    assert low["used_steps"] == list(range(5400, 8401, 200))
    rule = low["rule"]
    se = 0.005 * math.sqrt(16 / 15) / 4
    assert low["reached"] and rule["n"] == 16
    assert rule["mean"] == pytest.approx(0.02, abs=1e-12)
    assert rule["se"] == pytest.approx(se, rel=1e-9)
    assert rule["rho"] < 0 and rule["inflation"] == 1.0           # alternating rows: no inflation
    assert rule["line"] == pytest.approx(R.LINE * se, rel=1e-9)
    assert rule["fires"] is True and "read at the 16th counted row (step 8400)" in rule["status"]
    high = decay_of(res, 0.998)
    assert high["counted_steps"][0] == 6200 and not high["reached"] and high["rule"]["fires"] is None
    common = list(range(6200, 8801, 200))
    assert res["pair_steps"] == common
    assert res["pair_d"]["mean"] == pytest.approx(0.0, abs=1e-12)  # the same d at both decays


def test_a_drift_of_the_update_sizes_is_corrected_by_three_times_its_slope_times_the_mean_age(tmp_path):
    # update_norm^2 = a + b s: u_P = a + b (P - 9.5) and u-bar_P = a + b (P - mean age - 9.5), since the weights
    # sum to 1 and sum_j w_j (S + j) = P - sum_j w_j (n - j). So u_P - u-bar_P = b x the mean age.
    a, b = 0.04, 1e-5
    res = read(tmp_path, make_run(tmp_path / "run", 8400, norm=lambda s: math.sqrt(a + b * s)))
    for x in res["rows"]:
        age, _ = row_facts(x["decay"], x["updates"])
        assert x["u_p"] == pytest.approx(a + b * (x["step"] - 9.5), abs=1e-10)
        assert x["u_p"] - x["u_bar_p"] == pytest.approx(b * age, abs=1e-10)
        assert x["d"] == pytest.approx(0.01 if x["updates"] else 0.0, abs=1e-12)
        assert x["d_adj"] == pytest.approx(x["d"] - R.CV_COEF * b * age, abs=1e-9)
    first = next(x for x in res["rows"] if x["decay"] == 0.99 and x["step"] == 5400)
    assert first["d_adj"] == pytest.approx(0.01 - 3.0 * 1e-5 * row_facts(0.99, 200)[0], abs=1e-9)   # 0.01 - 0.002433
    low = decay_of(res, 0.99)
    lo, hi = 5400 - 19, 8400                                      # the earlier centre's span: one mean of u
    centre = a + b * (lo + hi) / 2
    assert low["earlier_u_bar"] == pytest.approx(centre, abs=1e-10)
    used = [x for x in rows_of(res, 0.99) if x["step"] in low["used_steps"]]
    assert low["earlier"]["mean"] == pytest.approx(np.mean([x["d"] - 3.0 * (x["u_p"] - centre) for x in used]),
                                                   abs=1e-10)
    assert low["centres_gap"] == pytest.approx(low["earlier"]["mean"] - low["rule"]["mean"], abs=1e-10)
    assert low["u_slope"] == pytest.approx(b, rel=1e-6)


def test_rows_count_from_two_time_constants_of_updates(tmp_path):
    late = read(tmp_path, make_run(tmp_path / "late", 6200, start=5001), "--start", "5001")
    whys = {(x["step"], x["decay"]): x["why_not"] for x in late["rows"]}
    assert whys[(5200, 0.99)] == "199 updates, under 200"
    assert whys[(5400, 0.99)] == ""
    assert whys[(6000, 0.998)] == "999 updates, under 1000"
    assert whys[(6200, 0.998)] == ""
    exact = read(tmp_path, make_run(tmp_path / "exact", 6000, start=5000), "--start", "5000")
    assert decay_of(exact, 0.99)["counted_steps"][0] == 5200       # exactly 200 updates
    assert decay_of(exact, 0.998)["counted_steps"] == [6000]       # exactly 1,000


def test_rho_hat_above_one_half_inflates_the_standard_error(tmp_path):
    # Eight rows at 0.025 then eight at 0.005: a = +-0.01 about the mean 0.015, lag-1 products 14 x +1e-4 and
    # 1 x -1e-4 over 16 x 1e-4, rho-hat 13/16.
    res = read(tmp_path, make_run(tmp_path / "run", 8400, d=lambda p, decay: 0.025 if p <= 6800 else 0.005))
    rule = decay_of(res, 0.99)["rule"]
    se = 0.01 * math.sqrt(16 / 15) / 4
    inflation = math.sqrt((1 + 13 / 16) / (1 - 13 / 16))
    assert rule["rho"] == pytest.approx(13 / 16, abs=1e-9)
    assert rule["inflation"] == pytest.approx(inflation, rel=1e-9)
    assert rule["se_used"] == pytest.approx(se * inflation, rel=1e-9)
    assert rule["mean"] > R.LINE * se                             # it would fire without the inflation
    assert rule["fires"] is False


def test_a_row_is_left_out_when_its_differences_disagree_or_its_step_ended_in_an_exit_5(tmp_path):
    run = make_run(tmp_path / "run", 6400, d=alternating)
    edit_rows(run / "probe_ema.jsonl", lambda rows: [
        {**r, "policy_ce": r["policy_ce"] + 1e-4} if (r["step"], r["decay"]) == (5600, 0.99) else r for r in rows])
    res = read(tmp_path, run, "--exit5-step", "6000")
    whys = {x["step"]: x["why_not"] for x in rows_of(res, 0.99)}
    assert whys[5600].startswith("void: its policy_ce difference")
    assert whys[6000] == "its probe step ended in an exit 5 (--exit5-step)"
    assert decay_of(res, 0.99)["counted_steps"] == [5400, 5800, 6200, 6400]
    assert res["void"] is None


def test_a_row_equal_to_the_raw_row_after_updates_voids_the_reading(tmp_path):
    run = make_run(tmp_path / "run", 6000, d=lambda p, decay: 0.0 if (p, decay) == (5600, 0.998) else 0.02)
    res = read(tmp_path, run)
    assert "5600 at decay 0.998 equals the raw row" in res["void"]
    for x in res["decays"]:
        assert x["rule"]["fires"] is None and x["rule"]["status"].startswith("VOID")


def test_after_a_pin_back_the_rows_of_steps_taken_again_are_passed_over(tmp_path, capsys):
    # The pin goes back to 554355c3 at a state of step 5,500, whose start moves log.jsonl's and probe.jsonl's
    # later rows off but not probe_ema.jsonl's (d15_draft.md line 360); it has taken steps to 5,700 again, the
    # probe at 5,600 reading anew. Item 15: "The counted rows' rule passes over them."
    run = make_run(tmp_path / "run", 6000, d=alternating)
    edit_rows(run / "log.jsonl", lambda rows: [r for r in rows if r["step"] <= 5700])
    edit_rows(run / "probe.jsonl", lambda rows: [
        {**r, "teacher_kl": r["teacher_kl"] + 1e-3, "policy_ce": r["policy_ce"] + 1e-3} if r["step"] == 5600 else r
        for r in rows if r["step"] <= 5700])
    res = read(tmp_path, run)
    assert sorted(p.split(":")[0] for p in res["passed_over"]) == [
        "step 5800 at decay 0.99", "step 5800 at decay 0.998", "step 6000 at decay 0.99", "step 6000 at decay 0.998"]
    assert max(x["step"] for x in res["rows"]) == 5600             # no figure is read from the rows passed over
    whys = {x["step"]: x["why_not"] for x in rows_of(res, 0.99)}
    assert "a retaken line's" in whys[5600]                       # taken again with its raw row: counted out
    assert decay_of(res, 0.99)["counted_steps"] == [5400]
    assert "passed over: step 5800 at decay 0.99: no raw row (probe.jsonl ends at step 5700)" in capsys.readouterr().out


def test_a_last_line_being_written_is_left_out(tmp_path, capsys):
    run = make_run(tmp_path / "run", 5800)
    with open(run / "probe_ema.jsonl", "a", encoding="utf-8") as f:
        f.write('{"step": 6000, "dec')
    res = read(tmp_path, run)
    assert max(x["step"] for x in res["rows"]) == 5800
    assert "probe_ema.jsonl: a last line cut short (being written) was left out" in res["notes"]
    assert "THE RULE: recorded, not acted on" in capsys.readouterr().out


def test_the_tie_to_u_reads_the_slope_it_was_built_with(tmp_path):
    def norm(s):
        return math.sqrt(0.05 + 0.02 * math.sin(s / 13.0))

    sq = np.array([norm(s) ** 2 for s in range(1, 6001)])
    u = {p: float(sq[p - 20:p].mean()) for p in range(100, 6001, 100)}

    def raw(s):
        return 0.7 + 0.2 * math.exp(-(s - 4000) / 1500) + 3.0 * u[s] if s in u else 0.0

    res = read(tmp_path, make_run(tmp_path / "run", 6000, norm=norm, raw=raw))
    for tie in res["ties"]:
        assert tie["c"] == 1500.0
        assert tie["slope"] == pytest.approx(3.0, abs=1e-6)


# ---- the refusals ------------------------------------------------------------------
def drop_probe(run):
    edit_rows(run / "probe.jsonl", lambda rows: [r for r in rows if r["step"] != 5600])


def drop_step(step):
    return lambda run: edit_rows(run / "log.jsonl", lambda rows: [r for r in rows if r["step"] != step])


def ema_edit(fn):
    return lambda run: edit_rows(run / "probe_ema.jsonl", fn)


def at(rows, key, value):
    return [{**r, key: value(r[key])} if (r["step"], r["decay"]) == (5600, 0.99) else r for r in rows]


REFUSALS = {
    "no log": (lambda run: (run / "log.jsonl").unlink(), [], "log.jsonl is missing"),
    "no probes": (lambda run: (run / "probe.jsonl").unlink(), [], "probe.jsonl is missing"),
    "no averages": (lambda run: (run / "probe_ema.jsonl").unlink(), [], "probe_ema.jsonl is missing"),
    "no raw row among later ones": (drop_probe, [], "step 5600 at decay 0.99 has no raw row at its step in "
                                                    "probe.jsonl, which holds later rows"),
    "no raw row though the log runs on": (
        lambda run: edit_rows(run / "probe.jsonl", lambda rows: [r for r in rows if r["step"] <= 5500]), [],
        "step 5600 at decay 0.99 has no raw row at its step in probe.jsonl, though log.jsonl runs to step 5800"),
    "a step of u_P": (drop_step(5595), [], "lacks step 5595, among the 20 steps of its u_P"),
    "a step of the span": (drop_step(5300), [], "lacks step 5300, in its average's span"),
    "two rows": (ema_edit(lambda rows: rows + [r for r in rows if (r["step"], r["decay"]) == (5600, 0.99)]), [],
                 "two rows of step 5600 at decay 0.99"),
    "unknown decay": (ema_edit(lambda rows: rows + [{**rows[-1], "decay": 0.995}]), [], "has decay 0.995"),
    "another start": (lambda run: None, ["--start", "5000"], "has start_step 5200, not --start 5000"),
    "updates": (ema_edit(lambda rows: at(rows, "updates", lambda v: v - 1)), [], "has 399 updates, not"),
    "schedule": (ema_edit(lambda rows: at(rows, "mean_age", lambda v: v + 1.0)), [], "warm-up 2"),
    "retaken": (lambda run: edit_rows(run / "log.jsonl", lambda rows: rows[:-1] + [{**rows[-1], "retaken": {}}]),
                [], "is marked retaken"),
    "two steps": (lambda run: edit_rows(run / "log.jsonl", lambda rows: rows + rows[-1:]), [],
                  "log.jsonl holds two rows of step 5800"),
    "json inside": (lambda run: None, ["--json", "INSIDE"], "is inside the run's folder"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_each_refusal_is_one_line_and_a_nonzero_exit(tmp_path, capsys, case):
    spoil, extra, words = REFUSALS[case]
    run = make_run(tmp_path / "run", 5800)
    spoil(run)
    extra = [str(run / "out.json") if a == "INSIDE" else a for a in extra]
    assert R.main(["--run", str(run), *extra]) == R.EXIT_REFUSED
    out, err = capsys.readouterr()
    assert out == "" and len(err.strip().splitlines()) == 1
    assert words in err
    assert not (run / "out.json").exists()


# ---- the centre's weights against the averages' own rule -------------------------
def test_the_centres_weights_are_the_averages_own_weighting():
    rng = np.random.default_rng(15)
    values = rng.normal(size=1301)
    for decay in (0.99, 0.998):
        by_rule = average_by_its_rule(values, decay)
        for n in (0, 1, 2, 98, 99, 100, 101, 250, 1000, 1300):
            w = R.ema_weights(decay, n)
            assert w.sum() == pytest.approx(1.0, abs=1e-12)
            assert float(w @ values[:n + 1]) == pytest.approx(by_rule[n], abs=1e-11)
            assert R.schedule_facts(decay, n) == pytest.approx(row_facts(decay, n), rel=1e-10)
    # u-bar_P is that average taken over u at the average's own steps S'..P (u indexed by step - 1)
    u = rng.uniform(0.03, 0.09, size=7000)
    start, p = 5200, 6400
    for decay in (0.99, 0.998):
        assert R.u_bar_own(u, start, p, decay) == pytest.approx(
            average_by_its_rule(u[start - 1:p], decay)[-1], abs=1e-12)


def test_the_rule_reimplemented_here_is_still_the_codes():
    """The two lines this test copies, read from the source files as text."""
    weight_ema = (ROOT / "wesnoth_ai" / "weight_ema.py").read_text(encoding="utf-8")
    pg_ema = (ROOT / "tools" / "pg_ema.py").read_text(encoding="utf-8")
    assert "return min(decay, (1.0 + t) / (warmup + t))" in weight_ema
    assert "torch._foreach_lerp_(self.average, [p.detach().float() for p in self.params],\n" \
           "                             1.0 - self.decay_at(self.updates))" in weight_ema
    assert re.search(r"^WARMUP = 2\.0$", pg_ema, re.M)
    assert "WeightEMA(named, decay, warmup=WARMUP)" in pg_ema
