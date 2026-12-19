"""The extended order test of the copies-in-queue mode
(training/metrics/no_drain_20261219), on the CPU: its new program on the
processor, its verdict on made-up records, and its runner's refusals and
ends."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from helpers.no_drain import DRIVERS, REPO, faults_in_the_run, listing, load, quiet, refusals, stop_line  # noqa: E402
from helpers.no_drain import stopped_run as make_stopped_run  # noqa: E402


@pytest.fixture(scope="module")
def more():
    return load("order_test_more")


@pytest.fixture(scope="module")
def verdict():
    return load("order_verdict")


@pytest.fixture(scope="module")
def tests_runner():
    return load("run_order_tests")


@pytest.fixture
def stopped_run(tmp_path):
    return make_stopped_run(tmp_path)


# ---- the extended order test's program, on the processor

def test_the_order_tests_new_cases_run_on_the_processor_and_read_right(tmp_path, more):
    """Every case of the program runs on the processor, where nothing can
    run out of its turn: fills, card-to-card copies and clones early and
    late, the four sums back to back, the four forms of a read to the host
    (wesnoth_ai/host_copy.py's among them), and the copies' speed; none
    reads wrong. --only runs the cases named."""
    out = tmp_path / "cpu.more.json"
    assert more.main(["--label", "cpu", "--device", "cpu", "--trials", "2", "--speed-reps", "2",
                      "--out", str(out)]) == 0
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["wrong"] == {"early": 0, "late": 0, "reduce": 0, "read": 0} and r["cases_run"] == list(more.CASES)
    assert {k.split(":")[1] for k in r["cases"] if k.startswith(("early:", "late:"))} == set(more.OPS)
    assert {k.split(":")[1] for k in r["cases"] if k.startswith("read:")} == set(more.READS)
    assert any(k.startswith("reduce:reduce:plain:torch:big1:") for k in r["cases"])
    assert sorted(int(b) for b in r["speed"]) == list(more.SPEED_BYTES)
    assert r["stream"] == 0 and r["reads_wait"] is False and r["display_resets"] == 0
    assert all(c["trials"] > 0 for c in r["cases"].values())
    only = tmp_path / "fill.json"
    assert more.main(["--label", "cpu", "--device", "cpu", "--trials", "1", "--only", "fill", "--out", str(only)]) == 0
    r = json.loads(only.read_text(encoding="utf-8"))
    assert {k.split(":")[1] for k in r["cases"]} == {"fill"} and r["speed"] == {} and r["cases_run"] == ["fill"]
    assert more.eval_shape("3x1024+4096") == 3 * 5120


def test_the_speed_case_times_the_sizes_smallest_first_and_skips_what_would_pass_its_bar(tmp_path, more,
                                                                                       monkeypatch):
    """The copies' own time each way, the sizes smallest first whatever
    order SPEED_BYTES gives: each size's first copy each way a warm-up,
    recorded apart, then each way's mean and slowest copy. A size whose
    time, predicted from the slowest copy of the size timed before it (its
    warm-up included) scaled by size, would pass SKIP_MS is not timed, and
    its skip is recorded with the prediction: so is every larger size. A
    size one of whose copies, the warm-up included, takes more than SKIP_MS
    makes no more copies: it is recorded cut, with that copy, and every
    larger size is skipped. No copy of the test comes near the 2 s past
    which the display driver is reset (the run session's conditions for
    any pause: no call near 2 s)."""
    assert more.SPEED_BYTES == tuple(sorted(more.SPEED_BYTES)) and more.SKIP_MS == 200.0
    out = tmp_path / "speed.json"
    args = ["--label", "cpu", "--device", "cpu", "--speed-reps", "2", "--only", "speed", "--out", str(out)]
    assert more.main(args) == 0
    timed = json.loads(out.read_text(encoding="utf-8"))["speed"]
    assert list(timed) == [str(b) for b in more.SPEED_BYTES]
    for row in timed.values():
        assert {f"{w}_{k}" for w in ("to_card", "to_host") for k in ("ms", "max_ms", "gb_per_s")} | {
            "first_to_card_ms", "first_to_host_ms"} == set(row)
        assert 0 <= row["to_card_ms"] <= row["to_card_max_ms"] and 0 <= row["to_host_ms"] <= row["to_host_max_ms"]

    small, middle, large = more.SPEED_BYTES
    made = []

    def scripted(times):
        """copy_ms made up: `times[(bytes, way)]` gives that size's copies
        that way in turn, the warm-up first; 1 ms when not given."""
        def copy_ms(way, host, resident, sync, to_card):
            nbytes = host.numel() * host.element_size()
            made.append((nbytes, way))
            return times.get((nbytes, way), [1.0] * 3)[made.count((nbytes, way)) - 1]
        return copy_ms

    def run(times):
        del made[:]
        monkeypatch.setattr(more, "copy_ms", scripted(times))
        assert more.main(args) == 0
        speed = json.loads(out.read_text(encoding="utf-8"))["speed"]
        assert list(speed) == [str(b) for b in sorted(more.SPEED_BYTES)]
        return speed
    monkeypatch.setattr(more, "SPEED_BYTES", tuple(reversed(more.SPEED_BYTES)))
    # The middle size's warm-up at 13 ms predicts 208 ms for the large one, which is not timed (its timed copies, at
    # 5 ms, would predict 80).
    speed = run({(middle, "to_card"): [13.0, 5.0, 5.0], (middle, "to_host"): [2.0, 5.0, 4.0]})
    row = speed[str(middle)]
    assert (row["first_to_card_ms"], row["to_card_max_ms"], row["to_card_ms"], row["to_host_max_ms"]) == (
        13.0, 5.0, 5.0, 5.0) and "cut" not in row
    assert speed[str(large)] == {"skipped": True, "predicted_ms": pytest.approx(13.0 * large / middle),
                                 "from_bytes": middle, "from_ms": 13.0, "skip_ms": 200.0}
    assert len(made) == 12 and all(b != large for b, _ in made)
    # A copy past SKIP_MS: none more of its size, and the larger skipped.
    speed = run({(middle, "to_card"): [5.0, 250.0, 5.0]})
    assert made[6:] == [(middle, "to_card"), (middle, "to_host"), (middle, "to_card")]
    row = speed[str(middle)]
    assert row["cut"] is True and row["over"] == {"way": "to_card", "copy": 1, "ms": 250.0} and row["skip_ms"] == 200.0
    assert row["to_card_max_ms"] == 250.0 and "to_host_ms" not in row and row["first_to_host_ms"] == 1.0
    assert speed[str(large)]["skipped"] is True and speed[str(large)]["from_ms"] == 250.0
    # The warm-up past it: the size is cut there, and both larger sizes skipped.
    speed = run({(small, "to_card"): [300.0]})
    assert made == [(small, "to_card")]
    assert speed[str(small)] == {"first_to_card_ms": 300.0, "cut": True, "skip_ms": 200.0,
                                 "over": {"way": "to_card", "copy": 0, "ms": 300.0}}
    assert all(speed[str(b)]["skipped"] and speed[str(b)]["from_bytes"] == small for b in (middle, large))


# ---- the verdict, on made-up records

def _records(folder: Path, verdict, wrong=None, runs=None, settings=None, cases_run=None, events=None):
    """Records of every setting and program that read right, P2's case
    wrong 5 times under k0, unless `wrong` ({(label, program): {case:
    count}}), `runs` (labels.json's entries), `settings` ({label: the
    record's settings}), `cases_run` or `events` ({label: an event case's
    count}) say otherwise."""
    folder.mkdir(parents=True, exist_ok=True)
    wrong = {("k0", "order_test"): {verdict.P2_CASE: 5}, **(wrong or {})}
    every = {"AMD_SERIALIZE_KERNEL": None, "AMD_SERIALIZE_COPY": None, "PAL_DISABLE_SDMA": None,
             "ROC_ACTIVE_WAIT_TIMEOUT": None, "HIP_LAUNCH_BLOCKING": None}
    base = {"order_test": [verdict.P2_CASE, "early:pinned:plain:torch:under 1 KiB"],
            "more": ["early:fill:marker:torch:big1:1 KiB and over", "late:copy:plain:torch:none:1 KiB and over",
                     "reduce:reduce:marker:torch:big1:1 KiB and over", "read:cpu:marker:read:big1:1 KiB and over",
                     "read:helper:marker:read:big1:1 KiB and over"]}
    all_runs = {}
    for label, setting in verdict.LABELS.items():
        for program in verdict.PROGRAMS:
            bad = wrong.get((label, program), {})
            cases = {k: {"trials": 20, "wrong": bad.get(k, 0)} for k in set(base[program]) | set(bad)}
            record = {"settings": {**every, **(settings or {}).get(label, setting)}, "cases": cases,
                      "display_resets": 0}
            if program == "order_test":
                record["event"] = {"big1:1x1024": {"of_those_the_copy_had_not_been_made":
                                                   (events or {}).get(label, 0)}}
            else:
                record["cases_run"] = list(cases_run or verdict.MORE_CASES)
                record["speed"] = {"65536": {"to_card_ms": 0.1}}
            verdict.record_path(folder, label, program).write_text(json.dumps(record), encoding="utf-8")
            all_runs.setdefault(label, {})[program] = {"exit": 0, "resets": 0, "starts": 0}
    for (label, program), run in (runs or {}).items():
        if run is None:
            all_runs[label].pop(program)
        else:
            all_runs[label][program].update(run)
    (folder / "labels.json").write_text(json.dumps(all_runs), encoding="utf-8")
    return folder


def test_the_verdict_passes_only_on_the_registered_readings(tmp_path, verdict):
    """PASS: nothing wrong under the mode, nor under the runs' two modes,
    and no fill, copy, clone or sum wrong with nothing set, where the
    temporary copy's case still reads wrong. NOT INFORMATIVE when only that
    case reads right. FAIL: anything wrong under the mode (an event that
    read complete before its copy too), a fill, copy, clone or sum wrong
    with nothing set, or anything wrong under k3 or k0c3. A read wrong with
    nothing set is informative only."""
    v = verdict.verdict(_records(tmp_path / "pass", verdict))
    assert v["verdict"] == "PASS" and v["P2_k0_case_wrong"] == 5 and v["reduce_fills_shown"] == "not run"
    assert set(v["speed"]) == set(verdict.LABELS) and v["bar_for_pause_f"]["under_the_bar"] is False
    read = verdict.verdict(_records(tmp_path / "read", verdict, wrong={
        ("k0", "more"): {"read:cpu:marker:read:big1:1 KiB and over": 3,
                         "read:item:plain:read:none:under 1 KiB": 1}}))
    assert read["verdict"] == "PASS"
    assert read["k0_reads_predicted_wrong"]["read:cpu:marker:read:big1:1 KiB and over"] == (3, 20)
    assert read["k0_reads_others_wrong"] == {"read:item:plain:read:none:under 1 KiB": (1, 20)}
    blind = verdict.verdict(_records(tmp_path / "blind", verdict, wrong={("k0", "order_test"): {verdict.P2_CASE: 0}}))
    assert blind["verdict"] == "NOT INFORMATIVE" and blind["held"]["P2"] is False
    for n, (where, case) in enumerate([
            (("k0nosdma", "more"), "early:fill:marker:torch:big1:1 KiB and over"),
            (("k0nosdma", "more"), "read:helper:marker:read:big1:1 KiB and over"),
            (("k0nosdma", "order_test"), "early:pinned:plain:torch:under 1 KiB"),
            (("k0", "more"), "reduce:reduce:marker:torch:big1:1 KiB and over"),
            (("k0", "more"), "late:clone:marker:torch:small50:1 KiB and over"),
            (("k3", "more"), "late:copy:plain:torch:none:1 KiB and over"),
            (("k0c3", "order_test"), "early:pinned:plain:torch:under 1 KiB")]):
        assert verdict.verdict(_records(tmp_path / f"fail{n}", verdict, wrong={where: {case: 1}}))["verdict"] == "FAIL", n
    event = verdict.verdict(_records(tmp_path / "event", verdict, events={"k0nosdma": 1}))
    assert event["verdict"] == "FAIL" and "event:big1:1x1024" in event["P1_k0nosdma_wrong"]["order_test"]


@pytest.mark.parametrize("record, wrong", [("order_test", 109), ("order_test_driver_20261217", 120)])
def test_p2_reads_the_case_the_order_test_wrote_on_the_card(tmp_path, verdict, record, wrong):
    """P2's case is the one order_test.py names: the records of 2026-12-16
    and -17 under k0 (training/metrics/wait_cause_20261216) read through
    the verdict give the 109 and 120 wrong readings on record, and P2
    holds. A rename on either side would read 0, NOT INFORMATIVE for
    ever."""
    folder = _records(tmp_path / record, verdict)
    real = REPO / "training" / "metrics" / "wait_cause_20261216" / record / "k0.json"
    verdict.record_path(folder, "k0", "order_test").write_text(real.read_text(encoding="utf-8"), encoding="utf-8")
    v = verdict.verdict(folder)
    assert (v["verdict"], v["P2_k0_case_wrong"], v["held"]["P2"]) == ("PASS", wrong, True)


def test_the_verdict_reports_each_settings_copies_and_the_16_mib_copy_against_pause_fs_bar(tmp_path, verdict, more):
    """Informative, outside P1 to P4: each setting's copies, each way by
    size, as order_test_more.py timed them; and the 16 MiB copy under
    k0nosdma against the run session's bar for pause F (200 ms each way,
    its slowest copy past the warm-up): under it only when timed and each
    way's slowest copy took less, never when the size was skipped, cut or
    not recorded."""
    assert verdict.F_BYTES in more.SPEED_BYTES and verdict.F_BAR_MS == 200.0
    key = str(verdict.F_BYTES)

    def timed(to_card, to_host, **more_keys):
        return {key: {"to_card_ms": to_card / 2, "to_card_max_ms": to_card, "to_host_ms": to_host / 2,
                      "to_host_max_ms": to_host, **more_keys}}
    cut = {"cut": True, "over": {"way": "to_host", "copy": 3, "ms": 201.0}, "skip_ms": 200.0}
    for n, (speed, under) in enumerate([
            (timed(12.0, 15.5), True), (timed(199.9, 10.0), True), (timed(200.0, 10.0), False),
            (timed(10.0, 250.0), False), ({key: {"skipped": True, "predicted_ms": 320.0}}, False), ({}, False),
            (timed(12.0, 15.5, first_to_card_ms=150.0, first_to_host_ms=9.0), True),
            (timed(12.0, 15.5, **cut), False), ({key: {"first_to_card_ms": 300.0, **cut}}, False)]):
        folder = _records(tmp_path / f"f{n}", verdict)
        path = verdict.record_path(folder, "k0nosdma", "more")
        record = json.loads(path.read_text(encoding="utf-8"))
        record["speed"] = speed
        path.write_text(json.dumps(record), encoding="utf-8")
        v = verdict.verdict(folder)
        assert v["verdict"] == "PASS" and v["bar_for_pause_f"]["under_the_bar"] is under, n
        assert v["speed"]["k0nosdma"] == speed and v["speed"]["k3"] == {"65536": {"to_card_ms": 0.1}}, n
        if speed.get(key, {}).get("to_card_max_ms"):
            assert v["bar_for_pause_f"]["to_host_max_ms"] == speed[key]["to_host_max_ms"], n
        if speed.get(key, {}).get("first_to_card_ms"):
            assert v["bar_for_pause_f"]["first_to_card_ms"] == speed[key]["first_to_card_ms"], n
        assert v["bar_for_pause_f"].get("cut") == speed.get(key, {}).get("over"), n


def test_the_verdict_is_incomplete_unless_every_process_ended_well_under_its_setting(tmp_path, verdict):
    """INCOMPLETE: a program not run or with no record, a status other than
    0, a display reset (in labels.json or in the record), a start of the
    display driver (a count that could not be read is none), a record whose
    settings are not its label's, order_test_more.py without all its
    cases. The reduction's fills read from the API log's sub-run."""
    cases = {"missing": {"runs": {("k0", "more"): None}}, "exit": {"runs": {("k0c3", "order_test"): {"exit": 5}}},
             "reset": {"runs": {("k3", "more"): {"resets": 1}}}, "start": {"runs": {("k0", "more"): {"starts": 1}}},
             "settings": {"settings": {"k0nosdma": {"PAL_DISABLE_SDMA": "1", "AMD_SERIALIZE_COPY": "3"}}},
             "cases": {"cases_run": ["fill", "copy"]}}
    for name, kw in cases.items():
        v = verdict.verdict(_records(tmp_path / name, verdict, **kw))
        assert v["verdict"] == "INCOMPLETE" and v["problems"], name
    unread = verdict.verdict(_records(tmp_path / "unread", verdict, runs={("k0", "more"): {"starts": -1}}))
    assert unread["verdict"] == "PASS"
    folder = _records(tmp_path / "logged", verdict)
    runs = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    for sizes, word in (({"32": 4, "128": 2}, "shown"), ({"4096": 1}, "not shown")):
        runs["reduce_log"] = {"exit": 0, "memsets_by_size": sizes}
        (folder / "labels.json").write_text(json.dumps(runs), encoding="utf-8")
        assert verdict.verdict(folder)["reduce_fills_shown"] == word
    record = json.loads(verdict.record_path(folder, "k3", "more").read_text(encoding="utf-8"))
    record["display_resets"] = 1
    verdict.record_path(folder, "k3", "more").write_text(json.dumps(record), encoding="utf-8")
    assert verdict.verdict(folder)["verdict"] == "INCOMPLETE"
    assert verdict.verdict(tmp_path / "nothing")["verdict"] == "INCOMPLETE"


def test_the_order_tests_do_not_start_unless_the_run_is_stopped_and_the_card_free(tmp_path, tests_runner,
                                                                                  monkeypatch, stopped_run):
    ran, events = [], []
    quiet(tests_runner, monkeypatch, events)

    def call(out, pinned, prefix="pause E"):
        return tests_runner.main(["--run", str(stopped_run), "--stop-prefix", prefix, "--out", str(out),
                                  "--pinned-root", str(pinned)],
                                 runner=lambda *a: ran.append(a) or {"exit": 0, "stopped": None, "cut": False},
                                 resets=lambda t0, strict=False: 0, starts=lambda t0: 0, drivers=lambda: DRIVERS)
    refusals(tmp_path, stopped_run, tests_runner, monkeypatch, call)
    assert ran == [] and events == []
    assert call(tmp_path / "pause_f", tmp_path / "worktrees", prefix="pause F") == 2       # another pause's STOP
    assert call(tmp_path / "unnamed", tmp_path / "worktrees", prefix=" ") == 2 and ran == []
    for text in (stop_line("pause E2"), stop_line("pause Eleven")):        # "pause E" and then a letter or a digit
        (stopped_run / "STOP").write_text(text, encoding="utf-8")
        assert call(tmp_path / "other_e", tmp_path / "worktrees") == 2 and ran == [], text
    (stopped_run / "STOP").write_text(stop_line("pause E"), encoding="utf-8")
    # A display driver that cannot be read: a PASS could not open the speed check. Not started, nothing written.
    before = listing(stopped_run)
    unread = tmp_path / "unread_driver"
    assert tests_runner.main(["--run", str(stopped_run), "--stop-prefix", "pause E", "--out", str(unread),
                              "--pinned-root", str(tmp_path / "worktrees")], runner=lambda *a: ran.append(a),
                             drivers=lambda: None) == 2
    assert ran == [] and events == [] and not unread.exists() and listing(stopped_run) == before
    (stopped_run / "LAUNCH_WAIT").write_text("a driver update\n", encoding="utf-8")   # what this test is run for
    (stopped_run / "STOP").write_text("\ufeff" + stop_line("pause E"), encoding="utf-8")  # a byte-order mark read past
    assert call(tmp_path / "with_wait", tmp_path / "worktrees") == 1 and len(ran) == 8      # no records: INCOMPLETE
    assert (stopped_run / "LAUNCH_WAIT").read_text(encoding="utf-8") == "a driver update\n"


def test_the_order_tests_processes_run_k0_last(tests_runner):
    """The settings in LABELS' order whatever --labels gives, each
    setting's two programs, the reduction under the API log right after
    k0nosdma's (at its place when k0nosdma's are not run): k0's programs
    are the last processes, and nothing follows them on the card (the run
    session's rulings of 2026-12-19, 03:10, (a))."""
    assert list(tests_runner.LABELS) == ["k3", "k0c3", "k0nosdma", "k0"]
    every = tests_runner.parts(list(tests_runner.LABELS), True)
    assert every == [("k3", "order_test"), ("k3", "more"), ("k0c3", "order_test"), ("k0c3", "more"),
                     ("k0nosdma", "order_test"), ("k0nosdma", "more"), ("k0nosdma", "reduce_log"),
                     ("k0", "order_test"), ("k0", "more")]
    for labels in (["k0", "k3"], ["k0", "k0nosdma", "k0c3", "k3"], ["k0nosdma", "k0"]):
        for log in (False, True):
            got = tests_runner.parts(labels, log)
            assert [label for label, _ in got[-2:]] == ["k0", "k0"] and got[-2:] == every[-2:], (labels, log)
            assert sum(label == "k0" for label, _ in got) == 2 and (("k0nosdma", "reduce_log") in got) == log
    assert tests_runner.parts(["k0", "k3"], True) == [("k3", "order_test"), ("k3", "more"),
                                                       ("k0nosdma", "reduce_log"), ("k0", "order_test"), ("k0", "more")]
    assert tests_runner.parts(["k3"], False) == [("k3", "order_test"), ("k3", "more")]


def test_the_order_tests_run_each_setting_in_turn_and_stop_at_a_fault(tmp_path, tests_runner, verdict, monkeypatch,
                                                                      stopped_run):
    """Each setting's two programs in turn, each in a process of its own
    with the setting's variables and none of the others (the caller's
    AMD_SERIALIZE_COPY and AMD_LOG_LEVEL not inherited); OPEN while they
    run, and LEG_OPEN naming the test in the run's folder, the machine
    held awake. Ends:
    - all run: the verdict, PASS here (0), with the test's start and end,
      OPEN and LEG_OPEN removed;
    - a fault (5), FAULT naming the program and its end, its text added to
      the run's LAUNCH_WAIT, no later program run: a failed program, a cut,
      a display reset or a reset count that could not be read (asked
      strictly), a start of the display driver, each read after a stop for
      the user's programs too; a stop past half the program's cut;
    - a driver count that could not be read is no start;
    - stopped for the user's programs with none of those, or a program that
      could not run (3): exit 2, no FAULT.
    --log-reduce runs the reduction once more under the API log and counts
    its fills."""
    from scripts.local_machine import RESET_CHECK_TIMED_OUT
    from scripts.teach_legs_local import LAUNCH_WAIT, LEG_OPEN
    events = []
    quiet(tests_runner, monkeypatch, events)
    monkeypatch.setenv("AMD_SERIALIZE_COPY", "3")
    monkeypatch.setenv("AMD_LOG_LEVEL", "4")
    good = _records(tmp_path / "made", verdict)

    def fake(end=None, at=None, log=False):
        def run_one(out, name, cmd, env, poll):
            label = cmd[cmd.index("--label") + 1]
            program = "order_test" if name == label else name.split(".", 1)[1]
            marker = stopped_run / LEG_OPEN
            written = {n for n, _, _ in listing(stopped_run)} - {n for n, _, _ in before}
            events.append((name, cmd, {k: env.get(k) for k in tests_runner.SETTINGS if env.get(k)},
                           (out / "OPEN").exists() and marker.exists() and written == {LEG_OPEN}
                           and f"out {out})" in marker.read_text(encoding="utf-8")))
            if program == "reduce_log":
                (out / "reduce_api.log_123").write_text(
                    ":3: :0 : 5 us:  \x1b[32m hipMemsetAsync ( 0000000400000000, 0, 32, char array:<null> ) "
                    "\x1b[0m\n:3: :0 : 6 us:  hipMemsetAsync: Returned hipSuccess : \n", encoding="utf-8")
            else:
                src = verdict.record_path(good, label, program)
                Path(cmd[cmd.index("--out") + 1]).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            if name == at:
                return {"exit": None if end in ("cut", "stopped", "late") else end,
                        "seconds": tests_runner.CUT_MIN * 30.0 if end == "late" else 1.0,
                        "stopped": "a game" if end in ("stopped", "late") else None, "cut": end == "cut"}
            return {"exit": 0, "seconds": 1.0, "stopped": None, "cut": False}
        return run_one
    args = ["--run", str(stopped_run), "--stop-prefix", "pause E", "--pinned-root", str(tmp_path / "worktrees")]
    before = listing(stopped_run)
    t0 = time.time()
    read = []
    assert tests_runner.main(args + ["--out", str(tmp_path / "all"), "--log-reduce"], runner=fake(),
                             resets=lambda t0, strict=False: 0, starts=lambda t0: 0,
                             drivers=lambda: read.append(len(events)) or DRIVERS) == 0
    assert events[0] == "awake"
    names = [e[0] for e in events[1:]]
    assert names == ["k3", "k3.more", "k0c3", "k0c3.more", "k0nosdma", "k0nosdma.more", "k0nosdma.reduce_log",
                     "k0", "k0.more"]
    assert read == [0, len(events)]                     # before anything (the hold awake too), and after the last
    settings = {e[0]: e[2] for e in events[1:]}
    assert settings["k3"] == {"AMD_SERIALIZE_KERNEL": "3"} and settings["k0c3.more"] == {"AMD_SERIALIZE_COPY": "3"}
    assert settings["k0nosdma"] == {"PAL_DISABLE_SDMA": "1"} and settings["k0.more"] == {}
    assert settings["k0nosdma.reduce_log"] == {"PAL_DISABLE_SDMA": "1", "AMD_LOG_LEVEL": "3", "AMD_LOG_MASK": "1",
                                               "AMD_LOG_LEVEL_FILE": str(tmp_path / "all" / "reduce_api.log")}
    assert all(e[3] for e in events[1:])
    assert [e[0] for e in events[1:] if "--only" in e[1]] == ["k0nosdma.reduce_log"]
    assert events[7][1][-2:] == ["--only", "reduce"] and events[-1][2] == {} and events[-2][2] == {}   # k0's: last
    assert not (tmp_path / "all" / "OPEN").exists() and not (tmp_path / "all" / "FAULT").exists()
    done = json.loads((tmp_path / "all" / "verdict.json").read_text(encoding="utf-8"))
    assert done["verdict"] == "PASS" and done["reduce_fills_shown"] == "shown"
    assert t0 <= done["began"] <= done["ended"] <= time.time() and listing(stopped_run) == before
    assert done["display_drivers_began"] == done["display_drivers"] == DRIVERS

    cases = [  # (the end, the program it ends, resets, starts, exit, a fault)
        (1, "k0c3.more", 0, 0, 5, True), ("cut", "k3", 0, 0, 5, True), (0, "k0", 1, 0, 5, True),
        (0, "k3", RESET_CHECK_TIMED_OUT, 0, 5, True), (0, "k0nosdma", 0, 1, 5, True),
        ("stopped", "k0c3", 0, 0, 2, False), (3, "k0nosdma.more", 0, 0, 2, False), (0, "k3", 0, -1, 0, False),
        ("stopped", "k0", 1, 0, 5, True), ("stopped", "k3.more", 0, 1, 5, True), ("late", "k0nosdma", 0, 0, 5, True)]
    for n, (end, at, resets, starts, want, fault) in enumerate(cases):
        del events[:]
        asked = []
        out = tmp_path / f"end{n}"

        def reset_reading(t0, strict=False, v=resets, at=at):
            asked.append(strict)
            return v if events[-1][0] == at else 0

        def start_reading(t0, v=starts, at=at):
            return v if events[-1][0] == at else 0
        assert tests_runner.main(args + ["--out", str(out)], runner=fake(end, at), resets=reset_reading,
                                 starts=start_reading, drivers=lambda: DRIVERS) == want, n
        assert all(asked) and not (out / "OPEN").exists() and (out / "FAULT").exists() == fault, n
        if want != 0:
            assert events[-1][0] == at, n                             # nothing after it
        if fault:
            text = (out / "FAULT").read_text(encoding="utf-8")
            assert at in text and str(out) in text and f"display resets {resets}" in text, n
            assert ("a stop (a game)" in text) == (end in ("stopped", "late")), n
            assert ("past half its cut" in text) == (end == "late"), n
            faults_in_the_run(stopped_run, text)
        assert all(e[3] for e in events[1:]) and listing(stopped_run) == before, n
    (stopped_run / LAUNCH_WAIT).write_text("a driver update\n", encoding="utf-8")       # the test may run beside it
    del events[:]
    assert tests_runner.main(args + ["--out", str(tmp_path / "beside")], runner=fake(1, "k3"),
                             resets=lambda t0, strict=False: 0, starts=lambda t0: 0, drivers=lambda: DRIVERS) == 5
    held = (stopped_run / LAUNCH_WAIT).read_text(encoding="utf-8").splitlines()
    assert held[0] == "a driver update" and held[1] == (tmp_path / "beside" / "FAULT").read_text(
        encoding="utf-8").strip() and len(held) == 2
    (stopped_run / LAUNCH_WAIT).unlink()

    def interrupted(*a, **k):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        tests_runner.main(args + ["--out", str(tmp_path / "killed")], runner=interrupted, drivers=lambda: DRIVERS)
    assert (tmp_path / "killed" / "OPEN").exists() and (stopped_run / LEG_OPEN).exists()
    (stopped_run / LEG_OPEN).unlink()
    assert listing(stopped_run) == before


def test_the_order_test_starts_no_program_once_the_stop_or_its_leg_open_is_not_its_own(tmp_path, tests_runner,
                                                                                       monkeypatch, stopped_run):
    """Before each program the STOP file must still be the pause's and
    LEG_OPEN the test's own: else no later program runs (exit 2, not a
    fault). Its own LEG_OPEN is removed; another's is left standing, and
    the STOP file is never touched."""
    from scripts.teach_legs_local import LAUNCH_WAIT, LEG_OPEN
    events = []
    quiet(tests_runner, monkeypatch, events)
    args = ["--run", str(stopped_run), "--stop-prefix", "pause E", "--pinned-root", str(tmp_path / "worktrees")]
    for n, (change, text) in enumerate([("STOP", "a display reset during the leg to step 5000\n"),
                                        ("STOP", stop_line("pause F")), (LEG_OPEN, "2026-12-19 03:00:00\nanother\n")]):
        ran = []

        def runner(out, name, cmd, env, poll, change=change, text=text):
            ran.append(name)
            if name == "k0c3":
                (stopped_run / change).write_text(text, encoding="utf-8")
            return {"exit": 0, "seconds": 1.0, "stopped": None, "cut": False}
        out = tmp_path / f"held{n}"
        assert tests_runner.main(args + ["--out", str(out)], runner=runner, resets=lambda t0, strict=False: 0,
                                 starts=lambda t0: 0, drivers=lambda: DRIVERS) == 2, n
        assert ran == ["k3", "k3.more", "k0c3"] and not (out / "OPEN").exists() and not (out / "FAULT").exists(), n
        assert (stopped_run / change).read_text(encoding="utf-8") == text and not (stopped_run / LAUNCH_WAIT).exists()
        assert (stopped_run / LEG_OPEN).exists() == (change == LEG_OPEN), n
        (stopped_run / LEG_OPEN).unlink(missing_ok=True)
        (stopped_run / "STOP").write_text(stop_line("pause E"), encoding="utf-8")


def test_a_setting_inherits_none_of_the_others(tests_runner):
    env = tests_runner.label_env("k0nosdma", {"AMD_SERIALIZE_KERNEL": "3", "AMD_LOG_LEVEL": "3", "PATH": "x",
                                              "HIP_VISIBLE_DEVICES": "1"})
    assert env == {"PATH": "x", "HIP_VISIBLE_DEVICES": "1", "PAL_DISABLE_SDMA": "1"}
    assert tests_runner.label_env("k0", {"PAL_DISABLE_SDMA": "1"}) == {}


def test_the_fills_are_counted_from_the_runtimes_api_log(tmp_path, tests_runner):
    lines = [":3: :0 : 1 us:  \x1b[32m hipMemsetAsync ( 0000000400000000, 0, 32, char array:<null> ) \x1b[0m",
             ":3: :0 : 2 us:  hipMemsetAsync: Returned hipSuccess : ",
             ":3: :0 : 3 us:  \x1b[32m hipMemsetAsync ( 0000000400000000, 0, 128, char array:<null> ) \x1b[0m",
             ":3: :0 : 4 us:  \x1b[32m hipMemcpyAsync ( 0000000400000000, 0000000500000000, 32, hipMemcpyDeviceToDevice"
             ", char array:<null> ) \x1b[0m",
             "9 us: [pid:7 tid:0x1a] hipMemsetAsync ( 0x400, 0, 32, stream:<null> )"]
    (tmp_path / "reduce_api.log_77").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert tests_runner.memsets_by_size(tmp_path, "reduce_api.log") == {"128": 1, "32": 2}


def test_the_checks_count_the_runs_programs_and_each_other_as_alive(monkeypatch):
    """Pause A's list of the run's programs (a match's children and the
    simple loop among them) and this folder's own card checks: none may be
    alive when a check starts, so that one job is on the card at a time.
    The markers in the run's folder are the legs' own, and a stop is read
    as an ordinary one only before half the process's cut."""
    from scripts import teach_legs_local as tl
    marks = load("check_marks")
    asked = []
    monkeypatch.setattr(marks._pause_a, "tools_alive", lambda names: asked.append(names) or ["pid 7: speed_check.py"])
    assert marks.tools_alive() == ["pid 7: speed_check.py"] and len(asked) == 1
    for name in ("pg_teach", "teach_legs_local", "chain_20261207", "match_local", "run_elo_batch",
                 "eval_inference_server", "elo_eval_game", "simple_loop_local", "pg_game_pass", "run_pause_",
                 "card_probe", "one_group_old_new", "run_order_tests", "order_test_more", "speed_check"):
        assert name in asked[0], name
    for runner in ("run_pause_a.py", "run_pause_c.py", "run_pause_d.py", "run_pause_e.py", "run_pause_f.py"):
        assert any(name in f"python {runner} --check-relaunch" for name in asked[0]), runner
    assert (marks.LEG_OPEN, marks.LAUNCH_WAIT) == (tl.LEG_OPEN, tl.LAUNCH_WAIT)
    assert marks.suspect_stop(450.0, 15.0) and not marks.suspect_stop(449.0, 15.0)
