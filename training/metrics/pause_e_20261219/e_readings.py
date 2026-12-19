"""e_readings.py: how pause E's runner reads the order test's end (README.md,
"How the runner reads the order test's ends"), what it reads of the run's
folder around it, and what it writes at its end: results.json and
summary.txt, with what the session does next. Torch-free; it reads files,
and writes only in the pause's own folder.

The order test is training/metrics/no_drain_20261219/run_order_tests.py on
exp/no-drain-mode at 51280120 (its README there, "Running them"). Its ends,
as its code stands at that commit (`main`, and check_marks.py), which this
module reads:
- exit 2 before anything on the card: "not started: <why>" (a refusal, the
  display driver unread among them, line 229, or LEG_OPEN not written,
  line 248) or "not started, the card is the user's (<why>)" (line 237);
- while its programs run, OPEN stands in its folder and its own LEG_OPEN
  in the run's, created only under the pause's STOP and where none stands
  (check_marks.open_marks), its second line naming the test and its folder
  (LEG_WHAT, line 244);
- exit 5, a fault: its FAULT in its folder, the same text appended to the
  run's LAUNCH_WAIT, then OPEN and its own LEG_OPEN removed
  (check_marks.fault_marks; lines 276 to 290);
- exit 2, an ordinary stop, its OPEN removed and its own LEG_OPEN too
  (check_marks.close_marks; another's is left standing): "<stem>: stopped
  (<why>) (<stem>.log)" for the user's programs, "<stem>: not run
  (<stem>.log)" for a program that could not run (lines 291 to 294), and
  "stopped before <stem>: <why>" when the run's STOP or its own LEG_OPEN
  changed under it (line 255);
- otherwise both markers removed, verdict.json written with
  order_verdict.py's verdict, its start and end and the display driver
  before and after, and exit 0 when it reads PASS, 1 for another verdict
  (lines 295 to 302). An error of its own, a traceback, is Python's exit 1
  too: an exit 1 is read as a verdict only with one in verdict.json.
A test killed leaves OPEN in its folder and its LEG_OPEN in the run's.

The runner reads the ends every part shares before these (a display reset
or a start of the driver, a HIP error's text in a log, a process left
alive, a crash's status, a cut at the runner's bound, the runner's ABORT).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

from training.metrics.pause_c_20261219.readings import load_json, text
from training.metrics.pause_d_20261219.d_readings import last_lines

PAUSE_STOP_PREFIX = "pause E"            # how the run's session's STOP file begins (README.md, "Running it")
OPEN, FAULT = "OPEN", "FAULT"            # pause C's names, which the order test's check_marks.py uses too
NOT_ORDINARY = "NOT_ORDINARY"
# The legs' markers in the run's folder (scripts/teach_legs_local.py, LAUNCH_WAIT and LEG_OPEN), which the order
# test writes too (check_marks.py imports them from there).
LAUNCH_WAIT, LEG_OPEN = "LAUNCH_WAIT", "LEG_OPEN"
ORDER = "order"                          # the order test's folder in the pause's: its own --out
# The second line of the order test's LEG_OPEN (run_order_tests.py line 244), its folder captured.
LEG_WHAT = re.compile(r"the extended order test \(training/metrics/no_drain_20261219/run_order_tests\.py, "
                      r"out (?P<out>.+)\)")
# order_verdict.py's words: a verdict by the rule, and one that says the rule could not be read on what ran.
VERDICTS = ("PASS", "NOT INFORMATIVE", "FAIL")
INCOMPLETE = "INCOMPLETE"
# The order test's lines for its exit 2 (module docstring).
THEIRS = re.compile(r"^(not started, the card is the user's|\S+: stopped \()")
STOPPED_BEFORE = "stopped before "
VERDICT_KEYS = ("held", "problems", "P1_k0nosdma_wrong", "P2_k0_case_wrong", "P3_k0_wrong", "P4_wrong",
                "k0_reads_predicted_wrong", "k0_reads_others_wrong", "reduce_fills_shown", "speed",
                "bar_for_pause_f", "began", "ended", "display_drivers_began", "display_drivers")
MODE = "k0nosdma"                        # the copies-in-queue mode's setting in the order test
F_BYTES = 16 << 20                       # the run session's bar for pause F: this copy under its bar each way


def marker_text(path: Path, n: int = 300, flat: bool = True) -> str:
    """A marker's text, stripped, its lines joined by ", " when `flat`, cut
    to `n` characters; "" when it cannot be read."""
    body = text(path).strip()
    return (body.replace("\n", ", ") if flat else body)[:n]


def marker(d: Path, name: str) -> Optional[str]:
    """The text of the marker `name` when it stands in the folder `d`,
    "(empty)" for an empty one; else None."""
    return (text(d / name).strip() or "(empty)") if (d / name).is_file() else None


def stop_is_the_pauses(stop: Optional[str]) -> bool:
    """Whether a STOP file's text is pause E's: it begins with
    PAUSE_STOP_PREFIX, followed by its end or by anything but a letter or a
    digit ("pause E, 2026-12-20: ..." is; pause D's, departure 13's or a
    fault's is not)."""
    if stop is None or not stop.startswith(PAUSE_STOP_PREFIX):
        return False
    rest = stop[len(PAUSE_STOP_PREFIX):]
    return not rest or not rest[0].isalnum()


def is_order_leg_open(leg_text: str, order_dir: Path) -> bool:
    """Whether a LEG_OPEN's text is the order test's own, written for the
    folder `order_dir` (LEG_WHAT on its second line)."""
    lines = leg_text.splitlines()
    m = LEG_WHAT.fullmatch(lines[1].strip()) if len(lines) > 1 else None
    return bool(m) and Path(m.group("out")) == Path(order_dir)


def _read(path: Path) -> Optional[str]:
    try:
        return path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return None


def run_folder(run: Path) -> Dict:
    """The run's folder as the order test may change it: its STOP's text
    (a byte-order mark taken off, stripped), and LAUNCH_WAIT's and
    LEG_OPEN's whole texts, each None when it does not stand."""
    stop = _read(Path(run) / "STOP")
    return {"stop": None if stop is None else stop.lstrip("\ufeff").strip(),
            "launch_wait": _read(Path(run) / LAUNCH_WAIT), "leg_open": _read(Path(run) / LEG_OPEN)}


def run_folder_after(run: Path, order_dir: Path, before: Dict) -> Dict:
    """The run's folder after the order test, against `before` (`run_folder`
    as it began): `run_folder`'s fields, and
    - leg_open_own: whether a LEG_OPEN that stands is the order test's own
      (an end of its programs that no runner read), None when none stands;
    - launch_wait_added: what LAUNCH_WAIT gained while it ran, and
      launch_wait_is_its_fault, whether that is the order test's FAULT's
      text (check_marks.fault_marks writes the two alike);
    - not_ordinary: what changed there by another hand than the order
      test's: a LEG_OPEN that is not its own, LAUNCH_WAIT written or changed
      otherwise than as its FAULT, the STOP changed. Each means something of
      the run may have run beside the pause (README.md, "Stops")."""
    now = run_folder(run)
    its_fault = marker(Path(order_dir), FAULT)
    out: Dict = {**now, "leg_open_own": None, "launch_wait_added": None, "launch_wait_is_its_fault": None,
                 "not_ordinary": []}
    flat = (lambda s: s.strip().replace("\n", ", ")[:300])
    if now["leg_open"] is not None:
        out["leg_open_own"] = is_order_leg_open(now["leg_open"], order_dir)
        if not out["leg_open_own"] and now["leg_open"] != before.get("leg_open"):
            out["not_ordinary"].append(f"a {LEG_OPEN} that is not the order test's stands in {run} after it "
                                       f"({flat(now['leg_open'])}): something of the run wrote it while the pause ran")
    was = before.get("launch_wait")
    if now["launch_wait"] != was:
        if now["launch_wait"] is None:
            out["not_ordinary"].append(f"{LAUNCH_WAIT}, which stood in {run} as the order test began, was removed "
                                       f"while it ran")
        else:
            grew = was is not None and now["launch_wait"].startswith(was)
            added = now["launch_wait"][len(was):] if grew else now["launch_wait"]
            out["launch_wait_added"] = added
            out["launch_wait_is_its_fault"] = (was is None or grew) and its_fault is not None \
                and added.strip() == its_fault
            if not out["launch_wait_is_its_fault"]:
                out["not_ordinary"].append(f"{LAUNCH_WAIT} in {run} was written while the pause ran, and not as the "
                                           f"order test's FAULT ({flat(added)})")
    if now["stop"] != before.get("stop"):
        out["not_ordinary"].append(f"the run's STOP changed while the order test ran (as it began: "
                                   f"{before.get('stop')!r}; after it: {now['stop']!r}): the run may have started "
                                   f"beside the pause")
    return out


def read_order(d: Path, rc: Optional[int], part: Dict, after: Dict) -> Dict:
    """The order test's reading in its --out `d` and its verdict by its own
    exits and markers (module docstring), its console being
    <d.parent>/<d.name>.log, `after` the run's folder after it
    (`run_folder_after`). In order:
    - its FAULT standing, or its exit 5: FAULT, with FAULT's text and
      whether the run's LAUNCH_WAIT holds it;
    - its OPEN left standing (the test has ended): FAULT, an end of its
      programs it did not read;
    - its own LEG_OPEN left standing in the run's folder: FAULT, the same
      seen from the run's side;
    - exit 0 with PASS in verdict.json, exit 1 with NOT INFORMATIVE, FAIL or
      INCOMPLETE: that verdict;
    - exit 2: STOPPED when its console says the user's programs held the
      card (THEIRS), or that it stopped before a program because the run's
      folder changed (STOPPED_BEFORE, also not ordinary); else NOT RUN (a
      refusal, or a program that could not run);
    - anything else, 0 or 1 without its verdict among them (an exit 1 with
      no verdict.json is a traceback): FAULT, an end none of its own.
    A FAIL whose P4 did not hold carries `not_ordinary`: under k0c3 alone
    (the run's own mode), LAUNCH_WAIT before the teaching goes on, which
    makes every leg wait at each launch (k3, which read right); under k3,
    every launch waited for, no mode has read right, LAUNCH_WAIT's relaunch
    would run in that one, and `no_mode_read_right` is set: --check-relaunch
    holds the relaunch whatever the run's folder holds, and the run session
    decides (README.md, "What the session does with each outcome")."""
    v = load_json(d / "verdict.json")
    v = v if isinstance(v, dict) else {}
    word = v.get("verdict")
    console = d.parent / f"{d.name}.log"
    labels = load_json(d / "labels.json")
    out: Dict = {k: v.get(k) for k in VERDICT_KEYS}
    out.update({"order_verdict": word, "its_open_left": (d / OPEN).is_file(), "its_fault": marker(d, FAULT),
                "its_leg_open_left": bool(after.get("leg_open_own")),
                # labels.json: each program's exit, seconds, cut, stop, display resets and starts of the driver.
                "programs": labels if isinstance(labels, dict) and labels else None})

    def verdict(word_: str, why: str) -> Dict:
        out.update(verdict=word_, why=why)
        return out

    if out["its_fault"] or rc == 5:
        written = ("its text appended to the run's LAUNCH_WAIT" if after.get("launch_wait_is_its_fault") else
                   "the run's LAUNCH_WAIT does not hold its text: the session writes it (--check-relaunch prints it)")
        return verdict("FAULT", f"its own fault (exit {rc}; {written}): {out['its_fault'] or last_lines(console)}")
    if out["its_open_left"]:
        return verdict("FAULT", f"its OPEN stands after its end (exit {rc}): its programs ended without the test "
                                f"reading their end ({marker(d, OPEN)[:200]})")
    if out["its_leg_open_left"]:
        return verdict("FAULT", f"its own {LEG_OPEN} stands in the run's folder after its end (exit {rc}): an end "
                                f"of its programs no runner read")
    if (rc, word) == (0, "PASS") or (rc == 1 and word in VERDICTS[1:]):
        held = v.get("held") or {}
        if word == "FAIL" and held.get("P4") is False:
            if wrong_under(v, "k0c3") and not wrong_under(v, "k3"):
                out["not_ordinary"] = (f"the order test read FAIL with a wrong reading under k0c3, the run's own mode, "
                                       f"and none under k3 ({v.get('P4_wrong')}): LAUNCH_WAIT before the teaching goes "
                                       f"on (every leg then waits at each launch, k3), the cause found before k0c3 is "
                                       f"trusted again")
            else:                             # k3 wrong, or the readings unread: not taken for k0c3's alone
                out["no_mode_read_right"] = True
                out["not_ordinary"] = (f"the order test read FAIL with a wrong reading under k3, every launch waited "
                                       f"for ({v.get('P4_wrong')}): no mode has read right, and the relaunch LAUNCH_WAIT "
                                       f"brings would run in that one. Relaunch nothing until the run session decides "
                                       f"(--check-relaunch holds it whatever the run's folder holds)")
        return verdict(word, f"P1 to P4: {held}")
    if rc == 1 and word == INCOMPLETE:
        return verdict(INCOMPLETE, f"the rule was not read on what ran: {'; '.join(v.get('problems') or [])[:400]}")
    if rc == 2:
        lines = text(console).splitlines()
        before = next((x for x in lines if x.startswith(STOPPED_BEFORE)), None)
        if before is not None:
            out["not_ordinary"] = (f"the order test stopped before a program because the run's folder changed under "
                                   f"the pause ({before[:300]})")
            return verdict("STOPPED", f"it stopped before a program, the run's folder changed: {before[:300]}")
        if any(THEIRS.match(x) for x in lines):
            return verdict("STOPPED", f"it stopped, or did not start, because the card is the user's: "
                                      f"{last_lines(console)}")
        return verdict("NOT RUN", last_lines(console))
    return verdict("FAULT", f"it ended rc={rc} with {('verdict ' + repr(word)) if word else 'no verdict.json'}, none "
                            f"of its own ends (note 3's README, 'After a fault'): {last_lines(console)}")


def wrong_under(v: Dict, label: str) -> bool:
    """Whether P4's readings under `label` (k3 or k0c3: order_verdict.py's
    P4_wrong, "<label> <program>": {case: count}) read wrong anywhere."""
    return any(bad for name, bad in (v.get("P4_wrong") or {}).items() if str(name).split(" ")[0] == label)


def size_name(nbytes) -> str:
    n = int(nbytes)
    return f"{n >> 20} MiB" if n >= 1 << 20 and n % (1 << 20) == 0 else f"{n >> 10} KiB" if n % 1024 == 0 else f"{n} B"


def _ms(x) -> str:
    return f"{x:.2f}" if isinstance(x, (int, float)) else "none"


def copy_times(p: Dict) -> List[str]:
    """Each size's copies under the mode (MODE): each way's mean and slowest
    time and its warm-up, or its skip or its cut by the order test's guard
    (order_test_more.py, SKIP_MS)."""
    rows = (p.get("speed") or {}).get(MODE) or {}
    out = []
    for size in sorted(rows, key=int):
        r = rows[size]
        if r.get("skipped"):
            out.append(f"{size_name(size)} not timed ({r.get('predicted_ms', 0):.0f} ms predicted from "
                       f"{size_name(r.get('from_bytes', 0))}, past {r.get('skip_ms', 0):.0f} ms)")
            continue
        line = (f"{size_name(size)}: to the card {_ms(r.get('to_card_ms'))} ms mean, {_ms(r.get('to_card_max_ms'))} "
                f"slowest; to the host {_ms(r.get('to_host_ms'))} mean, {_ms(r.get('to_host_max_ms'))} slowest "
                f"(warm-up {_ms(r.get('first_to_card_ms'))} and {_ms(r.get('first_to_host_ms'))})")
        if r.get("cut"):
            o = r.get("over") or {}
            line += f", cut at copy {o.get('copy')} {o.get('way')} ({_ms(o.get('ms'))} ms)"
        out.append(line)
    return out


def skips(p: Dict) -> List[str]:
    """Every size the order test's guard did not time or cut, under any
    setting."""
    return [f"{label} {size_name(size)} " + (f"({r.get('predicted_ms', 0):.0f} ms predicted)" if r.get("skipped") else
                                             f"(cut: a copy took {_ms((r.get('over') or {}).get('ms'))} ms)")
            for label, rows in sorted((p.get("speed") or {}).items()) for size, r in sorted((rows or {}).items(),
                                                                                         key=lambda x: int(x[0]))
            if r.get("skipped") or r.get("cut")]


def bar_met(p: Dict) -> bool:
    """The run session's bar for pause F (its rulings of 2026-12-19, 03:10,
    (c)): PASS, and the 16 MiB copy under 200 ms each way under the mode
    (order_verdict.bar_for_pause_f, read on each way's slowest copy)."""
    return p.get("verdict") == "PASS" and bool((p.get("bar_for_pause_f") or {}).get("under_the_bar"))


def next_step(p: Dict) -> str:
    """What the session does with the order test's verdict (README.md,
    "What the session does with each outcome")."""
    v = p["verdict"]
    if v == "PASS":
        return ("its result goes to the run's session, which schedules pause F (the speed check, not built yet) "
                "only on its bar: PASS, and the 16 MiB copy under 200 ms each way under k0nosdma, here "
                + ("met" if bar_met(p) else "not met"))
    if v == "FAIL":
        return ("the copies-in-queue mode ends: recorded, and not tried again without a cause found"
                + ("; and since k3 read wrong, every launch waited for, no mode has read right: relaunch nothing until "
                   "the run session decides (--check-relaunch holds it)" if p.get("no_mode_read_right") else
                   "; and since k0c3 (the run's own mode) read wrong, LAUNCH_WAIT before the teaching goes on"
                   if p.get("not_ordinary") else ""))
    return {"NOT INFORMATIVE": "the mode waits for a run that informs (P2: the test did not see the overtaking under "
                               "k0 on this driver); pause F is not scheduled on it",
            INCOMPLETE: "its problems (order/verdict.json) are read, then it runs again in a later pause",
            "NOT RUN": "run again in a later pause, once its end (order.log, order/<setting>.log) is read",
            "NOT STARTED": "run in a later pause",
            "STOPPED": "run in a later pause" + (", once the change to the run's folder is explained (LAUNCH_WAIT "
                                                  "first)" if p.get("not_ordinary") else ""),
            "FAULT": "LAUNCH_WAIT in the run's folder (the order test appends its own FAULT's text there; for every "
                     "other fault the session writes it with the text --check-relaunch prints), the card checked "
                     "and the cause found; the mode is not tried again until then"}[v]


def result_lines(name: str, p: Dict) -> List[str]:
    """The order test's verdict in full: P1 to P4, the copies' time under
    the mode and the bar for pause F, any skip by its guard, the reduction's
    fills, and the display driver it ran on."""
    held = p.get("held") or {}
    wrong = {"P1": p.get("P1_k0nosdma_wrong"), "P2": p.get("P2_k0_case_wrong"), "P3": p.get("P3_k0_wrong"),
             "P4": p.get("P4_wrong")}
    says = {"P1": "k0nosdma, nothing wrong", "P2": "k0's late temporary copy with an event wrong at least once",
            "P3": "k0's fills, copies, clones and sums, nothing wrong", "P4": "k3 and k0c3, nothing wrong"}
    lines = [f"  {name}: " + "; ".join(f"{k} ({says[k]}) {'held' if held.get(k) else 'did not hold'}"
                                        + (f", {wrong[k]} wrong" if k == "P2" else
                                           "" if held.get(k) else f": {wrong[k]}") for k in says)]
    bar = p.get("bar_for_pause_f") or {}
    lines.append(f"  {name}: the copies under {MODE}: " + ("; ".join(copy_times(p)) or "none recorded"))
    lines.append(f"  {name}: the run session's bar for pause F (PASS, and the 16 MiB copy under "
                 f"{bar.get('bar_ms', 200):.0f} ms each way under {MODE}): " + ("met" if bar_met(p) else "not met")
                 + (f" (slowest to the card {bar.get('to_card_max_ms')} ms, to the host {bar.get('to_host_max_ms')} "
                    f"ms, past the warm-up" + (f"; cut: {bar['cut']}" if bar.get("cut") else "") + ")"
                    if "to_card_max_ms" in bar else f" ({bar.get('not_timed', 'not timed')})"))
    lines.append(f"  {name}: sizes not timed or cut by the guard that keeps every copy under 200 ms, far from the "
                 f"card's 2 s (order_test_more.py, SKIP_MS): " + (", ".join(skips(p)) or "none"))
    same = p.get("display_drivers") and p.get("display_drivers") == p.get("display_drivers_began")
    lines.append(f"  {name}: the reduction's fills {p.get('reduce_fills_shown')}; the display driver "
                 + ("the same before its first program and after its last" if same else
                    f"not shown the same (before {p.get('display_drivers_began')}, after {p.get('display_drivers')})"))
    return lines


def folder_lines(run: Path, after: Optional[Dict]) -> List[str]:
    """What the order test left in the run's folder."""
    if not after:
        return []
    def flat(s: str) -> str:
        return s.strip().replace("\n", ", ")[:200]
    bits = []
    if after.get("leg_open") is not None:
        whose = "the order test's own" if after.get("leg_open_own") else "not the order test's"
        bits.append(f"{LEG_OPEN} stands, {whose} ({flat(after['leg_open'])}): the legs' next start turns it into "
                    f"LAUNCH_WAIT")
    if after.get("launch_wait_added") is not None:
        whose = "the order test's FAULT" if after.get("launch_wait_is_its_fault") else "not the order test's FAULT"
        bits.append(f"{LAUNCH_WAIT} written, {whose} ({flat(after['launch_wait_added'])})")
    return [f"the run's folder after the order test: {'; '.join(bits) if bits else 'no LEG_OPEN, no LAUNCH_WAIT'}"]


def summary_lines(out: Path, r: Dict) -> List[str]:
    """summary.txt's lines: the pause's end, the probe, the order test's
    verdict in full with what the session does next, the run's folder after
    it, and whether LAUNCH_WAIT goes in the run's folder."""
    run = Path(r["run"])
    lines = [f"pause E, {r['started']} to {r['ended']}: exit {r['exit']} ({r['why']})"]
    probe = r.get("probe_before")
    if probe:
        lines.append("the card probe before the order test: " + (f"read right in {probe['seconds']} s" if probe["ok"]
                                                                 else f"did not read right: {probe['why']}"))
    for name, p in r["parts"].items():
        took = f", rc={p.get('rc')} in {p['seconds']:.0f} s" if p.get("seconds") is not None else ""
        lines.append(f"{name} ({p['branch']} at {p['commit']}{took}): {p['verdict']}: {p['why']}. "
                     f"Next: {next_step(p)}")
        if p.get("order_verdict") in VERDICTS:
            lines += result_lines(name, p)
        lines += folder_lines(run, p.get("run_folder_after"))
    marks = [str(m.relative_to(out)) for m in (out / FAULT, out / NOT_ORDINARY, out / OPEN, out / ORDER / OPEN,
                                               out / ORDER / FAULT) if m.is_file()]
    if (run / LAUNCH_WAIT).is_file():
        lines.append(f"LAUNCH_WAIT stands in {run}: the relaunch will be serialized, and removing it is the run "
                     f"session's once its cause is found and recorded"
                     + (f" (also standing in {out}: {', '.join(marks)})" if marks else ""))
    elif marks:
        lines.append(f"LAUNCH_WAIT before the teaching goes on: {', '.join(marks)} in {out} (--check-relaunch prints "
                     f"its text)")
    else:
        lines.append("Nothing of this pause asks for LAUNCH_WAIT (--check-relaunch, with its probe, before the STOP "
                     "file goes)")
    return lines


def write(out: Path, results: Dict) -> List[str]:
    """results.json and summary.txt in `out`; summary.txt's lines."""
    (out / "results.json").write_text(json.dumps(results, indent=1, default=str) + "\n", encoding="utf-8")
    lines = summary_lines(out, results)
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines
