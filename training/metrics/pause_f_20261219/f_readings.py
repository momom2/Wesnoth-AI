"""f_readings.py: how pause F's runner reads the speed check's end (README.md,
"How the runner reads the speed check's ends"), what it reads of the run's
folder around it, the takes the check recorded on any end, and what it
writes at its end: results.json and summary.txt, with what the session does
next. Torch-free; it reads files, and writes only in the pause's own folder.

The speed check is training/metrics/no_drain_20261219/speed_check.py on
exp/no-drain-mode at 73269ce1 (note 3's README there, "The speed check" and
"Running them"). Its ends, as its code stands at that commit (`main`,
`fault`, `_closed`, and check_marks.py), which this module reads:
- exit 2 before anything on the card: "not started: <why>" (a refusal,
  line 386: its gate among them, the order test not PASS on this driver, a
  start of the display driver since its end, its 16 MiB copy not under the
  bar, LAUNCH_WAIT standing), "not started, the card is the user's (<why>)"
  (line 394), or "not started: <why>" when its LEG_OPEN could not be
  created (line 403);
- while its takes run, OPEN stands in its folder and its own LEG_OPEN in
  the run's (check_marks.open_marks, called at line 399), its second line
  naming the check and its folder (LEG_WHAT);
- exit 5, a fault (`fault`, lines 320 to 327, called at line 429): a take
  that failed or was cut, a display reset or a start of the display driver
  read after a take, or a stop for the user's programs past half a take's
  cut (`suspect_stop`, lines 427 and 428); its FAULT in its folder, the
  same text appended to the run's LAUNCH_WAIT, then its OPEN and its own
  LEG_OPEN removed;
- exit 2 after its marks, its OPEN and its own LEG_OPEN removed (`_closed`,
  lines 330 to 335; another's is left standing): "stopped before take <n>:
  <why>" when the run's STOP or its LEG_OPEN changed under it (line 412),
  "stopped at take <n> (<why>)" for the user's programs (line 433), "take
  <n> (<way>) was not run (takes.log)" for a take that refused (line 435);
- exit 0: result.json written with speed_rule.py's decision and the takes
  (line 446), its OPEN and its own LEG_OPEN removed (line 450).
An error of its own after its marks (a traceback, Python's exit 1) leaves
its OPEN and its LEG_OPEN standing; so does a check killed.

The runner reads the ends every part shares before these (a display reset
or a start of the driver, a HIP error's text in a log, a process left
alive, a crash's status, a cut at the runner's bound, the runner's ABORT).

Whatever the end, the takes the check recorded (takes.jsonl, one row a
take, written at the take's end) are read into results.json (`read_takes`):
informative, they decide nothing on an end without a decision. One reading
of them is not ordinary: the old takes, the run's own mode, not repeating
their loss and sums to the bit, which they repeated in pauses C and D.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from training.metrics.pause_c_20261219.readings import load_json, text
from training.metrics.pause_d_20261219.d_readings import last_lines
from training.metrics.pause_e_20261219.e_readings import (FAULT, LAUNCH_WAIT, LEG_OPEN, NOT_ORDINARY, OPEN, marker,
                                                          marker_text, run_folder)

PAUSE_STOP_PREFIX = "pause F"            # how the run's session's STOP file begins (README.md, "Running it")
SPEED = "speed"                          # the speed check's folder in the pause's: its own --out
TOOL = "training/metrics/no_drain_20261219/speed_check.py"
# The second line of the speed check's LEG_OPEN (speed_check.py line 399, check_marks.open_marks), its folder captured.
LEG_WHAT = re.compile(r"the copies-in-queue speed check \(training/metrics/no_drain_20261219/speed_check\.py, "
                      r"out (?P<out>.+)\)")
# speed_rule.py's decisions (`decide`), and the takes' order (ORDER) and each way's runtime settings (speed_check.py's
# ENV, line 104: scripts/local_machine.py's COPIES_WAIT_ENV and COPIES_IN_QUEUE_ENV at 73269ce1).
DECISIONS = ("ADOPT", "OPEN", "DO NOT ADOPT")
ORDER = ("old", "new", "new", "old", "old", "new")
WAYS = {"old": {"AMD_SERIALIZE_COPY": "3"}, "new": {"PAL_DISABLE_SDMA": "1"}}
# The speed check's lines for its exit 2 (module docstring): the user's programs, and the run's folder changed.
THEIRS = re.compile(r"^(not started, the card is the user's \(|stopped at take \d+ \()")
STOPPED_BEFORE = re.compile(r"^stopped before take \d+: ")
# What the part's record keeps of speed_rule.decide's result (`decision`), and its answers it puts beside it, which
# what the session does next reads (`next_step`).
DECISION_KEYS = ("decision", "exact", "acts", "speed", "loss_and_sums_the_same", "differ_where_the_old_way_repeats",
                 "past_the_old_ways_spread", "not_repeated_by_the_old_way", "differ_in_any_take",
                 "copy_engine_busy_pct", "shared_rise_mb", "old_take_spilled", "seconds", "seconds_old",
                 "seconds_new", "seconds_within_a_way", "time_saved", "min_gain", "parts")
ANSWERS = ("exact", "acts", "speed", "old_take_spilled")
# What results.json keeps of each take's row (speed_check.py, `worker`, lines 239 to 248).
TAKE_KEYS = ("take", "way", "settings", "reads_wait", "state_step", "chunk", "group", "game_sides", "decisions",
             "time_steps", "seconds", "gradient_s", "reads_s", "writes_s", "warm_up_s", "replay_seconds", "loss_hex",
             "sums_hex", "finite", "others_mb", "time")
# A start of the display driver named in a fault's text: the runner's own readings (pause C's card_history, pause D's
# card_events_now: "<n> start(s) of the display driver"), or the speed check's FAULT ("display driver starts <n>", a
# count of -1 there being no start: its `main`, line 428).
DRIVER_STARTED = re.compile(r"(?<![-\d])[1-9]\d* start\(s\) of the display driver|display driver starts [1-9]")


def stop_is_the_pauses(stop: Optional[str]) -> bool:
    """Whether a STOP file's text is pause F's: it begins with
    PAUSE_STOP_PREFIX, followed by its end or by anything but a letter or a
    digit ("pause F, 2026-12-19: ..." is; pause E's, departure 13's or a
    fault's is not), as check_marks.stop_refusal reads it for the speed
    check."""
    if stop is None or not stop.startswith(PAUSE_STOP_PREFIX):
        return False
    rest = stop[len(PAUSE_STOP_PREFIX):]
    return not rest or not rest[0].isalnum()


def is_speed_leg_open(leg_text: str, speed_dir: Path) -> bool:
    """Whether a LEG_OPEN's text is the speed check's own, written for the
    folder `speed_dir` (LEG_WHAT on its second line)."""
    lines = leg_text.splitlines()
    m = LEG_WHAT.fullmatch(lines[1].strip()) if len(lines) > 1 else None
    return bool(m) and Path(m.group("out")) == Path(speed_dir)


def run_folder_after(run: Path, speed_dir: Path, before: Dict) -> Dict:
    """The run's folder after the speed check, against `before`
    (`run_folder` as it began): `run_folder`'s fields, and
    - leg_open_own: whether a LEG_OPEN that stands is the speed check's own
      (an end of its takes that no runner read), None when none stands;
    - launch_wait_added: what LAUNCH_WAIT gained while it ran, and
      launch_wait_is_its_fault, whether that is the speed check's FAULT's
      text (check_marks.fault_marks writes the two alike);
    - not_ordinary: what changed there by another hand than the speed
      check's: a LEG_OPEN that is not its own, LAUNCH_WAIT written or
      changed otherwise than as its FAULT, the STOP changed. Each means
      something of the run may have run beside the pause (README.md,
      "Stops")."""
    now = run_folder(run)
    its_fault = marker(Path(speed_dir), FAULT)
    out: Dict = {**now, "leg_open_own": None, "launch_wait_added": None, "launch_wait_is_its_fault": None,
                 "not_ordinary": []}
    flat = (lambda s: s.strip().replace("\n", ", ")[:300])
    if now["leg_open"] is not None:
        out["leg_open_own"] = is_speed_leg_open(now["leg_open"], speed_dir)
        if not out["leg_open_own"] and now["leg_open"] != before.get("leg_open"):
            out["not_ordinary"].append(f"a {LEG_OPEN} that is not the speed check's stands in {run} after it "
                                       f"({flat(now['leg_open'])}): something of the run wrote it while the pause ran")
    was = before.get("launch_wait")
    if now["launch_wait"] != was:
        if now["launch_wait"] is None:
            out["not_ordinary"].append(f"{LAUNCH_WAIT}, which stood in {run} as the speed check began, was removed "
                                       f"while it ran")
        else:
            grew = was is not None and now["launch_wait"].startswith(was)
            added = now["launch_wait"][len(was):] if grew else now["launch_wait"]
            out["launch_wait_added"] = added
            out["launch_wait_is_its_fault"] = (was is None or grew) and its_fault is not None \
                and added.strip() == its_fault
            if not out["launch_wait_is_its_fault"]:
                out["not_ordinary"].append(f"{LAUNCH_WAIT} in {run} was written while the pause ran, and not as the "
                                           f"speed check's FAULT ({flat(added)})")
    if now["stop"] != before.get("stop"):
        out["not_ordinary"].append(f"the run's STOP changed while the speed check ran (as it began: "
                                   f"{before.get('stop')!r}; after it: {now['stop']!r}): the run may have started "
                                   f"beside the pause")
    return out


def read_speed(d: Path, rc: Optional[int], part: Dict, after: Dict) -> Dict:
    """The speed check's reading in its --out `d` and its verdict by its own
    exits and markers (module docstring), its console being
    <d.parent>/<d.name>.log, `after` the run's folder after it
    (`run_folder_after`). In order:
    - its FAULT standing, or its exit 5: FAULT, with FAULT's text and
      whether the run's LAUNCH_WAIT holds it;
    - its OPEN left standing (the check has ended): FAULT, an end of its
      takes it did not read;
    - its own LEG_OPEN left standing in the run's folder: FAULT, the same
      seen from the run's side;
    - exit 0 with ADOPT, OPEN or DO NOT ADOPT in result.json: that decision;
    - exit 2 with no result.json: STOPPED when its console says that it
      stopped before a take because the run's folder changed
      (STOPPED_BEFORE, also not ordinary), or that the user's programs held
      the card (THEIRS); else NOT RUN (a refusal, its gate among them, or a
      take that refused);
    - anything else, exit 0 without a decision among them, an exit 1 (a
      traceback), an exit 2 beside result.json (which it writes only before
      its exit 0): FAULT, an end none of its own (note 3's README, "After a
      fault")."""
    r = load_json(d / "result.json")
    r = r if isinstance(r, dict) else {}
    dec = r.get("decision") if isinstance(r.get("decision"), dict) else {}
    word = dec.get("decision")
    console = d.parent / f"{d.name}.log"
    # The decision whole under its own key (its "seconds" are each way's, not the part's), its answers beside it.
    out: Dict = {"decision": {k: dec.get(k) for k in DECISION_KEYS} if dec else None,
                 **{k: dec.get(k) for k in ANSWERS}}
    out.update({"speed_decision": word, "its_open_left": (d / OPEN).is_file(), "its_fault": marker(d, FAULT),
                "its_leg_open_left": bool(after.get("leg_open_own"))})

    def verdict(word_: str, why: str) -> Dict:
        out.update(verdict=word_, why=why)
        return out

    if out["its_fault"] or rc == 5:
        written = ("its text appended to the run's LAUNCH_WAIT" if after.get("launch_wait_is_its_fault") else
                   "the run's LAUNCH_WAIT does not hold its text: the session writes it (--check-relaunch prints it)")
        return verdict("FAULT", f"its own fault (exit {rc}; {written}): {out['its_fault'] or last_lines(console)}")
    if out["its_open_left"]:
        return verdict("FAULT", f"its OPEN stands after its end (exit {rc}): its takes ended without the check "
                                f"reading their end ({marker(d, OPEN)[:200]})")
    if out["its_leg_open_left"]:
        return verdict("FAULT", f"its own {LEG_OPEN} stands in the run's folder after its end (exit {rc}): an end "
                                f"of its takes no runner read")
    if rc == 0 and word in DECISIONS:
        return verdict(word, f"exact: {dec.get('exact')}; acts: {dec.get('acts')}; speed: {dec.get('speed')}")
    if rc == 2 and not (d / "result.json").is_file():
        lines = text(console).splitlines()
        before = next((x for x in lines if STOPPED_BEFORE.match(x)), None)
        if before is not None:
            out["not_ordinary"] = (f"the speed check stopped before a take because the run's folder changed under "
                                   f"the pause ({before[:300]})")
            return verdict("STOPPED", f"it stopped before a take, the run's folder changed: {before[:300]}")
        if any(THEIRS.match(x) for x in lines):
            return verdict("STOPPED", f"it stopped, or did not start, because the card is the user's: "
                                      f"{last_lines(console)}")
        return verdict("NOT RUN", last_lines(console))
    return verdict("FAULT", f"it ended rc={rc} with {('decision ' + repr(word)) if word else 'no decision in result.json'}"
                            f", none of its own ends (note 3's README, 'After a fault'): {last_lines(console)}")


def compact_take(row: Dict) -> Dict:
    """What results.json keeps of one take's row (TAKE_KEYS), whether it ran
    under exactly its way's settings (WAYS; the take refuses otherwise,
    speed_check.py's `settings_refusal`), and how many parameters differ in
    any bit from the first take of each way that came before it."""
    c = {k: row.get(k) for k in TAKE_KEYS}
    c["under_its_ways_settings"] = row.get("settings") == WAYS.get(row.get("way"))
    for other in ("old", "new"):
        against = row.get(f"against_the_first_{other}")
        if isinstance(against, dict):
            c[f"bits_differ_from_the_first_{other}"] = len(against.get("bits_differ") or [])
    return c


def take_rows(d: Path) -> Tuple[List[Dict], Optional[str]]:
    """The takes the speed check recorded in its folder `d` (takes.jsonl,
    one row a take, appended at the take's end), each `compact_take`; and
    why a line could not be read (the last), or None."""
    path = Path(d) / "takes.jsonl"
    if not path.is_file():
        return [], None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        return [], f"takes.jsonl: {type(e).__name__}: {e}"[:200]
    rows, bad = [], None
    for n, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as e:
            bad = f"takes.jsonl line {n}: {type(e).__name__}: {e}"[:200]
            continue
        if not isinstance(row, dict):
            bad = f"takes.jsonl line {n}: not a row"
            continue
        rows.append(compact_take(row))
    return rows, bad


def old_takes_repeat(rows: List[Dict]) -> Optional[bool]:
    """Whether the old takes among `rows` (the run's own mode: copies waited
    for, launches not) read the same loss and sums to the bit, None with
    fewer than two. In pauses C and D the old way's takes repeated them
    (pause C's README, "Result": "repeated within each way"; pause D's: "the
    same to the bit in all five takes")."""
    old = [(r.get("loss_hex"), tuple(r.get("sums_hex") or ())) for r in rows if r.get("way") == "old"]
    return None if len(old) < 2 else len(set(old)) == 1


def read_takes(res: Dict, d: Path) -> Optional[str]:
    """The takes recorded in the speed check's folder `d`, put in its record
    `res` whatever ended it (`take_rows`): `takes`, `takes_unread`,
    `takes_in_order`, whether their ways are speed_rule.ORDER's so far, and
    `old_takes_repeat` (`old_takes_repeat`). The runner calls it on every
    end, before ENDED. Informative: a decision reads only all six
    (speed_rule.decide). One reading is returned, for NOT_ORDINARY: the old
    takes not repeating their loss and sums, a reading of the mode the run
    teaches in, which pause E's precedent (k0c3 read wrong) answers with
    LAUNCH_WAIT, the run session to rule on it. None otherwise."""
    rows, bad = take_rows(d)
    res["takes"] = rows
    res["takes_unread"] = bad
    res["takes_in_order"] = [r.get("way") for r in rows] == list(ORDER[:len(rows)])
    repeat = res["old_takes_repeat"] = old_takes_repeat(rows)
    if repeat is not False:
        return None
    seen = "; ".join(f"take {r.get('take')}: loss {r.get('loss_hex')}, sums {r.get('sums_hex')}"
                     for r in rows if r.get("way") == "old")
    return (f"the speed check's old takes, the run's own mode (copies waited for, launches not), did not repeat their "
            f"loss and sums to the bit ({seen[:400]}): a reading of the mode the run teaches in, so LAUNCH_WAIT before "
            f"the teaching goes on, and the run session rules on it")


def next_step(p: Dict) -> str:
    """What the session does with the speed check's verdict (README.md,
    "What the session does with each outcome"; note 3's README, "The
    speed check")."""
    v = p["verdict"]
    own = ("; the old takes, the run's own mode, did not repeat their loss and sums: LAUNCH_WAIT before the teaching "
           "goes on, the run session to rule on that reading" if p.get("old_takes_repeat") is False else "")
    if v == "ADOPT":
        return ("the result goes to the run's session; the mode's departure, drafted in note 3's README ('The mode's "
                "departure'), may then be written into the prereg, and takes effect only on its own conditions "
                "('Before it takes effect')") + own
    if v == "DO NOT ADOPT":
        why = [x for x, said in (("the parameters that differ (against_the_first_*) and their cause are found",
                                  p.get("exact") == "no"),
                                 ("the cause of the copy engine's use or of the spill is read before the mode is "
                                  "tried again", p.get("acts") == "no"),
                                 ("the cause of the slower takes is read", p.get("speed") == "slower")) if said]
        return "the copies-in-queue mode is not used: recorded" + (f"; {'; '.join(why)}" if why else "") + own
    if v == "OPEN":
        spilled = ("; an old take spilled out of the card's memory, so the old way's timing was not its own"
                   if p.get("old_take_spilled") else "")
        return "recorded; the mode is not used" + spilled + own
    driver = DRIVER_STARTED.search(str(p.get("why") or ""))
    return {"NOT RUN": "its end (speed.log, speed/takes.log) is read; a refusal at its gate (the order test no longer "
                       "PASS on this driver, a start of the display driver since its end, its bar) means the order "
                       "test runs again first, in a pause of its own; a take that refused because the chunk held no "
                       "group of at most 200 time steps from the teaching's next on ('chunk <n>'s <m> groups hold "
                       "none to take', takes.log) means a later stop earlier in a chunk (README.md, 'Running it', "
                       "step 1); otherwise run again in a later pause",
            "NOT STARTED": "run in a later pause",
            "STOPPED": "run in a later pause" + (", once the change to the run's folder is explained (LAUNCH_WAIT "
                                                  "first)" if p.get("not_ordinary") else ""),
            "FAULT": "LAUNCH_WAIT in the run's folder (the speed check appends its own FAULT's text there; for every "
                     "other fault the session writes it with the text --check-relaunch prints), the card checked "
                     "and the cause found; the mode is not tried again until then"
                     + ("; a start of the display driver is among its causes, so the order test runs again on the new "
                        "driver, in a pause of its own, before LAUNCH_WAIT is removed and before pause F is tried "
                        "again (CLAUDE.md, 'The desktop's GPU'; the speed check's gate refuses until then)"
                        if driver else "")}[v] + own


def _s(x) -> str:
    return f"{x:.2f}" if isinstance(x, (int, float)) else "none"


def result_lines(name: str, part: Dict) -> List[str]:
    """The decision in full (the part's record's `decision`): its three
    answers (speed_rule.py's exact, acts and speed) with what each read."""
    p = part.get("decision") or {}
    seconds = p.get("seconds") or {}
    saved = p.get("time_saved")
    return [f"  {name}: exact {p.get('exact')} (loss and sums the same in all six takes: "
            f"{p.get('loss_and_sums_the_same')}; differ where the old way repeats: "
            f"{p.get('differ_where_the_old_way_repeats') or 'none'}; past the old way's spread: "
            f"{p.get('past_the_old_ways_spread') or 'none'}; not repeated by the old way: "
            f"{p.get('not_repeated_by_the_old_way') or 'none'})",
            f"  {name}: acts {p.get('acts')} (the copy engine's busiest share in each take: "
            f"{p.get('copy_engine_busy_pct')}; the takes' rise in the main memory the card reads through, MB: "
            f"{p.get('shared_rise_mb')}; an old take spilled: {p.get('old_take_spilled')})",
            f"  {name}: speed {p.get('speed')}: seconds a take old {seconds.get('old')}, new {seconds.get('new')} "
            f"(means {_s(p.get('seconds_old'))} and {_s(p.get('seconds_new'))}; "
            + (f"{100 * saved:+.2f}% saved" if isinstance(saved, (int, float)) else "none saved")
            + f", the bar {100 * (p.get('min_gain') or 0):.0f}%; takes of one way within "
              f"{_s(p.get('seconds_within_a_way'))} s); each way's parts, s: {p.get('parts')}"]


def takes_lines(name: str, p: Dict) -> List[str]:
    """The takes recorded on this end (`read_takes`): the group, each take's
    way, seconds and settings."""
    rows = p.get("takes") or []
    if not rows and not p.get("takes_unread"):
        return []
    lines = []
    if rows:
        first = rows[0]
        lines.append(f"  {name}: the group: chunk {first.get('chunk')}, group {first.get('group')}, "
                     f"{first.get('time_steps')} time steps, {first.get('decisions')} decisions, "
                     f"{first.get('game_sides')} game sides, from the state at step {first.get('state_step')}")
        each = [f"take {r.get('take')} {r.get('way')} {_s(r.get('seconds'))} s (gradient {_s(r.get('gradient_s'))}, "
                f"reads {_s(r.get('reads_s'))}, writes {_s(r.get('writes_s'))}) under {r.get('settings')}"
                for r in rows]
        lines.append(f"  {name}: the takes recorded ({len(rows)} of {len(ORDER)}): {'; '.join(each)}. Each under its "
                     f"way's settings alone: {'yes' if all(r.get('under_its_ways_settings') for r in rows) else 'no'}"
                     f"; in the registered order: {'yes' if p.get('takes_in_order') else 'no'}")
    if p.get("takes_unread"):
        lines.append(f"  {name}: a line of takes.jsonl could not be read: {p['takes_unread']}")
    return lines


def folder_lines(after: Optional[Dict]) -> List[str]:
    """What the speed check left in the run's folder."""
    if not after:
        return []

    def flat(s: str) -> str:
        return s.strip().replace("\n", ", ")[:200]
    bits = []
    if after.get("leg_open") is not None:
        whose = "the speed check's own" if after.get("leg_open_own") else "not the speed check's"
        bits.append(f"{LEG_OPEN} stands, {whose} ({flat(after['leg_open'])}): the legs' next start turns it into "
                    f"LAUNCH_WAIT")
    if after.get("launch_wait_added") is not None:
        whose = "the speed check's FAULT" if after.get("launch_wait_is_its_fault") else "not the speed check's FAULT"
        bits.append(f"{LAUNCH_WAIT} written, {whose} ({flat(after['launch_wait_added'])})")
    return [f"the run's folder after the speed check: {'; '.join(bits) if bits else 'no LEG_OPEN, no LAUNCH_WAIT'}"]


def summary_lines(out: Path, r: Dict) -> List[str]:
    """summary.txt's lines: the pause's end, the probe, the speed check's
    verdict in full with what the session does next, the takes recorded,
    the run's folder after it, and whether LAUNCH_WAIT goes in the run's
    folder."""
    run = Path(r["run"])
    lines = [f"pause F, {r['started']} to {r['ended']}: exit {r['exit']} ({r['why']})"]
    probe = r.get("probe_before")
    if probe:
        lines.append("the card probe before the speed check: " + (f"read right in {probe['seconds']} s" if probe["ok"]
                                                                  else f"did not read right: {probe['why']}"))
    for name, p in r["parts"].items():
        took = f", rc={p.get('rc')} in {p['seconds']:.0f} s" if p.get("seconds") is not None else ""
        lines.append(f"{name} ({p['branch']} at {p['commit']}{took}): {p['verdict']}: {p['why']}. "
                     f"Next: {next_step(p)}")
        if p.get("speed_decision") in DECISIONS and p["verdict"] in DECISIONS:
            lines += result_lines(name, p)
        lines += takes_lines(name, p)
        lines += folder_lines(p.get("run_folder_after"))
    fault_text = marker_text(out / FAULT, 2000) if (out / FAULT).is_file() else ""
    if DRIVER_STARTED.search(f"{r['why']} {fault_text}"):
        lines.append("A start of the display driver is named above: the speed check's gate refuses after any start "
                     "since the order test ended, so the order test runs again on this driver, in a pause of its "
                     "own, before LAUNCH_WAIT is removed and before pause F is tried again (CLAUDE.md, 'The "
                     "desktop's GPU')")
    # What asks for LAUNCH_WAIT, as f_checks.relaunch_check reads it: the markers in the pause's folder and the speed
    # check's, and the speed check's own LEG_OPEN left in the run's.
    marks = [str(m.relative_to(out)) for m in (out / FAULT, out / NOT_ORDINARY, out / OPEN, out / SPEED / OPEN,
                                               out / SPEED / FAULT) if m.is_file()]
    where = [f"{', '.join(marks)} in {out}"] if marks else []
    leg = run / LEG_OPEN
    if leg.is_file() and is_speed_leg_open(marker_text(leg, 2000, flat=False), out / SPEED):
        where.append(f"the speed check's own {LEG_OPEN} in {run}")
    if (run / LAUNCH_WAIT).is_file():
        lines.append(f"LAUNCH_WAIT stands in {run} ({marker_text(run / LAUNCH_WAIT, 200)}): the relaunch will be "
                     f"serialized, and removing it is the run session's once its cause is found and recorded"
                     + (f" (also standing: {'; '.join(where)})" if where else ""))
    elif where:
        lines.append(f"LAUNCH_WAIT before the teaching goes on: {'; '.join(where)} (--check-relaunch prints its text)")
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
