"""d_readings.py: how pause D's runner reads note 1's check's end
(README.md, "What decides" and "How the runner reads note 1's ends"), and
what it writes at its end: results.json and summary.txt, with what the
session does next. Torch-free; it reads files.

Note 1's check is training/metrics/exact_copies_20261219/one_group_old_new.py
on fix/exact-no-copies at 409c7857; its README there gives its exits and
markers, which this module reads as they stand at that commit:
- 0: read; its result.json holds `decision` (ADOPT, OPEN or DO NOT ADOPT),
  every reading and every take, and its OPEN is removed (line 379);
- 2: not run, refused or stopped, an ordinary end. It prints "not started,
  the card is the user's (...)" before its takes (line 332) and "stopped
  (...)" when its poll of the user's programs stopped them (line 367);
- 5: a fault, its FAULT written in its folder in OPEN's place (lines
  355-364), with the text LAUNCH_WAIT is to take;
- by its README ("After a fault"), any other status, an error of its own,
  and its OPEN left standing with no check alive are faults too.

The runner reads the ends every part shares before these (a display reset
or a start of the driver, a HIP error's text in a log, a process left
alive, a crash's status, a cut at the runner's bound, the runner's ABORT).
Pause C's readings (training/metrics/pause_c_20261219/readings.py) supply
the helpers; pause C's records.py is not imported, since its texts name
pause C's two checks.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from training.metrics.pause_c_20261219.readings import DECISIONS, load_json, text
from training.metrics.pause_d_20261219 import d_checks as checks

# one_group_old_new.py's lines for its exit 2 when the user's programs hold the card: before its takes (line 332),
# and when its poll stopped them (line 367: "stopped (<the reason its poll named>)").
THEIRS = ("not started, the card is the user's", "stopped (")
DECISION_KEYS = ("decision", "exact", "speed", "loss_and_sums_the_same", "loss_and_sums_repeated_within_each_way",
                 "differ_where_the_old_way_repeats", "past_the_old_ways_spread", "not_repeated_by_the_old_way",
                 "differ_in_any_take", "seconds_old", "seconds_new", "seconds_within_a_way", "time_saved")


def last_lines(path: Path, n: int = 3) -> str:
    """The last `n` lines of a console, run_tool's "==== " headers aside."""
    lines = [line.strip() for line in text(path).splitlines() if line.strip() and not line.startswith("==== ")]
    return " | ".join(lines[-n:])


def read_note1(d: Path, rc: int, part: Dict) -> Dict:
    """Note 1's check's reading in its --out `d`, and its verdict by its
    own exits and markers (module docstring), its console being
    <d.parent>/<d.name>.log. In order:
    - its FAULT standing, or its exit 5: FAULT, with FAULT's text;
    - its OPEN left standing (the check has ended): FAULT, an end of its
      takes the check did not read;
    - 0 with its decision in result.json: that decision;
    - 2: STOPPED when its console says the user's programs held the card
      (THEIRS), else NOT RUN (a refusal, its worker's own refusal, or
      takes not in the registered order);
    - anything else, 0 without a decision among them: FAULT, an end none
      of its own (its README, "After a fault")."""
    r = load_json(d / "result.json")
    dec = r.get("decision") if isinstance(r.get("decision"), dict) else {}
    takes = r.get("takes") or []
    console = d.parent / f"{d.name}.log"
    fault_text = note1_marker(d, checks.FAULT)
    out: Dict = {k: dec.get(k) for k in DECISION_KEYS}
    out["seconds_by_way"] = dec.get("seconds")         # each take's seconds; "seconds" is the whole check's time
    out.update({"display_resets": r.get("display_resets"), "display_driver_starts": r.get("display_driver_starts"),
                "group": {k: takes[0].get(k) for k in ("chunk", "group", "game_sides", "decisions", "time_steps")}
                if takes else None,
                "ways": [[t.get("take"), t.get("way"), sorted(set((t.get("forms") or {}).values()))] for t in takes],
                "its_open_left": (d / checks.OPEN).is_file(), "its_fault": fault_text})

    def verdict(v: str, why: str) -> Dict:
        out.update(verdict=v, why=why)
        return out

    if fault_text or rc == 5:
        return verdict("FAULT", f"its own fault (exit {rc}): {fault_text or last_lines(console)}")
    if out["its_open_left"]:
        return verdict("FAULT", f"its OPEN stands after its end (exit {rc}): its takes ended without the check "
                                f"reading their end ({text(d / checks.OPEN).strip()[:200]})")
    if rc == 0 and dec.get("decision") in DECISIONS:
        return verdict(dec["decision"], f"exact: {dec.get('exact')}; speed: {dec.get('speed')}")
    if rc == 2:
        if any(line.startswith(THEIRS) for line in text(console).splitlines()):
            return verdict("STOPPED", f"it stopped, or did not start, because the card is the user's: "
                                      f"{last_lines(console)}")
        return verdict("NOT RUN", last_lines(console))
    return verdict("FAULT", f"it ended rc={rc}" + (" with no decision in its result.json" if rc == 0 else "")
                   + f", none of its own ends (its README, 'After a fault'): {last_lines(console)}")


def next_step(p: Dict) -> str:
    """What the session does with note 1's verdict (README.md, "What the
    session does with each outcome"; note 1's README, "The decision
    rule")."""
    v = p["verdict"]
    if v == "OPEN":
        if p.get("exact") == "open":
            return "run once more, in a pause of its own; open twice, it stays out and the cause is read first"
        if p.get("speed") == "slower":
            return "not moved in on it: the cause of the slower takes is read first"
        return ("exact on the card, the speed not resolved with every launch waited for (the expected reading): it "
                "may go into a later pin move, its speed read there by its departure's own rule")
    return {"ADOPT": "may go into a later pin move, with its branch merged and its departure written first",
            "DO NOT ADOPT": "stays out; the parameter and the layer that differ (against_the_first_*) and the cause "
                            "are found",
            "NOT RUN": "run in a later pause, once its end (note1.log, note1/takes.log) is read",
            "NOT STARTED": "run in a later pause", "STOPPED": "run in a later pause",
            "FAULT": "LAUNCH_WAIT in the run's folder, the card checked and the cause found; its reading is lost, "
                     "and the change stays out until the check runs again, in a pause of its own"}[v]


def summary_lines(out: Path, r: Dict) -> List[str]:
    """summary.txt's lines: the pause's end, the probe, note 1's verdict
    with what the session does next, and whether LAUNCH_WAIT goes in the
    run's folder."""
    lines = [f"pause D, {r['started']} to {r['ended']}: exit {r['exit']} ({r['why']})"]
    probe = r.get("probe_before")
    if probe:
        lines.append("the card probe before the check: " + (f"read right in {probe['seconds']} s" if probe["ok"]
                                                            else f"did not read right: {probe['why']}"))
    for name, p in r["parts"].items():
        took = f", rc={p.get('rc')} in {p['seconds']:.0f} s" if p.get("seconds") is not None else ""
        lines.append(f"{name} ({p['branch']} at {p['commit']}{took}): {p['verdict']}: {p['why']}. "
                     f"Next: {next_step(p)}")
        if p.get("seconds_old") is not None:
            lines.append(f"  {name}: exact {p.get('exact')}, loss and sums the same {p.get('loss_and_sums_the_same')}, "
                         f"not repeated by the old way {p.get('not_repeated_by_the_old_way')}, past the old way's "
                         f"spread {p.get('past_the_old_ways_spread')}; seconds a take old {p['seconds_old']:.2f}, new "
                         f"{p['seconds_new']:.2f} ({100 * p['time_saved']:+.2f}% saved; takes of one way within "
                         f"{p['seconds_within_a_way']:.2f} s); group {p.get('group')}")
    marks = [str(m.relative_to(out)) for m in (out / checks.FAULT, out / checks.NOT_ORDINARY, out / checks.OPEN,
                                               out / checks.NOTE1 / checks.OPEN, out / checks.NOTE1 / checks.FAULT)
             if m.is_file()]
    lines.append(f"LAUNCH_WAIT before the teaching goes on: {', '.join(marks)} in {out} "
                 f"(--check-relaunch prints its text)" if marks else
                 "Nothing of this pause asks for LAUNCH_WAIT (--check-relaunch, with its probe, before the STOP "
                 "file goes)")
    return lines


def write(out: Path, results: Dict) -> List[str]:
    """results.json and summary.txt in `out`; summary.txt's lines."""
    (out / "results.json").write_text(json.dumps(results, indent=1, default=str) + "\n", encoding="utf-8")
    lines = summary_lines(out, results)
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def note1_marker(d: Path, name: str) -> Optional[str]:
    """The text of note 1's marker `name` (its OPEN or its FAULT) when it
    stands in its folder `d`, "(empty)" for an empty one; else None."""
    return (text(d / name).strip() or "(empty)") if (d / name).is_file() else None
