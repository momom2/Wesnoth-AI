"""records.py: what pause C's runner writes at its end (README.md,
"Outputs" and "What the session does with each outcome"): results.json and
summary.txt, with what the session does next with each part's verdict.
Torch-free.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import checks

# What the session does with each part's verdict (README.md, "What the session does").
NEXT = {"ADOPT": "may go into departure 13's pin move",
        "OPEN": "run once more, in a pause of its own; open twice, it stays out of departure 13",
        "DO NOT ADOPT": "stays out of departure 13; the reading is recorded with its cause",
        "NO VERDICT": "stays out of departure 13 until a check gives one; its log is read before a new run",
        "NOT RUN": "stays out of departure 13 (no verdict); its end (result.json, refused.json, its console) is "
                   "read before a later pause runs it",
        "NOT STARTED": "run in a later pause", "STOPPED": "run in a later pause",
        "NOT READ": "stays out of departure 13; its end is read first (NOT_ORDINARY: LAUNCH_WAIT before the "
                    "teaching)",
        "FAULT": "LAUNCH_WAIT in the run's folder, then the card checked and the cause found"}


def summary_lines(out: Path, r: Dict) -> List[str]:
    """summary.txt's lines: the pause's end, the probe, each part's verdict with what the session does
    next (NEXT), and whether LAUNCH_WAIT goes in the run's folder."""
    lines = [f"pause C, {r['started']} to {r['ended']}: exit {r['exit']} ({r['why']})"]
    probe = r.get("probe_before")
    if probe:
        lines.append("the card probe before the checks: " + (f"read right in {probe['seconds']} s" if probe["ok"]
                                                             else f"did not read right: {probe['why']}"))
    for name, p in r["parts"].items():
        took = f", rc={p.get('rc')} in {p['seconds']:.0f} s" if p.get("seconds") is not None else ""
        lines.append(f"{name} ({p['branch']} at {p['commit']}{took}): {p['verdict']}: {p['why']}. "
                     f"Next: {NEXT[p['verdict']]}")
        if name == "dq" and p.get("new_over_old_by_repeat"):
            lines.append(f"  dq: rows of 65 over rows of 64, by repeat: {p['new_over_old_by_repeat']}; "
                         f"rows of 67 better still: {p.get('rows_of_67_better_still')}; "
                         f"tests: {p.get('tests_summary')}; bounds: {p.get('bounds')}")
        if name == "fp16" and p.get("seconds_old") is not None:
            lines.append(f"  fp16: seconds a take old {p['seconds_old']:.2f}, new {p['seconds_new']:.2f} "
                         f"({100 * p['time_saved']:+.1f}% saved; takes of one way within "
                         f"{p['seconds_within_a_way']:.2f} s); own_mb {p.get('own_mb')}; torch's peak "
                         f"allocated {p.get('peak_allocated_mb')}; group {p.get('group')}")
    marks = [m for m in (checks.FAULT, checks.NOT_ORDINARY, checks.OPEN) if (out / m).is_file()]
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
