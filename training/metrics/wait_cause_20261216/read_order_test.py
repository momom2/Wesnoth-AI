"""read_order_test.py: the order test's outputs against what was registered
for them (docs/large_network_prereg_20261204.md, 2026-12-16, 01:15 and
01:25).

    <.venv>/python read_order_test.py <the folder of k3.json, k0.json, k0c3.json, k0nosdma.json>

It prints, for the setting where nothing waits (`k0`), each of the six
predictions with the counts it goes by, then the other settings' totals
and what the registration says of the whole. Written before the test ran.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Dict, Tuple

BIG, SMALL = "1 KiB and over", "under 1 KiB"
NOT_WAITED = ("pinned", "temporary", "held")        # the forms whose copy is not waited for
WAITS = ("k3", "k0c3", "k0nosdma")                  # the settings under which something waits


def cases(out: dict) -> Dict[Tuple[str, str, str, str, str], Tuple[int, int]]:
    """(reading, kind, marker|plain, reader, size) -> (wrong, trials)."""
    return {tuple(k.split(":")): (int(v["wrong"]), int(v["trials"])) for k, v in out["cases"].items()}


def total(table, keep: Callable[..., bool]) -> Tuple[int, int]:
    wrong = trials = 0
    for key, (w, n) in table.items():
        if keep(*key):
            wrong, trials = wrong + w, trials + n
    return wrong, trials


def an_event_between(kind: str, mark: str) -> bool:
    """torch records an event when the `temporary` form's pinned tensor is
    dropped, so that form has one with or without the test's own."""
    return mark == "marker" or kind == "temporary"


def predictions(table) -> Dict[str, dict]:
    def row(text, expected_wrong, counts):
        wrong, trials = counts
        met = (wrong > 0) if expected_wrong else (wrong == 0)
        return {"what": text, "expects": "some wrong" if expected_wrong else "none wrong",
                "wrong": wrong, "trials": trials, "met": bool(met and trials > 0)}
    return {
        "1": row("early, 1 KiB and over, an event between the copy and torch's operation, copies not waited for",
                 True, total(table, lambda r, k, m, rd, s: r == "early" and s == BIG and rd == "torch"
                             and k in NOT_WAITED and an_event_between(k, m))),
        "2": row("late, 1 KiB and over, an event between the queued operation and the copy, copies not waited for",
                 True, total(table, lambda r, k, m, rd, s: r == "late" and s == BIG and k in NOT_WAITED
                             and m == "marker")),
        "3": row("under 1 KiB, every form", False, total(table, lambda r, k, m, rd, s: s == SMALL)),
        "4": row("the pinned and held forms with no event in between, 1 KiB and over",
                 False, total(table, lambda r, k, m, rd, s: k in ("pinned", "held") and m == "plain" and s == BIG)),
        "5": row("the fix's form, every case", False, total(table, lambda r, k, m, rd, s: k == "helper")),
        "6": row("early, the own kernel as the operation", False,
                 total(table, lambda r, k, m, rd, s: r == "early" and rd.startswith("own"))),
    }


def same_block(out: dict, reading: str) -> Tuple[int, int]:
    """(trials whose copy landed in the block the reading watches, trials)
    of `reading`. A late reading can only go wrong on such a trial."""
    table = out.get(reading, {})
    return (sum(int(c["the_block_was_the_same"]) for c in table.values()),
            sum(int(c["trials"]) for c in table.values()))


def verdict(p: Dict[str, dict]) -> str:
    if not p["5"]["met"]:
        return "the fix's form read wrong values: the fix is rejected as built"
    if (p["1"]["met"] or p["2"]["met"]) and p["3"]["met"] and p["4"]["met"]:
        return "the reading of the runtime's source is confirmed, and the fix's form reads none wrong"
    if not p["1"]["met"] and not p["2"]["met"]:
        return ("no copy went out of its turn where the reading says one can: the reading is not confirmed, "
                "and the fix rests on the staged walk alone")
    return "a copy went out of its turn, but not only where the reading says: see predictions 3 and 4"


def main(argv=None) -> int:
    folder = Path((argv or sys.argv[1:])[0])
    outs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("k*.json"))}
    if "k0" not in outs:
        print(f"{folder}: no k0.json")
        return 2
    p = predictions(cases(outs["k0"]))
    print(f"k0 (nothing waits), {outs['k0']['trials']} trials a case, own kernel {outs['k0'].get('own_kernel')}, "
          f"display resets {outs['k0'].get('display_resets')}")
    for n, r in p.items():
        print(f"  {n}. {r['what']}: {r['wrong']} wrong of {r['trials']} "
              f"(expects {r['expects']}): {'met' if r['met'] else 'NOT met'}")
    table = cases(outs["k0"])
    some = {":".join(key): f"{w} of {n}" for key, (w, n) in table.items() if w}
    print(f"  every case with a wrong reading: {some or 'none'}")
    for reading in ("early", "late"):
        same, trials = same_block(outs["k0"], reading)
        print(f"  {reading}: the copy landed in the watched block on {same} of {trials} trials"
              + ("" if reading == "early" or 2 * same >= trials else
                 ": a late reading can only go wrong there, so this one tested little"))
    event = outs["k0"].get("wrong", {}).get("event")
    print(f"  an event read complete before its copy was made: {event} time(s) (torch's reuse of a pinned block "
          f"is sound when 0)")
    for label in WAITS:
        if label in outs:
            wrong = outs[label]["wrong"]
            print(f"{label}: wrong readings {wrong} (expects none), "
                  f"display resets {outs[label].get('display_resets')}")
        else:
            print(f"{label}: not run")
    print("what the registration says:", verdict(p))
    waited_wrong = {label: outs[label]["wrong"] for label in WAITS
                    if label in outs and any(outs[label]["wrong"].values())}
    if waited_wrong:
        print("and a setting that waits read wrong values, which nothing registered expects:", waited_wrong)
        k0c3 = waited_wrong.get("k0c3")
        if k0c3 and k0c3.get("late") and not k0c3.get("early"):
            print("under k0c3 only the late reading is wrong: the runtime dispatches directly, and makes no wait "
                  "before a copy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
