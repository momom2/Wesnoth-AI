"""speed_rule.py: the speed check's decision rule (README.md, "The decision
rule"), written before the check runs. Pure Python: the tests read it on
made-up takes.

Six takes, each in a fresh process: old, new, new, old, old, new (ORDER).
`old` is the run's mode (departure 11: the copies waited for), `new` the
copies-in-queue mode. Each take's row holds:
- `seconds`: the timed part of a teaching step on one group, the group's
  gradient and the step's reads and writes of the weights (`gradient_s`,
  `reads_s`, `writes_s`), after an untimed warm-up gradient in the same
  process;
- `loss_hex`, `sums_hex`: the timed gradient's loss and sums, as bits;
- `against_the_first_old` and `against_the_first_new`: its gradient against
  the first take of each way, when that take came before it
  (`same_group_again.compare`, plus `bits_differ`);
- `engines`: the card's engines over the timed gradient
  (engine_share.window), filled in by the runner.

Three questions, each answered on its own:
- exact: does the new mode give the old mode's gradient? Every parameter
  the old way repeats to the bit across its three processes must not
  differ in any bit anywhere; one it does not repeat, and the token row
  every position reads, may differ in the new way's takes as much as in
  the old way's (the token row also up to UNREPEATED_ULPS, as read before).
  The loss and sums the same to the bit in all six. `no` / `open` (past
  the old way's spread only) / `yes`.
- acts: did the new mode leave the copy engine idle, and the card's memory
  where it was? `no` when a new take shows the tree busy on a `copy`
  engine (the setting did not take, or Windows moved memory for the take),
  or when the tree's use of the main memory the card reads through rose
  over a new take's timed gradient (`own_shared_rise_mb` above 0: memory
  spilled out of the card. Where the runtime places a buffer there, after
  the card's own memory refused it (`palmemory.cpp:117-127`), it marks it
  for the host's direct access (`:151-156`) and fills it from the host
  (`palblit.cpp:2158-2161`), a path the order test does not read; at
  rocm-systems 7da43026, projects/clr/rocclr/device/pal); `yes` when neither shows
  in a new take and an old take shows the copy engine busy; `not shown`
  when no take shows it, or the counters gave no reading over a take (the
  order test and the worker's own check of its settings stand then).
- faster: the new mode's mean seconds at least MIN_GAIN below the old
  mode's, and the gap larger than the spread of either way's three takes.

ADOPT (proposed: the mode's departure is written and takes effect on its own
reading, README.md) when exact is `yes`, acts is not `no`, no old take's
memory spilled either, and the new mode is faster; DO NOT ADOPT when exact
is `no`, acts is `no` (its cause read before the mode is tried again), or
the new mode is slower by more than the spread; OPEN otherwise, a spill in
an old take only among them (the old way's timing is not its own then).
"""
from __future__ import annotations

from typing import Dict, List

ORDER = ("old", "new", "new", "old", "old", "new")
MIN_GAIN = 0.02                   # the lane's bar (DESIGN.md: a gain under about 2% is recorded, not built)
# The one token row every position reads: what the card does not repeat by itself in one way, at most 32 float32
# spacings in three takes against a first (training/metrics/wait_cause_20261216/same_group_again.py).
UNREPEATED_ULPS = {"encoder.end_turn_token": 32.0}
COPY = "copy"


def _differing(c: Dict) -> Dict[str, float]:
    """One comparison's parameters that differ in any bit, each with its
    largest difference in float32 spacings (0 where only a zero's sign
    differs)."""
    out = {n: 0.0 for n in c["bits_differ"]}
    for d in c["parameters"]:
        out[d["parameter"]] = max(out.get(d["parameter"], 0.0), d["largest_ulps"])
    return out


def exact(rows: List[Dict]) -> Dict:
    anywhere: set = set()
    against_first: Dict[str, Dict[str, float]] = {"old": {}, "new": {}}
    for r in rows:
        for key, c in r.items():
            if not key.startswith("against_the_first_"):
                continue
            differ = _differing(c)
            anywhere |= set(differ)
            if key == "against_the_first_old":
                held = against_first[r["way"]]
                for n, u in differ.items():
                    held[n] = max(held.get(n, 0.0), u)
    card, new = against_first["old"], against_first["new"]
    unlike = sorted(n for n in anywhere if n not in card and n not in UNREPEATED_ULPS)
    past = sorted(n for n, u in new.items()
                  if (n in card or n in UNREPEATED_ULPS) and u > max(card.get(n, 0.0), UNREPEATED_ULPS.get(n, 0.0)))
    readings = {(r["loss_hex"], tuple(r["sums_hex"])) for r in rows}
    same = len(readings) == 1
    word = "no" if unlike or not same else "open" if past else "yes"
    return {"exact": word, "differ_where_the_old_way_repeats": unlike, "past_the_old_ways_spread": past,
            "not_repeated_by_the_old_way": card, "new_against_the_first_old": new,
            "differ_in_any_take": sorted(anywhere), "loss_and_sums_the_same": same}


def acts(rows: List[Dict]) -> Dict:
    def copy_busy(r: Dict):
        e = r.get("engines") or {}
        if not e.get("readings"):
            return None
        return float(e.get("engines_max", {}).get(COPY, 0.0))

    def rise(r: Dict):
        e = r.get("engines") or {}
        return float(e["own_shared_rise_mb"]) if e.get("readings") and "own_shared_rise_mb" in e else None
    busy = {w: [copy_busy(r) for r in rows if r["way"] == w] for w in ("old", "new")}
    spilled = {w: [rise(r) for r in rows if r["way"] == w] for w in ("old", "new")}
    if any(b is not None and b > 0.0 for b in busy["new"] + spilled["new"]):
        word = "no"
    elif all(b is not None for b in busy["new"]) and any(b is not None and b > 0.0 for b in busy["old"]):
        word = "yes"
    else:
        word = "not shown"
    return {"acts": word, "copy_engine_busy_pct": busy, "shared_rise_mb": spilled,
            "old_take_spilled": any(b is not None and b > 0.0 for b in spilled["old"])}


def speed(rows: List[Dict]) -> Dict:
    seconds = {w: [float(r["seconds"]) for r in rows if r["way"] == w] for w in ("old", "new")}
    mean = {w: sum(v) / len(v) for w, v in seconds.items()}
    spread = max(max(v) - min(v) for v in seconds.values())
    gap = mean["old"] - mean["new"]
    saved = gap / mean["old"]
    if gap > spread and saved >= MIN_GAIN:
        word = "faster"
    elif -gap > spread:
        word = "slower"
    elif gap > spread:
        word = "faster, under the bar"
    else:
        word = "not resolved"
    parts = {f"{w}_{part}": sum(float(r[part]) for r in rows if r["way"] == w) / len(seconds[w])
             for w in ("old", "new") for part in ("gradient_s", "reads_s", "writes_s")}
    return {"speed": word, "seconds": seconds, "seconds_old": mean["old"], "seconds_new": mean["new"],
            "seconds_within_a_way": spread, "time_saved": saved, "min_gain": MIN_GAIN, "parts": parts}


def decide(rows: List[Dict]) -> Dict:
    """The rule of the module docstring on the six takes' rows."""
    if [r["way"] for r in rows] != list(ORDER):
        raise ValueError(f"the takes ran {[r['way'] for r in rows]}, not {list(ORDER)}")
    e, a, s = exact(rows), acts(rows), speed(rows)
    if e["exact"] == "no" or a["acts"] == "no" or s["speed"] == "slower":
        decision = "DO NOT ADOPT"
    elif e["exact"] == "yes" and not a["old_take_spilled"] and s["speed"] == "faster":
        decision = "ADOPT"
    else:
        decision = "OPEN"
    return {"decision": decision, **e, **a, **s}
