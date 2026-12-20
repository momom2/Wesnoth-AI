"""order_verdict.py: the extended order test's rule, registered before it
runs (README.md, "The order test, extended"), read on run_order_tests.py's
out folder. Torch-free.

    python training/metrics/no_drain_20261219/order_verdict.py <out folder>

The folder holds labels.json (each process's exit status, seconds,
display resets and starts of the display driver), and for each setting
<label>.json (training/metrics/wait_cause_20261216/order_test.py: the
copies from the host) and <label>.more.json (order_test_more.py: fills,
card-to-card copies, clones, torch's reduction, reads to the host).

- P1. Under `k0nosdma` (PAL_DISABLE_SDMA=1 alone: the mode), no case of
  either program reads wrong, and no event reads complete before its copy.
- P2. Under `k0` (nothing set), the temporary pinned copy's `late` case
  with an event (P2_CASE) reads wrong at least once: the test still sees
  the overtaking on this driver (109 and 120 times on 2026-12-16 and -17).
- P3. Under `k0`, no fill, card-to-card copy, clone or reduction reads
  wrong: they are kernels in the compute queue whatever is set.
- P4. Under `k3` and `k0c3`, nothing reads wrong.

Every process must have ended with status 0, with no display reset and no
start of the display driver, under exactly its setting (the record's
`settings`), and order_test_more.py with all its cases: else the verdict
is INCOMPLETE. PASS when P1 to P4 hold; NOT INFORMATIVE when only P2
fails (the mode waits for a run that informs, it is not rejected); FAIL
otherwise.

Informative only: under `k0`, the reads to the host of 1 KiB and over
with an event and behind a product (predicted: some wrong, in the forms
that do not wait first), and the others (predicted: none wrong); whether
the reduction's fills were exercised (the API log's sub-run); the copies'
own time each way, by size, under each setting (`speed`, a size not timed
recorded as skipped: order_test_more.py, SKIP_MS); and against the run
session's bar for pause F (its rulings of 2026-12-19, 03:10, (c)), the
16 MiB copy's under `k0nosdma` (`bar_for_pause_f`: under the bar when its
slowest copy each way, past the warm-up, took less than F_BAR_MS, and not
when the size was not timed or was cut).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

LABELS = {"k3": {"AMD_SERIALIZE_KERNEL": "3"}, "k0c3": {"AMD_SERIALIZE_COPY": "3"},
          "k0nosdma": {"PAL_DISABLE_SDMA": "1"}, "k0": {}}
PROGRAMS = ("order_test", "more")
MORE_CASES = ("fill", "copy", "clone", "reduce", "read", "speed")
P2_CASE = "late:temporary:marker:torch:1 KiB and over"
# The fills torch's reduction made in the pass, its semaphores: one 4-byte int for each block of output columns,
# 32, 128, 32 and 96 B for the trunk's 1,024, 4,096, 1,024 and 3,072 columns, so a block is 128 columns
# (training/metrics/one_copy_staging_20261218/DESIGN.md, "The fills").
SEMAPHORE_BYTES = (32, 96, 128)
# The run session's bar for pause F (2026-12-19, 03:10): the order test PASS, and the 16 MiB copy under 200 ms each
# way under k0nosdma.
F_BYTES, F_BAR_MS = 16 << 20, 200.0


def record_path(out: Path, label: str, program: str) -> Path:
    return Path(out) / (f"{label}.json" if program == "order_test" else f"{label}.more.json")


def wrong_cases(record: Dict) -> Dict[str, int]:
    """A record's cases that read wrong, with their counts; the event
    readings of order_test.py as `event:<case>`."""
    bad = {k: int(c["wrong"]) for k, c in record.get("cases", {}).items() if c["wrong"]}
    for k, c in record.get("event", {}).items():
        if c.get("of_those_the_copy_had_not_been_made"):
            bad[f"event:{k}"] = int(c["of_those_the_copy_had_not_been_made"])
    return bad


def bar_for_pause_f(speed: Dict) -> Dict:
    """The 16 MiB copy's time each way in `speed` (k0nosdma's record)
    against F_BAR_MS: each way's mean and slowest copy (ms), its warm-up
    apart, and whether the slowest each way was under the bar. A size not
    timed (skipped, or no record) is not under it, nor one cut for a copy
    past order_test_more.py's SKIP_MS (`cut`: which copy, the warm-up's
    included)."""
    row = (speed or {}).get(str(F_BYTES))
    out: Dict = {"bytes": F_BYTES, "bar_ms": F_BAR_MS}
    if not row or row.get("skipped"):
        return {**out, "under_the_bar": False, "not_timed": row or "no record"}
    ways = ("to_card", "to_host")
    out.update({f"{w}_{k}": row.get(f"{w}_{k}") for w in ways for k in ("ms", "max_ms")})
    out.update({f"first_{w}_ms": row.get(f"first_{w}_ms") for w in ways})
    if row.get("cut"):
        return {**out, "under_the_bar": False, "cut": row.get("over")}
    slowest = [row.get(f"{w}_max_ms") for w in ways]
    return {**out, "under_the_bar": all(isinstance(t, (int, float)) and t < F_BAR_MS for t in slowest)}


def _ran(out: Path, runs: Dict) -> tuple:
    """(the records by (label, program), the problems that make the run
    incomplete)."""
    records, problems = {}, []
    for label, setting in LABELS.items():
        for program in PROGRAMS:
            run = runs.get(label, {}).get(program)
            path = record_path(out, label, program)
            if run is None or not path.is_file():
                problems.append(f"{label} {program}: not run")
                continue
            if run.get("exit") != 0 or run.get("resets") or (run.get("starts") or 0) > 0:
                problems.append(f"{label} {program}: exit {run.get('exit')}, display resets {run.get('resets')}, "
                                f"display driver starts {run.get('starts')}")
            record = json.loads(path.read_text(encoding="utf-8"))
            seen = {k: v for k, v in record.get("settings", {}).items() if v is not None}
            if seen != setting:
                problems.append(f"{label} {program}: ran under {seen}, not {setting}")
            if record.get("display_resets"):
                problems.append(f"{label} {program}: its record counts {record['display_resets']} display resets")
            if program == "more" and set(record.get("cases_run", ())) != set(MORE_CASES):
                problems.append(f"{label} more: ran {record.get('cases_run')}, not every case")
            records[(label, program)] = record
    return records, problems


def verdict(out: Path) -> Dict:
    """The rule of the module docstring on `out`."""
    out = Path(out)
    labels = out / "labels.json"
    runs = json.loads(labels.read_text(encoding="utf-8")) if labels.is_file() else {}
    records, problems = _ran(out, runs)
    if problems:
        return {"verdict": "INCOMPLETE", "problems": problems}

    def bad(label: str, program: str) -> Dict[str, int]:
        return wrong_cases(records[(label, program)])
    p1 = {p: bad("k0nosdma", p) for p in PROGRAMS}
    p2 = int(records[("k0", "order_test")]["cases"].get(P2_CASE, {}).get("wrong", 0))
    p3 = {k: n for k, n in bad("k0", "more").items() if k.split(":")[0] in ("early", "late", "reduce")}
    p4 = {f"{label} {p}": bad(label, p) for label in ("k3", "k0c3") for p in PROGRAMS}
    held = {"P1": not any(p1.values()), "P2": p2 >= 1, "P3": not p3, "P4": not any(p4.values())}
    if all(held.values()):
        word = "PASS"
    elif held["P1"] and held["P3"] and held["P4"]:
        word = "NOT INFORMATIVE"
    else:
        word = "FAIL"
    reads = {k: (c["wrong"], c["trials"]) for k, c in records[("k0", "more")]["cases"].items()
             if k.startswith("read:")}
    predicted = {k: v for k, v in reads.items()
                 if ":marker:" in k and ":big1:" in k and k.endswith("1 KiB and over")
                 and k.split(":")[1] in ("cpu", "float32")}
    memsets = runs.get("reduce_log", {}).get("memsets_by_size")
    shown = None if memsets is None else any(int(b) in SEMAPHORE_BYTES and n for b, n in memsets.items())
    return {"verdict": word, "held": held,
            "P1_k0nosdma_wrong": p1, "P2_k0_case_wrong": p2, "P3_k0_wrong": p3, "P4_wrong": p4,
            "k0_reads_predicted_wrong": predicted,
            "k0_reads_others_wrong": {k: v for k, v in reads.items() if k not in predicted and v[0]},
            "reduce_fills_shown": "not run" if shown is None else "shown" if shown else "not shown",
            "speed": {label: records[(label, "more")].get("speed") for label in LABELS},
            "bar_for_pause_f": bar_for_pause_f(records[("k0nosdma", "more")].get("speed"))}


def main(argv: List[str]) -> int:
    v = verdict(Path(argv[0]))
    print(json.dumps(v, indent=1))
    return 0 if v["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
