"""adjusted_reading.py: the speed reading of two windows of the teaching's
steps, plain and adjusted for their groups' tokens, in one command
(README.md, "A window's reading, for the run's session"). It reads the
teaching's folder and writes only in --work: nothing of the run changes.

    python training/metrics/step_tokens_20261219/adjusted_reading.py --teaching <teaching dir> --work <folder> \\
        (--codes OLD NEW | --windows FIRST-LAST FIRST-LAST) [--n 100] [--fit 3112-4210] [--fit-code 698442d7] \\
        [--workers 3] [--no-watch]

1. Each logged step's flags from the teaching's logs (fit_seconds.py,
   `step_flags`): the process of record, its code and wait mode.
2. The windows: given, or with --codes the last --n steps of OLD's code and
   the first --n of NEW's that ran in the copies-only mode with their
   layers together (departure 13's windows,
   docs/large_network_prereg_20261204.md, "The speed reading").
3. The tokens of every step of the windows and of the fit not yet counted
   (in this folder's result/steps.csv or in <work>/steps.jsonl), counted by
   step_tokens.py into <work>/steps.jsonl (sums only). Each step's seconds,
   layers and counts are read again from log.jsonl, so a step taken again
   after a restart reads its row of record.
4. The reading (fit_seconds.py, `compare`), the model fitted on --fit's
   steps of --fit-code (which hold neither window), into
   <work>/reading.json and printed.

Run as a program it lowers itself to Idle priority (the replay's processes
inherit it), each process on one thread, and pauses while a STOP file
stands or no LEG_OPEN in the teaching's folder (--no-watch: it does not).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fit_seconds as fs  # noqa: E402 -- numpy only
import step_tokens as st  # noqa: E402 -- torch on the CPU
from checks import TABLE  # noqa: E402

BASE = HERE / "result" / "steps.csv"
# The models read (fit_seconds.MODELS), and the apply's time as a lead: valid only between windows whose apply code
# is the same (README.md, "The machine variants").
MODELS = ("d+T", fs.HEADLINE, "d+T+staged+Q")
MACHINES = ("none", "apply")


def eligible(flags: Sequence[fs.StepFlags], rows: Dict[int, Dict], code: str) -> List[int]:
    """The steps of `code` that ran in the copies-only mode with their layers
    kept together, in order."""
    return [f.step for f in flags if f.code == code and f.mode == fs.COPIES
            and f.step in rows and rows[f.step].get("layers_together") is True]


def select_windows(flags: Sequence[fs.StepFlags], rows: Dict[int, Dict], old: str, new: str,
                   n: int) -> Tuple[List[int], List[int]]:
    """Departure 13's windows: the last `n` eligible steps of `old`, the
    first `n` of `new` (fewer when fewer were logged)."""
    before, after = eligible(flags, rows, old)[-n:], eligible(flags, rows, new)[:n]
    if not before or not after:
        raise SystemExit(f"no eligible step of {old if not before else new} in the teaching's logs")
    return before, after


def span_steps(flags: Sequence[fs.StepFlags], rows: Dict[int, Dict], first: int, last: int) -> List[int]:
    """The steps load_steps keeps from a span (any code), but for the count's agreement."""
    return [f.step for f in flags if first <= f.step <= last and f.mode == fs.COPIES
            and f.step in rows and rows[f.step].get("layers_together") is True]


def merged_table(rows: Dict[int, Dict], counted: List[Dict], out: Path) -> None:
    """The base table and the steps counted here, one row a step, with each
    step's seconds, layers and agreement read from its row of record."""
    table: Dict[int, Dict] = {}
    if BASE.is_file():
        with open(BASE, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                table[int(r["step"])] = r
    for r in counted:
        table[int(r["step"])] = r
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(TABLE)
        for k in sorted(table):
            if k not in rows:
                continue
            r, row = table[k], rows[k]
            agrees = all(int(r[h]) == int(row[h]) for h in st.HELD) and int(r["chunk"]) == int(row["chunk"]) \
                and int(r["group"]) == int(row["group"])
            w.writerow([{"seconds_logged": row.get("seconds"), "layers_together": row.get("layers_together"),
                         "agrees": agrees}.get(c, r.get(c)) for c in TABLE])


def main(argv: Optional[List[str]] = None) -> int:
    st.one_thread()
    ap = argparse.ArgumentParser(description="Two windows' speed reading, plain and adjusted for their tokens.")
    ap.add_argument("--teaching", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True, help="this reading's folder (its count goes on there)")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--codes", nargs=2, metavar=("OLD", "NEW"), help="runner.log's code before and after a move")
    which.add_argument("--windows", nargs=2, metavar=("FIRST-LAST", "FIRST-LAST"))
    ap.add_argument("--n", type=int, default=fs.BLOCK, help="steps a window with --codes")
    ap.add_argument("--fit", default="3112-4210", help="the steps the model is fitted on")
    ap.add_argument("--fit-code", default="698442d7")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-watch", action="store_true")
    args = ap.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)

    def say(text: str) -> None:
        print(time.strftime("%H:%M:%S"), text, flush=True)

    flags = fs.step_flags(args.teaching)
    flags_csv = args.work / "step_flags.csv"
    fs.write_flags(args.teaching, flags_csv, flags)
    rows = {int(r["step"]): r for r in st.read_jsonl(args.teaching / "log.jsonl")}
    if args.codes:
        before, after = select_windows(flags, rows, *args.codes, args.n)
        spans = [f"{before[0]}-{before[-1]}", f"{after[0]}-{after[-1]}"]
        for span, chosen in zip(spans, (before, after)):
            if span_steps(flags, rows, *fs.ranges(span)) != chosen:
                raise SystemExit(f"window {span} holds steps of another code or mode: give --windows")
    else:
        spans = list(args.windows)
    windows = [span_steps(flags, rows, *fs.ranges(s)) for s in spans]
    say(f"windows {spans[0]} ({len(windows[0])} steps) and {spans[1]} ({len(windows[1])} steps)")
    fit_first, fit_last = fs.ranges(args.fit)
    needed = {f.step for f in flags if fit_first <= f.step <= fit_last and f.code == args.fit_code}
    needed |= set(windows[0]) | set(windows[1])

    have = set()
    if BASE.is_file():
        with open(BASE, encoding="utf-8") as f:
            have = {int(r["step"]) for r in csv.DictReader(f)}
    jsonl = args.work / "steps.jsonl"
    have |= {int(r["step"]) for r in st.read_jsonl(jsonl)}
    missing = sorted(needed - have)
    if missing:
        say(f"{len(missing)} steps to count, {missing[0]} to {missing[-1]}")
        command = st.teaching_command(args.teaching)
        config = json.loads((args.teaching / "config.json").read_text(encoding="utf-8"))
        sample = st.teaching_sample(config, command["run"], *command["rounds"])
        network = st.stand_in_network(command["start"])
        found = st.count_steps(sample, network, [rows[k] for k in missing], jsonl, args.workers,
                               chunks_seen=st.chunk_lines(args.teaching),
                               watch=None if args.no_watch else args.teaching, with_lists=False, say=say)
        if found["row_mismatches"] or found["chunk_mismatches"]:
            raise SystemExit(f"the count disagrees with the logs: {found['row_mismatches'][:10]} "
                             f"{found['chunk_mismatches'][:3]}")
    table = args.work / "steps.csv"
    merged_table(rows, st.read_jsonl(jsonl), table)
    with open(table, encoding="utf-8") as f:
        bad = [int(r["step"]) for r in csv.DictReader(f) if int(r["step"]) in needed and r["agrees"] != "True"]
    if bad:
        raise SystemExit(f"steps whose count disagrees with their row: {bad[:10]}")

    result = fs.compare(table, flags_csv, args.fit, args.fit_code, spans, MODELS, MACHINES)
    result["windows_steps"] = windows
    result["read_by"] = ("the adjusted difference's nominal standard error takes the steps as independent and is "
                         "several times too small; read it by the empirical two standard errors in README.md, "
                         "'How far the adjacent blocks' figure holds'")
    (args.work / "reading.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    fs.print_compare(result)
    print(result["read_by"])
    return 0


if __name__ == "__main__":
    st.idle_priority()
    sys.exit(main())
