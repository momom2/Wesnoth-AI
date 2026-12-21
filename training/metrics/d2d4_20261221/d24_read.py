"""D2 and D4 at the step-6,000 stop (prereg.md).

Imports everything it reads with before it waits, and refuses to start
from a copy of itself outside D24_REPO (the pinned worktree). Waits on the
guard (d24_guard.py, every 60 s). At GO the runner has ended after the
leg's match and the run stands: it reads log.jsonl once, copies its four
inputs out of the run's folder (state.pt first, then the legs' copy and
the averages' kept copies) in chunks of 64 MB, reading the guard before
every chunk and dropping everything at the first reading that is not GO,
so that a relaunch's first act (its STOP removed, LEG_OPEN, a leg's line)
finds the file held for one chunk at most; then reads the guard again with
every input's size and time unchanged, and reads only the copies: D2 from
the legs' copy and the 0.99 average's, D4 from the state's. The copies are
deleted at the end on every path the process lives through (a killed
reader's are removed at its next start). Writes d24.json and d24.txt in its
output folder (this one by default), nothing else; its log goes to
d24_read.log through the wrapper. A reading that fails is written as such,
beside the other.

Run through the pinned worktree's d24_read.cmd (Idle priority, 4
threads): D24_REPO, the repository whose code it imports; D24_RUN, the
teaching's folder; D24_SCRATCH, where the copies go; optionally D24_OUT,
the output folder, and D24_POLL_S, the guard's poll (d24_checks.py's dry
run sets both).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d24_guard  # noqa: E402  (stdlib only)

STEP = d24_guard.STEP
TAG = f"step_{STEP:06d}"
U_FIRST, U_LAST = 5801, 6000          # D2's update_norm window (prereg.md, "The scale"), D4's r̄ too
CHUNK = 64 << 20                      # bytes copied between two readings of the guard
INPUTS = {"state": "state.pt", "leg": f"legs/{TAG}/pi.pt",
          "0.99": f"ema/{TAG}/pi_ema_0.99.pt", "0.998": f"ema/{TAG}/pi_ema_0.998.pt"}


def say(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def env_path(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is not set: run through d24_read.cmd")
    return Path(value)


def write(result: dict, out: Path) -> None:
    result["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "d24.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    (out / "d24.txt").write_text(summary(result), encoding="utf-8")


def _f(x, fmt: str) -> str:
    return "-" if x is None else format(x, fmt)


def _pct(x) -> str:
    """A share truncated to 0.1%, so that it never prints past a band's
    threshold (5%, 20%, 50%) it is under."""
    return "-" if x is None else f"{math.floor(1000 * x) / 10:.1f}%"


def summary(r: dict) -> str:
    lines = [f"D2 and D4 at step {STEP:,} (prereg.md), written {r.get('written')}"]
    if r.get("ended"):
        lines.append(f"not read: {r['ended']}")
    if r.get("error"):
        lines.append(f"ERROR: {r['error']}")
    d2 = r.get("d2")
    if d2:
        lines.append("")
        lines.append("== D2 ==")
        if d2.get("not_read") or d2.get("error"):
            lines.append(f"  not read: {d2.get('not_read') or d2.get('error')}")
        else:
            if d2.get("bars_failed"):
                lines.append(f"  BARS FAILED: {'; '.join(d2['bars_failed'])}")
            lines.append(f"  update_norm rms over {U_FIRST:,}-{U_LAST:,}: {d2['update_rms']:.4f}")
            for d in ("0.99", "0.998"):
                e = d2["averages"].get(d)
                if e:
                    lines.append(f"  to the {d} average: {e['distance']:.4f}, X {e['x']:.2f}; the trunk's share of"
                                 f" the square {_f(e['trunk_share_of_square'], '.3f')}; its mean age"
                                 f" {_f(e.get('mean_age'), '.1f')} steps ({e.get('updates')} updates since step"
                                 f" {e.get('start_step')})")
                    lines.append("    groups: " + ", ".join(f"{k} {v:.4f}" for k, v in e["groups"].items()))
            if d2.get("words"):
                lines.append(f"  words (0.99): {d2['words']}")
    d4 = r.get("d4")
    if d4:
        lines.append("")
        lines.append("== D4 ==")
        if d4.get("not_read") or d4.get("error"):
            lines.append(f"  not read: {d4.get('not_read') or d4.get('error')}")
        else:
            if d4.get("bars_failed"):
                lines.append(f"  BARS FAILED: {'; '.join(d4['bars_failed'])}")
            w = d4["counts"]["whole"]
            lines.append(f"  coordinates {w['coords']:,}: no state {w['no_state']:,}, v = 0 {w['v_zero']:,},"
                         f" sqrt(v_hat) < 10 eps {w['eps10']:,} (of them moving {w['eps10_active']:,}),"
                         f" idle {w['idle']:,} ({w['idle_share']:.2%}); floor count {w['floor_count']:,.0f};"
                         f" f {w['f']:.2%}")
            s = d4.get("split") or {}
            lines.append(f"  r_bar {_f(s.get('r_bar'), '.4f')} over {U_FIRST:,}-{U_LAST:,}, r_M"
                         f" {_f(s.get('r_moving'), '.4f')} (pure noise 0.229); of the shortfall, idle"
                         f" {_pct(s.get('idle_part'))}, moving {_f(s.get('active_part'), '.1%')}; step"
                         f" {STEP:,} alone: r_all {w['r_all']:.4f}, r_active {_f(w['r_active'], '.4f')} (no words);"
                         f" steps not taken {w['skipped_share']:.2%}; t_max {d4['counts']['t_max']};"
                         f" tensors that skipped a step {len(d4['counts']['tensors_below_step'])}")
            for k, g in d4["counts"]["groups"].items():
                lines.append(f"    {k}: {g['coords']:,} coords; idle {g['idle_share']:.2%} (less floor"
                             f" {g['idle_less_floor_share']:.2%}); eps10 of the moving"
                             f" {_f(g['eps10_share_of_moving'], '.3%')} (of those with a gradient"
                             f" {_f(g['eps10_share_of_with_gradient'], '.3%')}); r_all {g['r_all']:.4f}, r_active"
                             f" {_f(g['r_active'], '.4f')}; steps not taken {g['skipped_share']:.2%}")
            bar = d4["logged_bar"]
            lines.append(f"  the state gives the logged step: {'PASS' if bar['ok'] else 'FAIL'}")
            for k, c in bar["checks"].items():
                lines.append(f"    {k}: state {c['state']:.6f}, logged {c['logged']:.6f}, relative {c['relative']:.2e}")
            for k, c in bar["beside"].items():
                lines.append(f"    beside, {k}: state {_f(c['state'], '.6f')}, logged {_f(c['logged'], '.6f')}"
                             f" ({c['why']})")
            if d4.get("words"):
                lines.append(f"  words, eps: {d4['words']['eps']}")
                lines.append(f"  words, idle: {d4['words']['idle']}")
    return "\n".join(lines) + "\n"


def read_rows(path: Path) -> Dict[int, dict]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("step"), int):
            rows[row["step"]] = row
    return rows


def window(rows: Dict[int, dict]) -> Tuple[float, int, Optional[int]]:
    """update_norm's root mean square over steps U_FIRST-U_LAST, the rows
    it has, and the first step it lacks."""
    u = [float(rows[s]["update_norm"]) for s in range(U_FIRST, U_LAST + 1) if s in rows]
    rms = math.sqrt(sum(x * x for x in u) / len(u)) if u else float("nan")
    gap = next((s for s in range(U_FIRST, U_LAST + 1) if s not in rows), None)
    return rms, len(u), gap


def guarded_copy(src: Path, dst: Path, guard: d24_guard.Guard) -> Optional[str]:
    """`src` to `dst` in chunks of CHUNK, the guard read before each: why
    it stopped (and the source closed), or None once it is all copied."""
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        while True:
            try:
                r = guard.read()
            except OSError as e:              # the guard's error, never the copy's: nothing is read
                return f"the guard's reading failed during the copy of {src.name}: {e!r}"
            if r.outcome != "GO":
                return f"the guard read {r.outcome} during the copy of {src.name}: {r.why}"
            buf = fi.read(CHUNK)
            if not buf:
                return None
            fo.write(buf)


def copy_inputs(guard: d24_guard.Guard, run: Path, scratch: Path,
                made: List[Path]) -> Tuple[Dict[str, Path], Dict[str, str], Optional[str]]:
    """The inputs copied to `scratch` (each to .tmp, then renamed; every
    path made is appended to `made` for the cleanup), the ones not copied
    with why, and why nothing may be read (the guard or an input moved)."""
    scratch.mkdir(parents=True, exist_ok=True)
    for stale in sorted(scratch.glob("d24_*.pt*")):   # left by a reader killed before its cleanup
        say(f"removing a stale copy: {stale.name}")
        stale.unlink()
    copies, missing, marks = {}, {}, {}
    for key, rel in INPUTS.items():
        src = run / rel
        mark0 = guard.mark(src)
        if mark0 is None:
            missing[key] = f"{rel} does not stand"
            continue
        dst = scratch / f"d24_{key}.pt"
        tmp = scratch / f"d24_{key}.pt.tmp"
        made.extend([dst, tmp])
        t0 = time.time()
        try:
            stopped = guarded_copy(src, tmp, guard)
            if stopped:
                return {}, missing, stopped
            os.replace(tmp, dst)
        except OSError as e:
            missing[key] = f"the copy of {rel} failed: {e}"
            continue
        say(f"{rel} copied in {time.time() - t0:.1f} s")
        copies[key], marks[key] = dst, (src, mark0)
    try:
        again = guard.read()
    except OSError as e:
        return {}, missing, f"the guard's reading failed after the copies: {e!r}"
    say(f"the guard after the copies: {again.outcome} ({again.why})")
    if again.outcome != "GO":
        return {}, missing, f"the guard read {again.outcome} after the copies: {again.why}"
    for key, (src, mark0) in marks.items():
        if guard.mark(src) != mark0:
            return {}, missing, f"{src.name} changed across its copy: {mark0} then {guard.mark(src)}"
        if copies[key].stat().st_size != mark0[0]:
            return {}, missing, f"the copy of {src.name} holds {copies[key].stat().st_size} bytes, the file {mark0[0]}"
    return copies, missing, None


def read_d2(rows: Dict[int, dict], copies: Dict[str, Path], missing: Dict[str, str], load, torch,
            d24_math, network_of, named_model_parameters) -> Tuple[dict, Optional[List[str]]]:
    """D2, and the trained names of the network built from the legs' copy."""
    if "leg" not in copies:
        return {"not_read": missing.get("leg", "the legs' copy is missing")}, None
    t0 = time.time()
    leg = load(copies["leg"])
    encoder, model = network_of(leg, torch.device("cpu"))
    names = [n for n, _ in named_model_parameters(model, encoder)]
    del encoder, model
    bars = []
    update_rms, update_rows, first_gap = window(rows)
    if first_gap is not None:
        bars.append(f"log.jsonl lacks step {first_gap}")
    if int(leg["teaching"]["step"]) != STEP:
        bars.append(f"the leg's checkpoint is at step {leg['teaching']['step']}")
    w = d24_math.tensors(leg, names)
    del leg
    averages = {}
    for d in ("0.99", "0.998"):
        if d not in copies:
            if d == "0.99":
                bars.append(f"the 0.99 average: {missing.get(d, 'not copied')}")
            continue
        ck = load(copies[d])
        teaching = ck.get("teaching") or {}
        ema = teaching.get("ema") or {}
        entry = {k: ema.get(k) for k in ("decay", "updates", "start_step", "mean_age")}
        if d == "0.99":
            bars.extend(d24_math.ema_bar(teaching, STEP))
        elif int(teaching.get("step", -1)) != STEP:
            bars.append(f"the 0.998 average is at step {teaching.get('step')}")
        lacking = [n for n in names if n.partition(".")[2] not in ck.get(f"{n.partition('.')[0]}_state", {})]
        if lacking:
            bars.append(f"the {d} average lacks {lacking[:3]}")
            continue
        try:
            e = d24_math.distance(w, d24_math.tensors(ck, names), names)
        except ValueError as err:                      # a shape that differs: a bar, said first
            bars.append(f"the {d} average: {err}")
            continue
        e.update(entry)
        e["x"] = d24_math.scaled(e["distance"], update_rms)
        averages[d] = e
        del ck
    d2 = {"update_rms": update_rms, "update_rows": update_rows, "trained_tensors": len(names),
          "averages": averages, "bars_failed": bars, "seconds": round(time.time() - t0, 1)}
    if not bars and "0.99" in averages:
        d2["words"] = d24_math.d2_words(averages["0.99"]["x"])
    return d2, names


def read_d4(rows: Dict[int, dict], copies: Dict[str, Path], missing: Dict[str, str], names: Optional[List[str]],
            load, d24_math) -> dict:
    if "state" not in copies:
        return {"not_read": missing.get("state", "the state's copy is missing")}
    t0 = time.time()
    state = load(copies["state"])
    bars = []
    if int(state["step"]) != STEP:
        bars.append(f"the state's step is {state['step']}")
    if names is None:
        names = list(state["names"])
        bars.append("the state's names were not checked against the leg's network (D2 not read)")
    elif list(state["names"]) != names:
        bars.append(f"the state's names are not D2's {len(names)} in order")
    sizes = d24_math.sizes_of(state["checkpoint"], names)
    counts = d24_math.adam_counts(state["optimizer"], names, sizes, STEP)
    if counts["tensors_above_step"]:
        bars.append(f"tensors past the step: {counts['tensors_above_step'][:3]}")
    lrs = {float(g["lr"]) for g in state["optimizer"]["param_groups"]}
    row = rows.get(STEP)
    if row is None:
        bars.append(f"log.jsonl lacks step {STEP}")
        bar = {"ok": False, "checks": {}, "beside": {}}
    else:
        lr = float(row["lr"])
        if lrs != {lr}:
            bars.append(f"the state's learning rates {sorted(lrs)} against the row's {lr}")
        bar = d24_math.logged_bar(counts, row, lr)
        if not bar["ok"]:
            bars.append("the state does not give the logged step")
    update_rms, update_rows, first_gap = window(rows)
    if first_gap is not None:
        bars.append(f"log.jsonl lacks step {first_gap} (r̄'s window)")
    if len(lrs) == 1:
        lr_state = next(iter(lrs))
        other = [s for s in range(U_FIRST, U_LAST + 1)
                 if s in rows and not math.isclose(float(rows[s].get("lr", math.nan)), lr_state, rel_tol=1e-9)]
        if other:
            bars.append(f"{len(other)} rows of r̄'s window have another learning rate than the state's {lr_state}"
                        f" (first: step {other[0]})")
    split = None
    if len(lrs) == 1 and update_rows:
        split = d24_math.shortfall_parts(d24_math.window_r(update_rms, lrs.pop(), counts["whole"]["coords"]),
                                         counts["whole"]["f"])
    d4 = {"counts": counts, "split": split, "update_rms": update_rms, "update_rows": update_rows,
          "logged_bar": bar, "bars_failed": bars, "seconds": round(time.time() - t0, 1)}
    if not bars and split is not None:
        d4["words"] = d24_math.d4_words(counts, split)
    return d4


def preflight(repo: Path, run: Path) -> Optional[str]:
    """Why the reader cannot start, or None: it runs from a copy of itself
    inside D24_REPO, the files it imports stand there, and the run's folder
    holds runner.log."""
    try:
        HERE.relative_to(repo.resolve())
    except ValueError:
        return f"this copy ({HERE}) is not inside D24_REPO ({repo}): launch the pinned worktree's d24_read.cmd"
    for rel in ("tools/pg_pass.py", "tools/pg_adam_step.py", "wesnoth_ai/param_groups.py"):
        if not (repo / rel).is_file():
            return f"{repo / rel} does not stand"
    if not (run / "runner.log").is_file():
        return f"{run / 'runner.log'} does not stand"
    return None


def main() -> int:
    repo, run, scratch = env_path("D24_REPO"), env_path("D24_RUN"), env_path("D24_SCRATCH")
    out = Path(os.environ.get("D24_OUT") or HERE)
    poll_s = float(os.environ.get("D24_POLL_S") or d24_guard.POLL_S)
    refused = preflight(repo, run)
    if refused:
        say(f"not started: {refused}")
        return 2
    sys.path.insert(0, str(repo))                 # imported before the wait: a bad repository fails now
    import torch
    torch.set_num_threads(4)
    import d24_math
    from tools.pg_pass import network_of
    from wesnoth_ai.param_groups import named_model_parameters
    say(f"imported from {repo}: torch {torch.__version__}, d24_math from {Path(d24_math.__file__).parent}")
    guard = d24_guard.Guard(run)
    say(f"D2 and D4 at step {STEP:,}: waiting on the guard (run {run}, output {out})")
    r = guard.wait_go(say=lambda m: print(m, flush=True), poll_s=poll_s)
    if r.outcome != "GO":
        write({"ended": r.why}, out)
        say(f"ended: {r.why}")
        return 0
    result: dict = {"go": r.why, "go_time": time.strftime("%Y-%m-%d %H:%M:%S")}
    made: List[Path] = []
    status = 0
    try:
        rows = read_rows(run / "log.jsonl")       # read once at GO: the runner has ended and the run stands
        result["last_logged_step"] = max(rows) if rows else None
        say(f"log.jsonl read: {len(rows):,} rows, the last step {result['last_logged_step']}")
        copies, missing, void = copy_inputs(guard, run, scratch, made)
        result["not_copied"] = missing
        if void:
            result["ended"] = void
            say(f"nothing read: {void}")
            write(result, out)
            return 0

        def load(path: Path):
            return torch.load(path, map_location="cpu", weights_only=True)

        names = None
        try:
            d2, names = read_d2(rows, copies, missing, load, torch, d24_math, network_of, named_model_parameters)
        except Exception as e:                    # written as such; D4 is read all the same
            d2 = {"error": repr(e), "trace": traceback.format_exc()}
        result["d2"] = d2
        say(f"D2: {json.dumps({k: v for k, v in d2.items() if k not in ('averages', 'trace')})}")
        write(result, out)
        try:
            d4 = read_d4(rows, copies, missing, names, load, d24_math)
        except Exception as e:
            d4 = {"error": repr(e), "trace": traceback.format_exc()}
        result["d4"] = d4
        say(f"D4: {json.dumps({k: v for k, v in d4.items() if k in ('not_read', 'error', 'bars_failed', 'split', 'words')})}")
        write(result, out)
    except Exception as e:                        # kept: whatever D2 wrote stays beside the error
        result["error"] = repr(e)
        result["trace"] = traceback.format_exc()
        say(f"error: {e!r}")
        write(result, out)
        status = 1
    finally:
        for p in made:
            try:
                p.unlink(missing_ok=True)
            except OSError as e:
                say(f"could not remove {p}: {e}")
        try:
            scratch.rmdir()                       # only if empty; a leftover is said, not forced
        except OSError:
            pass
    say("done")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
