"""D2 and D4 at the step-6,000 stop (prereg.md).

Waits on the guard (d24_guard.py, every 60 s, reading files' standing and
times only). At GO it reads log.jsonl once, copies state.pt out of the
run's folder and reads the guard again with state.pt's size and time
unchanged; then D2 from the kept copies and D4 from the copy, which it
deletes. Writes d24.json and d24.txt in this folder, nothing else; its
log goes to d24_read.log through the wrapper.

Run through d24_read.cmd (Idle priority, 4 threads): D24_REPO, the
repository whose code it imports; D24_RUN, the teaching's folder;
D24_SCRATCH, where the copy goes.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d24_guard  # noqa: E402  (stdlib only)

STEP = d24_guard.STEP
U_FIRST, U_LAST = 5801, 6000          # D2's update_norm window (prereg.md, "The scale")
OUT_JSON, OUT_TXT = HERE / "d24.json", HERE / "d24.txt"


def say(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def env_path(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is not set: run through d24_read.cmd")
    return Path(value)


def write(result: dict) -> None:
    result["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    OUT_JSON.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    OUT_TXT.write_text(summary(result), encoding="utf-8")


def summary(r: dict) -> str:
    lines = [f"D2 and D4 at step {STEP:,} (prereg.md), written {r.get('written')}"]
    if r.get("ended"):
        lines.append(f"not read: {r['ended']}")
        return "\n".join(lines) + "\n"
    d2 = r.get("d2")
    if d2:
        lines.append("")
        lines.append("== D2 ==")
        if d2.get("bars_failed"):
            lines.append(f"  BARS FAILED: {'; '.join(d2['bars_failed'])}")
        lines.append(f"  update_norm rms over {U_FIRST:,}-{U_LAST:,}: {d2['update_rms']:.4f}")
        for d in ("0.99", "0.998"):
            e = d2["averages"].get(d)
            if e:
                lines.append(f"  to the {d} average: {e['distance']:.4f}, X {e['x']:.2f};"
                             f" the trunk's share of the square {e['trunk_share_of_square']:.3f}")
                lines.append("    groups: " + ", ".join(f"{k} {v:.4f}" for k, v in e["groups"].items()))
        if d2.get("words"):
            lines.append(f"  words (0.99): {d2['words']}")
    d4 = r.get("d4")
    if d4:
        lines.append("")
        lines.append("== D4 ==")
        if d4.get("not_read"):
            lines.append(f"  not read: {d4['not_read']}")
        else:
            if d4.get("bars_failed"):
                lines.append(f"  BARS FAILED: {'; '.join(d4['bars_failed'])}")
            w = d4["counts"]["whole"]
            lines.append(f"  coordinates {w['coords']:,}: no state {w['no_state']:,}, v = 0 {w['v_zero']:,},"
                         f" sqrt(v_hat) < 10 eps {w['eps10']:,}, idle {w['idle']:,} ({w['idle_share']:.2%});"
                         f" floor count {w['floor_count']:,.0f}; f {w['f']:.2%}")
            lines.append(f"  r_all {w['r_all']:.4f}, r_active {w['r_active']:.4f} (pure noise 0.229);"
                         f" t_max {d4['counts']['t_max']}; tensors below the step {len(d4['counts']['tensors_below_step'])}")
            for k, g in d4["counts"]["groups"].items():
                e10 = g["eps10_share_of_with_gradient"]
                e10_s = "-" if e10 is None else f"{e10:.3%}"
                ra_s = "-" if g["r_active"] is None else f"{g['r_active']:.4f}"
                lines.append(f"    {k}: {g['coords']:,} coords; idle {g['idle_share']:.2%} (less floor"
                             f" {g['idle_less_floor_share']:.2%}); eps10 {e10_s}; r_all {g['r_all']:.4f},"
                             f" r_active {ra_s}")
            bar = d4["logged_bar"]
            lines.append(f"  the state gives the logged step: {'PASS' if bar['ok'] else 'FAIL'}")
            for k, c in bar["checks"].items():
                lines.append(f"    {k}: state {c['state']:.6f}, logged {c['logged']:.6f}, relative {c['relative']:.2e}")
            for k, c in bar["beside"].items():
                lines.append(f"    beside, {k}: {c}")
            if d4.get("words"):
                lines.append(f"  words, eps: {d4['words']['eps']}")
                lines.append(f"  words, idle: {d4['words']['idle']}")
    return "\n".join(lines) + "\n"


def main() -> int:
    repo, run, scratch = env_path("D24_REPO"), env_path("D24_RUN"), env_path("D24_SCRATCH")
    guard = d24_guard.Guard(run)
    say(f"D2 and D4 at step {STEP:,}: waiting on the guard (run {run})")
    r = guard.wait_go(say=lambda m: print(m, flush=True))
    if r.outcome != "GO":
        write({"ended": r.why})
        say(f"ended: {r.why}")
        return 0
    # log.jsonl, read once at GO: the tool has ended and the run stands (d24_guard.py).
    rows = {}
    for line in (run / "log.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("step"), int):
            rows[row["step"]] = row
    say(f"log.jsonl read: {len(rows):,} rows, the last step {max(rows) if rows else None}")
    result = {"go": r.why, "go_time": time.strftime("%Y-%m-%d %H:%M:%S"), "last_logged_step": max(rows) if rows else None}

    # The copy of state.pt, checked against the guard after.
    copy_path, d4_not_read = None, None
    mark0 = guard.state_mark()
    try:
        scratch.mkdir(parents=True, exist_ok=True)
        copy_path = scratch / f"state_{STEP:06d}.pt"
        tmp = scratch / (copy_path.name + ".tmp")
        t0 = time.time()
        shutil.copyfile(run / "state.pt", tmp)
        os.replace(tmp, copy_path)
        mark1, again = guard.state_mark(), guard.read()
        say(f"state.pt copied in {time.time() - t0:.1f} s; the guard after: {again.outcome} ({again.why})")
        if again.outcome != "GO":
            d4_not_read = f"the guard read {again.outcome} after the copy: {again.why}"
        elif mark0 is None or mark0 != mark1:
            d4_not_read = f"state.pt changed across the copy: {mark0} then {mark1}"
        elif copy_path.stat().st_size != mark0[0]:
            d4_not_read = f"the copy holds {copy_path.stat().st_size} bytes, state.pt {mark0[0]}"
    except OSError as e:
        d4_not_read = f"the copy failed: {e}"
    if d4_not_read:
        say(f"D4 not read: {d4_not_read}")

    sys.path.insert(0, str(repo))
    import torch
    torch.set_num_threads(4)
    import d24_math
    from tools.pg_pass import network_of
    from wesnoth_ai.param_groups import named_model_parameters

    def load(path: Path):
        return torch.load(path, map_location="cpu", weights_only=True)

    tag = f"step_{STEP:06d}"
    try:
        # ---- D2 ----
        t0 = time.time()
        leg = load(run / "legs" / tag / "pi.pt")
        encoder, model = network_of(leg, torch.device("cpu"))
        names = [n for n, _ in named_model_parameters(model, encoder)]
        del encoder, model
        bars = []
        missing = d24_math.first_missing(rows, U_FIRST, U_LAST)
        if missing is not None:
            bars.append(f"log.jsonl lacks step {missing}")
        u = [float(rows[s]["update_norm"]) for s in range(U_FIRST, U_LAST + 1) if s in rows]
        update_rms = math.sqrt(sum(x * x for x in u) / len(u)) if u else float("nan")
        if int(leg["teaching"]["step"]) != STEP:
            bars.append(f"the leg's checkpoint is at step {leg['teaching']['step']}")
        w = d24_math.tensors(leg, names)
        averages = {}
        for d in ("0.99", "0.998"):
            path = run / "ema" / tag / f"pi_ema_{d}.pt"
            if not path.is_file():
                if d == "0.99":
                    bars.append(f"{path.name} does not stand")
                continue
            ck = load(path)
            if int(ck["teaching"]["step"]) != STEP:
                bars.append(f"{path.name} is at step {ck['teaching']['step']}")
            missing_names = [n for n in names if n.partition(".")[2] not in ck[f"{n.partition('.')[0]}_state"]]
            if missing_names:
                bars.append(f"{path.name} lacks {missing_names[:3]}")
                continue
            e = d24_math.distance(w, d24_math.tensors(ck, names), names)
            e["x"] = d24_math.scaled(e["distance"], update_rms)
            averages[d] = e
            del ck
        d2 = {"update_rms": update_rms, "update_rows": len(u), "trained_tensors": len(names),
              "averages": averages, "bars_failed": bars, "seconds": round(time.time() - t0, 1)}
        if not bars and "0.99" in averages:
            d2["words"] = d24_math.d2_words(averages["0.99"]["x"])
        result["d2"] = d2
        say(f"D2: {json.dumps({k: v for k, v in d2.items() if k != 'averages'})}")
        say("D2: " + "; ".join(f"{d} {e['distance']:.4f} (X {e['x']:.2f})" for d, e in averages.items()))
        write(result)

        # ---- D4 ----
        if d4_not_read:
            result["d4"] = {"not_read": d4_not_read}
        else:
            t0 = time.time()
            state = load(copy_path)
            bars = []
            if int(state["step"]) != STEP:
                bars.append(f"the state's step is {state['step']}")
            if list(state["names"]) != names:
                bars.append("the state's names are not D2's 188 in order")
            sizes = d24_math.sizes_of(state["checkpoint"], names)
            counts = d24_math.adam_counts(state["optimizer"], names, sizes, STEP)
            if counts["tensors_above_step"]:
                bars.append(f"tensors past the step: {counts['tensors_above_step'][:3]}")
            row = rows.get(STEP)
            if row is None:
                bars.append(f"log.jsonl lacks step {STEP}")
                bar = {"ok": False, "checks": {}, "beside": {}}
            else:
                lrs = {float(g["lr"]) for g in state["optimizer"]["param_groups"]}
                lr = float(row["lr"])
                if lrs != {lr}:
                    bars.append(f"the state's learning rates {sorted(lrs)} against the row's {lr}")
                bar = d24_math.logged_bar(counts, row, lr)
                if not bar["ok"]:
                    bars.append("the state does not give the logged step")
            d4 = {"counts": counts, "logged_bar": bar, "bars_failed": bars, "seconds": round(time.time() - t0, 1)}
            if not bars:
                d4["words"] = d24_math.d4_words(counts)
            result["d4"] = d4
            say(f"D4: whole {json.dumps(counts['whole'])}; the bar {'PASS' if bar['ok'] else 'FAIL'};"
                f" bars failed {bars}")
            del state
        write(result)
    finally:
        if copy_path is not None:
            for p in (copy_path, copy_path.with_name(copy_path.name + ".tmp")):
                try:
                    p.unlink(missing_ok=True)
                except OSError as e:
                    say(f"could not remove {p}: {e}")
    say("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
