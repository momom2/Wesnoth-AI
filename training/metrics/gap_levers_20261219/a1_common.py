"""Shared readers for the a1_* scripts: plain python and numpy over this
folder's copies of the teaching's log.jsonl, probe.jsonl, legs.json and
teach.log (copied from C:/Users/momom2/wesnoth_runs/large_network/teaching
at 22:07 on 2026-12-19; the log to step 4,925, the probes to 4,900).
No torch and no repository import."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAST_STEP = 4925          # the copy's last row; every script cuts here so later copies change nothing
MODULES = ("encoder", "trunk", "actor_head", "type_head", "target_proj", "weapon_head", "value_head",
           "memory_initial", "memory_slots", "memory_write")
# Pins and code moves named in docs/large_network_prereg_20261204.md (departures 12-14): first step on each.
PIN_STEPS = {4211: "departure 12 (b4717c21)", 4415: "departure 13 (9bb85614)", 4623: "departure 14 (554355c3)"}


def rows(name: str = "log.jsonl", last: int = LAST_STEP):
    out = []
    for line in (HERE / name).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["step"] <= last:
                out.append(r)
    return out


def table(rs, keys):
    """{key: float array} over rows; NaN where a row lacks the key."""
    return {k: np.array([float(r[k]) if r.get(k) is not None else np.nan for r in rs]) for k in keys}


def log_table(last: int = LAST_STEP):
    rs = rows("log.jsonl", last)
    keys = ("step", "chunk", "group", "game_sides", "decisions", "shadow", "time_steps", "policy_ce",
            "teacher_kl", "value_ce", "value_se", "teacher_value_se", "lr", "grad_norm", "update_norm",
            "loss_scale", "seconds", "apply_seconds")
    t = table(rs, keys)
    t["layers_together"] = np.array([1.0 if r.get("layers_together") is True else
                                     (0.0 if r.get("layers_together") is False else np.nan) for r in rs])
    for m in MODULES:
        t["u_" + m] = np.array([float(r["update_norms"].get(m, np.nan)) for r in rs])
    t["time"] = [r["time"] for r in rs]
    return t


def probe_table(last: int = LAST_STEP):
    rs = rows("probe.jsonl", last)
    return table(rs, ("step", "game_sides", "decisions", "policy_ce", "teacher_kl", "value_ce", "value_se",
                      "teacher_value_se", "seconds"))


def process_starts(last: int = LAST_STEP):
    """[(first step a process logged, the header's time)] from teach.log: each
    '====' header line opens a process; its first 'step N:' line is where it
    went on. Processes that logged no step (a STOP standing) are left out."""
    starts, pending = [], None
    step_re = re.compile(r"pg_teach INFO step (\d+): ")
    for line in (HERE / "teach.log").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("===="):
            pending = line[5:24]
            continue
        if pending is not None:
            m = step_re.search(line)
            if m:
                s = int(m.group(1))
                if s <= last:
                    starts.append((s, pending))
                pending = None
    return starts


def wmean(x, w):
    w = np.asarray(w, float)
    return float(np.sum(np.asarray(x, float) * w) / np.sum(w))


def block_means(step, x, w, width, first=1, last=LAST_STEP):
    """Means of x weighted by w over blocks [a, a+width-1] from `first`; each
    placed at its last step. Only whole blocks."""
    out = []
    a = first
    while a + width - 1 <= last:
        sel = (step >= a) & (step <= a + width - 1)
        if sel.sum():
            out.append((a + width - 1, wmean(x[sel], w[sel]), int(sel.sum()), float(np.sum(w[sel]))))
        a += width
    return out
