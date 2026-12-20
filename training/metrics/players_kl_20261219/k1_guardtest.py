"""A check of k1_read's guard path: the guard is made to close once, at a
time step inside the group, and the reading must come out the same as an
uninterrupted one (s1039's self-check row in checks.jsonl). Its row goes to
k1_test/, not to this folder's logs. Run through k1_guardtest.cmd (Idle
priority, 4 threads, K1_REPO and K1_RUNS set)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import k1_read  # noqa: E402

calls = {"n": 0}
real = k1_read.blocked


def closes_once():
    calls["n"] += 1
    return "a test closing of the guard" if calls["n"] == 50 else real()


def main() -> int:
    import logging
    import torch
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    torch.set_num_threads(k1_read.THREADS)
    torch.set_num_interop_threads(1)
    k1_read.blocked = closes_once
    k1_read.HERE = HERE / "k1_test"
    k1_read.HERE.mkdir(exist_ok=True)
    config = json.loads((k1_read.RUN / "config.json").read_text(encoding="utf-8"))
    out = k1_read.read_one("s1039", "self_check", config, None, None, False)
    rows = [json.loads(x) for x in (HERE / "checks.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    # checks.jsonl also holds k1_pair's rows, which name networks "a" and "b", not "net"
    before = [r for r in rows if r.get("net") == "s1039" and r.get("mode") == "self_check"][0]
    same = all(out[k] == before[k] for k in ("teacher_kl", "policy_ce", "value_ce", "decisions"))
    print(json.dumps({"guard_calls": calls["n"], "interrupted_at": 50, "same_as_uninterrupted": same,
                      "kl": out["teacher_kl"], "kl_before": before["teacher_kl"]}))
    return 0 if same and calls["n"] > 50 else 1


if __name__ == "__main__":
    raise SystemExit(main())
