"""Independent loader: reads log.jsonl itself (read-only), keeps steps <= 4,530 (the draft's cut)."""
import json
from datetime import datetime

import numpy as np

LOG = r"C:\Users\momom2\wesnoth_runs\large_network\teaching\log.jsonl"
CUT = 4530


def load(cut=CUT):
    rows = []
    with open(LOG, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("step") is None or r["step"] > cut:
                continue
            rows.append((int(r["step"]), float(r["decisions"]), float(r["teacher_kl"]),
                         float(r.get("seconds", float("nan"))), r["time"]))
    steps = np.array([r[0] for r in rows])
    dec = np.array([r[1] for r in rows])
    kl = np.array([r[2] for r in rows])
    sec = np.array([r[3] for r in rows])
    times = [datetime.strptime(r[4], "%Y-%m-%d %H:%M:%S") for r in rows]
    return steps, dec, kl, sec, times


class Win:
    def __init__(self, steps, dec, kl):
        order = np.argsort(steps, kind="stable")
        self.s = steps[order]
        self.d = dec[order]
        self.k = kl[order]
        self.cd = np.concatenate([[0.0], np.cumsum(self.d)])
        self.cdk = np.concatenate([[0.0], np.cumsum(self.d * self.k)])
        assert np.all(np.diff(self.s) == 1), "steps not consecutive"
        self.first = int(self.s[0])

    def mean(self, lo, hi):
        """Decision-weighted mean of teacher_kl over steps lo..hi inclusive."""
        i0 = lo - self.first
        i1 = hi - self.first + 1
        return (self.cdk[i1] - self.cdk[i0]) / (self.cd[i1] - self.cd[i0])

    def umean(self, lo, hi):
        i0 = lo - self.first
        i1 = hi - self.first + 1
        return float(np.mean(self.k[i0:i1]))
