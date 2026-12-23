"""Whether the larger network's win estimate has moved since step 3,000, from the run's own readings.

- The steps' own games (log.jsonl), new to the network at each step: its squared error against the results less the
  players', by 500 steps, its slope, and its value around the steps whose copies were read elsewhere.
- The probe's fixed games (probe.jsonl): the error by 1,000 steps, its slope, and how far one copy stands from the
  next.

    python log_gap.py [LAST STEP]
"""

import json
import sys

import numpy as np

RUN = "C:/Users/momom2/wesnoth_runs/large_network/teaching/"


def rows(name, last):
    """{step: its row}, the last one written for a step."""
    out = {}
    for line in open(RUN + name, encoding="utf-8"):
        r = json.loads(line)
        if "value_se" in r and r["step"] <= last:
            out[r["step"]] = r
    return out


def mean(g, w):
    m = (w * g).sum() / w.sum()
    return m, np.sqrt((w**2 * (g - m) ** 2).sum()) / w.sum()


def slope(x, y, w):
    """(slope per 1,000 steps, its standard error, robust to unequal noise)."""
    X = np.stack([np.ones(len(x)), (x - x.mean()) / 1000], 1)
    inverse = np.linalg.inv((X * w[:, None]).T @ X)
    b = inverse @ (X * w[:, None]).T @ y
    e = (w * (y - X @ b))[:, None] * X
    return b[1], np.sqrt((inverse @ (e.T @ e) @ inverse)[1, 1])


def main():
    last = int(sys.argv[1]) if len(sys.argv) > 1 else 7000
    log = rows("log.jsonl", last)
    s = np.array(sorted(log))
    own, players, w, kl = (np.array([log[i][k] for i in s], float)
                           for k in ("value_se", "teacher_value_se", "decisions", "teacher_kl"))
    print("the steps' own games, weighted by decisions: steps, its error, the players', the gap, the moves' KL")
    for a in range(0, last, 500):
        m = (s > a) & (s <= a + 500)
        g, e = mean((own - players)[m], w[m])
        print(f"  {a + 1:5d}-{a + 500:5d}  {mean(own[m], w[m])[0]:.3f}  {mean(players[m], w[m])[0]:.3f}  {g:+.3f} +- {e:.3f}"
              f"  {mean(kl[m], w[m])[0]:.3f}")
    m = s > 3000
    print("  slope of the gap from step 3,001: {:+.4f} +- {:.4f} per 1,000 steps".format(
        *slope(s[m].astype(float), (own - players)[m], w[m])))
    m = s > 5500
    print("  the gap over steps 5,501 on: {:.3f} +- {:.3f}".format(*mean((own - players)[m], w[m])))
    for at in (3000, 6000):
        m = (s > at - 25) & (s <= at + 25)
        print("  the gap over the 50 steps around step {}: {:.3f} +- {:.3f}".format(at, *mean((own - players)[m], w[m])))
    probe = rows("probe.jsonl", last)
    s = np.array(sorted(probe))
    v = np.array([probe[i]["value_se"] for i in s])
    print(f"the probe's {probe[s[0]]['game_sides']} fixed game-sides, the players' error {probe[s[0]]['teacher_value_se']:.3f}")
    for a in range(2000, last, 1000):
        q = v[(s > a) & (s <= a + 1000)]
        print(f"  {a + 1}-{a + 1000}: {q.mean():.3f} +- {q.std(ddof=1) / len(q)**0.5:.3f}, one copy's {q.std(ddof=1):.3f}, n {len(q)}")
    m = s > 3000
    print("  from step 3,001: one copy's error stands {:.3f} from the mean; slope {:+.4f} +- {:.4f} per 1,000 steps".format(
        v[m].std(ddof=1), *slope(s[m].astype(float), v[m], np.ones(m.sum()))))


if __name__ == "__main__":
    main()
