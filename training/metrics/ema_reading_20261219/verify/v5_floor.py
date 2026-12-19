"""v5: how much of the u-tied part of the probe's noise each average keeps,
read on the logged update sizes themselves rather than on an AR(1) of 12
steps, and the draft's expected size ("a floor", lines 153 and 160) with
it; and ū's centring identity at the counted rows."""
import numpy as np

from vcommon import COEF, schedule_weights, update_squares

SQ = update_squares(4624)
u = SQ[2000:4600]                                   # steps 2,001-4,600
u20 = np.convolve(u, np.ones(20) / 20, mode="valid")
print(f"== u20 over steps 2,020-4,600: mean {u20.mean():.5f}, sd {u20.std():.5f}; 10th percentile {np.percentile(u20, 10):.5f}")
# the data hold 2,581 windows, so the longest average read is 1,500 updates (0.99 is steady from about 1,000)
for decay, n in ((0.99, 200), (0.99, 1000), (0.998, 1000), (0.998, 1500)):
    w = schedule_weights(decay, n)[::-1]            # w[0] the newest iterate
    m = len(w)
    avg = np.array([w @ u20[i - m + 1:i + 1][::-1] for i in range(m - 1, len(u20))])
    cur = u20[m - 1:]
    kept = avg.var() / cur.var()
    resid = cur - avg
    print(f"  {decay} after {n} updates: the average keeps {100 * kept:.1f}% of u20's variance (n {len(avg)}); "
          f"sd of 3.0 x (u20_P - the average's u) {COEF * resid.std():.4f} nats; corr(u20_P, average's u) "
          f"{np.corrcoef(cur, avg)[0, 1]:+.2f}")

print("\n== The expected size at 0.99 with the kept fraction read on u (the draft: (1 - 0.05..0.15) x 0.027 - lag)")
size = COEF * (0.0536 - 0.0445)                     # the draft's 0.027 (line 464)
for k in (0.05, 0.15, 0.20, 0.30):
    for lag in (0.0012, 0.0018, 0.0049):
        print(f"  kept {k:.2f}, lag {lag}: {(1 - k) * size - lag:+.4f}")

print("\n== u-bar's span against the windows' centres (S = 5,000)")
for decay, first in ((0.99, 5200), (0.998, 6000)):
    rows = [first + 200 * i for i in range(16)]
    centres = np.mean([p - 9.5 for p in rows])
    span = (rows[0] - 19 + rows[-1]) / 2
    print(f"  {decay}: windows' mean centre {centres:.1f}, span's centre {span:.1f}")
