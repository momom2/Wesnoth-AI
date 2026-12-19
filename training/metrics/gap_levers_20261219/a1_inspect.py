"""What the copies hold: keys, ranges, group sizes, the schedule, the loss
scale, the layers mode, the process starts, the probes."""
import json
from collections import Counter

import numpy as np

from a1_common import HERE, log_table, probe_table, process_starts, rows

rs = rows()
keys = Counter(k for r in rs for k in r)
print("log rows", len(rs), "steps", rs[0]["step"], "-", rs[-1]["step"])
print("keys (count of rows holding each):", dict(keys))
print("update_norms keys:", sorted({k for r in rs for k in r["update_norms"]}))
t = log_table()
s = t["step"]
print("steps contiguous:", bool(np.all(np.diff(s) == 1)))
for k in ("game_sides", "decisions", "time_steps", "shadow", "seconds", "grad_norm", "update_norm",
          "teacher_kl", "policy_ce", "value_ce", "loss_scale"):
    x = t[k]
    print(f"{k:12s} min {np.nanmin(x):10.4g} p10 {np.nanpercentile(x,10):10.4g} median {np.nanmedian(x):10.4g} "
          f"p90 {np.nanpercentile(x,90):10.4g} max {np.nanmax(x):10.4g} mean {np.nanmean(x):10.4g}")
print("game_sides counts:", dict(Counter(t["game_sides"].astype(int))))
post = s > 1000
print("game_sides counts after 1000:", dict(Counter(t["game_sides"][post].astype(int))))
print("decisions by game_sides (after 1000): ",
      {k: (int(np.median(t["decisions"][post & (t["game_sides"] == k)])),
           int(np.sum(post & (t["game_sides"] == k)))) for k in (1, 2, 3, 4)})
print("decisions/time_steps median by sides (after 1000):",
      {k: round(float(np.median((t["decisions"] / t["time_steps"])[post & (t["game_sides"] == k)])), 3)
       for k in (1, 2, 3, 4) if np.any(post & (t["game_sides"] == k))})
lr = t["lr"]
print("lr at steps 1,2,99,100,101,4925:", [lr[i] for i in (0, 1, 98, 99, 100, -1)],
      "distinct after 100:", sorted(set(np.round(lr[s >= 100], 12))))
ls = t["loss_scale"]
ch = np.flatnonzero(np.diff(ls) != 0)
print("loss scale changes (step: before->after):", [(int(s[i + 1]), ls[i], ls[i + 1]) for i in ch][:40],
      "n", len(ch))
lt = t["layers_together"]
known = ~np.isnan(lt)
print("layers_together present from step", int(s[known][0]) if known.any() else None,
      "true", int(np.nansum(lt)), "false", int(np.sum(lt == 0)))
sw = [i for i in range(1, len(lt)) if (lt[i] != lt[i - 1]) and not (np.isnan(lt[i]) and np.isnan(lt[i - 1]))]
print("layers mode switches (first step of new mode, value):", [(int(s[i]), lt[i]) for i in sw])
ps = process_starts()
print("process starts (first step logged, header time):", len(ps))
for p in ps:
    print("  ", p)
pt = probe_table()
print("probes:", len(pt["step"]), "steps", pt["step"].astype(int).tolist())
print("probe decisions distinct:", sorted(set(pt["decisions"].astype(int))))
print("probe policy_ce - teacher_kl range:", float(np.min(pt["policy_ce"] - pt["teacher_kl"])),
      float(np.max(pt["policy_ce"] - pt["teacher_kl"])))
print("step rows policy_ce - teacher_kl (the players' own -log p a decision): median",
      float(np.median(t["policy_ce"] - t["teacher_kl"])))
legs = json.loads((HERE / "legs.json").read_text())
print("legs:", [(g["step"], g["decisions"], round(g["elo"], 1), round(g["se"], 1)) for g in legs])
cum = np.cumsum(t["decisions"])
print("cumulative decisions at 1000,2000,3000,4000:", [int(cum[s == k][0]) for k in (1000, 2000, 3000, 4000)],
      "at last:", int(cum[-1]))
print("chunks: first", int(t["chunk"][0]), "last", int(t["chunk"][-1]))
