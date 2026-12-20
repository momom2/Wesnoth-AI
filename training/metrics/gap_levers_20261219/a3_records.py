"""a3: the players' logged laws on a sample of taught game records (44
games_self records, 4 from each of rounds 610, 650, ..., 1010, copied into
a3_rec/). Plain python and numpy: no torch, no repository import.

A decision's entry (tools/decision_log.py:10-31) holds logp, H, p_end,
p_att, p_rec and p_att_actor of the player's law. The actor factor's slots
are units, recruit options and the end of the turn (wesnoth_ai/pg_loss.py:
297-312), so the split of the actor's mass into (end, recruits, units) =
(p_end, p_rec, 1 - p_end - p_rec) is known exactly, and so is the attack
share of the sampled unit's mass (p_att_actor). The cross-entropy's parts
on those two choices could take the player's exact law in place of the one
sample, an unbiased change (Rao-Blackwell). This measures how much of the
players' entropy, and of their logit-space label noise, those parts hold.
"""
from __future__ import annotations

import glob
import gzip
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = {0: "attack", 1: "move", 2: "recruit", 3: "end_turn"}


def ent(ps):
    return -sum(p * math.log(p) for p in ps if p > 0)


H, lp, kind, n, Hg, Gg, Ht, Gt, rnd = [], [], [], [], [], [], [], [], []
files = sorted(glob.glob(os.path.join(HERE, "a3_rec", "round_*", "*.game.jsonl.gz")))
for path in files:
    r = int(os.path.basename(os.path.dirname(path)).split("_")[1])
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rec = json.loads(f.readline())
    for d in rec["decisions"]:
        pe, pr = float(d["p_end"]), float(d["p_rec"])
        pu = max(0.0, 1.0 - pe - pr)
        H.append(float(d["H"]))
        lp.append(float(d["logp"]))
        kind.append(int(d["action"][1]))
        n.append(int(d["n"]))
        Hg.append(ent((pe, pr, pu)))
        Gg.append(1.0 - (pe * pe + pr * pr + pu * pu))
        pa = d["p_att_actor"]
        if pa is None or (isinstance(pa, float) and math.isnan(pa)):
            Ht.append(0.0)
            Gt.append(0.0)
        else:
            pa = float(pa)
            Ht.append(ent((pa, 1.0 - pa)))
            Gt.append(2.0 * pa * (1.0 - pa))
        rnd.append(r)
H, lp, kind, n = map(np.array, (H, lp, kind, n))
Hg, Gg, Ht, Gt, rnd = map(np.array, (Hg, Gg, Ht, Gt, rnd))
print(f"records {len(files)}, decisions {len(H)} (both sides of self-play games: each a taught side)")
c = np.exp(lp)
print(f"players: mean H {H.mean():.4f}, mean -logp {-lp.mean():.4f}, sum p^2 {c.mean():.4f} -> label noise {1 - c.mean():.4f}")
print(f"  H < 0.1: {np.mean(H < 0.1):.3f} of decisions; H < 0.5: {np.mean(H < 0.5):.3f}")
for k, name in KINDS.items():
    m = kind == k
    print(f"  {name:8s} {m.mean():.3f} of decisions, H {H[m].mean():.3f}, gini {1 - c[m].mean():.3f}, "
          f"entropy share {H[m].sum() / H.sum():.3f}")
print("\nthe exactly known parts (mean over decisions):")
print(f"  slot split (end / recruits / units): entropy {Hg.mean():.4f} ({Hg.mean() / H.mean():.3f} of H), gini {Gg.mean():.4f}")
print(f"  attack share of the sampled unit:    entropy {Ht.mean():.4f} ({Ht.mean() / H.mean():.3f} of H), gini {Gt.mean():.4f}")
print(f"  together: {(Hg.mean() + Ht.mean()) / H.mean():.3f} of the players' entropy; the rest, "
      f"{H.mean() - Hg.mean() - Ht.mean():.4f} nats, is which unit or recruit, and where")
print("\nby round (records' players' mean H, label noise):")
for r in sorted(set(rnd.tolist())):
    m = rnd == r
    print(f"  round {r}: {m.sum():5d} dec., H {H[m].mean():.3f}, 1 - sum p^2 {1 - c[m].mean():.3f}")
