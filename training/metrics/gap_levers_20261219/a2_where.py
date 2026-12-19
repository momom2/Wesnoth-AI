"""Audit A2: where on the probe's decisions the student (step 4,000) stands
far from a teacher-level network (s1040), from the players' KL study's
per-decision pair rows (a copy of
training/metrics/players_kl_20261219/k1_rows/pair_s1040_leg4000.json.gz).

Fields used: kind (0 attack, 1 move, 2 recruit, 3 end_turn), index in the
game-side, n_legal, d_a and d_b (the player's logged log p less s1040's,
less the student's), kl_ab (exact KL(s1040 || student)), H_a, H_b,
H_player. Plain Python and numpy."""
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = json.load(gzip.open(HERE / "pair_s1040_leg4000.json.gz", "rt"))
KIND = {0: "attack", 1: "move", 2: "recruit", 3: "end_turn"}

kind = np.array([r["kind"] for r in rows])
idx = np.array([r["index"] for r in rows])
nl = np.array([r["n_legal"] for r in rows], dtype=float)
da = np.array([r["d_a"] for r in rows])
db = np.array([r["d_b"] for r in rows])
kab = np.array([r["kl_ab"] for r in rows])
Ha = np.array([r["H_a"] for r in rows])
Hb = np.array([r["H_b"] for r in rows])
Hp = np.array([r["H_player"] for r in rows])
side_key = [f"{r['game']}:{r['side']}" for r in rows]

# the place in the turn: decisions since the side's last end_turn
in_turn = np.zeros(len(rows), dtype=int)
prev_key, count = None, 0
for i, (k, kd) in enumerate(zip(side_key, kind)):
    if k != prev_key:
        count, prev_key = 0, k
    in_turn[i] = count
    count = 0 if kd == 3 else count + 1
# turn number of the side
turn = np.zeros(len(rows), dtype=int)
prev_key, t = None, 0
for i, (k, kd) in enumerate(zip(side_key, kind)):
    if k != prev_key:
        t, prev_key = 0, k
    turn[i] = t
    if kd == 3:
        t += 1

n = len(rows)
gap = db - da
print(f"{n} decisions; student KL (mean d_b) {db.mean():.4f}, s1040 (mean d_a) {da.mean():.4f}, gap {gap.mean():.4f}; "
      f"exact KL(s1040 || student) {kab.mean():.4f}; entropies: s1040 {Ha.mean():.3f}, student {Hb.mean():.3f}, "
      f"player {Hp.mean():.3f}")


def table(title, groups):
    print(f"\n{title}")
    print(f"   {'group':<22}{'n':>6}{'share of gap':>14}{'gap/dec':>9}{'KL(s1040||st)':>15}{'H_s1040':>9}{'H_student':>11}{'H_player':>10}")
    for name, m in groups:
        if m.sum() == 0:
            continue
        print(f"   {name:<22}{m.sum():>6}{gap[m].sum() / gap.sum() * 100:>13.1f}%{gap[m].mean():>9.3f}{kab[m].mean():>15.3f}"
              f"{Ha[m].mean():>9.3f}{Hb[m].mean():>11.3f}{Hp[m].mean():>10.3f}")


table("by kind", [(KIND[k], kind == k) for k in (1, 0, 2, 3)])
table("by legal actions", [(f"{lo}-{hi}", (nl >= lo) & (nl < hi)) for lo, hi in
                           ((1, 10), (10, 50), (50, 150), (150, 400), (400, 5000))])
table("by the player's entropy at the decision", [(f"H_player {lo}-{hi}", (Hp >= lo) & (Hp < hi)) for lo, hi in
                                                  ((0, 0.1), (0.1, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 9.0))])
table("by place in the turn (decisions since the side's last end_turn)",
      [("first of the turn", in_turn == 0), ("2nd-3rd", (in_turn >= 1) & (in_turn <= 2)),
       ("4th-8th", (in_turn >= 3) & (in_turn <= 7)), ("9th on", in_turn >= 8)])
table("moves only, by place in the turn",
      [("first of the turn", (kind == 1) & (in_turn == 0)), ("2nd-3rd", (kind == 1) & (in_turn >= 1) & (in_turn <= 2)),
       ("4th-8th", (kind == 1) & (in_turn >= 3) & (in_turn <= 7)), ("9th on", (kind == 1) & (in_turn >= 8))])
table("by the side's turn", [(f"turns {lo}-{hi}", (turn >= lo) & (turn <= hi)) for lo, hi in
                            ((0, 2), (3, 6), (7, 12), (13, 20), (21, 99))])
# how much of the student's excess is spread (entropy) rather than a wrong mode:
# for decisions where s1040 is near-certain, KL(s1040||student) ~ -log q(s1040's mode)
sure = Ha < 0.1
print(f"\nwhere s1040 is near-certain (H_s1040 < 0.1): {sure.sum()} decisions ({sure.mean()*100:.1f}%), "
      f"KL(s1040||student) there {kab[sure].mean():.3f}, i.e. the student gives s1040's choice about "
      f"{np.exp(-kab[sure].mean()):.2f} of its mass on average (geometric); student entropy there {Hb[sure].mean():.3f}")
print(f"student entropy over s1040's, all decisions: {Hb.mean() / Ha.mean():.2f}x; moves {Hb[kind == 1].mean():.3f} vs "
      f"{Ha[kind == 1].mean():.3f}")
# correlation of the gap with the log of the legal count, within moves
m = kind == 1
c = np.corrcoef(np.log(nl[m]), gap[m])[0, 1]
c2 = np.corrcoef(np.log(nl[m]), kab[m])[0, 1]
print(f"moves: correlation of log(legal actions) with the gap {c:.3f}, with KL(s1040||student) {c2:.3f}")
