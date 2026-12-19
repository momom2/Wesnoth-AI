# The players' KL to teacher-level networks: registration

Written 2026-12-19 14:52, while the sanity reading (leg4000 against
probe.jsonl's step-4,000 row) ran and before any probe reading of a
small network. Nothing beyond the one-game timing reads in checks.jsonl
had been read.

## What is measured
- K(r): the teaching probe's teacher_kl (8 held-out games, 15 game-sides,
  4,956 decisions) with the stored simple-loop network of round r as the
  reading network, through the probe's own pass (tools/pg_teach.py
  `TeachPass`, k1_read.py), on the CPU in float32.
- K_teacher: the mean of K(r) over the teacher-level networks read
  (rounds 736 to 1040), with their spread and minimum; K(1040) and K(1024)
  named, the two with raw:t1 matches against the reference (+209.6 ± 14.6
  and +203.5 ± 14.4).
- The paired difference student - r on the same decisions (leg4000,
  k1_rows), clustered by game.
- KL(1040 || 1039) and KL(1039 || 1040), exact by the chain rule over the
  factors on the probe's decisions (k1_pair.py): how far two networks of
  one level, a round apart, disagree.
- If time allows: K for the large network at legs 1,000, 2,000 and 3,000.

## The sanity bar
leg4000 read here must match probe.jsonl's step-4,000 row: the same 15
game-sides and 4,956 decisions, teacher_kl and policy_ce within 0.005
nats. If not, nothing else is read until the cause is found.

## How the outcome is read (the plan's numbers)
- The forecast's teacher point, KL 0.483 on its step-game windows, is
  about 0.52 to 0.54 on the probe's scale (the probe read 1.07 to 1.12
  times those windows at legs 1 to 4). A probe-scale map fitted to the four
  leg matches (Elo = 529.0 - 656.5 KL) puts +195.6 at 0.51.
- K_teacher at or above about 0.70 (the fitted floor): the players'
  disagreement explains the floor; the premise holds.
- K_teacher at or below about 0.5: a single teacher-level network matches
  the players at least as closely as the map needs; the 0.70 floor belongs
  to the student or the teaching, not to the players' mixture.
- Between: partial.
