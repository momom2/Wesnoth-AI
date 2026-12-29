# Which optimizer copies a teacher in the fewest decisions

Registered on 2026-12-29 at 21:20, before it ran on the card (`docs/work_plan_20261228.md`, A; the larger network's
departure 26).

**Why.** The larger network's teaching in the turn form will hold the card for days: a decision costs it 25 to 37 ms. It
steps with Adam at 1e-4, as its first 10,800 steps did. For transformers that learn from nothing, Muon is reported to need
about half of Adam's compute ([arXiv 2502.16982](https://arxiv.org/abs/2502.16982)); the same authors saw no clear gain from
it on a network that Adam had trained. In self-play it was no better here (`docs/status.md`), where a step is mostly noise.
Copying whole laws has three to four times less noise than copying single moves (`../lesson_noise_20261228`).

**What runs** (`teach_optimizer.py`). The small network stands in for the larger one: round 1040's weights with the upper
four of the eight layers made new, 2.9 nats a decision from what they were. It is taught round 1040's whole laws in the turn
form, hexes within 5 of a changed unit read again, on the games of rounds 1028 to 1040: 300 steps of four game-sides,
rate falling along a cosine to a twentieth. Four arms, the same games in the same order: Adam and Muon, each at 1e-4 and
3e-4. Muon takes the trunk's matrices, with steps scaled to the size of Adam's, and Adam the rest.

**What decides.** The distance from the teacher's laws on 16 held-out game-sides after step 300. An arm at 0.95 of the
distance of Adam at 1e-4 or less is tried on the larger network itself: the first 150 steps of its teaching are taken both
ways from the same start, and the nearer one goes on. If none is, the teaching keeps Adam at 1e-4.

**What to expect.** Muon at 1e-4: 0.85 to 0.95. Whether a higher rate alone does as much is what the arms at 3e-4 are for.

It takes a little over an hour of the card. It is a reading of how fast the copying goes, and says nothing about strength.
