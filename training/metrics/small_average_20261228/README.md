# Is the average of the small network's rounds better than its last round?

Registered on 2026-12-28, before a game of it. Two matches of about 13 minutes
of the card each, at a stop of the run (`docs/work_plan_20261228.md`, F).

**Why.** The small network stood still over its last 300 rounds: its steps went
on, and what they added was noise. Averaging the weights of many rounds takes
that noise away and keeps what they share. In two published runs of this kind of
training the average stood about 30 to 65 Elo above the last weights
(`docs/literature_20261228.md`, 2). Here it costs nothing: the networks are kept
every 16 rounds.

**The network.** The plain mean of the weights of rounds 736 to 1024, one in
sixteen, 19 networks, widened to the inputs of round 1040
(`tools/widen_unit_rows.py`; `average.py` beside this file). On held-out games
its distance from the networks that played them is about half that of round
1040's or round 1024's network (0.053 nats a decision against 0.107 and 0.097,
over 4,956 decisions), and its win estimate's squared error is the same (0.427
for all three): it is a network that plays, not a broken one.

**The matches,** 800 decisive games each:

1. Against round 1040's network, both sampling their moves as in self-play. It
   answers the question directly; the error is about 12 Elo.
2. Against the reference, sampling, the reference at its own decode: the record's
   scale. Round 1040's network reads +209.6 ± 14.6 there.

**What decides.** The first match at +15 or more with the second not under
round 1040's by more than 20: the average is the teacher from here on
(the plan's A and B), and self-play gets an average as its player. Under +15:
round 1040's network stays the teacher. Nothing is adopted as the reference on
either: that is the user's.

## Results

Both matches played on 2026-12-28, 13:11 to 13:42, 800 decisive games each, no
game without a result, served in fp16 (`result/`).

| match | Elo | games won |
|---|---|---|
| against round 1040's network, both sampling | −20.8 ± 12.3 | 376 of 800 |
| against the reference, sampling | +209.6 ± 14.6 | 616 of 800 |

**The average is not better: round 1040's network stays the teacher.** The first
match is under +15 (and under zero). Against the reference the average reads the
very number round 1040's network reads on the same seeds. That is chance and not
the same games: 62 of the 800 last as many turns; 101 games lost by round 1040's
network are won by the average, and 101 the other way round.

**What it says beyond that.** The arithmetic of
`training/metrics/speed_survey_20261228/algorithm.md` gave an average 11 to 25
Elo over its members, from the noise that the steps leave in the weights. This
average reads −21 ± 12 against a member's successor and 0 ± 12 on the reference's
scale. So the noise in the weights costs little strength here. Two things follow
for self-play: an average as the network that plays is dropped from the plan
until something speaks for it, and a smaller step is not to be expected to free
much strength when the matches flatten.
