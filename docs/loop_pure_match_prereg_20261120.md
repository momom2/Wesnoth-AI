# Pre-registration: a simple-loop network at the reference's decode (2026-11-20)

**Status:** played 2026-11-20. Round 208's network reads +152.2 ± 13.5
Elo over `own2` at the reference's decode, +37.5 ± 15.0 over the start
network: 2.5 standard errors, under the registered 3, so no change is
read. See "Results".

**A second match is registered (2026-12-16), not played:** the loop's
last network, round 1040's. See "A second match" at the end.

## Why

Every match of the simple loop so far has its network sampling at
temperature 1 against the reference at its pinned decode
(`docs/simple_loop_prereg_20261117.md`). That reading mixes the weights
and the decode. The start network reads +114.7 ± 6.5 Elo over `own2` at
the reference's decode (3,200 decisive games) and +39.2 ± 12.4 when it
samples, so sampling cost it about 75 Elo. The loop's sampled readings
have since risen by 50 to 95 Elo. That rise can be new skill, or the
network learning to play well when sampled, which the decode gave it
before. No simple-loop network has been played at the reference's decode.

The user approved the match on 2026-11-20 ("1) Approved.").

## What runs

- **The candidate:** the loop's network after round 208
  (`wesnoth_runs\simple_loop\round_0208\pi.pt`, SHA-256 `34358619…dc6aa`),
  the latest a match has read (+92.3 ± 12.7 sampling).
- **The match:** `scripts/match_local.py --label s0208 --checkpoint <that
  file> --out wesnoth_runs\match_s0208_pure`, under the ROCm venv with
  `HIP_VISIBLE_DEVICES=1`. It is a PURE match: both sides at the
  reference's decode (`raw:t0+eo-1.5`) and 64 memory slots, the candidate
  on side A, 800 decisive games from seed 900000 on the Ladder pool, fp16
  serving.
- **The simple loop is paused for it** (one heavy GPU job at a time): a
  STOP file ends the run after its current tool, and the same command
  resumes it when the match is done. Nothing of the loop changes.

## What is measured

The candidate's Elo over `own2` with its standard error, fitted on the
decisive games (`<out>\result.json`).

## The number that decides

D is the candidate's reading less the start network's +114.7. Its
standard error is the two in quadrature, about 14.5 with a match of 800.

- **D above +3 standard errors (about +44):** the loop improved the
  network's play at the reference's decode.
- **D below −3 standard errors:** it plays worse at that decode than the
  network it started from.
- **Otherwise no change is read.** One match of 800 cannot read a change
  under about 44 Elo, and the result says so.

It is a PURE match of at least 800 decisive games, the kind an adoption
has rested on, but nothing is adopted by it: that is the user's decision.

## What it does not show

- The loop's network was trained to sample with no end-of-turn offset.
  The reference's decode adds an offset of −1.5 to its end-of-turn logit.
  A network that has learned its own end-of-turn timing may be helped or
  hurt by an offset fitted on another network. A second match at plain
  argmax (`raw:t0`) would separate that, and is not part of this run.
- Round 208 is one network. Round 144 read highest when sampling
  (+134.8 ± 13.2) and may differ.

## Kill criteria

1. A display-driver reset stops the match (the tool does it).
2. Past 23 minutes, 1.5 times the README's 15, the match is inspected.

## Results

**Round 208's network reads +152.2 ± 13.5 Elo over `own2` at the
reference's decode** (565 wins and 235 losses of 800 decisive games, none
without a result; `wesnoth_runs\match_s0208_pure\result.json`).

- **D is +37.5 ± 15.0, or 2.5 standard errors.** That is under the
  registered 3, so by the rule no change is read. The reading leans to a
  gain and does not establish one: a match of 800 cannot read a change
  under about 45 Elo.
- **The same network reads +92.3 ± 12.7 when it samples.** Sampling
  costs it 59.9 ± 18.5 Elo, against the 75.5 ± 14.0 it cost the start
  network. The two costs differ by 15.6 ± 23.2: no change in what
  sampling costs is read either.
- So the question this match was for stays open at this size. The loop's
  sampled gain at round 208 was +53.1 ± 17.7 over the start, and its gain
  at the reference's decode is +37.5 ± 15.0. Both readings are compatible
  with one gain of about 40 to 50 Elo carried by the weights, and with
  less.
- Nothing is adopted. +152.2 ± 13.5 is above every reading at the
  reference's decode that `docs/status.md` records (round 22's +114.7 ±
  6.5 was the highest), on one match of 800.

**The run's pause.** The STOP file was written at 15:05:40. The run ended
at 15:13:20, after round 216's pass and before its step. The match played
from 15:13:40 to 15:26:11 (12 min 31 s; the 23-minute limit was not
reached and no display-driver reset is logged), and its fit was read at
15:26:13. The run was started again at 15:26:28 and took up round 216's
step from its markers.

## A second match, registered 2026-12-16: the loop's last network

**Status:** played on 2026-12-16 from 10:58, after the machine's restart,
in the pause of the teaching taken for the order test
(`docs/large_network_prereg_20261204.md`, 2026-12-16). The registration
first said the pause waited for the user's word. Their word of that
morning was that a step like this one is not to wait for them, so the
match is played without asking: written here before it starts. Nothing
else of the registration changes.

### Why

- **The sampled readings have gone on rising.** Round 208's network read
  +92.3 ± 12.7 when it sampled. The 26 matches of rounds 624 to 1024
  average +195.6 ± 2.8, and round 1040's reads +209.6 ± 14.6
  (`docs/audit_fixes_prereg_20261125.md`, `docs/status.md`).
- **The policy has also grown more deterministic.** The mean log
  probability it gave the action it sampled went from −1.19 at round
  1 to −0.93 at round 193 and −0.66 at round 737, and is level
  since (`docs/audit_fixes_prereg_20261125.md`, "What the steps add up
  to"). A policy that concentrates on its first choices may lose less
  to sampling. That is not read: sampling cost the start network 75.5 ±
  14.0 Elo and round 208's 59.9 ± 18.5, a difference within its error.
- **So the sampled rise since round 208, about 110 Elo, can be better
  choices or less lost to sampling.** No match separates them: round
  208's is the only one at the reference's decode.

### What runs

- **The candidate:** the loop's network after round 1040
  (`wesnoth_runs\simple_loop\round_1040\pi.pt`, SHA-256
  `fe086d6a…2a086d57`), on the widened inputs.
- **The match:** as round 208's. `scripts/match_local.py --label s1040
  --checkpoint <that file> --out wesnoth_runs\match_s1040_pure`, under
  the ROCm venv with `HIP_VISIBLE_DEVICES=1`: both sides at the
  reference's decode (`raw:t0+eo-1.5`) and 64 memory slots, the candidate
  on side A, 800 decisive games from seed 900000 on the Ladder pool, fp16
  serving.
- **The larger network's teaching is paused for it** (one heavy GPU job
  at a time): a STOP file ends the chain after its current step, and the
  scheduled task starts it again when the match is done. Round 208's
  match took 12 min 31 s.

### The number that decides

The reading R is the candidate's Elo over `own2` with its standard error
(about 14 with a match of 800).

- **Against the start network:** D1 is R less +114.7 ± 6.5, its
  standard error about 15. Above +3 standard errors (about +45), the
  loop improved the network's play at the reference's decode: the
  question the first match left open at 2.5.
- **Against round 208:** D2 is R less +152.2 ± 13.5, its standard
  error about 19. Above +3 standard errors (about +58, so R of about
  +210 or more), the loop has improved that play since round 208 too.
  Under that, no change since round 208 is read, and the sampled rise
  since then is not shown to be more than the policy concentrating.
- **Read beside them, with no number set:** what sampling costs this
  network, +209.6 ± 14.6 less R.

Nothing is adopted by it. It would be a PURE match of 800 decisive
games against the reference, the kind an adoption has rested on; whether
to adopt is the user's decision.

### What it does not show

- The end-of-turn offset's caveat, as for the first match.
- One network and one match of 800: a change under about 45 Elo is not
  read.

### Kill criteria

1. A display-driver reset stops the match (the tool does it).
2. Past 23 minutes the match is inspected.
3. It does not start while the card's compute side is down.

### Results (2026-12-16)

**Round 1040's network reads +231.1 ± 15.1 Elo over `own2` at the
reference's decode** (633 wins and 167 losses of 800 decisive games, none
without a result; `wesnoth_runs\match_s1040_pure\result.json`).

- **D1 is +116.4 ± 16.4, or 7.1 standard errors.** Above the registered
  3: the loop improved the network's play at the reference's decode.
- **D2 is +78.9 ± 20.2, or 3.9 standard errors.** Above the registered 3
  (+60.7): by the rule as registered, the loop has improved that play
  since round 208 too.
- **What the registration left out: this match is on the other side of
  the rules' change of round 609.** The start network's match and round
  208's were played before the four fixes of 2026-11-25, which changed
  the game both players play, and the record says matches do not chain
  across them (`docs/audit_fixes_prereg_20261125.md`, "What is known
  before the run"). The omission is this registration's.
  - The one reading of how far the scale moved is the switch match's,
    of round 608's network when it samples: +22.0 ± 19.5 (the same
    document, "Measurement 1"). Nothing reads it at the reference's
    decode.
  - With that taken off, D1 is +94.4 ± 25.5 (3.7 standard errors) and
    D2 is +56.9 ± 28.1 (2.0).
  - So the gain over the start network stands either way. The gain
    since round 208 stands by the rule as registered, and not once the
    change of rules is allowed for.
  - The inputs' widening of round 1028 lies between as well. Its own
    switch match read the series' level (+199.9 ± 14.4 against +195.6
    ± 2.8, `docs/status.md`).
- **Sampling costs this network 21.5 ± 21.0 Elo** (it reads +209.6 ±
  14.6 when it samples). It cost the start network 75.5 ± 14.0 and round
  208's 59.9 ± 18.5. That is 54.0 ± 25.2 less than it cost the start
  network, 2.1 standard errors: it leans to less, as a policy that has
  concentrated would give, and is not established.
- **The sampled rise since round 208 is +117.3 ± 19.4, and the rise at
  the reference's decode +78.9 ± 20.2.** They differ by 38.4 ± 28.0. So
  most of the sampled rise is read at the reference's decode too: it is
  not only the policy concentrating. Both are across the change of
  rules.
- **Nothing is adopted.** +231.1 ± 15.1 is the highest reading at the
  reference's decode in the record, on one PURE match of 800 decisive
  games served in fp16 on the desktop. Whether to make this network the
  reference is the user's decision.
- **What would settle the change of rules:** round 208's network, or the
  start network, played again at the reference's decode on today's code.
  Neither is registered.

**The pause.** The STOP file was written at 10:48:10 and the teaching
ended after its step at 10:53:27. The order test ran from 10:54:38 to
10:56:17. The match played from 10:58:47 to 11:12:05 (13 min 18 s; the
23-minute limit was not reached and no display-driver reset is logged),
and its fit was read at 11:12:08. The teaching was started again at
11:12:41.
