# Pre-registration: two of the simple loop's own networks against each other (2026-12-16)

**Status:** played 2026-12-16. Round 1024's network reads +30.4 ± 12.3
Elo over round 736's (435 wins to 365): 2.5 standard errors, between the
registered 2 and 3, so no reading by the rule. The direct difference is
the one the two networks' matches against the reference gave (+32 ± 20):
this pair shows no gain that the reference hides. See "Results".

## Why

Every match of the simple loop put one of its networks against the
reference, `own2`. By those matches the loop stopped gaining: twenty
matches from round 624 to round 928 average +195.6 ± 3.2 Elo, sampling,
and the matches up to round 1040 read the same level
(`docs/audit_fixes_prereg_20261125.md`, `docs/status.md`). The larger
network was started on that reading.

A match against one fixed, weaker opponent reads how well a network beats
that opponent. A network can go on getting better at beating its own
recent self while its score against an old opponent stays where it is.
No match in the records puts two of the loop's networks against each
other (searched on 2026-12-16), so the records cannot tell a loop that
stopped improving from a reference that stopped showing it.

One match tells them apart for one pair.

## What runs

- **Side A:** the loop's network after round 1024
  (`wesnoth_runs\simple_loop\round_1024\pi.pt`, SHA-256
  `60f4d402…fdba7bb31b`). Against the reference, sampling, it read
  +203.5 ± 14.4 (611 of 800).
- **Side B:** the loop's network after round 736
  (`wesnoth_runs\simple_loop\round_0736\pi.pt`, SHA-256
  `470f6fcb…da3058df2`). Against the reference, sampling, it read
  +171.4 ± 13.8 (583 of 800).
- **Why this pair:** both were trained under the rules and the inputs of
  rounds 609 to 1027 (observation epoch 14, unit rows of version 2, 64
  memory slots), 288 rounds apart, and both lie inside the stretch the
  matches read as flat. Their two readings differ by 32 ± 20, 1.6
  standard errors.
- **The match:** `scripts/match_local.py --label s1024 --checkpoint
  <round 1024's file> --against s0736 <round 736's file> --out
  wesnoth_runs\match_s1024_s0736 --yield-gpu 25 --yield-gpu-mb 4000`,
  under the ROCm venv with `HIP_VISIBLE_DEVICES=1`. Both sides play the
  reference's decode (`raw:t0+eo-1.5`) with 64 memory slots: 800 decisive
  games from seed 900000 on the Ladder pool, fp16 serving. `--against`
  is new (`feature/match-against`, in `main` since 0.52.0).
- **The teaching is paused for it** (one heavy GPU job at a time) with a
  STOP file, which is an ordinary end under departure 11, and started
  again when the match is done. About 13 minutes of the card, by the
  match of round 1040.
- **When:** at the session's next pause of the teaching after departure
  11's first check is read, on 2026-12-16 if the card is free of the
  user's programs.

## What is measured

Round 1024's network's Elo over round 736's, with its standard error,
fitted on the decisive games (`<out>\result.json`). Between two sides
near each other a match of 800 has a standard error of about 12.3 Elo.

## The number that decides

D is that Elo.

- **D at +3 standard errors or more (about +37):** the later network
  beats the earlier one directly. The loop went on improving its play
  against itself over rounds 736 to 1024, and the reference did not
  show it. The record's "no change in 300 rounds" is then corrected to
  what it was: no change against the reference. A closer yardstick is
  proposed to the user, whose decision the reference is.
- **D within 2 standard errors of zero (about ± 25):** no gain is read
  directly either, and the plateau stands as the matches against the
  reference read it. A gain under about 25 Elo is not excluded.
- **D at −3 standard errors or less:** the later network loses to the
  earlier one while both read the same against the reference: the loop
  drifted in a way its matches did not show, a finding to look into.
- **Between 2 and 3 standard errors, either sign:** no reading, and the
  result says so. A second match on other seeds would be registered
  apart.

Nothing is adopted and nothing in the training changes by this match.

## Kill criteria

- A display-driver reset stops the match and writes its STOP file; it is
  not played again that day.
- A match short of its 800 decisive games is reported as short and
  decides nothing.
- If the user's programs hold the card, the match waits or steps aside
  as its flags say. If it has not finished within an hour of its start,
  it is stopped, the teaching goes on, and the match waits for the leg's
  end.

## What it does not show

- **One pair.** Rounds 736 and 1024 say nothing certain of the rounds
  before 736 or of rounds 1028 to 1040 on the newer inputs.
- **One decode.** Both sides play the reference's decode, at argmax. The
  loop trains sampling at temperature 1, and that decode is not read
  here.
- **Elo between two networks of one line is not strength against other
  players.** Such a line can gain against its own past and not against
  anyone else. The match bounds how much the reference hides. It does
  not replace the reference.

## Results

**Round 1024's network reads +30.4 ± 12.3 Elo over round 736's** (PURE:
435 wins to 365 over 800 decisive games, none without a result; both
sides at `raw:t0+eo-1.5` with 64 memory slots, fp16 serving;
`%USERPROFILE%\wesnoth_runs\match_s1024_s0736\result.json`).

Played on 2026-12-16 from 16:39 to 16:56, on the code of 0.52.0
(8b529a4b), with the teaching stopped by a STOP file since 16:35. It
took 17 minutes where 13 were estimated. No display reset, and the
user's programs did not take the card. The fit ran after a commit of
records only (1dc38da7).

- **By the registered rule it is no reading:** D is 2.5 standard errors
  from zero, between 2 and 3.
- **What it bounds.** Two standard errors either side of it run from
  +6 to +55 Elo. The later network is not the weaker one, and a gain of
  more than about 55 Elo over these 288 rounds is excluded.
- **Beside the matches against the reference.** Sampling against the
  reference, the two networks read +203.5 ± 14.4 and +171.4 ± 13.8: a
  difference of +32 ± 20. Played against each other, they differ by
  +30 ± 12. The two figures agree, so for this pair the reference hid
  nothing: what the later network gained on the earlier one is what its
  matches against the reference showed, inside their error.
- **What it leaves open.** A gain of about 30 Elo over 288 rounds, about
  10 Elo a hundred rounds, is neither shown nor excluded. A second match
  on other seeds would decide it at this size (800 more games bring the
  standard error to about 8.7). It is not played: its answer would not
  change what trains next, and the card's time is the teaching's.
- Nothing is adopted and nothing in the training changes.
