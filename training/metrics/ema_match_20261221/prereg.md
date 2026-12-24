# A match of the averaged weights at step 6,000 (registration)

Written 2026-12-21, 02:15 local, at the run's step 5,422, before any
match of an average and before the averages' second counted row (step
5,600). The improving session's registration; the run's session decides
whether and when the match is played, since it stands the run for it.

## In short

At the sixth leg's end (step 6,000), after the leg's own match, the
average of the weights kept at that step plays the reference in a match
of the leg's own form. What decides is the average's Elo minus `pi.pt`'s
at the same step, against two of its standard errors. It is a reading:
nothing that is trained changes with it.

## Why

- **The first counted row of departure 15** (step 5,400, the run's
  `probe_ema.jsonl`): on the probe's held-out games the average at
  decay 0.99 reads a KL from the players of 0.598, and the weights of
  record 0.734. The gap, 0.136 nats, is more than the weights of record
  gained from step 4,000 to step 5,400 (0.095).
- **Reading D1** (2026-12-20, `training/metrics/gap_levers_20261219/levers.md`):
  over each 1,000 steps from 2,000 to 5,000 the weights moved about 22
  on its scale, under the 30 to 32 that pure jitter reads. So they
  mostly jitter, and an average keeps less of the jitter.
- **Proxies decide nothing about strength** (CLAUDE.md, Principle 1).
  Departure 15's rule reads its statistic once, at step 8,400, and
  proposes a match only if it fires. This match comes earlier on its own
  registration. It reads games, not the probe's rows, so it leaves the
  rule's statistic and its one look as they are.

## What is played

- **The candidate:** `ema/step_006000/pi_ema_<d>.pt` in the run's folder
  (`tools/pg_ema.py` `export`: the copy kept where the averages were
  probed, which no later end of the tool replaces). Its form is
  `pi.pt`'s; the players' loader builds the network from it with the
  average to the bit (`tests/test_pg_ema.py`,
  `test_an_average_is_a_checkpoint_the_players_load`).
- **The decay `d`:** the one with the lower `teacher_kl` in
  `probe_ema.jsonl`'s rows at step 6,000; 0.99 if the two are within
  0.005 nats (the smaller lag; at step 5,400 they read 0.5980 and 0.5997).
- **The match:** the leg's own command with the label and the folders
  changed, so the procedure is the leg's to the flag:

      <rocm python> -u scripts/match_local.py --label e006000
        --checkpoint <run>\ema\step_006000\pi_ema_<d>.pt
        --out <run>\matches\ema_006000 --games 800 --sampled-candidate
        --python <rocm python> --tools-python <repo>\.venv\Scripts\python.exe
        --jobs 64 --worker-games 8 --max-batch 8 --games-per-h 600.0
        --normal-priority --per-game-timeout-min 20

  800 decisive games from seed 900,000 (the legs' seeds, so the same
  maps and factions game by game), the candidate at `raw:t1`, the
  reference at `raw:t0+eo-1.5`, served in fp16, PURE, from the run's
  pinned worktree. The run's session adds whatever environment the
  legs' runner gives its matches.
- **`pi.pt`'s side** is the leg's own match at step 6,000
  (`matches/step_006000`), as registered for the legs.
- **Why this form and not a head-to-head.** Departure 15's draft
  (`training/metrics/ema_reading_20261219/d15_draft.md:195-203`)
  recommended, for a proposal at the rule's step, a head-to-head of the
  average against `pi.pt` at `raw:t1` (standard error about 12.3 Elo at
  800 games, against 17.4 for two matches against the reference), and
  named this form as the other choice. This form is taken here because:
  - it costs one match beside a match that plays anyway, while a
    head-to-head serves two networks of the larger size on every
    decision, about twice a leg match's card time by estimate. Per
    minute of the card, the two forms' variances of Δ are then about
    equal (17.4² at 70 minutes, 12.3² at about 140);
  - its card memory is the legs' own, measured five times; two larger
    networks served at once were never measured (pause A, "not read
    yet");
  - it gives the average's own level against the reference, in the
    legs' series.
- **What the forecast of an effect of 23 Elo said, and why it is
  larger now.** The draft sized the match for 23 Elo, the KL's mean
  gain it then expected (0.02 to 0.03 nats). The first counted row reads
  0.136, so the effect expected is several times that (below). **A null
  at 800 games does not reject the average** (the draft's condition for
  this form): it reads "no gain shown", nothing more.

## The number that decides

Δ = Elo(e006000) − Elo(t006000), each from its own fit
(`tools/elo_collect.py <outdir> --no-catalog`, the legs' fit), with
SE(Δ) = √(SE_e² + SE_t²), about 17.4 Elo at the legs' 12.3. The two
matches share seeds, so treating them as independent overstates SE(Δ)
a little; the line is read as written.

- **Δ ≥ 2·SE(Δ): the averaged weights play better.**
  1. The run's session proposes, by a numbered departure, that each
     leg's match from then on also plays the average kept at its step
     (a reading; it changes nothing that is trained).
  2. The case for training on averaged weights, or for a falling
     learning rate, goes to the user with this result: it changes what
     is trained, which is theirs (departure 15, "Switching `pi.pt` ...
     is the user's where it changes what is trained").
  3. Starting step 7 (the larger network's own games) from an average
     is the user's too.
- **|Δ| < 2·SE(Δ): no gain shown in games.** Nothing changes;
  departure 15's rule at step 8,400 stands as written.
- **Δ ≤ −2·SE(Δ): the averaged weights play worse.** The probe's gap
  does not carry to play. It is recorded, and departure 15's proposal
  if its rule fires is read in its light.

Each match's own Elo against the reference is recorded too, with its
standard error.

## Forecast, written before

- Elo against the reference by the probe's KL at the legs' ends:
  1.2093 → −258.6 (step 2,000), 0.9817 → −97.9 (3,000), 0.8286 →
  −31.3 (4,000), 0.7330 → −4.3 (5,000). Elo per nat over each leg:
  706, 435, 282; it falls as the KL falls.
- **The expected Δ is read from the plain gap at step 6,000** (the
  draft's rule, `d15_draft.md:205`): the match plays the weights of
  record in step 6,000's own noise, so Δ_expected = s × (KL_raw −
  KL_avg) at that step's probe rows, with s between 282 and 435 Elo a
  nat. The run's session writes that figure beside the result, from
  `probe_ema.jsonl`, before the match's fit is read.
- At the first row's gap of 0.136, Δ ≈ +38 at 282 and +59 at 435. A
  single probe row moves by up to 0.05 nats (about 14 Elo at 282), and
  SE(Δ) is about 17.4.
- **Forecast: Δ about +40, with a standard deviation about 25** (the
  slope's range, the row's noise and the matches' error together).
  The line, 2·SE(Δ) ≈ 35, is met with a probability of roughly 0.55 to
  0.6 by that forecast.
- **The map's slope is untested for this kind of gap** (the draft,
  "the map"). It was read on the KL that training removes over a leg.
  A KL that averaging removes, which is mostly the step-to-step noise,
  may be worth more or less Elo a nat.
- What else would make it wrong: the gap a feature of the probe's 8
  games only; an average sharper or flatter in a way the KL rewards and
  play does not (reading C1 of `training/metrics/calibration_20261219/`
  reads how the students' laws are spread against the players').

## Cost

- **One match on the card:** the legs' matches took 64 to 75 minutes
  from start to fit (steps 2,000 to 5,000: 64.5, 71, 66.5 and 74.5).
- **The run stands for it:** about 60 steps at 70 to 75 s a step, about
  6% of a leg. Nothing else of the run changes: the teaching resumes
  from its own state, and the average's file is read, not written.
- **No reader opens a file the tool writes:** the match reads the copy
  in `ema/step_006000/`, never `pi_ema_<d>.pt` beside `pi.pt`
  (departure 15, change 4), and it plays while the tool is stopped.

## Kill criteria

- **Not started** if the leg's own match at step 6,000 did not end
  complete, if `ema/step_006000/` lacks the chosen file, or if the
  tool logged `PG_EMA_SET_ASIDE` in the process that wrote it.
- **Cut** at 1.5 times its estimate, 115 minutes of play (the match
  tool's own cut is 185). A match cut or short of 800 decisive games is
  recorded as such and no Δ is read from it.
- **Dropped** at the run's session's word at any time, recorded as
  dropped, with why.

## Who does what

- The run's session decides whether to play it at step 6,000, and
  stands the run for it (a STOP once the leg's match has started, as
  departure 15 first planned; its change 8 records why a watcher must
  act at the match's start, not its end). It writes the match into the
  run's log as it sees fit.
- If the stop at step 6,000 cannot hold it, the next leg's end serves,
  on the same terms, with the labels and folders of that step.
- The result lands here, whatever it says, with a line in
  `docs/status.md`.

## Step 7,000: what is expected, written before the match is played

Written on 2026-12-23 between 01:10 and 01:46, while the leg's own match
played and before this one started. The match of step 6,000 was cut on
2026-12-21 and not read. This one is played at the seventh leg's end on
the same terms (item 17, change 1, in
`docs/large_network_prereg_20261204.md`), after the leg's own match,
which plays since 00:49.

- **The decay is 0.998.** At step 7,000 the probe reads a KL of 0.5169 for
  it and 0.5327 for 0.99, more than 0.005 apart. The weights of record
  read 0.6345.
- **The expected Δ:** the plain gap is 0.1177 nats, which is +33 Elo at 282
  Elo a nat and +51 at 435. With a standard deviation of about 25, the line
  of 2·SE(Δ), about 35, is met with a probability of roughly 0.6.
- **The rate since:** the table above stops at step 5,000 and says the rate
  falls as the KL falls. Step 6,000's match (+32.2 ± 12.3 at a KL of 0.6772)
  does not bear that out: 654 ± 312 Elo a nat over the sixth leg, 419 ± 115
  over steps 4,000 to 6,000. At 419 the gap is worth +49, inside the range
  above, which stands.

## Result at step 7,000 (2026-12-23, 03:19): the averaged weights play better

| Step 7,000 | Elo against the reference | decisive games won |
|---|---|---|
| **the 0.998 average** (`e007000`) | **+102.6 ± 12.8** | 515 of 800 |
| the weights of record (`t007000`) | +48.0 ± 12.4 | 455 of 800 |

**Δ = +54.6 ± 17.8 Elo, above the line of 35.7** (3.1 standard errors), a
little over the +33 to +51 expected.

- **The match is the registered one:** the kept copy of step 7,000 by its
  hash (2a0470fa), 800 decisive games from seed 900,000, the average at
  `raw:t1`, the reference at `raw:t0+eo-1.5`, fp16, played on the run's
  pinned code. One game passed its time limit and is left out; those
  stopped with its worker were played again. It took 75 minutes (01:59 to
  03:14), under the cut.
- **With the shared seeds counted** the difference is surer: over the 799
  games both matches hold, with the same maps, factions and leaders, the
  average wins 0.076 ± 0.020 more a game (3.7 errors). The two results of a
  seed correlate at 0.30 (`pair_matches.py`, `pair_007000.txt`).
- **A nat that averaging removes is worth what a nat of training is:** 464 ±
  151 Elo here, 409 ± 90 between the legs' matches of steps 4,000 and 7,000.

**What follows, by the rule above:**

1. **The legs' matches.** The registration has each leg's match also play
   the average. The session takes it in another form: from the next leg on
   the average plays the leg's match in the last weights' place, which costs
   no card time. It is the network self-play would start from, and its level
   does not hang on one step's jitter: since step 5,000 the last weights' KL
   on the probe scatters about its line by 0.019 nats, worth 8 to 9 Elo (one
   standard deviation), and the average's by less than 0.001.
   Step 7,000 holds both readings and joins the two series. It is a change
   to item 17 of `docs/large_network_prereg_20261204.md`, written there with
   its code before it takes effect. (In effect since step 7,052, 2026-12-23,
   04:56. Its first match, at step 8,000, reads +107.4 ± 12.9, 4.7 ± 14.8
   above step 7,000's with the shared seeds counted:
   `pair_ema_008000.txt`.)
2. **Training on averaged weights, or a falling learning rate,** is the
   user's to decide. The session recommends neither. The average already
   gives the gain and the teaching stays as it is, with steps that still
   learn fast. A lower rate would take the jitter out of the last weights,
   which nothing uses.
3. **Starting self-play from an average** is the user's too. Recommended,
   and told to them as what will be done unless they say otherwise. It is
   one path in the chain's own-games command.
