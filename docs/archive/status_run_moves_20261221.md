# `docs/status.md`: the larger network's moves and stops, 2026-12-16 to 2026-12-21

Moved verbatim from `docs/status.md`, "Now", on 2026-12-25: the items on
which commit each stretch of steps ran on, the averages' and the faster
mode's first readings, the stops of the run, and how the card's fault of
October was shown. All of it is over. The registered document
(`docs/large_network_prereg_20261204.md`, departures 11 to 17) has each in
full, and `docs/status.md` keeps what is still true.

---

  - **Steps 4,623 to 5,200 ran on 0.54.6 (554355c3)** (2026-12-19,
    13:21; departure 14 of `docs/large_network_prereg_20261204.md`).
    The pass's forms lose 14 card-to-card copies a time step (note
    1), exact to the bit on the CPU and, on one group, on the card
    (pause D): 1.9 to 4.2% less time a step by the staging study's
    model. What the teaching computes does not change, and it waits
    at each copy only as before. It stood for 56 seconds at step
    4,622 for the move. At step 4,722 its speed criterion did not
    fire: 5.4% less time a decision over its first 100 steps
    (standard error 3.6%), and 0.5 to 0.6% less with the groups'
    tokens counted, inside that reading's 5 to 8%. No slowdown; the
    gain is not resolved.
  - **Steps 4,415 to 4,622 ran on 0.54.0 (9bb85614)** (departure 13
    of the same document, 2026-12-19, 07:06 to 13:20).
    Its step reads the trunk's float16 weights from a copy and its dq
    kernel pads its bins, each read exact on the card by pause C:
    about 2.5 to 4% less time a decision by estimate. At step 4,514
    its speed criterion did not fire (-0.4% a decision over 100
    steps, standard error 4.2%), and the gain is not resolved (-2.0%
    with the groups' tokens counted, inside that reading's 5.4%;
    -2.0% again over its first 205 steps against the 204 before).
    It stood from 06:48 to 07:06 for the
    move, a stop that a registered check on the card shared (pause D,
    the same document). It stood again from 10:13 to 10:19, at step
    4,519, for another (pause E: PASS, no fault).
  - **The EMA reading (R11) is in `main` at 0.55.0,** off by default:
    averages of the weights probed beside the probe on its held-out
    games. The chain's teaching command names two decays since
    0.56.0 (`--ema-decays 0.99 0.998`). **The run holds it from step
    5,201** (departure 15, 2026-12-20, 20:09; its code is 94794db3,
    0.56.0). Two averages are read every 200 steps, for about 1.5
    to 1.7% more time by the draft's estimate, and nothing taught
    changes. Their first rows, before any step, equal the raw row
    to the last figure. The run stood at step 5,200 from 07:19 to
    20:09 for the move, 12 hours 50 minutes: the move was the run
    session's to make by hand, and it could not act in that time.
    Nothing in the run failed. The rule's statistic is
    computed from the run's own files by
    `training/metrics/ema_reading_20261219/ema_rule.py` (0.56.5, with
    its test; the folder's README, "The rule's tool"): read once at
    each decay's 16th counted row, step 8,400 at 0.99. **Its first
    counted row, at step 5,400** (2026-12-21): on the held-out
    games the average at decay 0.99 reads a KL from the players of
    0.598, where the weights it averages read 0.734. The third, at
    step 5,800, the first in the copies-in-queue mode: 0.576 against
    0.698, with its check of the card's weights passed. The fourth,
    at step 6,000: 0.566 against 0.677. Nothing is acted on before
    the sixteenth row. Over steps 5,601 to 8,000 the averages cost
    1.4 to 1.5% of the steps' time (limit 2.5%). At step 8,000 the
    guard on the tool's host memory fired, probably not by their
    doing. They stay, are probed every 500 steps from the stop at
    step 9,000 on (item 15, change 12), and the guard is read another
    way from step 8,200 on (change 11). A match of
    the average kept at
    step 6,000 against the reference, beside the leg's own match, is
    registered as a reading of its own
    (`training/metrics/ema_match_20261221/prereg.md`, 2026-12-21). **The
    run session took it** that day (pause G, item 17 of the larger
    network's document): the run stands for it after the leg's match,
    about 70 minutes of teaching. Nothing trained changes. **Its match
    was cut at 19:11 with 220 of 800 results and is not read:** it
    was a background task of the run session, which was closed then.
    The run stood from 18:48 to 21:00 and teaches again from step
    6,001, as it was. One session runs the run from now on (the user,
    2026-12-21).
  - **Pause F read ADOPT** (2026-12-19, 16:05 to 16:15): a check on
    the card of the copies-in-queue mode's speed. One group's take
    was 5.25% faster in that mode than in the run's, with the loss
    and sums the same to the bit and no fault. It changed nothing in
    the run, which stood 12.5 minutes at step 4,724. The mode's code
    is in `main` since 0.57.0: the chain's teaching command names
    `--copies-in-queue` there, and the legs' runner reads the display
    driver before each start of the tool in the mode. **The run
    holds the mode from step 5,601** (departure 16, 2026-12-21,
    07:09; its code was 8727e953, 0.57.0): the runtime waits at no
    copy and no launch, and the copies run in the kernels' queue.
    Nothing taught changes. The run stood three minutes at step
    5,600 for the move. **Its speed line did not fire at step
    5,700** (09:36): the mode's first 100 steps took 86.0 ms a
    decision against 94.9 for the old way's first 100, 9.4% less,
    and 5.4 to 5.9% less once the groups' sizes are counted, as
    pause F's 5.25%. The line is a guard against a slowdown: 100
    steps do not resolve a gain of 5%. **Over its first 200 steps**
    (12:10) it took 5.6% less time a decision than the 200 steps
    before it (standard error 1.6%), on groups of like size: a
    reading that decides nothing, and agrees. Over its first 400
    (17:29): 4.2% less (standard error 1.5%). The departure's draft is
    `training/metrics/no_drain_20261219/d16_draft.md`.
    Record: `training/metrics/pause_f_20261219/`.
  - **Steps 4,211 to 4,414 ran on 0.53.3 (b4717c21)** (departure 12,
    2026-12-19, 00:58 to 06:48): less time between steps (0.9 s
    against 2.6 s), the legs' matches served in turn, and one
    ride-out of a driver update for every runner. It stood from
    00:47 to 00:58 for that move, a stop that two registered checks
    on the card shared (pause C).
    - Its speed criterion fired as written at step 4,410: +5.0% a
      decision at the same group sizes (standard error 2.5%) against
      its 3%. No cost of the move was found. The code a step's
      seconds time is the same at both pins, and the window after the
      move drew heavier groups: with each step's tokens counted, the
      two windows read +0.36% apart (the same document, the entries
      of 06:50 and 07:06).
  - **It stood from 18:26 to 18:46 on 2026-12-18 for a registered
    pause on the card** (the same document, the entries of
    2026-12-18, 16:05 and 18:26).
  - **It stood from 12:24 to 13:59 on 2026-12-17: the display driver
    was updated under it.** The tool lost its context on the card and
    failed; the runner took it for a failed leg, stopped and put the
    wait at each launch back. It went on serialized from its save of
    step 3,089, and **with the wait at each copy only again from step
    3,112** (14:54), once the order test had read on the new driver
    as on the old (the card's item below). Since 0.52.7 the runner
    reads such an end and runs the part again by itself.
  - **Before that it ran from 2026-12-16, 11:12.** It took steps 2,475 to 2,491
    without the wait at each launch (16:05 to 16:35, departure 11) and
    waits at each launch again from step 2,492: the departure's first
    check missed its registered agreement on one step of sixteen (the
    card's item below). It was stopped from 16:35 to 17:06 and from
    17:13 to 17:50 that day for the check's measurements and a
    registered match. **From step 2,505 it waits at each copy only
    again** (the user's word of 18:10 that day): its first 100 steps
    that way took 96.5 ms a decision, 20.6% less than the 121.6 of
    the 300 steps before the switch, with no display reset. A test
    faulted the card
    at 00:43, and the card's compute side stays down after a fault until
    the machine restarts. The run started again by itself at the user's
    sign-in after their restart (10:43) and was paused from 10:48 to
    11:12 for the order test and a match.
- **The card's fault of October is reproduced, its cause is shown on the
  card, and the fix is in the code** (0.47.15). A copy between the host
  and the card that nothing waits for can land before operations queued
  ahead of it. The order test, which cannot fault, showed it on
  2026-12-16: 109 wrong readings in the form the passes staged their
  data in, none of 2,280 in the fix's form
  (`training/metrics/wait_cause_20261216/README.md`). The teaching
  without the wait at each launch (about a fifth less time a step) has
  the user's yes (2026-12-16, departure 11) and is in `main` since
  0.50.0. The run took 17 steps that way (2,475 to 2,491): 22.8% less
  time a decision, no display reset. **The launches' wait is back**
  (`LAUNCH_WAIT`, written by hand at 16:31),
  **on a comparison that held more than the wait.** Sixteen steps taken
  both ways from one save read the same losses to every digit; the
  gradient's norm agreed to 15 digits or more on fifteen and to 10 on
  one, where 12 were registered. Two measurements of the same day say
  why:
  - The card adds up the gradient of the one token row that every
    position of a batch reads in no fixed order, which moves the
    fifteenth digit and nothing more (four takes of one group, the
    same to the bit elsewhere).
  - The step that differed more was odd in the first taking, made on
    the earlier code as a program of the user's took the card. Taken a
    third time with the wait, on the second taking's code and a quiet
    card, it reads as it did without the wait, and so do the fifteen
    others.

  **Like for like, the two ways read the same.** On the user's word
  (2026-12-16, 18:10: "Stop asking me and just do things!") the file is
  removed and the teaching waits at each copy only again from step
  2,505. **The departure's speed check passes:** steps 2,505 to 2,604
  took 96.5 ms a decision (a step's seconds over the decisions it
  teaches), 20.6% less than the 121.6 of the 300 steps before the
  switch, where 10% was registered. No display reset came over them
  (`docs/large_network_prereg_20261204.md`, departure 11, "Checks in
  the run"). **610 steps were taken that way with no fault** (2,475 to
  2,491 and 2,505 to 3,097). The runner put the launches' wait back on
  the leg that the driver's update of 2026-12-17 ended. The order test
  then read on the new driver as on the old: none wrong with the copies
  waited for, 120 of 4,800 with nothing waiting, in the one case of
  2026-12-16. So the session removed `LAUNCH_WAIT`, and the teaching
  waits at each copy only again from step 3,112.
