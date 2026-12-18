# `docs/status.md`: "The next training step" and "What else to take out of training"

Moved verbatim from `docs/status.md`, "Open", on 2026-12-18. Both items
were the open questions once the policy-iteration rounds had stopped
(2026-11-10 to 2026-11-12). The user's rulings of 2026-11-12 and
2026-11-17 answered them with the simple loop
(`docs/simple_loop_prereg_20261117.md`), which ran from 2026-11-17 to
round 1040. One line of them is still the user's, and `docs/status.md`
keeps it: the round's size, 128 games, is their number to revise.

---

- **The next training step.** The options, each a single factor:
  - more games per step, against the falling signal-to-noise;
  - training the trunk. The match of 2026-11-11 says a full-network step
    sized 8 times larger gains and adds to the heads' step, so a reworked
    memory is not a precondition. The user then asked for the KL rule to
    go entirely (2026-11-11), and it is built, not launched:
    - `feature/fixed-step-rounds` (27cea50a; the desktop suite passed at
      f34d8766, 2,263 passed and 139 skipped): from round 23 the pass is
      the full one and the step has two fixed lengths in weight space,
      0.5 for the head maps and 0.019 for the rest, with no KL read
      (departure 50);
    - a full pass is about 8 h for a round's games at stage C's rate,
      against 2.5 h heads-only. Whether the trunk pays for that per
      GPU-hour, and whether its gain repeats over rounds, is not read;
    - departure 49 reads round 22 at the reference's decode first, and
      the line starts only on the user's word;
  - a step that budgets its KL by decision class. Per decision, recruits
    return about 3.4 times what moves do, while moves take 69-90% of the
    step.
- **What else to take out of training** (`docs/training_dynamics_audit_20261111.md`,
  the audit the user asked for on 2026-11-11). It lists every mechanism
  between "learn from who won" and the training that runs. Apart from the
  match test, none has a reading in games.
  `docs/training_dynamics_theory_20261111.md` judges each on theory, at
  the user's request, and names the loop theory would keep: every game
  trained on, one form of weight, Adam with momentum and a learning rate,
  rounds of about 1,000 games, exact checks only, one periodic match. The
  ones the audit singles out:
  - downstream of the KL rule, so now unsupported: the arm chosen once at
    equal KL, and the 5,000-game round;
  - never measured and now live: the 16-decision window and the
    per-weight normalisation of the direction;
  - something other than the network decides play: the end-of-turn
    offset at the reference's decode (fitted on `relset`), the attack's
    hex, the advancement, and rejected recruit hexes that the mask reads
    and the network cannot see (against CLAUDE.md's Principle 6).

  The user ruled on ten of these on 2026-11-12 (the theory document's
  last section). Nothing is built from the rulings yet:
  - out: the 8-round average, the held-out games, the entry switch, the
    fixed step lengths and the end-of-turn offset;
  - the step is the optimiser's own update with one learning rate for the
    whole network, not a rate for each of two groups;
  - out too: every correction to the signal but the value estimate (the
    map baseline and both dice-luck terms), with the value head to be
    trained on each round's results. The estimate enters as it is, with
    no fitted coefficient (2026-11-17): the weight is `z − v_t`;
  - smaller: a round is 128 games and one step (2026-11-17), a number
    the user wants revised later. The desktop gives about 525 games an
    hour with a whole-network pass;
  - no statistical check runs in a round; the exact checks stay;
  - the gradient through the memory runs over the whole game-side, not
    16 decisions (2026-11-17). It is not clipped: the pass logs a warning
    on a blow-up, and the choice is revisited then. Whether it fits the
    card, and its rate, are not measured;
  - 80% of a round's games are against the current self and 20% against
    past selves (2026-11-17);
  - all ten are ruled on, and the loop built from them was launched on
    2026-11-17 (`docs/simple_loop_prereg_20261117.md`):
    - the code was `feature/simple-loop` (23e4dff8) and is in `main`
      since 0.34.0 (2026-11-20, on the user's word);
    - the whole-game pass fits the card (2.8 GB at its peak) and runs at
      60 decisions a second, so a round takes about 23 minutes: about 62
      rounds and 8,000 games a day;
    - the run is `C:\Users\momom2\wesnoth_runs\simple_loop`; a STOP file
      there ends it, and the same command resumes it;
    - its verdict after round 160 is "the loop trains" (above). What
      follows is the user's: a PURE match of one of its networks at the
      reference's decode, the learning rate, the round's size, or leaving
      it to run.
