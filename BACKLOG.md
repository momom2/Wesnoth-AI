# BACKLOG

Live backlog for `docs/plan_20260904.md`. The pre-restart backlog
(1,055 lines of rulings and open items, 2026-05 to 2026-09-04) is
archived verbatim at `docs/archive/backlog_20260904.md`.

## Open after the teaching's speed audit (2026-12-18)

The audit of 2026-12-18 ranked what could speed the larger network's
teaching without changing what it computes. Departure 12
(`docs/large_network_prereg_20261204.md`) carries its first changes.
Pause C read two more ADOPT on the card on 2026-12-19: the dq kernel's
distance bins in rows of 65 (0.53.17) and the trunk's float16 weights
read from a copy (0.54.0). Both reach the run through departure 13,
whose pin moved in pause D's stop. Pause D read note 1 (below) ADOPT on
the card the same morning; it is in `main` at 0.54.5 and in the run from
step 4,623 (departure 14, 2026-12-19). Left open:

- **Fewer drains in the teaching's step** (the one-copy staging study,
  `training/metrics/one_copy_staging_20261218/DESIGN.md`). One staged
  copy a time step, the audit's R9, gains about 1% of a step and is not
  built. In the run's mode on Windows every copy and every fill drains
  the queue, and the runtime hands kernels to the card only at such a
  drain or past 256 commands, so the drains cause most of the card's
  8.4% idle. Two levers, each to read on the card before a departure:
  - **Note 1:** remove 14 of a time step's 18 card-to-card copies with
    exact forms (`torch.where` in `wesnoth_ai/own_loss.py`'s
    `_log_softmax_masked`, `.squeeze(1)` at `wesnoth_ai/pg_loss.py:81`,
    `torch.maximum(..., out=)` at `tools/pg_game_pass.py:227`): 1.9 to
    4.2% of a step by the study's model. Bit-identical on the CPU on
    the pass's own functions. Its card check
    (`training/metrics/exact_copies_20261219/`) ran in pause D on
    2026-12-19 and read ADOPT: exact to the bit on one group, and 0.44%
    faster with every launch waited for (63.78 against 64.06 s a take,
    the takes of one way within 0.25 s). Merged at 0.54.5, and in the
    run from step 4,623 (departure 14, 2026-12-19, 13:21). Its speed in
    the run's mode, read at step 4,722: no slowdown (5.4% less time a
    decision, 0.5 to 0.6% less with the groups' tokens counted), and
    its gain is not resolved by 100 steps. Note 3's gain is then read
    on top of note 1's.
  - **Note 3:** a mode in which fills and card-to-card copies do not
    drain: about 4.7%. It changes departure 11's mode, so it needs its
    own departure, an audit of the pass's host copies, and the order
    test. Studied on 2026-12-19: no setting spares only the fills and
    card-to-card copies, and the one safe form is `PAL_DISABLE_SDMA=1`
    with no copy wait, where the runtime makes no copy engine and every
    copy runs in the kernels' queue between barriers. By the model that
    gains 2.6 to 8.4% after the copies' own cost. Built on
    `exp/no-drain-mode` (CI green, off by default); its extended order
    test (`training/metrics/no_drain_20261219/`) read PASS in pause E on
    2026-12-19: nothing wrong in 22,440 checks in the mode, and the
    16 MiB copy at 2.12 ms to the card at the slowest
    (`training/metrics/pause_e_20261219/`, "Result"). Its speed check
    read ADOPT in pause F the same afternoon, on the run's code after
    departure 14 (note 3 at 73269ce1): 5.25% less time a take (35.64
    against 37.62 s on one group of 130 time steps, the takes of one
    way within 0.09 s), the loss and sums the same to the bit in all six
    takes, and the copy engine idle in the mode
    (`training/metrics/pause_f_20261219/`, "Result"). It reaches the
    run only through its own departure (the next free number, 16 at
    this writing), the run session's to write. The run session ruled
    at 16:22 that departure 15 goes first and the mode's move comes no
    earlier than 400 steps after it, at a stop of its own: step 5,600,
    since departure 15's stop moved to step 5,200. The draft of that
    departure and its branch, `feature/chain-copies-in-queue` (the
    chain's flag, a reading of the display driver before each start of
    the tool in the mode, the spill reading and the stop's timing; CI
    green), went to the run session on 2026-12-19. The branch is in
    `main` since 0.57.0 (2026-12-20), with the run session's four
    fixes to the driver's reading; the draft is
    `training/metrics/no_drain_20261219/d16_draft.md`. **In the run
    from step 5,601** (departure 16, 2026-12-21, 07:09). Its speed
    line did not fire at step 5,700: 9.4% less time a decision, 5.4
    to 5.9% with the groups' tokens counted. Over its first 200
    steps: 5.6% less than the 200 before (standard error 1.6%); over
    its first 400: 4.2% less (1.5%). No spill to step 6,000.
- **The dq kernel's bins in rows of 67:** pause C's timing read them
  faster still than rows of 65. That is a reading, not a verdict; a
  change to 67 needs its own check.
- **The attention kernel at head size 64, retiled** (the audit's R15):
  3 to 9% by estimate, several days of HIP work, not bit-exact. Not
  started.
- **An EMA of the weights as a reading only** (R11): whether the
  constant learning rate's noise limits the teaching. In main at 0.55.0
  (`tools/pg_ema.py`): averages kept in main memory and moved after
  every step, probed beside the probe on its held-out games
  (probe_ema.jsonl) and exported as `pi_ema_<decay>.pt` beside pi.pt,
  with a copy kept where probed. Off unless `--ema-decays` names some.
  Departure 15 (written 2026-12-19) switched it on in the run from
  step 5,201 (2026-12-20).
  The teaching's trajectory, logs, state.pt and pi.pt are the same to
  the bit with it on the CPU (`tests/test_pg_ema.py`). It reaches the
  run only through a departure of the run session: the chain's command
  names `--ema-decays 0.99 0.998` on `main` since 0.56.0, and the run's
  pin moves to it at a stop, with its cost (about 1.3%
  of the card, two held-out readings every 200 steps), its new stop
  (exit 5 if the card's weights differ from the weights of record
  around a reading) and the reading's quantities registered. Why it is
  worth reading: on the same held-out games the probe's KL swings 0.03
  to 0.13 nats between steps a few apart (0.790 at step 4,500, 0.921 at
  4,519), as much as a thousand steps of progress, and the fifth leg's
  forecast (2026-12-19) finds the KL's best-fitting curve flattening
  near 0.70, far above the teachers' 0.48. The 0.998 average plays the
  legs' matches since step 8,000 (item 17, change 2). Teaching from an
  average is a decision of its own.
- **What a speed reading of the run can resolve** (the step-tokens study,
  `training/metrics/step_tokens_20261219/`, a record; its code stays on
  `exp/step-tokens-20261219` at 4b6f9b24, CI green, since it did not meet
  its 2.5% bar). Each step's trunk tokens, counted on the CPU, explain a
  step's seconds (R² 0.996, 4.2% of a step left), but the machine's own
  drift over hours sets two standard errors of a 100-step window
  difference at about 5% token-adjusted and 8.5 to 12% plain, more
  across a restart. Departure 12's windows read +4.6% plain and +0.4%
  adjusted. Two leads, neither a result: each step's apply time follows
  the drift (about 2.8% with it), and a gain of 1 to 4% is better read
  by paired takes in a pause than by the run's windows.
- **`fix/rust-dead-exports`** is ready (CI green) and waits for a
  departure of its own, not for departure 14's pin move: its source
  needs the wheel rebuilt and installed into both venvs in a stop,
  after any pause's `ENDED`, so that no pin carries a source the
  installed wheel was not built from
  (`docs/large_network_prereg_20261204.md`, departure 14, "Not in this
  move").
- **Test files past 600 lines:** `tests/test_match_local.py` (837) and
  `tests/test_teach_legs_local.py` (764).

## Open after the input change (2026-11-25)

The branch `feature/input-facts` (the unit row of version 2 and the end of
the attack from a distance; `docs/input_facts_prereg_20261125.md`), merged
at 0.36.0. Small items it leaves, none blocking the run:

- **The earlier self-play's actors do not carry `unit_row_version`**
  (`tools/actor_pool.py`, `tools/actor_worker.py`, `tools/turn_gap.py`).
  They build their encoders at version 1, so a
  checkpoint of version 2 is refused there by the row-width check. They
  are unused for training; thread the key through if one is revived.
- **The planted readout's test stands on a favourable seed**
  (`tests/helpers/pg_run.py`, base 450). Under the new rule a tiny random
  network's games hold fewer decisive results in 8 turns: over 68 seed
  bases the readout's resolution has a median of 3.4 standard errors where
  the test asks for 5, and nine bases reach it. The tool belongs to the
  stopped policy-iteration line. If that line resumes, give the fixture
  more games instead of a chosen seed.
- **Rounds before 545 cannot be passed again.** Their records (format 5)
  hold attacks ordered from a distance, which the masks no longer offer;
  `tools/pg_positions.py` refuses such a decision and names the format.
  The records still rebuild command by command. Analyses that only read
  the decision logs are unaffected.
- **`tools/game_record.note_search_outcomes` still accepts a move followed
  by an attack** as one decision's commands. Only the search wrote those,
  and the simulator no longer makes them.

## Open (2026-11-10)

- **Rework the memory system** (the user, 2026-11-10: "I have an idea for
  attention-based memory rather than fully unstructured"). The design is the
  user's to give; it replaces the model's memory, so it is an architectural
  change that needs their go-ahead.
  - **The idea's outline** (the user, 2026-11-17): it "comes from imitating
    humans, who bypass the lack of a large context window by selectively
    cleaning and merging new information with the old based on how much
    emotional valence". They asked how feasible it is here and whether it
    would plausibly improve the memory; no design is chosen yet.
  - **What it is not** (the user, the same day, to a first reading that
    took it for a list of entries, one a turn): "we should use the
    attention of the network to figure out how much it considers some
    information valuable, and give it the structure to learn that what it
    pays attention to will be stored in memory (not as a list of entries,
    still unstructured - let it pick its compression). Or perhaps there
    could be a separate memory-wise attention? But I was hoping to reuse
    calculations to make this lightweight."
  - **Facts that bear on it** (read 2026-11-17):
    - Today's memory is already the separate-attention form. Each of the
      64 slots is a token of the trunk, pays its own attention in all 8
      layers (12 heads), and its output is what the gate writes
      (`wesnoth_ai/model.py`, `slot_memory.write(x[:, o - K_max:o], ...)`).
    - Those 64 tokens are 15% of a position's tokens on the bench
      positions (20,693 tokens for 48 positions, 431 each), and about a
      sixth of a layer's time there (the GEMMs 6.95 ms, the attention
      1.65, the norms 1.04, the ReLU 0.66;
      `training/metrics/local_gpu_20261028/README.md`).
    - A token's output is the weighted sum its attention gathered, so a
      write from a token the network already computes (the global token)
      reuses the attention with no new kernel. A write that reads the
      weights themselves does not: the desktop's attention kernel never
      forms them (an online softmax; the training variant keeps each row's
      log-sum-exp, `wesnoth_ai/hip_kernels.py` and
      `hip_attention_grad.py`), so it would need new forward and backward
      kernels.
  - **Why today's memory is not useful in play: no training asked it to
    be** (the records read together, 2026-11-17):
    - Imitation taught it to continue a player's habits. It predicts
      humans better (holdout policy loss 2.688 at 64 slots against 2.791
      at 0) and cost 105 Elo in its own play
      (`docs/memory_in_play_parity3_prereg_20261009.md`).
    - It adds little to the network's guess of where hidden enemies
      stand: holdout belief loss 0.01582 at 0 slots and 0.01555 at 64,
      against the last-seen baseline's 0.0490
      (`docs/belief_worlds_prereg_20261012.md`). The sighting tokens give
      the last enemy turn to both.
    - `own1` and `own2` were trained, on their own games, toward the same
      network's choices at 0 slots: "the best this round can do is make
      the memory harmless [...], not useful"
      (`docs/memory_own_trajectories_prereg_20261011.md`).
    - Rounds 1 to 22 trained the policy heads alone. The simple loop
      (2026-11-17) is the first training in which a game's result reaches
      the memory.
    - So a new write rule does not address what the records show. The
      reading that would is the memory's worth in play (64 slots against
      0) on a network the simple loop has trained.
    - At round 76 of the simple loop (2026-11-18) the memory's weights get
      gradient and have moved as far as the trunk's, 0.2% of their norm.
      What they learned is not readable from the weights
      (`docs/simple_loop_prereg_20261117.md`, "Which weights the training
      moves").
  - **Sizes of a game** (the simple loop's first 2,176 games, 2026-11-17):
    19 turns at the median, 30 at the 90th percentile and 62 at most; a
    side takes 247 decisions a game on average (1,306 at most), about 12 a
    turn.
  - **The rework is not needed to train the trunk** (2026-11-11,
    `docs/trunk_step_match_prereg_20261111.md`). On today's memory a
    full-network step 8 times its KL-sized length gains +52.5 ± 6.2 Elo
    over `own2` at T=1, and adds to the heads' step (+88.2 ± 6.3 together).
    The divergence below sets the step's size and does not cost its gain,
    as far as one step from `own2` shows. So the rework's case now rests
    on what a structured memory would do for play and for reading the
    network, not on unblocking the trunk.
  - Today's memory (`wesnoth_ai/memory.py`, `SlotMemory`): a side's 64 float32
    slots, read by the trunk as MEMORY tokens and rewritten after every
    decision through a learned gate per slot and channel (GTrXL), with
    nothing that ties a slot to what it holds.
  - Bearing on it: the gradient pass cuts the trunk's and the memory's
    gradient at 16-decision windows (tools/pg_pass.py `window`), so the
    self-play rounds never train what a write does more than 16 decisions
    later. The slot memory is 8% of a full-network step's trunk norm² in
    stage C (training/metrics/trunk_diagnosis_20261110.json). The simple
    loop (2026-11-17) no longer cuts it: its gradient runs over the whole
    game-side (`docs/simple_loop_prereg_20261117.md`).
  - Today's memory is why a trunk step is small (2026-11-10;
    `docs/status.md`, "What the numbers do not show"). On a few game-sides
    `own2`'s recurrence amplifies what a stepped trunk writes, and those
    sides (the top 1% and 5%) take 65% and 88% of a full-network step's KL
    for no measurable gain (59% and 84% ranked out of sample).
    The trunk's writes drive it, not the memory's own weights: stepping
    `slot_memory.*` alone reads under 1% of the step's KL on the three
    sides walked.
  - The mechanism: `own2`'s memory holds one pattern through a game's
    first turns, and while it is held the gate and the trunk together
    regenerate a difference along it (0.96 to 1.05 a write, where a random
    difference loses 10% to 13%). A trunk step writes that pattern higher
    at every write. By decision 100 the pushes add up to 116 to 420 times
    one write's, and the release comes turns late or not within the
    decisions read.
  - Three tests for a new memory, from those readings
    (`scripts/window_20261029/trunk_memory_lane.py`, `trunk_step_tail.py`
    and `trunk_memory_states.py` on `feature/local-gpu-stage1`):
    - a memory gap set once decays on every game-side walked (today a gap
      of about 1% peaks at 60%, 54% and 8% on three);
    - a full-network step's KL does not gather in a few game-sides (today
      the top 1% hold 65%, or 59% ranked out of sample, against a
      heads-only step's 4%);
    - a step's KL through the memory stays near its KL at a given memory
      (today the memory holds 94% to 99% of it on the sides ranked 2nd to
      100th, and the step's own change of the policy is 60 to 100 times
      under the KL it is sized to). This one has no threshold yet: on the
      three walked sides that do not diverge the memory already holds 42%
      to 53% of the KL, so a healthy memory's share is not zero. It needs
      a baseline read on sampled sides first.
  - A caution on the mechanism: the pattern's level follows the game's
    phase on twelve of the 13 sides walked, so a new memory may still need
    to carry a clock that a step moves. The tests above ask that the
    step's effect stays bounded, not that the pattern goes.
  - The memory stays (rulings 2026-10-05 and 2026-10-09): this changes its
    form, not whether there is one.
  - **A reading for it (2026-12-16):** the memory the network reads at a
    turn's first decision was written before the enemy's turn. There it
    lowers the value estimate by about 0.10, twice what it does three
    decisions later, and that is the estimate's low reading at a turn's
    first decision. Reading the same board again with the memory just
    written restores 0.02 to 0.03 of it from turn 4 on and nothing at
    turns 2 and 3 (`docs/audit_fixes_prereg_20261125.md`, "2026-12-16").

## What the October program left open

The section "NEXT (2026-10-09)" stood here: the running record of October
2026 (the memory's cost in play and its remedy, the speed rounds, the
training design group, the removal of the hand-set pieces, the Rust
core's takeover). It is archived verbatim at
`docs/archive/backlog_next_20261009.md`. The state since is in
`docs/status.md`, and its rulings are in `CLAUDE.md`, "Rulings in force".
What it left open, none of it blocking the run:

- **Eight Rust functions that Python no longer calls** go with the next
  phase bump: `encode_raw_streams`, `unit_reach_arrays`,
  `enumerate_moves`, `observe_side`, `reach_rows`, the combat
  `resolve_attack`, `databases_loaded` and `build_corpse_fields` (counted
  2026-12-18: no tracked Python file names them). Three Rust comments
  that cite the removed swap detector go with it (`combat.rs`,
  `core_attack.rs`, `outcomes.rs`).
- **The optimizer bench is built, not run** (0.28.0,
  `scripts/optimizer_bench_box.sh`: 16 arms over the same 1,000,000
  positions, about 6 hours and $2.50 on a box). Its reading criterion is
  not pre-registered, and running it is a training run that waits on the
  user (ruling 2026-10-15).
- **The box's input cache has not been used on a box**
  (`scripts/box_inputs.sh`, 0.27.0). Its keys rest on version numbers,
  not on a hash of the builder's code: a builder change that bumps none
  of them would restore a stale input.
- **fp8 inference failed its gate** (0.30.0,
  `docs/fp8_inference_prereg_20261019.md`). Per-token activation scales
  were not tested.
- **Imitation's remaining gains are parked** (CLAUDE.md). A further run
  starts from `tier-b/imitation_anneal_20261003/hold2.pt`, the weights
  before the rate was lowered. The imitation type head's weighted label
  smoothing left the code at 0.31.7, so a retrain differs from `own2`'s
  recipe in that factor, and `scripts/imitation_anneal_box.sh` is
  refused until its law seed is re-read under cross-entropy formula 2.
- **The items the parity-memory audit deferred:**
  `docs/parity_memory_audit_20260929.md`, "After the retrain".
- **If a turn search is built again:** the turn-level gap's RICH reading
  (7 of 60, `docs/turn_gap_ref_prereg_20260921.md`) carries two caveats.
  Two of the seven positions carry luck in the alternative's favour, and
  every search and playout ran on the true state under fog
  (`docs/hidden_information_20260926.md`), so a turn search needs a
  determinized root before it meets a match.
- **Standing, taken whenever there is room (user, 2026-09-25):**
  - *Signal telemetry in every trainer.* The earlier trainers record it
    (`tools/signal_telemetry.py`, `tools/az_signal.py`); the list of
    those that do not is in the archived section.
  - *The refactor for navigation, documentation and separation of
    systems* (`docs/refactor_plan_20260925.md`; steps 0, 1 and 3 done).
    Left: step 2, the deletions the user approves, and step 4, the
    simulator with the `replay_dataset` split.

## Open after the 2026-09-25 night crawls

Five read-only crawls (documentation, the silent-failure class, box
operations, dead code and structure, the simulator and its Rust core)
ran while the turn-value box worked; what they found and was not fixed
the same night:

- Decided 2026-09-28 (user order): the Rust core replaces the Python
  one (item 3 above). `scripts/diff_core_box.sh` is superseded by
  `scripts/core_certify_box.sh`; CI still has no replay coverage (a few
  committed game records chosen for their engagements would give it).
- Done in 0.7.16 (Rust phase 16): the dead mirror `_move_rejected_hexes`
  deleted in both languages; `rem_euclid` for a negative start slot; the
  core's village-count invariant; the Rust observation's zone of control
  follows the engine's rule; array-length errors name the array and the
  sizes; the reach and enumeration kernels each gated on the phase they
  need (`tools/kernel_status.py` reports them apart). No measurement moves.
- Done in 0.8.0: WL_Troll_Toll finds its scenario
  (`scenario_id_of_cfg` reads the scenario tag's own `id=`, macro
  definitions left out), so its 5 corpus games load their scenario WML;
  the corpus rebuild carries it.
- Done (fix/time-area-slots, Rust phase 17): a time area keeps its own
  slot under a random start (docs/wesnoth_rules.md "A time area keeps its
  own slot"); no corpus game or self-play game moves.

- Done (user ruling 2026-09-28): no faction is forced on eval games;
  both sides draw uniformly from the six default-era factions. Every Elo
  number from 2026-07-04 to 2026-09-27 had a Knalgan side, and a match
  under the uniform draw does not pool with them.
- **`obs8` has no self-pin on record** (terrain has +2 +- 12 at `raw:t0`,
  800 of 1,029 games decisive). Approved 2026-09-28: one rides on the
  next box.
- **The value corpus has no game of the four eval maps with a third
  side** (`build_value_corpus` counted `[side]` blocks; fixed in 0.7.7):
  a rebuild adds about 1,500 games and needs a CPU box.
- **Mid-game exports on three-side maps:** `sim_to_replay.build_save_wml`
  loops over every SideInfo and raises "no leader record for side 3" on a
  replayed three-side game, so a validation export of a mid-game start
  drawn from such a game fails (only reachable with
  `--midgame-dataset replays_dataset_imitation`, or after the value
  corpus rebuild).
- **Box scripts not on the library (0.7.11):** 34 of the 36 `scripts/*_box.sh`
  are records of past runs and keep unbounded steps, no exit trap, stops
  that accept any 2xx and `ALL_DONE`-first uploads; port any of them to
  `scripts/box/boxlib.sh` (docs/box_runbook.md) before running it again.
  The unit-vocab retrain's script is ported, with a 30-minute stall
  window since the trainer logs its resume skip (0.7.15).
- Done (user ruling 2026-09-28): `scripts/box_stop_on_abort.py` is
  retired; its escrow is `scripts/abort_escrow.py`, the launch flows stop
  boxes with the per-box key, and no provisioning places the account key
  on a box.
  `scripts/observation_retrain_box.sh`'s stop could have written the
  instance key to `stop.log` on a network error (a record of a past run;
  the unit-vocab script's stop does not).
- Done (0.52.11, 7ea54f40): `CoreState._apply`
  (`wesnoth_ai/game_core.py`) raises `ValueError` on a command kind it
  does not name, the state untouched, where it passed one silently. The
  item's earlier text is in `docs/archive/backlog_closed_20261218.md`.

## Reproducibility (2026-09-26 crawl; fixed in 0.7.14: eval_sim and elo_ladder dice, the pretrain probe's order)

The match path holds: each game is a function of its slot, up to the
documented bf16 batch-composition noise, and the recorded 800-game seed
bases are disjoint except the documented offset-sweep overlap. Open:
- The turn-gap confirmation's in-turn dice (docs/turn_gap_ref_prereg_20260921.md
  status line): re-realize positions 15 and 57 under a second turn salt,
  and re-realize the turn per playout in any future confirmation.
- Relaunched `sim_self_play` legs replay the first segment's setups and
  dice (`random.Random(args.seed)` and the iteration counter restart; the
  salt ignores the run seed); quarantined legs only, `az_loop` is sound.
- Quarantined VG grounding: a state's rollouts fork one sim and roll the
  same dice while their variance is treated as independent;
  `TurnCommitPolicy._ground_rng` is identical in every actor. The
  quarantined human anchor seeds each game from a salted `str` hash.
- Done: searched eval players (MCTS, TCS, plan tournament) take their
  side's per-game seed in `elo_eval_game`, the plan tournament's own
  generator included. `elo_ladder` still builds its searched player once
  for the whole ladder, unseeded.
- `scripts/endturn_offset_sweep_box.sh` still steps its seed base by 100
  between 800-game matches (a record of a past run; port it to the box
  library before running it again). `endturn_readout.py` refuses the
  independent-arms SE for arms that share (side, seed) slots and says how
  many they share; a paired per-slot comparison is not built.

## The imitation corpus's labels (2026-09-26 crawl; each changes the corpus)

A crawl of the data path from raw replays to the trainer's pairs (every
label slot checked on 23,043 pairs of 85 games, 0 mismatches; the
committed guard's own run read 0 of 22,318 pairs of 84 games) found five
problems that only a re-extraction fixes; the retrain that would carry
them is the user's decision. The corpus-wide counts below are the
crawl's and were not recorded; docs/corpus_v2_20260926.md's samples
are.

**The corrected pipeline landed in 0.8.0** (docs/corpus_v2_20260926.md;
`CORPUS_VERSION` 2; today's corpus files and records load and label as
before, 6,850 pairs identical): a move the engine stopped early is
labelled with the clicked hex when it is a legal target (5.7% of move
labels; a move whose order simply ran past the turn keeps its stop,
which was right); a game is cut where a side's turn is played by the
other side's player after a surrender or a control change
(`tools/replay_control.py`, 6.4% of winner actions on a sample); winners
come from a committed labeller (`tools/replay_outcome.py`: leader death,
then the surrendering side loses; a surrender by the side more than 5%
ahead on material is abandoned, no labels); dedup on a 30-command
prefix; label-slot guards at pre-encoding; games where the AI played a
player side are left out at build (`quarantine_ai_player_sides`: 53 of
600 sampled games, 7.9% of winner actions, the AI the labelled winner in
12). **The rebuild is a box job:** the raw replays and the dispositions
ledger (0.23 GiB) must first go to HF (`tools/stage_raw_corpus.py`), then
`scripts/corpus_v2_rebuild_box.sh` runs on the box library, about 5-7
minutes on 16 cores; the pre-encoding and the retrain follow. The script
that wrote the dispositions ledger, like the old outcomes labeller, is in
no commit.
- **The value corpus's surrender winners are inverted:**
  `tools/build_value_corpus.py` read the [surrender] command's side number
  as 1-based when it is 0-based, so all 1,334 surrender games of
  `replays_dataset/value_corpus_index.jsonl` name the surrendering side as
  the winner (fixed in 0.8.0 with a test; the index is not rebuilt; its
  readers: mid-game starts, `value_finetune`, `probe_value_head`;
  `value_head_fit` reads the imitation corpus and is not affected).

- **A move's label is where the unit stopped, not the hex clicked.**
  `extract_replay` cuts each `[move]` at the checkup's `final_hex`, and
  the label takes the last hex: 192,575 of 3,017,162 player moves
  (12,194 games; 191,697 of them in fog games) stopped short of the
  clicked hex, 2.8 hexes on average. About 82% of them stopped on
  sighting an enemy (1,437 of 1,753 in the doc's 150-game sample); the
  rest ran past the turn's movement, where the stop is the right label. The simulator does not model
  sighting interrupts (docs/wesnoth_rules.md "Replay [move] playback:
  skip_sighted"), so in our games the chosen hex is where the unit goes;
  the label should be the clicked hex, the state still the stop.
- **Play after a surrender is trained as a game.** 2,669 games keep a
  player's actions after the other surrendered or left, when one player
  controls both sides: 94,655 winner-side commands (71,672 after a
  surrender message alone; 702 games with 20 or more; the corpus total
  was not counted, and in the doc's 300-game sample the cut removes
  3,015 of 47,199 winner actions). Cut each game at a
  player's first surrender, and at a leave once the side changes hands.
- **433 surrender games name as winner the side the server says
  surrendered** (16 holdout, 66,442 winner actions), and the script that
  wrote `training/logs/replay_outcomes.jsonl.gz` is in no commit, so its
  rule cannot be audited. Commit a labeller in which the surrendering
  side loses, and treat a surrender by the side ahead on material as
  abandoned (no labels). Leader-death winners check out (200 of 200).
- **Reloaded games escape the dedup:** 9 clusters (19 games) share their
  first 30 or more commands and then diverge (the key hashes 200); none
  straddles the holdout. Cluster on a 30-command prefix, keep the longest.
- Done (the parity observation, 2026-09-29): village gold is a column of
  the global row (`wesnoth_ai/encoder.py`, `VILLAGE_GOLD_NORM`). The
  item's text is in `docs/archive/backlog_closed_20261218.md`.


## Hidden information in the search (2026-09-26 crawl)

docs/hidden_information_20260926.md. The mask and the encoder respect
fog; MCTS, the turn-commit search, the plan tournament, the turn-gap
playouts and the turn-value playout reads run on the true state. Open:
- **Decision: the belief model** a determinized root draws from (last
  seen hexes advanced by reach, uniform over reachable fogged hexes, or
  learned from the corpus), and PIMC (one search per sampled world)
  against information-set MCTS (one world per simulation). Phase 2's
  turn search needs it before its gate.
- **Decision: principle 6's scope.** CLAUDE.md bars god view in the
  mask only; extending it to search and playouts that choose or grade
  actions (a training-time critic stays allowed) is the user's wording.
- Tag searched procedures on fogged games (for example `mcts:32+godview`)
  until the root is determinized, so their numbers are not read as fair
  strength.
- Re-grade the seven confirmed turn-gap pairs from sampled worlds once a
  belief model exists (with the second-salt re-realization of 15 and 57).
- Done with the applier's retirement (0.18.0): `Observation.detached()`
  and its rows for hidden units are gone.

## What the network observes against what a player sees (2026-09-26 crawl)

Closed by the parity observation (`docs/parity_memory_design_20260929.md`,
"What the network observes"), in every reference since `parity2`
(2026-10-02): a unit's weapons, resistances, traits and statuses; the fog
overlay, and the enemy's last turn as sightings with a learned memory for
anything older; mushroom grove and reef; the time of day at each hex; the
village gold and support, and the enemy's economy with fog off; the village
bit under fog; the enemy's faction as a posterior. Scenery on fogged hexes
stays shown, by the user's ruling of 2026-09-29 (that design's ruling 4).
The section's text is in `docs/archive/backlog_closed_20261218.md`,
verbatim. Of its relevant-set item, version 2 of the set added the six
hexes around each own unit, and the user ruled on 2026-11-25 that the
enemies' reach is not a gap (`docs/blindspot_audit_20261125.md`, gap 5).
What stays open beside it is that audit's gap 1, the hexes with no token
(`docs/status.md`, "Open").

## Open after the 2026-09-25 audits

Found by five audits (rules, observation, training, evaluation, tests
and hygiene) and not fixed in 0.6.1-0.6.7.

- Done (user ruling 2026-09-28): a recruit ordered onto an occupied
  hex goes to the vacant castle hex nearest the leader, gold spent, as in
  the engine; the ordered hex is still rejected for the turn
  (docs/wesnoth_rules.md "A recruit onto an occupied hex").
- **Deletions (user review 2026-09-28, one item at a time).** Done: the
  42 files the user approved (the old policy registry, profiling,
  replay_builder, benchmarks/, four signal_profiler drivers, the
  July-September probes, smokes, dashboards and corpus one-shots). Kept:
  `download_replays` (corpus growth) and `eval_daily` (to rework, below).
  Not yet reviewed: the functions and methods with no caller, the unused
  argparse flags, dataclass fields, constants and configs, and the tests of
  dead code (docs/refactor_inventory_20260925.md section b); the review
  stopped at the file level. Quarantined code may be
  moved or archived (user ruling 2026-09-28).
- **Fidelity tools to audit before use** (user ruling 2026-09-28):
  `diff_move_final_hex`, `diff_unit_counter`, `dump_unit_states`,
  `make_strict_replay` and `check_mask_coverage` predate the September
  simulator fidelity fixes; each is to be validated before its next use.
- **`eval_daily` becomes an on-demand eval against Wesnoth's RCA AI**
  (user 2026-09-28), and the latest checkpoint is to be played against the
  RCA AI some time (live Wesnoth: a box, or the laptop with the user's word).
- **The corpus's candidate list has no committed builder:**
  `build_imitation_dataset` reads `training/logs/replay_dispositions.jsonl.gz`
  (36,309 raw replays classed by era and mods on 2026-08-07), and the script
  that wrote it is in no commit, so a replay downloaded later cannot enter
  the corpus. Commit a builder that reproduces the ledger's classes on the
  existing pool.
- **A lever to measure: the attack hex.** For an attack on a unit the
  attacker is not next to, the simulator picks the hex by route cost
  (`wesnoth_sim.py:1016`), in effect the nearest; ranking by the
  attacker's defense there is a decode change, measured by a match.
- Done (the parity observation, 2026-09-29): recruit options code their
  alignment as board units do; the core reads the recruits' types itself
  (`core_parity.rs`, `recruit_base_stats`). Only the encoding without
  the parity flag (`encoder._alignment_value`, `obs8`'s) keeps the swap.
  The item's text is in `docs/archive/backlog_closed_20261218.md`.
- **Engine rules, latent or rare:** exact counter-weapon ties (the
  engine's summation order) and the berserk prediction's 99% cutoff;
  teleport in reach and vision (0 of 207,184 corpus moves); scenario
  ability names by `id=` against the scrape's macro names; `apply_to=
  hitpoints` forms; `[modify_side] income=` as an offset; a recruit on a
  castle-village capturing it; an out-of-range weapon index replaced by 0
  without a warning; the order of turn events.
- **Training:** `az_loop` trains on at most 4,000 experiences per step
  without saying so; `--stream` publishes trial weights of the line
  search and actors accumulate boundary pairs; `value_pretrain
  --freeze-trunk` accumulates encoder gradients; loaders drop games or
  pairs at DEBUG (the replay size filter, the holdout probe and the value
  loaders report theirs since 0.7.2); the anchor caches encode the full board whatever the
  basis.
- **Evaluation:** the committed catalog mixes `raw` and `mcts:32` edges in
  one fit; the catalog's duplicate-game key depends on which label is A;
  a game's 2,000-action cap is recorded nowhere.
- **Host:** on a slow shared host the eval-style inference server is
  launch-bound (turn-value box: 25 requests per batch, 34.6 ms infer, the
  GPU 6% busy); the graphed server is the lever there
  (docs/box_specs.md "The graphed server on a quiet host").
- The box scripts of past retrains import the seeding function 0.6.7
  removed; they are records, and fail at the vocabulary step if rerun.

## Open after CI landed (2026-09-23)

- **The corpus tests never run on CI.** 33 of its 49 skips need
  replay, imitation or value data that is not in git, among them the
  SL trainer, pathfind parity and relevant-set imitation tests. A few
  extracted games committed as a fixture would run them. The repo is
  public and the corpus is other players' games, so which games (if
  any) may be committed is the user's call; the AI-vs-AI fixture
  `tests/fixtures/strict_sync_hamlets_t9.bz2` is the precedent.
- **Seven Rust `#[test]` functions run nowhere:** six in
  `rust/wesnoth_core/src/encode.rs` and one in `core_parity.rs`. CI
  builds the wheel but does not run `cargo test`. With pyo3's
  `extension-module` feature unconditional in Cargo.toml the test binary
  probably fails to link against libpython (not verified: no record
  shows a `cargo test` run). A `cargo test` step on CI settles it.

## Closed sections

The sections closed between 2026-09-12 and 2026-09-24 (fixes that
landed, phase 1's record, the time of day trained into `obs8`, the
scenario builder, the review of 2026-09-14) are in
docs/archive/backlog_closed_20260926.md, verbatim.

Moved 2026-10-08 to docs/archive/backlog_closed_20261008.md, verbatim:
the value head study, phase 2's prerequisite, the training-signal
panel, the cheap measurements, the corpus census, the stale-claim
sweep, the mirror audit, the lifecycle audit and the hide-cover
review. Items still open inside them: the mirror audit's notes on
what `diff_core` does not compare, `tools/mask_sim_fuzz.py` in no
test, the CUDA numerics tier that never runs on CI, and
`diff_replay._castle_network_from` duplicating the castle network;
the lifecycle audit's eval-path leaks (`WorkerPool` dropping a killed
worker unclosed, `run_elo_batch` stderr handles, `az_loop`'s untimed
probe children); `burrow` and `swamp_lurk` unmodelled.

## Rulings (user, 2026-09-05; reference player 2026-09-20 and 2026-09-25)

- 2026-09-25: the reference player is `obs8` at `raw:t0+eo-1.5`
  (terrain's recipe retrained on the observation of epoch 8; +73 +- 13
  Elo over `terrain`, docs/observation_retrain_prereg_20260924.md),
  adopted on the condition that it beat the previous reference.
- 2026-09-20: the reference player is `terrain` at `raw:t0+eo-1.5`
  (the terrain-set arm decoded with the end_turn logit offset -1.5;
  `configs/reference_player.json`, `tools/reference_player.py`).
  "Moving the bar up is a good thing." Every number measured against
  `relset` at `raw:t0` stays valid as a number against that player;
  nothing is chained across the two references.

- No optimizations conditioned on the current MCTS-like training
  algorithm (leaf reuse, adaptive sims, search batching): the
  training method may change. Throughput work stays on the generic
  path: tokens per leaf, the server's per-batch cost, evaluation
  cost, the training step.
- Evaluations and training legs bill real hours: scope every box
  test to the smallest informative version, train sparingly. The
  relevant-set retrain is authorized at my judgment; it runs only if
  the zero-training probe of the seed in that mode says it is needed.
- Temperature is a tool for decisive playouts, not an object of
  study; the seed will be retrained.
- Results and logs are generated on the run, never as atomic dumps
  at the end: every tool writes partial results as it goes so an
  ongoing process can be checked; a box job past ~1.5x its estimate
  gets inspected and cut.

## Ops notes that are still true

- Boxes: propose specs and cost, wait for a yes, `vms_enabled=false`,
  CPU model EPYC or Ryzen, destroy at the end. `scripts/rent_box.py`
  does it through Vast's SDK (the `vastai` CLI binary is blocked on the
  laptop): `search` lists offers without VM hosts, `create OFFER_ID
  --onstart <script>` starts the image with an onstart that fetches the
  named script from HF `tier-b/staging/` and runs it detached,
  `status` and `start` follow an instance, `destroy` ends it. The
  retrain scripts since 2026-09-24 (`observation_retrain_box.sh`,
  `unit_vocab_retrain_box.sh`) leave ALL_DONE on HF and stop their own
  instance on every exit (`stop_self`).
- No compute on the laptop beyond sub-minute microbenchmarks.
