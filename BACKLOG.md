# BACKLOG

Live backlog for `docs/plan_20260904.md`. The pre-restart backlog
(1,055 lines of rulings and open items, 2026-05 to 2026-09-04) is
archived verbatim at `docs/archive/backlog_20260904.md`.

## Open after the input change (2026-11-25)

The branch `feature/input-facts` (the unit row of version 2 and the end of
the attack from a distance; `docs/input_facts_prereg_20261125.md`), merged
at 0.36.0. Small items it leaves, none blocking the run:

- **The earlier self-play's actors do not carry `unit_row_version`**
  (`tools/actor_pool.py`, `tools/actor_worker.py`, `tools/turn_gap.py`,
  `tools/net2net.py`). They build their encoders at version 1, so a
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

## NEXT (2026-10-09)

**Measured 2026-10-09** (runs Q1, Q2, Q7 approved by the user; five boxes,
$1.47 in all):
- **`parity3` without its memory beats `parity3` with it by +105.5 +- 12.8
  Elo** (810 games, 800 decisive); 16 slots play as 64 (0.0 +- 12.3); the
  self-pin reads -2.6 +- 12.3 (docs/parity3_baselines_prereg_20261008.md
  "Measured"). The memory player makes 9.6 decisions per side-turn against
  11.0 and stalls to the turn cap far more often. **User ruling 2026-10-09:
  removing the memory is unacceptable; that it plays worse is a serious
  design flaw to root-cause, not a metric to set aside.** **Root-caused
  2026-10-11** (docs/memory_in_play_parity3_prereg_20261009.md
  "Measured"): a stronger end_turn offset recovers 65 of the 105 Elo and no
  more (the same at -2.5 and -3.5), a reset at each side-turn recovers
  nothing, and the memory changes a quarter of the decisions on human and
  own games alike: on human games it predicts the human better (+0.137 in
  log prior, more the longer the game), on its own it plays worse and ends
  turns four times as often. The memory was only ever trained to predict a
  human from that human's history, never on the consequences of its own
  play (causal confusion of history-conditioned imitation). The remedy is
  training on its own trajectories. **Round 1 measured 2026-10-11**
  (docs/memory_own_trajectories_prereg_20261011.md "Measured", $2.1): a
  fine-tune on 5,472 of its own recorded game-sides toward its memoryless
  reading, mixed with the human corpus. The tuned checkpoint at 64 slots
  ties `parity3` at 0 slots (-4.3 +- 12.3, it lost by 105.5), and at 0
  slots beats it by +37.4 +- 12.3: training on its own games made the
  network stronger, and the memory's cost against its own 0-slot reading
  fell from 105 to about 42. **Confirmed 2026-10-11**
  (docs/own_confirm_prereg_20261011.md, $0.45): +88.6 +- 12.7 over
  `parity3` at 64 slots, adopted as the reference `own1`; within its own
  weights the memory costs about 22 Elo (-21.7 +- 12.3); its 0-slot reading
  +22.6 +- 12.3 over `parity3`'s, short of the 2-SE bar. **Round 2
  measured 2026-10-12** (docs/memory_own_round2_prereg_20261011.md, $2.5):
  saturated. On `own1`'s own games toward its memoryless reading, `own2`'s
  memoryless reading does not improve again (-6.1 +- 12.3), and within
  `own2` the memory no longer costs strength (+13.0 +- 12.3 for 64 slots
  against 0); `own2` against `own1` at 64 slots +16.5 +- 12.3, short of the
  bar, so `own1` stays the reference. The memory's flaw is closed. Next: a
  teacher better than the policy's own reading. **Self-play RL in rounds was
  proposed and withdrawn before any code** (docs/selfplay_rl_rounds_prereg_20261012.md,
  decision record: the played-action tilt is too weak at any N, the
  advantage was mostly the value head). Next: the rollout evaluator (Q5),
  step A pre-registered (docs/rollout_regrade_prereg_20261012.md): the turn
  benchmark re-graded by rollouts from the mover's own view, with an
  end_turn offset match for `own1`, about $0.3. **Measured 2026-10-12:
  Fail** (docs/rollout_regrade_prereg_20261012.md "Measured"): -0.002 +-
  0.018 against +0.049 on the true state; `own1` at offset -2.5 -12.2 +-
  12.3, the decode stays. With step 1 it says the hidden units are what
  makes a position rankable: the next evaluator is a belief over them.
  Building meanwhile (user, 2026-10-12): the decode knobs tuned against
  matches (docs/decode_knobs_prereg_20261012.md) and the look-ahead's
  material evaluator fixed for gold and exposure
  (docs/exposure_evaluator_prereg_20261012.md); the tactical engine waits
  for a design discussion with the user. **The fixed evaluator measured
  2026-10-12: neutral** (-8.7 +- 12.3 against `own1`; the recruiting fault
  gone, 4% of its changes recruits against 55%). **The decode knobs measured
  2026-10-12: flat** (docs/decode_knobs_prereg_20261012.md "Measured"):
  the search's winner (end_turn -3.0, attacks -0.59 with a time-of-day
  slope 2.53) +1.7 +- 12.3 against `own1` on fresh seeds; the decode stays.
  **The re-grade in belief worlds measured 2026-10-12: unresolved ceiling**
  (docs/belief_worlds_prereg_20261012.md "Measured", $0.45): with `own2`'s
  rollouts the true state selects +0.033 +- 0.016 over the base turn, and
  knowing the hidden units against not knowing them +0.015 +- 0.015 at the
  primary read; the benchmark cannot decompose a ceiling that small. The
  value read resolves it (+0.037 +- 0.015) and there the roster placed at
  random recovers most of it, the belief head's hexes nothing more.
  **The sequence trainer's speed measured 2026-10-13** (branch
  `feature/trainer-speed`, records `training/metrics/trainer_speed_20261013/`,
  about $0.75): on one 4090, the same windows of round 2's training,
  249.6 and 250.8 positions a second for the base code, 259.6 with the host
  waits removed, 277.5 with kept activations, 388.7 on the packed trunk and
  548.9 with both (2.2x the base); 709.9 with every record read first, so
  the loader now costs about a fifth of the step. The packed trunk changes
  the arithmetic (gradient cosine at least 0.995 against the padded trunk)
  and needs its holdout acceptance before a pass uses it.
  **Round 2 measured 2026-10-13/14**: the trainer
  (`feature/trainer-speed-2`, `training/metrics/trainer_speed_2_20261014/`)
  1,242 positions a second with columnar records and the window batched
  (520 for round 1's best on that box; the GPU now about 80% busy), 1,324
  with every record read first; the window-batched mode changes rounding
  (gradient cosine at least 0.99996) and needs the same acceptance as the
  packed trunk. Self-play generation (`feature/generation-speed`,
  `training/metrics/generation_speed_r2_20261013/`): own1 against itself at
  the reference decode, 3,700-3,790 games an hour for main, 8,150-8,210
  with 120 games in flight (six per worker process, play unchanged); the
  inference server's batch cost is nearly flat in its size, so depth is
  the lever. Generation plus one training pass over every position of a
  million games: about 228 box-hours at round 2's rates (122 + 106), about
  $110; the record walk and pre-encoding add about 12-18 box-hours, and the
  own-trajectory pipeline's teacher targets about 330 more (2,854 s for
  1.1 million positions in round 2), a stage to fold into generation.
  **Generation round 3 measured 2026-10-14** (`feature/generation-speed-3`,
  `training/metrics/generation_speed_r3_20261014/`): the single-thread
  serve loop and the raw-bytes wire, 1,487-1,497 decisions a second and
  11,020-11,134 games an hour at 120 games in flight (main 496-526 and
  3,730-3,810): 2.9x. The server's host stages still take about 11.7 of a
  batch's 18.5 ms (decode 2.3, encode 3.1, priors 3.6, finish 1.7, wire
  1.0, the forward 6.4); the graphed path loses at depth (its encode 20 ms).
  **Round 4 measured 2026-10-14** (`feature/generation-speed-4`,
  `training/metrics/generation_speed_r4_20261014/`): the server's host work
  in Rust, each game's memory kept on the server, the view refreshed in
  place: 1,612-1,625 decisions a second and 11,934-12,067 games an hour
  (round 3's code 1,435 on the same box, main 558-597): the GPU is busy 78%
  of the server's wall, so generation is now device-bound; eager inference
  runs at about 26 TFLOP/s against the trainer's 124. **The trainer's
  configuration B is accepted** (docs/trainer_acceptance_prereg_20261014.md
  "Measured"): packed, kept, columns, batched, compiled; fp8 failed its
  gradient gate; 64 streams and half the windows are not adopted.
  **B calibrated 2026-10-15** (`feature/trainer-speed-4` ecb8fe8,
  `training/metrics/trainer_calibration_20261015/`): with the activation
  budget sized from the device's memory in the run, B trains 1,477 positions
  a second through the pass's six largest windows, peak 21.3 GB reserved of
  24, 1.8 GB of headroom. A real run's flags: `--packed-trunk --columns
  --window-batched --compiled-trunk --activation-budget-gb auto`. The stream
  sweep: 32 streams 1,402, 64 streams 1,185, 128 out of memory.

**Speed (the list of 2026-10-14, all landed by 0.26.0):**
- Generation rounds 3 and 4 merged as 0.22.0, trainer rounds 3 and 4 as
  0.23.0.
- The rest of the list landed with the three branches below, merged
  2026-10-15 as 0.24.0 to 0.26.0: the compiled inference trunk (generation
  only, never eval), configuration B's measured activation budget, the record
  walk in Rust and the wheel's source hash.
- **The three branches:**
  - `feature/generation-speed-5` (ae6cdc6). Measured in
    `training/metrics/generation_speed_r5_20261015/`; bases within 3.5%, on a
    faster box than round 4's.
    - Round 4's configuration: 2,285 decisions a second.
    - Priors-only: 2,376. It is bit-identical, so it is for any self-play
      generation.
    - The compiled loop: 2,453.
    - The bf16 residual stream: 2,314.
    - Both together: 2,473 (repeat 2,407), about 17,400 games an hour. The
      compiled loop and the bf16 stream change rounding, so they are for
      generation only, never eval. Decisions per game stay 442-478 against
      465.
    - The profile: 12.5 ms of device time a batch.
      - The trunk takes 9.5 ms: GEMM 5.1, elementwise 3.1, attention 1.4,
        casts 1.0, layer norm 0.8.
      - A clamp kernel and fp32 residual adds take about 2.4 ms between them.
  - `feature/record-walk-rust` (5845966, phase 35). The core labels the
    record's commands and encodes in place. Corpus pre-encoding fell from 5.40
    to 1.42 ms a position and own candidates from 9-10.6 to 2-2.5 ms (laptop),
    byte-identical. The wheel carries a source hash that kernel_status
    checks.
  - `feature/trainer-speed-4` after its merge (ecb8fe8): the measured
    activation budget (`--activation-budget-gb auto`), expandable segments by
    default, the calibration arm.
- Left on speed, small: the move-then-attack candidates' view (about 16% of
  candidates), the clamp and fp32 adds in the inference trunk.
- **fp8 inference failed its gate** (0.30.0, `feature/generation-speed-6`,
  docs/fp8_inference_prereg_20261019.md "Measured", about $0.1).
  - fp8 runs on the 4090: `_scaled_mm` and the compiled fp8 loop both work.
  - Its logits lie further from the bf16 stream's than the bounds set
    before the run: 0.331 of the actor head's scale on `own1`'s weights,
    against a bound of 0.25. So no speed arm or play check ran, and fp8
    stays off.
  - Not tested: per-token activation scales.
  - The branch also brings the server's counter timeline, the compiled
    loop's state in the server's stats, and `tools/box_probe.py` with
    `rent_box.py rank`. No box script runs the probe yet.
- **Box inputs are cached on the model host** (0.27.0, `feature/box-input-cache`).
  - `scripts/box_inputs.sh` restores the corpus, the own sequences and,
    with `CACHE_SEQUENCES=1`, the corpus's sequences from
    `tier-b/input_cache/`. Each restore is checked against its key. On a miss
    the input is built and stored.
  - It is on by default in the trainer, memory-own, anneal and parity-memory
    box scripts; `INPUT_CACHE=0` builds everything.
  - Not yet used on a box.
  - A key rests on version numbers (the corpus and rules versions,
    `KIND_VERSION`), not on a hash of the builder's code. A builder change
    that bumps none of them would restore a stale input.
- **The self-play training plan** (the critical path):
  docs/selfplay_pg_design_20261015.md, revised after an independent review
  that found the first draft's measurement and pilot could not decide.
  - The method: policy gradient from game results, a luck correction
    (AIVAT), a cross-fitted state-only critic, and two behaviours to
    choose between: sampling every decision, or argmax with sparse
    sampled deviations.
  - R0 (about $2-3 after about a week of build) measures the gradient's
    signal against a sign-flip null and prices a resolved gain.
  - The records predict a million games or more, beyond today's budget.
  - **The luck share measured 2026-10-19** (0.29.0,
    docs/match_luck_prereg_20261019.md "Measured", about $0.03): over 23
    argmax matches (18,800 decisive games), the design's correction leaves
    0.940 (0.928 to 0.957) of a match result's variance, against a
    predicted 0.85. As written, the reading is Negligible.
    - All seven luck columns together leave 0.848, which would read Small.
      The pre-registration does not say which of the two decides once the
      control-variate clause fires.
    - The luck pass's place in R0 waits on the design discussion with the
      user, as does the rest of the plan.
  - **R0 rejected (user, 2026-10-19):** past runs were fire-and-hope, and
    almost every gain since August came from bug fixes. The user asked for a
    radical change of approach, learned only, strength first.
- **The training design group** (2026-10-19/20, 8 rounds of proposers,
  adversarial critics and a synthesizer, about 18 million tokens):
  docs/training_design_20261019/, the result in `current_design.md`, every
  number tagged measured, derived or unknown, the analyses in `analysis/`.
  - The core: in deterministic argmax self-play, a logged coin plays the
    runner-up at near-ties; the result, corrected by the simulator's exact
    luck terms, labels that decision without bias and without a critic; a
    closed-form head on the frozen network pools the labels; a PURE match
    adopts.
  - The main unknown is the near-tie spread: nothing on disk measures it.
  - Rulings it asks of the user: (a) to (g) in `current_design.md` section 7.
  - **`own2` measured as the base** (0.30.2, docs/own2_base_prereg_20261020.md
    "Measured", about $0.66): +22.7 +- 4.4 Elo over `own1` in 6,400 decisive
    games, lower bound +14.0, so the design's base is `own2`. As a PURE claim
    against the reference `own1`: +22.7 +- 4.4. Adopting `own2` as the
    reference (configs/reference_player.json) is the user's call.
  - **Near-tie coins measured** (0.30.3, docs/near_tie_coins_prereg_20261020.md
    "Measured", about $2.0; code on `exp/near-tie-coins`, not merged): the
    attack known answer, the smoke and batch 1 (60,000 decisive games, 9.3
    million band decisions) all pass their checks, so the label and match
    paths are right on real games. The mean near-tie advantage is +0.0003 +-
    0.0007 (none either way); no pair type resolves at a family-wise line
    (recruit>recruit +0.0070 +- 0.0024, z 2.9). The spread v needs the head
    (ruling (e)). Seed section 7 carries these numbers to the design.
  - **Design rounds 9-10 on the measurements** (0.30.4): the base is `own2`;
    batch 1's labels carry a learnable advantage at recruit near-ties between
    two units. A rule Bd (unit, unit x enemy faction, the side's earlier
    recruits), capped at two switches a side-game, is worth +24.1 +- 3.0 Elo
    in the coin world; uncapped rules interact (-12.3 +- 4.5). Next, match L
    tests it in uncoined play (`own1` + capped Bd on one seat, 37,800 games,
    about $1). The network recruits far less diversely than humans (1.35
    distinct types on turn 1 against 3.16). Rulings (a), (e), (h), (i) wait.
  - **Match L measured** (0.30.5, docs/recruit_rule_l_prereg_20261021.md
    "Measured", about $0.9; code on `exp/recruit-rule-l`, not merged): `own1`
    + the capped recruit rule Bd (frozen, 13f8f00e) beats `own1` by **+15.3 +-
    1.8 Elo** over 37,800 decisive games, every check clean. It is the first
    strength gain learned from the project's own self-play results. Below its
    sealed window [+17.6, +31.5] (seal +24.6 +- 3.0): transfer ratio 0.62, the
    shortfall in the coined continuations. Next by the design: S1 (about $26)
    and T (Bd on `own2`, about $1, iff ruling (h)); both wait on the user.
  - **The coin and recruit-rule code merged** (0.31.0, user approval
    2026-10-21): near-tie coins in the raw player (`--coin-band-a/-b`,
    `--coin-p-a/-b`), the attack-offset coin, the label, plant and readout
    tools (`tools/coin_*.py`), the recruit rule and its seat hook
    (`tools/recruit_rule*.py`), and both box scripts; every flag off by
    default, play unchanged when off.
  - **User rulings 2026-10-21** (seed section 8): the recruit rule is
    rejected, since nothing beside the network decides play ("The model
    should learn to recruit like a human iff recruiting like a human
    works"); learning from outcomes and fits on existing data are allowed;
    the player samples at temperature 1 instead of argmax; the coins are an
    ad hoc form of sampling, not a training mechanism. S1 and T are off.
  - **The recruit rule left the code** (0.31.3, `fix/remove-recruit-rule`):
    its seat hook, flags, `+rr` tag, fit and readout tools, box script and
    tests. Its frozen fit and readout moved to
    `training/metrics/recruit_rule_l_20261021/` as match L's record.
  - **`own2` is the reference** (0.31.4, user approval 2026-10-21): at
    `raw:t0+eo-1.5` with 64 slots, +22.7 +- 4.4 Elo over `own1` in 6,400
    decisive games (docs/own2_base_prereg_20261020.md). Tests of past runs
    pin `own1`; the own2-base box script refuses to run under the new
    reference. The move of the reference to sampling is a later change.
  - **Hand-set pieces left the code** (0.31.7, `fix/remove-hand-priors`, user
    approval 2026-10-21): the prior hardcoded bias facility (the combat
    oracle, Rust core phase 36), the mini-map end_turn nudge (phase 37), the
    material score for drawn games (a capped draw scores 0), the shaped
    reward (REINFORCE learns from the outcome alone), imitation's
    action-type loss weights (every cross-entropy unweighted), and the
    near-tie coin code (the luck fit `tools/fit_luck_beta.py` stays). Play at
    the reference decode unchanged.
  - **The aux margin head left the code** (0.31.8,
    `fix/remove-aux-margin-head`): the head, its `aux_score` output, the
    trainer's aux term, search's `aux_value_bonus` and their flags; the serve
    reply loses its aux slot (Rust core phase 38). Checkpoints that carry the
    head load with exactly its two keys dropped
    (`checkpoint_structure.RETIRED_MODEL_KEYS`); own2's outputs are
    bit-identical.
  - **Review of the cleanup, and its follow-ups** (0.31.10,
    `fix/cleanup-review-followups`): play, masks, the Rust wire and draws
    verified unchanged. The imitation type head's weighted label smoothing
    was live in `own2`'s recipe (a pro-attack tilt: on a move label the
    attack target was 7.8% instead of 2.5%), so the next imitation retrain
    differs from that recipe in this factor. Cross-entropy readings now
    carry `ce_formula` (2 since 0.31.7, absent = 1) and `lr_law` refuses to
    fit a mix; `scripts/imitation_anneal_box.sh` is refused until its law
    seed is re-read under formula 2. The MATERIAL-SIGN diagnostic left
    `elo_collect`.
  - **Design round 11** (0.31.6): the material for the optimizer discussion,
    `docs/training_design_20261019/optimizer_discussion.md`: policy gradient
    on `own2`'s games at temperature 1, one KL-sized step per round checked
    offline on held-out games; stage 1 ($1.65) and stage C ($2.73-5.71) wait
    on the user.
  - **Stages 0, 1 and C built, not merged** (2026-10-22, autonomous window;
    `feature/pg-integration`, tip 1e52cec, CI 39714607673 green; contracts in
    `docs/training_design_20261019/build_contracts.md`): the decision log and
    `--log-decisions`, label rows with cross-fitted b and β, stage 1's
    readouts and `scripts/selfplay_t1_box.sh` (which also measures the pass
    and evaluator rates and prices stage C); the gradient pass (`pg_pass`,
    per-split resumable, replay identity gated above a measured bf16 floor)
    and the network evaluator; the step math (`pg_step`, `pg_stage_c`: arms,
    KL search, Ĝ and ΔĴ, the ladder, the critical batch, the head floor, the
    gate's verdict); the planted offline readout; `scripts/stage_c_box.sh`.
    Each branch and the integration were reviewed adversarially and fixed
    (bugs caught: b's shrinkage variance divided by N, not N − C; stage C's
    plan undercounting forwards 3x; a precision floor that could hide a path
    bug; a 24 GB subsample store; an inflated resumed rate). The actor-level
    end_turn rule left the code with it. Waits on the user: approval of
    stage 1 ($1.65, at most $3.75), then of stage C ($4.3-7.8 at the
    recorded rate, re-priced by stage 1's measured rates).
- For the training plan's design (user, 2026-10-15): a curvature-aware
  optimizer as a candidate measurement. The 2014 saddle-free Newton paper
  (arXiv 1406.2572) does not apply: it costs many Hessian-vector products a
  step, and our failures were the training signal, not optimization
  stalls. Its modern descendants might cut the positions a self-play run
  needs: Shampoo (AlgoPerf winner), Muon (about half AdamW's compute, by its
  authors' fits) and, in RL, ACKTR's K-FAC natural gradient (2-3x sample
  efficiency). The cheap test is an imitation pass at equal positions,
  AdamW against Muon or Shampoo, on held-out loss (about $1). Choose it with
  the RL algorithm, since a trust region already uses curvature.
  - **The bench is built, not run** (0.28.0, `feature/optimizers`).
    - The sequence trainer takes `--optimizer adamw|adamw_hygiene|muon|soap|schedulefree`,
      `--weight-ema` and `--probe-weights`. The default stays the recipe's
      AdamW, bit-identical.
    - `scripts/optimizer_bench_box.sh` runs 16 arms over the same 1,000,000
      positions: about 6 hours, $2.50.
    - Its reading criterion is not pre-registered. Running it is a training
      run, so it waits on the optimizer discussion (user ruling 2026-10-15).
- **Step 1 read Kill** (docs/selfplay_program_20261008.md "Step 1,
  measured"): critics on the true state select better than material by
  about 2 standard errors but do not clear the correlation test; the critic
  a fair player can use (its own observation) does no better than material;
  more games of the same kind do not help. The learned-critic operator is
  not built at this scale. Pre-registered next: the rollout evaluator (Q5),
  priced for the user.
- **The material look-ahead is neutral** (-8.7 +- 12.3 Elo,
  docs/lookahead_material_gate_prereg_20261009.md "Measured"): the material
  read right after an action mostly rewards recruiting.

**0. The self-play program** (lead's decision 2026-10-08,
docs/selfplay_program_20261008.md): policy iteration with a one-step
look-ahead over the prior's top actions, exact combat outcomes as chance
nodes, and Muesli's clipped target; each round's tilted player gated
against `parity3` before it is distilled; its evaluator chosen by
measurement. Its code is at tag `archive/exp-value-policy-iteration` (the critics, the
look-ahead player, the gate script). The CPU turn planner's proposal
(docs/archive/selfplay_algorithm_design_20261007.md) is step 1's kill branch.

**Runs** (user, 2026-10-09: about $100 on Vast is the budget for the
foreseeable future; the lead decides runs, cents-scale diagnostics freely,
a costly run only when confident it proves worthwhile).

| run | state | cost | decides |
|---|---|---|---|
| Q1. Step 1, the critics | done 2026-10-09: Kill | about $0.6 | the evaluator is not a learned critic at this scale |
| Q2. `parity3`'s baselines | done 2026-10-09 | about $0.6 | the memory costs 105 Elo; 16 slots = 64; harness symmetric |
| Q7. The material look-ahead gate | done 2026-10-09: neutral | about $0.3 | material is no teacher; recruiting bias |
| Q3. Step 2's gate with a critic | dropped (Q1 Kill) | - | - |
| Q4. 20,000 self-play games for the critic | dropped (Q1 Kill; the size curve is flat) | - | - |
| Q5. The rollout evaluator: gain test with fresh dice, then gate | not built; pre-registered next after Q1 Kill | about $3-8 plus a build | whether rollouts make the operator a teacher |
| Q6. A KL-anchored actor-critic leg from `parity3`, 50,000 games | a candidate, not built | about $15-30 at 0 slots | direct improvement by outcomes with a privileged critic as baseline (the true-state critics carry ranking information material lacks); bottlenecked on the network, against the ruling of 2026-10-06 |

**1. `parity3` is the reference** (user ruling 2026-10-04): +82 +- 13
Elo over `parity2` (800 decisive games,
docs/imitation_anneal_prereg_20261003.md "Measured"), played with its
memory at 64 slots. Every number from here is measured against it.
**Next (user order 2026-10-04): self-play.** **User ruling 2026-10-05:
self-play keeps the memory;** its size is open to discussion, its
existence is not. It reaches every place that plays or trains the
network since 0.14.0 (docs/memory_everywhere_20261005.md). **User
ruling 2026-10-06: no self-play training on the current algorithm.**
Search-distilled self-play as `az_loop` runs it would need far more
compute than the project has; before any training launches, a new
training algorithm must handle the reward's sparsity, multi-step turns
whose plans are conditional on the dice (aleatoric outcomes inside the
turn), and the simulator's speed without being bottlenecked on the
network. That algorithm is item 0's program. The one size measurement
of the memory is `parity2`'s: 16 and 64 slots within noise in play.
Parked meanwhile:

- **Imitation's remaining gains.** The anneal rule's last estimate was
  0.061 of holdout loss a further epoch at the peak rate; a further run
  starts from `tier-b/imitation_anneal_20261003/hold2.pt`, the weights
  before the lowering.
- **The memory's cost in play.** It was 37 +- 12 Elo for `parity2` and is
  not measured for `parity3`. The investigation (branch
  `exp/memory-in-play`, now tag `archive/exp-memory-in-play`: the match records' tempo, a counterfactual reader
  and a box run the user declined) found no bug and no train/play
  mismatch: the player computes what the trainer computed, to the bit
  (tests/test_match_memory.py). The likely cause, unproven, is the
  player's own history in its memory, which training never showed it.
- **The items the audit deferred** until after the retrain:
  docs/parity_memory_audit_20260929.md "After the retrain".
- **Live games against the default AI: done (0.13.0,
  `tools/live_vs_rca.py`).** Its board check found the appliers not
  resting side 1's starting units on the game's first side turn, nor
  petrified units: fixed in 0.13.1 (records format 4). Since 0.17.0 its
  games run on the patched Wesnoth build (`tools/wesnoth_build`), which
  plays a hosted game's 70% experience (scenario-init oracle, 2026-10-07);
  the legacy eval path it superseded is deleted (0.15.5). Open: the first
  live game since then. It needs the add-on junction to point at a
  checkout that has the live stage; the primary checkout is back on
  `main` since 2026-10-08, which has it.

**Done: the turn-ranking value function FAILS** (2026-09-26,
docs/turn_value_prereg_20260925.md "Measured"): on 199 human-game
positions a linear arm on `obs8`'s trunk features reads 0.274, a head arm
0.269 and a rollout read 3 half-turns ahead 0.422 (corrected
within-position correlation; bar 0.7, kill 0.5), with the crash barrier
passed. By its rule the next proposal is a fine-tuned copy of the trunk
on the better labels; the reported readings (the HP margin after the
turn 0.397, a rollout read 7 half-turns ahead 0.532) belong in that
design. The code is at tag `archive/exp-turn-value`.

**Done inside the parity-memory retrain (2026-10-02):** the unit
vocabulary (docs/unit_vocab_retrain_prereg_20260925.md: every reachable
unit type on its own row), the corpus corrections (`CORPUS_VERSION` 5)
and the observation gaps the design corrects
(docs/parity_memory_design_20260929.md); one match measured them
together.

**2. Phase 2: turn search without a pre-grader.** The turn-level gap
under the reference is RICH (7 of 60 confirmed; caveat 2026-09-26: the
confirmation replayed each turn with the screen's in-turn dice, and two
of the seven, positions 15 and 57, carry luck in the alternative's
favour, +14 and +17 HP of the mover's: re-realize them under a second
turn salt, cents on a box, before building on RICH, which stands on 7
against a bar of 6) and neither forward-only
grader passes the section-6 check (both 2026-09-23,
docs/turn_gap_ref_prereg_20260921.md), so by the design's rules the
pipeline is built from rows 1 to 6 of
docs/archive/turn_proposer_design_20260905.md. **Found 2026-09-26: every search
and playout runs on the true state under fog**
(docs/hidden_information_20260926.md), the turn-gap grading included, so
RICH carries a second caveat and a turn search needs a determinized root,
drawn from a belief model, before it meets the 800-game gate. MCTS,
the turn search and the turn-gap tool carry the memory since 0.14.0.

**3. The Rust core replaces the Python one** (user order 2026-09-28;
docs/archive/rust_core_port_20260928.md). Done (0.9.0): units, events, the
encoding and every rule asked of a position are the core's, and it is
the state of record of the simulator, reconstruction and the pipeline
tools. Certified 2026-10-01 over the whole corpus (14,376 of 14,376
replays, clean again on phase 29;
training/metrics/fidelity/core_certify_20261001/). **Retired 0.18.0
(2026-10-09):** the Python applier, its builders, the Python rules and the
`WESNOTH_RUST*` switches are gone (+2,724 / -17,369 lines); the tools that
replay a record run on the core, and those that compared against or
debugged with the applier are deleted (the lead's decisions, tool by tool,
in the merge commit). An equivalence review played the same seeded games,
encodings, masks, record walks and pre-encodings on both sides of the
change and found them byte-identical, except the full-board masks after a
terrain change, where the old path offered moves onto friendly-occupied
hexes (Aethermaw; no checkpoint since `relset` uses the full board).
Open, small: six Rust functions Python no longer calls
(`encode_raw_streams`, `unit_reach_arrays`, `enumerate_moves`,
`observe_side`, `reach_rows`, the combat `resolve_attack`) go with the next
phase bump; 13 box scripts of past runs set the retired switches or call
deleted tools and are records only. Refactor step 4a is parked (tag
`archive/refactor-step4a-sim`).

**Standing, taken whenever there is room (user, 2026-09-25):**

- **Signal telemetry in every trainer.** Recorded by the self-play
  learner (`az_loop`, since 2026-09-03), the imitation trainer (0.7.0),
  the value-head fit on cached features, the value pre-training and
  `sim_self_play` (on by default, its cost in `sig_seconds`; 0.7.3;
  `tools/signal_telemetry.py`), and since 0.8.11 the self-play learner's
  full reading, gradient and update space with the cross terms, every
  iteration on 128 kept experiences (`tools/az_signal.py`,
  `<workdir>/az_signal.jsonl`; 1.67 s a probe against 1.11 s for the
  train step, a tiny network on the laptop CPU). Still without it: the
  turn-value fitter's head arm (tag `archive/exp-turn-value`) and the
  quarantined policy anchor's rehearsal steps. Open: `az_loop`'s norm
  telemetry draws its subsample from the loop's own generator
  (`tools/az_loop.py:752`), so switching it off would change the
  held-out split and every later iteration's seed.
- **Refactor for navigation, documentation and separation of
  systems.** Library modules live in `tools/` beside one-off scripts,
  and ten files are more than three times the 600-line target (counts in
  docs/refactor_inventory_20260925.md, taken 2026-09-25). Target: one package per system
  with a README each (what it does, entry points, invariants, tests),
  scripts as thin entry points whose documented command lines keep
  working, closed backlog sections archived. Plan:
  docs/refactor_plan_20260925.md. Done: step 0 (0.7.9: paths, source-
  reading tests, shared fixtures, the unpickler, the codemod) and step 1
  (0.8.1: the game loop, the eval players, the provenance helpers, the
  az trainer recipe, the benchmark states and the actor protocol out of
  their modules; two import cycles gone) and step 3 (0.8.8: the rules
  package, `wesnoth_ai/rules/`: the terrain table, the WML state reader,
  the scenario lists, the scenario builder and the scenario .cfg reader,
  with its README; `tools/scenario_events.py` keeps the event
  interpreter). Next: step 2, the deletions the user approves, and step
  4, the simulator with the `replay_dataset` split, one system per branch.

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
- **Structure:** `replay_dataset._apply_command` (783 lines) wants one
  function per command, named like the Rust core's methods, dispatched
  through a table that raises on an unknown kind (an unknown kind falls
  through silently today); the advancement carriers want one explicit
  context (the replay-side carrier ignores a game's pick-advance
  override). Refactor step 9 (docs/refactor_plan_20260925.md).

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
- **Model input:** village gold is never observed (other than 2 in
  3,210 of 17,019 games by the crawl's count; the host's `mp_village_gold`
  alone is 3, 4, 5 or 8 in 167, training/metrics/corpus_census.json, and
  map settings such as 2p_mini_edited's village_gold=3 carry the rest);
  global feature 3, "income", holds `base_income`.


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

docs/observation_parity_20260926.md compares `obs8`'s observation with
the 1.18.4 interface and counts each difference over 70 Ladder corpus
games (26,789 decisions). Every item changes the network's input: a
checkpoint flag, a retrain and a match each. Which of them ride with the
unit-vocabulary retrain, and which get their own arm, is the user's call.
In the order the counts suggest:
- **A unit's own weapons, resistances and traits** (161,919 of 455,569
  unit observations have weapons other than their type's; 3,254 of 5,331
  attacks involve one): about 79 unit columns, or 4 (damage and strikes
  per range) plus trait bits as a minimal form.
- **Poisoned and slowed** (4,812 decisions): 2 unit columns.
- **The fog overlay** (a "seen" hex flag) and **memory of enemies seen**
  (at 6,975 of 25,667 fog decisions an enemy seen this turn or last is
  hidden now): the flag is small; the memory is a per-side sighting record
  through the simulator, reconstruction, the Rust core and game records.
- **The relevant set's reach**: 30,648 of 142,848 hexes from which a
  visible enemy could hit an own unit next turn have no token; adding own
  units' neighbours costs 4% more hexes, the enemies' reach 52% (a
  separate, unrecorded count; the doc's Provenance section).
- **Mushroom grove and reef** have no class of their own (cave, shallow
  water): two terrain classes.
- **The time of day at a unit's hex** (668 of 1,488 decisions on
  Elensefar Courtyard in an unrecorded 4-game count; in the recorded
  census, 146 of 26,789 decisions over all maps): one per-hex column.
- **The enemy's economy with fog off** and **water villages under fog**:
  small, batch with village gold.
- **Information a player lacks:** the enemy's faction from turn 1 when the
  opponent chose Random (96 of 188 sampled player sides, unrecorded; eval unaffected);
  scenery shown on fogged hexes (recorded, not changed).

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
- **Model input:** recruit options code lawful and neutral the other way
  round from units on the board (`encoder._alignment_value`); fixing it
  changes the observation, so it waits for a retrain behind a flag.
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
- **`rust/wesnoth_core/src/encode.rs` holds six `#[test]` functions
  that nothing runs.** CI builds the wheel but does not run `cargo
  test`. With pyo3's `extension-module` feature unconditional in
  Cargo.toml the test binary probably fails to link against libpython
  (not verified; nothing here builds the crate). A `cargo test` step
  on CI settles it.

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
