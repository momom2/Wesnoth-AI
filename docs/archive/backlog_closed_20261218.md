# BACKLOG.md: items closed on 2026-12-18

Moved verbatim from `BACKLOG.md` on 2026-12-18. `BACKLOG.md` keeps a
line for each, with what is left open of it. What closed each:

- **"What the network observes against what a player sees"** (the
  crawl of 2026-09-26): the parity observation
  (`docs/parity_memory_design_20260929.md`, "What the network
  observes"), in every reference since `parity2` (2026-10-02). Its
  relevant-set item is closed in part: version 2 of the set added the
  six hexes around each own unit, and the user ruled on 2026-11-25 that
  the enemies' reach is not a gap (`docs/blindspot_audit_20261125.md`,
  gap 5).
- **Village gold**, from "The imitation corpus's labels": the parity
  observation's global row carries it (`wesnoth_ai/encoder.py`,
  `VILLAGE_GOLD_NORM`; fd79c981, 2026-09-29).
- **The recruit options' alignment**, from "Open after the 2026-09-25
  audits": under the parity observation the core reads the recruits'
  types itself and codes their alignment as board units do
  (`rust/wesnoth_core/src/core_parity.rs`, `recruit_base_stats`). Only
  the encoding without the parity flag keeps the swap.
- **The Python applier's structure**, from "Open after the 2026-09-25
  night crawls": `replay_dataset._apply_command` went with the Python
  applier, and the core keeps a game's pick-advance override itself
  (`rust/wesnoth_core/src/core_units.rs`, `apply_pickadvance`). Its
  point on an unknown command kind still holds for `CoreState._apply`
  (`wesnoth_ai/game_core.py`) and stays in `BACKLOG.md`.

---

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

## From "The imitation corpus's labels (2026-09-26 crawl; each changes the corpus)"

- **Model input:** village gold is never observed (other than 2 in
  3,210 of 17,019 games by the crawl's count; the host's `mp_village_gold`
  alone is 3, 4, 5 or 8 in 167, training/metrics/corpus_census.json, and
  map settings such as 2p_mini_edited's village_gold=3 carry the rest);
  global feature 3, "income", holds `base_income`.

## From "Open after the 2026-09-25 audits"

- **Model input:** recruit options code lawful and neutral the other way
  round from units on the board (`encoder._alignment_value`); fixing it
  changes the observation, so it waits for a retrain behind a flag.

## From "Open after the 2026-09-25 night crawls"

- **Structure:** `replay_dataset._apply_command` (783 lines) wants one
  function per command, named like the Rust core's methods, dispatched
  through a table that raises on an unknown kind (an unknown kind falls
  through silently today); the advancement carriers want one explicit
  context (the replay-side carrier ignores a game's pick-advance
  override). Refactor step 9 (docs/refactor_plan_20260925.md).
