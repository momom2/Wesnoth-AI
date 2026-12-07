"""Tunables for Wesnoth AI.

Deliberately small. Training hyperparameters, model sizes, and scenario
reference data from the earlier (deleted) ML code are gone — Phase 3
reintroduces them alongside the policy code that actually uses them.
"""

from pathlib import Path

from wesnoth_ai.paths import ADDONS_DIR, REPO_ROOT

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------

# Wesnoth executable: the WESNOTH_EXE env var if set (2026-08-04: lets the
# export-fidelity sweep run a source-built 1.18.4 on a headless Linux eval
# box), else the project's patched 1.18.8 when installed, whose command-line
# games get a hosted game's settings (tools/wesnoth_build/README.md), else
# the Steam install.
import os as _os
PATCHED_WESNOTH_PATH = (Path.home() / "Desktop" / "Perso" / "games"
                        / "wesnoth-1.18.8-patched" / "wesnoth.exe")
STEAM_WESNOTH_PATH = Path(r"C:\Program Files (x86)\Steam\steamapps\common\wesnoth\wesnoth.exe")
WESNOTH_PATH = Path(
    _os.environ.get("WESNOTH_EXE")
    or (PATCHED_WESNOTH_PATH if PATCHED_WESNOTH_PATH.exists() else STEAM_WESNOTH_PATH)
)

# Wesnoth userdata — where add-ons live, where Wesnoth writes its logs,
# and where our Lua side reads the action.lua file via the add-on
# directory junction.
WESNOTH_USERDATA_PATH = Path.home() / "Documents" / "My Games" / "Wesnoth1.18"
WESNOTH_LOGS_PATH = WESNOTH_USERDATA_PATH / "logs"

# Project layout — all source files of the add-on live here. Wesnoth
# sees them via the junction installed by main.install_addon().
#
# BASE_PATH is the repo root (wesnoth_ai/paths.py): `add-ons/`,
# `training/` and `logs/` all live there.
BASE_PATH       = REPO_ROOT
LOGS_PATH       = BASE_PATH / "logs"
ADDONS_PATH     = ADDONS_DIR / "wesnoth_ai"
SCENARIOS_PATH  = ADDONS_PATH / "scenarios"
LUA_PATH        = ADDONS_PATH / "lua"
GAMES_PATH      = ADDONS_PATH / "games"

# Installed-add-on location; a directory junction / symlink back to
# ADDONS_PATH, managed by main.install_addon().
ADDON_INSTALL_PATH = WESNOTH_USERDATA_PATH / "data" / "add-ons" / "wesnoth_ai"

# Artifacts from training runs. Phase 1 doesn't produce checkpoints;
# kept so the layout is ready for Phase 3.
CHECKPOINTS_PATH = BASE_PATH / "training" / "checkpoints"
REPLAYS_PATH     = BASE_PATH / "training" / "replays"

# ----------------------------------------------------------------------
# Run configuration
# ----------------------------------------------------------------------

# Was 2000 — with a 16-way actor pool (units + recruits + end_turn),
# ~1/16 of random actions end the turn, so 2000 actions ≈ 60 turns.
# That's far longer than necessary, and a random policy never finds a
# leader kill before hitting the cap — meaning every game terminated
# on TIMEOUT (terminal reward 0) and the ±1 training signal never
# fired. 500 actions ≈ 15-30 turns, still enough room for proper
# engagement but produces way more terminations per hour and raises
# the probability of a stumbled-upon kill registering in the queue.
MAX_ACTIONS_PER_GAME = 500

# How often to emit aggregated stats / save checkpoints. Only
# checkpoints fire when the policy is trainable; stats always.
LOG_FREQUENCY        = 10
CHECKPOINT_FREQUENCY = 100


# ----------------------------------------------------------------------
# IPC (see wesnoth_interface.py)
# ----------------------------------------------------------------------
#
# Lua → Python (state): Lua std_print()s a framed block; it lands in
#   <userdata>/logs/wesnoth-*.out.log; Python tails the file.
# Python → Lua (action): Python atomically writes a Lua chunk to
#   <game_dir>/action.lua; Lua reads via wesnoth.read_file; a monotonic
#   `seq` field lets Lua distinguish fresh from stale.

ACTION_FILE_NAME       = "action.lua"
STATE_TIMEOUT_SECONDS  = 30.0
ACTION_TIMEOUT_SECONDS = 30.0
STATE_POLL_INTERVAL    = 0.01   # lowered from 0.05 — Python's 50 ms tick
                                # added an avg 25 ms tail to every
                                # read_state. 10 ms cuts that to ~5 ms
                                # and matches the Lua-side POLL_MS.

# ----------------------------------------------------------------------
# Encoder feature normalization
# ----------------------------------------------------------------------
# Each scalar feature is divided by its NORM constant before being
# concatenated into the unit / global token. The NORMs are chosen so
# default-era values land in the [0, ~1] range (the transformer's
# input scale). Override at config-time to support custom eras whose
# unit costs / HP exceed these (a cost-200 unit feeds in as 2.5 with
# the default COST_NORM=80; clipping is fine but you might want to
# tune COST_NORM up so the spread of cost values is more uniform).

HP_NORM       = 80.0    # full Walking-Corpse's HP =~22; ladder Drake max =~70
MOVES_NORM    = 10.0    # ladder caps around 7 (Wolf Rider with quick)
EXP_NORM      = 150.0   # 4-level units (e.g. Lich) need ~150 XP to AMLA
COST_NORM     = 80.0    # ladder caps around 60 (Yeti, Lich)
GOLD_NORM     = 500.0   # default-era 2p starts at 100; 500 covers
                        # late-game gold accumulation
INCOME_NORM   = 50.0
VILLAGES_NORM = 30.0    # large 4p maps; 2p ladder caps ~15
TURN_NORM     = 60.0    # default 2p ladder turn limit ~30, 60 for safety

# Pre-seeded faction vocab. The encoder pre-binds these to specific
# embedding rows so cross-replay supervised training stays
# consistent (a state that happens to feed Rebels first wouldn't
# alone determine its row). Empty string is reserved for
# "unknown / unset" -> id 0; the six default-era factions follow.
# Era mods can extend the list (the encoder's `MAX_FACTIONS=32`
# bound leaves headroom). Order MATTERS for backwards compatibility
# with saved checkpoints; appending is safe, reordering is not.
DEFAULT_FACTIONS = (
    "",
    "Drakes",
    "Knalgan Alliance",
    "Rebels",
    "Loyalists",
    "Northerners",
    "Undead",
)

# The factions a side can draw in each era the corpus plays (a Random
# choice draws uniformly among them); a game state carries its era's
# list (`GameState.era_factions`). The Dunefolk era is the default era
# plus the Dunefolk faction (data/multiplayer/factions/dunefolk-default.cfg).
DEFAULT_ERA_FACTIONS = DEFAULT_FACTIONS[1:]
ERA_FACTIONS = {
    "era_default": DEFAULT_ERA_FACTIONS,
    "default": DEFAULT_ERA_FACTIONS,              # the default era's id in older replays
    "era_dunefolk": DEFAULT_ERA_FACTIONS + ("Dunefolk",),
}


# ----------------------------------------------------------------------
# Observation semantics epoch
# ----------------------------------------------------------------------
# Encoded observations are cached on disk: the pre-encoded corpora
# (tools/preencode_corpus.py) and the rehearsal cache
# (tools/policy_anchor.py). Both carry a fingerprint so a run refuses a
# cache built under a different vocab, hex basis or fog gate. Neither
# covered the SIM's OWN rules about what a player sees, so a cache
# built before such a rule changed would be mixed, silently, with
# encodings made after it.
#
# Bump this when a change alters WHAT A PLAYER SEES: the fog or shroud
# gate, which units are hidden, the hide abilities' terrain cover, the
# meaning of an encoder feature. Do NOT bump it for speed work that
# leaves the observation identical.
#
#   1  (up to 2026-09-12) the rules as they stood.
#   2  (2026-09-13) hide cover is the engine's [hides] terrain globs
#      (wesnoth_ai/rules/terrain_resolver.hides_cover) instead of a defense-key
#      table, so ambush, concealment and submerge hide units on a
#      different set of hexes (docs/wesnoth_rules.md, "Hide cover is a
#      terrain-CODE filter").
#   3  (2026-09-13) a scenario [effect] identifies an ability and a
#      weapon special by its `id=`, not by the tag carrying it, and
#      apply_to=new_ability is applied at all. Silverhead Crossing's
#      Tentacle now has the submerge its scenario grants it, so it is
#      hidden on the deep water it stands on, and its evil-eye attack
#      carries `magical`, which SETS chance-to-hit to 70 (tools/scenario_events.py).
#   4  (2026-09-22) the global features carry this turn's and next turn's
#      lawful bonus (GLOBAL_FEAT_DIM 6 -> 8).
#   5  (2026-09-23) generation reads a side's declared fog (three minis
#      play without it), and the statues of Caves of the Basilisk, Sullas
#      Ruins and Thousand Stings Garrison carry their own modifications
#      (1 hp, no moves) in generation and reconstruction alike
#      (scenario_events.apply_side_unit_modifications).
#   6  (2026-09-24) a side sees its fog as the engine keeps it: each
#      unit's vision is what it could reach with its full movement plus
#      the ring around that, and what the side cleared during its turn
#      stays clear until the turn ends (visibility.py, docs/wesnoth_rules.md
#      "Vision and fog"); it was a disc of radius max_moves around each
#      unit's current hex.
#   7  (2026-09-24) replay reconstruction hides a side's revealed hiders
#      again at its turn start after turn 1 (unit::new_turn), as the
#      simulator did; the simulator no longer does it at turn 1, where
#      the engine does not either.
#   8  (2026-09-24) the simulator ends the neutral side's turn (the
#      tentacles of six mini maps) through the end_turn command, as the
#      engine does for every side: a slowed tentacle's slow expires, and
#      a tentacle pinned at 0 MP loses `resting` and heals by
#      regeneration alone (docs/wesnoth_rules.md "End of a side's turn").
#      Replay reconstruction already applied it, so the corpora it
#      builds are unchanged; generated games on those maps change.
#   9  (2026-09-25) a declared zero village gold or village support is
#      paid as zero, not as the default (16 of 17,019 corpus games declare
#      one; no pool map does), and a unit that levels up keeps its
#      movement up to its new maximum with its traits, as unit::advance_to
#      clamps after re-applying them (a quick defender kept 5 of 6 moves).
#      The defender's counter weapon also follows the engine's level-up
#      scoring, which changes play, not what a side observes.
#  10  (2026-09-26) the global features read the other player's side as
#      the enemy (classes.opponent_of). A replayed game keeps a SideInfo
#      for every side its record declares, and in the 7,118 of 17,019
#      corpus games that declare a third side (four ladder maps, six
#      minis and WL_Troll_Toll) the encoder took the mover's own side for
#      the enemy: its faction id, and global feature 5 wherever the fog
#      gate did not recount it. Games generated from a scenario list the
#      two players only and read the right side.
#  11  (2026-09-30) the parity observation, behind its checkpoint flag
#      (docs/parity_memory_design_20260929.md "What the network observes"):
#      the sightings of the watched turn, the posterior over the enemy's
#      faction, statues on fogged hexes, the mushroom grove and reef rows,
#      each hex's time of day; and a side that delays its shroud updates
#      sees the fog it has committed (wesnoth_ai/delayed_shroud.py).
#  12  (2026-11-25) the unit row of version 2, behind its checkpoint key
#      `unit_row_version` (docs/input_facts_design_20261124.md): a unit's
#      level, its chance to be hit where it stands and per terrain class,
#      its movement costs, and for a unit that can attack the attack
#      window's lines against each enemy on a hex that touches its own.
#      A checkpoint without the key reads the rows of epoch 11 unchanged.
#      The same day the attack on an enemy the unit is not next to left
#      the legal actions: what a player can order changed, not what it
#      sees.
#  13  (2026-11-25) the user's rulings on the blind-spot audit
#      (docs/blindspot_audit_20261125.md). The encoding is unchanged; what
#      a player is told and what an order does changed:
#      - a game set up by a random draw is a game of two Random picks, so
#        the faction input starts at every faction of the era and is cut
#        by the unit types the side sees, where it was certain from the
#        first decision (`ScenarioSetup.random_factions`);
#      - a player's move under fog stops where it brings an enemy into
#        view (the core's `sighting_stops`).
#  14  (2026-11-25) a unit that levels up on its own side's turn with
#      several types to become is the side's to choose
#      (docs/blindspot_audit_20261125.md, gap 2; the core's `ask_advance`).
#      While it waits, the recruit rows hold its options on its hex and
#      nothing else is legal. The encoding's columns are unchanged.
#  15  (2026-12-04) two changes of docs/large_network_prereg_20261204.md:
#      - a unit that advances gains the must-have traits of its new type,
#        as in the engine: a Dark Sorcerer that becomes a Lich is undead
#        (docs/wesnoth_rules.md, "Advancement adds the new type's must-have
#        traits"). Generated games in which that happens change.
#      - the unit row of version 3, behind its checkpoint key
#        `unit_row_version`: an advancement option is the row of the unit
#        as it would become, and marked. A checkpoint of version 1 or 2
#        reads its rows unchanged.
OBSERVATION_EPOCH = 15

# The width of the pointer by which a weapon's score reads its target
# (model.py `weapon_q_proj` and `weapon_k_proj`; the checkpoint key
# `weapon_target` holds the width a network was built with, 0 for none):
# one query of this width per weapon slot from the attacker's token against
# one key from the target hex's token. 64 keeps the inference server's
# gather, one query per weapon slot for each legal entry of a batch, in
# tens of megabytes (server_priors.priors_outputs).
WEAPON_TARGET_RANK = 64


# ----------------------------------------------------------------------
# Holdout cross-entropy formula
# ----------------------------------------------------------------------
# The policy cross-entropy every holdout reading reports
# (tools/sequence_probe.py, tools/holdout_ce.py, supervised_train._evaluate)
# is written with the version of its formula, under "ce_formula". Readings
# of two versions differ in level and are never compared or fitted together
# (tools/lr_law.py refuses a mix). A reading without the field is version 1.
#
#   1  (up to 2026-10-21) the actor term multiplied by the action type's
#      weight (move 0.189, attack 0.628, recruit 1.748, end_turn 1.435),
#      the type term's label smoothing weighted by those of attack and move,
#      plus the target and weapon terms.
#   2  (2026-10-21) the actor, type, target and weapon terms, each
#      unweighted, with uniform label smoothing.
CE_FORMULA = 2
