"""Export a simulated game as a Wesnoth-loadable replay (.bz2).

Why: lets the user inspect simulated games directly in Wesnoth's GUI
to validate that the simulator's behavior matches Wesnoth's. Open the
exported file via Wesnoth's main menu -> Load Game -> Replays.

Strategy: a replay file is bz2-compressed WML. After
`[/scenario]` Wesnoth has a `[multiplayer]` block, optional
`[modification]`s, then a final `[replay]` block holding the command
stream. We take a SOURCE replay's bz2 (used as the scenario template,
since the simulator's initial state was built from it), strip the
final `[replay]`, and append our own command stream from the
simulator's `command_history`.

Caveats / known compromises:
- ATTACK commands carry FULL `[checkup]` blocks (per-strike
  chance/hits/damage + dies [result] children recorded by the core's
  fight). Wesnoth's synced_checkup COMPARES stored
  results against its own playback calculations and raises the
  SYNC/OOS error on mismatch -- every manual replay viewing doubles
  as a combat-parity verification (2026-06-12; fully non-interactive
  playback isn't possible on the stock binary, see BACKLOG
  "Wesnoth-playback verification harness"). Other command kinds
  still emit empty `[checkup]` acks (structurally required, verify
  nothing).
- We DO emit `[random_seed]` dependent commands after each recruit /
  attack -- Wesnoth's replay engine requires them ("found [recruit]
  command in replay expecting a user choice" if missing). The seed
  matches what the sim rolled internally (wesnoth_sim.request_seed),
  so playback reproduces the sim's trait / damage rolls bit-exact.
- Recruit/recall must include a `[from]` block with the leader's
  keep position; the sim records this at recruit time so the
  exporter doesn't have to reconstruct game state.
- We assume coords in `command_history` are 0-indexed (the sim's
  internal convention -- see replay_dataset.parse_map_data); the
  exporter adds 1 when emitting WML.

CLI usage:
    python tools/sim_to_replay.py SOURCE.bz2 OUT.bz2
    -- self-play one game from SOURCE's initial state (DummyPolicy)
       and write the export to OUT.

Library usage:
    from wesnoth_sim import WesnothSim
    from sim_to_replay import export_replay
    sim = WesnothSim.from_replay("foo.json.gz")
    sim.run_game(p1, p2)
    export_replay(sim, source_bz2="replays_raw/.../foo.bz2",
                  out_path="my_sim.bz2")
"""

from __future__ import annotations

import bz2
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Make project root importable when run as a script.
_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent.parent))
sys.path.insert(0, str(_THIS.parent))

from wesnoth_ai.paths import (REPO_ROOT, SCENARIO_TEMPLATES_DIR, TEMPLATES_DIR,
                              UNIT_STATS_PATH, WESNOTH_SRC_DIR)
from tools.wesnoth_sim import PvPDefaults, RecordedCommand, WesnothSim
from wesnoth_ai.rules.wml_state import (read_unit, read_villages, resolve_map_file,
                                        village_economy, wml_int)


log = logging.getLogger("sim_to_replay")


def _wml_bool(v: bool) -> str:
    """Engine WML-writer bool serialization (yes/no). The checkup
    comparison round-trips through this exact form in real saves."""
    return "yes" if v else "no"


def _wml_quote(s: str) -> str:
    """Quote `s` for inclusion in a WML attribute value
    (`key="..."`).

    WML's parser treats backslashes as line-continuations and
    interprets `""` inside a quoted string as an embedded `"`. Other
    characters are literal. So:
      - `\\` must be doubled to `\\\\` (becomes a literal backslash).
      - `"` must be doubled to `""` (escapes the quote).
      - everything else passes through.

    Default-era unit names contain no special chars (verified by
    grepping `data/core/units/**/*.cfg` for `id=...` -- all match
    `[A-Za-z _:'-]+`), so this is dormant insurance for custom
    eras / scenarios. Without it, a unit type named e.g.
    `Custom"Unit` would produce malformed WML that Wesnoth can't
    parse; with it, the same name round-trips cleanly.
    """
    return s.replace("\\", "\\\\").replace('"', '""')


# ---------------------------------------------------------------------
# WML command emission
# ---------------------------------------------------------------------

def _leader_hex(rc: RecordedCommand) -> Tuple[int, int]:
    """The hex a recruit's or a recall's `[from]` names: the leader's,
    as the simulator recorded it before the command (`leader_pos`).
    It is never guessed: Wesnoth reports "Recruiting leader not found"
    for a `[from]` no unit stands on (docs/wesnoth_rules.md, "A
    recruit's [from] names the leader's hex")."""
    pos = rc.extras.get("leader_pos")
    if pos is None:
        raise ValueError(f"side {rc.side}'s {rc.kind} of {rc.cmd[1]!r} is recorded "
                         f"without its leader's hex (leader_pos)")
    return int(pos[0]), int(pos[1])


def _wml_for_command(rc: RecordedCommand,
                     next_side: Optional[int] = None) -> str:
    """Render one RecordedCommand as a `[command]...[/command]` WML
    block. Coordinates are converted from the sim's 0-indexed
    convention to Wesnoth's 1-indexed WML by adding 1.

    `next_side` is required for end_turn (the side whose init_side
    comes next); it's derived from the history by `_build_replay_wml`.
    """
    if rc.kind == "init_side":
        # Empty `[checkup]` ack: real Wesnoth saves emit a
        # `[result] next_unit_id=N random_calls=0` here, but an
        # empty block is sufficient for non-strict-sync replays
        # (oos_debug=no) -- Wesnoth recomputes next_unit_id during
        # playback. See `wesnoth_src/src/replay.cpp:871` for the
        # "expecting a user choice" error path: scenarios with
        # rich [scenario] events (Aethermaw morph triggers,
        # CoB / TSG halo placements) fire user_choice during
        # playback and require the ack here even when the empty
        # form is fine. Hamlets / Clearing Gushes don't trip
        # this on a minimal save WITHOUT the [checkup] because
        # their [scenario] doesn't enter the synced path until
        # the first player action.
        side_n = rc.cmd[1]
        return (
            "\t[command]\n"
            "\t\t[init_side]\n"
            f"\t\t\tside_number={side_n}\n"
            "\t\t[/init_side]\n"
            "\t\t[checkup]\n"
            "\t\t[/checkup]\n"
            "\t[/command]\n"
        )

    if rc.kind in ("auto_shroud", "update_shroud"):
        # The side's "delay shroud updates" switch, or its "update shroud
        # now" (replay_helper::get_auto_shroud / get_update_shroud).
        body = f"\t\t\tactive={'yes' if rc.cmd[1] else 'no'}\n" if rc.kind == "auto_shroud" else ""
        return (
            "\t[command]\n"
            f"\t\tfrom_side={rc.side}\n"
            f"\t\t[{rc.kind}]\n"
            f"{body}"
            f"\t\t[/{rc.kind}]\n"
            "\t\t[checkup]\n"
            "\t\t[/checkup]\n"
            "\t[/command]\n"
        )

    if rc.kind == "end_turn":
        # CRITICAL: emit `next_player_number = side + 1`, NOT a
        # modulo'd value. Wesnoth's `skip_empty_sides` decides
        # "is this a new turn?" by checking whether the requested
        # side index changes after modulo wrap-around. If we
        # already wrap (e.g., emit "1" after side 2 in 2p), Wesnoth
        # sees `1 == 1` post-modulo and concludes it's the SAME
        # turn -- so `next_turn()` never fires, `turn_` stays at 1
        # forever, and per-side MP never resets on init_side
        # (the `if (turn() > 1)` check in do_init_side fails).
        # That makes turn 2's first leader move corrupt because
        # the unit still has its leftover MP from turn 1.
        # Real replays emit "3" after side 2's end_turn in 2p; we
        # mirror that pattern here. Caller can override via
        # `next_side` if it has explicit history info, but the
        # default (side+1) is what Wesnoth expects.
        nxt = next_side if next_side is not None else rc.side + 1
        # Note: end_turn uses `[checkup1]` (NOT `[checkup]`) per
        # Wesnoth's convention -- the suffix differentiates the
        # end-of-turn checkup result from in-turn action checkups.
        return (
            "\t[command]\n"
            "\t\t[end_turn]\n"
            f"\t\t\tnext_player_number={nxt}\n"
            "\t\t[/end_turn]\n"
            "\t\t[checkup1]\n"
            "\t\t[/checkup1]\n"
            "\t[/command]\n"
        )

    if rc.kind == "move":
        # cmd = ["move", [sx, .., tx], [sy, .., ty], from_side] --
        # the FULL PLANNED path (Wesnoth records the planned path;
        # playback re-truncates on hidden blockers identically to
        # the core's move). skip_sighted="all" disables the
        # sighted-move interrupt on playback
        # (synced_commands.cpp:305-314): the export does not ask
        # Wesnoth to re-check sightings. A move the simulator stopped
        # on a sighting (core_move.rs, `sighting_stops`) is written
        # with its route up to the hex the unit stopped on, which
        # playback then walks to its end.
        xs, ys = rc.cmd[1], rc.cmd[2]
        stop = rc.extras.get("sighted_stop")
        if stop is not None:
            xs, ys = xs[:int(stop) + 1], ys[:int(stop) + 1]
        # Convert to 1-indexed.
        xs1 = ",".join(str(v + 1) for v in xs)
        ys1 = ",".join(str(v + 1) for v in ys)
        return (
            "\t[command]\n"
            f"\t\tfrom_side={rc.side}\n"
            "\t\t[move]\n"
            f"\t\t\tskip_sighted=\"all\"\n"
            f"\t\t\tx=\"{xs1}\"\n"
            f"\t\t\ty=\"{ys1}\"\n"
            "\t\t[/move]\n"
            "\t\t[checkup]\n"
            "\t\t[/checkup]\n"
            "\t[/command]\n"
        )

    if rc.kind == "attack":
        # cmd = ["attack", ax, ay, dx, dy, a_weapon, d_weapon, seed_hex]
        ax, ay, dx, dy = rc.cmd[1], rc.cmd[2], rc.cmd[3], rc.cmd[4]
        weapon = rc.cmd[5]
        d_weapon = rc.cmd[6] if len(rc.cmd) > 6 else -1
        # VERIFIABLE checkup: emit the per-strike [result] children
        # the engine itself would have recorded (two per strike:
        # {chance,hits,damage} then {dies} -- attack.cpp 1.18.4).
        # Wesnoth's synced_checkup COMPARES stored [result]s against
        # its own calculations at playback and raises the SYNC error
        # on mismatch; an EMPTY [checkup] would instead silently
        # append (recorder mode) and verify nothing
        # (synced_checkup.cpp::local_checkup). Bools as yes/no and
        # bare decimal ints, matching the engine's own WML writer.
        checkup = ""
        for entry in (rc.extras.get("checkup_strikes") or []):
            attrs = "".join(
                f"\t\t\t\t{k}={_wml_bool(v) if isinstance(v, bool) else v}\n"
                for k, v in sorted(entry.items()))
            checkup += f"\t\t\t[result]\n{attrs}\t\t\t[/result]\n"
        return (
            "\t[command]\n"
            f"\t\tfrom_side={rc.side}\n"
            "\t\t[attack]\n"
            f"\t\t\tweapon={weapon}\n"
            f"\t\t\tdefender_weapon={d_weapon}\n"
            "\t\t\t[source]\n"
            f"\t\t\t\tx={ax + 1}\n"
            f"\t\t\t\ty={ay + 1}\n"
            "\t\t\t[/source]\n"
            "\t\t\t[destination]\n"
            f"\t\t\t\tx={dx + 1}\n"
            f"\t\t\t\ty={dy + 1}\n"
            "\t\t\t[/destination]\n"
            "\t\t[/attack]\n"
            "\t\t[checkup]\n"
            f"{checkup}"
            "\t\t[/checkup]\n"
            "\t[/command]\n"
        )

    if rc.kind == "recruit":
        # cmd = ["recruit", unit_type, tx, ty, trait_seed]
        # Wesnoth's replay processor enters a "synced context" when a
        # player action requires a user_choice (here: the trait roll
        # for the new unit). It expects a `[checkup]` block as the
        # ack -- even empty, in non-strict-sync replays. Without it,
        # the next [random_seed] dependent command fires the
        # "found [recruit] command in replay expecting a user
        # choice" error path (wesnoth_src/src/replay.cpp:871) on
        # scenarios that have a fully expanded [scenario] tree
        # (Aethermaw, CoB, TSG). Hamlets / Clearing Gushes saves
        # happened to work without it because their [scenario]
        # didn't ALSO trigger synced state during prestart.
        unit_type = _wml_quote(str(rc.cmd[1]))
        tx, ty = rc.cmd[2], rc.cmd[3]
        lx, ly = _leader_hex(rc)
        return (
            "\t[command]\n"
            f"\t\tfrom_side={rc.side}\n"
            "\t\t[recruit]\n"
            f"\t\t\ttype=\"{unit_type}\"\n"
            f"\t\t\tx={tx + 1}\n"
            f"\t\t\ty={ty + 1}\n"
            "\t\t\t[from]\n"
            f"\t\t\t\tx={lx + 1}\n"
            f"\t\t\t\ty={ly + 1}\n"
            "\t\t\t[/from]\n"
            "\t\t[/recruit]\n"
            "\t\t[checkup]\n"
            "\t\t[/checkup]\n"
            "\t[/command]\n"
        )

    if rc.kind == "recall":
        # cmd = ["recall", unit_id, tx, ty]
        unit_id = _wml_quote(str(rc.cmd[1]))
        tx, ty = rc.cmd[2], rc.cmd[3]
        lx, ly = _leader_hex(rc)
        return (
            "\t[command]\n"
            f"\t\tfrom_side={rc.side}\n"
            "\t\t[recall]\n"
            f"\t\t\tvalue=\"{unit_id}\"\n"
            f"\t\t\tx={tx + 1}\n"
            f"\t\t\ty={ty + 1}\n"
            "\t\t\t[from]\n"
            f"\t\t\t\tx={lx + 1}\n"
            f"\t\t\t\ty={ly + 1}\n"
            "\t\t\t[/from]\n"
            "\t\t[/recall]\n"
            "\t\t[checkup]\n"
            "\t\t[/checkup]\n"
            "\t[/command]\n"
        )

    if rc.kind == "advance":
        # ["advance", choice]: the choice a side made for its unit that
        # waited to advance. It has no command of its own in a replay: the
        # caller writes its [choose] follow-ups, as it does an attack's.
        return ""

    log.warning(f"sim_to_replay: skipping unknown command kind: {rc.kind!r}")
    return ""


def _seed_from_recorded(rc: RecordedCommand) -> str:
    """Pull the seed the sim already used for this command. We assume
    the sim populated it via wesnoth_sim.request_seed(N) -- making
    the replay's [random_seed] match what the sim used internally,
    so trait/damage rolls agree bit-exact between sim and Wesnoth."""
    if rc.kind == "recruit":
        # cmd = ["recruit", unit_type, tx, ty, seed]
        return rc.cmd[4] if len(rc.cmd) > 4 and rc.cmd[4] else "00000000"
    if rc.kind == "attack":
        # cmd = ["attack", ax, ay, dx, dy, a_w, d_w, seed]
        return rc.cmd[7] if len(rc.cmd) > 7 and rc.cmd[7] else "00000000"
    return "00000000"


# ---------------------------------------------------------------------
# RNG-consumption gating
# ---------------------------------------------------------------------
# Wesnoth's synced_rng is LAZY: the seed from `[random_seed]` is only
# fetched on the FIRST `get_next_random()` call inside a synced
# command (see wesnoth_src/src/random_synced.cpp:31-49). If a recruit
# never calls RNG -- e.g. Skeleton (musthave=['undead'], num_traits=1,
# pool_size=0, single-gender) -- the seed is never fetched. Our
# `[random_seed]` follow-up is then orphaned: the outer replay loop
# sees a `dependent="yes"` command while is_unsynced=true and fires
# "found dependent command in replay while is_synced=false".
#
# So we have to predict whether each synced command consumes RNG and
# only emit `[random_seed]` for those that do. Real Wesnoth replays
# do this implicitly because the seed-write only happens when the
# server actually generated a seed.

_RNG_INFO_CACHE: Dict[str, dict] = {}


def _unit_trait_info(unit_type: str) -> dict:
    """Return the trait/gender info we need to predict synced RNG
    consumption for a recruit. Returns {} on lookup failure."""
    if unit_type in _RNG_INFO_CACHE:
        return _RNG_INFO_CACHE[unit_type]
    try:
        import json
        with UNIT_STATS_PATH.open(encoding="utf-8") as f:
            data = json.load(f)
        u = data.get("units", {}).get(unit_type, {})
        t = u.get("traits", {}) or {}
        info = {
            "n_genders":  int(u.get("n_genders", 1)),
            "num_traits": int(t.get("num_traits", 2)),
            "musthave":   list(t.get("musthave", [])),
            "pool":       list(t.get("pool", [])),
            "race":       str(u.get("race", "") or ""),
        }
        _RNG_INFO_CACHE[unit_type] = info
        return info
    except Exception:
        _RNG_INFO_CACHE[unit_type] = {}
        return {}


# Races whose 1.18.4 [race] block pulls in a names macro (male AND
# female in every case -- verified: every {*_NAMES} macro in
# data/core/macros/names.cfg defines both genders). Recruits of
# these races run the markov/CFG name generator, which draws from
# the SYNCED RNG (markov_generator.cpp:59-69 pre-draws max_len
# next_random() calls precisely to keep the synced state
# deterministic). Nameless races (undead, mechanical, bats, monster,
# falcon, horse, raven) get the base name_generator that returns ""
# with ZERO draws -- which is why the 2026-07-06 Skeleton
# calibration correctly found no seed for undead recruits, and why
# a Wose (num_traits=0 but a NAMED race) still needs one (found by
# the validation pipeline's first batch, 2026-07-15: Ruined Passage
# midgame OOS "found [recruit] command expecting a user choice"
# exactly at a Wose recruit).
# Derived from the 1.18.4 tag (data/core/units.cfg +
# data/core/macros/names.cfg) -- do NOT re-derive from the local
# wesnoth_src (1.18.7).
_NAMED_RACES = frozenset({
    "drake", "dwarf", "elf", "goblin", "gryphon", "human",
    "dunefolk", "lizard", "merman", "naga", "ogre", "orc",
    "troll", "wolf", "wose",
})


def _recruit_consumes_synced_rng(unit_type: str) -> bool:
    """True iff Wesnoth's recruit handler calls `get_random_int` for
    this unit type, which is the trigger for `synced_rng::initialize`
    fetching the [random_seed] payload.

    Wesnoth's order in `unit::init` (wesnoth_src/src/units/unit.cpp:714):
      1. generate_gender -- one synced RNG call iff genders.size() > 1
         (single-gender unit_types like Skeleton short-circuit and
         consume zero).
      2. facing_ -- uses default_instance() (NON-synced); doesn't
         touch our seed.
      3. generate_name (unit.cpp:689) -- the markov name generator
         draws synced RNG iff the unit's RACE has a name source
         (see _NAMED_RACES above); nameless races consume zero.
      4. advance_to -> generate_traits -- per missing trait beyond
         musthaves, one synced call to pick from the available pool.
         If musthaves already fill num_traits OR the pool is empty
         after filtering, the for-loop never enters.
    """
    info = _unit_trait_info(unit_type)
    if not info:
        # Unknown unit type -- be conservative and emit the seed.
        # Worst case Wesnoth ignores it; missing seed produces the
        # actual OOS we're trying to fix.
        return True
    if info["n_genders"] > 1:
        return True
    if info.get("race", "") in _NAMED_RACES:
        return True
    n_random = max(0, info["num_traits"] - len(info["musthave"]))
    if n_random <= 0:
        return False
    # If pool minus already-applied musthaves is empty, the loop
    # exits via the `if(candidate_traits.empty()) break` branch
    # without calling RNG.
    available = [t for t in info["pool"] if t not in info["musthave"]]
    return len(available) > 0


def _command_consumes_synced_rng(rc: RecordedCommand) -> bool:
    """Whether a recorded command's Wesnoth-side execution calls
    synced RNG (and thus should receive a [random_seed] follow-up).
    Recruit: depends on unit type (see _recruit_consumes_synced_rng).
    Attack: always (combat rolls every strike's hit/miss).
    Other kinds: never (caller doesn't reach here)."""
    if rc.kind == "recruit":
        unit_type = rc.cmd[1] if len(rc.cmd) > 1 else ""
        return _recruit_consumes_synced_rng(unit_type)
    if rc.kind == "attack":
        return True
    return False


def _wml_speak_comment(side: int, message: str) -> str:
    """Unsynced chat line documenting a divergence between the
    policy's attempted action and what the sim executed. Structure
    copied from corpus [speak] blocks (undo=no, id/message/time);
    unsynced chat is playback-safe and shows in the viewer's chat
    log at the point it occurs."""
    safe = message.replace('"', "'")
    return (
        "[command]\n"
        "undo=\"no\"\n"
        "[speak]\n"
        "id=\"sim\"\n"
        f"message=\"[s{side}] {safe}\"\n"
        "time=\"0\"\n"
        "[/speak]\n"
        "[/command]\n"
    )


def _wml_choose_command(side: int, value: int) -> str:
    """Emit a synthetic `[command] dependent="yes" [choose]` block --
    Wesnoth's record of an advancement choice. After every attack that
    levels up the attacker and/or defender, `attack_unit_and_advance`
    (wesnoth_src/src/actions/attack.cpp:1556-1573) calls
    `advance_unit_at` per advancing unit, which goes through
    `mp_sync::get_user_choice("choose", ...)`. The replay records the
    chosen advancement index here. Without these, replay playback
    errors with "expecting a user choice" the first time a unit levels
    up mid-battle.

    Order in the WML stream MUST be: attack [command], its
    [random_seed] follow-up, then attacker's [choose] (if attacker
    advanced), then defender's [choose] (if defender advanced).

    `from_side` is the ACTING side -- the side whose attack command
    this choose depends on -- for BOTH attacker and defender
    advancements. Corpus-verified 2026-07-19: 106/106 dependent
    [choose] commands across human replays carry the same from_side
    as their parent [attack], defender advancements included (the
    acting client answers the synced choice for both units). The
    previous revision stamped the advancing UNIT's owner side, which
    strict-sync playback rejects on defender advancements ("we got
    an answer from side X for [choose] which is not was we
    expected")."""
    return (
        "[command]\n"
        "dependent=\"yes\"\n"
        f"from_side=\"{side}\"\n"
        "[choose]\n"
        f"value=\"{value}\"\n"
        "[/choose]\n"
        "[/command]\n"
    )


def _wml_random_seed_command(seed: str, request_id: int) -> str:
    """Emit a synthetic `[command] ... [random_seed]` block. Wesnoth's
    replay engine demands one of these after every command that needs
    a random roll (recruit -> trait roll, attack -> damage rolls);
    without them you get 'expecting a user choice' on playback. The
    seed must be the SAME hex value the sim used internally so both
    sides agree on traits / damage.

    Indentation: emitted unindented to match the formatting Wesnoth
    itself produces for dependent commands. WML's parser is supposed
    to be whitespace-insensitive, but matching the real-replay style
    is one less variable when debugging OOS issues."""
    return (
        "[command]\n"
        "dependent=\"yes\"\n"
        "from_side=\"server\"\n"
        "[random_seed]\n"
        f"new_seed=\"{seed}\"\n"
        f"request_id=\"{request_id}\"\n"
        "[/random_seed]\n"
        "[/command]\n"
    )


# Commands that need a [random_seed] follow-up. Verified for recruit
# (trait roll) and attack (damage roll) by inspecting real Wesnoth
# replays. Recall does NOT need one -- recalled units' traits were
# already rolled at recruit time.
_NEEDS_RNG = frozenset({"recruit", "attack"})


def _build_replay_wml(history: List[RecordedCommand]) -> str:
    """Emit `[replay] ... [/replay]` content from a command history.
    After each random-rolling command we emit a synthetic
    `[random_seed]` follow-up so Wesnoth's replay engine has a 'user
    choice' to consume.

    end_turn's `next_player_number` is left unset here so the emitter
    falls back to `rc.side + 1` -- the convention Wesnoth's
    skip_empty_sides expects for detecting turn wrap-around. (Looking
    up the actual next init_side and using that value would emit "1"
    after side 2 in 2p, which Wesnoth treats as 'still on turn 1' --
    breaking turn 2's MP reset.)
    """
    parts: List[str] = []
    request_id = 0
    for rc in history:
        # Attempted-action annotation (2026-07-19 user request):
        # whenever the EXECUTED command differs from what the policy
        # attempted (sim-forced end_turns, truncated moves), emit an
        # unsynced chat line before it so the divergence is visible
        # in the replay viewer's chat log. Format mirrors corpus
        # [speak] blocks (undo="no", unsynced -- playback-safe).
        # end_turns WITHOUT a note are the policy's own choice.
        note = (rc.extras or {}).get("attempted")
        if note:
            parts.append(_wml_speak_comment(rc.side, note))
        parts.append(_wml_for_command(rc, next_side=None))
        # Only emit [random_seed] for commands Wesnoth's synced_rng
        # will actually consume. Skeleton-class recruits with no
        # random traits never call get_next_random; emitting a
        # dangling [random_seed] for them produces "found dependent
        # command in replay while is_synced=false" on the NEXT
        # outer-loop iteration.
        if rc.kind in _NEEDS_RNG and _command_consumes_synced_rng(rc):
            request_id += 1
            seed = _seed_from_recorded(rc)
            parts.append(_wml_random_seed_command(seed, request_id))
        # Advancement [choose] follow-ups: emitted AFTER the attack's
        # [random_seed] so the order matches Wesnoth's
        # `attack_unit_and_advance` path (attack -> RNG follow-up ->
        # advancer per side, attacker first then defender). The recorded
        # index can be non-zero: self-play enables uniform advancement
        # (WesnothSim.enable_uniform_advancement), so the core's
        # advancement draws targets[idx] and records that idx; we emit it verbatim
        # below (do NOT hardcode value=0 -- that would advance the wrong
        # type on Wesnoth playback and desync strict-sync export).
        if rc.kind in ("attack", "advance"):
            # An attack whose attacker waited for its side's choice wrote no
            # [choose] of its own: the "advance" command after it holds the
            # attacker's, then the defender's, in the engine's order.
            # from_side = the ATTACK's side, not the advancing
            # unit's owner (see _wml_choose_command; the recorded
            # (side, idx) tuple's side is kept for ordering/debug).
            for _adv_side, idx in rc.extras.get("advance_choices", []):
                parts.append(_wml_choose_command(rc.side, idx))
    return "[replay]\n" + "".join(parts) + "[/replay]\n"


# ---------------------------------------------------------------------
# Source-file splicing
# ---------------------------------------------------------------------

def _find_final_replay_block(text: str) -> Optional[tuple]:
    """Locate the offsets of the final `[replay]...[/replay]` block in
    a decompressed replay file. Returns (start, end) where start is
    the offset of the `[replay]` line and end is just past `[/replay]`.

    The file may have an empty initial `[replay]` block (with just
    `[upload_log]`) before `[scenario]`; we always want the LAST one
    in the file, after `[/scenario]`.

    Robustness: WML tags like `[replay]` / `[/replay]` always appear
    at the start of a line in real replay files, but the previous
    plain `text.rfind("[replay]")` would also match a literal
    `[replay]` substring inside a quoted attribute value (e.g. a
    `[message] description="..."` body that happened to mention the
    string). Anchor to start-of-line via regex so quoted-string
    occurrences don't mislead the splice.
    """
    import re
    open_re  = re.compile(r"^\[replay\]\s*$",  re.MULTILINE)
    close_re = re.compile(r"^\[/replay\]\s*$", re.MULTILINE)
    open_matches = list(open_re.finditer(text))
    if not open_matches:
        return None
    last_open_match = open_matches[-1]
    close_match = close_re.search(text, last_open_match.end())
    if close_match is None:
        return None
    return (last_open_match.start(), close_match.end())


def _rewrite_sides_for_sim(text: str, sim: "WesnothSim") -> str:
    """Rewrite each `[side]...[/side]` so the SOURCE bz2's faction /
    leader / recruit list match the SIM's actual setup.

    Why this matters (the bug the BACKLOG flagged 2026-04-30):
    `sim_to_replay` splices our `[replay]` block into a source `.bz2`
    template. After the 2026-04-30 scenario-pool pivot, sim factions
    are randomized at game start — they no longer match whatever
    factions the source replay happened to have. Without this
    rewrite, Wesnoth's playback instantiates the SOURCE's leaders
    (e.g. Red Mage / Deathblade for Arcanclave) and every recruit
    in our `[replay]` then mismatches (Drake Burner from a side
    Wesnoth thinks recruits human-Loyalist units, etc.).

    Per-side rewrites:
      - top-level `type="<leader unit type>"` (the type attr on
        `[side]` itself, distinct from the `[unit]`-level type)
      - `faction="<faction name>"` and `faction_name="<same>"`
      - `recruit="<comma-joined list>"`
      - the leader `[unit]` sub-block (we identify it via
        `canrecruit=yes` and replace its contents with a minimal
        block that lets Wesnoth re-roll the leader from scratch at
        the keep position). Other `[unit]` blocks inside the side
        (scenario-pre-placed scenery / petrified units / etc.) are
        preserved.

    Keep position: stolen from the original leader `[unit]`'s `x=`
    / `y=` so we don't move the leader. The 2p_*.cfg [side] keep
    positions are fixed per scenario, so this is invariant.
    """
    # Build per-side info from the sim. Leader position comes from
    # the live game state -- if the sim has already started, the
    # leader may have moved, but for replay export we want the
    # INITIAL keep position. Fall back to the live position; for
    # demo exports the sim is run from a fresh state anyway.
    side_leader: dict = {}
    for u in sim.gs.map.units:
        if u.is_leader:
            side_leader[u.side] = (u.name, u.position.x, u.position.y)
    side_meta: dict = {}
    for i, s in enumerate(sim.gs.sides, start=1):
        # SideInfo is a flat dataclass; the list position is the
        # side number (1-indexed in WML, 1-indexed here for parity).
        side_num = getattr(s, "side_num", i)
        side_meta[side_num] = {
            "faction": s.faction or "",
            "recruit": ",".join(s.recruits or []),
        }

    if not side_leader:
        # Nothing to rewrite (sim has no leaders -- pathological).
        return text

    def rewrite_one_side(m: "re.Match") -> str:
        block = m.group(0)
        # Wesnoth replays inconsistently quote attrs -- the
        # `side="1"` form (with quotes) appears in saves that went
        # through Wesnoth's save/load cycle, while `side=1` (unquoted)
        # appears in hand-built configs and some scenarios. Accept
        # both forms; otherwise the rewrite would silently no-op on
        # quoted sources.
        side_m = re.search(
            r'^\s*side=\"?(\d+)\"?\s*$', block, re.MULTILINE)
        if side_m is None:
            return block
        side_num = int(side_m.group(1))
        leader = side_leader.get(side_num)
        if leader is None:
            return block
        leader_type, _, _ = leader
        meta = side_meta.get(side_num, {"faction": "", "recruit": ""})

        # Top-level [side] attrs. `type=` is on the [side] tag itself
        # (Wesnoth uses it to populate the leader when no [unit] is
        # provided); always overwrite.
        block = re.sub(
            r'^(\s*)type=\"?[^\"\n]*\"?',
            rf'\1type="{leader_type}"',
            block, count=1, flags=re.MULTILINE,
        )
        if meta["faction"]:
            block = re.sub(
                r'^(\s*)faction=\"?[^\"\n]*\"?',
                rf'\1faction="{meta["faction"]}"',
                block, count=1, flags=re.MULTILINE,
            )
            block = re.sub(
                r'^(\s*)faction_name=\"?[^\"\n]*\"?',
                rf'\1faction_name="{meta["faction"]}"',
                block, count=1, flags=re.MULTILINE,
            )
        if meta["recruit"]:
            block = re.sub(
                r'^(\s*)recruit=\"?[^\"\n]*\"?',
                rf'\1recruit="{meta["recruit"]}"',
                block, count=1, flags=re.MULTILINE,
            )

        # Locate the leader [unit] block (identified by canrecruit=yes
        # somewhere in its body). Replace its body with a minimal
        # leader stub at the source's keep position; scenario-placed
        # NON-leader units stay untouched.
        unit_re = re.compile(r'\[unit\][\s\S]*?\[/unit\]')
        def maybe_rewrite_unit(um: "re.Match") -> str:
            ubody = um.group(0)
            if 'canrecruit=yes' not in ubody and 'canrecruit="yes"' not in ubody:
                return ubody  # not the leader
            # Pull x/y from the original block -- it's the keep
            # position, scenario-invariant per side.
            x_m = re.search(r'^\s*x=\"?(\d+)\"?', ubody, re.MULTILINE)
            y_m = re.search(r'^\s*y=\"?(\d+)\"?', ubody, re.MULTILINE)
            if not x_m or not y_m:
                return ubody  # unparseable; leave it
            kx, ky = x_m.group(1), y_m.group(1)
            # Build a minimal leader [unit] block. Wesnoth will roll
            # traits + HP + attacks from the unit_type definition at
            # game start. `random_traits=yes` lets the trait gen run
            # via the synced RNG (matching the seeds in our [replay]
            # block).
            return (
                "[unit]\n"
                f'    type="{leader_type}"\n'
                f"    side={side_num}\n"
                f"    x={kx}\n"
                f"    y={ky}\n"
                "    canrecruit=yes\n"
                "    random_traits=yes\n"
                "[/unit]"
            )
        block = unit_re.sub(maybe_rewrite_unit, block)
        return block

    return re.sub(r'\[side\][\s\S]*?\[/side\]', rewrite_one_side, text)


def _rewrite_pvp_settings(text: str, defaults: PvPDefaults) -> str:
    """Rewrite the source bz2's [scenario] / [side] / [multiplayer]
    blocks so Wesnoth's playback uses the same PvP settings the sim
    used for its decisions. If we don't do this, the sim's view of
    income / starting gold / experience differs from Wesnoth's view,
    and the policy's recruit decisions (gated on gold) emit moves
    that Wesnoth's playback then rejects (insufficient gold) -- OOS.

    Updates in place via regex (whitespace-insensitive WML doesn't
    care about exact formatting):
      - top-level `mp_use_map_settings="yes"` (force "use map
        settings" semantics so [scenario]'s embedded values dominate
        any host-customized mp_* values).
      - top-level `mp_village_gold`, `mp_village_support`.
      - [scenario] `experience_modifier`.
      - each [side] gold / income (income is a side-level offset
        added to game_config::base_income=2; we set income=0 so the
        effective base income equals the default 2).
      - each [side] village_gold, village_support (per-side overrides
        that some replays set).
    """
    def repl_attr(name: str, value, content: str, flags=re.MULTILINE) -> str:
        # Replace `name=...` line with `name="value"`. If absent, leave
        # alone (Wesnoth will use its own default which matches our
        # defaults for the standard ladder cases).
        return re.sub(
            rf'^(\s*){re.escape(name)}=\"?[^\"\n]*\"?',
            rf'\1{name}="{value}"',
            content,
            flags=flags,
        )

    text = repl_attr("mp_use_map_settings", "yes", text)
    text = repl_attr("mp_village_gold",     defaults.village_gold, text)
    text = repl_attr("mp_village_support",  defaults.village_support, text)
    text = repl_attr("experience_modifier", defaults.experience_modifier, text)

    # Per-side rewrite: walk each [side]...[/side] block and rewrite
    # its gold / income / village_gold / village_support attrs.
    def rewrite_side(m: "re.Match") -> str:
        block = m.group(0)
        block = repl_attr("gold",            defaults.starting_gold, block)
        block = repl_attr("income",          0, block)  # offset; effective = 2
        block = repl_attr("village_gold",    defaults.village_gold, block)
        block = repl_attr("village_support", defaults.village_support, block)
        return block
    text = re.sub(
        r'\[side\][\s\S]*?\[/side\]',
        rewrite_side,
        text,
    )
    return text


# ---------------------------------------------------------------------
# From-scratch save composition
# ---------------------------------------------------------------------
#
# Goal: emit a Wesnoth-loadable .bz2 from `sim` + scenario_id ALONE,
# without splicing onto any `replays_raw/*.bz2`. The output is byte-for-
# byte compatible with what Wesnoth's "Multiplayer -> Create Game" path
# produces: top-level scalars + empty initial [replay] + [scenario]
# (with full map_data + sides + ToD + music) + [carryover_sides_start]
# + [multiplayer] + [statistics] + [era] (default-era expansion) +
# [replay] (our commands).
#
# Strategy: most of the boilerplate (era expansion, ToD schedule, music
# playlist, prestart trait macros, top-level scalars) is identical
# across all 2p default-era scenarios. We carry it as a one-shot
# template under `tools/templates/`, extracted once from a known-good
# strict-sync Wesnoth save. Per-scenario emission swaps in:
#   - scenario_id + description + display name (from the .cfg)
#   - map_data (inlined from the referenced .map file)
#   - [side] blocks rendered from sim state
#   - [replay] block from sim.command_history
#
# This removes the dependency on `replays_raw/`: as long as the
# wesnoth_src checkout has the scenario .cfg + .map, we can export.

_SCAFFOLD_PATH = TEMPLATES_DIR / "wesnoth_save_scaffold.wml"
_SCENARIO_DIR = WESNOTH_SRC_DIR / "data" / "multiplayer" / "scenarios"
_MAPS_DIR = WESNOTH_SRC_DIR / "data" / "multiplayer" / "maps"


def _strip_comment_lines(text: str) -> str:
    """Drop our own annotation comments (lines starting with `# `).
    Keep `#textdomain` directives -- those are real WML. Wesnoth's
    parser accepts `#` comments outside macro-definition blocks, but
    we strip them for cleanliness since they can leak between blocks
    when we splice templates together."""
    out_lines = []
    for line in text.splitlines(keepends=True):
        if line.startswith("# "):
            continue
        out_lines.append(line)
    return "".join(out_lines)


def _read_template(path: Path) -> str:
    """Read a `tools/templates/*.wml` file, dropping `^# ...` comment
    lines. See `_strip_comment_lines`."""
    return _strip_comment_lines(path.read_text(encoding="utf-8"))


_CFG_BY_SCENARIO_ID_CACHE: Dict[str, Path] = {}


def _scenario_cfg_path(scenario_id: str) -> Optional[Path]:
    """Find the scenario .cfg whose WML id is `scenario_id`.
    Delegates to scenario_cfg.find_scenario_cfg_path (one shared
    search across mainline, vendored add-ons, and the project's own
    add-on drills) and memoizes -- the scrapers below hit this once
    per export. Previously this only resolved `multiplayer_*` ids,
    so mini/drill exports silently fell back to PvP-default gold
    instead of the cfg's `gold=` (sim/playback gold mismatch)."""
    if scenario_id not in _CFG_BY_SCENARIO_ID_CACHE:
        from wesnoth_ai.rules.scenario_cfg import find_scenario_cfg_path
        _CFG_BY_SCENARIO_ID_CACHE[scenario_id] = (
            find_scenario_cfg_path(scenario_id))
    return _CFG_BY_SCENARIO_ID_CACHE.get(scenario_id)


def _scrape_scenario_metadata(cfg_path: Path) -> Dict[str, str]:
    """Read a `2p_*.cfg` and pull out the fields we need to emit:
    description, name, id, map_file. Wesnoth's WML attributes can use
    either `attr=value` or `attr="value"`; we accept both and strip
    quotes. Multi-line description strings (joined via `+` and
    enclosed in `_"..."`) collapse to the first quoted run, which
    is sufficient for our save's `description=` attr.
    """
    text = cfg_path.read_text(encoding="utf-8", errors="replace")
    out: Dict[str, str] = {}
    for key in ("id", "name", "description", "map_file"):
        # Wesnoth WML formats the relevant attrs in three shapes:
        #   key=value             (unquoted, e.g. id=multiplayer_Foo)
        #   key="value"           (quoted)
        #   key= _ "value"        (translatable; space + `_` before quote)
        # The third is most common for `name=` and `description=`.
        # Build a regex tolerant of all three.
        m = re.search(
            rf'^\s*{key}\s*=\s*_?\s*"([^"]*)"\s*$',
            text, re.MULTILINE,
        )
        if m is None:
            # Unquoted form.
            m = re.search(
                rf'^\s*{key}\s*=\s*([^"\n]+?)\s*$',
                text, re.MULTILINE,
            )
        if m:
            out[key] = m.group(1).strip()
    return out


def _load_map_data(map_file_attr: str) -> str:
    """Resolve a `map_file=multiplayer/maps/2p_<Name>.map` reference
    to the actual map contents (inlined into [scenario]'s map_data=).

    Wesnoth's `map_file=` is repo-relative to `wesnoth_src/data/`,
    so we resolve under there."""
    abs_path = resolve_map_file(REPO_ROOT, map_file=map_file_attr)
    if abs_path is None or not abs_path.exists():
        raise FileNotFoundError(
            f"map file not found at {abs_path} "
            f"(map_file attr was {map_file_attr!r})"
        )
    return abs_path.read_text(encoding="utf-8")


def _render_side_block(
    side_num:    int,
    leader_type: str,
    keep_x:      int,
    keep_y:      int,
    faction:     str,
    recruit:     List[str],
    gold:        int,
    village_gold: int,
    village_support: int,
    color:       str,
    team_name:   str,
    user_team_name: str,
    pre_placed_villages: List[Tuple[int, int]] = (),
    pre_placed_units: List[Tuple[str, int, int]] = (),
    income_offset: int = 0,
    chose_random: bool = False,
) -> str:
    """Render one `[side]...[/side]` block. Mirrors what Wesnoth emits
    for a fresh-game save: a top-level type= for the leader (Wesnoth
    instantiates from the unit-type at game start) plus the side-
    level economy/faction/recruit attrs. A `random_traits=yes` flag
    on the leader unit ensures Wesnoth rolls traits via the synced
    RNG at scenario start, matching the seeds in our [replay]."""
    parts = ["[side]"]
    parts += [
        '\tallow_changes="yes"',
        '\tallow_player="yes"',
        '\tcanrecruit="yes"',
        f'\tchose_random="{"yes" if chose_random else "no"}"',
        f'\tcolor="{color}"',
        '\tcontroller="human"',
        f'\tcurrent_player="Sim Player {side_num}"',
        f'\tfaction="{faction}"',
        f'\tfaction_name="{faction}"',
        '\tfog="no"',  # PvP default ladder has fog off
        f'\tgold="{gold}"',
        # [side] income is an OFFSET over game_config::base_income=2
        # (team.hpp:179). Default-era games emit 0; corpus games with
        # base income 3/4 need 1/2 here or playback under-accrues
        # gold every turn and recruits bounce ("unit too expensive",
        # validation catch 2026-07-15).
        f'\tincome="{income_offset}"',
        f'\tis_host="{"yes" if side_num == 1 else "no"}"',
        '\tis_local="yes"',
        f'\tname="Sim Player {side_num}"',
        f'\tplayer_id="sim_player_{side_num}"',
        f'\trecruit="{",".join(recruit)}"',
        '\tshroud="no"',
        f'\tside="{side_num}"',
        f'\tteam_name="{team_name}"',
        f'\ttype="{leader_type}"',
        f'\tuser_team_name="{user_team_name}"',
        f'\tvillage_gold="{village_gold}"',
        f'\tvillage_support="{village_support}"',
    ]
    # Pre-placed villages (some scenarios reserve hexes for sides).
    for vx, vy in pre_placed_villages:
        parts.append("\t[village]")
        parts.append(f"\t\tx={vx}")
        parts.append(f"\t\ty={vy}")
        parts.append("\t[/village]")
    # Pre-placed army units (capability drills). random_traits=no
    # mirrors the drill .cfg: the sim models placed units trait-less,
    # so playback must instantiate them trait-less too.
    for utype, ux, uy in pre_placed_units:
        parts.append("\t[unit]")
        parts.append(f'\t\ttype="{utype}"')
        parts.append(f"\t\tside={side_num}")
        parts.append(f"\t\tx={ux}")
        parts.append(f"\t\ty={uy}")
        parts.append("\t\trandom_traits=no")
        parts.append("\t[/unit]")
    # No explicit [unit] block FOR THE LEADER: Wesnoth instantiates it from
    # the [side]'s `type=` attr at scenario start, placing it on the
    # map's `<N> K*` keep marker. Trait roll uses the synced RNG so
    # it'll match our [replay] commands as long as `random_traits=yes`
    # is the era default (which it is for default era). Matches the
    # shape Wesnoth itself writes in its initial save files (verified
    # against tests/fixtures/strict_sync_hamlets_t9.bz2).
    parts.append("[/side]")
    _ = (keep_x, keep_y)  # unused now -- kept in API for future use
    return "\n".join(parts) + "\n"


def _color_for_side(side_num: int) -> Tuple[str, str, str]:
    """Wesnoth's default side-color / team-name conventions.
    (color, team_name, user_team_name). Side 1 = red/north,
    side 2 = blue/south. Mirrors the in-tree 2p_*.cfg defaults
    (Hamlets uses north/south; others vary, but these names are
    cosmetic for replay playback)."""
    if side_num == 1:
        return ("red", "north", "wesnoth-multiplayerteamname^North")
    return ("blue", "south", "wesnoth-multiplayerteamname^South")


def _scrape_map_keep_positions(map_data: str) -> Dict[int, Tuple[int, int]]:
    """Find per-side starting keep positions in a map's terrain grid.
    Each tile may be prefixed with `<N> ` (e.g. `1 Kh`, `2 Kud`) to
    mark side N's starting keep. WML coords are 1-indexed.

    Returns side_num -> (x, y). Map's first row is y=1, first col is
    x=1. Tiles are comma-separated; rows are newline-separated.
    Missing side -> not in the map -> caller errors loudly.
    """
    out: Dict[int, Tuple[int, int]] = {}
    from tools.replay_dataset import split_map_grid
    rows, border = split_map_grid(map_data)
    for y_b, row in enumerate(rows):
        tiles = [t.strip() for t in row.split(",")]
        for x_b, tile in enumerate(tiles):
            # Match "<N> <code>" prefix where <N> is the side number.
            m = re.match(r'^(\d+)\s+(.+)$', tile)
            if m:
                side = int(m.group(1))
                if side not in out:
                    # WML (1,1) = first PLAYABLE hex = grid index
                    # (border, border); header lines already stripped
                    # by split_map_grid (add-on maps carry them).
                    out[side] = (x_b - border + 1, y_b - border + 1)
    return out


def _scrape_all_keep_tiles(map_data: str) -> set:
    """All keep tiles (terrain code starting with 'K'), marked with a
    side prefix or not, as WML 1-indexed (x, y). Recruits are legal
    from ANY keep the leader occupies -- multi-keep maps (Arcanclave
    Citadel etc.) have unmarked K* castles a leader can relocate to
    (validator false positive found 2026-07-21)."""
    keeps = set()
    from tools.replay_dataset import split_map_grid
    rows, border = split_map_grid(map_data)
    for y_b, row in enumerate(rows):
        for x_b, tile in enumerate(t.strip() for t in row.split(",")):
            code = re.sub(r'^\d+\s+', '', tile)   # drop side marker
            # Keep terrain codes start with 'K' (Kh, Kud, Kv...);
            # overlay forms like 'Gg^K...' don't exist for keeps in
            # 1.18 base terrains, so the prefix test suffices.
            if code.startswith("K"):
                keeps.add((x_b - border + 1, y_b - border + 1))
    return keeps


def _scenario_sides(cfg_path: Path):
    """The `[side]` nodes of a scenario .cfg, through the same parser
    and the same macro expansion the pool uses. Empty when the file
    will not parse, which keeps every caller's fallback intact."""
    from wesnoth_ai.rules.scenario_cfg import parse_scenario_cfg

    root = parse_scenario_cfg(cfg_path)
    if root is None:
        return []
    block = root.first("multiplayer") or root.first("scenario")
    return block.all("side") if block is not None else []


def _scrape_scenario_starting_gold(cfg_path: Path) -> Dict[int, int]:
    """Per-side `gold=` from a scenario .cfg. Some scenarios
    (Arcanclave, Weldyn Channel) override the default 100 starting
    gold, and the save's `[side] gold=` has to carry the scenario's
    value or Wesnoth shows the wrong gold when the replay viewer
    renders turn 1.

    Returns side_num -> gold; sides without an explicit `gold=` do not
    appear, and callers fall back to 100 (Wesnoth's default under
    `mp_use_map_settings=yes`).
    """
    out: Dict[int, int] = {}
    for side in _scenario_sides(cfg_path):
        sn = wml_int(side.attrs.get("side"))
        gold = wml_int(side.attrs.get("gold"))
        if sn is not None and gold is not None:
            out[sn] = gold
    return out


def _scrape_scenario_villages(cfg_path: Path) -> Dict[int, List[Tuple[int, int]]]:
    """Per-side pre-placed `[village]` entries from a scenario .cfg, as
    1-indexed WML coordinates. Hamlets, Sablestone, Arcanclave and a
    few others grant a side a starting village this way, and the export
    has to re-emit them: playback otherwise starts them unowned, the
    first friendly visit becomes a CAPTURE, and the move after it fails
    as "found corrupt movement".

    Read through `wml_state.read_villages` rather than a regex of its
    own. The regex handled only the split `x=`/`y=` form and dropped
    every combined `x,y=2,10` village -- Clearing Gushes, The Walls of
    Pyrennis -- until 2026-07-19; the node parser has always normalized
    both, which is the whole argument for one reader.
    """
    out: Dict[int, List[Tuple[int, int]]] = {1: [], 2: []}
    for side in _scenario_sides(cfg_path):
        sn = wml_int(side.attrs.get("side"))
        if sn is None:
            continue
        out.setdefault(sn, [])
        out[sn].extend((v["x"] + 1, v["y"] + 1) for v in read_villages(side, sn))
    return out


def _scrape_scenario_preplaced_units(
    cfg_path: Path,
) -> Dict[int, List[Tuple[str, int, int]]]:
    """Per-side pre-placed `[unit] type=... x=N y=N` entries from a
    scenario .cfg's [side] 1/2 blocks (the capability drills place
    fixed armies this way). Returns side -> [(type, x, y)] in WML
    coords. The exported save must re-emit these: a from-scratch
    [replay_start] otherwise contains only the leaders, and Wesnoth
    playback would run the recorded commands against a unitless field
    while the sim played with the army present."""
    out: Dict[int, List[Tuple[str, int, int]]] = {1: [], 2: []}
    for side in _scenario_sides(cfg_path):
        sn = wml_int(side.attrs.get("side"))
        if sn not in (1, 2):
            continue
        for index, unit_node in enumerate(side.all("unit")):
            fields = read_unit(unit_node, sn, uid=index)
            if fields is None or not fields["type"]:
                continue
            out[sn].append((fields["type"], fields["x"] + 1, fields["y"] + 1))
    return out


def _per_scenario_template_path(scenario_id: str) -> Path:
    """`tools/templates/scenarios/<scenario_id>.wml` -- the cached
    save-shaped [scenario] block (post-macro expansion). Generated
    by `tools/build_scenario_templates.py` from the game's own .cfg
    via the game's own preprocessor, committed to the repo,
    consumed by the runtime emitter."""
    return SCENARIO_TEMPLATES_DIR / f"{scenario_id}.wml"


def build_save_wml(
    sim:          WesnothSim,
    *,
    pvp_defaults: Optional[PvPDefaults] = None,
    side_economy: Optional[Dict[int, dict]] = None,
) -> str:
    """Compose a complete Wesnoth save WML string for the sim's game.

    Inputs: `sim.scenario_id` selects the per-scenario template
    under `tools/templates/scenarios/`. `sim.gs` selects per-side
    leader / faction / recruit / starting gold. `sim.command_history`
    becomes the [replay] block.

    The per-scenario template carries the FULL macro-expanded
    [scenario] block from a real Wesnoth save: map_data, ToD
    schedule, music playlist, prestart events (PLACE_IMAGE halos
    for petrified Basilisks, FLASH_WHITE+QUAKE for Aethermaw
    morphs, illuminate halos for Sulla's Ruins, etc.), per-side
    turn events (Aethermaw terrain mutations on turns 4-6), all
    expanded. The runtime emitter loads it, inserts our per-side
    [side] blocks (rendered from sim state) just before
    [/scenario], and stitches the whole thing into the outer
    save WML scaffold.

    The per-scenario templates are repo-tracked outputs of
    `tools/build_scenario_templates.py` (the game's own scenario
    .cfg expanded by the game's own preprocessor), so the chain is:
    wesnoth_src cfg + wesnoth.exe -p -> templates -> runtime.
    Covers the ladder pool AND the Mini Maps Collection pool.
    """
    scenario_id = sim.scenario_id
    template_path = _per_scenario_template_path(scenario_id)
    if not template_path.exists():
        raise RuntimeError(
            f"no per-scenario template at {template_path}. "
            f"Run `python tools/build_scenario_templates.py` "
            f"to regenerate from the scenario .cfg files."
        )

    pvp = pvp_defaults or PvPDefaults()
    # The economy the GAME was played under, read the way the core
    # pays it (`wml_state.village_economy`, shared with
    # `dump_savestate`): the scenario's own village gold, which is 3
    # on five of the seven mini scenarios, and a declared 0 exported as
    # 0 -- the engine takes the default only for a missing value
    # (team.cpp:236 and :239-244, 1.18.4).
    gi = sim.gs.global_info
    village_gold, village_support = village_economy(gi)

    # Per-side starting gold: scrape the wesnoth_src .cfg
    # for any `gold=N` overrides (Arcanclave: 175). Falls back
    # to PvP default. Scrape from .cfg rather than the template
    # because the template's stripped [side] blocks could have
    # been a non-default starting gold for that source replay's
    # game.
    cfg_path = _scenario_cfg_path(scenario_id)
    cfg_gold: Dict[int, int] = (
        _scrape_scenario_starting_gold(cfg_path) if cfg_path else {})
    # Pre-placed villages and army units also from the .cfg.
    village_map = (_scrape_scenario_villages(cfg_path)
                   if cfg_path else {1: [], 2: []})
    unit_map = (_scrape_scenario_preplaced_units(cfg_path)
                if cfg_path else {1: [], 2: []})
    # Keep positions from the template's map_data (faster than
    # hitting the .map again).
    template_text = template_path.read_text(encoding="utf-8")
    template_body = _strip_comment_lines(template_text)
    md_m = re.search(
        r'map_data\s*=\s*"((?:[^"\\]|\\.)*)"',
        template_body,
    )
    keep_pos: Dict[int, tuple] = {}
    if md_m:
        keep_pos = _scrape_map_keep_positions(md_m.group(1))

    # ---- per-side blocks rendered from sim state ----
    # [side] describes the STARTING setup, so prefer the leaders
    # snapshotted at sim construction: the final state is missing the
    # loser's leader in every decisive game, and a leader that
    # advanced mid-game would export as the wrong (evolved) type.
    side_blocks: List[str] = []
    initial = getattr(sim, "initial_leaders", {})
    live = {u.side: u for u in sim.gs.map.units if u.is_leader}
    for i, side_info in enumerate(sim.gs.sides, start=1):
        if i in initial:
            leader_name, leader_pos = initial[i]
        elif i in live:  # legacy sims without the snapshot attr
            leader_name = live[i].name
            leader_pos = live[i].position
        else:
            raise RuntimeError(
                f"sim has no leader record for side {i}; cannot "
                f"emit [side]")
        if i in keep_pos:
            keep_x, keep_y = keep_pos[i]
        else:
            keep_x = leader_pos.x + 1
            keep_y = leader_pos.y + 1
        # Precedence: explicit per-side override (midgame validation
        # exports carry the source game's true per-side economy --
        # handicap gold and base_income 3/4 games exist in the
        # corpus) > scenario cfg > pvp defaults.
        econ = (side_economy or {}).get(i, {})
        if "gold" in econ:
            starting_gold = int(econ["gold"])
        else:
            starting_gold = cfg_gold.get(i, pvp.starting_gold)
        color, team_name, user_team_name = _color_for_side(i)
        side_blocks.append(_render_side_block(
            side_num=i,
            leader_type=leader_name,
            keep_x=keep_x, keep_y=keep_y,
            faction=side_info.faction or "Custom",
            recruit=list(side_info.recruits or []),
            gold=starting_gold,
            village_gold=int(econ.get("village_gold", village_gold)),
            village_support=int(
                econ.get("village_support", village_support)),
            income_offset=int(econ.get("income_offset", 0)),
            color=color,
            team_name=team_name,
            user_team_name=user_team_name,
            pre_placed_villages=village_map.get(i, []),
            pre_placed_units=unit_map.get(i, []),
            chose_random=bool(getattr(side_info, "chose_random", False)),
        ))

    # ---- pin the ToD start slot the sim actually played ----
    # 1.18.4 tod_manager.cpp:51-55: when the scenario cfg carries a
    # `current_time` attr, `random_start_time` is ignored ENTIRELY
    # (random_tod_ = false -> resolve_random() no-ops, no synced-RNG
    # draw). Without this pin, playback of a random_start_time=yes
    # scenario (all Mini_Maps) re-draws the start slot from the
    # save's RNG seed and every ToD-sensitive strike diverges
    # (witnessed 2026-07-15: tentacle retaliation 4 (sim, dawn) vs
    # 3 (Wesnoth, chaotic day) on enclave_micro_isar). Replacing an
    # existing current_time (Fallenstar Lake / Ruined Passage
    # templates carry 5 = second watch) keeps playback faithful to
    # whatever the SIM used, even if the sim's own slot choice is
    # wrong for that map.
    tod_start = int(getattr(
        sim.gs.global_info, "_tod_start_offset", 0) or 0)
    if re.search(r'^\s*current_time=', template_body, re.MULTILINE):
        template_body = re.sub(
            r'^(\s*)current_time=.*$',
            rf'\g<1>current_time={tod_start}',
            template_body, count=1, flags=re.MULTILINE)
    else:
        template_body = template_body.replace(
            "[scenario]\n",
            f"[scenario]\n\tcurrent_time={tod_start}\n", 1)

    # ---- compose [scenario] block: template + injected [side]s ----
    # Splice ordering matters: Wesnoth processes [side] blocks IN
    # ORDER and assumes side 1 first, then 2, then any scenery
    # sides (3+). If our player sides 1+2 came AFTER the template's
    # scenery side 3, side 2's leader wouldn't spawn correctly on
    # Wesnoth playback (CoB / TSG / Sullas Ruins -- the maps with
    # neutral scenery sides).
    #
    # Splice at the position of the first remaining [side] in the
    # template (which is the scenery side after _strip_player_side_blocks);
    # or, if there is no scenery side, just before [/scenario].
    # Newlines are load-bearing: the WML parser is line-based and
    # treats `[/scenario][carryover_sides_start]` (or similar
    # back-to-back) as one unparseable line.
    close_idx = template_body.rfind("[/scenario]")
    if close_idx < 0:
        raise RuntimeError(
            f"template {template_path.name} missing [/scenario]")
    first_side_m = re.search(r'^\[side\]', template_body, re.MULTILINE)
    insert_idx = (first_side_m.start()
                  if first_side_m is not None
                  else close_idx)
    side_text = "".join(side_blocks)
    if side_text and not side_text.endswith("\n"):
        side_text += "\n"
    scenario_block = (
        template_body[:insert_idx]
        + side_text
        + template_body[insert_idx:close_idx]
        + "[/scenario]\n"
    )
    scen_name = scenario_id  # fallback if template parse fails
    n_m = re.search(r'^\s*name\s*=\s*_?\s*"([^"]*)"',
                    template_body, re.MULTILINE)
    if n_m:
        scen_name = n_m.group(1)
    exp_mod = int(getattr(gi, "_experience_modifier", None)
                  or pvp.experience_modifier)

    # ---- compose the rest from the scaffold ----
    scaffold = _read_template(_SCAFFOLD_PATH)
    # Substitute placeholders.
    import random
    rng_seed = f"{random.randint(0, 0xffffffff):08x}"
    label = f"Sim Replay - {scen_name}"
    scaffold = (scaffold
        .replace("%LABEL%", _wml_quote(label))
        .replace("%SCENARIO_ID%", scenario_id)
        .replace("%SCENARIO_NAME%", _wml_quote(scen_name))
        .replace("%EXP_MOD%", str(exp_mod))
        .replace("%VILLAGE_GOLD%", str(village_gold))
        .replace("%VILLAGE_SUPPORT%", str(village_support))
        .replace("%RANDOM_SEED%", rng_seed)
    )

    # The scaffold is ordered: prelude + empty [replay] + carryover +
    # multiplayer + statistics + era. We need to insert the [scenario]
    # block BETWEEN the empty [replay] and [carryover_sides_start].
    insert_after = scaffold.find("[/replay]") + len("[/replay]\n")
    save = (scaffold[:insert_after]
            + scenario_block
            + scaffold[insert_after:])

    # Append the actual replay commands at the end.
    replay_block = _build_replay_wml(sim.command_history)
    save = save.rstrip() + "\n" + replay_block
    return save


def export_replay_from_scratch(
    sim:      WesnothSim,
    out_path: Path,
    *,
    pvp_defaults: Optional[PvPDefaults] = None,
) -> None:
    """Compose a Wesnoth-loadable .bz2 from sim state + scenario_id
    alone (no `replays_raw/*.bz2` dependency). Writes the result to
    `out_path`. The output should be loadable via Wesnoth's
    File -> Load Game -> Replays panel.

    Use this instead of `export_replay` when you don't have a matching
    source .bz2 OR when the sim's factions/leaders/scenario differ
    from any source you'd otherwise splice onto.
    """
    save_wml = build_save_wml(sim, pvp_defaults=pvp_defaults)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log.info(
        f"writing {out_path} from scratch "
        f"({len(sim.command_history)} commands, "
        f"{len(save_wml)} chars of WML)"
    )
    with bz2.open(out_path, "wt", encoding="utf-8") as f:
        f.write(save_wml)


def export_replay(
    sim:        WesnothSim,
    source_bz2: Path,
    out_path:   Path,
    *,
    pvp_defaults: Optional[PvPDefaults] = None,
) -> None:
    """Write `out_path` (a .bz2) such that Wesnoth can load it as a
    replay reproducing `sim`'s game from its initial state.

    `source_bz2` MUST be the same replay the sim was initialized from
    (via `WesnothSim.from_replay(<json.gz>)`). The .bz2 carries the
    full scenario WML the sim's initial state was derived from --
    map, sides, factions, leader stats. We can't reconstruct that
    from the sim's GameState alone (we'd lose modifications, era
    config, ai settings, mp_era_name, etc.).

    `pvp_defaults`: when provided, rewrite the source's
    economy/experience settings to match self-play "use map settings"
    behavior. Pass the SAME `PvPDefaults` you passed to
    `WesnothSim.from_replay` so sim and Wesnoth playback agree.
    """
    source_bz2 = Path(source_bz2)
    out_path = Path(out_path)
    log.info(f"loading source replay {source_bz2}")
    # `errors="replace"` substitutes U+FFFD for malformed bytes
    # instead of dropping them. Dropping bytes (errors="ignore")
    # could shift offsets and break our [replay]-block splicing
    # silently. With "replace" we count the bad bytes via a
    # lightweight scan and warn -- a non-zero count is a signal
    # the source file is corrupted (custom-era replays sometimes
    # have stray Latin-1 bytes from old Wesnoth versions).
    with bz2.open(source_bz2, "rb") as f:
        raw = f.read()
    text = raw.decode("utf-8", errors="replace")
    n_replaced = text.count("�")
    if n_replaced:
        log.warning(
            f"{source_bz2.name}: {n_replaced} non-UTF-8 byte(s) "
            f"replaced with U+FFFD. The file may be from a "
            f"non-UTF-8 era; if Wesnoth playback errors with "
            f"'corrupt file', re-decode with errors='ignore' is "
            f"available at the call site as a fallback.")

    span = _find_final_replay_block(text)
    if span is None:
        raise RuntimeError(
            f"{source_bz2}: could not locate final [replay] block. "
            "File doesn't look like a Wesnoth replay.")
    start, end = span

    # Force oos_debug="no" in the top-level header. When the source
    # replay was saved with oos_debug="yes" (the host had "Strict
    # synchronization" enabled in the lobby), Wesnoth replaces every
    # synced command's checkup with `mp_debug_checkup`, which calls
    # `get_user_choice` against our (non-existent) `[checkup]` blocks
    # and immediately fires "expecting a user choice" on the very
    # first command -- even on a hand-built minimal trace with no
    # recruits or moves. Our exports don't emit `[checkup]` blocks,
    # so they're incompatible with debug-mode strictness; downgrading
    # to standard mode is safe and lossless for our use case.
    text = re.sub(
        r'^oos_debug=\"yes\"',
        'oos_debug="no"',
        text,
        count=1,
        flags=re.MULTILINE,
    )
    # Mark the rewritten save as sim-emitted (same marker the
    # from-scratch scaffold carries). replay_extract.py keys on this
    # to skip the undone-command heuristics: our [replay] block is
    # rebuilt from sim.command_history, which records only executed
    # commands -- no undos or saves-mid-action can occur. Wesnoth
    # ignores unknown top-level save attributes.
    if not text.startswith('generated_by="wesnoth_ai_sim"'):
        text = 'generated_by="wesnoth_ai_sim"\n' + text
    if pvp_defaults is not None:
        text = _rewrite_pvp_settings(text, pvp_defaults)
    # ALWAYS rewrite sides to match the sim's leaders / factions /
    # recruit lists. Post 2026-04-30 scenario-pool sampling, the sim
    # picks factions independently of the source replay's; without
    # this rewrite, Wesnoth's playback would instantiate the source's
    # original leaders and OOS at the first action.
    text = _rewrite_sides_for_sim(text, sim)
    span = _find_final_replay_block(text)  # re-locate after edits
    start, end = span

    new_replay = _build_replay_wml(sim.command_history)
    spliced = text[:start] + new_replay + text[end:]

    log.info(f"writing {out_path} ({len(sim.command_history)} commands)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with bz2.open(out_path, "wt", encoding="utf-8") as f:
        f.write(spliced)


# ---------------------------------------------------------------------
# Source mapping (json.gz <-> .bz2)
# ---------------------------------------------------------------------

def find_source_bz2(json_gz_path: Path,
                    replays_raw: Path = Path("replays_raw")) -> Optional[Path]:
    """Given the path of a `replays_dataset/<id>.json.gz`, find the
    corresponding `replays_raw/<date>/<game_id>.bz2`. Returns None
    if not found (e.g., the user reorganized replays_raw)."""
    import gzip
    import json
    with gzip.open(json_gz_path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    game_id = data.get("game_id", "")
    if not game_id:
        return None
    # game_id has double-underscore separating prefix from rest, but
    # the .bz2 filename uses the same convention. Try the literal
    # game_id first (matches recent dumps), then the legacy `_-_`
    # variant.
    candidates = [game_id + ".bz2",
                  game_id.replace("__", "_-_", 1) + ".bz2"]
    replays_raw = Path(replays_raw)
    if not replays_raw.exists():
        return None
    for date_dir in sorted(replays_raw.iterdir()):
        if not date_dir.is_dir():
            continue
        for cand in candidates:
            p = date_dir / cand
            if p.exists():
                return p
    return None


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def _cli(argv: List[str]) -> int:
    """`python tools/sim_to_replay.py REPLAY.json.gz OUT.bz2`
    runs a sim from REPLAY's initial state with the dummy policy and
    writes a Wesnoth-loadable replay to OUT.bz2."""
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("source_json_gz", type=Path,
                    help="replays_dataset/<id>.json.gz to take init from")
    ap.add_argument("out_bz2", type=Path,
                    help="output .bz2 -- e.g., my_sim_run.bz2")
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--source-bz2", type=Path, default=None,
                    help="override automatic source-bz2 lookup")
    args = ap.parse_args(argv[1:])

    src_bz2 = args.source_bz2 or find_source_bz2(args.source_json_gz)
    if src_bz2 is None:
        log.error(
            f"could not auto-locate the .bz2 matching "
            f"{args.source_json_gz}. Pass --source-bz2 to override.")
        return 2
    log.info(f"using source bz2: {src_bz2}")

    from wesnoth_ai.dummy_policy import DummyPolicy
    sim = WesnothSim.from_replay(args.source_json_gz, max_turns=args.max_turns)
    res = sim.run_game(DummyPolicy(), DummyPolicy())
    log.info(f"sim done: winner={res.winner} turns={res.turns} "
             f"ended_by={res.ended_by} "
             f"actions s1/s2 = {res.side1_actions}/{res.side2_actions}")

    export_replay(sim, source_bz2=src_bz2, out_path=args.out_bz2)
    log.info(f"wrote {args.out_bz2}")
    return 0


if __name__ == "__main__":
    sys.exit(_cli(sys.argv))
