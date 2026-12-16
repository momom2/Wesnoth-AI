"""The attack window's lines (the unit row's fight columns, version 2) under
the weapon specials and the ability that change a fight's numbers, each
worked by hand from Wesnoth's rules: marksman, magical, charge, backstab,
steadfast, swarm and a slowed enemy; and drain, berserk and first strike,
which change none of a line's numbers. The audit of 2026-11-25 read these as
right in the code and found no test of the columns pinning them
(docs/blindspot_audit_20261125.md, "Beside the audit").

Every board is at dawn (lawful bonus 0) with the leaders out of reach, on
grass unless said, so a hit is the weapon's damage times the defender's
resistance and nothing else. unit_stats.json gives a resistance as the
share of the damage taken and a defence as the chance to be hit, both in
percent. A hit rounds to the nearest, a half toward the weapon's damage
(src/utils/math.hpp:80 `round_damage`, 1.18.4).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import encoder as enc  # noqa: E402
from wesnoth_ai.game_core import game_core_class  # noqa: E402

pytestmark = pytest.mark.skipif(game_core_class() is None, reason="wesnoth_core.GameCore not available")

from helpers.parity_games import FACTION_IDS, core_of, record, unit_id_at, unit_row, vocab_of  # noqa: E402

RECIPE = dict(relevant_set=True, fog_hides_enemy_villages=True, terrain_multi_hot=True, observation_parity=True,
              relevant_set_version=2)
AT, ENEMY_AT, BEHIND_ENEMY = (5, 3), (5, 2), (5, 1)     # the enemy stands north of the unit
NORTH = 0                                                # the first of a row's six directions
CASTLE = "Ch"


def position(unit: str, enemy: str, *, behind: str | None = None, unit_on: str | None = None,
             enemy_on: str | None = None, unit_fields: dict | None = None, enemy_fields: dict | None = None):
    """Side 1's `unit` at (5, 3) and side 2's `enemy` on the hex north of
    it, side 1 to move at dawn. `behind` is a unit of side 1 on the hex
    past the enemy, `*_on` a terrain code under a unit, `*_fields` its
    starting fields. Returns the core's state and the type vocabulary."""
    units = [("Lieutenant", 1, 1, 3, True), (unit, 1, *AT, False, unit_fields or {}),
             ("Lieutenant", 2, 18, 3, True), (enemy, 2, *ENEMY_AT, False, enemy_fields or {})]
    if behind:
        units.append((behind, 1, *BEHIND_ENEMY, False))
    special = {hex_: code for hex_, code in ((AT, unit_on), (ENEMY_AT, enemy_on)) if code}
    cs = core_of(record(units, fog=False, special=special))
    cs.apply_command(["init_side", 1])
    return cs, vocab_of(u[0] for u in units)


def lines_of(cs, vocab) -> np.ndarray:
    """The fight lines of the unit at (5, 3) toward the north, one per
    weapon slot; nothing may stand in the other five directions' lines."""
    raw = cs.encode_raw(type_to_id=vocab, faction_to_id=FACTION_IDS, unit_row_version=2, **RECIPE)
    row = unit_row(raw, unit_id_at(cs, *AT))
    lines = row[enc.ROWS2_FIGHT_AT:].reshape(enc.FIGHT_DIRECTIONS, enc.PARITY_WEAPON_SLOTS, enc.FIGHT_COLS)
    assert not lines[NORTH + 1:].any(), "the one enemy is north"
    return lines[NORTH]


def line(damage: int, strikes: int, chance: int, answer: tuple | None = None) -> np.ndarray:
    """A line from numbers worked by hand: the weapon's damage a hit, its
    strikes and its chance to hit in percent, then the answer's (damage,
    strikes, chance, the enemy's weapon slot), or None for no answer."""
    out = np.zeros(enc.FIGHT_COLS, dtype=np.float32)
    out[:4] = [1.0, damage / enc.WEAPON_DAMAGE_NORM, strikes / enc.WEAPON_STRIKES_NORM, chance / 100]
    if answer is not None:
        a_damage, a_strikes, a_chance, slot = answer
        out[4:8] = [1.0, a_damage / enc.WEAPON_DAMAGE_NORM, a_strikes / enc.WEAPON_STRIKES_NORM, a_chance / 100]
        out[8 + slot] = 1.0
    return out


NO_LINE = np.zeros(enc.FIGHT_COLS, dtype=np.float32)


def test_marksman_hits_at_sixty_when_its_owner_attacks():
    """wesnoth_src/data/core/macros/weapon_specials.cfg:81 (`value=60`,
    `cumulative=yes`, `active_on=offense`). A Skeleton on a castle is hit at
    40%. The Elvish Marksman's longbow hits it at 60%, for 9 x 40% = 3.6,
    so 4, four times, and the Skeleton has no bow to answer with. Its
    sword hits at the castle's 40%, for 6 x 60% = 3.6, so 4, twice, and the
    axe answers 7 three times at the Marksman's 60% on grass.

    Answering, the longbow hits at the terrain's chance: a Spearman on a
    castle throws its javelin (6, once, at 60%) and is answered 9 four
    times at 40%; its spear does 7 three times and the sword answers 6
    twice at 40%."""
    sword, longbow, _ = lines_of(*position("Elvish Marksman", "Skeleton", enemy_on=CASTLE))
    assert np.array_equal(longbow, line(4, 4, 60))
    assert np.array_equal(sword, line(4, 2, 40, answer=(7, 3, 60, 0)))

    spear, javelin, _ = lines_of(*position("Spearman", "Elvish Marksman", unit_on=CASTLE))
    assert np.array_equal(javelin, line(6, 1, 60, answer=(9, 4, 40, 1)))
    assert np.array_equal(spear, line(7, 3, 60, answer=(6, 2, 40, 0)))


def test_magical_hits_at_seventy_attacking_and_answering():
    """weapon_specials.cfg:110 (`value=70`, `cumulative=no`, and no
    `active_on`). The Mage's missile hits a Skeleton on a castle at 70%,
    for 7 x 120% = 8.4, so 8, three times, unanswered; its staff hits at
    the castle's 40%, for 5 x 120% = 6, once, and the axe answers 7 three
    times at 60%.

    Answering, the missile hits at 70% too: a Spearman on a castle (hit at
    40%) throws its javelin (6, once, at the Mage's 60%) and is answered 7
    three times at 70%."""
    staff, missile, _ = lines_of(*position("Mage", "Skeleton", enemy_on=CASTLE))
    assert np.array_equal(missile, line(8, 3, 70))
    assert np.array_equal(staff, line(6, 1, 40, answer=(7, 3, 60, 0)))

    _, javelin, _ = lines_of(*position("Spearman", "Mage", unit_on=CASTLE))
    assert np.array_equal(javelin, line(6, 1, 60, answer=(7, 3, 70, 1)))


def test_charge_doubles_both_ways_when_its_owner_attacks():
    """weapon_specials.cfg:134 (`multiply=2`, `apply_to=both`,
    `active_on=offense`). The Horseman's spear does 9 x 2 = 18 to a
    Spearman, twice at 60%. The Spearman's spear answers 7 x 2 = 14, x
    120% = 16.8, so 17: the weapon's damage doubles before the resistance
    is applied (7 x 120% = 8.4 would round to 8 and double to 16).

    Charge does nothing when its owner is attacked: a Spearman's spear does
    7 x 120% = 8.4, so 8, three times, and the Horseman answers 9 twice;
    its javelin does 6 x 120% = 7.2, so 7, once, unanswered."""
    spear, _, _ = lines_of(*position("Horseman", "Spearman"))
    assert np.array_equal(spear, line(18, 2, 60, answer=(17, 3, 60, 0)))

    spear, javelin, _ = lines_of(*position("Spearman", "Horseman"))
    assert np.array_equal(spear, line(8, 3, 60, answer=(9, 2, 60, 0)))
    assert np.array_equal(javelin, line(7, 1, 60))


def test_backstab_doubles_with_an_enemy_of_the_target_behind_it():
    """weapon_specials.cfg:16 (`multiply=2`, `active_on=offense`). A
    Thief's dagger does 4 to an Orcish Grunt, three times at 60%, and the
    sword answers 9 x 130% = 11.7, so 12, twice at the Thief's 40%. With a
    Spearman of the Thief's side on the hex past the Grunt, the dagger does
    8; the answer is unchanged."""
    dagger, _, _ = lines_of(*position("Thief", "Orcish Grunt"))
    assert np.array_equal(dagger, line(4, 3, 60, answer=(12, 2, 40, 0)))

    dagger, _, _ = lines_of(*position("Thief", "Orcish Grunt", behind="Spearman"))
    assert np.array_equal(dagger, line(8, 3, 60, answer=(12, 2, 40, 0)))


def test_steadfast_doubles_resistances_when_its_owner_is_attacked():
    """wesnoth_src/data/core/macros/abilities.cfg:117 (`multiply=2`,
    `max_value=50`, `active_on=defense`). A Dwarvish Guardsman takes 80%
    of a blade's damage, and 60% when attacked: an Orcish Grunt's sword
    does 9 x 60% = 5.4, so 5 (9 x 80% = 7.2 would be 7), twice at 70%,
    and the Guardsman's spear answers 5 three times at 60%.

    Attacking, the Guardsman takes the plain 80%: its spear does 5 three
    times, the sword answers 9 x 80% = 7.2, so 7, twice at 70%; its
    javelin does 6 once, unanswered."""
    sword, _, _ = lines_of(*position("Orcish Grunt", "Dwarvish Guardsman"))
    assert np.array_equal(sword, line(5, 2, 70, answer=(5, 3, 60, 0)))

    spear, javelin, _ = lines_of(*position("Dwarvish Guardsman", "Orcish Grunt"))
    assert np.array_equal(spear, line(5, 3, 60, answer=(7, 2, 70, 0)))
    assert np.array_equal(javelin, line(6, 1, 60))


def test_swarm_strikes_by_the_hitpoints_left():
    """weapon_specials.cfg:123, and src/actions/attack.hpp:40 `swarm_blows`
    (1.18.4): strikes x hitpoints / the most hitpoints, rounded down. A
    Cuttle Fish (67 hitpoints, tentacle 3 x 10) strikes an Orcish Grunt
    ten times at 60% when whole, and 10 x 33 / 67 = 4.9, so four times, at
    33 hitpoints. The sword answers 9 x 80% = 7.2, so 7, twice at the
    Cuttle Fish's 70%. Its ink does 6 twice, unanswered, at any hitpoints.

    Answering at 33 hitpoints, the tentacle strikes four times too."""
    whole = (7, 2, 70, 0)
    tentacle, ink, _ = lines_of(*position("Cuttle Fish", "Orcish Grunt"))
    assert np.array_equal(tentacle, line(3, 10, 60, answer=whole))
    assert np.array_equal(ink, line(6, 2, 60))

    tentacle, ink, _ = lines_of(*position("Cuttle Fish", "Orcish Grunt", unit_fields={"hp": 33}))
    assert np.array_equal(tentacle, line(3, 4, 60, answer=whole))
    assert np.array_equal(ink, line(6, 2, 60))

    sword, _, _ = lines_of(*position("Orcish Grunt", "Cuttle Fish", enemy_fields={"hp": 33}))
    assert np.array_equal(sword, line(7, 2, 70, answer=(3, 4, 60, 0)))


def test_a_slowed_enemy_answers_at_half():
    """A Spearman's spear does 7 x 40% = 2.8, so 3, to a Skeleton, three
    times at 60%, and the axe answers 7. Slowed, the Skeleton answers 7 / 2
    = 3.5, so 4 (a half goes toward the weapon's damage), and the spear's
    own numbers do not move. The javelin does 6 x 40% = 2.4, so 2, once,
    unanswered."""
    cs, vocab = position("Spearman", "Skeleton")
    spear, javelin, _ = lines_of(cs, vocab)
    assert np.array_equal(spear, line(3, 3, 60, answer=(7, 3, 60, 0)))
    assert np.array_equal(javelin, line(2, 1, 60))

    cs.core.update_unit(unit_id_at(cs, *ENEMY_AT), {"statuses": ["slowed"]})
    spear, javelin, _ = lines_of(cs, vocab)
    assert np.array_equal(spear, line(3, 3, 60, answer=(4, 3, 60, 0)))
    assert np.array_equal(javelin, line(2, 1, 60))


def test_drain_berserk_and_first_strike_change_no_number():
    """A line holds a hit's damage, the strikes of one exchange and the
    chance to hit, and these three specials change none of them. A
    Vampire Bat's draining fangs do 4 twice at 60% to a Spearman, whose
    first-strike spear answers 7 three times at the Bat's 40%. A Dwarvish
    Ulfserker's berserk frenzy does 4 four times at 60% to an Orcish
    Grunt, whose sword answers 9 x 80% = 7.2, so 7, twice at 70%."""
    fangs, rest, _ = lines_of(*position("Vampire Bat", "Spearman"))
    assert np.array_equal(fangs, line(4, 2, 60, answer=(7, 3, 40, 0)))
    assert np.array_equal(rest, NO_LINE), "the Bat has one weapon"

    frenzy, _, _ = lines_of(*position("Dwarvish Ulfserker", "Orcish Grunt"))
    assert np.array_equal(frenzy, line(4, 4, 60, answer=(7, 2, 70, 0)))
