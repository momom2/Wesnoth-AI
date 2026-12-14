"""The exact children of one attack, played by the simulator's own fight.

`enumerate_children_via_sim` lists every outcome of an attack command as
(child state, probability): the Rust core plays the fight with each
hit/miss sequence forced (`GameCore.apply_attack_scripted`), the strike
patterns are enumerated depth-first, and each strike's probability is
read from the core's own checkup. All post-combat bookkeeping (XP,
feeding, petrify, death, status write-back) is the core's.

test_combat_enumeration checks these children against the combat DP of
`tools/combat_outcomes.py`, exactly. Taken from the removed swap detector
(`tools/swap_detector.py` up to commit 1777d661), whose other parts no
live code used.

Not a test module (name deliberately not `test_*`).
"""
from __future__ import annotations

import sys
from itertools import product as _product
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.combat_outcomes import enumerate_attack_outcomes        # noqa: E402
from tools.replay_dataset import _stats_for                        # noqa: E402
from wesnoth_ai.classes import GameState, Position                 # noqa: E402
from wesnoth_ai.game_core import core_for, view_of                 # noqa: E402

# A leaf whose probability is at most this is dropped as unreachable.
_EPS = 1e-9


def _unit_at(gs: GameState, pos: Tuple[int, int]):
    return next((u for u in gs.map.units
                 if (u.position.x, u.position.y) == pos), None)


def _unit_by_id(gs: GameState, uid):
    return next((u for u in gs.map.units if u.id == uid), None)


def _attack_action(attack_cmd: list) -> dict:
    ax, ay, dx, dy, w = attack_cmd[1:6]
    return {"type": "attack", "start_hex": Position(ax, ay),
            "target_hex": Position(dx, dy), "attack_index": int(w)}


def _advance_targets(name: str) -> list:
    """The unit types `name` can advance to."""
    return list(_stats_for(name).get("advances_to", []) or [])


def enumerate_children_via_sim(
    gs: GameState, attack_cmd: list, *, advancement_choice=None,
    max_leaves: int = 512,
) -> Optional[List[Tuple[GameState, float]]]:
    """Faithful outcome distribution for an attack command, as a list of
    (child_state, prob) normalized to 1 -- or None if the exact DP bails
    (complexity blow-up; or a levelling fight when `advancement_choice` is
    None) or the leaf count blows up. Each child is a view of its own
    fork of the core behind `gs` (`game_core.core_for`).

    All post-combat bookkeeping is the core's; we only enumerate which
    strikes land. DFS over strike hit/miss prefixes: at each node run the
    fight with the prefix forced (rest default-hit); if the engine drew a
    strike beyond the prefix, branch it (per its own chance-to-hit), else
    it's a leaf whose probability is the product of its realized strikes'
    per-strike chances.

    `advancement_choice="uniform"`: a leaf whose fight levels a unit is
    re-run once per advancement-target combination (the sim decides
    ELIGIBILITY; we only enumerate the CHOICE by forcing it via the
    `_advance_choices` queue, weighted 1/n uniform, attacker-first).
    Advancement's own draw lives on the separate salted channel, so it
    never disturbs the scripted combat RNG."""
    if enumerate_attack_outcomes(gs, _attack_action(attack_cmd),
                                 advancement_choice=advancement_choice) is None:
        return None
    ax, ay, dx, dy = attack_cmd[1], attack_cmd[2], attack_cmd[3], attack_cmd[4]
    att0, dfd0 = _unit_at(gs, (ax, ay)), _unit_at(gs, (dx, dy))
    if att0 is None or dfd0 is None:
        return None
    pre_type = {att0.id: att0.name, dfd0.id: dfd0.name}
    order = (att0.id, dfd0.id)             # attacker-first choice consumption
    cs = core_for(gs)

    def _run(prefix: List[bool], choices: Optional[list] = None):
        """The fight with `prefix` forced on a fork of the core: (child
        state, draws taken, the strike records)."""
        fork = cs.fork()
        calls = fork.core.apply_attack_scripted(
            ax, ay, dx, dy, int(attack_cmd[5]), int(attack_cmd[6]), list(prefix),
            [int(c) for c in choices or ()])
        g = view_of(fork)
        strikes = [s for s in
                   (getattr(g.global_info, "_last_checkup_strikes", []) or [])
                   if "chance" in s]
        return g, calls, strikes

    leaves: List[Tuple[GameState, float]] = []
    stack: List[List[bool]] = [[]]
    while stack:
        prefix = stack.pop()
        g2, calls, strikes = _run(prefix)
        if calls != len(strikes):
            return None                    # unexpected extra draws (defensive)
        k = len(prefix)
        if calls > k:                      # a strike past the prefix exists
            c = float(strikes[k]["chance"])
            if c >= 100.0:
                stack.append(prefix + [True])
            elif c <= 0.0:
                stack.append(prefix + [False])
            else:
                stack.append(prefix + [True])
                stack.append(prefix + [False])
            continue
        # leaf: the prefix fully resolved the fight.
        prob = 1.0
        for s in strikes:
            c = float(s["chance"]) / 100.0
            prob *= c if s["hits"] else (1.0 - c)
        if prob <= _EPS:
            continue
        # Advancement-choice enumeration (uniform). g2 used the default
        # targets[0]; re-run per combo only when a real (multi-target)
        # choice exists.
        advancers = []                     # (id, n_targets) in attacker-first order
        if advancement_choice == "uniform":
            for uid in order:
                u = _unit_by_id(g2, uid)
                if u is not None and u.name != pre_type[uid]:
                    advancers.append((uid, max(1, len(_advance_targets(pre_type[uid])))))
        n_combos = 1
        for _, n in advancers:
            n_combos *= n
        if advancers and n_combos > 1:
            wsplit = prob / float(n_combos)
            counts = [n for _, n in advancers]
            for combo in _product(*[range(n) for n in counts]):
                g3, _r3, _s3 = _run(prefix, list(combo))
                leaves.append((g3, wsplit))
                if len(leaves) > max_leaves:
                    return None
        else:
            leaves.append((g2, prob))
            if len(leaves) > max_leaves:
                return None
    total = sum(p for _, p in leaves)
    if not leaves or total <= 0:
        return None
    return [(g, p / total) for g, p in leaves]
