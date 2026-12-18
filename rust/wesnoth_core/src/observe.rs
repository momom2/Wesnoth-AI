//! Phase 2c: the observable state of one side in one call (docs/
//! rust_port_plan.md; the 2026-09-11 worker profile). Given the map
//! geometry, the hexes the side sees (`visibility.visible_hexes_for`)
//! and every unit as flat arrays, computes what the Python originals
//! compute separately and rebuild every decision:
//!
//!   unit visibility        `visibility.units_visible_to` (rules 1-3,
//!                          the hide-cover gate with adjacency discovery)
//!   the reach context      `action_sampler._build_legality_masks`
//!                          (occupied / ally / enemy / ZoC flags)
//!   the recruit row        `visibility.leader_castle_network` +
//!                          `action_sampler._recruit_hex_mask`
//!
//! Map space throughout: hex index = position in `gs.map.hexes`
//! (pathfind_sim's ordering); `nbrs` columns follow
//! `tools.abilities.hex_neighbors` (N, NE, SE, S, SW, NW). Every
//! rule is a transcription of the Python those functions ran until
//! 2026-10-09 (8a94d94f), when they began to ask the core and the
//! differential tests retired. `observe_slices` is the computation over
//! slices; the core (core_observe.rs) calls it over its own arrays.

use std::collections::VecDeque;

/// The six neighbours of (x, y), `tools.abilities.hex_neighbors` order.
#[inline]
pub(crate) fn neighbours(x: i64, y: i64) -> [(i64, i64); 6] {
    if x % 2 == 0 {
        [(x, y - 1), (x + 1, y - 1), (x + 1, y), (x, y + 1), (x - 1, y), (x - 1, y - 1)]
    } else {
        [(x, y - 1), (x + 1, y), (x + 1, y + 1), (x, y + 1), (x - 1, y + 1), (x - 1, y)]
    }
}

/// Per unit i (N, `gs.map.units` order): ux, uy, uhex (map index or
/// -1), uside, uscenery, upetrified, uleader, uhider (hide-cover
/// active and not uncovered), uzoc (the unit holds a zone of control:
/// `pathfind_sim.emits_zoc` from Python, the type's level of 1 or more
/// from the core; a petrified unit holds none either way).
pub(crate) struct UnitFacts<'a> {
    pub ux: &'a [i64],
    pub uy: &'a [i64],
    pub uhex: &'a [i64],
    pub uside: &'a [i64],
    pub uscenery: &'a [u8],
    pub upetrified: &'a [u8],
    pub uleader: &'a [u8],
    pub uhider: &'a [u8],
    pub uzoc: &'a [u8],
}

/// What a side observes, map space: the hexes it sees, the units it
/// sees, the reach context, the recruit row and the castle network.
pub(crate) struct SideView {
    pub seen: Vec<u8>,
    pub visible: Vec<u8>,
    pub zoc: Vec<u8>,
    pub enemy: Vec<u8>,
    pub ally: Vec<u8>,
    pub occupied: Vec<u8>,
    pub inert: Vec<u8>,
    pub recruit_row: Vec<u8>,
    pub network: Vec<u8>,
    pub leader_on_keep: bool,
}

impl SideView {
    /// Whether map hex `mh` holds a unit the side may attack: one it
    /// sees, not allied, not inert (a petrified or scenery unit). The
    /// legality mask's attack targets and the unit row's fights read it.
    pub fn attackable(&self, mh: usize) -> bool {
        self.occupied[mh] != 0 && self.inert[mh] == 0 && self.ally[mh] == 0
    }
}

/// The observation over slices (see the module doc). Per hex h (H):
/// nbrs[h*6..], castle_or_keep, keep, recruit_rej, seen. `network`
/// is the leader's castle network itself (the BFS closure without
/// the keep, occupied hexes included), what
/// `visibility.leader_castle_network` returns.
#[allow(clippy::too_many_arguments)]
pub(crate) fn observe_slices(
    nbrs: &[i64],
    castle_or_keep: &[u8],
    keep: &[u8],
    recruit_rej: &[u8],
    seen: Vec<u8>,
    u: &UnitFacts<'_>,
    side: i64,
    fog_on: bool,
) -> SideView {
    let h = seen.len();
    let n = u.ux.len();
    let (ux, uy, uhex, uside) = (u.ux, u.uy, u.uhex, u.uside);
    let (uscenery, upetrified, uleader, uhider, uzoc) =
        (u.uscenery, u.upetrified, u.uleader, u.uhider, u.uzoc);

    // 1. Unit visibility (units_visible_to). A hider is discovered
    // while any unit of another side, not scenery, not petrified,
    // stands on an adjacent hex (would_be_discovered).
    let discovered = |i: usize| -> bool {
        let adj = neighbours(ux[i], uy[i]);
        (0..n).any(|j| {
            uside[j] != uside[i]
                && uscenery[j] == 0
                && upetrified[j] == 0
                && adj.iter().any(|&(x, y)| x == ux[j] && y == uy[j])
        })
    };
    let mut visible = vec![0u8; n];
    for i in 0..n {
        // Scenery is visible on a fogged hex too, where the engine hides
        // every non-own unit (unit.cpp:2645-2676): that breaks principle 6
        // (CLAUDE.md) and is accepted by user ruling 2026-09-29, since a
        // player who knows the map knows where the statues stand.
        if uside[i] == side || uscenery[i] != 0 {
            visible[i] = 1;
            continue;
        }
        if uhider[i] != 0 && !discovered(i) {
            continue;
        }
        if !fog_on {
            visible[i] = 1;
            continue;
        }
        if uhex[i] >= 0 && seen[uhex[i] as usize] != 0 {
            visible[i] = 1;
        }
    }

    // 2. The reach context of the visible units, map space. `inert`
    // marks hexes of visible scenery (statues, attackless side>=3
    // furniture): occupied, never an attack target (the mask
    // builder's occupancy code 3). A zone of control is the engine's
    // `unit::emits_zoc()` (docs/wesnoth_rules.md "ZoC and
    // incapacitation"): the zone flag and not petrified, scenery or not.
    let mut zoc = vec![0u8; h];
    let mut enemy = vec![0u8; h];
    let mut ally = vec![0u8; h];
    let mut occupied = vec![0u8; h];
    let mut inert = vec![0u8; h];
    for i in 0..n {
        if visible[i] == 0 || uhex[i] < 0 {
            continue;
        }
        let hi = uhex[i] as usize;
        occupied[hi] = 1;
        if uscenery[i] != 0 {
            inert[hi] = 1;
        }
        if uside[i] == side {
            ally[hi] = 1;
            continue;
        }
        enemy[hi] = 1;
        if upetrified[i] != 0 || uzoc[i] == 0 {
            continue;
        }
        for &nb in &nbrs[hi * 6..hi * 6 + 6] {
            if nb >= 0 {
                zoc[nb as usize] = 1;
            }
        }
    }

    // 3. The recruit row: the castle network of the side's first
    // leader on a keep (BFS over castle/keep hexes, the keep itself
    // excluded), minus visibly occupied and rejected hexes.
    let mut recruit_row = vec![0u8; h];
    let mut network = vec![0u8; h];
    let mut leader_on_keep = false;
    if let Some(l) = (0..n).find(|&i| uside[i] == side && uleader[i] != 0) {
        if uhex[l] >= 0 && keep[uhex[l] as usize] != 0 {
            leader_on_keep = true;
            let start = uhex[l] as usize;
            let mut reached = vec![false; h];
            reached[start] = true;
            let mut queue = VecDeque::new();
            queue.push_back(start);
            while let Some(cur) = queue.pop_front() {
                for &nb in &nbrs[cur * 6..cur * 6 + 6] {
                    if nb < 0 {
                        continue;
                    }
                    let nb = nb as usize;
                    if reached[nb] || castle_or_keep[nb] == 0 {
                        continue;
                    }
                    reached[nb] = true;
                    network[nb] = 1;
                    queue.push_back(nb);
                    if occupied[nb] == 0 && recruit_rej[nb] == 0 {
                        recruit_row[nb] = 1;
                    }
                }
            }
        }
    }

    SideView { seen, visible, zoc, enemy, ally, occupied, inert, recruit_row, network, leader_on_keep }
}
