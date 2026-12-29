//! The marks of reach (unit row version 5, encoder.py "The marks of
//! reach"; docs/new_parts_prereg_20261229.md): for each hex how many units
//! of each side can move to it and how many can strike at it, for each unit
//! how many of the other side can strike at it and how many hexes it can
//! move to.
//!
//! They are facts of the rules that the game's interface shows a player:
//! a unit's reach when it is selected, and the enemy's under "Show Enemy
//! Moves", where each hex carries how many units can come. The engine works
//! both out from what the viewing side sees (`menu_handler::show_enemy_moves`,
//! src/menu_events.cpp, 1.18.4):
//!
//!     const unit_movement_resetter move_reset(u);
//!     const pathfind::paths& path
//!             = pathfind::paths(u, false, true, pc_.get_teams()[gui_->viewing_team()], 0, false, ignore_units);
//!
//! so an enemy has its whole turn's moves, the units that stand in its way
//! and their zones of control are those that the viewing side sees
//! (`find_routes` and `enemy_zoc` ask `get_visible_unit(.., viewing_team,
//! see_all)`, src/pathfind/pathfind.cpp), and an enemy that the side does not
//! see marks nothing. No outcome of a fight is worked out (user ruling
//! 2026-11-24).
//!
//! The search is the one that the legal moves come from (`dijkstra_reach`).

use pyo3::prelude::*;

use crate::core::GameCore;
use crate::dijkstra_reach;
use crate::observe::SideView;

/// Of a hex: own units can move there, how many; enemies can, how many; own
/// units can strike there, how many; enemies can, how many.
pub const HEX_MARKS: usize = 8;
/// Of a unit: units of the other side can strike at it, how many; how many
/// hexes it can move to, the one it stands on among them.
pub const UNIT_MARKS: usize = 3;
/// The divisors of the counts: of units, and of hexes.
pub const MARK_UNITS_NORM: f32 = 4.0;
pub const MARK_HEXES_NORM: f32 = 40.0;

/// The hexes that stop a side's units, that they pass and do not stop on,
/// and that lie in a zone of control against them.
struct Obstacles {
    zoc: Vec<u8>,
    enemy: Vec<u8>,
    ally: Vec<u8>,
}

impl GameCore {
    /// What `observe_slices` gives a side as its reach context, for `of`'s
    /// units among those of `vis` (the units that the viewing side sees).
    fn obstacles_of(&self, of: i64, vis: &[usize]) -> Obstacles {
        let m = &self.map;
        let mut out = Obstacles { zoc: vec![0; m.h], enemy: vec![0; m.h], ally: vec![0; m.h] };
        for &i in vis {
            let u = &self.units[i];
            if u.hex < 0 {
                continue;
            }
            let at = u.hex as usize;
            if u.side == of {
                out.ally[at] = 1;
                continue;
            }
            out.enemy[at] = 1;
            if u.has_status("petrified") || self.unit_level(i) < 1 {
                continue;
            }
            for &nb in &m.nbrs[at * 6..at * 6 + 6] {
                if nb >= 0 {
                    out.zoc[nb as usize] = 1;
                }
            }
        }
        out
    }

    /// The marks ([slots, HEX_MARKS], [vis, UNIT_MARKS]) as `side`, which is
    /// to move, sees the board (`view`; `vis`: the units it sees): its own
    /// units with the moves and the attack they have left, an enemy with a
    /// whole turn's. A hex that a unit stands on can be moved to by that unit
    /// alone. A unit strikes at every hex next to one that it can move to,
    /// and at those. Scenery reaches nothing.
    pub(crate) fn reach_marks(&self, side: i64, view: &SideView, slots: &[usize], vis: &[usize])
        -> PyResult<(Vec<f32>, Vec<f32>)> {
        let m = &self.map;
        let h = m.h;
        // Per hex and side (0 the viewing one, 1 the other): the units that can move there, and strike there.
        let mut moves = [vec![0u16; h], vec![0u16; h]];
        let mut strikes = [vec![0u16; h], vec![0u16; h]];
        let mut reach = vec![0u32; vis.len()];
        let (mut mp, mut cost, mut prev) = (vec![-1i64; h], vec![f64::INFINITY; h], vec![-1i64; h]);
        let mut struck_by = vec![usize::MAX; h];            // the last unit counted at a hex: each counts once
        let mut obstacles: Vec<(i64, Obstacles)> = Vec::new();
        let classes = self.classes.read().unwrap();
        for (k, &i) in vis.iter().enumerate() {
            let u = &self.units[i];
            if u.hex < 0 || self.is_scenery(i) {
                continue;
            }
            let (from, whose) = (u.hex as usize, (u.side != side) as usize);
            let (budget, attacks) = if whose == 0 {
                (u.current_moves, self.may_attack(i, side))
            } else {
                (u.max_moves, true)
            };
            let attacks = attacks && !u.attacks.is_empty();
            if !obstacles.iter().any(|(of, _)| *of == u.side) {
                obstacles.push((u.side, self.obstacles_of(u.side, vis)));
            }
            let o = &obstacles.iter().find(|(of, _)| *of == u.side).expect("made above").1;
            let c = if u.has_status("slowed") { u.class_slowed_id } else { u.class_id };
            if c < 0 || c as usize >= classes.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("unit {} has no movement class", u.id)));
            }
            let class = &classes[c as usize];
            dijkstra_reach(&m.nbrs, &class.mcost, &class.dsub, &o.zoc, &o.enemy, &o.ally, from, budget,
                           u.has_ability("skirmisher"), &mut mp, &mut cost, &mut prev);
            for at in 0..h {
                if at != from && (mp[at] < 0 || view.occupied[at] != 0) {
                    continue;
                }
                reach[k] += 1;
                moves[whose][at] += 1;
                if !attacks {
                    continue;
                }
                for &nb in m.nbrs[at * 6..at * 6 + 6].iter().chain(std::iter::once(&(at as i64))) {
                    if nb >= 0 && struck_by[nb as usize] != k {
                        struck_by[nb as usize] = k;
                        strikes[whose][nb as usize] += 1;
                    }
                }
            }
        }
        let mark = |n: u16| [(n > 0) as u8 as f32, n as f32 / MARK_UNITS_NORM];
        let mut hexes = Vec::with_capacity(slots.len() * HEX_MARKS);
        for &at in slots {
            for n in [moves[0][at], moves[1][at], strikes[0][at], strikes[1][at]] {
                hexes.extend(mark(n));
            }
        }
        let mut units = vec![0f32; vis.len() * UNIT_MARKS];
        for (k, &i) in vis.iter().enumerate() {
            if reach[k] > 0 {
                let u = &self.units[i];
                let row = &mut units[k * UNIT_MARKS..(k + 1) * UNIT_MARKS];
                row[..2].copy_from_slice(&mark(strikes[(u.side == side) as usize][u.hex as usize]));
                row[2] = reach[k] as f32 / MARK_HEXES_NORM;
            }
        }
        Ok((hexes, units))
    }
}
