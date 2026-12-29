//! wesnoth_core — Rust hot-path kernels (docs/rust_port_plan.md).
//!
//! Phase 1: single-turn reachability Dijkstra, a line-for-line port
//! of `tools/pathfind_sim.py::unit_reach`'s array loop. BIT-EXACT
//! contract: identical float composition (f64, same op order),
//! identical heap semantics (total order on (cost, seq) — seq makes
//! keys unique, so ANY correct min-heap pops the same sequence),
//! identical relax condition (strict <). Certified by
//! tests/test_rust_reach.py differential tests; the Python
//! implementation remains the permanent diff oracle.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

mod encode;
mod observe;
mod combat;
mod core;
mod core_step;
mod core_move;
mod core_attack;
mod core_observe;
mod core_fog;
mod core_encode;
mod core_label;
mod core_masks;
mod core_view;
mod core_parity;
mod core_reach;
mod core_shroud;
mod core_sight;
mod core_sim;
mod core_units;
mod db;
mod effects;
mod events;
mod outcomes;
mod serve_stage;
mod terrain;
mod units;
mod wml;

/// Movement cost >= this is Wesnoth's UNREACHABLE sentinel
/// (movetype.hpp: UNREACHABLE = 99).
const UNREACHABLE: i64 = 99;

/// Wesnoth's tie-break scale (pathfind.cpp:820): subcosts divide by
/// 10000 so they can never outweigh a full movement point. Must
/// compose EXACTLY like Python's `subcost * (1.0 / 10000.0)`.
const SUBCOST_SCALE: f64 = 1.0 / 10000.0;

/// A ValueError for the first array whose length is not the one the
/// other arrays give it. Each check is (name, length, expected length);
/// `basis` says where the expected lengths come from, and is built only
/// on a mismatch.
pub(crate) fn check_lengths(checks: &[(&str, usize, usize)], basis: impl FnOnce() -> String) -> PyResult<()> {
    match checks.iter().find(|c| c.1 != c.2) {
        Some(&(name, got, want)) => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "inconsistent array lengths: {name} has {got}, expected {want} ({})",
            basis()
        ))),
        None => Ok(()),
    }
}

/// Min-heap entry ordered by (cost, seq) — strict total order
/// because seq is unique per push. BinaryHeap is a max-heap, so the
/// Ord impl is reversed. cost is never NaN (finite sums of finite
/// terms), so partial_cmp cannot fail.
struct Entry {
    cost: f64,
    seq: u64,
    idx: usize,
}

impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost && self.seq == other.seq
    }
}
impl Eq for Entry {}
impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Entry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed: BinaryHeap pops the LARGEST, we want the smallest.
        other
            .cost
            .partial_cmp(&self.cost)
            .expect("reach costs are never NaN")
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

/// Shared Dijkstra core: fills mp/cost/prev in MAP space. Exact
/// contract as documented on `unit_reach_arrays`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dijkstra_reach(
    nbrs: &[i64],
    mcost: &[i64],
    dsub: &[i64],
    zoc: &[u8],
    enemy: &[u8],
    ally: &[u8],
    s_idx: usize,
    budget: i64,
    skirmisher: bool,
    mp: &mut [i64],
    cost: &mut [f64],
    prev: &mut [i64],
) {
    mp.fill(-1);
    cost.fill(f64::INFINITY);
    prev.fill(-1);
    mp[s_idx] = 0;
    cost[s_idx] = 0.0;

    let mut seq: u64 = 0;
    let mut heap: BinaryHeap<Entry> = BinaryHeap::new();
    heap.push(Entry { cost: 0.0, seq: 0, idx: s_idx });

    while let Some(Entry { cost: c, idx: i, .. }) = heap.pop() {
        if c > cost[i] {
            continue;
        }
        let spent = mp[i];
        if i != s_idx && !skirmisher && zoc[i] != 0 {
            continue;
        }
        if spent >= budget {
            continue;
        }
        let remaining = budget - spent;
        for &ni in &nbrs[i * 6..i * 6 + 6] {
            if ni < 0 {
                continue;
            }
            let ni = ni as usize;
            if enemy[ni] != 0 {
                continue;
            }
            let terrain_cost = mcost[ni];
            if terrain_cost >= UNREACHABLE || terrain_cost > remaining {
                continue;
            }
            let mp_charge = if !skirmisher && zoc[ni] != 0 {
                remaining // pathfind.cpp:806
            } else {
                terrain_cost
            };
            let mut subcost = dsub[ni];
            if ally[ni] != 0 {
                subcost += 1; // pathfind.cpp:785
            }
            let ncost = c + mp_charge as f64 + subcost as f64 * SUBCOST_SCALE;
            if ncost < cost[ni] {
                cost[ni] = ncost;
                mp[ni] = spent + mp_charge;
                prev[ni] = i as i64;
                seq += 1;
                heap.push(Entry { cost: ncost, seq, idx: ni });
            }
        }
    }
}

/// Single-turn reachability over pre-built per-map arrays.
///
/// Inputs (H = hex count):
///   nbrs   [H*6] i64  — neighbor hex index per (hex, direction),
///                       -1 = off-map; column order IS the Python
///                       hex_neighbors order (heap tie-break parity
///                       depends on it).
///   mcost  [H]  i64   — movement cost per hex for this unit type.
///   dsub   [H]  i64   — defense-pct subcost per hex.
///   zoc/enemy/ally [H] u8 — context flags for the acting side.
///   s_idx, budget, skirmisher — the moving unit.
///
/// Returns (mp [H] i64 (-1 = unreached), cost [H] f64 (inf =
/// unreached), prev [H] i64 (-1 = none)).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn unit_reach_arrays<'py>(
    py: Python<'py>,
    nbrs: PyReadonlyArray1<'py, i64>,
    mcost: PyReadonlyArray1<'py, i64>,
    dsub: PyReadonlyArray1<'py, i64>,
    zoc: PyReadonlyArray1<'py, u8>,
    enemy: PyReadonlyArray1<'py, u8>,
    ally: PyReadonlyArray1<'py, u8>,
    s_idx: usize,
    budget: i64,
    skirmisher: bool,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let nbrs = nbrs.as_slice()?;
    let mcost = mcost.as_slice()?;
    let dsub = dsub.as_slice()?;
    let zoc = zoc.as_slice()?;
    let enemy = enemy.as_slice()?;
    let ally = ally.as_slice()?;
    let h = mcost.len();
    check_lengths(
        &[
            ("nbrs", nbrs.len(), h * 6),
            ("dsub", dsub.len(), h),
            ("zoc", zoc.len(), h),
            ("enemy", enemy.len(), h),
            ("ally", ally.len(), h),
        ],
        || format!("{h} hexes from mcost"),
    )?;
    if s_idx >= h {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "s_idx {s_idx} is out of range for {h} hexes"
        )));
    }

    let mut mp = vec![0i64; h];
    let mut cost = vec![0f64; h];
    let mut prev = vec![0i64; h];
    dijkstra_reach(
        nbrs, mcost, dsub, zoc, enemy, ally, s_idx, budget, skirmisher,
        &mut mp, &mut cost, &mut prev,
    );

    Ok((
        mp.into_pyarray(py),
        cost.into_pyarray(py),
        prev.into_pyarray(py),
    ))
}

/// Landable rows in map space for the units of `unit_hexidx` (-1 =
/// not an acting unit): the hexes a unit can end a move on this turn,
/// reached by the Dijkstra, not its own hex, not visibly occupied
/// (pathfind_sim.UnitReach.landable). An all-zero row for a unit that
/// cannot move. A row is a fact of the terrain and the reach context
/// alone; the relevant hex set is the union of the rows
/// (visibility.relevant_hex_positions, part a).
#[allow(clippy::too_many_arguments)]
pub(crate) fn landable_rows(
    nbrs: &[i64],
    type_mcost: &[i64],
    type_dsub: &[i64],
    unit_hexidx: &[i64],
    unit_type: &[i64],
    unit_budget: &[i64],
    unit_skirm: &[u8],
    unit_can_move: &[u8],
    zoc: &[u8],
    enemy: &[u8],
    ally: &[u8],
    occupied: &[u8],
) -> PyResult<Vec<u8>> {
    let h = zoc.len();
    let un = unit_hexidx.len();
    let t = if h == 0 { 0 } else { type_mcost.len() / h };
    check_lengths(
        &[
            ("nbrs", nbrs.len(), h * 6),
            ("type_mcost", type_mcost.len(), t * h),
            ("type_dsub", type_dsub.len(), type_mcost.len()),
            ("enemy", enemy.len(), h),
            ("ally", ally.len(), h),
            ("occupied", occupied.len(), h),
            ("unit_type", unit_type.len(), un),
            ("unit_budget", unit_budget.len(), un),
            ("unit_skirm", unit_skirm.len(), un),
            ("unit_can_move", unit_can_move.len(), un),
        ],
        || format!("{h} hexes from zoc, {un} units from unit_hexidx, the type stacks in whole rows of {h}"),
    )?;
    let mut rows = vec![0u8; un * h];
    let mut mp = vec![0i64; h];
    let mut cost = vec![0f64; h];
    let mut prev = vec![0i64; h];
    for u in 0..un {
        let s = unit_hexidx[u];
        if s < 0 || unit_can_move[u] == 0 {
            continue;
        }
        let s = s as usize;
        if s >= h {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unit {u}'s hex index {s} is out of range for {h} hexes"
            )));
        }
        let ty = unit_type[u];
        if ty < 0 || ty as usize >= t {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unit {u}'s type row {ty} is out of range for {t} rows"
            )));
        }
        let ty = ty as usize;
        dijkstra_reach(
            nbrs,
            &type_mcost[ty * h..(ty + 1) * h],
            &type_dsub[ty * h..(ty + 1) * h],
            zoc,
            enemy,
            ally,
            s,
            unit_budget[u],
            unit_skirm[u] != 0,
            &mut mp,
            &mut cost,
            &mut prev,
        );
        for i in 0..h {
            if mp[i] >= 0 && i != s && occupied[i] == 0 {
                rows[u * h + i] = 1;
            }
        }
    }
    Ok(rows)
}

/// The move and attack rows in token space from landable rows, the
/// semantics of `_build_legality_masks`: a move row is the landable
/// row; an enemy token is attackable when its hex touches the unit's own,
/// as in the engine, where a unit attacks from where it stands
/// (`battle_context` disables a weapon out of range, docs/wesnoth_rules.md
/// "Attack must be from an adjacent hex"). Until phase 40 an enemy next
/// to a landable hex was attackable too, and the simulator chose the hex
/// to attack from; the user removed that on 2026-11-24 (principle 3). Units
/// with `unit_hexidx` < 0 get empty rows. `tok_of_hex[i]` maps a map hex to
/// its token slot or -1 (the full board or the relevant subset).
///
/// Every non-negative `tok_of_hex` entry must be < `ht`. The caller
/// builds the two from the same hex-position list, so the invariant
/// holds by construction today; it is checked anyway because breaking
/// it does NOT fail loudly. `row[u * ht + tok]` with `tok >= ht` still
/// lands inside the buffer for every unit but the last, so the write
/// silently sets a bit in the NEXT unit's row — a legality row that
/// looks like a model error, not like a kernel bug. Only the last
/// unit's overflow leaves the buffer and panics (CLAUDE.md: failures
/// are visible). One O(H) pass, negligible beside the Dijkstra.
#[allow(clippy::too_many_arguments)]
fn rows_from_landable(
    landable: &[u8],
    nbrs: &[i64],
    tok_of_hex: &[i64],
    unit_hexidx: &[i64],
    unit_can_move: &[u8],
    unit_can_attack: &[u8],
    enemy_hexids: &[i64],
    ht: usize,
) -> PyResult<(Vec<u8>, Vec<u8>)> {
    let h = tok_of_hex.len();
    let un = unit_hexidx.len();
    check_lengths(
        &[
            ("landable", landable.len(), un * h),
            ("nbrs", nbrs.len(), h * 6),
            ("unit_can_move", unit_can_move.len(), un),
            ("unit_can_attack", unit_can_attack.len(), un),
        ],
        || format!("{h} hexes from tok_of_hex, {un} units from unit_hexidx"),
    )?;
    if let Some(&t) = tok_of_hex.iter().find(|&&t| t >= 0 && t as usize >= ht) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "token index out of range for the row width: tok_of_hex holds {t}, the row width is {ht}"
        )));
    }
    let mut move_rows = vec![0u8; un * ht];
    let mut attack_rows = vec![0u8; un * ht];
    let mut is_enemy = vec![false; h];
    for &e in enemy_hexids {
        if e >= 0 && (e as usize) < h {
            is_enemy[e as usize] = true;
        }
    }
    for u in 0..un {
        let s = unit_hexidx[u];
        if s < 0 {
            continue;
        }
        let s = s as usize;
        if s >= h {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unit {u}'s hex index {s} is out of range for {h} hexes"
            )));
        }
        let row = &landable[u * h..(u + 1) * h];
        if unit_can_move[u] != 0 {
            for i in 0..h {
                if row[i] != 0 {
                    let tok = tok_of_hex[i];
                    if tok >= 0 {
                        move_rows[u * ht + tok as usize] = 1;
                    }
                }
            }
        }
        if unit_can_attack[u] != 0 {
            for &n in &nbrs[s * 6..s * 6 + 6] {
                if n < 0 || n as usize >= h || !is_enemy[n as usize] {
                    continue;
                }
                let tok = tok_of_hex[n as usize];
                if tok >= 0 {
                    attack_rows[u * ht + tok as usize] = 1;
                }
            }
        }
    }
    Ok((move_rows, attack_rows))
}

/// `landable_rows` for Python: [UN*H] u8 in map space.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn reach_rows<'py>(
    py: Python<'py>,
    nbrs: PyReadonlyArray1<'py, i64>,
    type_mcost: PyReadonlyArray1<'py, i64>,
    type_dsub: PyReadonlyArray1<'py, i64>,
    unit_hexidx: PyReadonlyArray1<'py, i64>,
    unit_type: PyReadonlyArray1<'py, i64>,
    unit_budget: PyReadonlyArray1<'py, i64>,
    unit_skirm: PyReadonlyArray1<'py, u8>,
    unit_can_move: PyReadonlyArray1<'py, u8>,
    zoc: PyReadonlyArray1<'py, u8>,
    enemy: PyReadonlyArray1<'py, u8>,
    ally: PyReadonlyArray1<'py, u8>,
    occupied: PyReadonlyArray1<'py, u8>,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let rows = landable_rows(
        nbrs.as_slice()?,
        type_mcost.as_slice()?,
        type_dsub.as_slice()?,
        unit_hexidx.as_slice()?,
        unit_type.as_slice()?,
        unit_budget.as_slice()?,
        unit_skirm.as_slice()?,
        unit_can_move.as_slice()?,
        zoc.as_slice()?,
        enemy.as_slice()?,
        ally.as_slice()?,
        occupied.as_slice()?,
    )?;
    Ok(rows.into_pyarray(py))
}

/// `rows_from_landable` for Python: (move_rows, attack_rows) as
/// [UN*HT] u8 in token space.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn rows_from_reach<'py>(
    py: Python<'py>,
    landable: PyReadonlyArray1<'py, u8>,
    nbrs: PyReadonlyArray1<'py, i64>,
    tok_of_hex: PyReadonlyArray1<'py, i64>,
    unit_hexidx: PyReadonlyArray1<'py, i64>,
    unit_can_move: PyReadonlyArray1<'py, u8>,
    unit_can_attack: PyReadonlyArray1<'py, u8>,
    enemy_hexids: PyReadonlyArray1<'py, i64>,
    ht: usize,
) -> PyResult<(Bound<'py, PyArray1<u8>>, Bound<'py, PyArray1<u8>>)> {
    let (m, a) = rows_from_landable(
        landable.as_slice()?,
        nbrs.as_slice()?,
        tok_of_hex.as_slice()?,
        unit_hexidx.as_slice()?,
        unit_can_move.as_slice()?,
        unit_can_attack.as_slice()?,
        enemy_hexids.as_slice()?,
        ht,
    )?;
    Ok((m.into_pyarray(py), a.into_pyarray(py)))
}

/// Phase 2: per-STATE move/attack row enumeration in one call, all
/// acting units at once (the marshaling-amortizing boundary the
/// phase-1 measurement demanded): `landable_rows` then
/// `rows_from_landable`. Map space = gs.map.hexes ordering (H hexes);
/// token space = the encoder's hex-token ordering (HT slots).
///
/// Per unit slot u (of UN): unit_hexidx[u] (map hex, -1 = not
/// acting), unit_type[u] (row into the [T*H] per-type terrain
/// stacks), unit_budget / unit_skirm / unit_can_move /
/// unit_can_attack. Semantics mirror _build_legality_masks exactly
/// (tests/test_rust_enumerate.py).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn enumerate_moves<'py>(
    py: Python<'py>,
    nbrs: PyReadonlyArray1<'py, i64>,
    tok_of_hex: PyReadonlyArray1<'py, i64>,
    type_mcost: PyReadonlyArray1<'py, i64>,
    type_dsub: PyReadonlyArray1<'py, i64>,
    unit_hexidx: PyReadonlyArray1<'py, i64>,
    unit_type: PyReadonlyArray1<'py, i64>,
    unit_budget: PyReadonlyArray1<'py, i64>,
    unit_skirm: PyReadonlyArray1<'py, u8>,
    unit_can_move: PyReadonlyArray1<'py, u8>,
    unit_can_attack: PyReadonlyArray1<'py, u8>,
    zoc: PyReadonlyArray1<'py, u8>,
    enemy: PyReadonlyArray1<'py, u8>,
    ally: PyReadonlyArray1<'py, u8>,
    occupied: PyReadonlyArray1<'py, u8>,
    enemy_hexids: PyReadonlyArray1<'py, i64>,
    ht: usize,
) -> PyResult<(Bound<'py, PyArray1<u8>>, Bound<'py, PyArray1<u8>>)> {
    let nbrs = nbrs.as_slice()?;
    let tok_of_hex = tok_of_hex.as_slice()?;
    let unit_hexidx = unit_hexidx.as_slice()?;
    let unit_can_move = unit_can_move.as_slice()?;
    let unit_can_attack = unit_can_attack.as_slice()?;
    let zoc = zoc.as_slice()?;
    check_lengths(&[("zoc", zoc.len(), tok_of_hex.len())], || {
        format!("{} hexes from tok_of_hex", tok_of_hex.len())
    })?;
    let rows = landable_rows(
        nbrs,
        type_mcost.as_slice()?,
        type_dsub.as_slice()?,
        unit_hexidx,
        unit_type.as_slice()?,
        unit_budget.as_slice()?,
        unit_skirm.as_slice()?,
        unit_can_move,
        zoc,
        enemy.as_slice()?,
        ally.as_slice()?,
        occupied.as_slice()?,
    )?;
    let (m, a) = rows_from_landable(
        &rows,
        nbrs,
        tok_of_hex,
        unit_hexidx,
        unit_can_move,
        unit_can_attack,
        enemy_hexids.as_slice()?,
        ht,
    )?;
    Ok((m.into_pyarray(py), a.into_pyarray(py)))
}

#[pymodule]
fn wesnoth_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(unit_reach_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(enumerate_moves, m)?)?;
    m.add_function(wrap_pyfunction!(reach_rows, m)?)?;
    m.add_function(wrap_pyfunction!(rows_from_reach, m)?)?;
    m.add_function(wrap_pyfunction!(encode::encode_raw_streams, m)?)?;
    m.add_function(wrap_pyfunction!(observe::observe_side, m)?)?;
    m.add_function(wrap_pyfunction!(combat::resolve_attack, m)?)?;
    m.add_function(wrap_pyfunction!(combat::random_int, m)?)?;
    m.add_class::<core::GameCore>()?;
    m.add_class::<serve_stage::ServeRequests>()?;
    m.add_class::<serve_stage::MemoryTable>()?;
    m.add_class::<core_view::ViewCache>()?;
    m.add_function(wrap_pyfunction!(db::load_databases, m)?)?;
    m.add_function(wrap_pyfunction!(db::databases_loaded, m)?)?;
    m.add_function(wrap_pyfunction!(db::fallback_type_counts, m)?)?;
    m.add_function(wrap_pyfunction!(core_parity::parity_layout, m)?)?;
    m.add_function(wrap_pyfunction!(terrain::terrain_mvt_cost, m)?)?;
    m.add_function(wrap_pyfunction!(terrain::terrain_def_pct, m)?)?;
    m.add_function(wrap_pyfunction!(terrain::terrain_facts, m)?)?;
    m.add_function(wrap_pyfunction!(units::build_unit_fields, m)?)?;
    m.add_function(wrap_pyfunction!(units::build_recruit_fields, m)?)?;
    m.add_function(wrap_pyfunction!(units::build_corpse_fields, m)?)?;
    m.add_function(wrap_pyfunction!(units::roll_type_traits, m)?)?;
    m.add_function(wrap_pyfunction!(units::seed_int, m)?)?;
    m.add_function(wrap_pyfunction!(effects::apply_effect_fields, m)?)?;
    m.add_function(wrap_pyfunction!(effects::drain_warnings, m)?)?;
    m.add_function(wrap_pyfunction!(events::unmodelled_action_counts, m)?)?;
    m.add_function(wrap_pyfunction!(events::reset_unmodelled_actions, m)?)?;
    // 9: rows_from_landable rejects a token index >= the row width
    // instead of writing it into the next unit's row.
    // 10: nightstalk's cover reads the illuminated time of day; the
    // map's cover flags are named hides_ambush / hides_concealment /
    // hides_submerge.
    // 12: vision follows the engine (docs/wesnoth_rules.md "Vision and
    // fog"): observe_side takes the side's seen hexes instead of
    // drawing a disc, and GameCore tracks each side's cleared hexes.
    // 13: apply_init_side hides the side's revealed hiders again after
    // turn 1; refresh_uncovered is gone.
    // 14: apply_init_side pays a declared 0 village gold or support as 0.
    // 15: GameCore.encode_streams reads the other player's side as the
    // enemy and refuses a side that is not a player's.
    // 16: GameCore wraps a negative start slot into the cycle and its
    // invariant check compares each side's village count with the owner
    // map; observe_side gives a scenery unit the zone of control its flag
    // says; a length error names the array and both lengths;
    // rows_from_reach and enumerate_moves take no move-rejection row, and
    // GameCore keeps the recruit rejections only (set_recruit_rejected,
    // recruit_rejected_hexes).
    // 17: a time area's slot ignores the board's start slot (its cycle
    // arrives phased to turn 1).
    // 18: the unit and terrain databases load into the extension
    // (load_databases); GameCore resolves the terrain facts and the
    // movement classes from the hexes' terrain codes, registers unit
    // types itself, and keeps each unit's underscore attributes in its
    // record.
    // 19: the core builds units itself: recruits with their trait roll,
    // plague corpses, advancement (the choice queue, pick-advance, AMLA,
    // traits and [object] effects re-applied), feeding; apply_recruit and
    // apply_pickadvance; apply_attack finishes its fed kills, advancements
    // and corpses. The builders and the [effect] applier are exposed for
    // the differential tests.
    // 20: the core runs the scenario's events (events.rs): setup_scenario
    // or load_events, the turn events fired inside apply_init_side and
    // apply_end_turn, terrain changes and time areas on its own copy of
    // the map; heal_events, terrain_log, time_areas_export and
    // geometry_export feed the Python view.
    // 21: GameCore.encode_streams takes terrain_multi_hot (the hex terrain
    // stream as each hex's terrain set).
    // 22: GameCore computes the defender's weapon choice, an attack's exact
    // outcome distribution with its advancement branches, and a fight's
    // statistics (counter_weapon_choice, attack_outcomes, fight_stats;
    // outcomes.rs), a unit's single-turn reach, a side's reach context and
    // the units a side sees (unit_reach, side_context, visible_ids).
    // 23: GameCore keeps, per player side, the units it saw since its last
    // end_turn and the unit types it has seen (core_sight.rs:
    // sightings_export, seen_types and their setters), and
    // encode_streams builds the parity observation under
    // observation_parity (core_parity.rs, parity_layout) and the relevant
    // set version 2 under relevant_set_version (relevant_positions);
    // encode_raw_streams refuses the flag; a unit type the database lacks
    // is counted and warned about (fallback_type_counts).
    // 24: delayed shroud updates (core_shroud.rs): apply_auto_shroud,
    // apply_update_shroud, shroud_state_export and set_shroud_state; a
    // delaying side's moves and recruits clear fog at the next commit,
    // its advancements clear none.
    // 25: the Plan Unit Advance modification's undo blocks (the first move of
    // each side turn, apply_menu_item) commit a delaying side's vision; an
    // attack aborted before its draw commits too. shroud_state_export and
    // set_shroud_state carry the modification's two flags.
    // 26: a unit that leaves the board where a side does not see its hex
    // stays in that side's sighting record until its end_turn
    // (sightings_gone_export, set_sightings_gone); a hex's parity time of
    // day is the interface's (the area's on a fogged hex, lit by every
    // unit on a seen one); apply_move takes the recorded route's hex after
    // the stop (`next`), whose enemy blocked the move.
    // 27: a watcher records a mover that leaves its view on the hex it was
    // seen entering; a side records what a fight its unit defended showed
    // it before the fight refogs it.
    // 28: a fight refogs the defender's side before either unit advances;
    // an aborted attack notes what its commit shows; the units the scenario
    // placed are not seen types (set_scenario_unit_ids, scenario_unit_ids);
    // a mover that teleports out of view was last seen where it left.
    // 29: the sighting record follows the display with move animations off
    // (user ruling 2026-10-01): no sighting along a move's route.
    // 32: encode_streams builds the decision's packed legality masks beside
    // the encoding when given the recruit costs (core_masks.rs), and the
    // module declares the mask layout's constants (mask_layout);
    // GameCore.units_view builds the Python view's units (core_view.rs).
    // 33: the long calls a worker's decision makes (encode_streams,
    // apply_move, apply_recruit, apply_init_side, apply_end_turn,
    // unit_reach, side_context, observe) compute without the GIL, so the
    // other game threads of a worker run meanwhile.
    // 34: the inference server's host work per batch (serve_stage.rs):
    // ServeRequests parses the requests in place and writes the embedding
    // stage, the packed trunk's index, the masks with their capacity, the
    // memory states and the replies; MemoryTable keeps the books of the
    // memory states the server holds between decisions; ViewCache keeps
    // the simulator's live view from one refresh to the next (core_view.rs):
    // a unit's object is rebuilt only when its record changed, the fog
    // record only when it changed.
    // 35: encode_streams builds a recorded command's label in the
    // encoding's basis beside the encoding (`label`, core_label.rs); the
    // module carries the hash of the source it was built from
    // (`__source_hash__`, build.rs).
    // 36: the inference server's masks carry no hand-set prior biases
    // (ServeRequests.fill_masks).
    // 37: the inference server's requests carry no end_turn bias, and its
    // masks no actor bias field (ServeRequests.fill_masks).
    // 38: the inference server's replies carry four head outputs (value,
    // value_logits, cliffness, moves_left; ServeRequests.replies).
    // 39: a unit that leaves the board leaves the uncovered list
    // (`keep_removed_uncovered` keeps the earlier list for game records of
    // format 4 and earlier).
    // 40: an attack row holds the attackable enemies on the hexes that
    // touch the unit's own, no longer those next to a hex it can land on
    // (rows_from_landable); encode_streams takes `unit_row_version`, whose
    // 2 adds the sidebar's facts and the attack dialog's lines to the unit
    // and recruit rows (core_parity.rs; parity_layout names the widths).
    // 41: under `sighting_stops` a player's move under fog stops where it
    // brings an enemy into view (core_move.rs `walk_move_path`); off by
    // default, the simulator sets it.
    // 42: under `ask_advance` a player's unit that levels up on its own
    // side's turn with several types to become waits for the side's choice
    // (`pending_advance`, apply_advance); while it waits the recruit rows
    // and the masks hold its options. Off by default, the simulator sets it.
    // 43: a unit that advances gains the must-have traits of its new type
    // that it lacks, as in the engine (`advance_to`;
    // `advance_without_musthave` keeps the earlier rule for game records of
    // format 8 and earlier).
    // 44: `unit_row_version` 3 adds a column that marks an advancement
    // option, and while a unit waits for its side's choice its options are
    // rows of the unit as it would become (core_parity.rs
    // `advancement_rows`; parity_layout names the width).
    // 45: `unit_row_version` 5 adds the marks of reach to the hex and unit
    // rows (core_reach.rs; parity_layout names the widths).
    m.add("__phase__", 45)?;
    m.add("__source_hash__", env!("WESNOTH_CORE_SOURCE_HASH"))?;
    m.add("mask_layout", (core_masks::UNIT_ACTION_TYPES, core_masks::TYPE_ATTACK, core_masks::TYPE_MOVE,
                          core_masks::MAX_ATTACKS))?;
    Ok(())
}
