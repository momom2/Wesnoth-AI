"""What the calibration reading reads at one time step of the probe pass.

The pass is k1_pair.py's (the teaching's probe through k1_read's
`ReadPass`); at every time step its hook hands over the step's padded
output `out` (float32, one row per position, rows 0..n-1), the staged batch
and the pass's own log probability `lp` of each logged action. From them,
for each decision:

- The network's joint legal law, three ways.
  - (a) The sampler's own. `batched_priors` (wesnoth_ai/server_priors.py:414)
    gives the compact legal list with its joint priors, the very arrays the
    raw player picks on behind the inference server
    (`RawPolicyPlayer._select_compact`, tools/raw_player.py:141-155): float64
    products of the factors' float32 softmaxes, in the reference order
    (server_priors.py:291-295, 357-363, 403). At temperature T the player
    draws from prior ** (1 / T), normalized over the whole joint list
    (`pick_index`, raw_player.py:66-76): the temperature tempers the joint
    law, not each factor. Its law is read here by handing `pick_index` a
    stand-in generator that keeps the probabilities it is given, and its log
    is computed by the same lines (`sampler_log_law`).
  - (b) The joint law from the factors' log laws (k1_pair's `laws_of`),
    every mask-legal (actor, type, target, weapon) entry in the same order,
    tempered as q ** (1 / tau) / Z with Z summed exactly over the entries.
    The same family as (a), computed in the log domain: a check on (a).
  - (c) Each factor's conditional law tempered on its own (each head's
    masked logits divided by tau): not what any raw:tT decode does, kept as
    a second form.
- The greedy decodes, as the raw player decodes: `_choose` shifts the priors
  by the end_turn offset (`shift_end_turn_prior`, raw_player.py:44-63, 157-161)
  and `pick_index` at temperature 0 takes the first largest prior in the
  list's order (`priors.argmax()`, raw_player.py:70-71). raw:t0 is offset 0;
  the reference's raw:t0+eo-1.5 is offset -1.5 (configs/reference_player.json).
  Each decode's margin, the gap between its two largest log priors, is
  kept (`margin`, `margin_eo`), and its ties are counted.
- Forms (a) and (b) held against each other on the grid at each decision
  whose compact list and joint layout hold as many entries (c1_post.py's
  `ab_gaps`): the tempered log probability of the logged action and the
  tempered law's entropy, each a registered bar.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import k1_pair as P
import tools.raw_player as RP
from c1_calc import GRID
from c1_post import Checks, ab_gaps
from wesnoth_ai.model_output import MAX_ATTACKS
from wesnoth_ai.own_loss import _log_softmax_masked
from wesnoth_ai.server_priors import (_SLOT_END, _SLOT_RECRUIT, _SLOT_UNIT, KIND_ATTACK, KIND_END_TURN, KIND_MOVE,
                                      KIND_RECRUIT, _legal_capacity, batched_priors)

# `pick_index`'s floor on a prior before its log (tools/raw_player.py:72).
PRIOR_FLOOR = 1e-300
# A greedy margin under this many nats is counted as a near tie (prereg.md, "Sanity": recorded, not failing).
NEAR_TIE = 1e-6
# The target-law key of each kind in `laws_of`'s output.
TARGET_LAW = {KIND_ATTACK: "attack", KIND_MOVE: "move", KIND_RECRUIT: "recruit"}


class _Keep:
    """Stands in for the generator `pick_index` draws with: keeps the law
    it is handed and picks index 0."""

    def __init__(self):
        self.p: Optional[np.ndarray] = None

    def choice(self, n, p=None):
        self.p = np.asarray(p, dtype=np.float64)
        return 0


def sampler_law(priors: np.ndarray, tau: float) -> np.ndarray:
    """The probabilities `pick_index(priors, tau, rng)` draws from, taken
    from the call itself."""
    keep = _Keep()
    RP.pick_index(priors, tau, keep)
    return keep.p


def sampler_log_law(priors: np.ndarray, tau: float) -> np.ndarray:
    """The log of that law by `pick_index`'s own lines (raw_player.py:72-75),
    normalized in the log domain so a tiny probability keeps its log."""
    logp = np.log(np.maximum(priors, PRIOR_FLOOR)) / tau
    logp -= logp.max()
    return logp - np.log(np.exp(logp).sum())


def greedy(priors: np.ndarray, is_end: np.ndarray, offset: float) -> int:
    """`RawPolicyPlayer._choose` at temperature 0 (raw_player.py:157-161)."""
    return RP.pick_index(RP.shift_end_turn_prior(priors, is_end, offset), 0.0, None)


def top_gap(priors: np.ndarray, c: Checks, name: str) -> Optional[float]:
    """The gap between the two largest log priors, the greedy decode's
    margin (None with one entry); exact ties (0) and near ones (under
    NEAR_TIE) counted as `<name>_exact_ties` and `<name>_near_ties`."""
    if len(priors) < 2:
        return None
    top = np.partition(np.log(np.maximum(priors, PRIOR_FLOOR)), -2)[-2:]
    gap = float(top.max() - top.min())
    if gap == 0.0:
        c.count(f"{name}_exact_ties")
    elif gap < NEAR_TIE:
        c.count(f"{name}_near_ties")
    return gap


def temper(L: Dict[str, torch.Tensor], tau: float) -> Dict[str, torch.Tensor]:
    """Form (c): each factor's law tempered on its own. A masked log law
    divided by tau and normalized again over the same entries is the
    factor's logits divided by tau, masked and normalized."""
    out = dict(L)
    for k in P.KEYS:
        out[k] = _log_softmax_masked(L[k] / tau, L[k + "_ok"])
    return out


def joint_flat(L: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Form (b): ([n, F] float64 joint log law, -inf where illegal; [n, F]
    legal) over every (actor, type, target, weapon), F = A (H W + 2 H + 1),
    laid out as priors_outputs lays its flat legal list
    (server_priors.py:357-363): per actor, its attacks hex-major with the
    weapon inner, its moves, its recruits, its end_turn."""
    n, A = L["actor"].shape
    H, W = L["weapon"].shape[2], L["weapon"].shape[3]
    slot = L["slot"]
    unit = (slot == _SLOT_UNIT) & L["actor_ok"]
    la = L["actor"].double()
    lt = L["type"].double()
    att = (la + lt[:, :, KIND_ATTACK])[:, :, None, None] + L["attack"].double()[:, :, :, None] + L["weapon"].double()
    att_ok = (unit & L["type_ok"][:, :, KIND_ATTACK])[:, :, None, None] & L["weapon_ok"]
    mv = (la + lt[:, :, KIND_MOVE])[:, :, None] + L["move"].double()
    mv_ok = (unit & L["type_ok"][:, :, KIND_MOVE])[:, :, None] & L["move_ok"]
    rc = la[:, :, None] + L["recruit"].double()
    rc_ok = ((slot == _SLOT_RECRUIT) & L["actor_ok"])[:, :, None] & L["recruit_ok"]
    en_ok = ((slot == _SLOT_END) & L["actor_ok"])[:, :, None]
    vals = torch.cat([att.reshape(n, A, H * W), mv, rc, la[:, :, None]], dim=2).reshape(n, -1)
    ok = torch.cat([att_ok.reshape(n, A, H * W), mv_ok, rc_ok, en_ok], dim=2).reshape(n, -1)
    return torch.where(ok, vals, torch.full_like(vals, float("-inf"))), ok


def flat_index(action: Tuple[int, int, int, int], H: int, W: int) -> int:
    """The place of (actor, kind, target, weapon) in `joint_flat`'s layout."""
    a, kind, t, w = (int(x) for x in action)
    per = H * W + 2 * H + 1
    if kind == KIND_ATTACK:
        return a * per + t * W + w
    if kind == KIND_MOVE:
        return a * per + H * W + t
    if kind == KIND_RECRUIT:
        return a * per + H * W + H + t
    return a * per + H * W + 2 * H


def flat_action(i: int, H: int, W: int) -> List[int]:
    """`flat_index`'s inverse, the key as the records write it (target -1
    for end_turn, weapon -1 unless an attack)."""
    per = H * W + 2 * H + 1
    a, r = divmod(int(i), per)
    if r < H * W:
        return [a, KIND_ATTACK, r // W, r % W]
    if r < H * W + H:
        return [a, KIND_MOVE, r - H * W, -1]
    if r < H * W + 2 * H:
        return [a, KIND_RECRUIT, r - H * W - H, -1]
    return [a, KIND_END_TURN, -1, -1]


class StepReader:
    """The pass's hook (k1_pair's `run_pass` calls it at every time step):
    each decision's readings, keyed (game, side, decision index), and the
    vectors the summary's temperature search reads. A group read again after
    the guard closed overwrites its decisions' entries."""

    def __init__(self, eo: float, player_h: Dict[str, List[float]]):
        self.eo = float(eo)
        self.player_h = player_h                      # game -> each logged decision's law entropy (the records)
        self.rows: Dict[tuple, Dict] = {}
        self.vec_a: Dict[tuple, Tuple[np.ndarray, int]] = {}
        self.vec_b: Dict[tuple, Tuple[np.ndarray, int]] = {}
        self.path_c: Dict[tuple, List[Optional[Tuple[np.ndarray, int]]]] = {}
        self.by_group: Dict[int, Checks] = {}         # a group read again starts its checks again
        self.checks = Checks()

    def merged(self) -> Checks:
        """The checks over every group's last reading."""
        out = Checks()
        for g in self.by_group.values():
            for name, v in g.worst.items():
                out.at_most(name, v)
            for name, n in g.counts.items():
                out.count(name, n)
        return out

    def __call__(self, k, t, p, out, batch, lp):
        if t == 0 or k not in self.by_group:
            self.by_group[k] = Checks()
        c = self.checks = self.by_group[k]
        positions, ids = p.positions_now, p.ids_now
        L = P.laws_of(out, batch.views, batch.rows)
        lf = P.logged_logp(L, batch)
        c.at_most("logp_factors_vs_pass", (lf - lp).abs().max())
        c.at_most("mass_factors", (P.mass(L) - 1.0).abs().max())
        lp64 = lp.double()

        # (a) the sampler's compact list and priors
        compacts = batched_priors(out, [x.masks for x in positions])

        # (b) the joint law from the factors: every mask-legal entry, then the grid on each row's legal entries
        H, W = L["weapon"].shape[2], L["weapon"].shape[3]
        flat, ok = joint_flat(L)
        laws_b = [self._joint(flat[b], ok[b], flat_index(x.action, H, W), H, W) for b, x in enumerate(positions)]
        lq_b_check = torch.tensor([r["lq_b"][0] if r else float("nan") for r in laws_b], dtype=torch.float64)
        c.at_most("logp_b1_vs_pass", (lq_b_check - lp64).abs().max())

        # (c) each factor tempered on its own, on the grid
        lq_c, h_c = [], []
        for tau in GRID:
            Lt = L if tau == 1.0 else temper(L, tau)
            lq_c.append(P.logged_logp(Lt, batch).double())
            h_c.append(-P.chain(Lt, None).double())
            c.at_most("mass_c_tau", (P.mass(Lt) - 1.0).abs().max())

        lq_c_rows = torch.stack(lq_c, dim=1).tolist()
        h_c_rows = torch.stack(h_c, dim=1).tolist()
        for b, (x, key) in enumerate(zip(positions, ids)):
            row = self._decision(b, x, key, compacts[b], float(lp64[b]))
            jb = laws_b[b]
            row.update(lq_b=jb["lq_b"] if jb else [None] * len(GRID), H_b=jb["H_b"] if jb else [None] * len(GRID),
                       lq_c=lq_c_rows[b], H_c=h_c_rows[b], n_flat=jb["n"] if jb else None)
            ab_gaps(row, c)
            if jb:
                if jb["greedy"] != row["greedy"]:
                    c.count("greedy_a_vs_b_differ")
                self.vec_b[key] = (jb["vals"].astype(np.float32), jb["place"])
            self.path_c[key] = self._path(L, b, x.action, float(lf[b]))
            self.rows[key] = row

    def _joint(self, flat: torch.Tensor, ok: torch.Tensor, at: int, H: int, W: int) -> Optional[Dict]:
        """Form (b) at one decision: its legal entries' joint log law (in
        the layout's order), the logged entry's place, the grid's log q and
        entropy, and the first largest entry as an action; None (counted)
        when the logged action is not among the legal entries."""
        c = self.checks
        legal = ok.nonzero().squeeze(1)
        hit = (legal == at).nonzero()
        if len(hit) != 1:
            c.count("logged_not_legal_flat")
            return None
        v = flat[legal].numpy()
        place = int(hit[0, 0])
        m = v.max()
        c.at_most("mass_b_raw", abs(np.exp(v - m).sum() * np.exp(m) - 1.0))
        lq, ent = [], []
        for tau in GRID:
            z = v / tau
            zm = z.max()
            lse = zm + np.log(np.exp(z - zm).sum())
            q = np.exp(z - lse)
            c.at_most("mass_b_tau", abs(q.sum() - 1.0))
            lq.append(float(z[place] - lse))
            ent.append(float(-(q * (z - lse)).sum()))
        return {"vals": v, "place": place, "lq_b": lq, "H_b": ent, "n": int(len(v)),
                "greedy": flat_action(int(legal[int(np.argmax(v))]), H, W)}

    def _decision(self, b: int, x, key: tuple, cmp, lp: float) -> Dict:
        """Form (a), the greedy decodes and the counts at one decision."""
        c = self.checks
        a, kind, t, w = (int(v) for v in x.action)
        pri = np.asarray(cmp.prior, dtype=np.float64)
        kinds = np.asarray(cmp.kind)
        is_end = kinds == KIND_END_TURN
        hit = np.nonzero((np.asarray(cmp.actor) == a) & (kinds == kind) & (np.asarray(cmp.target) == t)
                         & (np.asarray(cmp.weapon) == w))[0]
        c.at_most("mass_a_raw", abs(pri.sum() - 1.0))
        lq_a, h_a = [], []
        place = int(hit[0]) if len(hit) == 1 else None
        if place is None:
            c.count("logged_not_in_compact")
        for tau in GRID:
            logq = sampler_log_law(pri, tau)
            law = sampler_law(pri, tau)
            c.at_most("mass_a_tau", abs(law.sum() - 1.0))
            if place is not None and law[place] > 1e-250:
                c.at_most("sampler_law_vs_its_log", abs(np.log(law[place]) - logq[place]))
            lq_a.append(float(logq[place]) if place is not None else None)
            h_a.append(float(-(np.exp(logq) * logq).sum()))
        if place is not None:
            # A softmax's product and a log-softmax's sum round differently: about the logit gap times
            # float32's 6e-8 each, so the bar on this one is relative (prereg.md, "Sanity").
            c.at_most("logp_a1_vs_pass", abs(lq_a[0] - lp))
            c.at_most("logp_a1_vs_pass_rel", abs(lq_a[0] - lp) / max(1.0, abs(lp)))
            self.vec_a[key] = (np.log(np.maximum(pri, PRIOR_FLOOR)), place)
        g0 = greedy(pri, is_end, 0.0)
        ge = greedy(pri, is_end, self.eo)
        if g0 != ge:
            c.count("eo_changes_greedy")
        margin = top_gap(pri, c, "greedy")
        margin_eo = top_gap(RP.shift_end_turn_prior(pri, is_end, self.eo), c, "greedy_eo")
        ident = [a, kind, t, w]
        gk = self._key(cmp, g0)
        gek = self._key(cmp, ge)
        n_mask = _legal_capacity(x.masks, MAX_ATTACKS)
        if len(pri) != n_mask:
            c.count("compact_vs_mask_count_differ")
        game, _, index = key
        return {"kind": kind, "logged": ident, "logp": float(x.logp), "d": float(x.logp) - lp,
                "lq_a": lq_a, "H_a": h_a, "greedy": gk, "greedy_eq": int(gk == ident),
                "q_greedy": float(pri[g0] / pri.sum()), "margin": margin, "margin_eo": margin_eo,
                "greedy_eo": gek, "greedy_eo_eq": int(gek == ident), "q_greedy_eo": float(pri[ge] / pri.sum()),
                "n_compact": int(len(pri)), "n_mask": int(n_mask),
                "H_player": float(self.player_h[game][index])}

    @staticmethod
    def _key(cmp, i: int) -> List[int]:
        return [int(cmp.actor[i]), int(cmp.kind[i]), int(cmp.target[i]), int(cmp.weapon[i])]

    def _path(self, L: Dict[str, torch.Tensor], b: int, action, lf: float) -> List[Optional[Tuple[np.ndarray, int]]]:
        """Form (c)'s rows for the summary's search: the logged action's
        actor, type, target and weapon laws over their legal entries, each
        with the logged entry's place (None where the kind has no such
        factor)."""
        a, kind, t, w = (int(v) for v in action)

        def part(law: torch.Tensor, legal: torch.Tensor, at: int) -> Tuple[np.ndarray, int]:
            if not bool(legal[at]):
                self.checks.count("logged_factor_not_legal")
            return law[legal].double().numpy(), int(legal[:at].sum())

        parts: List[Optional[Tuple[np.ndarray, int]]] = [part(L["actor"][b], L["actor_ok"][b], a), None, None, None]
        if kind in (KIND_ATTACK, KIND_MOVE):
            parts[1] = part(L["type"][b, a], L["type_ok"][b, a], kind)
        if kind in TARGET_LAW:
            name = TARGET_LAW[kind]
            parts[2] = part(L[name][b, a], L[name + "_ok"][b, a], t)
        if kind == KIND_ATTACK:
            parts[3] = part(L["weapon"][b, a, t], L["weapon_ok"][b, a, t], w)
        total = sum(v[i] for v, i in (q for q in parts if q is not None))
        self.checks.at_most("logp_c_path_vs_factors", abs(total - lf))
        return parts
