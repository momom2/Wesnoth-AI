"""The exact KL between two networks' joint legal laws at the teaching
probe's decisions: how far two networks disagree on the same positions.

What it reads. Network A is read over the probe (k1_read's pass: the run's
config, games, groups and order, on the CPU in float32), and at every time
step its joint legal law is kept compact (each factor's log law at its
legal entries only, as wesnoth_ai/pg_loss.py's `compact_laws` does). Network
B is then read over the same probe, and at each time step A's law is laid
back on B's masks (the same positions, so the same masks: the counts and an
index checksum are held) and the two laws give, per decision:

- KL(A || B) and KL(B || A), by the chain rule over the factors: the
  actor's KL, plus under each actor's probability its type's and, under
  each type's probability, its target's and, for an attack, its weapon's
  given the target (pg_loss.py's `legal_kl_laws`, with the weapon read at
  each attack target, since these networks' weapon score reads the target:
  model_output.py's `weapon_logits_for`);
- each network's entropy, by the same chain;
- each law's total mass over the enumerated legal actions (1 when the
  factors cover the law's support) and the log probability of the logged
  action from the factors against `action_log_probs`' own (the check that
  the factors are the pass's law).

Beside these, each network's probe readings (teacher_kl ...) come from the
same passes, and the players' logged entropy H from the records. Several
networks B may follow A: each is read in turn against A's kept laws (one
row each in pairs.jsonl, k1_rows/pair_<A>_<B>.json; the record's were
gzipped after the readings, pair_<A>_<B>.json.gz), and a network that
readings.jsonl does not hold yet gets its probe row there in k1_read's form
(the same pass and the same sums).

Run through k1_pair.cmd (Idle priority, 4 threads; it sets K1_REPO and
K1_RUNS, k1_paths.py), under the guard (k1_guard.py) at each checkpoint,
group and time step, from Bash with this folder's absolute path:
    cmd //c '<this folder>\\k1_pair.cmd s1040 s1039 s1024'
    (--game NAME: one probe game only, for a check, rows to checks.jsonl)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import k1_read as R  # noqa: E402  (puts the repository on the path)
import tools.pg_game_pass as GP  # noqa: E402
from k1_guard import Interrupted, wait_clear  # noqa: E402
from tools.pg_game_pass import GamePassConfig  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import read_record  # noqa: E402
from wesnoth_ai.model_output import reads_target, weapon_slots  # noqa: E402
from wesnoth_ai.own_loss import _log_softmax_masked  # noqa: E402
from wesnoth_ai.pg_records import decisions_of  # noqa: E402
from wesnoth_ai.server_priors import (_SLOT_END, _SLOT_RECRUIT, _SLOT_UNIT, KIND_ATTACK, KIND_END_TURN,  # noqa: E402
                                      KIND_MOVE, KIND_RECRUIT, _unpack_bits)

log = logging.getLogger("k1_pair")
KEYS = ("actor", "type", "attack", "move", "recruit", "weapon")

# The pass calls `action_log_probs` once a time step with the step's padded output and staged batch; the hook
# sees both. Patched in this process only.
_ORIGINAL = GP.action_log_probs
HOOK = [None]


def _patched(out, batch):
    lp = _ORIGINAL(out, batch)
    if HOOK[0] is not None:
        HOOK[0](out, batch, lp)
    return lp


GP.action_log_probs = _patched


def laws_of(padded, views: Dict[str, torch.Tensor], rows: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Each factor's masked log law and its mask over the rows: actor
    [n, A], type [n, A, T], the attack, move and recruit targets [n, A, H],
    the weapon given actor and attack target [n, A, H, W]; and the slot
    kinds."""
    H = padded.target_logits.shape[2]
    W = weapon_slots(padded)
    actor_ok = views["actor_mask"] != 0
    type_ok = views["type_valid"] != 0
    attack_ok = _unpack_bits(views["attack_bits"], H)
    move_ok = _unpack_bits(views["move_bits"], H)
    recruit_ok = _unpack_bits(views["union_bits"], H)
    w_ok = torch.arange(W, device=actor_ok.device).view(1, 1, W) < views["n_attacks"].long().unsqueeze(2)
    if reads_target(padded):
        q = padded.weapon_q.float()[rows]                                   # [n, A, W, R]
        k = padded.weapon_k.float()[rows]                                   # [n, H, R]
        weapon = (padded.weapon_actor_logits.float()[rows].unsqueeze(2)
                  + torch.einsum("nawr,nhr->nahw", q, k) / (k.shape[-1] ** 0.5))
    else:
        weapon = padded.weapon_logits.float()[rows].unsqueeze(2).expand(-1, -1, H, -1)
    weapon_ok = attack_ok.unsqueeze(3) & w_ok.unsqueeze(2)
    target = padded.target_logits.float()[rows]
    return {"actor": _log_softmax_masked(padded.actor_logits.float()[rows], actor_ok), "actor_ok": actor_ok,
            "type": _log_softmax_masked(padded.type_logits.float()[rows], type_ok), "type_ok": type_ok,
            "attack": _log_softmax_masked(target, attack_ok), "attack_ok": attack_ok,
            "move": _log_softmax_masked(target, move_ok), "move_ok": move_ok,
            "recruit": _log_softmax_masked(target, recruit_ok), "recruit_ok": recruit_ok,
            "weapon": _log_softmax_masked(weapon, weapon_ok), "weapon_ok": weapon_ok,
            "slot": views["slot_kind"].long()}


def compact(L: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {k: L[k][L[k + "_ok"]].detach().float().clone() for k in KEYS}
    out["check"] = torch.tensor([float(L[k + "_ok"].sum()) for k in KEYS]
                                + [float(L[k + "_ok"].reshape(-1).nonzero().sum()) for k in KEYS],
                                dtype=torch.float64)
    return out


def expand(c: Dict[str, torch.Tensor], like: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """A's compact law laid on B's masks (`like`), which must be A's."""
    mine = compact({**like})["check"]
    if not torch.equal(mine, c["check"]):
        raise RuntimeError(f"the masks differ between the two passes: {c['check'].tolist()} vs {mine.tolist()}")
    out = dict(like)
    for k in KEYS:
        dense = torch.zeros_like(like[k])
        dense[like[k + "_ok"]] = c[k]
        out[k] = dense
    return out


def _p(lp, ok):
    return torch.where(ok, lp.exp(), torch.zeros_like(lp))


def _sum_terms(lp, lq, ok):
    """sum over the last dimension of p * (log p - log q) on the mask (lq
    None: log q = 0, so the sum is minus the entropy)."""
    d = lp if lq is None else lp - lq
    return torch.where(ok, lp.exp() * d, torch.zeros_like(lp)).sum(dim=-1)


def chain(P: Dict, Q: Optional[Dict]) -> torch.Tensor:
    """[n]: sum_x P(x) (log P(x) - log Q(x)) over the joint legal law by the
    chain rule (Q None: log Q = 0, so minus P's entropy)."""
    q = (lambda k: None) if Q is None else (lambda k: Q[k])
    weapon = _sum_terms(P["weapon"], q("weapon"), P["weapon_ok"])                       # [n, A, H]
    attack = (_sum_terms(P["attack"], q("attack"), P["attack_ok"])
              + (_p(P["attack"], P["attack_ok"]) * weapon).sum(dim=-1))                  # [n, A]
    move = _sum_terms(P["move"], q("move"), P["move_ok"])
    pt = _p(P["type"], P["type_ok"])
    unit = (_sum_terms(P["type"], q("type"), P["type_ok"]) + pt[:, :, KIND_ATTACK] * attack
            + pt[:, :, KIND_MOVE] * move)
    recruit = _sum_terms(P["recruit"], q("recruit"), P["recruit_ok"])
    zero = torch.zeros_like(unit)
    per_actor = torch.where(P["slot"] == _SLOT_UNIT, unit, torch.where(P["slot"] == _SLOT_RECRUIT, recruit, zero))
    return _sum_terms(P["actor"], q("actor"), P["actor_ok"]) + (_p(P["actor"], P["actor_ok"]) * per_actor).sum(-1)


def mass(P: Dict) -> torch.Tensor:
    """[n]: the law's total over the enumerated legal actions."""
    w = _p(P["weapon"], P["weapon_ok"]).sum(-1)
    attack = (_p(P["attack"], P["attack_ok"]) * w).sum(-1)
    move = _p(P["move"], P["move_ok"]).sum(-1)
    pt = _p(P["type"], P["type_ok"])
    unit = pt[:, :, KIND_ATTACK] * attack + pt[:, :, KIND_MOVE] * move
    recruit = _p(P["recruit"], P["recruit_ok"]).sum(-1)
    one = torch.ones_like(unit)
    per_actor = torch.where(P["slot"] == _SLOT_UNIT, unit, torch.where(
        P["slot"] == _SLOT_RECRUIT, recruit, torch.where(P["slot"] == _SLOT_END, one, torch.zeros_like(unit))))
    return (_p(P["actor"], P["actor_ok"]) * per_actor).sum(-1)


def logged_logp(P: Dict, batch) -> torch.Tensor:
    """[n]: the log probability of each row's logged action from the
    factors (column 0 of the staged batch)."""
    n = batch.actor.shape[0]
    i = torch.arange(n)
    a, kind, t, w = (batch.actor[:, 0].long(), batch.kind[:, 0].long(), batch.target[:, 0].long(),
                     batch.weapon[:, 0].long())
    tc = t.clamp_min(0)
    lp = P["actor"][i, a]
    lp = lp + torch.where(kind <= KIND_MOVE, P["type"][i, a, kind.clamp(max=KIND_MOVE)], torch.zeros_like(lp))
    target = torch.where(kind == KIND_ATTACK, P["attack"][i, a, tc] + P["weapon"][i, a, tc, w.clamp_min(0)],
                         torch.where(kind == KIND_MOVE, P["move"][i, a, tc],
                                     torch.where(kind == KIND_RECRUIT, P["recruit"][i, a, tc], torch.zeros_like(lp))))
    return lp + torch.where(kind == KIND_END_TURN, torch.zeros_like(lp), target)


class PairPass(R.ReadPass):
    """k1_read's pass, the positions of each time step kept for the hook."""

    def _step(self, positions, mems, w, z, logged):
        self.positions_now = positions
        self.ids_now = [(self._side_of[id(x)].file, self._side_of[id(x)].side, x.index) for x in positions]
        return super()._step(positions, mems, w, z, logged)


def make_pass(net: str, config: Dict, listing: tuple, game: Optional[str]):
    """(the pass over the probe's games, or `game` alone, on `net`; the
    checkpoint's facts for a readings row)."""
    wait_clear(f"the checkpoint {net}")
    records, players, games = listing
    if game:
        games = [game]
    path = R.checkpoint_path(net)
    sha = R.file_sha256(path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    encoder, model = network_of(ck, torch.device("cpu"))
    head = {k: ck.get(k) for k in ("arch", "observation_epoch", "unit_row_version", "attention_distance",
                                   "weapon_target")}
    teaching = ck.get("teaching")
    del ck
    pass_config = GamePassConfig(streams=int(config["streams"]), group_decisions=int(config["group_decisions"]),
                                 slots=int(config["slots"]), workers=0, fp16=False,
                                 packed=config.get("packed"), verify=True)
    p = PairPass((encoder, model), {g: records[g] for g in games}, {g: players[g] for g in games},
                 torch.device("cpu"), pass_config, "probe")
    for g in sorted({s.file for group in p.groups for s in group}):
        wait_clear(f"the replay of {g}")
        p.loader.game(g)
    facts = {"net": net, "checkpoint": str(path), "checkpoint_sha256": sha, **head,
             "teaching_step": None if teaching is None else int(teaching["step"]), "games": games,
             "packed": pass_config.packed}
    return p, facts


def run_pass(p: PairPass, on_step, label: str):
    """Every group under the guard, `on_step(k, t, p, out, batch, lp)` at
    each time step; a group the guard ends is read again from its start
    (its hook state reset by `on_step` at t == 0). The probe readings and
    each game-side's accumulators, as k1_read's `read`."""
    total = {"loss": 0.0, "decisions": 0, "sums": [0.0] * 6, "squares": [0.0, 0.0]}
    sides: Dict = {}
    waited = 0.0
    with torch.no_grad():
        for k, group in enumerate(p.groups):
            while True:
                waited += wait_clear(f"{label}: group {k + 1} of {len(p.groups)}")
                p._acc = {}
                counter = [0]

                def hook(out, batch, lp, k=k, counter=counter):
                    on_step(k, counter[0], p, out, batch, lp)
                    counter[0] += 1

                HOOK[0] = hook
                t0 = time.perf_counter()
                try:
                    loss, r = p._forward_group(group)
                except Interrupted as e:
                    log.info("%s: group %d dropped: %s; read again once the guard opens", label, k + 1, e)
                    continue
                finally:
                    HOOK[0] = None
                break
            log.info("%s: group %d of %d: %d game-sides, %d decisions, %d steps in %.1f s", label, k + 1,
                     len(p.groups), len(group), r["decisions"], r["steps"], time.perf_counter() - t0)
            total["loss"] += float(loss)
            total["decisions"] += int(r["decisions"])
            total["sums"] = [a + float(b) for a, b in zip(total["sums"], r["sums"])]
            total["squares"] = [a + b for a, b in zip(total["squares"], r["squares"])]
            sides.update(p._acc)
    row = {"game_sides": len(p.sides), "decisions": total["decisions"], **R.step_readings(total)}
    n = max(1, total["decisions"])
    row["replay"] = {"half_mean_square": 0.5 * total["sums"][3] / n, "mean_abs": total["sums"][0] / n,
                     "max_abs": total["sums"][1]}
    return row, sides, waited


def write_reading(facts: Dict, row: Dict, sides: Dict, p: PairPass, players: Dict, seconds: float,
                  waited: float) -> None:
    """The network's probe row in k1_read's form (readings.jsonl and
    k1_rows/probe_<net>.json), unless readings.jsonl holds it already."""
    net = facts["net"]
    if net in R.done_nets():
        log.info("%s: readings.jsonl holds it already; its row is not written again", net)
        return
    import wesnoth_core
    out = {**facts, "mode": "probe", **row, "sides": R.side_rows(sides, players, R.output_rounds()),
           "kinds": R.kind_rows(sides), "replay_counts": dict(sorted(p.loader.counts.items())), "device": "cpu",
           "dtype": "float32", "threads": R.THREADS, "seconds": {"all": seconds, "guard_waited": waited},
           "memory_gb": R.resident_gb(), "code": R.code_version(),
           "core_phase": int(getattr(wesnoth_core, "__phase__", 0)), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "read_by": "k1_pair.py"}
    rows_dir = HERE / "k1_rows"
    rows_dir.mkdir(exist_ok=True)
    (rows_dir / f"probe_{net}.json").write_text(
        json.dumps({f"{g.file}:{g.side}": {"d": [round(x, 7) for x in a["d"]], "kind": a["kind"],
                                           "logp": [round(x, 7) for x in a["logp"]]}
                    for g, a in sides.items()}) + "\n", encoding="utf-8")
    with open(HERE / "readings.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
    log.info("%s (probe, by k1_pair): %d game-sides, %d decisions; teacher_kl %.4f, policy_ce %.4f, value_ce %.4f "
             "-> readings.jsonl", net, out["game_sides"], out["decisions"], out["teacher_kl"], out["policy_ce"],
             out["value_ce"])


def mean(xs: List[float]) -> float:
    """The mean of the values that are not NaN (a step whose masks differed
    between the passes holds NaN; `checks` counts them)."""
    xs = [x for x in xs if x == x]
    return sum(xs) / max(1, len(xs))


def past(start_by: str) -> bool:
    """Whether the local time is at or past `start_by` (HHMM or HH:MM)."""
    return time.strftime("%H%M") >= start_by.replace(":", "")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a")
    ap.add_argument("b", nargs="+", help="read in turn against A's laws")
    ap.add_argument("--game", default=None, help="one probe game only (a check)")
    ap.add_argument("--start-by", default="2000", help="start no network at or past this local time (HHMM)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    torch.set_num_threads(R.THREADS)
    torch.set_num_interop_threads(1)
    config = json.loads((R.RUN / "config.json").read_text(encoding="utf-8"))
    listing = R.probe_games(config)
    records, players = listing[0], listing[1]
    if args.game and args.game not in listing[2]:
        raise SystemExit(f"{args.game} is not one of the probe's games")

    # Pass A: its laws kept compact, per group and time step.
    stored: Dict[int, List] = {}
    ids: Dict[int, List] = {}
    per_a: Dict[tuple, Dict] = {}
    checks_a = {"logp_max_abs": 0.0, "mass_min": 1.0, "mass_max": 1.0}

    def note(checks, L, batch, lp):
        m = mass(L).tolist()
        dl = (logged_logp(L, batch) - lp).abs().max().item()
        checks["logp_max_abs"] = max(checks["logp_max_abs"], dl)
        checks["mass_min"], checks["mass_max"] = min(checks["mass_min"], *m), max(checks["mass_max"], *m)

    def keep(k, t, p, out, batch, lp):
        if t == 0:
            stored[k], ids[k] = [], []
        L = laws_of(out, batch.views, batch.rows)
        stored[k].append(compact(L))
        ids[k].append(p.ids_now)
        note(checks_a, L, batch, lp)
        for key_, hh, x in zip(p.ids_now, (-chain(L, None)).tolist(), p.positions_now):
            per_a[key_] = {"H_a": hh, "kind": int(x.action[1]), "logp": float(x.logp)}

    t0 = time.perf_counter()
    pa, facts_a = make_pass(args.a, config, listing, args.game)
    row_a, sides_a, waited_a = run_pass(pa, keep, args.a)
    seconds_a = time.perf_counter() - t0
    if not args.game:
        try:
            write_reading(facts_a, row_a, sides_a, pa, players, seconds_a, waited_a)
        except Exception:                  # noqa: BLE001  the pair's own rows go on; the failure is logged
            log.exception("%s: its readings row was not written", args.a)
    stored_mb = sum(v.numel() * v.element_size() for s in stored.values() for c in s for v in c.values()) / 2 ** 20
    log.info("%s: teacher_kl %.4f over %d decisions; laws kept %.1f MB; logp check %.2e, mass %.6f..%.6f; %.0f s",
             args.a, row_a["teacher_kl"], row_a["decisions"], stored_mb, checks_a["logp_max_abs"],
             checks_a["mass_min"], checks_a["mass_max"], seconds_a)
    d_a = {(g.file, g.side): acc["d"] for g, acc in sides_a.items()}
    del pa
    player_h = {}
    for f in sorted({f for f, _ in d_a}):
        player_h[f] = decisions_of(read_record(records[f]))

    for b in args.b:
        if past(args.start_by):
            log.info("%s: not started, the time is past %s", b, args.start_by)
            break
        try:
            t_b = time.perf_counter()
            per: Dict[tuple, Dict] = {}
            checks = {"logp_max_abs": 0.0, "mass_min": 1.0, "mass_max": 1.0}

            def compare(k, t, p, out, batch, lp, per=per, checks=checks):
                L = laws_of(out, batch.views, batch.rows)
                if p.ids_now != ids[k][t]:
                    raise RuntimeError(f"group {k} step {t}: other decisions than pass A's")
                try:
                    A = expand(stored[k][t], L)
                    kl_ab, kl_ba = chain(A, L).tolist(), chain(L, A).tolist()
                except RuntimeError as e:
                    checks["mask_mismatch_steps"] = checks.get("mask_mismatch_steps", 0) + 1
                    if checks["mask_mismatch_steps"] <= 3:
                        log.warning("%s: group %d step %d: %s", b, k + 1, t, e)
                    kl_ab = kl_ba = [float("nan")] * len(p.ids_now)
                note(checks, L, batch, lp)
                for key_, a_b, b_a, hh in zip(p.ids_now, kl_ab, kl_ba, (-chain(L, None)).tolist()):
                    per[key_] = {**per_a[key_], "kl_ab": a_b, "kl_ba": b_a, "H_b": hh}

            pb, facts_b = make_pass(b, config, listing, args.game)
            row_b, sides_b, waited_b = run_pass(pb, compare, b)
            seconds_b = time.perf_counter() - t_b
            if not args.game:
                try:
                    write_reading(facts_b, row_b, sides_b, pb, players, seconds_b, waited_b)
                except Exception:              # noqa: BLE001  the pair's own rows go on; the failure is logged
                    log.exception("%s: its readings row was not written", b)
            d_b = {(g.file, g.side): acc["d"] for g, acc in sides_b.items()}
            del pb

            # Each decision's readings in play order, the players' logged entropy beside them.
            rows_out = []
            side_rows = []
            for (f, s) in sorted(d_a):
                decisions = player_h[f]
                keys = sorted(k for k in per if k[0] == f and k[1] == s)
                if len(keys) != len(d_a[(f, s)]) or len(keys) != len(d_b[(f, s)]):
                    raise RuntimeError(f"{f} side {s}: {len(keys)} compared decisions, {len(d_a[(f, s)])} read")
                mine = []
                for k, da, db in zip(keys, d_a[(f, s)], d_b[(f, s)]):
                    r = per[k]
                    mine.append({"game": f, "side": s, "index": k[2], "kind": r["kind"], "d_a": da, "d_b": db,
                                 "kl_ab": r["kl_ab"], "kl_ba": r["kl_ba"], "H_a": r["H_a"], "H_b": r["H_b"],
                                 "H_player": decisions[k[2]].H, "n_legal": decisions[k[2]].n})
                rows_out.extend(mine)
                side_rows.append({"game": f, "side": s, "decisions": len(keys),
                                  **{c: mean([x[c] for x in mine]) for c in ("kl_ab", "kl_ba", "d_a", "d_b", "H_a",
                                                                              "H_b", "H_player")}})
            kinds = {}
            for name, code in (("attack", KIND_ATTACK), ("move", KIND_MOVE), ("recruit", KIND_RECRUIT),
                               ("end_turn", KIND_END_TURN)):
                mine = [x for x in rows_out if x["kind"] == code]
                if mine:
                    kinds[name] = {"decisions": len(mine), **{c: mean([x[c] for x in mine])
                                                              for c in ("kl_ab", "kl_ba", "d_a", "d_b")}}
            out = {"a": args.a, "b": b, "sha_a": facts_a["checkpoint_sha256"], "sha_b": facts_b["checkpoint_sha256"],
                   "games": [args.game] if args.game else "probe", "decisions": len(rows_out),
                   **{c: mean([x[c] for x in rows_out]) for c in ("kl_ab", "kl_ba", "d_a", "d_b", "H_a", "H_b",
                                                                  "H_player")},
                   "readings_a": row_a, "readings_b": row_b, "sides": side_rows, "kinds": kinds,
                   "checks": {"a": checks_a, "b": checks}, "laws_kept_mb": stored_mb,
                   "seconds": {"a": seconds_a, "b": seconds_b}, "guard_waited_s": {"a": waited_a, "b": waited_b},
                   "memory_gb": R.resident_gb(), "code": R.code_version(), "device": "cpu", "dtype": "float32",
                   "threads": R.THREADS, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            rows_dir = HERE / "k1_rows"
            rows_dir.mkdir(exist_ok=True)
            tag = f"pair_{args.a}_{b}" + ("_game" if args.game else "")
            (rows_dir / f"{tag}.json").write_text(json.dumps(rows_out) + "\n", encoding="utf-8")
            with open(HERE / ("pairs.jsonl" if not args.game else "checks.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(out) + "\n")
            log.info("%s vs %s: %d decisions; KL(a||b) %.5f, KL(b||a) %.5f; H_a %.4f, H_b %.4f, H_player %.4f; "
                     "teacher_kl a %.4f, b %.4f; checks %s; %.0f s", args.a, b, len(rows_out), out["kl_ab"],
                     out["kl_ba"], out["H_a"], out["H_b"], out["H_player"], row_a["teacher_kl"], row_b["teacher_kl"],
                     json.dumps(out["checks"]), seconds_b)
        except Exception:          # noqa: BLE001  one network's failure leaves the others to read
            log.exception("%s: its pair was not read", b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
