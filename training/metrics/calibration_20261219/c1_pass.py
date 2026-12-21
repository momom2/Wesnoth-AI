"""One network's calibration reading over the teaching's probe (torch).

The pass is the players' KL folder's own: `k1_pair.make_pass` builds
k1_read's `ReadPass` on the run's config.json and the probe's games
(`k1_read.probe_games`, held against the run's digest), and
`k1_pair.run_pass` reads every group forward only on the CPU in float32,
calling the hook at each time step (k1_pair's patch of
tools/pg_game_pass.py's `action_log_probs`). The hook is c1_step.py's
`StepReader`. The guard is c1_guard.py's, put in the place of
k1_guard.py's in both modules (`install`).

After the pass (c1_post.py), each decision's readings go to c1_rows/, the
laws for the temperature search to an .npz beside them, and the network's
row, with its sanity, to c1_readings.jsonl (c1_checks.jsonl for a one-game
check). The code is read at the network's start and end (c1_code.py) and
held against the process's own in the sanity.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

import c1_code as CODE
import c1_post as POST
import c1_record as REC
import k1_pair as P
import k1_read as R
import tools.raw_player as RP
from c1_calc import GRID
from c1_step import StepReader

log = logging.getLogger("c1_pass")
THREADS = R.THREADS


def install(guard) -> None:
    """The calibration guard in k1_guard's place: k1_read's per-time-step
    check (`ReadPass._step`, k1_read.py:126-128) and k1_pair's waits before
    a checkpoint, a replay and a group (k1_pair.py:206, :224, :243)."""
    R.blocked = guard.blocked
    P.wait_clear = guard.wait_clear


def source_sha(*objs) -> Dict[str, str]:
    """The sha256 of each function's source: what the reading took the
    sampler to be."""
    return {o.__name__: hashlib.sha256(inspect.getsource(o).encode("utf-8")).hexdigest() for o in objs}


def player_entropies(records: Dict, games: List[str]) -> Dict[str, List[float]]:
    """Each probe game's logged decisions' law entropies (the records' H)."""
    return {g: [d.H for d in P.decisions_of(P.read_record(records[g]))] for g in games}


def probe_rows(guard, net: str) -> Dict[int, Dict]:
    """probe.jsonl's rows by step (the last of each), read right after the
    guard read GO: the teaching tool's start, which may write the file again
    by a rename, is then past (c1_guard.py, "Safe reads")."""
    guard.wait_clear(f"reading probe.jsonl for {net}")
    out: Dict[int, Dict] = {}
    for line in (R.RUN / "probe.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[int(row["step"])] = row
    return out


def read_net(net: str, mode: str, config: Dict, listing: tuple, game: Optional[str], eo: float,
             player_h: Dict[str, List[float]], guard, code0: Dict) -> Dict:
    """One network read over the probe (or one game); its row, written."""
    t0 = time.perf_counter()
    started, step_at_start = time.strftime("%Y-%m-%d %H:%M:%S"), guard.step()
    code_start = CODE.identity(R.REPO)
    cards = probe_rows(guard, net) if mode == "probe" else {}
    reader = StepReader(eo, player_h)
    p, facts = P.make_pass(net, config, listing, game)
    row, sides, waited = P.run_pass(p, reader, net)
    seconds = time.perf_counter() - t0
    # k1_pair's `run_pass` sums the groups' largest replay differences under "max_abs" (k1_pair.py:265, :271).
    row["replay"]["sum_of_groups_max_abs"] = row["replay"].pop("max_abs")
    replay_counts = dict(sorted(p.loader.counts.items()))
    if hasattr(p.loader, "close"):
        p.loader.close()
    sides_d = {(g.file, g.side): list(acc["d"]) for g, acc in sides.items()}
    reader.checks = reader.merged()
    cols, order = POST.columns(reader.rows, sides_d, reader.checks)
    means = POST.means(cols)
    npz, points = POST.laws_npz(reader.rows, reader.vec_a, reader.vec_b, reader.path_c, order, means)
    label = f"{mode}_{net}"
    REC.write_atomic(REC.ROWS / f"{label}.json", (json.dumps(cols) + "\n").encode("utf-8"))
    REC.write_atomic(REC.ROWS / f"{label}.npz", npz)
    code_end = CODE.identity(R.REPO)
    import wesnoth_core
    out = {**facts, "mode": mode, "status": "read", "pass": row, "grid": list(GRID), "eo": eo,
           "means": means, "search": points,
           "checks": {"worst": reader.checks.worst, "counts": reader.checks.counts},
           "kinds": R.kind_rows(sides), "replay_counts": replay_counts,
           "seconds": {"all": seconds, "guard_waited": waited}, "started": started,
           "run_step_at_start": step_at_start, "run_step_at_end": guard.step(),
           "memory_gb": R.resident_gb(), "code": R.code_version(),
           "code_id": {"process": code0, "start": code_start, "end": code_end},
           "core_phase": int(getattr(wesnoth_core, "__phase__", 0)), "device": "cpu", "dtype": "float32",
           "threads": THREADS, "sources": source_sha(RP.pick_index, RP.shift_end_turn_prior,
                                                     RP.RawPolicyPlayer._choose, RP.RawPolicyPlayer._select_compact),
           "rows": f"c1_rows/{label}.json", "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    step = facts.get("teaching_step")
    out["sanity"] = POST.sanity(
        out, cols, reader.checks,
        cpu=POST.cpu_row(R.HERE, net) if mode == "probe" else None,
        stored=POST.game_rows(R.HERE, net, game) if mode == "game" else None,
        card=cards.get(step) if (mode == "probe" and step is not None) else None)
    REC.append(mode, out)
    m, s = out["means"], out["search"]
    log.info("%s (%s): %d decisions; pass teacher_kl %.5f; KL at tau 1: a %.5f b %.5f c %.5f; best tau: a %.3f "
             "(KL %.4f, C %.3f), b %.3f, c %.3f (KL %.4f); G %.4f, G(eo) %.4f; sanity %s %s; %.0f s", net, mode,
             m["decisions"], row["teacher_kl"], m["kl_a"][0], m["kl_b"][0], m["kl_c"][0],
             s["a"].get("tau", float("nan")), s["a"].get("kl", float("nan")), s["a"].get("C", float("nan")),
             s["b"].get("tau", float("nan")), s["c"]["tau"], s["c"]["kl"], m["greedy_eq"], m["greedy_eo_eq"],
             out["sanity"]["verdict"], json.dumps(out["sanity"]["failed"]), seconds)
    del p
    return out


def setup(guard) -> Tuple[Dict, tuple, Dict[str, List[float]]]:
    """The run's config, the probe's games and the players' entropies, the
    guard installed and torch held to this folder's threads."""
    if POST.CARD_NATS != R.SANITY_NATS:
        raise SystemExit(f"k1_read's sanity bar is {R.SANITY_NATS}, prereg.md registers {POST.CARD_NATS}")
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    install(guard)
    config = json.loads((R.RUN / "config.json").read_text(encoding="utf-8"))
    listing = R.probe_games(config)
    records, _, games = listing
    return config, listing, player_entropies(records, games)


def checkpoint_exists(net: str) -> Tuple[bool, Path]:
    path = R.checkpoint_path(net)
    return path.is_file(), path
