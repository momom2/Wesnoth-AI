"""Resumable, memory-guarded driver for a paired Elo run.

`elo_eval_game.py` is one game per process and already skips a result
file that exists, so a long ladder is really "loop over (side, seed)
until done". This driver is that loop plus the two things that made a
long run impossible to babysit here:

  * **A wall-clock budget.** It stops cleanly at `--time-budget-min`, so
    it can be run in short chunks that accumulate into one games dir.
    Re-running continues where it left off; nothing is recomputed.
  * **A memory guard.** Measured 2026-08-03: this laptop has 7.6 GB
    total, and with a browser open only ~0.6 GB was free. A torch
    process under that pressure page-thrashes rather than computes -- one
    eval game got ~1 s of CPU in 9 min of wall clock and produced
    nothing. Starting a game with no memory does not just run slowly, it
    wastes the whole slot and can take the machine down. So refuse.

Side assignment alternates so the pair is balanced: an odd game index
puts A on side 2. Seeds are derived from the index, so the same command
always schedules the same games and two chunks never collide.

Usage: a candidate against the reference player, both at the
reference's decode (`--mcts-sims 0` with a raw temperature makes both
players raw players at argmax, `raw:t0`; the end_turn offset makes it
`raw:t0+eo-1.5`), on a GPU box:
    python tools/reference_player.py --ensure
    python tools/run_elo_batch.py \\
        --label-a cand --spec-a training/checkpoints/cand.pt --raw-end-turn-offset-a -1.5 \\
        $(python tools/reference_player.py --flags b) \\
        --outdir eval_games/cand_vs_ref --games 40 --mcts-sims 0 \\
        --raw-temperature-a 0 --raw-temperature-b 0 \\
        --device cuda --jobs 20 --persistent-workers --shared-inference

Then fit (decisive games only -- capped games are no-result absences,
user ruling 2026-08-17; see elo_collect.py):
    python tools/elo_collect.py eval_games/cand_vs_ref --no-catalog

A game that ends without a result file leaves failed_<game>.json (the
slot, the return code, the tail of its stderr) and stays unplayed, so a
re-run replays it. The exit status says whether the match is done
(EXIT_MEANING): 0 complete, 1 failed, 3 games left to play, 4 the
replacement guard is spent short of --games.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent.parent))
sys.path.insert(0, str(_THIS.parent))

from wesnoth_ai.constants import OBSERVATION_EPOCH  # noqa: E402
from wesnoth_ai.paths import TOOLS_DIR  # noqa: E402
from tools.checkpoint_settings import checkpoint_settings  # noqa: E402
from tools.decided_games import played_out  # noqa: E402
from tools.early import started_early, wait_for_turn  # noqa: E402
from tools.eval_provenance import (  # noqa: E402
    _pt_config, basis_refusal, checkpoint_refusal, effective_memory,
    faction_refusal, forced_faction_tag, memory_refusal, spec_sha256, stop_refusal, terrain_refusal,
)

log = logging.getLogger("run_elo_batch")

# The script that plays one game (or, with --worker, many).
GAME_SCRIPT = TOOLS_DIR / "elo_eval_game.py"
# Seconds between two looks at the games in flight, at most: the end of a game that a worker plays is seen at once.
POLL_S = 2.0

# Exit status of a chunk: whether the match is done, so a script acts
# on it without counting files. A time-budget cut, a memory stop and
# failed games all used to exit 0 with a short outdir.
EXIT_COMPLETE = 0
EXIT_FAILED = 1
EXIT_RESUMABLE = 3
EXIT_GUARD_SPENT = 4
EXIT_MEANING = {
    EXIT_COMPLETE: "the match is complete: --games decisive results",
    EXIT_FAILED: "games failed or an inference server died (see the failed_*.json "
                 "records); a re-run replays the failed games once the cause is fixed",
    EXIT_RESUMABLE: "the time budget or the memory guard left games to play; re-run "
                    "the same command to continue",
    EXIT_GUARD_SPENT: "every slot is played with fewer decisive results than --games: "
                      "the replacement guard is spent, a re-run adds nothing, and the "
                      "fit's interval widens",
}

# Below this, a torch process thrashes instead of running (see module
# docstring). Generous on purpose: the cost of pausing is one idle slot,
# the cost of proceeding is a wasted slot or a hung machine.
DEFAULT_MIN_FREE_MB = 1800
# A worker under --shared-inference holds no model: it ships the
# encoded leaf to the server and waits. Measured peak RSS per game
# process on that path is about 400 MB (the per-game telemetry in
# eval_games/), so the full-fat floor refuses jobs a box can easily
# run -- on a 31 GB box it capped a 20-job match at 13. The shared
# floor keeps a 1.7x margin over the measurement.
SHARED_INFERENCE_MIN_FREE_MB = 700


def free_mb() -> Optional[float]:
    """Memory THIS process tree can still use, in MB, or None if it
    cannot be determined (guard skipped rather than guessed at).
    Cgroup-aware: on a rented container the host's psutil reading
    is a fiction -- the host may show 100GB free while our slice is
    2GB from the OOM-killer. host_resources takes the binding
    minimum of the two."""
    from tools.host_resources import available_mb       # noqa: PLC0415
    return available_mb()


def result_name(label_a: str, label_b: str, side_a: int, seed: int) -> str:
    """Mirror elo_eval_game.py's output name so we can tell, without
    launching anything, whether this game is already done."""
    return f"game_{label_a}_{label_b}_s{side_a}_{seed}.json"


def failure_name(label_a: str, label_b: str, side_a: int, seed: int) -> str:
    """The failure record of a game slot, beside its result file's name
    (never matched by the result globs, game_*.json)."""
    return f"failed_{label_a}_{label_b}_s{side_a}_{seed}.json"


def record_failure(outdir: Path, label_a: str, label_b: str, side_a: int, seed: int, *,
                   slot: int, gen: int, returncode, reason: str) -> Path:
    """Write the record of a game that ended without a result file. The
    slot stays unplayed, so a re-run replays it; the record stays too,
    counting the slot's failures."""
    path = outdir / failure_name(label_a, label_b, side_a, seed)
    try:
        failures = int(json.loads(path.read_text(encoding="utf-8"))["failures"])
    except (OSError, ValueError, KeyError, TypeError):
        failures = 0
    rec = {"label_a": label_a, "label_b": label_b, "side_a": side_a, "seed": seed,
           "slot": slot, "gen": gen, "returncode": returncode, "reason": reason,
           "failures": failures + 1, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return path


def server_keys(args) -> dict:
    """Each served side's server group, (checkpoint, fp8): one group per
    distinct pair, so both sides of a same-spec match share one unless one
    side alone plays fp8 (--fp8-inference-a / -b)."""
    return {side: (spec, bool(fp8)) for side, spec, fp8 in (
        ("a", args.spec_a, args.fp8_inference_a), ("b", args.spec_b, args.fp8_inference_b)) if spec != "dummy"}


def server_label(key) -> str:
    """A server group's name: its checkpoint, `#fp8` when it serves the fp8
    trunk (`servers` keys are (spec, fp8))."""
    spec, fp8 = key if isinstance(key, tuple) else (key, False)
    return f"{spec}#fp8" if fp8 else str(spec)


def dead_servers(servers: dict) -> List[str]:
    """One line per inference server process that has exited: its group,
    return code and the tail of its log."""
    return [f"{server_label(key)} (rc={h.proc.returncode}): {h.err_tail()[-800:].strip()}"
            for key, handles in servers.items() for h in handles if not h.alive()]


def match_status(outdir: Path, label_a: str, label_b: str, games: int, seed_base: int,
                 max_extra: int, failed: bool) -> int:
    """The chunk's exit status (EXIT_*), read from the files on disk the
    way a resume reads them."""
    n_results, _n_nores, pending, _extra = scan_slots(
        outdir, label_a, label_b, games, seed_base, max_extra)
    if failed:
        return EXIT_FAILED
    if n_results >= games:
        return EXIT_COMPLETE
    return EXIT_RESUMABLE if pending else EXIT_GUARD_SPENT


_FLAGS_MEMO: dict = {}


def _check_specs(args) -> None:
    for name, spec in (("--spec-a", args.spec_a), ("--spec-b", args.spec_b)):
        if spec not in ("dummy", "random") and not Path(spec).exists():
            raise SystemExit(f"{name}={spec!r} does not exist -- every child would play a RANDOM-INIT net under this label "
                             f"(round-24 C8). Pass the literal 'random' for a deliberate random-init player.")


def _worker_pool(args, jobs: int):
    """The match's worker processes, none started yet."""
    from tools.eval_workers import WorkerPool
    per_worker = max(1, int(args.worker_games))
    n = -(-jobs // per_worker)
    log.info("persistent workers: up to %d elo_eval_game --worker processes of %d game(s) each, policies cached across games",
             n, per_worker)
    return WorkerPool([sys.executable, "-u", str(GAME_SCRIPT), "--worker"], n, args.outdir, slots=per_worker)


def _server_places(args, key_of: Dict[str, Tuple[str, bool]]) -> List[Tuple[int, int]]:
    """Each inference server of the match: (which of the networks served, which of its servers)."""
    return [(k, j) for k in range(len(set(key_of.values()))) for j in range(max(1, int(args.inference_servers)))]


def _open_server(args, jobs: int, place: Tuple[int, int], key_of: Dict[str, Tuple[str, bool]], early: bool = False):
    """One inference server of the match, up and serving; `early`: started, and waiting for its handle's `begin`."""
    from tools.eval_inference_server import launch_inference_server
    k, j = place
    spec, fp8 = list(dict.fromkeys(key_of.values()))[k]
    like = args.spec_like if early and not Path(spec).exists() else spec
    return launch_inference_server(
        spec, args.outdir, tag=f"{k}_{j}" if max(1, int(args.inference_servers)) > 1 else str(k),
        device=args.device, infer_bf16=args.infer_bf16, window_ms=args.inference_window_ms,
        max_batch=args.inference_max_batch or jobs, packed_embed=bool(args.packed_embed),
        compile_packed=bool(args.compile_packed), graphed=bool(args.graphed_serve), rust_stage=bool(args.rust_stage),
        server_memory=bool(args.server_memory), priors_only=bool(args.priors_only),
        bf16_residual=bool(args.bf16_residual), fused_relu=bool(args.fused_relu), fp8=fp8, fp16=bool(args.infer_fp16),
        pipelined=bool(args.inference_pipelined),
        copies_in_queue=bool(args.inference_pipelined and like is not None and _checkpoint_flags(str(like))[3]),
        timeline_s=float(args.inference_timeline_s), profile_batches=int(args.inference_profile_batches),
        profile_after=int(args.inference_profile_after), **({"early": True} if early else {}))


def _checkpoint_flags(spec: str) -> Tuple[str, str, int, int]:
    """(basis, terrain view, memory slots, turn form) a checkpoint spec
    plays in on its own, read once per spec, without torch
    (tools/checkpoint_settings.py). 'random' is a fresh net: the full board,
    the set view every fresh network carries, no memory; 'dummy' has no
    encoder. A file that does not read is said and taken for one without
    settings: what refuses an outdir comes first, and whatever loads the
    file next fails on it."""
    if spec == "dummy":
        return ("full", "class", 0, 0)
    if spec == "random":
        return ("full", "set", 0, 0)
    if spec in _FLAGS_MEMO:
        return _FLAGS_MEMO[spec]
    try:
        f = checkpoint_settings(Path(spec))
    except ValueError as e:
        log.warning("the settings of %s are taken for the defaults: %s", spec, e)
        f = {}
    _FLAGS_MEMO[spec] = ("relset" if f.get("relevant_set_hexes") else "full",
                         "set" if f.get("terrain_multi_hot") else "class",
                         int(f.get("memory_slots") or 0), int(f.get("turn_form") or 0))
    return _FLAGS_MEMO[spec]


def _want_memories(args) -> Tuple[Optional[int], Optional[int]]:
    """The memory slots each side's player uses (eval_provenance.
    effective_memory): the checkpoint's slot count, or --memory-a/-b below
    it; None for a model without a memory. The served checkpoint is the
    same file, so the value holds under shared inference too."""
    out = []
    for side, spec in (("a", args.spec_a), ("b", args.spec_b)):
        flag = getattr(args, f"memory_{side}")
        try:
            out.append(effective_memory(_checkpoint_flags(spec)[2], flag))
        except ValueError as e:
            raise SystemExit(f"--memory-{side}: {spec}: {e}") from e
    return out[0], out[1]


def _checkpoint_basis(spec: str) -> str:
    """The basis a checkpoint spec plays in on its own: 'relset' when it
    carries relevant_set_hexes (see `_checkpoint_flags`)."""
    return _checkpoint_flags(spec)[0]


def _checkpoint_terrain(spec: str) -> str:
    """The terrain view a checkpoint spec plays in on its own: 'set'
    when it carries terrain_multi_hot (see `_checkpoint_flags`)."""
    return _checkpoint_flags(spec)[1]


def _want_terrains(args, terrain_of_spec) -> Tuple[str, str]:
    """The terrain view each side of this batch plays in: 'dummy' has
    no encoder; otherwise `terrain_of_spec(spec)` (the checkpoint's
    flag, or the server's)."""
    return tuple("class" if spec == "dummy" else terrain_of_spec(spec)
                 for spec in (args.spec_a, args.spec_b))


def _want_bases(args, basis_of_spec) -> Tuple[str, str]:
    """The basis each side of this batch plays in: 'dummy' has no
    encoder; a --relevant-set flag forces the subset; otherwise
    `basis_of_spec(spec)` (the checkpoint's flag, or the server's)."""
    out = []
    for spec, flag in ((args.spec_a, args.relevant_set_a),
                       (args.spec_b, args.relevant_set_b)):
        if spec == "dummy":
            out.append("full")
        elif flag:
            out.append("relset")
        else:
            out.append(basis_of_spec(spec))
    return out[0], out[1]


def _effective_precision(args, field: str) -> bool:
    """What elo_eval_game will record for `field` under this batch's
    flags: the explicit flag, else the device default (cuda on, cpu
    off), resolving --device auto the way the child does."""
    flag = getattr(args, field)
    if flag is not None:
        return bool(flag)
    device = args.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return device == "cuda"


def precision_wants(args) -> dict:
    """What the resume pre-scan expects each precision field of a result
    file to read under this batch's flags; None where it cannot know
    before the servers report (no explicit flag, --device auto: the
    per-game guard still protects). The fp16 servers autocast in place of
    bf16, so their games record infer_bf16 False (the resume of
    2026-10-29 was refused on every game without this)."""
    wants = {}
    for fld, flag in (("infer_bf16", args.infer_bf16), ("infer_compile", args.infer_compile)):
        want = flag if flag is not None else {"cuda": True, "cpu": False}.get(args.device)
        if fld == "infer_compile" and args.shared_inference:
            # The games record the server's setting (its hello's
            # compile_packed), which --compile-packed turns on.
            want = bool(args.compile_packed)
        if fld == "infer_bf16" and args.infer_fp16:
            want = False
        wants[fld] = want
    for fld, flag in (("infer_bf16_residual", args.bf16_residual), ("infer_fp16", args.infer_fp16),
                      ("infer_fused_relu", args.fused_relu), ("infer_fp8_a", args.fp8_inference_a),
                      ("infer_fp8_b", args.fp8_inference_b)):
        wants[fld] = bool(flag and args.shared_inference)
    return wants


def slot_for(i: int, seed_base: int) -> Tuple[int, int]:
    """(side_a, seed) for BASE slot index i."""
    return (1 if i % 2 == 0 else 2), seed_base + i


# > any --games range, so replacement seeds stay disjoint from base
# seeds and from each other across generations.
REPL_SEED_OFFSET = 1_000_000


def replacement_slot_for(i: int, seed_base: int, gen: int,
                         ) -> Tuple[int, int]:
    """(side_a, seed) of base slot i's generation-`gen` game (gen 0
    = the base slot itself). A replacement KEEPS the side of the
    slot it replaces -- deriving it from an append index broke the
    side balance exactly when turn-cap no-results correlate with
    side (round-30 C5: 12 side-2 caps became 6/6, biasing the fit
    by ~0.3x the side advantage) -- and the per-slot chain is
    deterministic on resume regardless of completion order."""
    side_a, seed = slot_for(i, seed_base)
    return side_a, seed + gen * REPL_SEED_OFFSET


_UNREADABLE = "unreadable"


def _close_err(errf) -> None:
    """Close and remove a child's stderr file; tolerate every OS
    hiccup (the log is diagnostic, never load-bearing)."""
    try:
        name = errf.name
        errf.close()
        Path(name).unlink(missing_ok=True)
    except OSError:
        pass


def _err_tail(errf, n: int = 4096) -> str:
    """Last n bytes of a child's stderr file, then close+remove."""
    try:
        # The CHILD wrote through the inherited handle; the
        # parent's position is still 0, so seek from the file's
        # real size, not tell().
        size = os.fstat(errf.fileno()).st_size
        errf.seek(max(0, size - n))
        out = errf.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        out = ""
    _close_err(errf)
    return out


def outcome_of(path: Path) -> Optional[str]:
    """outcome_a of a finished game file; the _UNREADABLE sentinel
    for a file that exists but does not parse (truncated by a
    kill). Distinct from a no-result absence (round-24 C11)."""
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("outcome_a")
    except Exception:                                   # noqa: BLE001
        return _UNREADABLE


def scan_slots(outdir: Path, label_a: str, label_b: str, games: int,
               seed_base: int, max_extra: int,
               ) -> Tuple[int, int, List[Tuple[int, int, int, Path]],
                          int]:
    """Walk each base slot's replacement CHAIN (gen 0 = the base
    slot; each no-result earns the next same-side generation, up to
    `max_extra` replacements across all slots -- the hard guard that
    bounds worst-case run time even if every game caps).
    Classification per user ruling 2026-08-17: a capped game is not
    a draw; it is a no-result absence with zero rating information.
    Deterministic on resume: chains depend only on the files, never
    on completion order.

    Returns (n_results, n_no_result, pending_slots, extra_used)."""
    # Pass 1 CLASSIFIES every file on disk (order-free); pass 2
    # BUDGETS new replacements. Interleaving them spent the guard
    # chain-first, so a resume under-counted decisive replacement
    # games already on disk and re-allocated the guard differently
    # than the live loop had (round-31 C2).
    n_results = n_no_result = 0
    spent = 0
    pending: List[Tuple[int, int, int, Path, int]] = []
    want_repl: List[Tuple[int, int]] = []
    for i in range(games):
        gen = 0
        while True:
            side_a, seed = replacement_slot_for(i, seed_base, gen)
            out = outdir / result_name(label_a, label_b, side_a,
                                       seed)
            if not out.exists():
                if gen == 0:
                    pending.append((i, side_a, seed, out, 0))
                else:
                    want_repl.append((i, gen))
                break
            if gen >= 1:
                spent += 1        # an existing replacement file
            oc = outcome_of(out)
            if oc in ("win", "loss"):
                n_results += 1
                break
            if oc == _UNREADABLE:
                # Truncated leftover of a killed child: REPLAY the
                # slot (elo_eval_game overwrites an unreadable
                # file) instead of burning a replacement on a
                # phantom absence (round-24 C11).
                pending.append((i, side_a, seed, out, gen))
                break
            n_no_result += 1
            gen += 1
    for i, gen in want_repl:
        if spent >= max_extra:
            break
        spent += 1
        side_a, seed = replacement_slot_for(i, seed_base, gen)
        out = outdir / result_name(label_a, label_b, side_a, seed)
        pending.append((i, side_a, seed, out, gen))
    return n_results, n_no_result, pending, spent


def _check_shared_inference_args(ap, args, sims_a: int, sims_b: int) -> None:
    """--shared-inference serves the certified surface only: raw
    players (sims 0, a raw temperature) on checkpoint specs, through
    persistent workers, eager kernels."""
    if not args.persistent_workers:
        ap.error("--shared-inference requires --persistent-workers")
    if args.infer_compile:
        ap.error("--shared-inference serves eager kernels; drop --infer-compile")
    ckpt_sides = [(s, spec, sims, temp) for s, spec, sims, temp in (
        ("a", args.spec_a, sims_a, args.raw_temperature_a),
        ("b", args.spec_b, sims_b, args.raw_temperature_b)) if spec != "dummy"]
    if not ckpt_sides:
        ap.error("--shared-inference is inert with no checkpoint side")
    for side, spec, sims, temp in ckpt_sides:
        if spec == "random":
            ap.error(f"--shared-inference cannot serve 'random' for side {side}: "
                     f"one fixed random-init net for the whole match is a "
                     f"different estimand than a fresh draw per game")
        if sims > 0 or temp is None:
            ap.error(f"--shared-inference serves the raw player only: side {side} "
                     f"needs sims 0 and --raw-temperature-{side}")
    if (args.fp8_inference_a or args.fp8_inference_b) and not args.bf16_residual:
        ap.error("--fp8-inference-a/-b run on the bf16 residual stream: with --bf16-residual")


def _shutdown_servers(servers: dict) -> dict:
    """Stop every inference server; the stats each wrote, by spec. A
    spec may be served by several processes (--inference-servers), in
    which case its entry is the list of their stats."""
    for handles in servers.values():
        for h in handles:
            h.end()
    stats = {}
    for key, handles in servers.items():
        per = [h.shutdown() for h in handles]
        stats[server_label(key)] = per[0] if len(per) == 1 else per
    servers.clear()
    return stats


def _log_server_stats(stats: dict) -> None:
    for spec, st in list(stats.items()):
        if isinstance(st, list):                 # several servers for one spec
            for k, one in enumerate(st):
                _log_server_stats({f"{spec}#{k}": one})
            continue
        if not st:
            log.warning("inference server for %s left no stats", spec)
            continue
        if st.get("fatal"):
            log.error("inference server %s stopped serving on a device fault:\n%s",
                      Path(spec).name, st["fatal"][-2000:])
        log.info("inference server %s: %d requests in %d batches, mean batch "
                 "%.2f, hist %s; idle %.1fs (busy-wait %.1fs) window %.1fs (reads %.1fs) infer %.1fs "
                 "reply %.1fs of %.1fs wall (gpu %.1fs); host seconds by stage %s",
                 Path(spec).name, st["requests"], st["batches"], st["mean_batch"],
                 st["batch_hist"], st["idle_s"], st.get("busy_wait_s", 0.0), st["window_s"],
                 st.get("recv_s", 0.0),
                 st["infer_s"], st["reply_s"], st["wall_s"], st["gpu_ms"] / 1000.0,
                 st.get("stage_s", {}))



def _refuse_a_changed_reference(args, sha_of: dict) -> None:
    """A side labelled as the reference player must play the adopted
    checkpoint (configs/reference_player.json `checkpoint_sha256`): a file
    replaced under the same path would silently measure another reference."""
    from tools import reference_player
    ref = reference_player.load()
    want = ref.get("checkpoint_sha256")
    for label, spec in ((args.label_a, args.spec_a), (args.label_b, args.spec_b)):
        if want and label == ref["label"] and sha_of.get(spec) != want:
            raise SystemExit(f"--label {label} names the reference player, but {spec} has SHA-256 "
                             f"{sha_of.get(spec)}, not the adopted {want}")

def _summarize_worker_stages(outdir: Path) -> None:
    """The workers' decision stages over the outdir's games, per decision,
    into `.worker_stages.json` and the log (tools/worker_stages.py)."""
    from tools.worker_stages import format_summary, summarize
    try:
        s = summarize(outdir)
        if s["decisions"]:
            (outdir / ".worker_stages.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
            log.info("worker stages: %s", format_summary(s))
    except (OSError, ValueError) as e:
        log.warning("worker stages not summarized: %s", e)


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label-a", required=True)
    ap.add_argument("--spec-a", required=True)
    ap.add_argument("--label-b", required=True)
    ap.add_argument("--spec-b", required=True)
    ap.add_argument("--spec-like", default=None,
                    help="A checkpoint of the form that a --spec not written yet will have: read by a match that is "
                         "started before its turn (tools/early.py), and by no other.")
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--games", type=int, default=400,
                    help="Decisive RESULTS wanted in outdir (not per "
                         "chunk). A capped/stalled game is a no-result "
                         "absence (user ruling 2026-08-17) and earns a "
                         "replacement slot, bounded by "
                         "--max-extra-games.")
    ap.add_argument("--max-extra-games", type=int, default=None,
                    help="Hard guard on replacement slots for "
                         "no-result games (default: games // 2). "
                         "Bounds worst-case run time even if every "
                         "game caps; past the guard, absences are "
                         "recorded and the CI simply widens.")
    ap.add_argument("--mcts-sims", type=int, default=0,
                    help="0 = RAW policy (no search). 32 = training-matched.")
    ap.add_argument("--mcts-sims-a", type=int, default=None,
                    help="Player A's sims budget (default: --mcts-sims). "
                         "0 = raw policy, so one match can play "
                         "search-vs-no-search on the SAME weights.")
    ap.add_argument("--mcts-sims-b", type=int, default=None,
                    help="Player B's sims budget (see --mcts-sims-a).")
    ap.add_argument("--value-center-a", type=float, default=0.0,
                    help="Search value centering for player A "
                         "(elo_eval_game --value-center-a).")
    ap.add_argument("--value-center-b", type=float, default=0.0)
    ap.add_argument("--shared-combat-stream", action="store_true",
                    help="Pass --shared-combat-stream to every game: "
                         "the pre-2026-09-13 luck stream every eval "
                         "game had in common. Reproduce old numbers "
                         "only.")
    ap.add_argument("--relevant-set-a", action="store_true",
                    help="elo_eval_game --relevant-set-a (relevant hex subset "
                         "for side A's encoder; fresh outdir).")
    ap.add_argument("--relevant-set-b", action="store_true")
    ap.add_argument("--gumbel-root-a", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="Side A's plain-search root: Gumbel (default, "
                         "'mcts:<sims>') or --no-gumbel-root-a for plain "
                         "PUCT ('puct:<sims>', the az legs' training "
                         "search). elo_eval_game --gumbel-root-a.")
    ap.add_argument("--gumbel-root-b", action=argparse.BooleanOptionalAction,
                    default=True, help="Side B (see --gumbel-root-a).")
    ap.add_argument("--raw-temperature-a", type=float, default=None,
                    help="Player A at sims 0 plays the joint-temperature "
                         "raw player (elo_eval_game --raw-temperature-a; "
                         "0 = argmax). Default None = legacy sampler.")
    ap.add_argument("--raw-temperature-b", type=float, default=None,
                    help="Player B (see --raw-temperature-a).")
    ap.add_argument("--raw-end-turn-offset-a", type=float, default=0.0,
                    help="Offset on player A's end_turn actor logit (procedure "
                         "tag '+eo<x>').")
    ap.add_argument("--memory-a", type=int, default=None,
                    help="The memory slots player A uses when its checkpoint has a memory "
                         "(default: all of them); recorded per game as memory_a.")
    ap.add_argument("--memory-b", type=int, default=None,
                    help="Player B (see --memory-a).")
    ap.add_argument("--raw-end-turn-offset-b", type=float, default=0.0,
                    help="Player B (see --raw-end-turn-offset-a).")
    ap.add_argument("--mcts-batch-size", type=int, default=1,
                    help="Leaf-evaluation batch for search, both "
                         "players. 1 = sequential (canonical, CPU "
                         "optimum); 8-32 on GPU amortizes launch "
                         "overhead. Never mixes within an outdir.")
    ap.add_argument("--infer-bf16", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="bfloat16 inference, both players. Default "
                         "AUTO: each game turns it ON iff its device "
                         "is cuda (compile+bf16 default, user ruling "
                         "2026-08-28). Effective value recorded per "
                         "result; never mixes within an outdir.")
    ap.add_argument("--infer-compile", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="torch.compile inference. Default AUTO (ON "
                         "iff cuda); see --infer-bf16.")
    ap.add_argument("--max-turns", type=int, default=200)
    ap.add_argument("--seed-base", type=int, default=10_000)
    ap.add_argument("--time-budget-min", type=float, default=55.0,
                    help="Stop cleanly after this long. Re-run to continue.")
    ap.add_argument("--min-free-mb", type=float, default=None,
                    help=f"Free system memory to require per concurrent game before "
                         f"starting a chunk. Default {DEFAULT_MIN_FREE_MB:.0f} MB, or "
                         f"{SHARED_INFERENCE_MIN_FREE_MB:.0f} MB under --shared-inference, "
                         f"where the worker holds no model (measured peak about 400 MB "
                         f"per game).")
    ap.add_argument("--device", default="auto",
                    choices=("auto", "cpu", "cuda"),
                    help="Passed to each game. On a GPU box use 'cuda' "
                         "even with --jobs > 1: profiled 2026-08-28, "
                         "eval games are 86-90%% model forward, cuda ran "
                         "10x faster, and a game process holds only "
                         "~420MB VRAM (a 12GB card fits ~20 concurrent "
                         "games). 'cpu' is for GPU-less boxes.")
    ap.add_argument("--jobs", type=int, default=None,
                    help="Concurrent games. Default: AUTO-SIZED to this "
                         "box -- min over cgroup CPU quota (2 threads/"
                         "game), cgroup-aware memory headroom "
                         "(--per-job-mb each), and free VRAM when the "
                         "device is not cpu (--per-job-vram-mb each) -- "
                         "because boxes change per leg and hand-tuned "
                         "numbers do not transfer. Pass an integer to "
                         "override. Each game is a separate process (the "
                         "pattern that saturated a 4090 where a central "
                         "pool could not).")
    ap.add_argument("--per-job-mb", type=float, default=2000.0,
                    help="Assumed RAM per game process for auto --jobs. "
                         "Conservative estimate pending a recorded "
                         "measurement; completed-game RSS is logged so "
                         "future runs can tighten it.")
    ap.add_argument("--per-job-vram-mb", type=float, default=600.0,
                    help="Assumed VRAM per game process for auto --jobs "
                         "on a GPU (measured ~420MB on a 3060, "
                         "2026-08-28; headroom included).")
    ap.add_argument("--no-turn-search", action="store_true",
                    help="BOTH players: per-decision Gumbel MCTS instead "
                         "of TCS (the pre-2026-08-26 catalog protocol). "
                         "Default is TCS: deployment sampling matches "
                         "the training default (user ruling 2026-08-26).")
    ap.add_argument("--no-turn-search-a", action="store_true",
                    help="Player A only plays MCTS (per-checkpoint "
                         "deployment; e.g. an imitation seed is "
                         "MCTS-native).")
    ap.add_argument("--no-turn-search-b", action="store_true",
                    help="Player B only plays MCTS.")
    ap.add_argument("--plan-a", action="store_true",
                    help="Player A plays the plan-tournament procedure.")
    ap.add_argument("--plan-b", action="store_true",
                    help="Player B plays the plan-tournament procedure.")
    ap.add_argument("--pt-args", type=str, default=None,
                    help="Extra --pt-* knobs forwarded verbatim to "
                         "every elo_eval_game (space-separated), so "
                         "a match plays the leg's training config.")
    ap.add_argument("--ts-args", type=str, default=None,
                    help="Extra --turn-* knobs forwarded to every "
                         "elo_eval_game (space-separated), so a TCS "
                         "match plays the leg's turn-search config "
                         "-- e.g. '--turn-boundary-frame mover' for "
                         "leg 5+ (round-32 C3).")
    ap.add_argument("--persistent-workers", action="store_true",
                    help="Play games through --jobs long-lived "
                         "elo_eval_game --worker processes that keep "
                         "the loaded policies across games "
                         "(tools/eval_workers.py) instead of one "
                         "process per game. Same result files, same "
                         "timeouts; a timed-out worker is replaced.")
    ap.add_argument("--worker-games", type=int, default=1,
                    help="With --persistent-workers --shared-inference: games each "
                         "worker process plays at once, one thread each "
                         "(tools/eval_workers.py). --jobs stays the number of games "
                         "in flight; the workers number ceil(jobs / worker-games). "
                         "Each game plays as it would alone (its own players, "
                         "simulator and inference connection); more games in flight "
                         "fill the server's batches.")
    ap.add_argument("--shared-inference", action="store_true",
                    help="With --persistent-workers: one inference server "
                         "process per distinct checkpoint owns the model "
                         "on the GPU and serves the workers' forwards in "
                         "coalesced batches (tools/eval_inference_server.py). "
                         "Raw players (sims 0, a raw temperature) only. "
                         "Results record shared_inference and the "
                         "precision path; never mixes with per-process "
                         "games in one outdir. Re-pin raw:t0 against "
                         "itself once before quoting a gate through it.")
    ap.add_argument("--packed-embed", action=argparse.BooleanOptionalAction, default=True,
                    help="Shared inference: the server embeds each batch as one packed "
                         "sequence on the host (the pool's default).")
    ap.add_argument("--compile-packed", action="store_true",
                    help="Shared inference: the server serves the compiled packed layer "
                         "loop (docs/box_specs.md 2026-09-11: the per-batch launch "
                         "overhead is most of a small batch's cost). bf16 numerics differ "
                         "slightly from the eager loop, so it is for self-play generation, "
                         "never a strength match; the game records carry the switch "
                         "and an outdir never mixes them.")
    ap.add_argument("--graphed-serve", action="store_true",
                    help="Shared inference: the server replays each priors batch from a "
                         "per-bucket CUDA graph (wesnoth_ai/graphed_serve.py; cuda + bf16 "
                         "+ packed trunk), one launch per batch instead of ~150.")
    ap.add_argument("--log-decisions", action="store_true",
                    help="Both raw players log their decisions and each game record carries "
                         "the log (elo_eval_game --log-decisions); an outdir never mixes "
                         "logged and unlogged games.")
    ap.add_argument("--log-memories", action="store_true",
                    help="With --log-decisions: the memory each decision read is kept in files "
                         "beside the game records (tools/memory_log.py). The memory states then "
                         "cross the wire (--no-server-memory).")
    ap.add_argument("--log-beside", type=int, default=0, metavar="M",
                    help="With --log-decisions: at each decision of A's network M more actions are drawn from its law "
                         "and logged beside the one played (elo_eval_game --log-beside).")
    ap.add_argument("--stop-decided", type=float, default=0.0, metavar="T",
                    help="With --log-decisions, for training games: a game ends once the mean of both "
                         "players' win estimates passes T (tools/decided_games.py; 0: never).")
    ap.add_argument("--play-out", type=float, default=1.0, metavar="SHARE",
                    help="With --stop-decided: this share of the games, the first ones, is played to "
                         "the end all the same.")
    ap.add_argument("--stop-after", type=int, default=0, metavar="N",
                    help="With --stop-decided: a game that has N commands ends whatever the estimates say "
                         "(tools/decided_games.py; 0: never).")
    ap.add_argument("--view-refresh", choices=("incremental", "full"), default="incremental",
                    help="How a game's simulator refreshes its view after each command: rebuilding "
                         "only what the command changed (wesnoth_core.ViewCache) or the whole view; "
                         "the same view either way (a timing switch).")
    ap.add_argument("--rust-stage", action=argparse.BooleanOptionalAction, default=True,
                    help="Shared inference: the server's host work per batch in Rust "
                         "(tools/serve_stage.py), the same bytes as the Python path.")
    ap.add_argument("--server-memory", action=argparse.BooleanOptionalAction, default=True,
                    help="Shared inference: the server keeps each game-side's memory state on "
                         "the device between its decisions (a model with a memory) instead of "
                         "the state crossing the wire both ways at every decision.")
    ap.add_argument("--bf16-residual", action="store_true",
                    help="Shared inference: the servers run the packed trunk's residual stream "
                         "in bf16 (half the trunk's elementwise traffic). It changes the "
                         "rounding, so it is for self-play generation, never a strength match; "
                         "the games record it (infer_bf16_residual) and an outdir never mixes "
                         "it.")
    ap.add_argument("--infer-fp16", action="store_true",
                    help="Shared inference: the servers autocast to float16 instead of bfloat16 "
                         "(eval_inference_server --infer-fp16), for a GPU without bf16 matrix units; "
                         "on a ROCm build the packed trunk then runs the HIP varlen kernel "
                         "(wesnoth_ai/hip_kernels.py). Another rounding than bf16's: the games "
                         "record it (infer_fp16) and an outdir never mixes it.")
    ap.add_argument("--fused-relu", action="store_true",
                    help="Shared inference: the servers run the packed trunk's first "
                         "feed-forward linear, its bias and the ReLU in one cuBLASLt call. It may "
                         "change the rounding, so it is for self-play generation, never a "
                         "strength match; the games record it (infer_fused_relu) and an outdir "
                         "never mixes it. Not with --compile-packed.")
    for side in ("a", "b"):
        ap.add_argument(f"--fp8-inference-{side}", action="store_true",
                        help=f"Shared inference: side {side.upper()}'s servers run the packed trunk's "
                             "linear layers on float8 e4m3 operands (wesnoth_ai/fp8_inference.py), on "
                             "the bf16 residual stream (with --bf16-residual). A rounding change, for "
                             "self-play generation and its play check only, never a strength match; the "
                             f"games record it (infer_fp8_{side}) and an outdir never mixes it. With one "
                             "side only, the two sides take separate servers.")
    ap.add_argument("--priors-only", action="store_true",
                    help="Shared inference: the servers compute and send the policy's priors "
                         "alone (no value, no belief, no optional head): what a raw player "
                         "reads. The priors are the same bits either way.")
    ap.add_argument("--inference-profile-batches", type=int, default=0,
                    help="Shared inference: each server profiles this many production batches "
                         "under torch.profiler after --inference-profile-after, the summary in "
                         "its stats under 'profile' (tools/server_profile.py). Not for timing.")
    ap.add_argument("--inference-profile-after", type=int, default=200)
    ap.add_argument("--inference-timeline-s", type=float, default=0.0,
                    help="Shared inference: each server appends its counters every this many seconds "
                         "to .inference_server_<tag>.timeline.jsonl (0: none).")
    ap.add_argument("--inference-servers", type=int, default=1,
                    help="Inference server PROCESSES per distinct checkpoint "
                         "(default 1). The eval path is bound by one server's "
                         "per-batch cycle, most of which is a fixed GPU launch "
                         "cost, so a second process on the same GPU raises the "
                         "ceiling; games are handed to servers round-robin. "
                         "Costs one model copy of VRAM per extra process.")
    ap.add_argument("--inference-pipelined", action=argparse.BooleanOptionalAction, default=False,
                    help="Shared inference: each server launches its next batch before completing the "
                         "one on the device and collects it while the device runs "
                         "(eval_inference_server --pipelined, tools/serve_pipelined.py). A timing "
                         "switch: the same replies for a given batch; recorded in each server's info.")
    ap.add_argument("--inference-window-ms", type=float, default=1.5,
                    help="Shared inference: after a first request, how long "
                         "the server collects more before one forward.")
    ap.add_argument("--inference-max-batch", type=int, default=None,
                    help="Shared inference: leaves per forward (default: "
                         "--jobs; with one decision in flight per worker a "
                         "larger value is inert).")
    ap.add_argument("--per-game-timeout-min", type=float, default=20.0,
                    help="Kill a single game that overruns; its slot is "
                         "skipped and the run continues.")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv[1:])
    sims_a = (args.mcts_sims if args.mcts_sims_a is None
              else args.mcts_sims_a)
    sims_b = (args.mcts_sims if args.mcts_sims_b is None
              else args.mcts_sims_b)
    if (args.plan_a and sims_a <= 0) or (args.plan_b and sims_b <= 0):
        # Refuse up front (review C15): elo_eval_game rejects this
        # combination per game, so a default-sims batch would fail
        # every child yet exit 0.
        ap.error("--plan-a/--plan-b require that side's sims > 0")
    if args.pt_args and not (args.plan_a or args.plan_b):
        ap.error("--pt-args is inert without --plan-a/--plan-b")
    if ((args.raw_temperature_a is not None and sims_a > 0)
            or (args.raw_temperature_b is not None and sims_b > 0)):
        ap.error("--raw-temperature-a/-b apply to a side at sims 0 only")
    from tools.eval_procedure import decision_log_refusal, end_turn_refusal
    for _side, _spec, _sims, _temp in (("a", args.spec_a, sims_a, args.raw_temperature_a),
                                       ("b", args.spec_b, sims_b, args.raw_temperature_b)):
        _why = end_turn_refusal(_side, _spec, _sims, _temp,
                                getattr(args, f"raw_end_turn_offset_{_side}"))
        if _why is not None:
            ap.error(_why)
    if args.log_memories:
        if not args.log_decisions:
            ap.error("--log-memories keeps the memory of each logged decision: it needs --log-decisions")
        args.server_memory = False
    if args.log_beside < 0 or (args.log_beside and not args.log_decisions):
        ap.error("--log-beside draws at each logged decision: it needs --log-decisions")
    if args.stop_decided and not (args.log_decisions and 0 < args.stop_decided < 1 and 0 < args.play_out <= 1):
        ap.error("--stop-decided takes an estimate between 0 and 1, reads it from the players' decision logs "
                 "(--log-decisions), and leaves a share of the games to be played out (--play-out)")
    if args.stop_after < 0 or (args.stop_after and not args.stop_decided):
        ap.error("--stop-after is a number of commands and goes with --stop-decided")
    if args.log_decisions:
        _why = decision_log_refusal((("a", args.spec_a, sims_a, args.raw_temperature_a),
                                     ("b", args.spec_b, sims_b, args.raw_temperature_b)))
        if _why is not None:
            ap.error(_why)
    if args.label_a == args.label_b:
        ap.error("--label-a and --label-b must differ (result files and "
                 "the workers' per-side policy cache are keyed by label)")
    if args.shared_inference:
        _check_shared_inference_args(ap, args, sims_a, sims_b)
    elif args.fp8_inference_a or args.fp8_inference_b:
        ap.error("--fp8-inference-a/-b are the inference servers' switches: with --shared-inference")
    if args.worker_games < 1:
        ap.error("--worker-games must be at least 1")
    if args.worker_games > 1 and not (args.persistent_workers and args.shared_inference):
        # A per-process player's policy is cached per worker and would be
        # shared by the games of one process.
        ap.error("--worker-games above 1 needs --persistent-workers --shared-inference")
    if args.device == "cpu" and (args.infer_bf16 or args.infer_compile):
        # Refuse up front: every child would refuse per game.
        ap.error("--infer-bf16/--infer-compile require a cuda device")
    if args.infer_fp16 and (args.device == "cpu" or not args.shared_inference or args.infer_bf16):
        ap.error("--infer-fp16 is the shared servers' precision: with --shared-inference on a cuda "
                 "device, in place of --infer-bf16")
    _any_tcs = (
        (sims_a > 0 and not args.plan_a
         and not (args.no_turn_search or args.no_turn_search_a))
        or (sims_b > 0 and not args.plan_b
            and not (args.no_turn_search or args.no_turn_search_b)))
    if args.ts_args and not _any_tcs:
        ap.error("--ts-args is inert without a TCS arm")
    if args.ts_args:
        _ts_known = {"--turn-alt": int, "--turn-rounds": int,
                     "--turn-fast-rounds": int,
                     "--turn-reval-salts": int,
                     "--turn-min-delta": float,
                     "--turn-max-spine": int,
                     "--turn-full-prob": float,
                     "--turn-project": str,
                     "--turn-project-halfturns": int,
                     "--turn-project-max-actions": int,
                     "--turn-target-link": str,
                     "--turn-target-beta": float,
                     "--turn-boundary-frame": str}
        from tools.turn_search_config import TS_CHOICES
        _ts_toks = args.ts_args.split()
        _p = None
        for t in _ts_toks:
            if _p is not None:
                if _p in TS_CHOICES and t not in TS_CHOICES[_p]:
                    ap.error(f"--ts-args: bad value {t!r} for "
                             f"{_p} (choices: {TS_CHOICES[_p]})")
                try:
                    _ts_known[_p](t)
                except ValueError:
                    ap.error(f"--ts-args: bad value {t!r} for {_p}")
                _p = None
                continue
            if t not in _ts_known:
                ap.error(f"--ts-args: unknown knob {t!r} "
                         f"(known: {sorted(_ts_known)})")
            _p = t
        if _p is not None:
            ap.error("--ts-args: trailing knob without a value")
    if args.pt_args:
        # Validate forwarded knobs up front (review C16 round 3): a
        # typo would make every child exit 2 while the batch still
        # returned 0.
        from tools.plan_tournament import PT_KNOB_KEYS
        _known = {"--pt-" + k.replace("_", "-") for k in PT_KNOB_KEYS}
        _types = {"--pt-challengers": int, "--pt-redraws": int,
                  "--pt-cert-depth": int, "--pt-cert-redraws": int,
                  "--pt-budget-forwards": int,
                  "--pt-margin-band": float, "--pt-beta-max": float,
                  "--pt-margin-ref": float, "--pt-depths": str}
        toks = args.pt_args.split()
        pending = None
        for t in toks:
            if pending is not None:
                try:
                    if pending == "--pt-depths":
                        [int(x) for x in t.split(",")]
                    else:
                        _types[pending](t)
                except ValueError:
                    ap.error(f"--pt-args: bad value {t!r} for "
                             f"{pending} (round-6 C6: a mistyped "
                             f"value would kill every child)")
                pending = None
                continue
            if t not in _known:
                ap.error(f"--pt-args: unknown knob {t!r} "
                         f"(known: {sorted(_known)})")
            pending = t
        if pending is not None:
            ap.error("--pt-args: trailing knob without a value")
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    early = started_early()
    if not early:
        _check_specs(args)
    args.outdir.mkdir(parents=True, exist_ok=True)
    # The concurrency decision is always logged WITH its derivation
    # (user 2026-08-28): retro-judging a box's throughput needs the
    # inputs of the choice, not just the number. Peak-RSS lines at
    # game completion are the other half of that audit.
    from tools.host_resources import auto_jobs
    _auto, how = auto_jobs(
        per_job_mb=args.per_job_mb,
        # Shared inference: the workers hold no model, so no VRAM, and
        # they wait on the server two thirds of the time, so 1.25 per
        # core keeps the server's batches full (docs/box_specs.md
        # 2026-09-11: 20 workers on 16 cores 94 s, 32 workers 125 s).
        threads_per_job=(0.8 if args.shared_inference else 2),
        per_job_vram_mb=(None if args.device == "cpu" or args.shared_inference
                         else args.per_job_vram_mb))
    if args.jobs is None:
        jobs = _auto
        log.info("auto-sized --jobs: %s", how)
    else:
        jobs = max(1, args.jobs)
        log.info("explicit --jobs %d (auto would pick: %s)",
                 jobs, how)
    # Every concurrent game needs its own headroom: before a game starts,
    # the free memory must cover min_free for it and for each game not yet
    # running. The running games already hold theirs, in the free memory
    # read; counting them again (min_free times every job) refused, on a
    # 64 GB box, any match above about 90 games in flight once its
    # persistent workers held their memory.
    min_free = args.min_free_mb
    if min_free is None:
        min_free = (SHARED_INFERENCE_MIN_FREE_MB if args.shared_inference
                    else DEFAULT_MIN_FREE_MB)
    # Started before its turn (tools/early.py), the match has its workers and its servers get going now; they
    # wait for the networks as it does.
    worker_pool, opened = None, {}
    server_key_of = server_keys(args)
    if early:
        if args.persistent_workers:
            worker_pool = _worker_pool(args, jobs)
            worker_pool.start(min(jobs, args.games))
        if args.shared_inference:
            opened = {place: _open_server(args, jobs, place, server_key_of, early=True)
                      for place in _server_places(args, server_key_of)}
        try:
            wait_for_turn()
            _check_specs(args)
        except BaseException:
            _shutdown_servers({place: [h] for place, h in opened.items()})
            if worker_pool is not None:
                worker_pool.shutdown()
            raise
    deadline = time.perf_counter() + args.time_budget_min * 60.0
    _peak_rss: dict = {}   # pid -> max sampled RSS (MB), best effort
    # failed: games that ended without a result file (each leaves a
    # failure record); timed_out: games killed on the per-game timeout
    # (each leaves a no-result artifact, like a capped game).
    played = failed = timed_out = 0
    server_died = False
    max_extra = (args.games // 2 if args.max_extra_games is None
                 else args.max_extra_games)

    # TCS knob dict this run plays (None when no TCS arm) --
    # computed ONCE from the torch-free config module (round-37
    # C3: importing it via elo_eval_game/turn_search pulled torch
    # + the sim stack into the driver the memory guard sizes, and
    # the raw-mode resume imported it for nothing).
    _want_tc = None
    if _any_tcs:
        from types import SimpleNamespace
        from tools.turn_search_config import (ts_config_from_args,
                                              turn_knobs_dict)
        _tn0 = SimpleNamespace()
        _tt0 = (args.ts_args or "").split()
        for k_, v_ in zip(_tt0[0::2], _tt0[1::2]):
            setattr(_tn0, k_.lstrip("-").replace("-", "_"), v_)
        _want_tc = turn_knobs_dict(ts_config_from_args(_tn0))
    # Procedure pre-scan (review C14 round 3): scan_slots counts
    # existing files as results WITHOUT launching a child, so the
    # per-game procedure guard never fires for them -- a stale-
    # estimand outdir would be silently reused. Refuse here.
    from tools.eval_procedure import procedure_of
    want = tuple(procedure_of(sims, getattr(args, f"plan_{side}"),
                              args.no_turn_search or getattr(args, f"no_turn_search_{side}"),
                              getattr(args, f"raw_temperature_{side}"), getattr(args, f"gumbel_root_{side}"),
                              raw_end_turn_offset=getattr(args, f"raw_end_turn_offset_{side}"))
                 for side, sims in (("a", sims_a), ("b", sims_b)))
    # Hex-basis pre-scan (see BASES): per-process bases are read from
    # the checkpoints here; under shared inference the servers report
    # theirs once launched (below), and the scan repeats there.
    want_bases = want_terrains = None
    if not args.shared_inference:
        want_bases = _want_bases(args, _checkpoint_basis)
        want_terrains = _want_terrains(args, _checkpoint_terrain)
    # The checkpoint each side plays and the faction every game forces
    # (see checkpoint_refusal, faction_refusal).
    _sha_of = {spec: spec_sha256(spec) for spec in {args.spec_a, args.spec_b}}
    want_ckpts = (_sha_of[args.spec_a], _sha_of[args.spec_b])
    want_memories = _want_memories(args)
    _refuse_a_changed_reference(args, _sha_of)
    from wesnoth_ai.rules import scenario_pool
    want_faction = forced_faction_tag(scenario_pool.FORCED_FACTION)
    for f in sorted(args.outdir.glob("game_*.json")):
        try:
            prev = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 -- unreadable = replayed
            continue
        if want_bases is not None:
            _why = basis_refusal(f.name, prev, want_bases)
            if _why is not None:
                raise SystemExit(_why)
            _why = terrain_refusal(f.name, prev, want_terrains)
            if _why is not None:
                raise SystemExit(_why)
        got = (prev.get("procedure_a"), prev.get("procedure_b"))
        if prev.get("max_turns") != args.max_turns:
            raise SystemExit(
                f"{f.name} was played at max_turns="
                f"{prev.get('max_turns')} but this run uses "
                f"{args.max_turns}: the horizon decides decisive-"
                f"vs-absence, so estimands don't mix -- fresh "
                f"outdir (round-24 C9).")
        # Absent field = the simulator's default then (2,000 since 2026-07).
        from tools.wesnoth_sim import WesnothSim
        _cap = WesnothSim.DEFAULT_MAX_ACTIONS_PER_SIDE
        if prev.get("max_actions_per_side", _cap) != _cap:
            raise SystemExit(
                f"{f.name} was played with a {prev.get('max_actions_per_side')}-action cap per "
                f"side, this run with {_cap}: the cap is a second horizon -- fresh outdir.")
        _why = stop_refusal(f.name, prev, args.stop_decided, args.stop_after)
        if _why is not None:
            raise SystemExit(_why)
        if bool(prev.get("decisions_logged", False)) != args.log_decisions:
            raise SystemExit(
                f"{f.name} was played with decisions_logged={bool(prev.get('decisions_logged', False))} "
                f"but this run uses {args.log_decisions}: an outdir's games either all carry "
                f"their decision log or none does. Use a fresh outdir.")
        # Absent field = 1: every pre-flag result was B=1.
        if prev.get("mcts_batch", 1) != args.mcts_batch_size:
            raise SystemExit(
                f"{f.name} was played at leaf-batch B="
                f"{prev.get('mcts_batch', 1)} but this run uses "
                f"B={args.mcts_batch_size}: batched search explores "
                f"differently, refusing to mix. Use a fresh outdir.")
        # Combat-luck regime (absent = the pre-2026-09-13 shared
        # stream). The per-game guard in elo_eval_game only fires on
        # slots it is about to SKIP, so a resume into an old outdir
        # would otherwise append per-game-stream games beside shared-
        # stream ones without a word.
        _prev_epoch = int(prev.get("observation_epoch", 1))
        if _prev_epoch != int(OBSERVATION_EPOCH):
            raise SystemExit(
                f"{f.name} was played under observation epoch {_prev_epoch} but this "
                f"sim is {OBSERVATION_EPOCH}: the players saw different games, refusing "
                f"to mix (constants.OBSERVATION_EPOCH). Use a fresh outdir.")
        _want_cs = ("shared" if args.shared_combat_stream
                    else "per_game")
        if prev.get("combat_stream", "shared") != _want_cs:
            raise SystemExit(
                f"{f.name} was played on combat_stream="
                f"{prev.get('combat_stream', 'shared')} but this run "
                f"uses {_want_cs}: the shared stream gives every game "
                f"the same luck vector, so the two are different "
                f"estimands. Use a fresh outdir.")
        for _fld, _want in precision_wants(args).items():
            if _want is not None and bool(prev.get(_fld, False)) != _want:
                raise SystemExit(
                    f"{f.name} was played with {_fld}={bool(prev.get(_fld, False))} but this run "
                    f"uses {_want}: numerics differ, refusing to mix. Use a fresh outdir.")
        # Shared-inference forwards are batched (and packed on cuda):
        # different numerics from the per-process single-sample
        # forward. Absent = per-process. The packed-trunk field is
        # checked once the servers report it (below).
        if bool(prev.get("shared_inference", False)) != bool(args.shared_inference):
            raise SystemExit(
                f"{f.name} was played with shared_inference="
                f"{bool(prev.get('shared_inference', False))} but this "
                f"run uses {bool(args.shared_inference)}: batched "
                f"forwards have different numerics, refusing to mix. "
                f"Use a fresh outdir.")
        if got == want and (args.plan_a or args.plan_b):
            # Same procedure but possibly different --pt-* knobs: a
            # chunked resume must not mix plan-tournament configs in
            # one outdir (round-5 C8; the per-game guard only fires
            # on slots it is about to SKIP, not on new slots writing
            # a different config alongside). The lazy import pulls
            # torch only in plan mode, where children pay it anyway.
            from types import SimpleNamespace
            ns = SimpleNamespace()
            toks = (args.pt_args or "").split()
            for k_, v_ in zip(toks[0::2], toks[1::2]):
                setattr(ns, k_.lstrip("-").replace("-", "_"), v_)
            from tools.plan_tournament import pt_knobs_dict
            cur = _pt_config(ns)
            cur_knobs = None if cur is None else pt_knobs_dict(cur)
            if "pt_config" in prev and prev["pt_config"] != cur_knobs:
                raise SystemExit(
                    f"{f.name} was played under a different --pt-* "
                    f"config: estimands don't mix -- fresh outdir.")
        if got != want:
            # Legacy files without procedure fields refuse too
            # (round-4 C11: the eval-side guard treats (None,None)
            # as a mismatch; the batch must not be laxer).
            raise SystemExit(
                f"{f.name} holds procedure {got} but this run is "
                f"{want}: estimands don't mix -- use a fresh outdir.")
        if _any_tcs or "turn_config" in prev:
            # TCS knob parity (round-32 C3): the frame the leg
            # trains with is part of the estimand. _want_tc is
            # computed ONCE, torch-free (round-37 C3).
            if prev.get("turn_config") != _want_tc:
                raise SystemExit(
                    f"{f.name} was played under a different "
                    f"turn-search config: estimands don't mix -- "
                    f"use a fresh outdir (round-32 C3).")
        for _why in (checkpoint_refusal(f.name, prev, want_ckpts),
                     faction_refusal(f.name, prev, want_faction),
                     memory_refusal(f.name, prev, want_memories)):
            if _why is not None:
                raise SystemExit(_why)

    n_results, n_nores, pending, extra = scan_slots(
        args.outdir, args.label_a, args.label_b, args.games,
        args.seed_base, max_extra)
    log.info("%d results done, %d no-result (replacements used "
             "%d/%d), %d pending, %d concurrent, device=%s",
             n_results, n_nores, extra, max_extra, len(pending),
             jobs, args.device)

    workers_up = worker_pool is not None
    if args.persistent_workers and worker_pool is None:
        worker_pool = _worker_pool(args, jobs)
        # They start while the servers do, where the memory for every game at once is there; else the loop below
        # says what is missing.
        at_once = min(jobs, len(pending))
        fm = free_mb()
        workers_up = fm is None or fm >= min_free * at_once
        if workers_up:
            worker_pool.start(at_once)

    # Shared inference: one server per distinct checkpoint (both sides
    # of a same-spec match share one). The server reports its
    # effective precision path; every game records it, and existing
    # files must agree with it.
    servers: dict = {}
    shared_bf16 = shared_packed = False
    if args.shared_inference:
        keys = list(dict.fromkeys(server_key_of.values()))
        places = _server_places(args, server_key_of)
        try:
            # Together: each takes seconds to load. Those that came up are held in `servers`, to be shut down,
            # before the failure of another is raised.
            with ThreadPoolExecutor(len(places)) as starting:
                starts = {place: starting.submit(opened[place].begin) if place in opened
                          else starting.submit(_open_server, args, jobs, place, server_key_of) for place in places}
            for (k, j), start in starts.items():
                if start.exception() is None:
                    handle = start.result()
                    servers.setdefault(keys[k], []).append(handle)
                    log.info("inference server %d/%d for %s at %s: %s", k, j, keys[k][0],
                             handle.address, handle.info)
            for start in starts.values():
                start.result()
            infos = {(bool(h.info["infer_bf16"]), bool(h.info["packed_trunk"]),
                      bool(h.info.get("infer_fp16", False)))
                     for hs in servers.values() for h in hs}
            if len(infos) != 1:
                raise SystemExit(f"the inference servers disagree on precision "
                                 f"{sorted(infos)}; one match, one numerics path")
            shared_bf16, shared_packed, _shared_fp16 = infos.pop()
            # The games record the checkpoint their server loaded; the
            # pre-scan and the timeout artifacts use the driver's read.
            for (spec, _fp8), hs in servers.items():
                for h in hs:
                    if h.info.get("checkpoint_sha256") != _sha_of[spec]:
                        raise SystemExit(
                            f"the inference server for {spec} loaded checkpoint "
                            f"{h.info.get('checkpoint_sha256')} but the driver read "
                            f"{_sha_of[spec]}: the file changed on disk between the two "
                            f"reads. Re-run once it no longer changes.")
            # A served side plays in the server's basis (its
            # checkpoint's flag) unless the CLI flag forces the subset.
            first_server = {spec: hs[0] for (spec, _fp8), hs in servers.items()}
            want_bases = _want_bases(
                args, lambda spec: ("relset" if first_server[spec].info.get("relevant_set")
                                    else "full"))
            want_terrains = _want_terrains(
                args, lambda spec: ("set" if first_server[spec].info.get("terrain_multi_hot")
                                    else "class"))
            for f in sorted(args.outdir.glob("game_*.json")):
                try:
                    prev = json.loads(f.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001 -- unreadable = replayed
                    continue
                for _fld, _want in (("infer_bf16", shared_bf16),
                                    ("infer_packed_trunk", shared_packed)):
                    if bool(prev.get(_fld, False)) != _want:
                        raise SystemExit(
                            f"{f.name} was played with {_fld}="
                            f"{bool(prev.get(_fld, False))} but the servers "
                            f"run {_want}: numerics differ, refusing to mix. "
                            f"Use a fresh outdir.")
                _why = basis_refusal(f.name, prev, want_bases)
                if _why is not None:
                    raise SystemExit(_why)
                _why = terrain_refusal(f.name, prev, want_terrains)
                if _why is not None:
                    raise SystemExit(_why)
        except BaseException:
            _shutdown_servers(servers)
            if worker_pool is not None:
                worker_pool.shutdown()
            raise

    def launch(slot):
        i, side_a, seed, _out, _gen = slot
        cmd = [sys.executable, "-u", str(GAME_SCRIPT),
               args.label_a, args.spec_a, args.label_b, args.spec_b,
               str(side_a), str(seed), str(args.outdir),
               "--mcts-sims", str(args.mcts_sims),
               "--max-turns", str(args.max_turns),
               "--device", args.device]
        if args.mcts_sims_a is not None:
            cmd += ["--mcts-sims-a", str(args.mcts_sims_a)]
        if args.mcts_sims_b is not None:
            cmd += ["--mcts-sims-b", str(args.mcts_sims_b)]
        if args.value_center_a:
            cmd += ["--value-center-a", str(args.value_center_a)]
        if args.value_center_b:
            cmd += ["--value-center-b", str(args.value_center_b)]
        if args.shared_combat_stream:
            cmd.append("--shared-combat-stream")
        if args.relevant_set_a:
            cmd.append("--relevant-set-a")
        if args.relevant_set_b:
            cmd.append("--relevant-set-b")
        if not args.gumbel_root_a:
            cmd.append("--no-gumbel-root-a")
        if not args.gumbel_root_b:
            cmd.append("--no-gumbel-root-b")
        if args.raw_temperature_a is not None:
            cmd += ["--raw-temperature-a", str(args.raw_temperature_a)]
        if args.raw_temperature_b is not None:
            cmd += ["--raw-temperature-b", str(args.raw_temperature_b)]
        for side in ("a", "b"):
            offset = getattr(args, f"raw_end_turn_offset_{side}")
            if offset:
                cmd += [f"--raw-end-turn-offset-{side}", str(offset)]
            memory = getattr(args, f"memory_{side}")
            if memory is not None:
                cmd += [f"--memory-{side}", str(memory)]
        if args.mcts_batch_size != 1:
            cmd += ["--mcts-batch-size", str(args.mcts_batch_size)]
        if args.view_refresh != "incremental":
            cmd += ["--view-refresh", args.view_refresh]
        if args.log_decisions:
            cmd.append("--log-decisions")
        if args.log_memories:
            cmd.append("--log-memories")
        if args.log_beside:
            cmd += ["--log-beside", str(args.log_beside)]
        if args.stop_decided:
            cmd += ["--stop-decided", str(args.stop_decided)]
            if args.stop_after:
                cmd += ["--stop-after", str(args.stop_after)]
            if i < played_out(args.games, args.play_out):
                cmd.append("--play-out")
        if servers:
            # The servers' effective precision, stated explicitly so
            # the game records what ran (elo_eval_game checks it
            # against the server's hello).
            for side, spec in (("a", args.spec_a), ("b", args.spec_b)):
                if spec != "dummy":
                    # Spread the games over the servers WITHOUT lining
                    # the assignment up with the side swap: slots
                    # alternate side_a, so `i % 2` would send every
                    # A-plays-side-1 game to one server and every
                    # A-plays-side-2 game to another, confounding any
                    # difference between the servers with the side.
                    handles = servers[server_key_of[side]]
                    cmd += [f"--inference-address-{side}",
                            handles[(i // 2) % len(handles)].address]
            cmd += ["--infer-bf16" if shared_bf16 else "--no-infer-bf16",
                    "--no-infer-compile",
                    "--infer-packed-trunk" if shared_packed
                    else "--no-infer-packed-trunk"]
        else:
            if args.infer_bf16 is not None:
                cmd.append("--infer-bf16" if args.infer_bf16
                           else "--no-infer-bf16")
            if args.infer_compile is not None:
                cmd.append("--infer-compile" if args.infer_compile
                           else "--no-infer-compile")
        if args.no_turn_search:
            cmd.append("--no-turn-search")
        if args.no_turn_search_a:
            cmd.append("--no-turn-search-a")
        if args.no_turn_search_b:
            cmd.append("--no-turn-search-b")
        if args.plan_a:
            cmd.append("--plan-a")
        if args.plan_b:
            cmd.append("--plan-b")
        if args.pt_args:
            # =-joined so a value with a leading '-' (e.g. a
            # negative --pt-margin-band) survives the child's
            # argparse (round-27 C5: space-separated, every child
            # exited 2 and the batch still returned 0). The strict
            # knob/value alternation is validated at parse time.
            _toks = args.pt_args.split()
            cmd.extend(f"{k}={v}"
                       for k, v in zip(_toks[0::2], _toks[1::2]))
        if args.ts_args:
            _toks = args.ts_args.split()
            cmd.extend(f"{k}={v}"
                       for k, v in zip(_toks[0::2], _toks[1::2]))
        # Per-child stderr FILE, never an undrained PIPE (round-28
        # C3: a chatty child filled the 64KB pipe buffer, blocked
        # on write() forever, and was killed by the per-game
        # timeout -- every game "timed out" while finishing in
        # seconds standalone). Dot-prefixed so the game_*.json
        # globs never see it.
        if worker_pool is not None:
            handle, errf = worker_pool.submit(
                [str(GAME_SCRIPT)] + cmd[3:],
                game_tag=f"{i}_{seed}")
            return handle, time.perf_counter(), slot, errf
        errf = open(args.outdir / f".stderr_{i}_{seed}.log", "w+b")
        return (subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                 stderr=errf),
                time.perf_counter(), slot, errf)

    # Provenance for timeout artifacts (round-32 C5): the file a
    # kill leaves behind must satisfy the per-file and pre-scan
    # guards on later chunks, or the slot is re-launched with no
    # bound on every resume.
    _prov = {"label_a": args.label_a, "label_b": args.label_b,
             "procedure_a": want[0], "procedure_b": want[1],
             "max_turns": args.max_turns, "pt_config": None,
             "turn_config": None,
             # The pre-scan and per-game guards read these three with
             # absent = B 1 / fp32 / eager; an artifact without them
             # aborted every resume of a cuda outdir (2026-09-04 review).
             "mcts_batch": args.mcts_batch_size,
             "decisions_logged": bool(args.log_decisions),
             "stop_decided": args.stop_decided or None,
             "stop_after": args.stop_after or None,
             "infer_bf16": (shared_bf16 if servers
                            else _effective_precision(args, "infer_bf16")),
             "infer_compile": (bool(args.compile_packed) if servers
                               else _effective_precision(args, "infer_compile")),
             "infer_bf16_residual": bool(args.bf16_residual and servers),
             "infer_fused_relu": bool(args.fused_relu and servers),
             "infer_fp16": bool(args.infer_fp16 and servers),
             "infer_fp8_a": bool(args.fp8_inference_a and servers),
             "infer_fp8_b": bool(args.fp8_inference_b and servers),
             "shared_inference": bool(servers),
             "infer_packed_trunk": shared_packed,
             "combat_stream": ("shared" if args.shared_combat_stream
                               else "per_game"),
             # The sim's observation epoch, as elo_eval_game records it:
             # an artifact without it reads as epoch 1 to elo_collect
             # and blocks the whole dir as a MIXED estimand.
             "observation_epoch": int(OBSERVATION_EPOCH),
             # Search knobs that change the player; None when no side
             # searches, matching what elo_eval_game writes -- an
             # artifact that omitted them would read as a MIXED
             # estimand to elo_collect and block the whole dir.
             "value_center_a": (args.value_center_a if sims_a > 0
                                else None),
             "value_center_b": (args.value_center_b if sims_b > 0
                                else None),
             "moves_left_utility": (
                 float(os.environ.get("ELO_MOVES_LEFT_UTILITY", "0") or 0)
                 if (sims_a > 0 or sims_b > 0) else None),
             # The effective hex basis and terrain view per side (see
             # BASES, TERRAIN_VIEWS).
             "basis_a": want_bases[0], "basis_b": want_bases[1],
             "terrain_a": want_terrains[0], "terrain_b": want_terrains[1],
             # The memory slots per side (see memory_refusal).
             "memory_a": want_memories[0], "memory_b": want_memories[1],
             # The checkpoint per side and the forced faction (see
             # checkpoint_refusal, faction_refusal).
             "checkpoint_sha256_a": want_ckpts[0], "checkpoint_sha256_b": want_ckpts[1],
             "forced_faction": want_faction}
    if args.plan_a or args.plan_b:
        from types import SimpleNamespace
        from tools.plan_tournament import pt_knobs_dict
        _pn = SimpleNamespace()
        _ptt = (args.pt_args or "").split()
        for k_, v_ in zip(_ptt[0::2], _ptt[1::2]):
            setattr(_pn, k_.lstrip("-").replace("-", "_"), v_)
        _pc = _pt_config(_pn)
        _prov["pt_config"] = (None if _pc is None
                              else pt_knobs_dict(_pc))
    if _any_tcs:
        _prov["turn_config"] = _want_tc

    def schedule_replacement(base_i, cur_gen):
        nonlocal extra
        if extra >= max_extra:
            return False
        extra += 1
        rs, rseed = replacement_slot_for(base_i, args.seed_base,
                                         cur_gen + 1)
        rout = args.outdir / result_name(args.label_a, args.label_b,
                                         rs, rseed)
        if not rout.exists():
            pending.append((base_i, rs, rseed, rout, cur_gen + 1))
        return True

    running = []
    stop = False
    sampled = 0.0                    # when the games' memory was last read
    try:
        # `stop` gates only ADMISSION; the loop keeps polling until
        # every in-flight child exits (bounded by the per-game
        # timeout kills below) -- returning with live children let
        # a resume run the same slots concurrently with orphans
        # (round-24 C7).
        while running or (pending and not stop):
            while pending and len(running) < jobs and not stop:
                dead = dead_servers(servers)
                if dead:
                    # Every game through a dead server fails: admit no
                    # more, drain the games in flight.
                    log.error("an inference server has exited; no new games, "
                              "draining %d in flight: %s", len(running), " | ".join(dead))
                    server_died = stop = True
                    break
                if time.perf_counter() > deadline:
                    log.info("time budget reached — no new games; "
                             "draining %d in flight", len(running))
                    stop = True
                    break
                fm = free_mb()
                # Workers that run already hold what their games take, but for a game's own.
                floor = min_free * (1 if workers_up else jobs - len(running))
                if fm is not None and fm < floor and not running:
                    # Only hard-stop when nothing is in flight; otherwise let
                    # the running games finish and free their memory first.
                    log.error(
                        "only %.0f MB free (need %.0f for %d job(s)). A torch "
                        "process below this thrashes instead of running. Close "
                        "applications or lower --jobs, then re-run; finished "
                        "games are kept.", fm, floor, jobs)
                    stop = True
                    break
                if fm is not None and fm < floor:
                    break                       # wait for a slot to free memory
                running.append(launch(pending.pop(0)))

            if not running:
                break
            if worker_pool is not None:
                worker_pool.wait(POLL_S)        # a game that ends leaves its place to the next at once
            else:
                time.sleep(POLL_S)
            # Peak-RSS sampling (best effort): --per-job-mb is an
            # assumption until a box has logged real numbers; the
            # "peak_rss" lines below are that record.
            try:
                import psutil                           # noqa: PLC0415
                look = time.perf_counter() - sampled >= POLL_S
                if look:
                    sampled = time.perf_counter()
                for _p, _t, _slot, _e in (running if look else ()):
                    _rss = (psutil.Process(_p.pid).memory_info().rss
                            / (1024 ** 2))
                    _peak_rss[_p.pid] = max(
                        _peak_rss.get(_p.pid, 0.0), _rss)
            except Exception:                           # noqa: BLE001
                pass
            for entry in list(running):
                proc, t0, (i, side_a, seed, out, gen), errf = entry
                elapsed = time.perf_counter() - t0
                if proc.poll() is None:
                    if elapsed > args.per_game_timeout_min * 60.0:
                        proc.kill()
                        proc.wait()
                        _close_err(errf)
                        running.remove(entry)
                        if (out.exists()
                                and outcome_of(out) != _UNREADABLE):
                            # The child PUBLISHED before the kill
                            # landed (interpreter teardown takes
                            # ~0.3-0.6s after os.replace; round-33
                            # C1): keep the real result instead of
                            # clobbering a decisive game into an
                            # absence.
                            played += 1
                            if outcome_of(out) in ("win", "loss"):
                                n_results += 1
                            else:
                                n_nores += 1
                                schedule_replacement(i, gen)
                            log.info(
                                "game %d finished inside the kill "
                                "window (%s); result kept", i,
                                outcome_of(out))
                            continue
                        timed_out += 1
                        # Persist the kill as a no-result artifact
                        # (round-32 C5: an empty slot was re-
                        # launched identically on EVERY resume --
                        # observed 27/40 timeouts in the leg-5
                        # verdict -- with no bound and no
                        # replacement). Atomic, so a Ctrl-C here
                        # cannot leave a truncated file.
                        _art = dict(_prov, side_a=side_a, seed=seed,
                                    outcome_a="timeout_kill",
                                    timeout_min=(
                                        args.per_game_timeout_min))
                        _tmpf = out.with_suffix(".json.tmp")
                        _tmpf.write_text(json.dumps(_art),
                                         encoding="utf-8")
                        os.replace(_tmpf, out)
                        n_nores += 1
                        _sched = schedule_replacement(i, gen)
                        log.warning(
                            "game %d (gen %d) timed out after %.0f "
                            "min; recorded as no-result, "
                            "replacement %s (guard %d/%d)", i, gen,
                            args.per_game_timeout_min,
                            "scheduled" if _sched else "guard spent",
                            extra, max_extra)
                    continue
                running.remove(entry)
                if getattr(proc, "collateral", False):
                    # Its worker was killed for another game's timeout: this
                    # game did not fail, it plays again from its slot.
                    _close_err(errf)
                    pending.insert(0, (i, side_a, seed, out, gen))
                    log.warning("game %d (side %d, seed %d) was stopped with its worker "
                                "(another game's timeout); it plays again", i, side_a, seed)
                    continue
                if proc.returncode == 0 and out.exists():
                    _close_err(errf)   # failure branch tails it instead
                    played += 1
                    if outcome_of(out) in ("win", "loss"):
                        n_results += 1
                    else:
                        # No-result absence: schedule ONE replacement
                        # slot past the base range, unless the guard is
                        # spent (bounded worst-case, user 2026-08-17).
                        n_nores += 1
                        if schedule_replacement(i, gen):
                            log.info("game %d (gen %d) was "
                                     "no-result (%s); same-side "
                                     "replacement gen %d scheduled "
                                     "(guard %d/%d)", i, gen,
                                     outcome_of(out), gen + 1,
                                     extra, max_extra)
                        else:
                            log.warning("game %d was no-result; guard "
                                        "exhausted (%d/%d) -- absence "
                                        "recorded, CI will widen", i,
                                        extra, max_extra)
                else:
                    failed += 1
                    err = _err_tail(errf)
                    rec = record_failure(args.outdir, args.label_a, args.label_b, side_a,
                                         seed, slot=i, gen=gen,
                                         returncode=proc.returncode, reason=err)
                    log.warning("game %d (side %d, seed %d) failed rc=%s, recorded in "
                                "%s: %s", i, side_a, seed, proc.returncode, rec.name,
                                err.strip()[-200:])
                _pk = _peak_rss.pop(proc.pid, None)
                log.info("game %d done in %.1f min%s (results=%d/%d "
                         "no_result=%d failed=%d timed_out=%d, %d pending, "
                         "%d in flight)", i, elapsed / 60.0,
                         (f", peak_rss {_pk:.0f}MB"
                          if _pk else ""), n_results,
                         args.games, n_nores, failed, timed_out, len(pending),
                         len(running))

    finally:
        for _proc, _t0, (_i, _sa, _sd, _out, _g), _errf in running:
            if _proc.poll() is None:
                _proc.kill()
                _proc.wait()
                log.warning("killed in-flight game %d at exit", _i)
                _close_err(_errf)
        if worker_pool is not None:
            worker_pool.shutdown()
        if servers:
            _log_server_stats(_shutdown_servers(servers))
    _summarize_worker_stages(args.outdir)
    total = len(list(args.outdir.glob("game_*.json")))
    # Report as a fraction, never a percentage or an extrapolation.
    log.info("chunk end: %d/%d RESULTS (%d no-result absences, "
             "replacements %d/%d; %d files) in %s (this chunk: %d "
             "played, %d failed, %d timed out)",
             n_results, args.games, n_nores, extra, max_extra, total,
             args.outdir, played, failed, timed_out)
    status = match_status(args.outdir, args.label_a, args.label_b, args.games,
                          args.seed_base, max_extra, failed=bool(failed or server_died))
    n_records = len(list(args.outdir.glob("failed_*.json")))
    if n_records:
        log.warning("%d game slot(s) of this outdir have failed at least once "
                    "(failed_*.json)", n_records)
    log.info("exit %d: %s", status, EXIT_MEANING[status])
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
