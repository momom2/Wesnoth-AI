"""The calibration reading: how much of a network's KL from the teaching
probe's players is its law's temperature, and how often its greedy decode
picks what the players picked. Registered in prereg.md (this folder), with
its "Changes before any reading".

What it reads, per network, at each of the probe's 4,956 decisions (the 8
held-out games, 15 game-sides; tools/pg_teach.py's probe, read by the
players' KL folder's own pass, k1_pair.py and k1_read.py):
- log q_tau of the logged action on the grid tau = 1.0, 0.9, ..., 0.4, in
  three forms (c1_step.py): (a) the raw player's own decoded law at
  temperature tau, which tempers the joint law (tools/raw_player.py's
  `pick_index`); (b) the joint law from the factors, tempered and normalized
  exactly; (c) each factor tempered on its own. The best tau of each is
  searched after the pass (c1_calc.py).
- the greedy decode as raw:t0 decodes (end_turn offset 0) and as the
  reference's raw:t0+eo-1.5 does (the offset from
  configs/reference_player.json): its action, whether it is the logged
  action, the network's own probability of it, and the top two priors' gap.
- each law's entropy on the grid, and the checks (c1_pass.py, "sanity").

One reading at a time: it takes c1_read.lock (c1_record.py) first and
refuses while another live reading holds it.

The guard (c1_guard.py) is asked before anything heavy: this script
imports torch and the model code only once the guard reads GO (the run
takes a step of 5,301 to 5,580, departure 15's averages have been probed,
its teaching process holds its first 100 counting steps, LEG_OPEN stands
and nothing else holds the reading). Once step 5,580 is logged the reading
ends, and every network not read is
recorded as not read, with why.

The code is read at GO (c1_code.py): the working tree's code must be HEAD's,
and at each network's start and end it must still be the same, or the
network's sanity fails. The probe runs only once the one-game check read
PASS for s1040, s1024 and leg4000 on that same code.

Networks, in this order unless named: s1040, s1024, leg4000, then leg5000
if its checkpoint exists when its turn comes. A network c1_readings.jsonl
holds already is skipped unless --again. A sanity FAIL, or an error, ends
the reading: the networks after it are recorded as not read.

Run through c1_read.cmd (Idle priority, 4 threads, K1_REPO and K1_RUNS),
from Bash with this folder's absolute path, one after another, each once
the one before it has ended (prereg.md, "Changes before any reading"):
    cmd //c '<this folder>\\c1_read.cmd --game s0678'     (the one-game check first)
    cmd //c '<this folder>\\c1_read.cmd'                   (the probe, every network in turn)
Each is followed by the summary (no torch): c1_sum.cmd.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import c1_code as CODE  # noqa: E402
import c1_record as REC  # noqa: E402
from c1_paths import k1_folder, repo  # noqa: E402

log = logging.getLogger("c1_read")
NETS = ("s1040", "s1024", "leg4000", "leg5000")
GAME_NETS = ("s1040", "s1024", "leg4000")     # the networks k1_rows/game_<net>.json holds game s0678 for
OPTIONAL = ("leg5000",)                       # read only if its checkpoint exists when its turn comes


def resolve_game(name: str, games: List[str]) -> str:
    """The probe game `name` names: itself, or the one probe game whose
    name holds it (s0678 names game_s0678_s0678b_s1_100679090)."""
    if name in games:
        return name
    hits = [g for g in games if name in g]
    if len(hits) != 1:
        raise SystemExit(f"{name} names {len(hits)} of the probe's games: {games}")
    return hits[0]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("nets", nargs="*", help=f"networks in turn (default {', '.join(NETS)})")
    ap.add_argument("--game", default=None, help="one probe game only, a check (rows to c1_checks.jsonl)")
    ap.add_argument("--again", action="store_true", help="read a network c1_readings.jsonl holds already")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    why = REC.take_lock(sys.argv[1:] if argv is None else list(argv))
    if why:
        log.error("refused: %s", why)
        return 2
    try:
        return read(args)
    finally:
        REC.release_lock()


def read(args) -> int:
    mode = "game" if args.game else "probe"
    nets = list(args.nets or (GAME_NETS if args.game else NETS))
    done = REC.done_nets(mode) if mode == "probe" and not args.again else set()
    todo = [n for n in nets if n not in done]
    log.info("start: mode %s, networks %s%s", mode, nets, f"; read already: {sorted(done)}" if done else "")
    checks = {}
    if mode == "probe":
        why, checks = REC.game_checks(GAME_NETS)
        if why:
            log.error("refused: %s", why)
            REC.not_read(mode, todo, f"refused: {why}", None)
            return 1
    k1_folder()
    import c1_guard as G
    guard = G.from_runs()
    try:
        guard.wait_clear("importing torch and the model code")
    except G.WindowOver as e:
        log.info("the reading ends before it starts: %s", e)
        REC.not_read(mode, todo, f"the window ended before the network's turn: {e}", guard.step())
        return 0
    try:
        code0 = CODE.identity(repo())
    except Exception as e:  # noqa: BLE001  recorded: nothing reads on code it cannot name
        log.exception("the code could not be read")
        REC.not_read(mode, todo, f"the code could not be read: {e!r}", guard.step())
        return 1
    why = CODE.same(code0, code0)                   # None unless the working tree's code differs from HEAD's
    for n in (GAME_NETS if mode == "probe" and why is None else ()):
        differs = CODE.same((checks[n].get("code_id") or {}).get("process"), code0)
        if differs:
            why = f"{n}'s one-game check ran on other code: {differs}"
            break
    if why:
        log.error("refused: %s", why)
        REC.not_read(mode, todo, f"refused: {why}", guard.step())
        return 1
    log.info("code: HEAD %s, digest %s (%d files)", code0["head"], code0["digest"][:12], code0["files"])
    try:
        import c1_pass as CP
        eo = reference_decode()
        log.info("the reference's end_turn offset %g", eo)
        config, listing, player_h = CP.setup(guard)
        game = resolve_game(args.game, listing[2]) if args.game else None
    except G.WindowOver as e:
        log.info("the window ended during the setup: %s", e)
        REC.not_read(mode, todo, f"the window ended during the setup: {e}", guard.step())
        return 0
    except (Exception, SystemExit) as e:  # noqa: BLE001  recorded, and the reading ends
        log.exception("the setup failed")
        REC.not_read(mode, todo, f"the setup failed: {e!r}", guard.step())
        return 1
    for i, net in enumerate(nets):
        after = [n for n in nets[i + 1:] if n not in done]
        if net in done:
            log.info("%s: c1_readings.jsonl holds it already; skipped (--again reads it again)", net)
            continue
        exists, path = CP.checkpoint_exists(net)
        if not exists:
            log.info("%s: no checkpoint at %s; not read", net, path)
            REC.not_read(mode, [net], f"no checkpoint at {path} when its turn came", guard.step())
            if net in OPTIONAL:
                continue
            REC.not_read(mode, after, f"the reading ended at {net}: no checkpoint", guard.step())
            return 1
        try:
            out = CP.read_net(net, mode, config, listing, game, eo, player_h, guard, code0)
        except G.WindowOver as e:
            log.info("%s: the window ended during its reading: %s", net, e)
            REC.not_read(mode, [net] + after, f"the window ended during the reading: {e}", guard.step())
            return 0
        except Exception as e:  # noqa: BLE001  recorded, and the reading ends: nothing else reads on broken code
            log.exception("%s: its reading failed", net)
            REC.not_read(mode, [net] + after, f"{net}'s reading failed: {e!r}", guard.step())
            return 1
        if out["sanity"]["verdict"] == "FAIL":
            REC.not_read(mode, after, f"{net}'s sanity failed: {out['sanity']['failed']}", guard.step())
            log.info("%s: sanity FAIL; the reading ends until the cause is found", net)
            return 1
    log.info("done at %s; the run's step %s", time.strftime("%H:%M:%S"), guard.step())
    return 0


def reference_decode() -> float:
    """The reference's end_turn offset (configs/reference_player.json): its
    decode must be the raw greedy one, raw:t0 with an offset."""
    import json
    from k1_read import REPO
    ref = json.loads((REPO / "configs" / "reference_player.json").read_text(encoding="utf-8"))
    d = ref["decode"]
    if float(d.get("raw_temperature", 0.0)) != 0.0 or int(d.get("mcts_sims", 0)) != 0:
        raise SystemExit(f"the reference's decode is not raw:t0 with an offset: {d}")
    return float(d.get("raw_end_turn_offset", 0.0))


if __name__ == "__main__":
    raise SystemExit(main())
