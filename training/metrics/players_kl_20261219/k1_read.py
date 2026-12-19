"""The KL from the teaching probe's players to any network, read with the
teaching's own probe machinery on the CPU in float32.

What it reads. The larger network's teaching (tools/pg_teach.py) holds out
the first `probe_games` (8) of its sample's order and reads them with
`TeachPass.read`: its `teacher_kl` is the mean over the 15 taught
game-sides' 4,956 decisions of (the logged log probability of the action
the player sampled, at temperature 1 under its masks) minus (the reading
network's masked log probability of that action), `step_readings`'
sums[2] / n. This script builds the same probe pass, from the run's own
config.json and the same games (the digest is held against the run's), on
a network loaded from any checkpoint, and reads it the way `read` does: the
same `_forward_group` over the same groups in the same order, forward only.
Beside the probe's readings it keeps each game-side's KL and each action
kind's, and every decision's difference (k1_rows/<net>.json).

The one difference from the run's probe: the device. The run reads on the
card under float16 autocast (config.json fp16: true); here the CPU reads
in float32 (GamePass autocasts only on CUDA). The packed trunk is used as
the run's config says (packed: true; on the CPU the per-segment path).

Networks (NET): `legNNNN` (the teaching's legs/step_00NNNN/pi.pt), `sNNNN`
(the simple loop's round_NNNN/pi.pt), or a checkpoint path. A network of
any architecture and unit-row version is served: `network_of` builds the
encoder and model from the checkpoint's own keys, and the replay encodes
the positions with the reading network's unit rows (PositionLoader's
`unit_row_version`), as tools/pg_game_pass.py does.

Modes:
- default: the probe's 15 game-sides, one row appended to readings.jsonl;
- --sanity: as default, and the row is held against probe.jsonl's row at
  the checkpoint's teaching step (leg4000 by default);
- --self-check: NET (sNNNN) reads one self-play game of round NNNN+1, which
  it played itself: the replay identity, the KL about 0 (checks.jsonl);
- --game NAME: one probe game only, for timing (checks.jsonl);
- several networks may be named: each is read in turn, and one that
  readings.jsonl already holds is skipped unless --again.

The guard (k1_guard.py) is asked before each checkpoint and each group, and
at every time step of a group; when it closes, the group is dropped and
read again once it opens.

Run through k1_read.cmd (Idle priority, 4 threads; it sets K1_REPO and
K1_RUNS, k1_paths.py), from Bash with this folder's absolute path:
    cmd //c '<this folder>\\k1_read.cmd --sanity'
    cmd //c '<this folder>\\k1_read.cmd s1024 s1040 s0992'
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from k1_paths import code_on_path, runs  # noqa: E402

REPO = code_on_path()
LOOP = runs().loop

from k1_guard import RUN, Interrupted, blocked, wait_clear  # noqa: E402
from tools.pg_game_pass import GamePassConfig  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_teach import TeachPass, games_digest, round_games, step_readings  # noqa: E402

log = logging.getLogger("k1_read")
THREADS = 4
KINDS = {0: "attack", 1: "move", 2: "recruit", 3: "end_turn"}
# The sanity bound, nats a decision: float16 autocast on the card against float32 here. The loop's replay
# identity under float16 serving read a root mean square difference of 0.003 to 0.004 nats a decision
# (tools/pg_game_pass.py's docstring, 5.7e-6 half mean square); the mean over 4,956 decisions moves far less
# unless float16 is biased. 0.005 is a bound on that mean, not a measured figure.
SANITY_NATS = 0.005


def checkpoint_path(net: str) -> Path:
    if net.startswith("leg") and net[3:].isdigit():
        return RUN / "legs" / f"step_{int(net[3:]):06d}" / "pi.pt"
    if net.startswith("s") and net[1:].isdigit():
        return LOOP / f"round_{int(net[1:]):04d}" / "pi.pt"
    return Path(net)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def code_version() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class ReadPass(TeachPass):
    """The teaching's probe pass, keeping each game-side's and each action
    kind's readings, and asking the guard at every time step."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.recompute = False                      # as `TeachPass.read` sets it
        self._side_of: Dict[int, object] = {}
        self._acc: Dict = {}

    def _forward_group(self, group):
        for g in group:
            for p in self.loader.side(g.file, g.side):     # the loader's own objects, which the pass reads
                self._side_of[id(p)] = g
        return super()._forward_group(group)

    def _step(self, positions, mems, w, z, logged):
        why = blocked()
        if why:
            raise Interrupted(why)
        out = super()._step(positions, mems, w, z, logged)
        diff, ce, error = out[2].tolist(), out[3].tolist(), out[4].tolist()
        for p, d, c, e in zip(positions, diff, ce, error):
            g = self._side_of[id(p)]
            a = self._acc.setdefault(g, {"d": [], "kind": [], "logp": [], "ce": 0.0, "error": 0.0})
            a["d"].append(d)
            a["kind"].append(int(p.action[1]))
            a["logp"].append(float(p.logp))
            a["ce"] += c
            a["error"] += e
        return out


def read(p: ReadPass) -> Dict:
    """`TeachPass.read`'s loop, a group at a time under the guard: the
    probe's readings (`step_readings`) and each game-side's."""
    total = {"loss": 0.0, "decisions": 0, "sums": [0.0] * 6, "squares": [0.0, 0.0]}
    sides: Dict = {}
    with torch.no_grad():
        for k, group in enumerate(p.groups):
            while True:
                wait_clear(f"group {k + 1} of {len(p.groups)}")
                p._acc = {}
                t0 = time.perf_counter()
                try:
                    loss, r = p._forward_group(group)
                except Interrupted as e:
                    log.info("group %d dropped: %s; read again once the guard opens", k + 1, e)
                    continue
                break
            log.info("group %d of %d: %d game-sides, %d decisions, %d steps in %.1f s", k + 1, len(p.groups),
                     len(group), r["decisions"], r["steps"], time.perf_counter() - t0)
            total["loss"] += float(loss)
            total["decisions"] += int(r["decisions"])
            total["sums"] = [a + float(b) for a, b in zip(total["sums"], r["sums"])]
            total["squares"] = [a + b for a, b in zip(total["squares"], r["squares"])]
            sides.update(p._acc)
    row = {"game_sides": len(p.sides), "decisions": total["decisions"], **step_readings(total)}
    n = max(1, total["decisions"])
    row["replay"] = {"half_mean_square": 0.5 * total["sums"][3] / n, "mean_abs": total["sums"][0] / n,
                     "max_abs": total["sums"][1]}
    return row, sides


def side_rows(sides: Dict, players: Dict[str, str], sha_round: Dict[str, int]) -> List[Dict]:
    out = []
    for g in sorted(sides, key=lambda g: (g.file, g.side)):
        a = sides[g]
        n = len(a["d"])
        out.append({"game": g.file, "side": g.side, "player_round": sha_round.get(players[g.file]),
                    "decisions": n, "teacher_kl": sum(a["d"]) / n,
                    "policy_ce": (sum(a["d"]) - sum(a["logp"])) / n, "player_logp": sum(a["logp"]) / n,
                    "value_ce": a["ce"] / n})
    return out


def kind_rows(sides: Dict) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for a in sides.values():
        for d, k in zip(a["d"], a["kind"]):
            r = out.setdefault(KINDS.get(k, str(k)), {"decisions": 0, "kl_sum": 0.0})
            r["decisions"] += 1
            r["kl_sum"] += d
    return {k: {"decisions": r["decisions"], "teacher_kl": r["kl_sum"] / r["decisions"]} for k, r in out.items()}


def output_rounds() -> Dict[str, int]:
    """The sha256 of each simple-loop round's output network -> the round
    (round_NNNN/pi.step.json)."""
    out = {}
    for path in LOOP.glob("round_*/pi.step.json"):
        out[json.loads(path.read_text(encoding="utf-8"))["checkpoint_sha256"]] = int(path.parent.name[6:])
    return out


def probe_row_at(step: int) -> Optional[Dict]:
    rows = [json.loads(x) for x in (RUN / "probe.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    found = [r for r in rows if int(r["step"]) == step]
    return found[-1] if found else None


def resident_gb() -> Dict[str, float]:
    """This process's working set and its peak, GB (Windows)."""
    import psutil
    m = psutil.Process().memory_info()
    return {"now": m.rss / 2 ** 30, "peak": getattr(m, "peak_wset", m.rss) / 2 ** 30}


def done_nets() -> set:
    path = HERE / "readings.jsonl"
    if not path.is_file():
        return set()
    return {json.loads(x)["net"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip()}


def probe_games(config: Dict) -> tuple:
    """(records, players, the probe's games): `round_games` over the run's
    rounds, held against config.json, and `Teaching.__init__`'s order."""
    import random
    records, players = round_games(LOOP, 609, 1027)
    if len(records) != config["games"] or games_digest(players) != config["games_digest"]:
        raise SystemExit("the games listed are not the run's: config.json's count or digest differs")
    order = sorted(records)
    random.Random(int(config["seed"])).shuffle(order)
    return records, players, order[:int(config["probe_games"])]


def read_one(net: str, mode: str, config: Dict, listing: tuple, game: Optional[str], sanity: bool) -> Dict:
    """One checkpoint read in `mode` ("probe", "game", "self_check"); its row,
    appended to readings.jsonl (probe) or checks.jsonl (the others)."""
    t_start = time.perf_counter()
    wait_clear(f"the checkpoint {net}")
    path = checkpoint_path(net)
    if mode == "self_check":
        if not (net.startswith("s") and net[1:].isdigit()):
            raise SystemExit("--self-check reads a simple-loop network, sNNNN")
        records, players = round_games(LOOP, int(net[1:]) + 1, int(net[1:]) + 1)
        games = [g for g in sorted(records) if records[g].parent.name == "games_self"][:1]
    else:
        records, players, games = listing
        if game:
            if game not in games:
                raise SystemExit(f"{game} is not one of the probe's games: {games}")
            games = [game]
    sha = file_sha256(path)
    if mode == "self_check" and players[games[0]] != sha:
        raise SystemExit(f"{games[0]} was not played by {path}")
    t_load = time.perf_counter()
    ck = torch.load(path, map_location="cpu", weights_only=True)
    encoder, model = network_of(ck, torch.device("cpu"))
    head = {k: ck.get(k) for k in ("arch", "observation_epoch", "unit_row_version", "attention_distance",
                                   "weapon_target")}
    teaching = ck.get("teaching")
    del ck
    pass_config = GamePassConfig(streams=int(config["streams"]), group_decisions=int(config["group_decisions"]),
                                 slots=int(config["slots"]), workers=0, fp16=False,
                                 packed=config.get("packed"), verify=True)
    p = ReadPass((encoder, model), {g: records[g] for g in games}, {g: players[g] for g in games},
                 torch.device("cpu"), pass_config, "probe")
    load_s = time.perf_counter() - t_load
    t_replay = time.perf_counter()
    for g in sorted({s.file for group in p.groups for s in group}):
        wait_clear(f"the replay of {g}")
        p.loader.game(g)
    replay_s = time.perf_counter() - t_replay
    t_read = time.perf_counter()
    row, sides = read(p)
    read_s = time.perf_counter() - t_read
    counts = dict(sorted(p.loader.counts.items()))
    p.loader.close()
    import wesnoth_core
    out = {"net": net, "checkpoint": str(path), "checkpoint_sha256": sha, **head,
           "teaching_step": None if teaching is None else int(teaching["step"]),
           "mode": mode, "games": games, **row,
           "sides": side_rows(sides, players, output_rounds()), "kinds": kind_rows(sides),
           "replay_counts": counts, "device": "cpu", "dtype": "float32", "threads": THREADS,
           "packed": pass_config.packed, "seconds": {"load": load_s, "replay": replay_s, "read": read_s,
                                                     "all": time.perf_counter() - t_start},
           "memory_gb": resident_gb(), "code": code_version(),
           "core_phase": int(getattr(wesnoth_core, "__phase__", 0)), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if sanity:
        ref = probe_row_at(out["teaching_step"]) if out["teaching_step"] is not None else None
        if ref is None:
            out["sanity"] = {"verdict": "NO ROW", "why": "probe.jsonl has no row at the checkpoint's step"}
        else:
            delta = {k: out[k] - ref[k] for k in ("teacher_kl", "policy_ce", "value_ce", "value_se",
                                                  "teacher_value_se")}
            same = out["decisions"] == ref["decisions"] and out["game_sides"] == ref["game_sides"]
            ok = same and abs(delta["teacher_kl"]) <= SANITY_NATS and abs(delta["policy_ce"]) <= SANITY_NATS
            out["sanity"] = {"verdict": "PASS" if ok else "FAIL", "bound_nats": SANITY_NATS, "probe_row": ref,
                             "delta_cpu_fp32_minus_card_fp16": delta, "same_counts": same}
    rows_dir = HERE / "k1_rows"
    rows_dir.mkdir(exist_ok=True)
    label = net if checkpoint_path(net) != Path(net) else f"{path.parent.name}_{path.stem}"
    (rows_dir / f"{mode}_{label}.json").write_text(
        json.dumps({f"{g.file}:{g.side}": {"d": [round(x, 7) for x in a["d"]], "kind": a["kind"],
                                           "logp": [round(x, 7) for x in a["logp"]]}
                    for g, a in sides.items()}) + "\n", encoding="utf-8")
    target = HERE / ("readings.jsonl" if mode == "probe" else "checks.jsonl")
    with open(target, "a", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
    log.info("%s (%s): %d game-sides, %d decisions; teacher_kl %.4f, policy_ce %.4f, value_ce %.4f; "
             "load %.0f s, replay %.0f s, read %.0f s; peak %.1f GB -> %s", net, mode, out["game_sides"],
             out["decisions"], out["teacher_kl"], out["policy_ce"], out["value_ce"], load_s, replay_s, read_s,
             out["memory_gb"]["peak"], target.name)
    if "sanity" in out:
        log.info("sanity: %s %s", out["sanity"]["verdict"],
                 json.dumps(out["sanity"].get("delta_cpu_fp32_minus_card_fp16")))
    del p, encoder, model
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("nets", nargs="*", help="legNNNN, sNNNN or checkpoint paths, read in turn")
    ap.add_argument("--sanity", action="store_true", help="hold the reading against probe.jsonl (leg4000 default)")
    ap.add_argument("--self-check", action="store_true", help="sNNNN reads a game of round NNNN+1 it played")
    ap.add_argument("--game", default=None, help="one probe game only (timing)")
    ap.add_argument("--again", action="store_true", help="read a network readings.jsonl already holds")
    args = ap.parse_args(argv)
    nets = args.nets or (["leg4000"] if args.sanity else [])
    if not nets:
        ap.error("name a network")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    mode = "self_check" if args.self_check else ("game" if args.game else "probe")
    config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    listing = None if mode == "self_check" else probe_games(config)
    for net in nets:
        if mode == "probe" and not args.again and net in done_nets():
            log.info("%s: readings.jsonl holds it already; skipped (--again reads it again)", net)
            continue
        read_one(net, mode, config, listing, args.game, args.sanity)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
