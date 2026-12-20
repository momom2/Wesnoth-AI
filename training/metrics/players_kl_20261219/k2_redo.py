"""An independent re-run of one probe reading on a subset: one network on
one probe game (its two taught game-sides), read with the teaching's own
`TeachPass.read` (tools/pg_teach.py), not k1_read.py's ReadPass or read
loop. The only override is a guard check at each time step (the math of
`_step` is the base class's). The probe's games are chosen again here from
config.json (sorted names, shuffled by the seed, the first `probe_games`).

Compared against k1_read.py's rows for the same network: readings.jsonl's
side rows and k1_rows/probe_<net>.json's per-decision differences.

    k2_redo.cmd s0800 game_s0696_s0696b_s1_100697076

The roots come from K1_REPO and K1_RUNS, which k2_redo.cmd sets
(k1_paths.py); the guard and the pass are this script's own.
"""
from __future__ import annotations

import json
import logging
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from k1_paths import code_on_path, runs  # noqa: E402  (the roots only: K1_REPO, K1_RUNS)

code_on_path()
LOOP, RUN, PAUSE = runs().loop, runs().run, runs().pause

from tools.pg_game_pass import GamePassConfig  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_teach import TeachPass, games_digest, round_games  # noqa: E402

log = logging.getLogger("k2_redo")


def why_wait():
    if not (RUN / "LEG_OPEN").is_file():
        return "no LEG_OPEN"
    if (RUN / "STOP").exists():
        return "a STOP file stands"
    if PAUSE.exists() and not (PAUSE / "ENDED").exists():
        return "pause F's folder without ENDED"
    return None


def wait_clear(what: str) -> None:
    while True:
        why = why_wait()
        if why is None:
            return
        log.info("guard: waiting before %s: %s (sleep 60 s)", what, why)
        time.sleep(60.0)


class GuardClosed(RuntimeError):
    pass


class GuardedPass(TeachPass):
    def _step(self, positions, mems, w, z, logged):
        why = why_wait()
        if why:
            raise GuardClosed(why)
        return super()._step(positions, mems, w, z, logged)


def main() -> int:
    net, game = sys.argv[1], sys.argv[2]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    wait_clear("the listing")
    config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    records, players = round_games(LOOP, 609, 1027)
    assert len(records) == config["games"] and games_digest(players) == config["games_digest"]
    order = sorted(records)
    random.Random(int(config["seed"])).shuffle(order)
    probe = order[:int(config["probe_games"])]
    readings = {json.loads(x)["net"]: json.loads(x)
                for x in (HERE / "readings.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()}
    out = {"net": net, "game": game, "probe_games": probe,
           "probe_games_match_k1": sorted(probe) == sorted(readings[net]["games"])}
    assert game in probe, f"{game} is not a probe game"
    wait_clear("the checkpoint")
    path = LOOP / f"round_{int(net[1:]):04d}" / "pi.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    encoder, model = network_of(ck, torch.device("cpu"))
    del ck
    pc = GamePassConfig(streams=int(config["streams"]), group_decisions=int(config["group_decisions"]),
                        slots=int(config["slots"]), workers=0, fp16=False, packed=config.get("packed"), verify=True)
    p = GuardedPass((encoder, model), {game: records[game]}, {game: players[game]}, torch.device("cpu"), pc, "probe")
    wait_clear("the replay")
    p.loader.game(game)
    logp = {(g.file, g.side): [float(x.logp) for x in p.loader.side(g.file, g.side)] for g in p.sides}
    t0 = time.perf_counter()
    while True:
        wait_clear("the reading")
        try:
            row = p.read()                      # TeachPass.read itself
            break
        except GuardClosed as e:
            log.info("reading dropped: %s; read again once the guard opens", e)
    out["seconds"] = time.perf_counter() - t0
    out["row"] = row
    out["replay_counts"] = dict(p.loader.counts)
    n = sum(len(v) for v in logp.values())
    out["mean_logged_logp"] = sum(sum(v) for v in logp.values()) / n
    # teacher_kl = mean(logged - lp) and policy_ce = mean(-lp), so teacher_kl - policy_ce - mean(logged) is 0
    # when the reading is KL(player || network). The rows of 20:26 and 20:37 hold this with + for the last
    # term (`kl_minus_ce_plus_logp`, twice the mean logged logp): a slip in the check's sign, not in the reading.
    out["kl_minus_ce_minus_logp"] = row["teacher_kl"] - row["policy_ce"] - out["mean_logged_logp"]
    # k1_read's rows for the same network and game-sides.
    k1 = json.loads((HERE / "k1_rows" / f"probe_{net}.json").read_text(encoding="utf-8"))
    keys = [f"{g}:{s}" for g, s in sorted(logp)]
    d = [x for k in keys for x in k1[k]["d"]]
    k1_logp = [x for k in keys for x in k1[k]["logp"]]
    out["k1_rows_kl"] = sum(d) / len(d)
    out["k1_rows_decisions"] = len(d)
    out["k1_logp_max_abs_diff"] = max(abs(a - b) for a, b in zip(k1_logp, [x for gs in sorted(logp)
                                                                          for x in logp[gs]]))
    sides = [s for s in readings[net]["sides"] if s["game"] == game]
    out["k1_side_rows"] = sides
    out["k1_side_weighted_kl"] = sum(s["teacher_kl"] * s["decisions"] for s in sides) / sum(s["decisions"]
                                                                                          for s in sides)
    out["delta_kl_redo_minus_k1"] = row["teacher_kl"] - out["k1_rows_kl"]
    out["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(HERE / "k2_redo.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
    log.info("%s on %s: %d sides, %d decisions, teacher_kl %.6f (k1 rows %.6f, delta %.2e), policy_ce %.6f, "
             "value_ce %.6f; consistency %.2e; %.0f s", net, game, row["game_sides"], row["decisions"],
             row["teacher_kl"], out["k1_rows_kl"], out["delta_kl_redo_minus_k1"], row["policy_ce"],
             row["value_ce"], out["kl_minus_ce_minus_logp"], out["seconds"])
    p.loader.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
