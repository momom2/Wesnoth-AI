"""The probe's games, worked out without torch: the records of the simple
loop's rounds 609..1027 as tools/pg_teach.py's `round_games` lists them,
their digest held against the teaching's config.json, the sample's order
(`Teaching.__init__`: sorted names shuffled by the seed, the first
probe_games held out), and for each probe game its round, its player's
round and checkpoint, its sides' decisions and players, and the nearest
stored checkpoints. Prints JSON; writes k1_plan.json in this folder.
Run through k1_plan.cmd (it reads game records: Idle priority, and the
roots from K1_RUNS, k1_paths.py)."""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from k1_guard import RUN, wait_clear  # noqa: E402
from k1_paths import runs  # noqa: E402

LOOP = runs().loop
SUFFIX = ".game.jsonl.gz"
HERE = Path(__file__).resolve().parent


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    wait_clear("the plan's listing")
    config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    records, players, round_of = {}, {}, {}
    sha_round = {}                       # the sha256 of each round's output network -> the round
    for n in range(600, 1041):
        step = LOOP / f"round_{n:04d}" / "pi.step.json"
        if step.is_file():
            sha_round[json.loads(step.read_text(encoding="utf-8"))["checkpoint_sha256"]] = n
    for n in range(609, 1028):
        d = LOOP / f"round_{n:04d}"
        sha = json.loads((d / "grad.json").read_text(encoding="utf-8"))["checkpoint_sha256"]
        for sub in ("games_self", "games_past"):
            for p in sorted((d / sub).glob("*" + SUFFIX)):
                stem = p.name[:-len(SUFFIX)]
                assert stem not in records, stem
                records[stem], players[stem], round_of[stem] = p, sha, n
    h = hashlib.sha256()
    for game in sorted(players):
        h.update(f"{game}\t{players[game]}\n".encode("utf-8"))
    order = sorted(records)
    random.Random(int(config["seed"])).shuffle(order)
    probe = order[:int(config["probe_games"])]
    stored = sorted(int(p.parent.name[6:]) for p in LOOP.glob("round_*/pi.pt"))
    out = {"games": len(records), "games_config": config["games"], "digest": h.hexdigest(),
           "digest_config": config["games_digest"], "digest_matches": h.hexdigest() == config["games_digest"],
           "stored_checkpoints": stored, "probe": []}
    for g in probe:
        wait_clear(f"the record of {g}")
        p = records[g]
        with gzip.open(p, "rt", encoding="utf-8") as f:
            rec = json.loads(f.readline())
        res_path = p.with_name(p.name[:-len(SUFFIX)] + ".json")
        res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else {}
        sides = {}
        for d in rec.get("decisions", []):
            s = int(d["side"])
            sides[s] = sides.get(s, 0) + 1
        side_player = {}
        for x in ("a", "b"):
            side = int(res["side_a"]) if x == "a" else 3 - int(res["side_a"])
            sha = res.get(f"checkpoint_sha256_{x}")
            side_player[side] = {"sha": (sha or "")[:12], "round_of_output": sha_round.get(sha),
                                 "taught": sha == players[g], "decisions": sides.get(side, 0)}
        player_round = sha_round.get(players[g])
        out["probe"].append({"game": g, "round": round_of[g], "dir": p.parent.name,
                             "player_sha": players[g][:12], "player_is_output_of_round": player_round,
                             "player_stored": player_round in stored, "format": rec.get("format"),
                             "serving_fp16": res.get("infer_fp16"), "sides": side_player,
                             "nearest_stored": [r for r in stored if player_round is not None
                                                and abs(r - player_round) <= 16]})
    text = json.dumps(out, indent=1)
    (HERE / "k1_plan.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
