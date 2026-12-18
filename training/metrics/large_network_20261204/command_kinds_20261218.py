"""The command kinds the teaching's replay sends to the Rust core, counted
over every stored game it reads (departure 12's check, 2026-12-18).

Since 0.52.11 `CoreState._apply` (wesnoth_ai/game_core.py) raises on a
kind it does not name, where the run's code (698442d7) skipped it. The
replay (tools/pg_positions.py) applies every command of a record, and a
mid-game start first applies its corpus game's commands up to the cut
(tools/game_record.py, start_core). Both are counted here, empty
commands included. Read-only.

    python command_kinds.py <repo> <simple_loop run> <first> <last> <out.json> [workers]
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# The kinds CoreState._apply names (game_core.py, b4717c21); any other raises.
NAMED = ("init_side", "end_turn", "move", "attack", "advance", "recruit", "auto_shroud", "update_shroud",
         "menu_item", "pickadvance", "recall")


def _kind(cmd) -> str:
    if not isinstance(cmd, (list, tuple)):
        return f"<not a list: {type(cmd).__name__}>"
    return str(cmd[0]) if cmd else ""


def count(args):
    repo, paths = args
    sys.path.insert(0, repo)
    from tools.game_record import _corpus_game
    from tools.pg_positions import read_record
    own, prefix = Counter(), Counter()
    unknown = []                       # (game, where, index, command) of a kind not named
    midgame = errors = 0
    for path in paths:
        try:
            rec = read_record(Path(path))
        except Exception as e:         # noqa: BLE001 - a record that does not read is counted, not hidden
            errors += 1
            unknown.append((path, "read", -1, repr(e)[:300]))
            continue
        for i, c in enumerate(rec["commands"]):
            k = _kind(c)
            own[k] += 1
            if k not in NAMED and len(unknown) < 200:
                unknown.append((path, "own", i, repr(c)[:300]))
        if "midgame" in rec["setup"]:
            midgame += 1
            data = _corpus_game(rec, False)
            cut = int(rec["setup"]["midgame"]["boundary_idx"])
            for i, c in enumerate(data["commands"][:cut]):
                k = _kind(c)
                prefix[k] += 1
                if k not in NAMED and len(unknown) < 200:
                    unknown.append((path, "midgame prefix", i, repr(c)[:300]))
    return own, prefix, unknown, midgame, errors, len(paths)


def main() -> int:
    repo, run, first, last, out = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    sys.path.insert(0, repo)
    from tools.pg_teach import round_games
    t0 = time.time()
    records, _ = round_games(run, first, last)
    paths = [str(records[g]) for g in sorted(records)]
    chunks = [paths[i::workers * 8] for i in range(workers * 8)]
    own, prefix, unknown = Counter(), Counter(), []
    midgame = errors = done = 0
    with ProcessPoolExecutor(workers) as pool:
        for o, p, u, m, e, n in pool.map(count, [(repo, c) for c in chunks]):
            own.update(o)
            prefix.update(p)
            unknown.extend(u)
            midgame, errors, done = midgame + m, errors + e, done + n
            print(f"{done:,} of {len(paths):,} records, {time.time() - t0:.0f} s", flush=True)
    result = {"rounds": [first, last], "records": len(paths), "records_read": done - errors, "read_errors": errors,
              "midgame_records": midgame, "named": list(NAMED),
              "own_commands": dict(own.most_common()), "midgame_prefix_commands": dict(prefix.most_common()),
              "not_named": {"own": {k: v for k, v in own.items() if k not in NAMED},
                            "midgame_prefix": {k: v for k, v in prefix.items() if k not in NAMED}},
              "examples_not_named": unknown[:50], "seconds": round(time.time() - t0, 1)}
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("records", "records_read", "read_errors", "midgame_records",
                                             "own_commands", "midgame_prefix_commands", "not_named", "seconds")},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
