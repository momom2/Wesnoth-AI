"""How large the teaching's groups get: the decisions of each game-side a
round's own network played (the games' summaries), dealt as the pass deals
them (chunks of 64 games in a shuffled order, longest first, at most 4
game-sides and at most a cap of decisions to a group).

usage: group_sizes.py <run dir> <repo root>
"""
import json
import random
import sys
from pathlib import Path

run, repo = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo))
from tools.pg_game_pass import deal_groups  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402

other = []
games = []                                   # per game: the decisions of each taught side
for n in range(609, 1028):
    d = run / f"round_{n:04d}"
    sha = json.loads((d / "grad.json").read_text())["checkpoint_sha256"]
    for sub in ("games_self", "games_past"):
        for f in sorted((d / sub).glob("*.json")):
            if f.name.endswith(".game.jsonl.gz"):
                continue
            j = json.loads(f.read_text())
            if "checkpoint_sha256_a" not in j:
                other.append(f.name)
                continue
            sides = [j[f"forwards_{s}"] for s in "ab" if j[f"checkpoint_sha256_{s}"] == sha]
            games.append((f.stem, sides))
print("files that are not a game summary:", len(other), sorted(set(other))[:5])
lengths = sorted(x for _, s in games for x in s)
n = len(lengths)
print(f"{len(games)} games, {n} taught game-sides, {sum(lengths)} forwards")
print("a game-side's decisions: median %d, 90%% %d, 99%% %d, 99.9%% %d, longest %d" % (
    lengths[n // 2], lengths[int(n * 0.9)], lengths[int(n * 0.99)], lengths[int(n * 0.999)], lengths[-1]))
print("game-sides over 1500: %d, over 2000: %d, over 2600: %d" % (
    sum(x > 1500 for x in lengths), sum(x > 2000 for x in lengths), sum(x > 2600 for x in lengths)))

random.Random(1).shuffle(games)
for cap in (8192, 2600):
    sizes = []
    for k in range(0, len(games), 64):
        chunk = {GameSide(stem, i + 1): x for stem, s in games[k:k + 64] for i, x in enumerate(s)}
        for g in deal_groups(chunk, 4, cap):
            sizes.append((sum(chunk[s] for s in g), len(g)))
    total = sum(d for d, _ in sizes)
    print(f"cap {cap}: {len(sizes)} groups, {total / len(sizes):.0f} decisions a group; "
          f"largest {max(d for d, _ in sizes)}")
    for limit in (2600, 3000, 3500, 4000, 5000):
        over = [d for d, _ in sizes if d > limit]
        print(f"  groups over {limit} decisions: {len(over)} ({100 * len(over) / len(sizes):.2f}%), "
              f"holding {100 * sum(over) / total:.1f}% of the decisions")
    print("  groups by game-sides held:", {m: sum(1 for _, c in sizes if c == m) for m in (1, 2, 3, 4)})
