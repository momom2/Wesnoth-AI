"""How often a draw of the turns counts the memory's gradient (README.md, "What it did to the memory's gradient").

A drawn turn counts 1 / p times, and what it hands back through the memory it read counts the product of these over the
turns drawn one after another. For a line's rounds, from each round's own draw, made again as the pass made it:

    pairs     the (turn that writes, later turn that learns) pairs of the whole pass, which counts each once
    second    the mean square of how often the draw counts a pair: 1 without a draw
    largest   the four largest, with the turns between the two and the turns of the game-side
    memory    the norms of the round's gradient in the memory's write, its first state, and the trunk

    python chain_weights.py TREE RUN BANK FIRST-LAST

TREE has the code with the draw (branch exp/board-turn), RUN the line's folder, BANK its kept gradients and networks. On the
processor, some 10 s a round. It says whether the draw made is the round's own.
"""
import json
import sys
from pathlib import Path


def counted(times) -> tuple:
    """(largest, its distance, the sum of squares, the pairs) of one game-side's turns."""
    most, far, square, n = 0.0, 0, 0.0, len(times)
    for i in range(n - 1):
        f = times[i]
        for j in range(i + 1, n):
            f *= times[j]
            if f == 0:
                break
            square += f * f
            if f > most:
                most, far = f, j - i
    return most, far, square, n * (n - 1) // 2


def main() -> int:
    tree, run, bank = (Path(x) for x in sys.argv[1:4])
    first, last = map(int, sys.argv[4].split("-"))
    sys.path[:0] = [str(tree), str(tree / "tools")]
    import torch

    from tools import pg_game_pass as passes
    torch.set_num_threads(1)
    passes.GamePass._kept = lambda self, group: True       # a round's memories are gone; its draw had them all
    passes.PositionLoader = lambda *a, **k: None           # the draw reads the logs alone
    for k in range(first, last + 1):
        told = json.loads((bank / f"grad_{k:04d}.json").read_text(encoding="utf-8"))
        config = {n: v for n, v in told["config"].items() if n in passes.GamePassConfig.__dataclass_fields__}
        if config.get("critic_estimates"):
            print(k, "learned from a critic's estimates too: not made again")
            continue
        config.update(workers=2, natural_kl=0.0, natural_state=None, loss_scale=None, fp16=False)
        games = passes.game_records([p for p in (run / f"round_{k:04d}" / n for n in ("games_self", "games_past")) if p.is_dir()])
        made = passes.GamePass(bank / f"pi_{k - 1:04d}.pt", games, torch.device("cpu"), passes.GamePassConfig(**config))
        same = all(made.draw[n] == told["draw"][n] for n in ("turns", "decisions"))
        rows = sorted(((*counted(t), len(t)) for t in made.times.values()), reverse=True)
        pairs, norms = sum(r[3] for r in rows), told["norm_by_group"]
        print(f"{k:3d} the same draw {same} | pairs {pairs} second {sum(r[2] for r in rows) / pairs:.3g} | largest "
              + ", ".join(f"{r[0]:.3g} ({r[1]} of {r[4]})" for r in rows[:4])
              + f" | memory {norms['memory_write']:.2f} {norms['memory_initial']:.2f} trunk {norms['trunk']:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
