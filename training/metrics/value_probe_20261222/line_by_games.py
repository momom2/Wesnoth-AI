"""The pace of the network's own estimate with a line added from its global row to what it misses, by the number of
game-sides the line learns from, each reading the mean of four ways of parting the game-sides. The first 56 are those
of 2026-12-22's first readings, so a change of the games read is told apart from more games to learn from.

    python line_by_games.py OUT        a folder of value_probe.py with 112 game-sides
"""

import ctypes
import sys

import numpy as np
from pace import DRAWS, Games, read
from rows import Lines

SIZES, PARTINGS = (24, 49, 98), 4


def main():
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    held = read(sys.argv[1])
    v, y, z = np.concatenate([m for m, _ in held.values()]).T
    games = Games(y, z, [len(m) for m, _ in held.values()])
    lines = Lines(np.concatenate([x for _, x in held.values()]), (y - v)[:, None], games.side, games.n)
    reference = games.sums(y)
    with_line = {size: [] for size in SIZES}
    for size in SIZES:
        for parting in range(PARTINGS):
            order, out = np.random.default_rng(30 + parting).permutation(games.n), np.zeros((len(v), 1))
            for part in np.array_split(order, 8):
                rest = np.random.default_rng(99 + parting).permutation(np.setdiff1d(order, part))
                lines.read(rest[:size], part, out)
            with_line[size].append((games.sums(np.clip(v + out[:, 0], -1, 1)), out[:, 0]))
    rng = np.random.default_rng(0)
    for label, on in (("the first 56", np.arange(56)), ("the next 56", np.arange(56, games.n)), ("all", np.arange(games.n))):
        draws = [on] + [on[rng.integers(0, len(on), len(on))] for _ in range(DRAWS)]
        own = np.array([games.reading(games.sums(v), reference, p) for p in draws])
        print(f"{label}: its own pace {own[0, 5]:.3f} +- {own[1:, 5].std():.3f}, explains {own[0, 1]:.3f}")
        at = np.concatenate([games.at[i] for i in on])
        miss = (y - v)[at]
        for size, partings in with_line.items():
            each = np.array([[games.reading(s, reference, p) for p in draws] for s, _ in partings])
            found = np.mean([1 - ((line[at] - miss) ** 2).mean() / miss.var() for _, line in partings])
            t = each.mean(0)
            d = (t - own)[:, 5]
            print(f"   a line learned from {size}: pace {t[0, 5]:.3f} (less its own {d[0]:+.3f} +- {d[1:].std():.3f}; one parting stands"
                  f" {each[:, 0, 5].std(ddof=1):.3f} from the mean), explains {t[0, 1]:.3f}, signal {t[0, 3]:.3f}, noise {t[0, 4]:.3f};"
                  f" recovers {found:.3f} of the miss",
                  flush=True)


if __name__ == "__main__":
    main()
