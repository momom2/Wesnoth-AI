"""What a win estimate is worth to self-play: win estimates side by side on the same game-sides.

The loop weighs a decision by lambda_weights (wesnoth_ai/pg_loss.py, lambda 0.99). A lasting change of the chances
made at decision t reaches its weight as

    R(t) = (1 - lam) sum_{k>=1} lam^(k-1) s(t+k)  +  lam^(T-t)

s(t) how much of such a change the estimate shows (its slope on the reference's estimate over that sixth of a game),
the last term the result's own share. Adam's steps, mostly noise here, go along the signal over the root of the
noise. So an estimate's pace is its mean R over the root of its weights' mean square, both against the reference's.
First order, a model: it leaves out a steady wrong push from the estimate's lasting errors.

    python pace.py OUT [OUT ...]    folders of value_probe.py: each network's own estimate, the players' the reference
    python pace.py --own OUT        a folder of own_games.py: the player's logged estimate, the reading network's the
                                    reference
"""

import ctypes
import glob
import sys

import numpy as np
from rows import D, KEYS, Lines

sys.path.insert(0, "C:/Users/momom2/Desktop/perso/projects/wesnoth_ai")
from wesnoth_ai.pg_loss import lambda_weights  # noqa: E402  the root's path comes first

LAM = 0.99
SIXTHS = np.linspace(0, 1, 7)[1:-1]
DRAWS = 600


def read(name):
    """{game-side: (its own estimate, the logged one and the result at each decision, its global rows)}."""
    out = {}
    for f in sorted(glob.glob(D + name + "/group_*.npz")):
        d = np.load(f)
        rows = np.nan_to_num(d[KEYS[0]].astype(np.float32))
        for i, side in enumerate(d["names"]):
            at = d["side"] == i
            out[str(side)] = d["meta"][at][:, :3].astype(np.float64), rows[at]
    return out


class Games:
    """The decisions of the game-sides, with what every estimate's reading shares."""

    def __init__(self, p, z, lengths):
        self.p, self.z, self.n = p, z, len(lengths)
        self.side = np.repeat(np.arange(self.n), lengths)
        self.at = [np.where(self.side == i)[0] for i in range(self.n)]
        self.sixth = np.digitize(np.concatenate([np.arange(k) / k for k in lengths]), SIXTHS)
        # R(t) is linear in the sensitivities: per game-side, its sum's constant and its share of each sixth's.
        self.constant, self.of_sixth = np.zeros(self.n), np.zeros((6, self.n))
        for i, q in enumerate(self.at):
            later = np.zeros(6)
            for left, t in enumerate(q[::-1]):
                self.constant[i] += LAM**left
                self.of_sixth[:, i] += later
                later = LAM * later
                later[self.sixth[t]] += 1 - LAM

    def sums(self, e):
        """Per game-side, the sums every reading below is a quotient of: one column a game-side."""
        w, jump = np.zeros(len(e)), np.zeros(len(e))
        for q in self.at:
            w[q] = lambda_weights(list(e[q]), float(self.z[q[0]]), LAM)
            jump[q[1:]] = np.abs(np.diff(e[q])) > 0.3
        one, p = np.ones(len(e)), self.p
        rows = [one, (e - self.z) ** 2, (e - p) ** 2, jump, w**2, p, p**2]
        rows += [(self.sixth == b) * x for b in range(6) for x in (one, e, p, e * p, p * p)]
        return np.array([np.bincount(self.side, x, self.n) for x in rows])

    def reading(self, sums, reference, pick):
        a = sums[:, pick].sum(1)
        slope = np.array([(ep - e * p / c) / (pp - p * p / c) for c, e, p, ep, pp in a[7:].reshape(6, 5)])
        signal = (self.constant + slope @ self.of_sixth)[pick].sum() / a[0]
        noise = a[4] / reference[4, pick].sum()
        explains = 1 - a[2] / a[0] / (a[6] / a[0] - (a[5] / a[0]) ** 2)
        return a[1] / a[0], explains, a[3] / a[0], signal, noise, signal / noise**0.5


def with_a_line(v, p, rows, games):
    """The estimate plus a line from the global row to what it misses, each eighth of the game-sides read by a line
    fitted on the others: what teaching the head alone the players' estimates could give, from so few games."""
    lines, out = Lines(rows, (p - v)[:, None], games.side, games.n), np.zeros((len(v), 1))
    order = np.random.default_rng(3).permutation(games.n)
    for part in np.array_split(order, 8):
        lines.read(np.setdiff1d(order, part), part, out)
    return np.clip(v + out[:, 0], -1, 1)


def main():
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    own = sys.argv[1] == "--own"
    held = {k: read(k) for k in sys.argv[1 + own:]}
    sides = sorted(set.intersection(*(set(v) for v in held.values())))
    first = held[sys.argv[1 + own]]
    v, logged, z = np.concatenate([first[g][0] for g in sides]).T
    games = Games(v if own else logged, z, [len(first[g][0]) for g in sides])
    if own:
        est = {"the player's own": logged, "half its squared distance": v + (logged - v) / 2**0.5}
    else:
        est = {k: np.concatenate([h[g][0][:, 0] for g in sides]) for k, h in held.items()}
        rows = np.concatenate([first[g][1] for g in sides])
        est["the first, with a line"] = with_a_line(v, logged, rows, games)
        est["half the first's distance"] = logged + (v - logged) / 2**0.5
    est["nothing (0)"] = np.zeros(len(z))
    reference = games.sums(games.p)
    # The two sides of one game share its result, so whole games are drawn again.
    played = [g.rsplit("|", 1)[0] for g in sides]
    of_game = [np.array([i for i, g in enumerate(played) if g == name]) for name in sorted(set(played))]
    rng, m = np.random.default_rng(0), len(of_game)
    draws = [np.arange(games.n)] + [np.concatenate([of_game[j] for j in rng.integers(0, m, m)]) for _ in range(DRAWS)]
    print(f"{games.n} game-sides of {m} games, {len(z)} decisions; +- one standard error over the games drawn again")
    head = ("error", "explains", "moves over 0.3", "signal", "noise", "pace")
    table = {}
    for k, e in {"the reference": games.p, **est}.items():
        sums = games.sums(e)
        t = table[k] = np.array([games.reading(sums, reference, pick) for pick in draws])
        print(f"  {k:26s} " + "   ".join(f"{h} {x:.3f} +- {d:.3f}" for h, x, d in zip(head, t[0], t[1:].std(0))), flush=True)
    names = list(est)
    for k in names[1:]:
        t = table[k] - table[names[0]]
        print(f"  {k} less {names[0]}: "
              + "   ".join(f"{h} {x:+.3f} +- {d:.3f}" for h, x, d in zip(head, t[0], t[1:].std(0))))


if __name__ == "__main__":
    main()
