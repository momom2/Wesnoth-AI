"""What a win estimate says along two directions of the policy whose worth games have told (README.md, "Two directions").

    python directions.py --runs WESNOTH_RUNS [--critic DIR] [--heads] [--threads 3] [--out FILE]

A credit's reading along a direction is the mean over the games of the sum of rho times the credit, rho = p' / p - 1 of
the move played under the network moved a little along it: its mean is 0 in every state, so what a credit says of a state
as a whole drops out. In Elo a root nat (a decision's KL). Beside each estimate stand its credits' mean squares, and the
share of the known loss that it sees squared over them: what a game teaches along a true direction, up to a factor that is
the same for all.

--critic DIR: a critic's estimates (harm.npz, false_NNNN.npz: critic_at.py), alone and averaged with the players' own.
--heads SWEEPS:LAMBDA:RATE ...: the served head taught so on one half of the games and read on the other, by the loop's own
code (wesnoth_ai/value_teaching.py). The network of round 40 for the false direction, of round 32 for the known loss.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tools")]

LAMS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.97, 0.99, 1.0)
LAGS = ((0, 1), (1, 4), (4, 10), (10, 40), (40, 10 ** 6))
ELO = 347.0                             # Elo a unit of the mean result, near an even score
WORTH = {"false": (1, 14), "harm": (196, 21)}    # by games, Elo a root nat


def result_of(path: Path) -> float:
    """Side 1's result; a game that ended as decided counts as the estimate it was ended with."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        game = json.loads(f.read())
    decided = game.get("decided")
    size = 1.0 if not decided or decided["played_out"] else abs(decided["estimate"])
    return {1: size, 2: -size}.get(game["winner"], 0.0)


@dataclass
class Part:
    """A round's stored readings: its number, the folder of rows_NNNN.npz and along_NNNN.npz, and its games'."""
    number: int
    readings: Path
    games: Path


class Games:
    """The decisions of some games, with those of each game-side laid out in a row."""

    def __init__(self, parts: Sequence[Part], keep: Optional[Callable[[int], np.ndarray]] = None, rows: bool = False):
        held: Dict[str, List[np.ndarray]] = {k: [] for k in ("game", "side", "index", "v", "log_ratio", "rows")}
        z1, self.parts, base = [], [], 0
        for part in parts:
            with np.load(part.readings / f"rows_{part.number:04d}.npz") as f, \
                    np.load(part.readings / f"along_{part.number:04d}.npz") as along:
                place = [np.argsort(x["game"].astype(np.int64) * 100_000 + x["index"]) for x in (f, along)]
                names = [str(n).removesuffix(".game.jsonl.gz") for n in f["names"]]
                on = np.ones(len(names), bool) if keep is None else keep(len(names))
                order = place[0][on[f["game"][place[0]]]]
                ratio = np.empty(len(f["game"]))
                ratio[place[0]] = (along["moved"] - along["logged"])[place[1]]
                held["game"].append((np.cumsum(on) - 1)[f["game"][order]] + base)
                held["log_ratio"].append(ratio[order])
                for k in ("side", "index", "v") + (("rows",) if rows else ()):
                    held[k].append(f[k][order])
            some = [n for n, x in zip(names, on) if x]
            with ThreadPoolExecutor(3) as pool:
                z1 += pool.map(result_of, [part.games / f"{n}.game.jsonl.gz" for n in some])
            self.parts.append((part, some, len(order)))
            base += len(some)
        self.games = base
        self.game, side, index = (np.concatenate(held[k]) for k in ("game", "side", "index"))
        self.side, self.index, self.v = side.astype(int), index, np.concatenate(held["v"]).astype(float)
        self.rows = torch.from_numpy(np.concatenate(held["rows"])) if rows else None
        ratio = np.concatenate(held["log_ratio"])
        self.kl = float(np.mean(ratio ** 2) / 2)
        z1 = np.array(z1)
        self.sign = np.where(self.side == 1, 1.0, -1.0)
        self.result = z1[self.game] * self.sign

        own, latest = [], []            # a game-side's decisions; for each the other side's last one before it, or -1
        for of in np.split(np.arange(len(self.game)), np.flatnonzero(np.diff(self.game)) + 1):
            mine = [of[self.side[of] == s] for s in (1, 2)]
            for a, b in (mine, mine[::-1]):
                if len(a):
                    before = np.searchsorted(b, a) - 1
                    own.append(a)
                    latest.append(np.where(before >= 0, b[np.maximum(before, 0)] if len(b) else -1, -1))
        self.n = np.array([len(o) for o in own])
        self.on = np.arange(self.n.max())[None] < self.n[:, None]
        self.at, self.latest = (np.full(self.on.shape, -1) for _ in range(2))
        self.at[self.on], self.latest[self.on] = np.concatenate(own), np.concatenate(latest)
        first = self.at[:, 0]
        self.of_game, self.z = self.game[first], self.result[first]
        self.rho = np.where(self.on, np.expm1(ratio)[self.at], 0.0)
        self.before = np.concatenate([np.zeros((len(self.n), 1)), np.cumsum(self.rho, 1)], 1)

    def seen(self, v: np.ndarray, both: bool = True) -> np.ndarray:
        """What the credits count from: the side's estimate, or its mean with the other side's latest one."""
        own = np.where(self.on, v[self.at], 0.0)
        return np.where(self.on & (self.latest >= 0), 0.5 * (own - v[self.latest]), own) if both else own

    def changes(self, m: np.ndarray) -> np.ndarray:
        """From each estimate to the side's next one, and from its last to the result."""
        later = np.concatenate([m[:, 1:], np.zeros((len(m), 1))], 1)
        last = np.arange(m.shape[1])[None] == self.n[:, None] - 1
        return np.where(self.on, np.where(last, self.z[:, None], later) - m, 0.0)

    def reading(self, m: np.ndarray) -> Dict[str, np.ndarray]:
        """Per game the sums of rho times the credit by lambda and times the changes by lag; the credits' mean squares."""
        d, by_lam, squares = self.changes(m), [], []
        for lam in LAMS:
            w, total = np.zeros(len(d)), np.zeros(len(d))
            square = 0.0
            for t in reversed(range(d.shape[1])):
                w = (d[:, t] + lam * w) * self.on[:, t]
                total += w * self.rho[:, t]
                square += float(w @ w)
            by_lam.append(total)
            squares.append(square / self.on.sum())
        t = np.arange(d.shape[1])
        by_lag = [(d * (self.before[:, np.maximum(t - lo + 1, 0)] - self.before[:, np.maximum(t - hi + 1, 0)])).sum(1)
                  for lo, hi in LAGS]
        return {"games": np.stack([np.bincount(self.of_game, x, self.games) for x in (*by_lam, *by_lag)]),
                "squares": np.array(squares), "error": float(np.mean((self.z[:, None] - m)[self.on] ** 2))}


def taught_on(games: Games, start: Path, sweeps: int, lam: float, lr: float) -> Callable[[torch.Tensor], np.ndarray]:
    """The reading of the head of the network `start` after the loop's teaching on `games`."""
    from wesnoth_ai.value_teaching import ReadSide, taught
    ck = torch.load(start, map_location="cpu", weights_only=True, mmap=True)
    head = torch.nn.Sequential(torch.nn.Linear(384, 384), torch.nn.GELU(), torch.nn.Linear(384, 51))
    head.load_state_dict({k.removeprefix("value_head."): v.float() for k, v in ck["model_state"].items()
                          if k.startswith("value_head.")})
    atoms, pairs = torch.linspace(-1.0, 1.0, 51), {}
    for row, (game, n) in enumerate(zip(games.of_game, games.n)):
        at = games.at[row, :n]
        pairs.setdefault(game, []).append(ReadSide(torch.from_numpy(games.index[at]), games.rows[torch.from_numpy(at)],
                                                   float(games.z[row])))
    step, _ = taught(head, atoms, [tuple(p) for p in pairs.values() if len(p) == 2], sweeps=sweeps, lam=lam, lr=lr,
                     device=torch.device("cpu"))
    with torch.no_grad():
        for name, x in head.named_parameters():
            x += step[name]

    def read(rows: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return torch.cat([(torch.softmax(head(part.float()), -1) * atoms).sum(-1)
                              for part in rows.split(65536)]).double().numpy()

    return read


Estimate = Callable[[str, int, Games], np.ndarray]      # (direction, half, the games to read) -> what the credits count from


def table(name: str, sets: Dict[str, List[Games]], estimate: Estimate, first: Dict[str, np.ndarray]) -> str:
    """One estimate's lines. `first` keeps the first one's readings, which the later ones are compared with."""
    out, share = [name], None
    for which, halves in sets.items():
        got = [g.reading(estimate(which, i, g)) for i, g in enumerate(halves)]
        weights = np.array([g.on.sum() for g in halves], float)
        games = np.concatenate([r["games"] for r in got], 1)
        squares = np.average([r["squares"] for r in got], axis=0, weights=weights)
        unit = ELO / np.sqrt(np.average([g.kl for g in halves], weights=weights)) / (2 * games.shape[1])
        total, error = games.sum(1) * unit, games.std(1) * np.sqrt(games.shape[1]) * unit
        less = games - first.setdefault(which, games)
        k = LAMS.index(0.95)
        out.append(f"  {which:5s} error {np.average([r['error'] for r in got], weights=weights):.4f} | " + " ".join(
            f"{lam:g}: {t:+.0f} ± {e:.0f}" for lam, t, e in zip(LAMS, total, error)) + " | lag " + " ".join(
            f"{lo}+: {t:+.0f} ± {e:.0f}" for (lo, _), t, e in zip(LAGS, total[len(LAMS):], error[len(LAMS):]))
            + f" | less the first, 0.95: {less[k].sum() * unit:+.0f} ± {less[k].std() * np.sqrt(games.shape[1]) * unit:.0f}")
        out.append("        the credits' mean square " + " ".join(f"{lam:g}: {s:.4f}" for lam, s in zip(LAMS, squares)))
        if which == "harm":
            share = (total[:len(LAMS)] / WORTH["harm"][0]) ** 2 / squares
    if share is not None:
        out.append("        a game's worth along the loss " + " ".join(f"{lam:g}: {s:.1f}" for lam, s in zip(LAMS, share)))
    return "\n".join(out)


def critics_of(folder: Path, which: str, games: Games) -> Dict[str, np.ndarray]:
    """Per critic its estimate at each decision of the games, from its side's view."""
    held: Dict[str, List[np.ndarray]] = {}
    for part, names, _ in games.parts:
        with np.load(folder / ("harm.npz" if which == "harm" else f"false_{part.number:04d}.npz")) as f:
            number = {str(n).removesuffix(".game.jsonl.gz"): i for i, n in enumerate(f["names"])}
            starts = np.searchsorted(f["game"], np.arange(len(number) + 1))
            for critic in set(f.files) - {"names", "game", "index", "side"}:
                v = f[critic]
                held.setdefault(critic, []).extend(v[starts[number[n]]:starts[number[n] + 1]] for n in names)
    return {k: np.concatenate(v) * games.sign for k, v in held.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--rounds", type=int, nargs="+", default=list(range(41, 49)), help="of the false direction")
    ap.add_argument("--along", nargs="+", choices=list(WORTH), default=list(WORTH), help="the directions read")
    ap.add_argument("--critic", type=Path)
    ap.add_argument("--heads", nargs="+", metavar="SWEEPS:LAMBDA:RATE")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    begun = time.time()

    def say(text: str) -> None:
        print(f"{text}  ({time.time() - begun:.0f} s)", flush=True)
        if a.out:
            with a.out.open("a", encoding="utf-8") as f:
                f.write(text + "\n")

    harm = a.runs / "known_harm_20261230"
    one = [Part(1, harm / "rows", harm / "games/round_0001/games_self")]
    by_round = [Part(k, a.runs / "head_rows_20261230", a.runs / f"grad_bank_small_fifth/games/round_{k:04d}/games_self")
                for k in a.rounds]

    def half(which: int) -> Callable[[int], np.ndarray]:
        return lambda n: (np.random.default_rng(1).permutation(n) < n // 2) == (which == 0)

    parts = {"false": [(by_round[i::2], None) for i in (0, 1)], "harm": [(one, half(i)) for i in (0, 1)]}
    sets = {k: [Games(*of, rows=bool(a.heads)) for of in parts[k]] for k in a.along}
    say("; ".join(f"{k}: {sum(g.games for g in v)} games, {sum(g.on.sum() for g in v)} decisions, a KL of "
                  f"{np.mean([g.kl for g in v]):.4f}, worth {WORTH[k][0]:+d} ± {WORTH[k][1]}" for k, v in sets.items()))
    first: Dict[str, np.ndarray] = {}
    say(table("served, both sides'", sets, lambda which, i, g: g.seen(g.v), first))
    say(table("served, its own side's", sets, lambda which, i, g: g.seen(g.v, both=False), first))
    if a.critic:
        read = {(which, i): critics_of(a.critic, which, g) for which, gs in sets.items() for i, g in enumerate(gs)}
        for critic in sorted(next(iter(read.values()))):
            say(table(f"critic {critic}", sets, lambda which, i, g: g.seen(read[which, i][critic], both=False), first))
            say(table(f"critic {critic} with the served, both sides'", sets,
                      lambda which, i, g: 0.5 * (g.seen(read[which, i][critic], both=False) + g.seen(g.v)), first))
    bank = a.runs / "grad_bank_small_fifth"
    for spec in a.heads or ():
        sweeps, lam, lr = (float(x) for x in spec.split(":"))
        heads = {(which, i): taught_on(gs[1 - i], bank / ("pi_0040.pt" if which == "false" else "pi_0032.pt"),
                                       int(sweeps), lam, lr) for which, gs in sets.items() for i in (0, 1)}
        say(table(f"head taught {spec}", sets, lambda which, i, g: g.seen(heads[which, i](g.rows)), first))


if __name__ == "__main__":
    main()
