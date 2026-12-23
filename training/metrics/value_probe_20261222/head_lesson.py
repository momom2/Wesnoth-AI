"""What the proposal's first step could give: the network's own value head, taught on from its kept copy by the run's
loss, learning rate and four game-sides a step, on the global rows value_probe.py kept. Two lessons from the same
start, Adam's memory filled by today's: the results (as today) and the odds the players logged. Read for the last
weights and for the 0.998 average of them, since that average is what the proposal's numbers are read on.

What it leaves out: the rows stand still (in the run every step moves them, and the head has to follow), and the
same game-sides come again (in the run each is new), so late steps here learn the games by heart.

    python head_lesson.py OUT NET                   each eighth of the game-sides read by a head taught on the others
    python head_lesson.py OUT NET --carry OWN REF   taught on all of OUT, then read on the larger network's own games:
                                                    OWN and REF hold own_games.py's rows of the same games, by NET and
                                                    by the small network, whose estimates are the reference
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse
import copy
import ctypes
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "C:/Users/momom2/Desktop/perso/projects/wesnoth_ai")
from pace import DRAWS, Games, read  # noqa: E402  the root's path comes first
from tools.pg_pass import network_of  # noqa: E402  the root's path comes first
from wesnoth_ai.pg_loss import value_cross_entropy  # noqa: E402  the root's path comes first

LR, SIDES, WARM, AVERAGE = 1e-4, 4, 1000, 0.998   # the run's rate and game-sides a step; the steps that fill Adam's
MARKS = (0, 25, 50, 100, 200, 400, 700, 1000, 1500, 2000)            # memory; the average the proposal reads
LESSONS, KINDS = ("results", "odds"), ("last", "average")
HEAD_LINE = ("error", "explains", "moves over 0.3", "signal", "noise", "pace")


def at_odds(logits, v):
    """The draft's loss (feature/teach-value-odds, wesnoth_ai/pg_loss.py, value_cross_entropy_at_odds)."""
    win, one = (1.0 + v.clamp(-1.0, 1.0)) / 2.0, torch.ones_like(v)
    return win * value_cross_entropy(logits, one) + (1.0 - win) * value_cross_entropy(logits, -one)


class Rows:
    """A folder's game-sides: the head's input rows, the logged estimate and the result at each decision."""

    def __init__(self, out):
        held = read(out)
        self.names = list(held)
        self.x = [torch.from_numpy(held[g][1].copy()) for g in self.names]
        self.meta = [held[g][0] for g in self.names]
        self.own, self.logged, self.z = np.concatenate(self.meta).T
        self.v, self.results = ([torch.tensor(m[:, c], dtype=torch.float32) for m in self.meta] for c in (1, 2))
        self.lengths = [len(m) for m in self.meta]
        self.start = np.concatenate([[0], np.cumsum(self.lengths)])


def lessons(head, rows, train, seed, marks, keep):
    """Teaches the head on the game-sides `train` by each lesson and calls keep(lesson, kind, step, head) at the
    marks. Returns the sizes of the steps, by lesson."""
    sizes = {}
    for lesson in LESSONS:
        h = copy.deepcopy(head)
        mean = [p.detach().clone() for p in h.parameters()]
        opt = torch.optim.Adam(h.parameters(), lr=0.0, betas=(0.9, 0.999), eps=1e-8)
        rng = np.random.default_rng(seed)

        def groups():
            while True:
                order = rng.permutation(train)
                for i in range(0, len(order) - SIDES + 1, SIDES):
                    yield order[i:i + SIDES]

        source = groups()

        def gradient(which):
            pick = next(source)
            logits = h(torch.cat([rows.x[i] for i in pick]))
            loss = (at_odds(logits, torch.cat([rows.v[i] for i in pick])) if which == "odds"
                    else value_cross_entropy(logits, torch.cat([rows.results[i] for i in pick])))
            opt.zero_grad(set_to_none=True)
            loss.mean().backward()                 # the run divides a step's gradient by its decisions

        def kept(step):
            now = [p.detach().clone() for p in h.parameters()]
            for kind, weights in (("last", now), ("average", mean)):
                for p, q in zip(h.parameters(), weights):
                    p.data.copy_(q)
                keep(lesson, kind, step, h)
            for p, q in zip(h.parameters(), now):
                p.data.copy_(q)

        # Adam's memory as the run would hand it over: filled by today's lesson, no step taken.
        if lesson == "results":
            for _ in range(WARM):
                gradient("results")
                opt.step()
            filled = copy.deepcopy(opt.state_dict())
        else:
            opt.load_state_dict(copy.deepcopy(filled))
        for group in opt.param_groups:
            group["lr"] = LR
        kept(0)
        sizes[lesson] = []
        for step in range(1, max(marks) + 1):
            gradient(lesson)
            before = [p.detach().clone() for p in h.parameters()]
            opt.step()
            sizes[lesson].append(sum(((p.detach() - q) ** 2).sum().item() for p, q in zip(h.parameters(), before)) ** 0.5)
            for q, p in zip(mean, h.parameters()):
                q.lerp_(p.detach(), 1 - AVERAGE)
            if step in marks:
                kept(step)
    return sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("net")
    ap.add_argument("--carry", nargs=2, metavar=("OWN", "REF"))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    torch.set_num_threads(a.threads)
    rows = Rows(a.out)
    ck = torch.load(a.net, map_location="cpu", weights_only=True)
    _, model = network_of(ck, torch.device("cpu"))
    del ck
    assert model.material_proj is None
    head, atoms = copy.deepcopy(model.value_head).float(), model._value_atoms.float()
    del model

    def value(h, x):
        with torch.no_grad():
            return (torch.softmax(h(x), -1) * atoms).sum(-1).numpy()

    again = np.concatenate([value(head, x) for x in rows.x])
    print(f"{len(rows.names)} game-sides, {len(rows.z)} decisions; the head on the kept rows against the estimate the probe read: "
          f"largest difference {np.abs(again - rows.own).max():.3f}, root mean square {np.sqrt(((again - rows.own)**2).mean()):.4f}",
          flush=True)
    marks = [m for m in MARKS if m <= a.steps]
    t0 = time.time()

    def told(k, of, sizes):
        for lesson, s in sizes.items():
            print(f"  part {k + 1} of {of}, {lesson}: {time.time() - t0:.0f} s; a step's size {np.mean(s[:50]):.4f} over the first 50, "
                  f"{np.mean(s[-50:]):.4f} over the last 50 (the run's head over steps 6,001 to 7,000: 0.022, half of them under "
                  "0.018)", flush=True)

    if a.carry:
        read_on, reference = Rows(a.carry[0]), Rows(a.carry[1])
        assert read_on.names == reference.names and read_on.lengths == reference.lengths
        truth, own, played = reference.own, read_on.own, read_on.logged
        games = Games(truth, read_on.z, read_on.lengths)
        orders = 4
        got = {(lesson, kind, m): np.zeros((orders, len(truth))) for lesson in LESSONS for kind in KINDS for m in marks}
        for k in range(orders):
            def keep(lesson, kind, step, h, k=k):
                got[lesson, kind, step][k] = np.concatenate([value(h, x) for x in read_on.x])
            told(k, orders, lessons(head, rows, np.arange(len(rows.names)), 100 + k, marks, keep))
        names = read_on.names
    else:
        folds = 8
        truth, own, played, names = rows.logged, rows.own, None, rows.names
        games = Games(truth, rows.z, rows.lengths)
        got = {(lesson, kind, m): np.zeros((1, len(truth))) for lesson in LESSONS for kind in KINDS for m in marks}
        for k, test in enumerate(np.array_split(np.random.default_rng(3).permutation(len(names)), folds)):
            def keep(lesson, kind, step, h, test=test):
                for i in test:
                    got[lesson, kind, step][0, rows.start[i]:rows.start[i + 1]] = value(h, rows.x[i])
            told(k, folds, lessons(head, rows, np.setdiff1d(np.arange(len(names)), test), 10 + k, marks, keep))
    sums, own_sums = games.sums(truth), games.sums(own)
    taught = {which: [games.sums(x) for x in e] for which, e in got.items()}
    game = [g.rsplit("|", 1)[0] for g in names]
    parts = {"all": np.arange(games.n)}
    if not a.carry:
        parts["the first 56, which the proposal's rule reads"] = np.arange(56)
    for label, sides in parts.items():
        # The two sides of one game share its result, so whole games are drawn again.
        of_game = [np.array([i for i in sides if game[i] == one]) for one in sorted({game[i] for i in sides})]
        rng = np.random.default_rng(0)
        draws = [sides] + [np.concatenate([of_game[k] for k in rng.integers(0, len(of_game), len(of_game))]) for _ in range(DRAWS)]

        def reading(estimates, draws=draws):
            return np.mean([[games.reading(s, sums, p) for p in draws] for s in estimates], 0)

        def line(t):
            return "  ".join(f"{h} {x:.3f} +- {d:.3f}" for h, x, d in zip(HEAD_LINE, t[0], t[1:].std(0)))

        def paired(t):
            return f"pace {t[0, 5]:+.3f} +- {t[1:, 5].std():.3f}, error {t[0, 0]:+.3f} +- {t[1:, 0].std():.3f}"

        first = reading([own_sums])
        print(f"{label}: {len(sides)} game-sides of {len(of_game)} games, {sum(len(games.at[i]) for i in sides)} decisions")
        print("  its head as it stands      " + line(first))
        if played is not None:
            print("  as logged while it played  " + line(reading([games.sums(played)])))
        table = {which: reading(e) for which, e in taught.items()}
        for (lesson, kind, m), t in table.items():
            e = taught[lesson, kind, m]
            each = "" if len(e) == 1 else "  each order " + " ".join(f"{games.reading(s, sums, sides)[5]:.3f}" for s in e)
            print(f"  {lesson:8s} {kind:8s} step {m:5d} " + line(t) + each)
        for kind in KINDS:
            for m in marks[1:]:
                odds, results = table["odds", kind, m], table["results", kind, m]
                print(f"  {kind:8s} step {m:5d}: odds less its head's {paired(odds - first)}; results less its head's "
                      f"{paired(results - first)}; odds less results {paired(odds - results)}", flush=True)


if __name__ == "__main__":
    main()
