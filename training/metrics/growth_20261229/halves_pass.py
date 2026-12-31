"""halves_pass.py SMALL.pt [--only 0|1] ARGUMENTS OF tools/pg_game_pass.py (from the tree it is started in): the pass, over two halves of the games dealt apart (by the game's name), each half's gradient and natural step kept beside the whole's in OUT.halves.pt.
The checkpoint may be a network grown from SMALL, which plays as SMALL does, over the games that SMALL played. With --only the pass takes that half alone. What one half promises along the other's step is the lesson's signal, free of its noise."""

import json
import sys
import time
import zlib
from pathlib import Path

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "tools")]


def half(name):
    return zlib.crc32(name.encode()) & 1


def main():
    import torch
    import tools.eval_provenance as provenance
    import tools.pg_game_pass as gp

    args = sys.argv[1:]
    small = Path(args.pop(0))
    only = int(args.pop(1)) if args[0] == "--only" else None
    args = args[1:] if args and args[0] == "--only" else args
    own, out = Path(args[args.index("--checkpoint") + 1]), Path(args[args.index("--out") + 1])
    plain_sha = provenance.file_sha256
    provenance.file_sha256 = lambda path, *a, **k: plain_sha(small if Path(path) == own else path, *a, **k)
    init, natural = gp.GamePass.__init__, gp.GamePass._natural
    kept = {}

    def begin(self, *a, **k):
        init(self, *a, **k)
        c = self.config
        two = [
            gp.deal_groups({g: n for g, n in self.lengths.items() if half(g.file) == h}, c.streams, c.group_decisions)
            for h in (0, 1)
        ]
        if only is not None:
            self.others = {**self.others, **{g: n for g, n in self.lengths.items() if half(g.file) != only}}
            self.lengths = {g: n for g, n in self.lengths.items() if half(g.file) == only}
            self.groups = two[only]
        else:
            self.groups = []  # A B B A A B B A …: every second one is of each half in turn
            for i in range(max(map(len, two))):
                self.groups += [t[i] for t in (two if i % 2 == 0 else two[::-1]) if i < len(t)]
        self.at, self.halves, self.n = 0, {}, [0, 0]
        print("groups:", [len(t) for t in two], "sides:", [sum(map(len, t)) for t in two], flush=True)

    def add(self, total, grad):
        group = self.groups[self.at]
        self.at += 1
        h = half(group[0].file)
        assert all(half(g.file) == h for g in group)
        self.n[h] += len(group)
        mine = self.halves.setdefault(h, {n: torch.zeros_like(t) for n, t in total.items()})
        square = torch.zeros((), dtype=torch.float64, device=self.device)
        for n, g in grad.items():
            x = gp.to_host(g)
            total[n] += x
            mine[n] += x
            square += (g.double() ** 2).sum()
        return float(square.sqrt())

    def solve_all(self, total):
        got = natural(self, total)
        if only is None:
            whole = [sum(self.halves[h][n].double() for h in (0, 1)) / sum(self.n) - total[n].double() for n in total]
            print(
                "the halves make up the whole to",
                max(float(w.abs().max()) for w in whole),
                "of",
                max(float(t.abs().max()) for t in total.values()),
                flush=True,
            )
            for h in (0, 1):
                t = {n: x / self.n[h] for n, x in self.halves[h].items()}
                step, figures = natural(self, t)
                kept[h] = {"total": t, "step": step, "natural": figures, "sides": self.n[h]}
            torch.save(kept, out.with_suffix(".halves.pt"))
            print("halves kept", json.dumps({h: k["natural"] for h, k in kept.items()}), flush=True)
        return got

    gp.GamePass.__init__, gp.GamePass._add, gp.GamePass._natural = begin, add, solve_all
    begun = time.time()
    rc = gp.main(args)
    print("in all", round(time.time() - begun), "s", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
