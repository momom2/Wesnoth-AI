"""reference.py: the float32 gradient of a few games on the processor, as the yardstick for the two float16 forms of the
pass on the card (read_walk.py), and the walk back against today's form in float32. README.md beside this file.

    <.venv python> reference.py <network> <out, new> <game record>...

Copies the records and their results into <out>, runs today's form of the pass over them in float32, writes the
memories its decisions read as the play would have kept them (tools/memory_log.py) and its sums as <out>/float32.pt,
then walks back over the same games, from the exact memories and from the kept float16 rows. At idle priority on two
threads, beside a run: 3.4 s a decision for the first and 2.5 for each of the others at the larger network's size.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tools")]

from tools import pg_game_pass as pass_tool  # noqa: E402
from tools.memory_log import write_memories  # noqa: E402
from tools.pg_positions import result_path  # noqa: E402
from tools.pg_schedule import PGMemoryRouter  # noqa: E402
from training.metrics.played_memories_20261226.read_walk import apart  # noqa: E402


def run(network: Path, games: Path, **config) -> Dict:
    t0 = time.time()
    out = pass_tool.GamePass(network, pass_tool.game_records([games]), torch.device("cpu"), pass_tool.GamePassConfig(
        streams=4, group_decisions=2600, lam=0.99, recompute=True, **config)).run()
    print(f"{config or 'as it is'}: {out['decisions']} decisions of {out['game_sides']} game-sides in "
          f"{time.time() - t0:.0f} s, norm {out['norm']:.5g}, replay {out['replay']}", flush=True)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("network", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("records", type=Path, nargs="+")
    a = ap.parse_args(argv)
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(2)
    a.out.mkdir(parents=True)
    for r in a.records:
        shutil.copy(r, a.out / r.name)
        shutil.copy(result_path(r), a.out / result_path(r).name)

    read: Dict[Tuple[str, int], List[np.ndarray]] = {}
    batch = PGMemoryRouter.batch

    def keeping(self, steps):
        m = batch(self, steps)
        for s, row in zip(steps, m.padded.detach()):
            read.setdefault((s.game_side.file, s.game_side.side), []).append(row.numpy().copy())
        return m

    PGMemoryRouter.batch = keeping
    try:
        whole = run(a.network, a.out)
    finally:
        PGMemoryRouter.batch = batch
    exact = {k: np.stack(rows) for k, rows in read.items()}
    for (game, side), rows in exact.items():
        write_memories(a.out, game, side, rows.astype(np.float16))
    pass_tool.save_grad(whole, a.out / "float32.pt")

    from_files = pass_tool.read_memories
    for name, reader in (("exact", lambda folder, game, side, shape: exact[(game, side)]), ("float16_rows", from_files)):
        pass_tool.read_memories = reader
        path = a.out / f"walk_{name}.pt"
        pass_tool.save_grad(run(a.network, a.out, played_memories=True), path)
        for g, r in apart(a.out / "float32.pt", path).items():
            print(f"  {name:13s} {g:15s} norm {r['norm']:.4g} difference {r['difference']:.3g} cosine {r['cosine']:.8f}",
                  flush=True)
        path.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
