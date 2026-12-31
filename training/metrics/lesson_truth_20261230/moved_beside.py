"""How the log probabilities of a stored round's moves, played and drawn beside those, change along a direction (README.md, "Every
choice judged on the finished turn"; `finished.py` reads the file).

    <ROCm python> moved_beside.py BANK DIRECTION.pt OUT.npz ROUND [--scale 0.1] [--games 800] [--copies-in-queue]

As moved.py, from the network that played the round moved by SCALE times the direction forward and back. OUT.npz: `names` of the
games, and for each move `game`, `side`, `index` (its decision's place in the log), `place` (0: the move played, k: the k-th drawn
beside it), `slope` (for a whole unit of the direction); and `kl`, half the mean square of the played moves' slopes.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tools"), str(Path(__file__).resolve().parent)]

from moved import GROUP, ROWS, SLOTS, STREAMS, moved_by  # noqa: E402  (the repository's, found by the path above)
from tools.pg_game_pass import deal_groups, game_records  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import PositionLoader, record_facts, start_processes  # noqa: E402
from tools.turn_data import copies_in_queue_option, hold_the_mode  # noqa: E402
from tools.turn_walk import TurnWalk, turns_of  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run, to_device, to_host  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.pg_loss import legal_log_probs  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402


class Reader(TurnWalk):
    """The pass's way through the turns of some game-sides, first to last, that keeps only the moves' log probabilities."""

    @torch.no_grad()
    def read(self, positions: Sequence[List]) -> List[Tuple[int, int, np.ndarray]]:
        """For each decision (its game-side, its place in the game's log, the log probabilities of its moves, the one played first)."""
        sides, got = [turns_of(p, [[0.0] * (1 + len(q.beside or ())) for q in p]) for p in positions], []
        memory = self.model.initial_memory(self.slots).to(self.device)[None].expand(len(sides), -1, -1)
        for t in range(max(len(s) for s in sides)):
            for part in self._parts(sides, [i for i, s in enumerate(sides) if t < len(s)], t):
                turns = [sides[i][t] for i in part]
                more = any(t + 1 < len(sides[i]) for i in part)
                staged, index, batch, _, *_ = self._staged(turns, [0.0] * len(part), closing=more)
                at = to_device(torch.tensor(part), self.device, pin=False)
                held = MemoryBatch(padded=memory.index_select(0, at), counts=[self.slots] * len(part))
                with self.model.autocast_with_copy(self.device.type, self.autocast, self.autocast is not None):
                    out, written = self.model.forward_turns(self.encoder.embed_staged(staged), index, held)
                if written is not None:
                    memory = memory.index_copy(0, at, written)
                rows = to_host(legal_log_probs(out.float32(), batch).float()).numpy()
                asked = [(i, p) for i, turn in zip(part, turns) for p in turn.positions]
                got += [(i, p.index, row[:1 + len(p.beside or ())].copy()) for (i, p), row in zip(asked, rows)]
        return got


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bank", type=Path)
    ap.add_argument("direction", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("round", type=int)
    ap.add_argument("--scale", type=float, default=0.1, help="times the direction, each way")
    ap.add_argument("--games", type=int, default=800)
    ap.add_argument("--workers", type=int, default=6)
    copies_in_queue_option(ap)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    hold_the_mode(a)
    if a.copies_in_queue:
        let_copies_run()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp16, pool, k = device.type == "cuda", start_processes(a.workers), a.round
    direction = torch.load(a.direction, map_location="cpu", weights_only=True)
    files = dict(sorted(game_records([a.bank / f"games/round_{k:04d}/games_self"]).items())[:a.games])
    lengths = {GameSide(g, s): int(f["decisions"]) for g, of in record_facts(files, pool=pool).items() for s, f in of.items()
               if int(f["decisions"]) > 0}
    groups, said = deal_groups(lengths, STREAMS, GROUP), {}
    last = {g.file: i for i, group in enumerate(groups) for g in group}             # where each game is needed last
    for sign in (1, -1):
        begun = time.time()
        ck: Dict = torch.load(a.bank / f"pi_{k - 1:04d}.pt", map_location="cpu", weights_only=True)
        encoder, model = network_of(moved_by(ck, direction, sign * a.scale), device)
        loader = PositionLoader(files, dict(encoder.unit_type_to_id), dict(encoder.faction_to_id), near=model.turn_form,
                                unit_row_version=encoder.unit_row_version, pool=pool)
        reader = Reader(encoder, model, device, autocast=torch.float16 if fp16 else None, slots=SLOTS, recompute=False,
                        value_loss=False, rows=ROWS)
        for i, group in enumerate(groups):
            for ahead in groups[i:i + 2]:
                loader.prefetch({g.file for g in ahead})
            for s, index, row in reader.read([loader.side(g.file, g.side) for g in group]):
                said.setdefault((group[s].file, group[s].side, index), []).append(row)
            for file in {g.file for g in group if last[g.file] == i}:
                loader.release(file)
        print(f"{sign:+d}: {time.time() - begun:.0f} s", flush=True)
        del loader, reader, model, encoder
    decisions = sorted(said)
    names = sorted({d[0] for d in decisions})
    number, moves = {g: i for i, g in enumerate(names)}, np.array([len(said[d][0]) for d in decisions])
    slope = np.concatenate([(said[d][0] - said[d][1]) / (2 * a.scale) for d in decisions])
    place = np.concatenate([np.arange(n, dtype=np.int16) for n in moves])
    kl = float(np.mean(slope[place == 0] ** 2) / 2)
    np.savez(a.out, names=np.array(names), game=np.repeat(np.array([number[d[0]] for d in decisions], np.int32), moves),
             side=np.repeat(np.array([d[1] for d in decisions], np.int8), moves),
             index=np.repeat(np.array([d[2] for d in decisions], np.int32), moves), place=place, slope=slope, kl=kl)
    print(f"round {k}: {len(decisions)} decisions, {len(slope)} moves; KL of a unit {kl:.4f}, of the way moved {kl * a.scale ** 2:.5f}")
    if pool is not None:
        pool.shutdown()


if __name__ == "__main__":
    main()
