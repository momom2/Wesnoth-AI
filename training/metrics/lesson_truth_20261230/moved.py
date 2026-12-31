"""What the moves of stored games would be worth to a network moved a little along a direction: their log probabilities
under it (README.md, "What a turn ended early is worth"; `line_way.py` reads the files).

    <ROCm python> moved.py BANK DIRECTION.pt OUT ROUND [ROUND ...] [--scale 0.2236] [--games 1600] [--copies-in-queue]

BANK holds the networks of a line, pi_NNNN.pt, and its rounds' games against itself, games/round_NNNN/games_self. Round k's
games were played by pi_{k-1}, which is moved by SCALE times the direction, a step by the parameters' names. OUT/along_NNNN.npz:
`names` of the games, and for each decision `game`, `side`, `index`, its move's log probability `moved` and as the play `logged` it.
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
sys.path[:0] = [str(REPO), str(REPO / "tools")]

from tools.pg_game_pass import deal_groups, game_records  # noqa: E402  (the repository's, found by the path above)
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import PositionLoader, record_facts, start_processes  # noqa: E402
from tools.turn_data import copies_in_queue_option, hold_the_mode  # noqa: E402
from tools.turn_walk import TurnWalk, turns_of  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run, to_device, to_host  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.pg_loss import action_log_probs  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402

SLOTS, ROWS, STREAMS, GROUP = 64, 12000, 32, 8192       # as the loop's pass


class Reader(TurnWalk):
    """The pass's way through the turns of some game-sides, first to last, that keeps only the moves' log probabilities."""

    @torch.no_grad()
    def read(self, positions: Sequence[List]) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        """(the log probabilities, for each its game-side and its place in the game's log)"""
        sides, got, where = [turns_of(p, [0.0] * len(p)) for p in positions], [], []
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
                got.append(action_log_probs(out.float32(), batch).float())
                where += [(i, p.index) for i, turn in zip(part, turns) for p in turn.positions]
        return torch.cat(got), where


def moved_by(checkpoint: Dict, direction: Dict[str, torch.Tensor], scale: float) -> Dict:
    """The checkpoint with `scale` times the direction added to its weights, in place."""
    found = 0
    for part, tag in (("model_state", "model."), ("encoder_state", "encoder.")):
        for n, w in checkpoint[part].items():
            d = direction.get(n, direction.get(tag + n))
            if d is not None:
                checkpoint[part][n] = w + scale * d.to(w.dtype)
                found += 1
    if found != len(direction):
        raise SystemExit(f"{found} of the direction's {len(direction)} parameters are the network's")
    return checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bank", type=Path)
    ap.add_argument("direction", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("rounds", type=int, nargs="+")
    ap.add_argument("--scale", type=float, default=0.05 ** 0.5, help="times the direction (of one with a KL of 0.10 the default moves by 0.005)")
    ap.add_argument("--games", type=int, default=1600)
    ap.add_argument("--workers", type=int, default=6)
    copies_in_queue_option(ap)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    hold_the_mode(a)
    if a.copies_in_queue:
        let_copies_run()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp16, pool = device.type == "cuda", start_processes(a.workers)
    direction = torch.load(a.direction, map_location="cpu", weights_only=True)
    a.out.mkdir(parents=True, exist_ok=True)
    for k in a.rounds:
        begun = time.time()
        ck = torch.load(a.bank / f"pi_{k - 1:04d}.pt", map_location="cpu", weights_only=True)
        encoder, model = network_of(moved_by(ck, direction, a.scale), device)
        files = dict(sorted(game_records([a.bank / f"games/round_{k:04d}/games_self"]).items())[:a.games])
        lengths = {GameSide(g, s): int(f["decisions"]) for g, of in record_facts(files, pool=pool).items() for s, f in of.items()
                   if int(f["decisions"]) > 0}
        loader = PositionLoader(files, dict(encoder.unit_type_to_id), dict(encoder.faction_to_id), near=model.turn_form,
                                unit_row_version=encoder.unit_row_version, pool=pool)
        reader = Reader(encoder, model, device, autocast=torch.float16 if fp16 else None, slots=SLOTS, recompute=False,
                        value_loss=False, rows=ROWS)
        groups, moved, rows = deal_groups(lengths, STREAMS, GROUP), [], []
        last = {g.file: i for i, group in enumerate(groups) for g in group}         # where each game is needed last
        for i, group in enumerate(groups):
            for ahead in groups[i:i + 2]:
                loader.prefetch({g.file for g in ahead})
            positions = [loader.side(g.file, g.side) for g in group]
            logged = [{p.index: p.logp for p in of} for of in positions]
            x, where = reader.read(positions)
            moved.append(to_host(x))
            rows += [(group[s].file, group[s].side, index, logged[s][index]) for s, index in where]
            for file in {g.file for g in group if last[g.file] == i}:
                loader.release(file)
        names = sorted({r[0] for r in rows})
        number, moved = {g: i for i, g in enumerate(names)}, torch.cat(moved).numpy()
        logged = np.array([r[3] for r in rows])
        np.savez(a.out / f"along_{k:04d}.npz", names=np.array(names), game=np.array([number[r[0]] for r in rows], np.int32),
                 side=np.array([r[1] for r in rows], np.int8), index=np.array([r[2] for r in rows], np.int32), moved=moved, logged=logged)
        ratio = moved - logged
        print(f"round {k}: {len(moved)} decisions of {len(names)} games in {time.time() - begun:.0f} s; a KL of {-ratio.mean():.5f}, half the "
              f"log ratio's square {np.mean(ratio ** 2) / 2:.5f}, the largest {np.abs(ratio).max():.2f}", flush=True)
        del loader, reader, model, encoder
    if pool is not None:
        pool.shutdown()


if __name__ == "__main__":
    main()
