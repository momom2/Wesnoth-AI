"""moved_to.py OUT.npz GAMES_DIR[,DIR ...] N START.pt NAME=NET.pt ... [--workers 6] [--cpu] [--copies-in-queue]: the log probabilities of N stored games' moves, those played and
those drawn beside them, under START and under each other network, which read a side's turn as one sequence. OUT.npz: `names` of the games; for each move `game`, `side`, `index`
(its decision's place in the log), `place` (0: the move played, k: the k-th drawn beside it); `START` and each NAME: [moves]. Run from the root of a tree."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [".", "tools", "training/metrics/lesson_truth_20261230"]


def main():
    from moved import GROUP, ROWS, SLOTS, STREAMS
    from moved_beside import Reader
    from tools.pg_game_pass import deal_groups, game_records
    from tools.pg_pass import network_of
    from tools.pg_positions import PositionLoader, record_facts, start_processes
    from tools.turn_data import copies_in_queue_option, hold_the_mode
    from wesnoth_ai.host_copy import let_copies_run
    from wesnoth_ai.sequence_streams import GameSide

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("games")
    ap.add_argument("n", type=int)
    ap.add_argument("start", type=Path)
    ap.add_argument("nets", nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cpu", action="store_true")
    copies_in_queue_option(ap)
    a = ap.parse_args()
    hold_the_mode(a)
    if a.copies_in_queue:
        let_copies_run()
    device, pool = torch.device("cpu" if a.cpu else "cuda"), start_processes(a.workers)
    every = sorted(game_records([Path(d) for d in a.games.split(",")]).items())
    files = dict(every[:: max(1, len(every) // a.n)][: a.n])
    lengths = {
        GameSide(g, s): int(f["decisions"])
        for g, of in record_facts(files, pool=pool).items()
        for s, f in of.items()
        if int(f["decisions"]) > 0
    }
    groups = deal_groups(lengths, STREAMS, GROUP)
    last = {g.file: i for i, group in enumerate(groups) for g in group}
    nets, said = {"START": a.start, **{x.partition("=")[0]: Path(x.partition("=")[2]) for x in a.nets}}, {}
    for name, path in nets.items():
        begun, got = time.time(), {}
        encoder, model = network_of(torch.load(path, map_location="cpu", weights_only=True), device)
        loader = PositionLoader(
            files,
            dict(encoder.unit_type_to_id),
            dict(encoder.faction_to_id),
            near=model.turn_form,
            unit_row_version=encoder.unit_row_version,
            pool=pool,
        )
        reader = Reader(
            encoder,
            model,
            device,
            autocast=None if a.cpu else torch.float16,
            slots=SLOTS,
            recompute=False,
            value_loss=False,
            rows=ROWS,
        )
        for i, group in enumerate(groups):
            for ahead in groups[i : i + 2]:
                loader.prefetch({g.file for g in ahead})
            for s, index, row in reader.read([loader.side(g.file, g.side) for g in group]):
                got[group[s].file, group[s].side, index] = row
            for file in {g.file for g in group if last[g.file] == i}:
                loader.release(file)
        said[name] = got
        print(f"{name}: {len(got)} decisions, {time.time() - begun:.0f} s", flush=True)
        del loader, reader, model, encoder
    decisions = sorted(said["START"])
    names = sorted({d[0] for d in decisions})
    number, moves = {g: i for i, g in enumerate(names)}, np.array([len(said["START"][d]) for d in decisions])
    np.savez(
        a.out,
        names=np.array(names),
        game=np.repeat(np.array([number[d[0]] for d in decisions], np.int32), moves),
        side=np.repeat(np.array([d[1] for d in decisions], np.int8), moves),
        index=np.repeat(np.array([d[2] for d in decisions], np.int32), moves),
        place=np.concatenate([np.arange(n, dtype=np.int16) for n in moves]),
        **{name: np.concatenate([got[d] for d in decisions]) for name, got in said.items()},
    )
    if pool is not None:
        pool.shutdown()


if __name__ == "__main__":
    main()
