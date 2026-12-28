"""A teacher's whole laws at every decision of stored games, one file a
game-side (tools/turn_data.py): the network that reads each decision alone is
run along the game with its own memory, and its log probability of every legal
choice is kept, with the law of its win estimate.

    python tools/turn_laws.py --teacher pi.pt --games DIR [DIR ...] --out LAWS [--minutes 40]

A game-side whose file exists is passed over, so the tool goes on where it was
stopped. A STOP file in --out ends it between two batches.
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools import turn_data  # noqa: E402
from tools.eval_provenance import file_sha256  # noqa: E402
from tools.pg_game_pass import game_records  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import positions_of, read_record  # noqa: E402
from tools.turn_data import SideKey, law_file, write_laws  # noqa: E402
from wesnoth_ai.host_copy import to_device  # noqa: E402
from wesnoth_ai.law_loss import Law, choices_of, laws_of, stage_choices  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402

log = logging.getLogger("turn_laws")


@dataclass
class _Walk:
    """One game-side being read: its decisions and the laws so far."""
    key: SideKey
    raws: List
    choices: List
    shadow: List[bool]
    laws: List[Law] = field(default_factory=list)


def _decisions(key: SideKey, path: str):
    W = turn_data._W
    ps = positions_of(read_record(Path(path)), W["types"], W["factions"], game=key[0], verify=W["verify"],
                      unit_row_version=W["unit_row_version"]).sides[key[1]]
    for p in ps:                             # the lists of positions and ids go nowhere: no tensor is made of them
        p.raw.hex_positions, p.raw.unit_positions, p.raw.unit_ids = [], [], []
    return key, [p.raw for p in ps], [choices_of(p.masks) for p in ps], [p.shadow for p in ps]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--games", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--streams", type=int, default=64)
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--minutes", type=float, default=0.0, help="0: until every game is read")
    ap.add_argument("--limit", type=int, default=0, help="read this many game-sides at most")
    ap.add_argument("--seed", type=int, default=20261228, help="the order of the game-sides")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    turn_data.copies_in_queue_option(ap)
    args = ap.parse_args(argv)
    turn_data.hold_the_mode(args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    turn_data.hold_teacher(args.out, file_sha256(args.teacher))
    ck = torch.load(args.teacher, map_location="cpu", weights_only=True)
    encoder, model = network_of(ck, device)
    settings = dict(types=ck["unit_type_to_id"], factions=ck["faction_to_id"], near=1, laws=None, verify=False,
                    unit_row_version=int(ck.get("unit_row_version", 1)))
    records = game_records(args.games)
    keys = [(g, s) for g in sorted(records) for s in (1, 2)]
    random.Random(args.seed).shuffle(keys)
    if args.limit:
        keys = keys[:args.limit]
    todo = [k for k in keys if not law_file(args.out, *k).exists()]
    log.info("%d game-sides, %d to read", len(keys), len(todo))
    pool = ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=turn_data._worker_init,
                               initargs=(settings,))
    waiting = [pool.submit(_decisions, k, str(records[k[0]])) for k in todo[:2 * args.streams]]
    unsent = todo[2 * args.streams:]
    slots, d = args.slots, model.d_model
    first = model.initial_memory(slots).detach().to(device)
    walks: List[Optional[_Walk]] = [None] * args.streams
    memory = torch.zeros(args.streams, slots, d, device=device)
    t0, done, sides, batches = time.time(), 0, 0, 0
    fp16 = device.type == "cuda"
    with torch.no_grad():
        while True:
            for i, w in enumerate(walks):
                while w is None and waiting:
                    key, raws, choices, shadow = waiting.pop(0).result()
                    if unsent:
                        k = unsent.pop(0)
                        waiting.append(pool.submit(_decisions, k, str(records[k[0]])))
                    if raws:
                        w = walks[i] = _Walk(key, raws, choices, shadow)
                        memory[i] = first
            live = [i for i, w in enumerate(walks) if w is not None]
            if not live or (args.out / "STOP").exists() or (args.minutes and time.time() - t0 > 60 * args.minutes):
                break
            at = [len(walks[i].laws) for i in live]
            raws = [walks[i].raws[t] for i, t in zip(live, at)]
            choices = [walks[i].choices[t] for i, t in zip(live, at)]
            here = to_device(torch.tensor(live), device)
            mems = MemoryBatch(padded=memory.index_select(0, here), counts=[slots] * len(live))
            with model.autocast_with_copy(device.type, torch.float16 if fp16 else None, fp16):
                out = model.forward_embedded(encoder.embed_staged(encoder.stage_raws(raws, device=device)), memory=mems,
                                             packed=True)
            batch = stage_choices(choices, out.actor_logits.shape[1], out.target_logits.shape[2], device)
            kept = to_device(torch.tensor([walks[i].shadow[t] for i, t in zip(live, at)]), device)[:, None, None]
            memory.index_copy_(0, here, torch.where(kept, mems.padded, out.memory_padded))
            for i, law in zip(live, laws_of(out, choices, batch)):
                w = walks[i]
                w.laws.append(law)
                if len(w.laws) == len(w.raws):
                    write_laws(law_file(args.out, *w.key), w.laws)
                    walks[i] = None
                    sides += 1
            done += len(live)
            batches += 1
            if batches % 100 == 0:
                log.info("%d decisions, %d game-sides written in %.0f s (%.2f ms a decision)", done, sides,
                         time.time() - t0, 1e3 * (time.time() - t0) / done)
    pool.shutdown(cancel_futures=True)
    summary = dict(teacher=str(args.teacher), decisions=done, game_sides=sides, seconds=round(time.time() - t0, 1),
                   left=sum(not law_file(args.out, *k).exists() for k in keys))
    with open(args.out / "summary.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
    log.info("done: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
