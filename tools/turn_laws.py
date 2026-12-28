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
from typing import Dict, List, Optional, Sequence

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


class Teacher:
    """A network that reads each decision alone, whose laws are written to
    `out`, a file a game-side (turn_data.write_laws). `streams`: the
    game-sides read at a time, each one decision a forward."""

    def __init__(self, checkpoint: Path, out: Path, device: torch.device, streams: int = 64, slots: int = 64,
                 workers: int = 4):
        self.out, self.device, self.streams, self.slots, self.workers = Path(out), device, streams, slots, workers
        self.out.mkdir(parents=True, exist_ok=True)
        self.sha256 = file_sha256(checkpoint)
        turn_data.hold_teacher(self.out, self.sha256)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.encoder, self.model = network_of(ck, device)
        self._settings = dict(types=ck["unit_type_to_id"], factions=ck["faction_to_id"], near=1, laws=None, verify=False,
                              unit_row_version=int(ck.get("unit_row_version", 1)))

    def missing(self, keys: Sequence[SideKey]) -> List[SideKey]:
        return [k for k in keys if not law_file(self.out, *k).exists()]

    @torch.no_grad()
    def write(self, records: Dict[str, Path], keys: Sequence[SideKey], minutes: float = 0.0) -> Dict:
        """Writes the laws of the game-sides `keys` that have none yet, until
        all have, `minutes` have passed (0: no limit) or a STOP file stands
        in the folder; what was done."""
        todo = self.missing(keys)
        t0, done, sides, batches = time.time(), 0, 0, 0
        if todo:
            pool = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"),
                                       initializer=turn_data._worker_init, initargs=(self._settings,))
            waiting = [pool.submit(_decisions, k, str(records[k[0]])) for k in todo[:2 * self.streams]]
            unsent = todo[2 * self.streams:]
            first = self.model.initial_memory(self.slots).detach().to(self.device)
            walks: List[Optional[_Walk]] = [None] * self.streams
            memory = torch.zeros(self.streams, self.slots, self.model.d_model, device=self.device)
            while not (self.out / "STOP").exists() and not (minutes and time.time() - t0 > 60 * minutes):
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
                if not live:
                    break
                sides += self._read(walks, live, memory)
                done += len(live)
                batches += 1
                if batches % 100 == 0:
                    log.info("%d decisions, %d game-sides written in %.0f s (%.2f ms a decision)", done, sides,
                             time.time() - t0, 1e3 * (time.time() - t0) / done)
            pool.shutdown(cancel_futures=True)
        return dict(decisions=done, game_sides=sides, seconds=round(time.time() - t0, 1), left=len(self.missing(keys)))

    def _read(self, walks: List[Optional[_Walk]], live: Sequence[int], memory: torch.Tensor) -> int:
        """One decision of each live walk; a walk read to its end is written
        and leaves its place. How many were."""
        at = [len(walks[i].laws) for i in live]
        choices = [walks[i].choices[t] for i, t in zip(live, at)]
        here = to_device(torch.tensor(live), self.device)
        mems = MemoryBatch(padded=memory.index_select(0, here), counts=[self.slots] * len(live))
        fp16 = self.device.type == "cuda"
        with self.model.autocast_with_copy(self.device.type, torch.float16 if fp16 else None, fp16):
            staged = self.encoder.stage_raws([walks[i].raws[t] for i, t in zip(live, at)], device=self.device)
            out = self.model.forward_embedded(self.encoder.embed_staged(staged), memory=mems, packed=True)
        batch = stage_choices(choices, out.actor_logits.shape[1], out.target_logits.shape[2], self.device)
        # A refused decision left the memory as it was.
        kept = to_device(torch.tensor([walks[i].shadow[t] for i, t in zip(live, at)]), self.device)[:, None, None]
        memory.index_copy_(0, here, torch.where(kept, mems.padded, out.memory_padded))
        written = 0
        for i, law in zip(live, laws_of(out, choices, batch)):
            w = walks[i]
            w.laws.append(law)
            if len(w.laws) == len(w.raws):
                write_laws(law_file(self.out, *w.key), w.laws)
                walks[i] = None
                written += 1
        return written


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
    teacher = Teacher(args.teacher, args.out, torch.device(args.device), args.streams, args.slots, args.workers)
    records = game_records(args.games)
    keys = [(g, s) for g in sorted(records) for s in (1, 2)]
    random.Random(args.seed).shuffle(keys)
    if args.limit:
        keys = keys[:args.limit]
    log.info("%d game-sides, %d to read", len(keys), len(teacher.missing(keys)))
    summary = dict(teacher=str(args.teacher), **teacher.write(records, keys, args.minutes))
    with open(args.out / "summary.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
    log.info("done: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
