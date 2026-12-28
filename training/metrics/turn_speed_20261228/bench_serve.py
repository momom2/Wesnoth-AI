"""Where a batch's time goes in the server of a network that reads turns (tools/serve_turns.py), in one process.

    <ROCm python> bench_serve.py NET OUT.json [--sizes 4 16 32 64] [--batches 120] [--same-as EARLIER.npz]

Each of B streams plays a stored game through, decision by decision, both sides on this server as in games against
itself; a batch is the next decision of every stream. Three readings a size:
- plain: the wall time a batch, and the host's time in each phase (the last one waits for the card);
- apart: the same with a wait for the card after each phase, so the card's own time by phase, and more in all;
- ahead: each batch launched before the last one is finished, two halves of 2 B streams in turn, as the server does
  under --inference-pipelined.
Every tenth batch's answers go to OUT.npz, so that another tree or mode can be held against their bits
(PYTHONPATH=<tree>;<tree>/tools reads another tree's code). In play the copies run in the kernels' own queue: start it
with PAL_DISABLE_SDMA=1 and no AMD_SERIALIZE_KERNEL.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path += [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parents[3] / "tools")]

import tools.serve_turns as st  # noqa: E402
import wesnoth_ai.server_priors as sp  # noqa: E402
from tools.eval_players import _load_policy  # noqa: E402
from tools.inference_seam import InferenceServer  # noqa: E402
from tools.pg_positions import positions_of, read_record  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run  # noqa: E402
from wesnoth_ai.turn_rows import TurnBuilder  # noqa: E402

GAMES = "C:/Users/momom2/wesnoth_runs/simple_loop/round_1040/games_self"
LONGEST = 220                               # decisions of a stored game that a stream plays
clock = time.perf_counter


def asks_of(path: Path, encoder, near: int) -> list:
    """A stored game's decisions as a player's server is asked them: (side, turn's number, place in it, the turns
    that end, the step, the legal actions)."""
    pos = positions_of(read_record(path), dict(encoder.unit_type_to_id), dict(encoder.faction_to_id), game=path.stem,
                       unit_row_version=encoder.unit_row_version, verify=False)
    order = sorted(((p.index, s, p) for s, ps in pos.sides.items() for p in ps), key=lambda x: x[0])[:LONGEST]
    asks, state, last = [], {}, None
    for _, s, p in order:
        turn, number, builder = state.get(s, (None, 0, None))
        over = ()
        if turn != p.turn:
            over = (last,) if last is not None and last[0] != s else ()
            number, builder = number + 1, TurnBuilder(near)
            state[s] = (p.turn, number, builder)
        step = builder.add(p.raw)
        asks.append((s, number, len(builder) - 1, over, step, p.masks))
        last = (s, number)
    return asks


class Phases:
    """The time in each phase of a batch; with `apart` a wait for the card ends each."""

    def __init__(self, encoder, cuda: bool):
        self.seconds, self.apart, self.cuda = defaultdict(float), False, cuda
        encoder.encode_from_raw_embedded = self.timed("embed", encoder.encode_from_raw_embedded)
        st.TurnCache.decide = self.timed("decide", st.TurnCache.decide)
        start = self.timed("priors", sp.start_priors)
        sp.start_priors = lambda *args, **kw: _Finish(start(*args, **kw), self)

    def timed(self, name: str, f):
        def g(*args, **kw):
            t = clock()
            out = f(*args, **kw)
            if self.apart and self.cuda:
                torch.cuda.synchronize()
            self.seconds[name] += clock() - t
            return out
        return g


class _Finish:
    def __init__(self, pending, phases: Phases):
        self.done, self.finish = pending.done, phases.timed("finish (waits)", pending.finish)


class Streams:
    """`n` games in play: the next batch of any of them, a game over starting again as another."""

    def __init__(self, games: list, n: int, store):
        self.games, self.store, self.at, self.key, self.next = games, store, [0] * n, list(range(n)), n

    def batch(self, of: range):
        asks, packs, cids = [], [], []
        for i in of:
            game = self.games[i % len(self.games)]
            if self.at[i] >= len(game):
                self.store.release_connection(self.key[i])
                self.at[i], self.key[i], self.next = 0, self.next, self.next + 1
            s, number, where, over, step, masks = game[self.at[i]]
            k = self.key[i]
            asks.append(st.TurnAsk(step=step, key=2 * k + s, number=number, at=where,
                                   over=tuple((2 * k + x, n) for x, n in over)))
            packs.append(masks)
            cids.append(k)
            self.at[i] += 1
        return cids, asks, packs


def read(mode: str, size: int, server, store, games: list, phases: Phases, warm: int, batches: int,
         answers: dict) -> dict:
    """One reading of `batches` batches of `size` decisions after `warm` untimed ones."""
    cuda = phases.cuda
    streams = Streams(games, 2 * size if mode == "ahead" else size, store)
    phases.apart, flying = mode == "apart", None

    def keep(b: int, served) -> None:
        batch, _ = served
        if b % 10 == 0:
            answers[f"{size}_{mode}_{b}"] = np.concatenate([np.asarray(batch.extras["value"], dtype=np.float64).ravel(),
                                                            *(c.prior for c in batch.compact)])
    for b in range(warm + batches):
        if b == warm:
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            phases.seconds.clear()
            begun = clock()
        asked = streams.batch(range(size * (b % 2), size * (b % 2) + size) if mode == "ahead" else range(size))
        if mode != "ahead":
            keep(b, st.serve_turns(server, store, *asked))
            continue
        launched = st.launch_turns(server, store, *asked, event=True)
        launched.priors.done and launched.priors.done.query()               # the queue goes to the card
        if flying is not None:
            flying.wait()
            keep(b - 1, flying.finish())
        flying = launched
    if flying is not None:
        flying.finish()
    if cuda:
        torch.cuda.synchronize()
    wall = clock() - begun
    held = dict(peak=torch.cuda.max_memory_allocated(), kept=torch.cuda.max_memory_reserved()) if cuda else {}
    return {"ms_a_batch": round(1e3 * wall / batches, 2), "decisions_a_second": round(size * batches / wall),
            "phases_ms_a_batch": {k: round(1e3 * v / batches, 2) for k, v in phases.seconds.items()},
            "memory_mb": {k: round(v / 2 ** 20) for k, v in held.items()}, "store": store.summary()}


def server_of(net: Path, device: torch.device, games_from: Path, n_games: int):
    """(The server of `net` as a match runs it, `n_games` stored games as its players ask them.)"""
    cuda = device.type == "cuda"
    policy = _load_policy(net, device, label="bench", infer_bf16=cuda, infer_compile=False)
    model, encoder = policy._inference_model, policy._inference_encoder
    policy.release_trained_instance()
    if cuda:
        model.infer_autocast_dtype, model.infer_packed_trunk = torch.float16, True
        model.release_trunk_weights(device)
        print("copies in the kernels' queue:", let_copies_run(), flush=True)
    model.infer_priors_only = False
    server = InferenceServer(model, encoder, device=device, output_device=torch.device("cpu"), autocast_bf16=cuda,
                             packed_embed=cuda, graphed=None)
    files = sorted(games_from.glob("*.game.jsonl.gz"))[:n_games]
    return server, [asks_of(f, encoder, int(model.turn_form)) for f in files]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("net", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--sizes", type=int, nargs="+", default=[4, 16, 32, 64])
    ap.add_argument("--batches", type=int, default=120)
    ap.add_argument("--warm", type=int, default=30)
    ap.add_argument("--games-from", type=Path, default=Path(GAMES))
    ap.add_argument("--same-as", type=Path, default=None, help="an earlier reading's .npz: how many batches' bits agree")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.set_num_threads(4)
    device = torch.device(a.device)
    cuda = device.type == "cuda"
    server, games = server_of(a.net, device, a.games_from, max(a.sizes))
    phases, answers, result = Phases(server._encoder, cuda), {}, {}
    for size in a.sizes:
        for mode in ("plain", "apart", "ahead"):
            row = read(mode, size, server, st.TurnStore(server._model, device, games=size), games, phases, a.warm,
                       a.batches, answers)
            if cuda:
                torch.cuda.empty_cache()
            result.setdefault(str(size), {})[mode] = row
            print(size, mode, row, flush=True)
            a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    np.savez(a.out.with_suffix(".npz"), **answers)
    if a.same_as is not None:
        old = np.load(a.same_as)
        shared = [k for k in answers if k in old and old[k].shape == answers[k].shape]
        print(f"{sum(np.array_equal(old[k], answers[k]) for k in shared)} of {len(shared)} batches the same bits, the "
              f"largest difference {max((float(np.abs(old[k] - answers[k]).max()) for k in shared), default=0):.3g}")


if __name__ == "__main__":
    main()
