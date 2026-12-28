"""Where the server of a network that reads turns spends a batch, by operation and by the place that asks for it.

    AMD_SERIALIZE_KERNEL=3 <ROCm python> profile_serve.py NET OUT.json [--size 16] [--batches 40]

With each launch waited for, the host's time in an operation is the card's and some 45 microseconds of waiting besides.
The streams are bench_serve.py's.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from bench_serve import GAMES, Streams, clock, server_of, st
from profile_pass import place_of


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("net", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--batches", type=int, default=40)
    ap.add_argument("--games-from", type=Path, default=Path(GAMES))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    device = torch.device(a.device)
    server, games = server_of(a.net, device, a.games_from, a.size)
    store = st.TurnStore(server._model, device, games=a.size)
    streams = Streams(games, a.size, store)

    def batches(n: int) -> float:
        begun = clock()
        for _ in range(n):
            st.serve_turns(server, store, *streams.batch(range(a.size)))
        return 1e3 * (clock() - begun) / n

    batches(30)
    told = {"size": a.size, "ms_a_batch": batches(a.batches)}
    print(told, flush=True)
    calls = torch.profiler.ProfilerActivity.CPU
    with torch.profiler.profile(activities=[calls]) as prof:
        batches(a.batches)
    told["ops"] = [{"op": e.key, "calls": round(e.count / a.batches, 1), "ms": round(e.self_cpu_time_total / 1e3 / a.batches, 3)}
                   for e in sorted(prof.key_averages(), key=lambda e: -e.self_cpu_time_total)[:70]]
    with torch.profiler.profile(activities=[calls], with_stack=True) as prof:
        batches(a.batches)
    places = defaultdict(lambda: [0, 0.0])
    for e in prof.events():
        if ".py(" not in e.name and not e.name.startswith("<"):
            at = places[(e.name, place_of(e))]
            at[0], at[1] = at[0] + 1, at[1] + e.self_cpu_time_total / 1e3
    told["places"] = [{"op": op, "at": at, "calls": round(n / a.batches, 1), "ms": round(ms / a.batches, 3)}
                      for (op, at), (n, ms) in sorted(places.items(), key=lambda x: -x[1][1])[:160]]
    a.out.write_text(json.dumps(told, indent=1) + "\n", encoding="utf-8")
    for row in told["ops"]:
        print(f"{row['ms']:8.3f} ms {row['calls']:7.1f}  {row['op']}")
    print()
    for row in told["places"][:90]:
        print(f"{row['ms']:8.3f} ms {row['calls']:7.1f}  {row['op']:34s} {row['at']}")


if __name__ == "__main__":
    main()
