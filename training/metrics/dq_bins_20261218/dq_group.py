"""dq_group.py: dq_bins.py build's group and its banks (README, "The banks
on a real group").

One step's group of the teaching (--step: its chunk and group in
log.jsonl; default the last step), rebuilt from the stored games as
tools/pg_teach.py builds it, and the places and offsets of every time
step's tokens as the packed trunk lays them out
(WesnothModel._forward_embedded_packed): <out>/group.npz. From the places
alone, the banks of the bins' read-modify-writes under each layout:
<out>/banks.json.
"""
from __future__ import annotations

import argparse
import json
import random
from typing import Dict, Sequence, Tuple

import numpy as np

# The bins' row length (floats) of each layout: thread t's bin e is word
# ROW * t + e. "new" is the checked-out kernel's.
ROWS = {"old": 64, "new": 65, "pad3": 67}
NT = 32                         # threads a block, one wave32 (the kernels' _NT)
BANKS = 32                      # the LDS's banks of 4 bytes on RDNA2


def teaching_group(a: argparse.Namespace):
    """(the step's line of log.jsonl, the teaching's config, its group's
    game-sides' positions in play order, the encoder)."""
    import torch

    from tools.pg_game_pass import GamePassConfig
    from tools.pg_pass import load_network
    from tools.pg_teach import TeachPass, _rows, games_digest, round_games

    c = json.loads((a.run / "config.json").read_text(encoding="utf-8"))
    rows = _rows(a.run / "log.jsonl")
    step = int(rows[-1]["step"]) if a.step is None else a.step
    row = next((r for r in rows if int(r["step"]) == step), None)
    if row is None:
        raise SystemExit(f"step {step} is not in {a.run / 'log.jsonl'}")
    records, players = round_games(a.games_run, *a.rounds)
    if len(records) != c["games"] or games_digest(players) != c["games_digest"]:
        raise SystemExit("these rounds' games are not the teaching's (config.json's count and digest)")
    order = sorted(records)
    random.Random(c["seed"]).shuffle(order)
    order = order[c["probe_games"]:]
    chunk = int(row["chunk"])
    games = order[chunk * c["chunk_games"]:(chunk + 1) * c["chunk_games"]]
    cpu = torch.device("cpu")
    encoder, model = load_network(a.network, cpu)
    if not model.attention_distance:
        raise SystemExit(f"{a.network}: a network without the distance term")
    config = GamePassConfig(streams=c["streams"], group_decisions=c["group_decisions"], slots=c["slots"],
                            workers=0, packed=True)
    p = TeachPass((encoder, model), {g: records[g] for g in games}, {g: players[g] for g in games}, cpu, config,
                  f"{c['seed']}:{chunk}")
    try:
        sides = [p.loader.side(g.file, g.side) for g in p.groups[int(row["group"])]]
    finally:
        p.loader.close()
    lengths = [len(s) for s in sides]
    if sum(lengths) != int(row["decisions"]) or max(lengths) != int(row["time_steps"]):
        raise SystemExit(f"step {step}'s group rebuilt with {sum(lengths)} decisions over {max(lengths)} time "
                         f"steps; log.jsonl has {row['decisions']} over {row['time_steps']}")
    return row, c, sides, encoder


def time_step_places(encoder, raws: Sequence, slots: int) -> Tuple[np.ndarray, np.ndarray]:
    """(the packed tokens' places, int32 [total]; the segments' lengths) of
    one time step, as WesnothModel._forward_embedded_packed builds them:
    each row's hexes, units, recruit rows and sightings, then its `slots`
    memory tokens, its global token and the end_turn token, which stand
    nowhere."""
    import torch

    from wesnoth_ai.attention_distance import NO_PLACE_CODE, stream_places
    from wesnoth_ai.model_output import ActorKind, TokenKind
    from wesnoth_ai.packed_trunk import build_packed_layout
    from wesnoth_ai.padded_streams import stream_widths

    staged = encoder.stage_raws(list(raws), device=torch.device("cpu"))
    sizes, sightings = staged.sizes, staged.sighting_counts
    B = len(sizes)
    H_max, U_max, R_max, S_max, _ = stream_widths(sizes, sightings)
    n_rows = sum(u + r + h for u, r, h in sizes) + sum(sightings or ()) + B * slots + B + 1
    codes = stream_places(staged.views, sizes, sightings, n_rows).numpy()
    layout = build_packed_layout(sizes, H_max, U_max, R_max, TokenKind, ActorKind, source="streams",
                                 sightings=sightings, memory=[slots] * B, S_max=S_max, K_max=slots)
    places = np.ascontiguousarray(codes[layout.src], dtype=np.int32)
    cu = layout.cu_seqlens
    for b in range(B):
        if not (places[cu[b + 1] - slots - 2:cu[b + 1]] == NO_PLACE_CODE).all():
            raise RuntimeError(f"a segment's last {slots + 2} tokens are not its memory, global and end_turn")
    return places, np.diff(cu).astype(np.int32)


def wave_entries(codes: np.ndarray) -> np.ndarray:
    """The entries the lanes of a wave bin into at each read-modify-write of
    one segment's dq blocks: [accesses, NT]. A wave's lanes hold NT
    consecutive query rows (head size 64: a block's rows; 32: each half of
    them), and at each key of each tile of _DQ_BK keys every lane bins one
    pair; a row or a key past the segment bins into the nowhere entry, as
    the kernel computes it."""
    import torch

    from wesnoth_ai.attention_distance import NO_PLACE, pair_entries
    from wesnoth_ai.hip_attention_grad import _DQ_BK

    n = len(codes)
    rows, keys = -(-n // NT) * NT, -(-n // _DQ_BK) * _DQ_BK
    full = np.full((rows, keys), NO_PLACE, dtype=np.int64)
    full[:n, :n] = pair_entries(torch.from_numpy(codes)).numpy()
    return full.reshape(rows // NT, NT, keys).transpose(0, 2, 1).reshape(-1, NT)


def most_on_one_bank(entries: np.ndarray, row: int) -> np.ndarray:
    """[accesses]: the most lanes of an access in one bank, with rows of
    `row` floats: the access's cycles in the LDS (no two lanes share a
    word)."""
    n = entries.shape[0]
    banks = (np.arange(NT)[None, :] * row + entries) % BANKS
    counts = np.bincount((np.arange(n)[:, None] * BANKS + banks).ravel(), minlength=n * BANKS)
    return counts.reshape(n, BANKS).max(axis=1)


def bank_readings(places: np.ndarray, lengths: np.ndarray) -> Dict:
    """Over every segment's accesses, per layout: the mean of
    `most_on_one_bank` and the shares of accesses at 1 lane and at NT lanes
    in one bank; and the share of lanes in the nowhere entry."""
    from wesnoth_ai.attention_distance import NO_PLACE

    sums = {name: np.zeros(3) for name in ROWS}
    accesses = nowhere = 0
    starts = np.concatenate([[0], np.cumsum(lengths)])
    for lo, hi in zip(starts[:-1], starts[1:]):
        e = wave_entries(places[lo:hi])
        accesses += e.shape[0]
        nowhere += int((e == NO_PLACE).sum())
        for name, row in ROWS.items():
            m = most_on_one_bank(e, row)
            sums[name] += (m.sum(), (m == 1).sum(), (m == NT).sum())
    out = {f"{name} (rows of {ROWS[name]})": {"mean_lanes_in_one_bank": s[0] / accesses,
                                              "share_conflict_free": s[1] / accesses,
                                              f"share_all_{NT}_in_one_bank": s[2] / accesses}
           for name, s in sums.items()}
    return {"accesses": accesses, "share_of_lanes_in_the_nowhere_entry": nowhere / (accesses * NT), **out}


def write_group(a: argparse.Namespace) -> None:
    """<a.out>/group.npz and <a.out>/banks.json (module docstring)."""
    row, c, sides, encoder = teaching_group(a)
    places, lengths, segments = [], [], []
    for t in range(max(len(s) for s in sides)):
        p, n = time_step_places(encoder, [s[t].raw for s in sides if t < len(s)], int(c["slots"]))
        places.append(p)
        lengths.append(n)
        segments.append(len(n))
    places, lengths = np.concatenate(places), np.concatenate(lengths)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "group.npz", places=places, lengths=lengths,
                        segments=np.array(segments, dtype=np.int32))
    readings = {"step": int(row["step"]), "chunk": int(row["chunk"]), "group": int(row["group"]),
                "decisions": int(row["decisions"]), "time_steps": len(segments), "segments": int(len(lengths)),
                "tokens": int(lengths.sum()), "longest_segment": int(lengths.max()),
                "banks": bank_readings(places, lengths)}
    (a.out / "banks.json").write_text(json.dumps(readings, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(readings, indent=1))
