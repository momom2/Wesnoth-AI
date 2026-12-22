"""Where the taught network's judgement of who is winning is lost: whole stored game-sides are run forward
through a kept copy of the network on the CPU, and at every decision the network's own output rows are kept
beside the game's result and the estimate the player logged. Read by read_probe.py. No training, no card.

    python value_probe.py --net <pi.pt> --out <dir> --sides N --until HH:MM [--bf16] [--bench]
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import argparse
import ctypes
import datetime
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("WESNOTH_ROOT", "C:/Users/momom2/Desktop/perso/projects/wesnoth_ai"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import numpy as np  # noqa: E402  the root's path comes first
import torch  # noqa: E402  the root's path comes first
from tools.pg_game_pass import GamePassConfig  # noqa: E402  the root's path comes first
from tools.pg_pass import network_of, stage_step  # noqa: E402  the root's path comes first
from tools.pg_teach import TeachPass, round_games  # noqa: E402  the root's path comes first
from wesnoth_ai.pg_loss import action_log_probs  # noqa: E402  the root's path comes first
from tools.pg_schedule import PGMemoryRouter  # noqa: E402  the root's path comes first
from wesnoth_ai.sequence_streams import Step  # noqa: E402  the root's path comes first

RUN = Path("C:/Users/momom2/wesnoth_runs/simple_loop")
KEYS = ("global", "unit", "hex", "end_turn", "memory")


class OneSide(TeachPass):
    """One side of each game, so that no two rows of two game-sides share a result."""

    def _sides(self, facts):
        sides, others = super()._sides(facts)
        by = {}
        for g in sorted(sides, key=lambda g: (g.file, g.side)):
            by.setdefault(g.file, []).append(g)
        keep = {v[random.Random(f"side {f}").randrange(len(v))] for f, v in by.items()}
        return {g: s for g, s in sides.items() if g in keep}, others


def forward(p, group, rows, autocast, stop_at=None):
    """The group's decisions in time order: per game-side, the kept rows."""
    router = PGMemoryRouter(p.model, p.device, {})
    got = {i: [] for i in range(len(group))}
    n = 0
    for t in range(max(len(r) for r in rows)):
        if stop_at is not None and t >= stop_at:
            break
        live = [i for i, r in enumerate(rows) if t < len(r)]
        steps = [Step(slot=i, game_side=group[i], offset=t, k=p.config.slots, starts=t == 0) for i in live]
        pos = [rows[i][t] for i in live]
        staged = p.encoder.stage_raws([q.raw for q in pos], device=p.device)
        batch = stage_step(pos, staged, p.model, p.device)
        sink = []
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            streams = p.encoder.embed_staged(staged)
            with p.model.keeping_head_inputs(sink):
                out = p.model.forward_embedded(streams, memory=router.batch(steps), packed=p.config.packed)
        out = out.float32()
        lp = action_log_probs(out, batch)
        s = sink[-1]
        mem = out.memory_padded
        for j, i in enumerate(live):
            U, R, H = s["sizes"][j][:3]
            A = s["actor_ctx"].shape[1]
            row = {
                "global": s["global_ctx"][j, 0],
                "unit": s["actor_ctx"][j, :U].float().mean(0),
                "hex": s["hex_ctx"][j, :H].float().mean(0),
                "end_turn": s["actor_ctx"][j, U + R if U + R < A else A - 1],
                "memory": mem[j].float().mean(0),
            }
            got[i].append(
                (
                    [row[k].float().numpy().astype(np.float16) for k in KEYS],
                    (
                        float(out.value[j]),
                        float(pos[j].v),
                        float(p.z[group[i]]),
                        float(lp[j]),
                        float(pos[j].logp),
                        float(pos[j].raw.material) if getattr(pos[j].raw, "material", None) is not None else np.nan,
                        U,
                        R,
                        H,
                        t,
                        len(rows[i]),
                        int(pos[j].shadow),
                    ),
                )
            )
        router.wrote(steps, out.memory_padded, [q.shadow for q in pos])
        n += len(live)
    return got, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sides", type=int, default=120)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--until", default="")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--groups", type=int, default=0)
    a = ap.parse_args()
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)  # idle priority
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    say = lambda *x: print(datetime.datetime.now().strftime("%H:%M:%S"), *x, flush=True)
    names = a.out.parent / "games.json"
    if names.is_file():
        chosen = json.loads(names.read_text())
    else:
        records, players = round_games(RUN, 609, 1027)
        order = sorted(records)
        random.Random(20261204).shuffle(order)
        chosen = [(g, str(records[g]), players[g]) for g in order[-400:]]  # taught last, if ever
        names.write_text(json.dumps(chosen))
    chosen = chosen[len(chosen) - a.skip - a.sides : len(chosen) - a.skip]
    say(len(chosen), "games")
    ck = torch.load(a.net, map_location="cpu", weights_only=True)
    encoder, model = network_of(ck, torch.device("cpu"))
    del ck
    for q in list(model.parameters()) + list(encoder.parameters()):
        q.requires_grad_(False)
    cfg = GamePassConfig(
        streams=a.streams,
        group_decisions=10**9,
        slots=64,
        workers=0,
        fp16=False,
        packed=True,
        recompute=False,
        verify=False,
    )
    p = OneSide(
        (encoder, model),
        {g: Path(f) for g, f, _ in chosen},
        {g: s for g, _, s in chosen},
        torch.device("cpu"),
        cfg,
        "probe-groups",
    )
    say(len(p.sides), "game-sides,", sum(p.lengths.values()), "decisions,", len(p.groups), "groups")
    with torch.no_grad():
        if a.bench:
            group = p.groups[0]
            t0 = time.perf_counter()
            rows = [p.loader.side(g.file, g.side) for g in group]
            say("positions built in", round(time.perf_counter() - t0, 1), "s for", sum(map(len, rows)), "decisions")
            ref = None
            for bf in (True, False):
                forward(p, group, rows, bf, stop_at=1)
                t0 = time.perf_counter()
                got, n = forward(p, group, rows, bf, stop_at=5)
                s = time.perf_counter() - t0
                x = np.array([m[1] for i in got for m in got[i]])
                say(
                    "bf16" if bf else "fp32",
                    f"{n} decisions {s:.1f} s, {s / n:.2f} s a decision; tokens",
                    x[:, 6:9].sum(1).mean() + 2 + 64,
                )
                if ref is not None:
                    say(
                        "bf16 against fp32: value",
                        np.abs(ref[:, 0] - x[:, 0]).max(),
                        "log probability",
                        np.abs(ref[:, 3] - x[:, 3]).max(),
                    )
                ref = x
            return 0
        done = 0
        for k, group in enumerate(p.groups[: a.groups or None]):
            f = a.out / f"group_{k:03d}.npz"
            if f.is_file():
                continue
            if a.until and datetime.datetime.now() >= datetime.datetime.strptime(a.until, "%Y-%m-%dT%H:%M"):
                say("the time is up")
                break
            t0 = time.perf_counter()
            rows = [p.loader.side(g.file, g.side) for g in group]
            got, n = forward(p, group, rows, a.bf16)
            X = {key: np.stack([m[0][c] for i in got for m in got[i]]) for c, key in enumerate(KEYS)}
            meta = np.array([m[1] for i in got for m in got[i]], np.float64)
            side = np.concatenate([np.full(len(got[i]), i) for i in got])
            tmp = a.out / f"tmp_{k:03d}.npz"
            np.savez(tmp, meta=meta, side=side, names=np.array([f"{g.file}|{g.side}" for g in group]), **X)
            os.replace(tmp, f)
            p.loader.keep_only(())
            done += n
            say(
                f"group {k + 1} of {len(p.groups)}: {n} decisions, {time.perf_counter() - t0:.0f} s; value error",
                f"{((meta[:, 0] - meta[:, 2]) ** 2).mean():.3f}, the player's {((meta[:, 1] - meta[:, 2]) ** 2).mean():.3f};",
                f"KL {(meta[:, 4] - meta[:, 3]).mean():.3f}",
            )
    say("done", done)
    return 0


if __name__ == "__main__":
    sys.exit(main())
