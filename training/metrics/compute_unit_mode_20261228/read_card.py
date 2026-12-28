"""Two readings of the card at a stop of the run (README.md beside this file):

1. The attention's kernels with the distance term, compiled with `-mcumode` and without it: the same bits, and the time
   of the forward and of the forward with its backward over a real group of the teaching (dq_bins_20261218/step3880).
   Each build runs in a process of its own, in the mode the run's legs have, in the order old, new, new, old.
2. The larger network's play with the fused loop at its width and without it: the time of a full batch of 8 stored
   positions, and how far the outputs lie apart.

    <rocm python> read_card.py OUT              everything; OUT/result.json
    <rocm python> read_card.py OUT --worker attention|serving --options '-O3 -mcumode' --row FILE
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from scripts.local_machine import COPIES_IN_QUEUE, display_resets_since, tool_env  # noqa: E402

GROUP = REPO / "training" / "metrics" / "dq_bins_20261218" / "step3880" / "group.npz"
RUNS = Path("C:/Users/momom2/wesnoth_runs")
NETWORK = RUNS / "large_network" / "teaching" / "ema" / "step_010000" / "pi_ema_0.998.pt"
GAMES = RUNS / "loop_trial_20261225" / "loop" / "round_0001" / "games_self"
OLD, NEW = "-O3", "-O3 -mcumode"
HEADS, D = 16, 64                 # the larger network's
REPEATS = 5
REFERENCE = 4                     # batches computed in float32 too
SETTLE_S = 5.0                    # Windows logs a display reset once the card has not answered for 2 s


def attention() -> Dict:
    import numpy as np
    import torch

    from wesnoth_ai.attention_distance import DISTANCE_ENTRIES, DistanceTerm
    from wesnoth_ai.hip_distance import (
        hip_distance_applies, hip_distance_attention, hip_distance_attention_trainable, hip_distance_backward_applies,
    )
    from wesnoth_ai.host_copy import to_device, to_host
    device = torch.device("cuda")
    if not (hip_distance_applies(device, torch.float16, D) and hip_distance_backward_applies(device, torch.float16, D)):
        raise SystemExit("the kernels do not serve this device: see the log")
    z = np.load(GROUP)
    steps, at, seg = [], 0, 0
    for n in z["segments"]:
        lengths = z["lengths"][seg:seg + n]
        total = int(lengths.sum())
        steps.append((z["places"][at:at + total], lengths))
        at, seg = at + total, seg + n
    gen = torch.Generator(device=device).manual_seed(1)
    most = max(int(n.sum()) for _, n in steps)
    q, k, v, g = (torch.randn((most, HEADS, D), generator=gen, device=device, dtype=torch.float16) for _ in range(4))
    table = (torch.randn((HEADS, DISTANCE_ENTRIES), generator=gen, device=device) * 0.3).requires_grad_()
    work = []
    for places, lengths in steps:
        cu = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
        work.append((to_device(torch.from_numpy(cu), device), int(lengths.max()), int(cu[-1]),
                     to_device(torch.from_numpy(np.ascontiguousarray(places)), device)))
    torch.cuda.synchronize()

    def forward(x) -> torch.Tensor:
        cu, longest, n, places = x
        return hip_distance_attention(q[:n], k[:n], v[:n], cu, longest, DistanceTerm(table.detach(), places))

    def both(x) -> List[torch.Tensor]:
        cu, longest, n, places = x
        leaves = [t[:n].detach().requires_grad_() for t in (q, k, v)]
        out = hip_distance_attention_trainable(*leaves, cu, longest, DistanceTerm(table, places))
        return [out.detach(), *torch.autograd.grad(out, [*leaves, table], g[:n])]

    digest = hashlib.sha256()
    for x in work:                                     # untimed, and the bits
        for t in (forward(x), *both(x)):
            digest.update(to_host(t).contiguous().numpy().tobytes())
    seconds: Dict[str, List[float]] = {"forward": [], "both": []}
    for _ in range(REPEATS):
        for name, run in (("forward", forward), ("both", both)):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for x in work:
                run(x)
            torch.cuda.synchronize()
            seconds[name].append(round(1e3 * (time.perf_counter() - t0), 2))
    return {"time_steps": len(work), "rows": sum(x[2] for x in work), "sha256": digest.hexdigest(), "ms": seconds}


def serving() -> Dict:
    import torch

    from tools.pg_pass import network_of
    from tools.pg_positions import positions_of, read_record
    from wesnoth_ai import hip_elementwise
    from wesnoth_ai.memory import MemoryBatch
    device = torch.device("cuda")
    ck = torch.load(NETWORK, map_location="cpu", weights_only=True)
    encoder, model = network_of(ck, device)
    model.eval()
    streams = []
    for f in sorted(GAMES.glob("*.game.jsonl.gz"))[:8]:
        side = positions_of(read_record(f), ck["unit_type_to_id"], ck["faction_to_id"], game=f.name, verify=False,
                            unit_row_version=int(ck["unit_row_version"])).sides[1]
        streams.append([p.raw for p in side])
    batches = [[s[min(t, len(s) - 1)] for s in streams] for t in range(0, 200, 10)]
    slots = 64
    first = model.initial_memory(slots).detach().to(device)[None].expand(len(streams), -1, -1)
    widths = {"apart": tuple(n for n in hip_elementwise._LN_NI if n != 8), "fused": hip_elementwise._LN_NI}
    outs: Dict[str, List] = {"apart": [], "fused": []}
    ms: Dict[str, List[float]] = {"apart": [], "fused": []}

    def run(raws, fp16=True):
        staged = encoder.stage_raws(raws, device=device)
        with model.autocast_with_copy("cuda", torch.float16 if fp16 else None, fp16):
            return model.forward_embedded(encoder.embed_staged(staged), packed=True,
                                          memory=MemoryBatch(padded=first, counts=[slots] * len(raws)))

    def kept(out):
        return out.actor_logits.float().cpu(), out.value.float().cpu()

    with torch.no_grad():
        exact = [kept(run(raws, fp16=False)) for raws in batches[:REFERENCE]]
        for turn, way in enumerate(("apart", "fused", "fused", "apart", "apart", "fused")):
            hip_elementwise._LN_NI = widths[way]
            for i, raws in enumerate(batches):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = run(raws)
                torch.cuda.synchronize()
                if turn > 1:
                    ms[way].append(1e3 * (time.perf_counter() - t0))
                if turn < 2:
                    outs[way].append(kept(out))
    hip_elementwise._LN_NI = widths["fused"]

    def gaps(way: str) -> Dict[str, float]:
        """The largest distance of its outputs from float32's."""
        pairs = list(zip(outs[way], exact))
        return {"logit": max(float((x - y)[torch.isfinite(x) & torch.isfinite(y)].abs().max()) for (x, _), (y, _) in pairs),
                "value": max(float((x - y).abs().max()) for (_, x), (_, y) in pairs)}

    return {"batches": len(batches), "tokens": sum(int(r.num_tokens) if hasattr(r, "num_tokens") else 0
                                                   for b in batches for r in b),
            "ms_a_batch": {w: round(sum(x) / len(x), 2) for w, x in ms.items()},
            "from_float32": {w: gaps(w) for w in outs}}


def worker(what: str, options: str, row: Path) -> int:
    from wesnoth_ai import hip_kernels
    hip_kernels.COMPILE_OPTIONS = tuple(options.split())
    result = {"what": what, "options": options, **(attention() if what == "attention" else serving())}
    row.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result))
    return 0


def everything(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []
    plan = [("attention", OLD, [COPIES_IN_QUEUE]), ("attention", NEW, [COPIES_IN_QUEUE]),
            ("attention", NEW, [COPIES_IN_QUEUE]), ("attention", OLD, [COPIES_IN_QUEUE]), ("serving", NEW, None)]
    for i, (what, options, flags) in enumerate(plan):
        t0, row = time.time(), out / f"{i}_{what}.json"
        env = tool_env(["read_card.py", *(flags or [])], serialize=flags is not None)
        with open(out / "read_card.log", "a", encoding="utf-8") as f:
            rc = subprocess.run([sys.executable, str(HERE / "read_card.py"), str(out), "--worker", what, "--row", str(row),
                                 f"--options={options}"], cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT,
                                timeout=600).returncode
        time.sleep(SETTLE_S)
        resets = display_resets_since(t0)
        if rc != 0 or resets:
            print(f"{what} with {options}: rc={rc}, {resets} display reset(s): stopped")
            return 1
        rows.append(json.loads(row.read_text(encoding="utf-8")))
    old = [r for r in rows if r["what"] == "attention" and r["options"] == OLD]
    new = [r for r in rows if r["what"] == "attention" and r["options"] == NEW]
    best = {name: {part: min(x for r in rs for x in r["ms"][part]) for part in ("forward", "both")}
            for name, rs in (("old", old), ("new", new))}
    result = {"same_bits": len({r["sha256"] for r in old + new}) == 1, "best_ms": best,
              "share": {p: round(best["new"][p] / best["old"][p], 4) for p in ("forward", "both")},
              "serving": rows[-1], "rows": rows}
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--worker", choices=("attention", "serving"))
    ap.add_argument("--options", default=NEW)
    ap.add_argument("--row", type=Path)
    a = ap.parse_args(argv)
    return worker(a.worker, a.options, a.row) if a.worker else everything(a.out)


if __name__ == "__main__":
    raise SystemExit(main())
