"""fault_stages.py: the teaching's probe walk (no gradient, fp16, the fused
loop, the Python staging and the memory router: the path of October's
fault, training/metrics/pg_fp16_20261030/README.md) on a few groups, with a
wait for the card forced after each operation, except the families of
operations a stage releases. The stage at which a fault first shows names
the family.

Stages, each releasing one more family:
  0  nothing released: a wait after every operation and every own kernel
  1  + the own kernels (hip_kernels.launch)
  2  + matrix products
  3  + the rest (element-wise, norms, reductions, casts, creations)
  4  + gathers (index_select, gather, embedding)
  5  + copies between the host and the card
  6  + selections (nonzero, mask indexing): no wait at all, the mode on
  7  the mode off: the walk as it stands

`--laws` adds October's walk's operations after each time step
(pg_loss.factor_laws and compact_laws: mask indexing and a copy to the
host, which waits for the card once a step, as that walk did).

The runtime's own settings are the caller's (AMD_SERIALIZE_KERNEL unset
for the stages; set to 3 for a reference run with `--stage 7`).

    set HIP_VISIBLE_DEVICES=1
    <rocm python> fault_stages.py --stage 0 --label s0 --out s0.json
"""
import argparse
import collections
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

SETTINGS = ("AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY", "ROC_ACTIVE_WAIT_TIMEOUT", "HIP_LAUNCH_BLOCKING")
FAMILIES = ("own", "blas", "rest", "gather", "copy", "scan")
BLAS = {"mm", "addmm", "matmul", "bmm", "baddbmm", "linear", "addmv", "mv", "addbmm", "dot", "einsum"}
GATHER = {"index_select", "gather", "embedding", "scatter", "scatter_", "scatter_add", "scatter_add_", "index_add",
          "index_add_", "index_copy", "index_copy_", "take_along_dim", "take", "index_fill", "index_fill_"}
SCAN = {"nonzero", "nonzero_static", "index", "index_put", "index_put_", "_index_put_impl_", "masked_select",
        "masked_scatter", "masked_scatter_", "unique", "_unique2", "unique_dim", "unique_consecutive", "sort",
        "argsort", "topk", "cumsum", "cumsum_", "count_nonzero", "searchsorted", "bucketize"}
COPIES = {"_to_copy", "copy_", "to", "lift_fresh", "lift_fresh_copy", "_pin_memory", "pin_memory"}


class StopWalk(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[3],
                    help="the checkout whose code is walked")
    ap.add_argument("--checkpoint", type=Path,
                    default=Path(r"C:\Users\momom2\wesnoth_runs\large_network\teaching\pi.pt"))
    ap.add_argument("--run", type=Path, default=Path(r"C:\Users\momom2\wesnoth_runs\simple_loop"))
    ap.add_argument("--rounds", type=int, nargs=2, default=(609, 1027))
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--games", type=int, default=8, help="the probe's games: the first of the sample's order")
    ap.add_argument("--groups", type=int, default=1, help="groups walked")
    ap.add_argument("--max-steps", type=int, default=0, help="time steps walked at most (0: the groups whole)")
    ap.add_argument("--stage", type=int, required=True, choices=range(8))
    ap.add_argument("--laws", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budget-mb", type=float, default=4300.0)
    a = ap.parse_args()

    sys.path.insert(0, str(a.code))
    sys.path.insert(0, str(a.code / "tools"))
    cuda = a.device == "cuda"
    if cuda:
        from scripts.local_machine import display_resets_since, require_visible_gpu  # noqa: E402

        require_visible_gpu()
    import torch  # noqa: E402
    from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

    import tools.pg_game_pass as gp  # noqa: E402
    from tools.pg_game_pass import GamePassConfig  # noqa: E402
    from tools.pg_pass import network_of  # noqa: E402
    from tools.pg_teach import TeachPass, round_games, step_readings  # noqa: E402
    from wesnoth_ai.pg_loss import _log_softmax_masked, _unpack_bits, compact_laws, factor_laws  # noqa: E402

    began = time.time()
    settings = {k: os.environ.get(k) for k in SETTINGS}
    free = set(FAMILIES[:a.stage]) if a.stage < 7 else set(FAMILIES)
    print(a.label, "stage", a.stage, "released", sorted(free), "laws", a.laws, settings, torch.__version__, flush=True)
    device = torch.device(a.device)

    def wait():
        if cuda:
            torch.cuda.synchronize(device)

    if cuda:
        g = torch.Generator().manual_seed(7)
        x, y = torch.randn(256, 256, generator=g), torch.randn(256, 256, generator=g)
        off = float(((x.to(device) @ y.to(device)).cpu() - x @ y).abs().max())
        print(f"health: a 256-square product on the card differs from the processor's by {off:.2e}", flush=True)
        if not off < 1e-2:
            sys.exit(5)

    records, players = round_games(a.run, *a.rounds)
    order = sorted(records)
    random.Random(a.seed).shuffle(order)
    games = order[:a.games]
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    encoder, model = network_of(ck.get("checkpoint", ck), device)
    del ck
    config = GamePassConfig(streams=4, group_decisions=2600, slots=64, workers=0, fp16=True, packed=True)
    p = TeachPass((encoder, model), {g: records[g] for g in games}, {g: players[g] for g in games}, device, config,
                  "probe")
    p.recompute = False
    sizes = [sum(p.lengths[g] for g in group) for group in p.groups]
    print(f"{len(p.groups)} groups of {sizes} decisions; walking {a.groups}", flush=True)

    counts = collections.Counter()
    waits = collections.Counter()

    def on_card(v):
        if isinstance(v, torch.Tensor):
            return v.is_cuda
        if isinstance(v, (list, tuple)):
            return any(on_card(w) for w in v)
        return False

    def on_host(v):
        if isinstance(v, torch.Tensor):
            return not v.is_cuda
        if isinstance(v, (list, tuple)):
            return any(on_host(w) for w in v)
        return False

    def family(name, args, kwargs, out):
        if name in COPIES:
            there = on_card(out) or on_card(args)
            here = on_host(out) or on_host(args) or (name == "lift_fresh")
            return "copy" if there and here else "rest"
        if name in SCAN:
            return "scan"
        if name in GATHER:
            return "gather"
        if name in BLAS:
            return "blas"
        return "rest"

    class Waits(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            if not (on_card(out) or on_card(args) or on_card(list(kwargs.values()))):
                return out
            name = func.overloadpacket.__name__
            fam = family(name, args, kwargs, out)
            counts[f"{fam}:{name}"] += 1
            if fam not in free:
                waits[fam] += 1
                wait()
            return out

    if a.stage < 7 and cuda:
        import wesnoth_ai.hip_attention_grad as hag  # noqa: E402
        import wesnoth_ai.hip_distance as hd  # noqa: E402
        import wesnoth_ai.hip_elementwise as he  # noqa: E402
        import wesnoth_ai.hip_kernels as hk  # noqa: E402

        original = hk.launch

        def launch_counted(*args, **kwargs):
            original(*args, **kwargs)
            counts["own:launch"] += 1
            if "own" not in free:
                waits["own"] += 1
                wait()

        patched = 0
        for module in (hk, he, hd, hag):
            if getattr(module, "launch", None) is original:
                module.launch = launch_counted
                patched += 1
        print(f"own kernels' launch wrapped in {patched} modules", flush=True)

    law_sums = []
    if a.laws:
        original_logp = gp.action_log_probs

        def laws_of(padded, views, rows):
            """pg_loss.factor_laws then compact_laws. A network whose weapon
            reads its target has no weapon logits apart: the same operations
            on the other five factors (masks from bits, a masked log softmax,
            mask indexing, a copy to the host)."""
            if padded.weapon_logits is not None:
                return compact_laws(factor_laws(padded, views, rows))
            H = padded.target_logits.shape[2]
            target = padded.target_logits.float()[rows]
            factors = {
                "actor": (padded.actor_logits.float()[rows], views["actor_mask"] != 0),
                "type": (padded.type_logits.float()[rows], views["type_valid"] != 0),
                "attack": (target, _unpack_bits(views["attack_bits"], H)),
                "move": (target, _unpack_bits(views["move_bits"], H)),
                "recruit": (target, _unpack_bits(views["union_bits"], H)),
            }
            return {k: _log_softmax_masked(logits, ok)[ok].detach().float().cpu() for k, (logits, ok) in factors.items()}

        def logp_and_laws(out, batch):
            lp = original_logp(out, batch)
            laws = laws_of(out, batch.views, batch.rows)
            law_sums.append(float(sum(v.double().sum() for v in laws.values())))
            return lp

        gp.action_log_probs = logp_and_laws

    steps_seen = [0]
    if a.max_steps:
        original_step = p._step

        def step_counted(*args, **kwargs):
            if steps_seen[0] >= a.max_steps:
                raise StopWalk()
            steps_seen[0] += 1
            return original_step(*args, **kwargs)

        p._step = step_counted

    if cuda and a.budget_mb:
        def guard():
            while True:
                reserved = torch.cuda.memory_reserved(device) / 2 ** 20
                if reserved > a.budget_mb:
                    print(f"OVER BUDGET: torch reserves {reserved:.0f} MB, the budget is {a.budget_mb:.0f}: leaving",
                          flush=True)
                    os._exit(3)
                time.sleep(0.02)

        threading.Thread(target=guard, daemon=True).start()

    out = {"label": a.label, "stage": a.stage, "released": sorted(free), "laws": a.laws, "settings": settings,
           "torch": torch.__version__, "checkpoint": str(a.checkpoint), "groups": []}
    mode = Waits() if a.stage < 7 else None
    total = {"loss": 0.0, "decisions": 0, "sums": [0.0] * 6, "squares": [0.0, 0.0]}
    t_all = time.perf_counter()
    with torch.no_grad():
        for k, group in enumerate(p.groups[:a.groups]):
            print(f"group {k}: {len(group)} game-sides, {sizes[k]} decisions: walking", flush=True)
            t0 = time.perf_counter()
            try:
                if mode is not None:
                    with mode:
                        loss, r = p._forward_group(group)
                else:
                    loss, r = p._forward_group(group)
            except StopWalk:
                wait()
                print(f"group {k}: stopped after {steps_seen[0]} time steps, {time.perf_counter() - t0:.1f} s",
                      flush=True)
                out["groups"].append({"group": k, "time_steps": steps_seen[0], "cut": True,
                                      "seconds": time.perf_counter() - t0})
                break
            wait()
            seconds = time.perf_counter() - t0
            row = {"group": k, "loss": float(loss), "decisions": int(r["decisions"]), "time_steps": int(r["steps"]),
                   "sums": [float(v) for v in r["sums"]], "seconds": seconds}
            total["loss"] += row["loss"]
            total["decisions"] += row["decisions"]
            total["sums"] = [x + y for x, y in zip(total["sums"], row["sums"])]
            total["squares"] = [x + y for x, y in zip(total["squares"], r["squares"])]
            out["groups"].append(row)
            print(f"group {k}: loss {row['loss']!r}, {row['time_steps']} time steps in {seconds:.1f} s", flush=True)
    wait()
    out["seconds"] = time.perf_counter() - t_all
    if total["decisions"]:
        out["readings"] = step_readings(total)
    out["laws_steps"] = len(law_sums)
    out["laws_sum"] = float(sum(law_sums))
    out["operations"] = dict(sorted(counts.items()))
    out["waits"] = dict(waits)
    if cuda:
        out["torch_peak_reserved_mb"] = torch.cuda.max_memory_reserved(device) / 2 ** 20
        out["display_resets"] = display_resets_since(began)
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"{a.label}: done in {out['seconds']:.1f} s; laws' sum {out['laws_sum']!r}; waits {dict(waits)}; "
          f"display resets {out.get('display_resets')}", flush=True)
    p.loader.close()


if __name__ == "__main__":
    main()
