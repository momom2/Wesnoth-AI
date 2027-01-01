"""Which optimizer copies a teacher in the fewest decisions (README.md): the small network, half of its layers made new, is
taught its own whole laws in the turn form. Every arm sees the same games in the same order.

    <ROCm python> teach_optimizer.py run OUT [--steps 400 --group 4 --held-out 16 --arms ...]
    python teach_optimizer.py show OUT
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
sys.path[:0] = [str(TREE), str(TREE / "tools"), str(HERE.parent / "turn_sequence_20261228")]
import run_test  # noqa: E402
import turn_teach  # noqa: E402
from tools.pg_game_pass import game_records  # noqa: E402

from wesnoth_ai import soap_after_adam  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run  # noqa: E402

LAWS = Path("C:/Users/momom2/wesnoth_runs/turn_test_20261228/laws")
NEW_LAYERS = (4, 5, 6, 7)
ARMS = {"adam-1e-4": ("adam", 1e-4), "muon-1e-4": ("muon", 1e-4), "adam-3e-4": ("adam", 3e-4), "muon-3e-4": ("muon", 3e-4),
        "soap-1e-4": ("soap", 1e-4), "soap-3e-4": ("soap", 3e-4)}
SOAP = {"FIRST": 8, "WARM": 16, "EVERY": 8}         # its first axes sooner, and new ones oftener, than in the judge's long teaching


def orthogonal(x: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """The matrix with the singular vectors of x and singular values near 1 (Newton and Schulz, Muon's coefficients)."""
    wide = x.shape[0] < x.shape[1]
    y = x.T if wide else x
    y = y / (torch.linalg.vector_norm(y) + 1e-12)
    for _ in range(steps):
        gram = y.T @ y
        z = y @ gram
        y = 3.4445 * y - 4.7750 * z + 2.0315 * (z @ gram)
    return y.T if wide else y


class Muon(torch.optim.Optimizer):
    """Muon for the trunk's matrices, Adam for all the rest. A matrix's step has 0.2 of the rate as its root mean square, the size
    that Adam's steps have on such networks (arXiv 2502.16982), so that one rate serves both."""

    def __init__(self, named, lr: float, betas, eps: float, momentum: float = 0.95):
        def of_the_trunk(name, p):
            return ".layers." in name and p.ndim == 2
        named = list(named)
        groups = [{"params": [p for n, p in named if of_the_trunk(n, p)], "muon": True},
                  {"params": [p for n, p in named if not of_the_trunk(n, p)], "muon": False}]
        super().__init__(groups, {"lr": lr, "betas": betas, "eps": eps, "momentum": momentum})
        self.steps = 0

    @torch.no_grad()
    def step(self, closure=None):
        self.steps += 1
        for g in self.param_groups:
            params = [p for p in g["params"] if p.grad is not None]
            for p in params:
                if not self.state[p]:
                    self.state[p].update({"momentum": torch.zeros_like(p)} if g["muon"] else
                                         {"exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)})
            grads = [p.grad for p in params]
            if g["muon"]:
                for p, grad in zip(params, grads):
                    m = self.state[p]["momentum"].mul_(g["momentum"]).add_(grad)
                    ahead = grad.add(m, alpha=g["momentum"])
                    parts = max(1, p.shape[0] // p.shape[1]) if p.shape[0] == 3 * p.shape[1] else 1       # queries, keys and values apart
                    for q, x in zip(p.data.chunk(parts), ahead.chunk(parts)):
                        q.add_(orthogonal(x), alpha=-0.2 * g["lr"] * max(x.shape) ** 0.5)
                continue
            b1, b2 = g["betas"]
            first, second = [self.state[p]["exp_avg"] for p in params], [self.state[p]["exp_avg_sq"] for p in params]
            torch._foreach_lerp_(first, grads, 1 - b1)
            torch._foreach_mul_(second, b2)
            torch._foreach_addcmul_(second, grads, grads, 1 - b2)
            root = torch._foreach_div(second, 1 - b2 ** self.steps)
            torch._foreach_sqrt_(root)
            torch._foreach_add_(root, g["eps"])
            torch._foreach_addcdiv_([p.data for p in params], first, root, -g["lr"] / (1 - b1 ** self.steps))


class Soap(soap_after_adam.SoapAfterAdam):
    """The judge's optimizer, whose two rates follow the teaching's one."""

    def step(self, closure=None) -> None:
        self.turned_lr = self.param_groups[0]["lr"]
        super().step(closure)


def start_of(out: Path) -> Path:
    """The teacher with its upper half made new."""
    path = out / "start.pt"
    if not path.exists():
        ck = torch.load(run_test.TEACHER, map_location="cpu", weights_only=True)
        torch.manual_seed(20261229)
        width = ck["model_state"]["encoder.layers.0.linear1.weight"].shape
        for k in NEW_LAYERS:
            for name, x in torch.nn.TransformerEncoderLayer(width[1], width[1] // 32, width[0]).state_dict().items():
                key = f"encoder.layers.{k}.{name}"
                assert ck["model_state"][key].shape == x.shape
                ck["model_state"][key] = x.to(ck["model_state"][key].dtype)
        torch.save(ck, path)
    return path


def run(args) -> None:
    device = torch.device(args.device)
    if os.environ.get("PAL_DISABLE_SDMA") == "1" and device.type == "cuda":
        let_copies_run()
    args.out.mkdir(parents=True, exist_ok=True)
    start, records = start_of(args.out), game_records(run_test.GAMES)
    for name in args.arms:
        out = args.out / name
        if (out / "done").exists():
            continue
        out.mkdir(exist_ok=True)
        for old in ("state.pt", "log.jsonl", "probe.jsonl"):
            (out / old).unlink(missing_ok=True)
        kind, lr = ARMS[name]
        config = turn_teach.TeachConfig(steps=args.steps, lr=lr, warmup=min(50, args.steps // 4), group=args.group, near=5, fp16=device.type == "cuda")
        teaching = turn_teach.Teaching(out, start, records, LAWS, args.held_out, args.workers, device, config)
        if kind == "muon":
            named = [*teaching.model.named_parameters(), *teaching.encoder.named_parameters()]
            teaching.opt = Muon([(n, p) for n, p in named if p.requires_grad], lr, (turn_teach.BETA1, turn_teach.BETA2), turn_teach.EPS)
            print(name, *(f"{sum(p.numel() for p in g['params']):,} numbers {'by Muon' if g['muon'] else 'by Adam'};" for g in teaching.opt.param_groups))
        if kind == "soap":
            for what, n in SOAP.items():
                setattr(soap_after_adam, what, n)
            teaching.opt = Soap(teaching.params, lr, lr, teaching.model.d_model, (turn_teach.BETA1, turn_teach.BETA2), turn_teach.EPS)
        t0 = time.time()
        teaching.run(probe_every=args.probe_every, save_minutes=1e9, minutes=0.0)
        (out / "done").write_text(f"{time.time() - t0:.0f} s\n", encoding="utf-8")
        show(args)


def show(args) -> None:
    rows = {}
    for p in sorted(args.out.glob("*/probe.jsonl")):
        for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()):
            rows.setdefault((p.parent.name, r["of"]), {})[r["step"]] = r["kl"]
    steps = sorted({s for r in rows.values() for s in r})
    print("held-out distance, nats a decision, after steps", *steps)
    for (arm, of), r in sorted(rows.items(), key=lambda x: (x[0][1], x[0][0])):
        print(f"  {arm:10s} {of:8s}", *(f"{r[s]:.4f}" if s in r else "   -  " for s in steps), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("run", "show"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--held-out", type=int, default=16)
    ap.add_argument("--probe-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(a) if a.what == "run" else show(a)
