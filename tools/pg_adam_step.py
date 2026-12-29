"""One Adam step along a pass's gradient (the simple loop,
docs/simple_loop_prereg_20261117.md; the ruling is item 6 of
docs/training_dynamics_theory_20261111.md, "The user's decisions").

    theta_{k+1} = theta_k + lr * m_hat / (sqrt(v_hat) + eps)

torch.optim.Adam's update (Kingma and Ba 2015) with `maximize`, since the
pass's `total` is the ascent direction (tools/pg_game_pass.py): one
learning rate for every parameter, no weight decay, no clipping, no
schedule. The optimizer's state, the two moments of every parameter and
the step count, is carried from step to step in a file of its own, which
names the checkpoint it was left at: a state of another checkpoint is
refused.

Where the pass made the policy's natural step (`step` in grad.pt;
tools/pg_game_pass.py, --natural-kl), the policy's parameters take that in
Adam's place, and the value and belief heads, which learn from losses of
their own, keep Adam at --lr. The state then carries the metric that the
rounds' gradients tell (wesnoth_ai/natural_step.py) from step to step, and
the round's gradient is taken into it here. --begin-metric makes the state
that a first such pass needs: at --checkpoint, no step taken, the metric from
the gradients it names, of earlier rounds of the same network, each with
the pass's .json beside it.

Refused (exit 3, nothing written): a gradient that is not finite, a
gradient of another checkpoint or of other parameters, a state that does
not continue from the checkpoint, a natural step without a state that has
the metric, such a state without a natural step.

Writes the stepped checkpoint (the source's fields with its weights
replaced, and `pg_step` recording the step), the optimizer's state, and
`<out stem>.step.json`: the gradient's norm and the update's, in all and
per parameter group (wesnoth_ai/param_groups.py).

    python tools/pg_adam_step.py --checkpoint pi_k.pt --grad grad.pt --state adam_k.pt \\
        --lr 1e-5 --out pi_k1.pt --state-out adam_k1.pt
    python tools/pg_adam_step.py --checkpoint pi_0.pt --begin-metric grad_*.pt --lr 1e-5 --state-out adam_0.pt
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.pg_pass import load_network  # noqa: E402
from wesnoth_ai.natural_step import Metric  # noqa: E402
from wesnoth_ai.param_groups import GROUP_ORDER, OWN_LOSS, group_of, named_model_parameters  # noqa: E402

log = logging.getLogger("pg_adam_step")

EXIT_REFUSED = 3
# Adam's defaults (Kingma and Ba 2015; torch.optim.Adam).
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


class StepRefused(ValueError):
    """The step's inputs do not belong together, or the gradient is not finite."""


def _atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def squares(tensors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Each tensor's sum of squares in float64 (a 0-dim tensor), equal bit
    for bit to `(t.double() ** 2).sum()`: the same conversion, square and
    sum on a float64 copy of the same shape, made in one buffer the size of
    the largest tensor where that form makes two copies of each tensor."""
    largest = max((t.numel() for t in tensors.values() if t.is_contiguous()), default=0)
    buffer = torch.empty(largest, dtype=torch.float64, device=next(iter(tensors.values())).device) if largest else None
    out = {}
    for n, t in tensors.items():
        if buffer is None or not t.is_contiguous() or t.device != buffer.device:
            out[n] = (t.double() ** 2).sum()
        else:
            copy = buffer[:t.numel()].view(t.shape)
            copy.copy_(t)
            out[n] = copy.pow_(2).sum()
    return out


def norm(sums: Dict[str, torch.Tensor]) -> float:
    """The norm of tensors whose `squares` are `sums`: the square root of
    their total, summed in their order."""
    return float(torch.sqrt(sum(sums.values()))) if sums else 0.0


def group_norms(sums: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """The norm per parameter group of tensors whose `squares` are `sums`,
    in the logs' order."""
    by_group: Dict[str, float] = {}
    for n, s in sums.items():
        by_group[group_of(n)] = by_group.get(group_of(n), 0.0) + float(s)
    return {g: by_group[g] ** 0.5 for g in GROUP_ORDER if g in by_group}


def noise_of(grad_path: Path) -> float:
    """The noise of a pass's gradient, over the Fisher matrix (wesnoth_ai/natural_step.py), from the pass's record."""
    reading = json.loads(grad_path.with_suffix(".json").read_text(encoding="utf-8"))
    square = reading["draw"]["square"] if reading.get("draw") else reading["decisions"] * reading["weight"]["mean_square"]
    return square / reading["game_sides"] ** 2


def metric_of(names: Sequence[str], shapes: Dict[str, Sequence[int]], kept: Optional[Dict] = None) -> Metric:
    """The policy's metric over the parameters `names`: `kept`, a state's, or one that no round has told anything."""
    metric = Metric({n: shapes[n] for n in names if group_of(n) not in OWN_LOSS})
    if kept is not None:
        try:
            metric.load_state_dict(kept)
        except ValueError as e:
            raise StepRefused(f"the state's metric: {e}") from e
    return metric


def begin(checkpoint: Path, grads: Sequence[Path], lr: float, state_out: Path) -> int:
    """The state of the module docstring at `checkpoint` before any step, its metric from the gradients `grads`; how many
    rounds told it."""
    from tools.eval_provenance import file_sha256
    encoder, model = load_network(checkpoint, torch.device("cpu"))
    named = named_model_parameters(model, encoder)
    metric = metric_of([n for n, _ in named], {n: p.shape for n, p in named})
    for path in grads:
        metric.take(torch.load(path, map_location="cpu", weights_only=True)["total"], noise_of(path))
    optimizer = torch.optim.Adam([p for _, p in named], lr=lr, maximize=True)
    _atomic_save({"names": [n for n, _ in named], "optimizer": optimizer.state_dict(), "step": 0,
                  "checkpoint_sha256": file_sha256(checkpoint), "metric": metric.state_dict()}, state_out)
    return metric.rounds


def adam_step(checkpoint: Path, grad_path: Path, state_path: Optional[Path], lr: float, out: Path,
              state_out: Path, beta1: float = BETA1, beta2: float = BETA2, eps: float = EPS) -> Dict:
    """The step of the module docstring; its record (step.json's dict).
    Raises `StepRefused` before anything is written."""
    from tools.eval_provenance import file_sha256
    if not lr > 0:
        raise StepRefused(f"the learning rate must be positive, got {lr}")
    sha = file_sha256(checkpoint)
    grad = torch.load(grad_path, map_location="cpu", weights_only=True)
    if grad.get("checkpoint_sha256") != sha:
        raise StepRefused(f"the gradient is of checkpoint {str(grad.get('checkpoint_sha256'))[:12]}, "
                          f"not {sha[:12]}")
    cpu = torch.device("cpu")
    encoder, model = load_network(checkpoint, cpu)
    named = named_model_parameters(model, encoder)
    names = [n for n, _ in named]
    if list(grad["names"]) != names:
        raise StepRefused("the gradient's parameters are not the checkpoint's")
    total = grad["total"]
    for n, p in named:
        if tuple(total[n].shape) != tuple(p.shape):
            raise StepRefused(f"{n}: the gradient's shape {tuple(total[n].shape)} is not {tuple(p.shape)}")
        if not bool(torch.isfinite(total[n]).all()):
            raise StepRefused(f"{n}: the gradient is not finite")
    optimizer = torch.optim.Adam([p for _, p in named], lr=lr, betas=(beta1, beta2), eps=eps, maximize=True)
    step, kept = 0, None
    if state_path is not None:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state.get("checkpoint_sha256") != sha:
            raise StepRefused(f"the optimizer's state was left at checkpoint "
                              f"{str(state.get('checkpoint_sha256'))[:12]}, not {sha[:12]}")
        if list(state["names"]) != names:
            raise StepRefused("the optimizer's state is of other parameters")
        optimizer.load_state_dict(state["optimizer"])
        for group in optimizer.param_groups:          # this step's settings, not the saved ones
            group.update(lr=lr, betas=(beta1, beta2), eps=eps)
        step, kept = int(state["step"]), state.get("metric")
    natural, metric = grad.get("step"), None
    if (natural is None) != (kept is None):
        raise StepRefused("the state has the natural step's metric and the pass made no such step: Adam's would be taken"
                          if natural is None else "the pass made a natural step and the state has no metric to go on with")
    if natural is not None:
        metric = metric_of(names, {n: p.shape for n, p in named}, kept)
        if set(natural) != set(metric.shapes) or not all(bool(torch.isfinite(d).all()) for d in natural.values()):
            raise StepRefused("the pass's natural step is not finite, or not the policy's parameters'")
        metric.take(total, noise_of(grad_path))
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    before = {n: p.detach().clone() for n, p in named}
    for n, p in named:
        p.grad = total[n].to(p.dtype)
    optimizer.step()
    for n, p in named:
        if natural is not None and n in natural:
            p.data.copy_(before[n] + natural[n])
    step += 1
    update = {n: p.detach() - before[n] for n, p in named}
    total_sums, update_sums = squares(total), squares(update)
    ck["model_state"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ck["encoder_state"] = {k: v.detach().cpu() for k, v in encoder.state_dict().items()}
    ck["pg_step"] = {"base_sha256": sha, "step": step, "lr": float(lr), "betas": [float(beta1), float(beta2)],
                     "eps": float(eps), **({"natural": grad["natural"]} if natural is not None else {})}
    _atomic_save(ck, out)
    out_sha = file_sha256(out)
    _atomic_save({"names": names, "optimizer": optimizer.state_dict(), "step": step, "checkpoint_sha256": out_sha,
                  **({"metric": metric.state_dict()} if metric is not None else {})}, state_out)
    record = {"step": step, "lr": float(lr), "betas": [float(beta1), float(beta2)], "eps": float(eps),
              "base_sha256": sha, "checkpoint_sha256": out_sha,
              "grad_norm": norm(total_sums), "update_norm": norm(update_sums),
              "grad_norms": group_norms(total_sums), "update_norms": group_norms(update_sums),
              **({"natural": grad["natural"]} if natural is not None else {}),
              "parameters": int(sum(p.numel() for _, p in named))}
    summary = out.with_name(out.stem + ".step.json")
    tmp = summary.with_name(summary.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, summary)
    return record


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True, help="theta_k, the network the pass differentiated")
    ap.add_argument("--grad", type=Path, default=None, help="the pass's grad.pt")
    ap.add_argument("--state", type=Path, default=None, help="the optimizer's state at theta_k (none: a first step)")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--beta1", type=float, default=BETA1)
    ap.add_argument("--beta2", type=float, default=BETA2)
    ap.add_argument("--eps", type=float, default=EPS)
    ap.add_argument("--out", type=Path, default=None, help="theta_{k+1}")
    ap.add_argument("--state-out", type=Path, required=True)
    ap.add_argument("--begin-metric", type=Path, nargs="+", default=None, metavar="GRAD",
                    help="take no step: write the state before a first natural step, its metric from these gradients")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if args.begin_metric is not None:
        if args.grad is not None or args.state is not None or args.out is not None:
            ap.error("--begin-metric takes no step: no --grad, --state or --out")
        log.info("PG_ADAM_STEP_BEGUN: the metric of %d rounds at %s", begin(args.checkpoint, args.begin_metric, args.lr, args.state_out),
                 args.checkpoint)
        return 0
    if args.grad is None or args.out is None:
        ap.error("a step takes --grad and --out")
    try:
        r = adam_step(args.checkpoint, args.grad, args.state, args.lr, args.out, args.state_out,
                      args.beta1, args.beta2, args.eps)
    except StepRefused as e:
        log.error("PG_ADAM_STEP_REFUSED %s", e)
        return EXIT_REFUSED
    log.info("PG_ADAM_STEP_DONE step %d at lr %g: gradient norm %.4g, update norm %.4g; %s",
             r["step"], r["lr"], r["grad_norm"], r["update_norm"], r["checkpoint_sha256"][:12])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
