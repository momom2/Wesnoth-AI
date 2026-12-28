"""Teaches a critic, a network that training alone uses to say who is winning
(tools/critic.py), the results of stored games
(training/metrics/critic_20261228/README.md).

    python tools/critic_teach.py --start pi.pt --games DIR [DIR ...] --held-out DIR [DIR ...] --out RUN --steps 1250

It starts from the weights of a turn-form player. Its loss is the value head's
cross-entropy against the result of the turn's side, over every decision of the
side's turns drawn from the games, and its gradient reaches the whole network.
Each step takes --turns turns of each of the next --step-games games; when all games
have been read they are read again, other turns of each. The learning rate rises over
--warmup steps and falls along a half cosine to --last-rate of its height at the last step.

With --targets it learns at each decision a chance of winning in the bare result's
place, a blend of a critic's later estimates and the result (tools/critic.py
`lambda_targets`, --target-lam, `blend_cross_entropy`): --targets names the folder of those estimates, one file for each folder of games, as
training/metrics/critic_20261228/read_critic.py writes them.

Written in --out: log.jsonl (a line a step), probe.jsonl (the readings on turns
of the held-out games, for the weights and for their average, beside what the
players' own estimates read there), critic.pt and critic_ema.pt, state.pt to go
on from. A STOP file ends the run after the step.
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import random
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.critic import (  # noqa: E402
    ROWS, CriticReader, Draw, OpenTurn, batches_of, idle_processes, lambda_targets, turns_in_order,
)
from tools.pg_adam_step import BETA1, BETA2, EPS  # noqa: E402
from tools.pg_loss_scale import LossScale  # noqa: E402
from tools.pg_positions import RECORD_SUFFIX  # noqa: E402
from tools.turn_data import copies_in_queue_option, hold_the_mode  # noqa: E402
from wesnoth_ai.host_copy import copy_into, to_device, to_host  # noqa: E402
from wesnoth_ai.pg_loss import value_cross_entropy  # noqa: E402

log = logging.getLogger("critic_teach")


@dataclass(frozen=True)
class CriticConfig:
    steps: int
    lr: float = 1e-4
    warmup: int = 50
    last_rate: float = 0.05
    step_games: int = 32
    turns: int = 2                      # a side's turns drawn from each game
    rows: int = ROWS                    # a forward's
    ema: float = 0.99
    seed: int = 20261228
    target_lam: float = 1.0             # of the targets (tools/critic.py `lambda_targets`); 1: the result
    fp16: bool = True

    def rate(self, step: int) -> float:
        """The learning rate of step `step` (the first is 1)."""
        if step <= self.warmup:
            return self.lr * step / self.warmup
        part = (step - self.warmup) / max(1, self.steps - self.warmup)
        return self.lr * (self.last_rate + (1 - self.last_rate) * 0.5 * (1 + math.cos(math.pi * min(1.0, part))))


class CriticTeaching:
    """The run in `out`."""

    def __init__(self, out: Path, start: Path, games: List[Path], held_out: List[Path], workers: int,
                 device: torch.device, config: CriticConfig, targets: Optional[Dict[Path, np.ndarray]] = None):
        self.out, self.config, self.pool = out, config, idle_processes(workers)
        self.ck = torch.load(start, map_location="cpu", weights_only=True)
        self.reader = CriticReader(self.ck, device, config.rows, config.fp16)
        self.params = [p for m in (self.reader.model, self.reader.encoder) for p in m.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(self.params, lr=config.lr, betas=(BETA1, BETA2), eps=EPS)
        self.average = [p.detach().clone() for p in self.params]
        self.step_done, self.scale = 0, LossScale()
        self.games, self.targets = sorted(games), targets
        self.held_out: List[OpenTurn] = [
            t for ts in turns_in_order(sorted(held_out), Draw(config.turns, "held out"), self.ck, self.pool) for t in ts]
        state = out / "state.pt"
        if state.exists():
            self._load(torch.load(state, map_location="cpu", weights_only=True))
        log.info("%d games to teach, %d turns held out; at step %d of %d", len(self.games), len(self.held_out),
                 self.step_done, config.steps)

    # ---- the state ---------------------------------------------------------
    def _load(self, state: Dict) -> None:
        for p, x, a, y in zip(self.params, state["params"], self.average, state["average"], strict=True):
            copy_into(p.data, x)
            copy_into(a, y)
        self.reader.model.weights_changed()
        self.opt.load_state_dict(state["opt"])
        self.step_done = int(state["step"])
        self.scale.scale = float(state["scale"])

    def save(self) -> None:
        def write(what, name):
            part = self.out / (name + ".part")
            torch.save(what, part)
            part.replace(self.out / name)

        host = [to_host(p.detach()).clone() for p in self.params]
        average = [to_host(a).clone() for a in self.average]
        opt = self.opt.state_dict()
        opt["state"] = {i: {k: to_host(v).clone() if torch.is_tensor(v) else v for k, v in s.items()}
                        for i, s in opt["state"].items()}
        write({"params": host, "average": average, "opt": opt, "step": self.step_done, "scale": self.scale.scale}, "state.pt")
        write(self.checkpoint(host), "critic.pt")
        write(self.checkpoint(average), "critic_ema.pt")

    def checkpoint(self, weights: Sequence[torch.Tensor]) -> Dict:
        """The start's checkpoint with `weights` in the parameters' place."""
        by_param = {id(p): w for p, w in zip(self.params, weights)}

        def state(module):
            live = module.state_dict(keep_vars=True)
            return {k: (by_param[id(v)] if id(v) in by_param else to_host(v.detach())).clone() for k, v in live.items()}

        return {**self.ck, "model_state": state(self.reader.model), "encoder_state": state(self.reader.encoder),
                "critic": {"step": self.step_done, **asdict(self.config)}}

    # ---- the games ---------------------------------------------------------
    def drawn(self, start: int) -> Iterator[List[OpenTurn]]:
        """The turns drawn from each game, game after game from the `start`th
        on: all the games in a shuffled order, then again in another with
        other turns, without end."""
        for k in itertools.count(start // len(self.games)):
            seed = str(self.config.seed) if k == 0 else f"{self.config.seed}/{k}"
            paths = list(self.games)
            random.Random(self.config.seed + k).shuffle(paths)
            paths = paths[max(0, start - k * len(paths)):]
            for path, turns in zip(paths, turns_in_order(paths, Draw(self.config.turns, seed), self.ck, self.pool,
                                                         ahead=4 * self.config.step_games)):
                if self.targets is not None:
                    turns = [replace(t, target=self.targets[path][t.first:t.first + t.rows.decisions]) for t in turns]
                yield turns

    # ---- the steps ---------------------------------------------------------
    def _teach(self, turns: Sequence[OpenTurn]) -> Dict:
        for g in self.opt.param_groups:
            g["lr"] = self.config.rate(self.step_done + 1)
        n = sum(t.rows.decisions for t in turns)
        device, atoms = self.reader.device, self.reader.model._value_atoms.float()
        while True:
            scale = self.scale.scale if self.reader.fp16 else 1.0
            sums = torch.zeros(2, dtype=torch.float64, device=device)
            for batch in batches_of(turns, self.config.rows, self.reader.slots):
                z = to_device(torch.tensor([t.z for t in batch for _ in range(t.rows.decisions)]), device, pin=False)
                logits = self.reader.logits(batch)
                if self.targets is None:
                    ce = value_cross_entropy(logits, z)
                else:
                    ce = blend_cross_entropy(logits, to_device(torch.from_numpy(np.concatenate([t.target for t in batch])), device, pin=False))
                (ce.sum() * (scale / n)).backward()
                with torch.no_grad():
                    v = (torch.softmax(logits.detach(), dim=1) * atoms).sum(1)
                    sums += torch.stack([ce.detach().sum(), ((v - z) ** 2).sum()]).double()
            grads = [p.grad for p in self.params if p.grad is not None]
            norm = float(to_host(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))))
            if math.isfinite(norm):
                break
            self.opt.zero_grad(set_to_none=True)
            self.scale.overflowed()
            log.info("a step's gradient overflowed: again at loss scale %g", self.scale.scale)
        if self.reader.fp16:
            self.scale.finite()
        torch._foreach_div_(grads, scale)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.reader.model.weights_changed()
        self.step_done += 1
        keep = min(self.config.ema, self.step_done / (self.step_done + 1))        # the plain mean until the decay binds
        torch._foreach_lerp_(self.average, [p.detach() for p in self.params], 1 - keep)
        ce, se = (float(x) / n for x in to_host(sums))
        own, both = (sum(float(((v - t.z) ** 2).sum()) for t in turns for v in (getattr(t, name),)) / n for name in ("own", "both"))
        return {"step": self.step_done, "decisions": n, "lr": g["lr"], "ce": ce, "se": se, "own_se": own, "both_se": both,
                "grad_norm": norm / scale}

    def probe(self) -> None:
        """The held-out turns' readings, for the weights and for their average."""
        z = np.concatenate([np.full(t.rows.decisions, t.z) for t in self.held_out])
        own, both = (np.concatenate([getattr(t, k) for t in self.held_out]) for k in ("own", "both"))
        here = [p.detach().clone() for p in self.params]
        for name, weights in (("weights", here), ("average", self.average)):
            for p, w in zip(self.params, weights):
                p.data.copy_(w)
            self.reader.model.weights_changed()
            v = np.concatenate(self.reader.values(self.held_out))
            row = {"step": self.step_done, "of": name, "decisions": len(z), "se": float(((v - z) ** 2).mean()),
                   "own_se": float(((own - z) ** 2).mean()), "both_se": float(((both - z) ** 2).mean()),
                   "with_both_se": float((((v + both) / 2 - z) ** 2).mean())}
            self._row("probe.jsonl", row)
            log.info("probe at step %d, %s: squared error %.4f; the players' own estimates %.4f, both sides' %.4f", self.step_done,
                     name, row["se"], row["own_se"], row["both_se"])
        for p, w in zip(self.params, here):
            p.data.copy_(w)
        self.reader.model.weights_changed()

    def _row(self, name: str, row: Dict) -> None:
        with open(self.out / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def run(self, probe_every: int, save_minutes: float, minutes: float) -> int:
        per, steps = self.config.step_games, self.config.steps
        source = self.drawn(self.step_done * per)
        t_start = t_save = time.time()
        if self.step_done == 0:
            self.probe()
        while self.step_done < steps:
            t0 = time.time()
            turns = [t for _ in range(per) for t in next(source)]
            waited = time.time() - t0
            row = self._teach(turns)
            row.update(seconds=round(time.time() - t0, 2), waited=round(waited, 2), scale=self.scale.scale)
            self._row("log.jsonl", row)
            if self.step_done % 25 == 0:
                log.info("step %d: %d decisions in %.2f s (waited %.2f); squared error %.3f, the players' %.3f", row["step"],
                         row["decisions"], row["seconds"], waited, row["se"], row["both_se"])
            stop = (self.out / "STOP").exists() or (minutes and time.time() - t_start > 60 * minutes)
            if self.step_done % probe_every == 0 or self.step_done == steps:
                self.probe()
            if stop or time.time() - t_save > 60 * save_minutes:
                self.save()
                t_save = time.time()
            if stop:
                log.info("stopped at step %d", self.step_done)
                break
        source.close()
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)
        self.save()
        return 0


def blend_cross_entropy(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """[B]: the cross-entropy of the value head's law against the one that
    wins with the chance (1 + y) / 2 and loses otherwise, whose mean is the
    blend y. The law is one over results, the ends of its atoms: y as a point
    between them would be a result that no game has."""
    logp = torch.log_softmax(logits, dim=1)
    return -((1 + y) * logp[:, -1] + (1 - y) * logp[:, 0]) / 2


def targets_of(folders: Sequence[Path], estimates: Path, lam: float) -> Dict[Path, np.ndarray]:
    """By game record of the folders what `lambda_targets` gives at each of
    its decisions, from the estimates stored for the folder."""
    out: Dict[Path, np.ndarray] = {}
    for folder in folders:
        of = np.load(estimates / f"{Path(folder).parent.name}_{Path(folder).name}.npz")
        game, side, critic, z = (of[k] for k in ("game", "side", "critic", "z"))
        for g, path in enumerate(records_in([folder])):
            at = np.flatnonzero(game == g)
            out[path] = lambda_targets(critic[at], side[at], float(z[at[0]] if side[at[0]] == 1 else -z[at[0]]), lam)
    return out


def records_in(folders: Sequence[Path]) -> List[Path]:
    return [p for d in folders for p in sorted(Path(d).glob("*" + RECORD_SUFFIX))]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--start", type=Path, required=True)
    ap.add_argument("--games", type=Path, nargs="+", required=True)
    ap.add_argument("--held-out", type=Path, nargs="+", required=True)
    ap.add_argument("--held-out-games", type=int, default=512, help="so many of them, evenly spaced")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--targets", type=Path, metavar="DIR", help="teach the blend of the estimates stored here and the result")
    for f in ("lr", "last_rate", "ema", "target_lam"):
        ap.add_argument("--" + f.replace("_", "-"), type=float, default=getattr(CriticConfig, f))
    for f in ("warmup", "step_games", "turns", "rows", "seed"):
        ap.add_argument("--" + f.replace("_", "-"), type=int, default=getattr(CriticConfig, f))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--probe-every", type=int, default=125)
    ap.add_argument("--save-minutes", type=float, default=15.0)
    ap.add_argument("--minutes", type=float, default=0.0, help="stop after so many (0: at the last step)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fp32", action="store_true")
    copies_in_queue_option(ap)
    a = ap.parse_args(argv)
    hold_the_mode(a)
    if a.copies_in_queue:
        from wesnoth_ai.host_copy import let_copies_run
        let_copies_run()
    a.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    config = CriticConfig(steps=a.steps, lr=a.lr, warmup=a.warmup, last_rate=a.last_rate, step_games=a.step_games, turns=a.turns,
                          rows=a.rows, ema=a.ema, seed=a.seed, target_lam=a.target_lam, fp16=not a.fp32)
    if (a.targets is None) != (a.target_lam == 1.0):
        ap.error("--targets and --target-lam under 1 go together")
    held = records_in(a.held_out)
    held = held[::max(1, len(held) // a.held_out_games)][:a.held_out_games]
    targets = None if a.targets is None else targets_of(a.games, a.targets, a.target_lam)
    teaching = CriticTeaching(a.out, a.start, records_in(a.games), held, a.workers, torch.device(a.device), config, targets)
    (a.out / "config.json").write_text(json.dumps({"start": str(a.start), "games": [str(d) for d in a.games],
                                                   "held_out": [str(d) for d in a.held_out],
                                                   "targets": None if a.targets is None else str(a.targets),
                                                   **asdict(config)}, indent=1),
                                       encoding="utf-8")
    return teaching.run(a.probe_every, a.save_minutes, a.minutes)


if __name__ == "__main__":
    raise SystemExit(main())
