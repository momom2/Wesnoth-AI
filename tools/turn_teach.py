"""Teaches a network that reads a side's turn as one sequence
(wesnoth_ai/turn_form.py) the whole laws of a network that reads each decision
alone (docs/turn_sequence_prereg_20261228.md).

    python tools/turn_teach.py --start pi.pt --games DIR [DIR ...] --laws LAWS --out RUN --steps 1000

The student starts from the weights of --start: at a turn's first decision it
then computes what that network computes. Its loss at a decision is the KL from
the teacher's legal law (law_loss.law_kl) plus the KL from the teacher's law of
the win estimate, both in nats; the gradient reaches every decision before it
through the memory, over the whole game. One Adam step a group of game-sides,
which are walked in step, turn by turn; the step's forward is run again in the
backward pass. The learning rate rises over --warmup steps and falls along a
half cosine to --last-rate of its height at the last step.

Written in --out: log.jsonl (a line a step), probe.jsonl (the held-out
game-sides' readings for the weights and their average), pi.pt and pi_ema.pt
(the average of decay --ema), state.pt to go on from. A STOP file ends the run
after the step.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.pg_adam_step import BETA1, BETA2, EPS  # noqa: E402
from tools.pg_game_pass import game_records  # noqa: E402
from tools.pg_loss_scale import LossScale  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.turn_data import (SideKey, SideTurn, TurnLoader, TurnSide, copies_in_queue_option,  # noqa: E402
                             hold_the_mode, law_file)
from wesnoth_ai.host_copy import copy_into, to_device, to_host  # noqa: E402
from wesnoth_ai.law_loss import law_kl, stage_choices, value_kl  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.turn_form import layout_of, turn_form_of, turn_index  # noqa: E402
from wesnoth_ai.turn_rows import NEAR  # noqa: E402

log = logging.getLogger("turn_teach")


@dataclasses.dataclass(frozen=True)
class TeachConfig:
    steps: int
    lr: float = 1e-4
    warmup: int = 50
    last_rate: float = 0.05
    group: int = 4                      # game-sides a step
    slots: int = 64
    value_weight: float = 1.0
    ema: float = 0.99
    seed: int = 20261228
    fp16: bool = True
    near: int = NEAR                    # how far from a changed unit row the hexes are read again
    refresh: bool = False               # the hexes brought up to date before the heads (wesnoth_ai/hex_refresh.py)

    def rate(self, step: int) -> float:
        """The learning rate of step `step` (the first is 1)."""
        if step <= self.warmup:
            return self.lr * step / self.warmup
        part = (step - self.warmup) / max(1, self.steps - self.warmup)
        return self.lr * (self.last_rate + (1 - self.last_rate) * 0.5 * (1 + math.cos(math.pi * min(1.0, part))))


class TurnPass:
    """The loss and the gradient of groups of game-sides."""

    def __init__(self, encoder, model, device: torch.device, config: TeachConfig):
        self.encoder, self.model, self.device, self.config = encoder, model, device, config
        self.fp16 = bool(config.fp16) and device.type == "cuda"

    def _step(self, staged, index, batch, z, memory):
        """One turn of each live game-side: its summed loss, the memories
        written, and the sums of its readings."""
        held = MemoryBatch(padded=memory, counts=[memory.shape[1]] * memory.shape[0])
        with self.model.autocast_with_copy(self.device.type, torch.float16 if self.fp16 else None, self.fp16):
            out, written = self.model.forward_turns(self.encoder.embed_staged(staged), index, held)
        policy, value = law_kl(out, batch), value_kl(out.value_logits, batch)
        with torch.no_grad():
            v = out.value.float().squeeze(1)
            teacher = (batch.values["value"].view(value.shape[0], -1).exp() * self.model._value_atoms.float()).sum(1)
            sums = torch.stack([policy.sum(), value.sum(), ((v - z) ** 2).sum(), ((teacher - z) ** 2).sum()]).double()
        return policy.sum() + self.config.value_weight * value.sum(), written, sums, policy.detach()

    def forward(self, sides: Sequence[TurnSide], recompute: bool, keep: Optional[List] = None):
        """(the group's summed loss, the sums of its readings, its
        decisions). `keep`: a list that takes, per turn step, its decisions'
        policy KLs and their places in their turns."""
        G, slots = len(sides), self.config.slots
        memory = self.model.initial_memory(slots).to(self.device)[None].expand(G, -1, -1)
        total = torch.zeros((), device=self.device)
        sums = torch.zeros(4, dtype=torch.float64, device=self.device)
        n = 0
        for t in range(max(len(s.turns) for s in sides)):
            live = [i for i, s in enumerate(sides) if t < len(s.turns)]
            turns: List[SideTurn] = [sides[i].turns[t] for i in live]
            more = any(t + 1 < len(sides[i].turns) for i in live)
            layout = layout_of([x.rows for x in turns], slots, closing=more)
            choices = [c for x in turns for c in x.choices]
            laws = [w for x in turns for w in x.laws]
            staged = self.encoder.stage_raws([r for x in turns for r in x.rows.raws], device=self.device)
            index = turn_index(layout, self.device)
            batch = stage_choices(choices, layout.A_max, layout.H_max, self.device, laws)
            z = to_device(torch.tensor([sides[live[j]].z for j in layout.turn_of]), self.device, pin=False)
            at = to_device(torch.tensor(live), self.device, pin=False)
            read = memory.index_select(0, at)
            args = (staged, index, batch, z, read)
            loss, written, step_sums, kls = (checkpoint(self._step, *args, use_reentrant=False, preserve_rng_state=False)
                                             if recompute else self._step(*args))
            if written is not None:
                memory = memory.index_copy(0, at, written)
            total = total + loss
            sums += step_sums
            n += layout.decisions
            if keep is not None:
                keep.append((kls, [d for x in turns for d in range(x.rows.decisions)]))
        return total, sums, n


class Teaching:
    """The run in --out."""

    def __init__(self, out: Path, start: Path, records: Dict[str, Path], laws: Path, held_out: int, workers: int,
                 device: torch.device, config: TeachConfig):
        self.out, self.config, self.device = out, config, device
        self.ck = turn_form_of(torch.load(start, map_location="cpu", weights_only=True), config.near, config.refresh)
        self.encoder, self.model = network_of(self.ck, device)
        self.params = [p for m in (self.model, self.encoder) for p in m.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(self.params, lr=config.lr, betas=(BETA1, BETA2), eps=EPS)
        self.average = [p.detach().clone() for p in self.params]
        self.step_done, self.scale = 0, LossScale()
        keys = [(g, s) for g in sorted(records) for s in (1, 2) if law_file(laws, g, s).exists()]
        random.Random(config.seed).shuffle(keys)
        self.probe_keys, self.keys = keys[:held_out], keys[held_out:]
        if len(self.keys) < config.group:
            raise SystemExit(f"{len(keys)} game-sides have the teacher's laws: too few")
        self.loader = TurnLoader(records, self.ck, laws=laws, workers=workers)
        self.walk = TurnPass(self.encoder, self.model, device, config)
        state = out / "state.pt"
        if state.exists():
            self._load(torch.load(state, map_location="cpu", weights_only=True))
        log.info("%d game-sides to teach, %d held out; at step %d of %d", len(self.keys), len(self.probe_keys),
                 self.step_done, config.steps)

    # ---- the state ---------------------------------------------------------
    def _load(self, state: Dict) -> None:
        for p, x, a, y in zip(self.params, state["params"], self.average, state["average"], strict=True):
            copy_into(p.data, x)
            copy_into(a, y)
        self.model.weights_changed()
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
        write({"params": host, "average": average, "opt": opt, "step": self.step_done,
               "scale": self.scale.scale}, "state.pt")
        write(self.checkpoint(host), "pi.pt")
        write(self.checkpoint(average), "pi_ema.pt")

    def checkpoint(self, weights: Sequence[torch.Tensor]) -> Dict:
        """The start's checkpoint with `weights` in the parameters' place."""
        by_param = {id(p): w for p, w in zip(self.params, weights)}

        def state(module):
            live = module.state_dict(keep_vars=True)
            return {k: (by_param[id(v)] if id(v) in by_param else to_host(v.detach())).clone() for k, v in live.items()}

        return {**self.ck, "model_state": state(self.model), "encoder_state": state(self.encoder),
                "turn_teaching": {"step": self.step_done, **dataclasses.asdict(self.config)}}

    # ---- the steps ---------------------------------------------------------
    def _groups(self):
        """The groups from the first on, epoch after epoch, each epoch in an
        order of its own."""
        epoch = 0
        while True:
            keys = list(self.keys)
            random.Random(f"{self.config.seed}/{epoch}").shuffle(keys)
            for i in range(0, len(keys) - self.config.group + 1, self.config.group):
                yield keys[i:i + self.config.group]
            epoch += 1

    def _teach(self, sides: Sequence[TurnSide]) -> Dict:
        lr = self.config.rate(self.step_done + 1)
        for g in self.opt.param_groups:
            g["lr"] = lr
        while True:
            total, sums, n = self.walk.forward(sides, recompute=True)
            scale = self.scale.scale if self.walk.fp16 else 1.0
            (total * (scale / n)).backward()
            grads = [p.grad for p in self.params if p.grad is not None]
            norm = float(to_host(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))))
            if math.isfinite(norm):
                break
            self.opt.zero_grad(set_to_none=True)
            self.scale.overflowed()
            log.info("a step's gradient overflowed: again at loss scale %g", self.scale.scale)
        if self.walk.fp16:
            self.scale.finite()
        torch._foreach_div_(grads, scale)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.model.weights_changed()
        self.step_done += 1
        keep = min(self.config.ema, self.step_done / (self.step_done + 1))        # the plain mean until the decay binds
        torch._foreach_lerp_(self.average, [p.detach() for p in self.params], 1 - keep)
        r = [float(x) / n for x in to_host(sums)]
        return {"step": self.step_done, "decisions": n, "lr": lr, "kl": r[0], "value_kl": r[1], "value_se": r[2],
                "teacher_value_se": r[3], "grad_norm": norm / scale}

    def probe(self) -> None:
        """The held-out game-sides' readings, for the weights and for their
        average, the policy's KL also by the decision's place in its turn."""
        sides = [self.loader.take(k) for k in self.probe_keys]
        here = [p.detach().clone() for p in self.params]
        for name, weights in (("weights", here), ("average", self.average)):
            for p, w in zip(self.params, weights):
                p.data.copy_(w)
            self.model.weights_changed()
            sums, n, kept = torch.zeros(4, dtype=torch.float64), 0, []
            with torch.no_grad():
                for i in range(0, len(sides), 8):
                    _, s, m = self.walk.forward(sides[i:i + 8], recompute=False, keep=kept)
                    sums, n = sums + to_host(s), n + m
            by_place: Dict[str, List[float]] = {}
            for kls, places in kept:
                for x, d in zip(to_host(kls).tolist(), places):
                    band = "0" if d == 0 else "1-3" if d < 4 else "4-8" if d < 9 else "9-18" if d < 19 else "19+"
                    by_place.setdefault(band, []).append(x)
            r = (sums / n).tolist()
            self._row("probe.jsonl", {"step": self.step_done, "of": name, "decisions": n, "kl": r[0], "value_kl": r[1],
                                      "value_se": r[2], "teacher_value_se": r[3],
                                      "kl_by_place": {b: [len(x), round(sum(x) / len(x), 4)] for b, x in by_place.items()}})
            log.info("probe at step %d, %s: KL %.4f, the win estimate's %.4f (squared error %.3f, the teacher's %.3f) over %d "
                     "decisions", self.step_done, name, r[0], r[1], r[2], r[3], n)
        for p, w in zip(self.params, here):
            p.data.copy_(w)
        self.model.weights_changed()

    def _row(self, name: str, row: Dict) -> None:
        with open(self.out / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def run(self, probe_every: int, save_minutes: float, minutes: float, until: int = 0) -> int:
        groups = self._groups()
        for _ in range(self.step_done):                    # the groups already taught
            next(groups)
        ahead: List[List[SideKey]] = [next(groups) for _ in range(4)]
        t_start = t_save = time.time()
        if self.step_done == 0:
            self.probe()
        while self.step_done < min(self.config.steps, until or self.config.steps):
            for keys in ahead:
                self.loader.prefetch(keys)
            t0 = time.time()
            sides = [self.loader.take(k) for k in ahead.pop(0)]
            waited = time.time() - t0
            ahead.append(next(groups))
            row = self._teach(sides)
            row.update(seconds=round(time.time() - t0, 2), waited=round(waited, 2), scale=self.scale.scale)
            self._row("log.jsonl", row)
            if self.step_done % 10 == 0:
                log.info("step %d: %d decisions in %.1f s (waited %.1f); KL %.4f, the win estimate's %.4f; lr %.3g",
                         row["step"], row["decisions"], row["seconds"], waited, row["kl"], row["value_kl"], row["lr"])
            stop = (self.out / "STOP").exists() or (minutes and time.time() - t_start > 60 * minutes)
            if self.step_done % probe_every == 0 or self.step_done == self.config.steps:
                self.probe()
            if stop or time.time() - t_save > 60 * save_minutes:
                self.save()
                t_save = time.time()
            if stop:
                log.info("stopped at step %d", self.step_done)
                break
        self.save()
        self.loader.close()
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--start", type=Path, required=True)
    ap.add_argument("--games", type=Path, nargs="+", required=True)
    ap.add_argument("--laws", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--lr", type=float, default=TeachConfig.lr)
    ap.add_argument("--warmup", type=int, default=TeachConfig.warmup)
    ap.add_argument("--last-rate", type=float, default=TeachConfig.last_rate)
    ap.add_argument("--group", type=int, default=TeachConfig.group)
    ap.add_argument("--value-weight", type=float, default=TeachConfig.value_weight)
    ap.add_argument("--ema", type=float, default=TeachConfig.ema)
    ap.add_argument("--seed", type=int, default=TeachConfig.seed)
    ap.add_argument("--near", type=int, default=NEAR,
                    help="the hexes read again: those within this distance of a unit that changed")
    ap.add_argument("--refresh", action="store_true",
                    help="bring the hexes up to date before the heads read them (wesnoth_ai/hex_refresh.py)")
    ap.add_argument("--until", type=int, default=0, help="end after this step of the --steps the rate is laid out over")
    ap.add_argument("--held-out", type=int, default=16, help="game-sides the probe reads and no step teaches")
    ap.add_argument("--probe-every", type=int, default=100)
    ap.add_argument("--save-minutes", type=float, default=20.0)
    ap.add_argument("--minutes", type=float, default=0.0, help="stop after this long (0: at --steps)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    copies_in_queue_option(ap)
    args = ap.parse_args(argv)
    hold_the_mode(args)
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.out / "teach.log", encoding="utf-8")])
    config = TeachConfig(steps=args.steps, lr=args.lr, warmup=args.warmup, last_rate=args.last_rate, group=args.group,
                         value_weight=args.value_weight, ema=args.ema, seed=args.seed, near=args.near,
                         refresh=args.refresh)
    teaching = Teaching(args.out, args.start, game_records(args.games), args.laws, args.held_out, args.workers,
                        torch.device(args.device), config)
    (args.out / "config.json").write_text(json.dumps({**dataclasses.asdict(config), "start": str(args.start),
                                                      "games": [str(g) for g in args.games], "laws": str(args.laws),
                                                      "held_out": args.held_out}, indent=1), encoding="utf-8")
    return teaching.run(args.probe_every, args.save_minutes, args.minutes, args.until)


if __name__ == "__main__":
    raise SystemExit(main())
