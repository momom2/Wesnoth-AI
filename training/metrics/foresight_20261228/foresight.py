"""How well a network foresees the change of a critic's win estimate that each legal action brings
(README.md here): the test of a way to take later moves' luck out of a move's credit.

    <ROCm python> foresight.py --start PI --games DIR [DIR ...] --laws LAWS --estimates DIR --out RUN [--whole] [--steps N]

It gives a network a score q(s, a) for each legal action, in the form of the policy's own (an actor's, its kind's, the
target's and the weapon's added up), from the board as the player sees it, and fits

    c = q(s, a) - sum over a' of pi(a' | s) q(s, a')         to the change of the estimate over the decision,

a the action played, pi the law it was drawn from (--laws). The mean of c over the draw is zero whatever q is. The critic's
estimates are those that ../critic_20261228/read_critic.py games wrote, a file for each folder of --games. Without --whole the
player's trunk stays as it is and the scores alone learn; with it the whole network does. The games are cut by game: the
held-out ones are read with both sides.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from tools.pg_game_pass import game_records  # noqa: E402
from tools.pg_loss_scale import LossScale  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import RECORD_SUFFIX  # noqa: E402
from tools.turn_data import TurnLoader, copies_in_queue_option, hold_the_mode, law_file  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run, to_device, to_host  # noqa: E402
from wesnoth_ai.law_loss import _laid, stage_choices  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.model_output import target_logits_for, weapon_logits_for, weapon_slots  # noqa: E402
from wesnoth_ai.server_priors import KIND_ATTACK, KIND_END_TURN, KIND_MOVE  # noqa: E402
from wesnoth_ai.tables import add_rows  # noqa: E402
from wesnoth_ai.turn_form import layout_of, turn_index  # noqa: E402

log = logging.getLogger("foresight")
KINDS = ("attack", "move", "recruit", "end_turn")


def changes(v: np.ndarray, side: np.ndarray, z: float) -> np.ndarray:
    """The change of the estimate over each decision, from the view of the side that decides; after the last the result `z`
    of its side."""
    return np.append(np.where(side[1:] == side[:-1], v[1:], -v[1:]), z) - v


def read_changes(estimates: Path, games: Sequence[Path]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """By game: each decision's change of the critic's estimate, and who decides."""
    out = {}
    for folder in games:
        with np.load(estimates / f"{folder.parent.name}_{folder.name}.npz") as d:
            critic, side, z, game = d["critic"].astype(np.float64), d["side"], d["z"], d["game"]
        for g, path in enumerate(sorted(folder.glob("*" + RECORD_SUFFIX))):
            at = np.flatnonzero(game == g)
            out[path.name.split(".")[0]] = changes(critic[at], side[at], float(z[at[-1]])), side[at]
    return out


def fresh_scores(model) -> List[torch.nn.Parameter]:
    """The policy's heads begun anew so that every score is zero; their parameters."""
    heads = [model.actor_head, model.type_head, model.target_q_proj, model.target_k_proj, model.weapon_head,
             model.weapon_q_proj, model.weapon_k_proj]
    for h in heads:
        for m in h.modules():
            if isinstance(m, torch.nn.Linear):
                m.reset_parameters()
    for m in (model.actor_head, model.type_head, model.target_q_proj, model.weapon_head[-1], model.weapon_q_proj):
        torch.nn.init.zeros_(m.weight)
        if m.bias is not None:
            torch.nn.init.zeros_(m.bias)
    return [p for h in heads for p in h.parameters()]


def played(choices: Sequence, actions: Sequence, device: torch.device) -> torch.Tensor:
    """int64 [6, n]: of each decision's action its actor, kind, row and target, hit and weapon (0 and -1 where it has none)."""
    out, rows, hits = np.zeros((6, len(choices)), dtype=np.int64), 0, 0
    out[2], out[4] = -1, -1
    for i, (c, (actor, kind, target, weapon)) in enumerate(zip(choices, actions)):
        out[0, i], out[1, i] = (len(c.actor_ok) - 1 if kind == KIND_END_TURN else actor), kind
        if kind != KIND_END_TURN:
            r = int(np.flatnonzero((c.row_actor == actor) & (c.row_kind == kind))[0])
            out[2, i], out[3, i] = rows + r, target
            if kind == KIND_ATTACK:
                out[4, i] = hits + int(np.flatnonzero((c.hit_row == r) & (c.hit_target == target))[0])
                out[5, i] = weapon
        rows, hits = rows + len(c.row_actor), hits + len(c.hit_row)
    return to_device(torch.from_numpy(out), device, pin=False)


def centred(out, batch, chosen: torch.Tensor) -> torch.Tensor:
    """float32 [n]: the played action's score less the law's mean score."""
    b, a = batch.row_b, batch.row_actor
    actor, kind = out.actor_logits.float(), out.type_logits.float()
    target = target_logits_for(out, b, a)
    weapon = weapon_logits_for(out, b[batch.hit_row], a[batch.hit_row], batch.hit_target)
    weapon_ok = torch.arange(weapon_slots(out), device=b.device)[None] < batch.hit_weapons[:, None]
    p = {"actor": _laid(batch.values["actor"], batch.actor_ok).exp(), "type": _laid(batch.values["type"], batch.type_ok).exp(),
         "target": _laid(batch.values["target"], batch.row_ok).exp(), "weapon": _laid(batch.values["weapon"], weapon_ok).exp()}
    row = (p["target"] * target.masked_fill(~batch.row_ok, 0.0)).sum(1)
    if batch.hit_row.numel():
        of_hit = p["target"][batch.hit_row, batch.hit_target] * (p["weapon"] * weapon.masked_fill(~weapon_ok, 0.0)).sum(1)
        row = row + add_rows(of_hit, batch.hit_row, len(row))
    unit = batch.row_kind <= KIND_MOVE
    reach = p["actor"][b, a] * torch.where(unit, p["type"][b, a, batch.row_kind.clamp_max(KIND_MOVE)], torch.ones_like(row))
    mean = (p["actor"] * (actor.masked_fill(~batch.actor_ok, 0.0) + (p["type"] * kind.masked_fill(~batch.type_ok, 0.0)).sum(2))).sum(1)
    mean = mean + add_rows(reach * row, b, len(mean))
    n = torch.arange(len(mean), device=b.device)
    act, k, r, t, h, w = chosen
    zero = torch.zeros((), device=b.device)
    score = actor[n, act] + torch.where(k <= KIND_MOVE, kind[n, act, k.clamp_max(KIND_MOVE)], zero)
    score = score + torch.where(r >= 0, target[r.clamp_min(0), t], zero)
    if batch.hit_row.numel():
        score = score + torch.where(h >= 0, weapon[h.clamp_min(0), w], zero)
    return score - mean


def credit(change: np.ndarray, c: np.ndarray, side: np.ndarray, s: int, lam: float):
    """Side `s`'s credits, sum_k lam^k of the estimate's changes from one of its decisions to its next, as they are and with
    the foreseen part of every later decision taken off, the enemy's too."""
    sign, at = np.where(side == s, 1.0, -1.0), np.flatnonzero(side == s)
    if not len(at):
        return np.zeros((2, 0))
    of = np.searchsorted(at, np.arange(len(side)), side="right") - 1
    keep = of >= 0
    whole = np.bincount(of[keep], (sign * change)[keep], len(at))
    luck = np.bincount(of[keep], (sign * c)[keep], len(at))
    out = np.zeros((2, len(at)))
    later = np.zeros(2)
    for t in range(len(at) - 1, -1, -1):
        own = c[at[t]]                                       # its own part stays in its own credit
        later = np.array([whole[t], whole[t] - luck[t]]) + lam * later
        out[:, t] = later[0], later[1] + own
    return out


class Foresight:
    def __init__(self, a):
        self.a, self.device = a, torch.device(a.device)
        ck = torch.load(a.start, map_location="cpu", weights_only=True)
        self.encoder, self.model = network_of(ck, self.device)
        self.scale_of_scores = 0.1
        heads = fresh_scores(self.model)
        ids = {id(p) for p in heads}
        rest = [p for m in (self.model, self.encoder) for p in m.parameters() if id(p) not in ids]
        for p in rest:
            p.requires_grad_(bool(a.whole))
        self.groups = [{"params": heads, "base": a.lr}] + ([{"params": rest, "base": a.lr / 10}] if a.whole else [])
        self.opt = torch.optim.Adam(self.groups, lr=a.lr, betas=(0.9, 0.999), eps=1e-8)
        self.scale, self.fp16 = LossScale(), self.device.type == "cuda"
        records = game_records(a.games)
        self.changes = read_changes(a.estimates, a.games)
        self.games = [g for g in sorted(records) if g in self.changes and all(law_file(a.laws, g, s).exists() for s in (1, 2))]
        random.Random(a.seed).shuffle(self.games)
        self.held_out, self.games = self.games[:a.held_out], self.games[a.held_out:]
        self.loader = TurnLoader(records, ck, laws=a.laws, workers=a.workers)
        log.info("%d games to teach, %d held out; %d parameters learn", len(self.games), len(self.held_out),
                 sum(p.numel() for g in self.groups for p in g["params"]))

    def walk(self, keys, scale: float = 0.0, n_all: int = 1):
        """c at every decision of the game-sides `keys`, read turn by turn in step; with `scale` the loss's gradient too."""
        sides = [self.loader.take(k) for k in keys]
        change = [self.changes[g][0][self.changes[g][1] == s] for g, s in keys]
        slots, G = self.model.memory_slots, len(sides)
        memory = self.model.initial_memory(slots).detach().to(self.device)[None].expand(G, -1, -1)
        got, at, sums = [[] for _ in sides], [0] * G, torch.zeros(2, dtype=torch.float64, device=self.device)
        for t in range(max(len(s.turns) for s in sides)):
            live = [i for i, s in enumerate(sides) if t < len(s.turns)]
            turns = [sides[i].turns[t] for i in live]
            layout = layout_of([x.rows for x in turns], slots, closing=any(t + 1 < len(sides[i].turns) for i in live))
            staged = self.encoder.stage_raws([r for x in turns for r in x.rows.raws], device=self.device)
            index, choices = turn_index(layout, self.device), [c for x in turns for c in x.choices]
            batch = stage_choices(choices, layout.A_max, layout.H_max, self.device, [w for x in turns for w in x.laws])
            chosen = played(choices, [k for x in turns for k in x.actions], self.device)
            here = np.concatenate([change[i][at[i]:at[i] + x.rows.decisions] for i, x in zip(live, turns)])
            y = to_device(torch.from_numpy(here).float(), self.device, pin=False)
            rows = to_device(torch.tensor(live), self.device, pin=False)
            held = MemoryBatch(padded=memory.index_select(0, rows), counts=[slots] * len(live))
            with torch.set_grad_enabled(scale > 0):
                with self.model.autocast_with_copy(self.device.type, torch.float16 if self.fp16 else None, self.fp16):
                    out, written = self.model.forward_turns(self.encoder.embed_staged(staged), index, held)
                c = self.scale_of_scores * centred(out, batch, chosen)
                loss = ((y - c) ** 2).sum()
                if scale > 0:
                    (loss * (scale / n_all)).backward()
            sums += torch.stack([loss.detach().double(), (y.double() ** 2).sum()])
            if written is not None:
                memory = memory.index_copy(0, rows, written.detach().to(memory.dtype))
            for i, x, part in zip(live, turns, np.split(to_host(c.detach()).numpy(), np.cumsum([x.rows.decisions for x in turns])[:-1])):
                got[i].append(part)
                at[i] += x.rows.decisions
        return [np.concatenate(g) for g in got], sums, [[k[1] for x in s.turns for k in x.actions] for s in sides]

    def step(self, keys, rate: float) -> Dict:
        n = sum(int((self.changes[g][1] == s).sum()) for g, s in keys)
        for g in self.opt.param_groups:
            g["lr"] = g["base"] * rate
        for k in keys:
            self.loader.prefetch([k])
        while True:
            scale = self.scale.scale if self.fp16 else 1.0
            _, sums, _ = self.walk(keys, scale, n)
            grads = [p.grad for g in self.groups for p in g["params"] if p.grad is not None]
            norm = float(to_host(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))))
            if math.isfinite(norm):
                break
            self.opt.zero_grad(set_to_none=True)
            self.scale.overflowed()
        if self.fp16:
            self.scale.finite()
        torch._foreach_div_(grads, scale)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.model.weights_changed()
        left, whole = to_host(sums).tolist()
        return {"decisions": n, "left": left / whole, "mean_square": whole / n, "norm": norm / scale}

    def probe(self, step: int) -> None:
        """On the held-out games: the share of the squared changes that c leaves, by kind; and of the credits' squares."""
        parts: Dict[str, List] = {"y": [], "c": [], "k": []}
        square = {lam: np.zeros(3) for lam in (0.9, 0.95, 0.99)}
        for i in range(0, len(self.held_out), 4):
            some = self.held_out[i:i + 4]
            keys = [(g, s) for g in some for s in (1, 2)]
            self.loader.prefetch([(g, s) for g in self.held_out[i:i + 12] for s in (1, 2)])
            cs, _, kinds = self.walk(keys)
            for g in some:
                y, side = self.changes[g]
                c, k = np.zeros(len(y)), np.zeros(len(y), dtype=np.int64)
                for (h, s), x, kk in zip(keys, cs, kinds):
                    if h == g:
                        c[side == s], k[side == s] = x, kk
                for name, x in zip(("y", "c", "k"), (y, c, k)):
                    parts[name].append(x)
                for lam in square:
                    for s in (1, 2):
                        w, less = credit(y, c, side, s, lam)
                        square[lam] += (w ** 2).sum(), (less ** 2).sum(), len(w)
        y, c, k = (np.concatenate(parts[x]) for x in ("y", "c", "k"))
        by = {KINDS[j]: {"share": round(float((k == j).mean()), 4), "of_squares": round(float((y[k == j] ** 2).sum() / (y ** 2).sum()), 4),
                         "left": round(float(((y - c)[k == j] ** 2).sum() / (y[k == j] ** 2).sum()), 4)} for j in range(4) if (k == j).any()}
        row = {"step": step, "decisions": len(y), "mean_square": float((y ** 2).mean()), "left": round(float(((y - c) ** 2).sum() / (y ** 2).sum()), 4),
               "slope": round(float((y * c).sum() / max((c * c).sum(), 1e-12)), 3), "by_kind": by,
               "credit_left": {str(lam): round(float(x[1] / x[0]), 4) for lam, x in square.items()},
               "credit_square": {str(lam): round(float(x[0] / x[2]), 5) for lam, x in square.items()}}
        with open(self.a.out / "probe.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        log.info("probe at step %d: %s", step, json.dumps(row))

    def run(self) -> None:
        a = self.a
        order, keys = random.Random(a.seed + 1), []
        self.probe(0)
        t0 = time.time()
        for step in range(1, a.steps + 1):
            while len(keys) < 4 * a.group:
                more = [(g, s) for g in self.games for s in (1, 2)]
                order.shuffle(more)
                keys += more
            now, keys = keys[:a.group], keys[a.group:]
            self.loader.prefetch(keys[:3 * a.group])
            rate = min(1.0, step / a.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
            row = {"step": step, **self.step(now, rate), "seconds": round(time.time() - t0, 1)}
            with open(a.out / "log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            stop = (a.out / "STOP").exists() or (a.minutes and time.time() - t0 > 60 * a.minutes)
            if step % 10 == 0:
                log.info("step %d: %.4f of the squares left on its own %d decisions; %.0f s", step, row["left"], row["decisions"], row["seconds"])
            if step % a.probe_every == 0 or step == a.steps or stop:
                self.probe(step)
            if stop:
                break
        torch.save({"model": {k: v.cpu() for k, v in self.model.state_dict().items()},
                    "encoder": {k: v.cpu() for k, v in self.encoder.state_dict().items()}}, a.out / "foresight.pt")
        self.loader.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=Path, required=True)
    ap.add_argument("--games", type=Path, nargs="+", required=True)
    ap.add_argument("--laws", type=Path, required=True)
    ap.add_argument("--estimates", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--whole", action="store_true")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3, help="the scores'; the rest of the network's is a tenth of it")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--held-out", type=int, default=64, help="games")
    ap.add_argument("--probe-every", type=int, default=75)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    copies_in_queue_option(ap)
    a = ap.parse_args()
    hold_the_mode(a)
    a.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(a.out / "teach.log", encoding="utf-8")])
    if a.copies_in_queue:
        let_copies_run()
    Foresight(a).run()


if __name__ == "__main__":
    main()
