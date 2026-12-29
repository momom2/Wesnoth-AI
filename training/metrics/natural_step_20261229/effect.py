"""How far a step moves the policy: the KL between its law before and after, a decision, at real positions.

    python effect.py PRODUCTS.npz OUT.json

PRODUCTS: compare.py's. The network is round 1,040's; the positions are 120 decisions of 24 sides of its own games, with the
memory it has there. Each preconditioner's step is along three single windows' gradients and is scaled to the noise that
Adam's step of 16 rounds carries, by compare.py's measure (the scatter of g_i' P g_k over the pairs). If that measure were
the KL, all would read alike.
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2]), str(HERE.parents[2] / "tools")]
from tools import turn_data  # noqa: E402
from tools.pg_game_pass import game_records  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.turn_laws import _decisions  # noqa: E402
from wesnoth_ai.law_loss import KIND_MOVE, _factors, _term, add_rows, stage_choices  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from windows import EVERY, LR, RUN, Sides, Windows, pairs, small, steps  # noqa: E402

CPU, AT, SIDES = torch.device("cpu"), (3, 10, 25, 45, 70), 24
KINDS = [("diag", 0.5), ("diag", 0.75), ("diag", 1.0), ("kron", 0.5, 0.1), ("kron", 0.75, 0.1), ("kron", 1.0, 0.1), ("kron", 1.0, 0.01), ("muon",)]


def kl_of(p, q, batch) -> torch.Tensor:
    """KL(p || q) at a batch's decisions, from two laws' factors (law_loss.law_kl, whose teacher is in float16)."""
    row = _term(p.target, q.target, batch.row_ok)
    if batch.hit_row.numel():
        hit = p.target[batch.hit_row, batch.hit_target].exp() * _term(p.weapon, q.weapon, q.weapon_ok)
        row = row + add_rows(hit, batch.hit_row, len(row))
    b, a = batch.row_b, batch.row_actor
    of_type = torch.where(batch.row_kind <= KIND_MOVE, p.type[b, a, batch.row_kind.clamp_max(KIND_MOVE)], torch.zeros_like(p.actor[b, a]))
    total = _term(p.actor, q.actor, batch.actor_ok) + (p.actor.exp() * _term(p.type, q.type, batch.type_ok)).sum(1)
    return total + add_rows((p.actor[b, a] + of_type).exp() * row, b, len(total))


class Policy:
    """Round 1,040's network at its positions, and its law there."""

    @torch.no_grad()
    def __init__(self, seed: int = 5):
        self.ck = ck = torch.load(RUN / "round_1040/pi.pt", map_location="cpu", weights_only=True)
        self.encoder, self.model = (m.eval() for m in network_of(ck, CPU))
        self.weights = {**{"model." + n: p for n, p in self.model.named_parameters()},
                        **{"encoder." + n: p for n, p in self.encoder.named_parameters()}}
        turn_data._W.update(types=ck["unit_type_to_id"], factions=ck["faction_to_id"], laws=None, verify=False,
                            unit_row_version=int(ck.get("unit_row_version", 1)))
        records, draw, self.sides = game_records([RUN / "round_1040/games_self"]), random.Random(seed), []
        for game in draw.sample(sorted(records), len(records)):
            _, raws, choices, shadow = _decisions((game, draw.choice((1, 2))), str(records[game]))
            if len(raws) > AT[-1] and not any(shadow[:AT[-1] + 1]):       # a refused decision leaves the memory alone
                self.sides.append((raws, choices))
            if len(self.sides) == SIDES:
                break
        memory, self.before = self.model.initial_memory(64).detach().expand(SIDES, -1, -1).clone(), {}
        for at in range(AT[-1] + 1):
            out = self._forward(at, memory)
            if at in AT:
                batch = stage_choices([c[at] for _, c in self.sides], out.actor_logits.shape[1], out.target_logits.shape[2], CPU)
                self.before[at] = memory, _factors(out, batch), batch
            memory = out.memory_padded

    def _forward(self, at: int, memory: torch.Tensor):
        staged = self.encoder.stage_raws([raws[at] for raws, _ in self.sides], device=CPU)
        return self.model.forward_embedded(self.encoder.embed_staged(staged), packed=True,
                                           memory=MemoryBatch(padded=memory, counts=[memory.shape[1]] * SIDES))

    @torch.no_grad()
    def kl(self, step) -> np.ndarray:
        """The KL at each position once `step` {tensor: change} is taken; the network is left as it was."""
        kept = {n: self.weights[n].clone() for n in step}
        for n, change in step.items():
            self.weights[n] += change
        got = [kl_of(law, _factors(self._forward(at, memory), batch), batch) for at, (memory, law, batch) in self.before.items()]
        for n, t in kept.items():
            self.weights[n].copy_(t)
        return torch.cat(got).numpy()


if __name__ == "__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(3)
    t0, z = time.time(), np.load(sys.argv[1])
    names, total = [str(k) for k in z["kinds"]], z["D"].sum(1)
    w = Windows(int(z["marks"][0]), int(z["marks"][-1]))
    i, k = pairs(w.count)
    x = (total[:, i, k] + total[:, k, i]) / 2
    gain, scatter = (dict(zip(names, v)) for v in (x.mean(1), x.std(1)))
    taken = [w.count // 5, w.count // 2, 4 * w.count // 5]
    made = {(kind, r): {} for kind in KINDS for r in taken}
    for block in w.blocks:
        G, squares = w.gradients(block), w.squares(block)
        for r in taken:
            sides = None if small(G) else Sides(G[[t for t in range(w.count) if abs(t - r) > 1]])
            for kind in KINDS:
                size = EVERY * LR * scatter[repr(KINDS[0])] / scatter[repr(kind)]
                made[kind, r].update(w.tensors(block, size * steps(kind, G[r:r + 1], squares, sides)[0]))
    print(f"{w.count} windows, the steps made: {time.time() - t0:.0f} s", flush=True)
    policy = Policy()
    kl = {repr(kind): [policy.kl(made[kind, r]).tolist() for r in taken] for kind in KINDS}
    Path(sys.argv[2]).write_text(json.dumps(dict(kl=kl, gain=gain, scatter=scatter, windows=taken)), encoding="utf-8")
    adam = repr(KINDS[0])
    for kind, got in kl.items():
        far, more = np.mean(got) / np.mean(kl[adam]), gain[kind] / scatter[kind] / (gain[adam] / scatter[adam])
        print(f"{kind:22s} KL {np.mean(got) * 1e3:7.3f}e-3 (each window {' '.join(f'{np.mean(g) * 1e3:.2f}' for g in got)}; median "
              f"{np.median(got) * 1e3:.3f}e-3), {far:.2f} of Adam's; the gain {more:.2f} of Adam's; its square over the KL {more ** 2 / far:.1f}")
    print(f"{time.time() - t0:.0f} s")
