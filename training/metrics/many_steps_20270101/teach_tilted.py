"""teach_tilted.py OUT START.pt WORDS.npz GAMES_DIR[,DIR ...] --lr LR --steps N [options]: many small steps (Adam) up the gain that a judge promises, less what the change costs.

Over the stored games' decisions, pi the learner's law and pi_0 START's:  maximize  BETA sum_i (rho_i - 1)(q_i - mean q) / 8  -  KL(pi_0 || pi).
The sum goes over a decision's nine like draws (the move played and the eight drawn beside it), rho = pi / pi_0, q the judge's word right after the draw for the side that moves
(WORDS.npz, tools/critic.py): that is, to the order of one decision at a time, what the change is worth by the judge. BETA = SHARE * 347.4 * D / COST makes the whole of it the expected
gain in Elo over COST: SHARE of the words comes true, COST Elo go with a nat of KL a decision, D decisions a side. Nothing is taken where no like move was drawn; the value
head is held to START's. OUT: what tools/pg_teach.py writes. probe.jsonl: on games held out the KL, `worth` by the judge's words (`slope`: to first order; Elo a side), `gain` = SHARE
worth - COST kl, `root` = worth / sqrt(kl). Run from the root of a tree."""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [".", "tools"]
import tools.pg_teach as pt  # noqa: E402
import tools.turn_walk as tw  # noqa: E402
from tools.pg_game_pass import GamePassConfig, game_records  # noqa: E402
from wesnoth_ai.law_loss import law_kl, value_kl  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.pg_loss import legal_log_probs, signed_loss, weights_beside  # noqa: E402

ELO = 347.4355855  # of a result, which counts from -1 to 1, near even play
log = logging.getLogger("teach_tilted")
STASH = {}
plain_taught_by = tw.taught_by


def taught_by(out, batch, *others):
    STASH["out"] = out
    return plain_taught_by(out, batch, *others)


tw.taught_by = taught_by


class TiltWalk(tw.TurnWalk):
    noted = None  # the probe's sums, None while it learns
    beta = 0.0

    def forward(self, *args):
        self.kept = {}  # by forward START's log probabilities of the draws: a step taken again reads them here
        return super().forward(*args)

    def _step(self, staged, index, batch, laws, memory, w, z, logged):
        held = MemoryBatch(padded=memory, counts=[self.slots] * memory.shape[0])
        with self.model.autocast_with_copy(self.device.type, self.autocast, self.autocast is not None):
            out, written = self.model.forward_turns(self.encoder.embed_staged(staged), index, held)
        out = out.float32()
        policy, value = law_kl(out, laws).sum(), value_kl(out.value_logits, laws).sum()
        pull = torch.zeros((), device=self.device)
        if w.ndim == 2:
            there = batch.prob > 0
            if id(batch) not in self.kept:
                with torch.no_grad():
                    theirs = legal_log_probs(STASH["out"], batch)
                    self.kept[id(batch)] = batch, torch.where(there, theirs, torch.zeros_like(theirs))
            every = legal_log_probs(out, batch)
            change = torch.where(there, every, torch.zeros_like(every)) - self.kept[id(batch)][1]
            told = (w * torch.expm1(change)).sum()
            pull = -self.beta * told
            if self.noted is not None:
                self.noted[2] += (w * change).sum().double()
                self.noted[3] += told.double()
                self.noted[4] += (w != 0).any(1).sum()
        if self.noted is not None:
            self.noted[0] += policy.double()
            self.noted[1] += len(w)
        with torch.no_grad():
            _, *readings = signed_loss(out, out.value_logits, batch, w, z, logged)
            kls = torch.stack([policy, value]).double()
        return tw._Forwarded(policy + value + pull, *readings, written, kls, None)


class TiltPass(pt.TeachPass):
    def __init__(self, *args, beta, **kw):
        super().__init__(*args, **kw)
        self.turns.__class__ = TiltWalk
        self.turns.beta = beta

    def _weights(self, side, rows):
        sign = 1.0 if side.side == 1 else -1.0
        after = self.critic[side.file][1].astype(np.float64) * sign
        drawn_at, said = self.beside.get(side.file, (np.zeros(0), np.zeros(0)))
        out = [0.0] * len(rows)
        for i, p in enumerate(rows):
            if not p.beside or p.index >= len(after) - 1:  # after a game's last decision stands its result
                continue
            own = said[slice(*np.searchsorted(drawn_at, (p.index, p.index + 1)))]
            if len(own) != len(p.beside):
                raise ValueError(
                    f"{side.file}: the judge read {len(own)} of the {len(p.beside)} moves drawn beside decision {p.index}'s"
                )
            out[i] = [
                float(x)
                for x in weights_beside(float(after[p.index]), [float(x) * sign for x in own], [b[4] for b in p.beside])
            ]
        return out

    def told(self, share, cost):
        noted = self.turns.noted = torch.zeros(5, dtype=torch.float64, device=self.device)
        try:
            with torch.no_grad():
                for group in self.groups:
                    self._forward_group(group)
        finally:
            self.turns.noted = None
        kl, n, slope, worth, choices = pt.to_host(noted).tolist()
        sides, kl = len(self.sides), kl / n
        slope, worth = ELO * slope / sides, ELO * worth / sides
        return {
            "kl": kl,
            "worth": worth,
            "slope": slope,
            "root": worth / max(kl, 1e-12) ** 0.5,
            "gain": share * worth - cost * kl,
            "decisions": int(n),
            "choices": int(choices),
            "sides": sides,
        }


class Tilting(pt.Teaching):
    words, share, cost, beta = None, None, None, None

    def _pass(self, games, order_seed, workers):
        c = self.config
        config = GamePassConfig(
            streams=c.streams,
            group_decisions=c.group_decisions,
            slots=c.slots,
            workers=workers,
            fp16=c.fp16,
            packed=c.packed,
            verify=self.verify,
            recompute_layers_from=self.recompute_layers_from,
            turn_rows=self.turn_rows,
            rows_under=self.rows_under,
            critic_estimates=str(self.words),
        )
        p = TiltPass(
            (self.encoder, self.model),
            {g: self.records[g] for g in games},
            {g: self.players[g] for g in games},
            self.device,
            config,
            order_seed,
            self.teachers,
            c.teachers_both_ends,
            beta=self.beta,
        )
        if self.loss_scale is not None:
            p.loss_scale = self.loss_scale
        return p

    def probe(self):
        if not self.config.probe_every or not self.probe_games or self.step in self.probes:
            return None
        held, _ = self._held_out()
        t0 = time.perf_counter()
        row = {"step": self.step, **held.told(self.share, self.cost), "seconds": time.perf_counter() - t0}
        self._append("probe.jsonl", row)
        self.probes[self.step] = row
        print(
            f"step {self.step}: KL {row['kl']:.4f}, worth {row['worth']:+.1f} Elo by the judge's words ({row['slope']:+.1f} to first order), {row['root']:.0f} a root nat; "
            f"expected {row['gain']:+.1f}; {row['choices']} choices of {row['sides']} sides, {row['seconds']:.0f} s",
            flush=True,
        )
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("start", type=Path)
    ap.add_argument("words", type=Path)
    ap.add_argument("games", help="folders of stored games, joined by commas")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--steps", type=int, required=True, help="in all; the rate falls to a twentieth by then")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--share", type=float, default=0.56)
    ap.add_argument("--cost", type=float, default=150.0)
    ap.add_argument("--decisions", type=float, default=225.0, help="a side")
    ap.add_argument("--sides", type=int, default=8, help="game-sides a step")
    ap.add_argument("--first", type=int, default=0, help="only so many games, the first by name")
    ap.add_argument("--probe-games", type=int, default=24)
    ap.add_argument("--probe-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk-games", type=int, default=64)
    ap.add_argument("--rows-under", type=float, default=0.02)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if not a.cpu:
        from wesnoth_ai.host_copy import let_copies_run

        print("copies in the kernels' queue:", let_copies_run(), flush=True)
    from tools.eval_provenance import file_sha256

    records = game_records([Path(d) for d in a.games.split(",")])
    if a.first:
        records = dict(sorted(records.items())[: a.first])
    Tilting.words, Tilting.share, Tilting.cost, Tilting.beta = (
        a.words,
        a.share,
        a.cost,
        a.share * ELO * a.decisions / a.cost,
    )
    start = file_sha256(a.start)
    config = pt.TeachConfig(
        start_sha256=start,
        games=len(records),
        games_digest=pt.games_digest({g: start for g in records}),
        seed=a.seed,
        lr=a.lr,
        warmup=a.warmup,
        fall_until=a.steps,
        chunk_games=a.chunk_games,
        streams=a.sides,
        fp16=not a.cpu,
        packed=True,
        probe_games=a.probe_games,
        probe_every=a.probe_every,
        teacher_sha256=start,
    )
    print(
        json.dumps({"games": len(records), "beta": Tilting.beta, "lr": a.lr, "steps": a.steps, "sides": a.sides}),
        flush=True,
    )
    teaching = Tilting(
        a.out,
        a.start,
        records,
        {g: start for g in records},
        config,
        torch.device("cpu" if a.cpu else "cuda"),
        workers=a.workers,
        verify=False,
        teachers=[a.start],
        rows_under=0.0 if a.cpu else a.rows_under,
    )
    code = teaching.run(until_step=a.steps, minutes=a.minutes)
    if teaching.step not in teaching.probes:
        teaching.probe()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
