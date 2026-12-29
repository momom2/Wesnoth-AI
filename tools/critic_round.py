"""A critic's part of a round of self-play (tools/critic.py).

    python tools/critic_round.py --critic RUN/critic --taught DIR --games ROUND/games_self ROUND/games_past \\
        --out ROUND/critic.npz

It reads the round's games, for the learning pass to weigh their decisions
by, and then learns from them itself. In this order: the estimates a lesson is
weighed by are those of a critic that has not seen how its games ended.

1. **Reading.** The average of the critic's weights gives its estimate at
   every decision of the games. --out holds them, an array a game: the
   decisions of its log in order, each as side 1's chances.
2. **Learning.** --steps steps, each on --turns turns of each of --step-games
   games. A decision is taught the blend of the estimates just read and of the
   game's result (tools/critic.py `lambda_targets`, --target-lam). For a game
   that ended as decided (tools/decided_games.py) the critic's last estimate
   stands in the result's place.

--critic is the folder the critic goes on in from round to round, as
tools/critic_teach.py writes one; the first round makes it from --taught, a
taught critic's. A round that is run again goes on where it stopped: --out
names the critic's step at the reading, and a critic past it has learnt.
Beside --out stands a .json with the round's readings; its squared errors are
over the games that were played to their end whatever the estimates said
(`play_out`), or over all where no game ends as decided.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.critic import ROWS, estimates_of, estimates_of_both, lambda_targets  # noqa: E402
from tools.critic_teach import CriticConfig, CriticTeaching, records_in  # noqa: E402
from tools.pg_positions import read_record  # noqa: E402
from tools.turn_data import copies_in_queue_option, hold_the_mode  # noqa: E402
from wesnoth_ai.pg_records import decisions_of  # noqa: E402

log = logging.getLogger("critic_round")
STEP = "critic_step"                    # the critic's step at the reading, beside the games in --out


def name_of(path: Path) -> str:
    return path.name.split(".")[0]


def read_games(teaching: CriticTeaching, out: Path) -> None:
    """The reading, into `out`."""
    seen: Dict[str, np.ndarray] = {}
    with teaching.averaged() as reader:
        for path, v in estimates_of(reader, teaching.ck, teaching.games, teaching.pool):
            seen[name_of(path)] = v
            if len(seen) % 32 == 0:
                log.info("read %d of %d games", len(seen), len(teaching.games))
    if len(seen) != len(teaching.games):
        raise SystemExit(f"{len(teaching.games)} records but {len(seen)} names: a game's name stands twice")
    part = out.with_suffix(".part.npz")
    np.savez(part, **seen, **{STEP: np.array(teaching.step_done)})
    part.replace(out)


def lesson_of(records: List[Path], seen: Dict[str, np.ndarray], lam: float) -> Tuple[Dict[Path, np.ndarray], Dict]:
    """(what each decision of each game is taught, the squared errors of the
    critic's estimates, of both sides' mean and of the players' own)."""
    targets, errors, sampled = {}, [], False
    for path in records:
        rec = read_record(path)
        decisions, v = decisions_of(rec), seen[name_of(path)]
        if len(decisions) != len(v):
            raise SystemExit(f"{path.name}: {len(v)} estimates for {len(decisions)} logged decisions")
        sides = np.array([d.side for d in decisions])
        sign = np.where(sides == 1, 1.0, -1.0)
        cut = rec.get("ended_by") == "decided"
        won = {1: 1.0, 2: -1.0}.get(rec.get("winner"), 0.0)
        targets[path] = lambda_targets(v * sign, sides, float(v[-1]) if cut and len(v) else won, lam)
        sampled |= bool(rec.get("play_out"))
        if not cut:
            own = np.array([d.v for d in decisions])
            errors.append((bool(rec.get("play_out")), len(v), *(float(((x - won * sign) ** 2).sum()) for x in (
                v * sign, estimates_of_both(decisions), own))))
    rows = np.array([e[1:] for e in errors if e[0] or not sampled], dtype=np.float64).reshape(-1, 4)
    n = rows[:, 0].sum()
    return targets, {"games": len(rows), **{k: float(rows[:, i + 1].sum() / n) if n else None
                                           for i, k in enumerate(("critic", "both", "own"))}}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--critic", type=Path, required=True, metavar="DIR", help="the run's critic")
    ap.add_argument("--taught", type=Path, required=True, metavar="DIR", help="the critic it starts from")
    ap.add_argument("--games", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--step-games", type=int, default=CriticConfig.step_games, help="the games a step draws turns from")
    ap.add_argument("--turns", type=int, default=CriticConfig.turns, help="the turns it draws from each")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--target-lam", type=float, default=0.99)
    ap.add_argument("--ema", type=float, default=CriticConfig.ema, help="the decay of the weights' average, which reads")
    ap.add_argument("--rows", type=int, default=ROWS, help="rows a forward holds at most")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fp32", action="store_true")
    copies_in_queue_option(ap)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    hold_the_mode(a)
    if a.copies_in_queue:
        from wesnoth_ai.host_copy import let_copies_run
        let_copies_run()
    if not (a.critic / "state.pt").exists():
        a.critic.mkdir(parents=True, exist_ok=True)
        part = a.critic / "state.pt.part"
        shutil.copyfile(a.taught / "state.pt", part)
        part.replace(a.critic / "state.pt")
    t0 = time.time()
    teaching = CriticTeaching(a.critic, a.taught / "critic.pt", records_in(a.games), [], a.workers, torch.device(a.device),
                              CriticConfig(steps=0, lr=a.lr, warmup=0, last_rate=1.0, step_games=a.step_games, turns=a.turns,
                                           rows=a.rows, ema=a.ema, seed=0, target_lam=a.target_lam, fp16=not a.fp32))
    if not a.out.exists():
        read_games(teaching, a.out)
    t1 = time.time()
    with np.load(a.out) as z:
        seen = {k: z[k] for k in z.files}
    at = int(seen.pop(STEP))
    teaching.config = dataclasses.replace(teaching.config, seed=at)         # each round its own draw of turns
    teaching.targets, errors = lesson_of(teaching.games, seen, a.target_lam)
    steps: List[Dict] = []
    if teaching.step_done == at:
        source = teaching.drawn(0)
        for _ in range(a.steps):
            steps.append(teaching._teach([t for _ in range(a.step_games) for t in next(source)]))
            log.info("step %d: cross-entropy %.4f, squared error %.4f", steps[-1]["step"], steps[-1]["ce"], steps[-1]["se"])
        source.close()
        teaching.save()
    if teaching.pool is not None:
        teaching.pool.shutdown(cancel_futures=True)
    row = {"critic_step": at, "decisions": int(sum(map(len, seen.values()))), "squared_error": errors, "steps": steps,
           "read_seconds": round(t1 - t0, 1), "seconds": round(time.time() - t0, 1)}
    part = a.out.with_suffix(".json.part")
    part.write_text(json.dumps(row, indent=1) + "\n", encoding="utf-8")
    part.replace(a.out.with_suffix(".json"))
    log.info("CRITIC_ROUND_DONE %d games, %d decisions; squared error over %d of them %s; %d steps; %.0f s",
             len(seen), row["decisions"], errors["games"], json.dumps(errors), len(steps), row["seconds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
