"""Into which parts of a move's choice a change of the weights goes (README, "Where the price of a step lies").

    python part_kl.py OUT.json GAMES_DIR PLAYER.pt SIDES NAME=FROM.pt:TO.pt ... [--cpu] [--copies-in-queue]

The KL a decision from the first network's whole laws to the second's, over SIDES game-sides that PLAYER played, and how much of it each
factor of the law holds (../../../wesnoth_ai/law_loss.py, `law_kl`; the first factor, the actor, in two: a unit, a recruit or the end, then which
one). Both networks read a side's turn as one sequence. Run it from the root of a tree."""
import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "tools")]

PARTS = ("end, recruit or a unit", "which unit", "which type to recruit", "attack or walk", "a walk's hex", "an attack's target",
         "a recruit's hex", "weapon")
ATTACK, WALK, RECRUIT = range(3)


def split(out, batch):
    """[PARTS, decisions]: `law_kl` by part."""
    from wesnoth_ai.law_loss import _factors, _laid, _term
    from wesnoth_ai.tables import add_rows
    q = _factors(out, batch)
    actor, kind, target, weapon = (_laid(batch.values[name], ok) for name, ok in (
        ("actor", batch.actor_ok), ("type", batch.type_ok), ("target", batch.row_ok), ("weapon", q.weapon_ok)))
    never = torch.full_like(actor, float("-inf"))
    got, within = [], []
    for k in range(3):                                                          # units, recruits, the end
        ok = batch.actor_ok & (out.actor_kind.to(actor.device) == k)
        p, other = (torch.where(ok, x, never).logsumexp(-1) for x in (actor, q.actor))
        live = p > float("-inf")
        between = torch.where(live, p.exp() * (torch.where(live, p, 0.0) - torch.where(live, other, 0.0)), 0.0)
        got.append(between)
        within.append(_term(torch.where(ok, actor, never), q.actor, batch.actor_ok) - between)
    parts = [sum(got), within[0], within[1], (actor.exp() * _term(kind, q.type, batch.type_ok)).sum(1)]
    b, a = batch.row_b, batch.row_actor
    row = _term(target, q.target, batch.row_ok)
    own = torch.where(batch.row_kind <= WALK, kind[b, a, batch.row_kind.clamp_max(WALK)], 0.0)
    reach = (actor[b, a] + own).exp()
    parts += [add_rows(torch.where(batch.row_kind == k, reach * row, 0.0), b, len(actor)) for k in (WALK, ATTACK, RECRUIT)]
    hit = batch.hit_row
    armed = reach[hit] * target[hit, batch.hit_target].exp() * _term(weapon, q.weapon, q.weapon_ok)
    parts.append(add_rows(armed, b[hit], len(actor)) if hit.numel() else torch.zeros_like(got[0]))
    return torch.stack(parts)


def main():
    import tools.eval_provenance as provenance
    import tools.pg_game_pass as gp
    import tools.policy_curvature as curvature
    from tools.turn_data import copies_in_queue_option, hold_the_mode
    from wesnoth_ai.host_copy import let_copies_run, to_host
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("games", type=Path)
    ap.add_argument("player", type=Path)
    ap.add_argument("sides", type=int)
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--cpu", action="store_true")
    copies_in_queue_option(ap)
    a = ap.parse_args()
    hold_the_mode(a)
    if a.copies_in_queue:
        let_copies_run()
    plain, played_by = provenance.file_sha256, provenance.file_sha256(a.player)
    device, sums, said = torch.device("cpu" if a.cpu else "cuda"), [], {}

    def counted(out, batch):
        parts = split(out, batch)
        sums.append(to_host(parts.double().sum(1)))
        return parts.sum(0)

    for pair in a.pairs:
        name, _, nets = pair.partition("=")
        first, second = (Path(x + ".pt") for x in nets.removesuffix(".pt").split(".pt:"))
        provenance.file_sha256 = lambda path, net=first: played_by if Path(path) == net else plain(path)        # the pass reads its own player's sides
        run = gp.GamePass(first, gp.game_records([a.games]), device, gp.GamePassConfig(
            streams=32, group_decisions=8192, workers=0 if a.cpu else 6, fp16=not a.cpu, packed=True, value_loss=False, verify=False))
        pool = sorted(g for g, n in run.lengths.items() if n > 0)
        random.Random(5).shuffle(pool)
        run.loader.prefetch({g.file for g in pool[:a.sides]})
        metric = run._curvature(pool[:a.sides])
        ck = torch.load(second, map_location="cpu", weights_only=True, mmap=True)
        moved = {f"{part}.{n}": x.float() for part in ("model", "encoder") for n, x in ck[f"{part}_state"].items()}
        change = metric.flat.vector({n: moved[n] - x for n, x in metric.flat.tensors(metric.start).items()})
        sums.clear()
        curvature.law_kl, whole = counted, curvature.law_kl
        try:
            kl = metric.kl(change)
        finally:
            curvature.law_kl = whole
        run.loader.close()
        shares = (sum(sums) / metric.decisions / kl).tolist()
        said[name] = {"kl": kl, "decisions": metric.decisions, "shares": dict(zip(PARTS, shares))}
        print(f"{name}: {kl:.4f} nats over {metric.decisions} decisions |", "; ".join(f"{p} {s:.3f}" for p, s in zip(PARTS, shares)), flush=True)
        a.out.write_text(json.dumps(said, indent=1) + "\n", encoding="utf-8")
        del run, metric


if __name__ == "__main__":
    main()
