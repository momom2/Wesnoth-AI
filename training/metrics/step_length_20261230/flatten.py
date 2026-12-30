"""What noise in the weights does to a law on the average over its sign, on the processor: the mean of the laws with +noise and -noise less the law.

    python flatten.py NET.pt NOISY.pt GAMES_DIR SIDES OUT.npz [SCALE ...]   (from a tree that knows the network; README.md)

NOISY = NET + noise. For every decision of SIDES game-sides (each network with its own memory of the game): the law over whole legal moves under NET and
under NET +- SCALE x noise. Kept: a row a decision (side, turn, H, sum of p^2, top p, played log p, logged log p, KL and entropy of each noisy law, entropy of the mean law) and, a
table [scale, entropy bin, probability bin] of the mean law's change, of the law's mass, and of the mass times the squared change of log p."""

import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from tools.pg_game_pass import game_records  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import positions_of, read_record  # noqa: E402
from tools.turn_walk import turns_of  # noqa: E402
from wesnoth_ai.law_loss import KIND_ATTACK, KIND_RECRUIT, _factors, choices_of, stage_choices  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.turn_form import layout_of, turn_index  # noqa: E402

CPU = torch.device("cpu")
torch.set_num_threads(3)
H_EDGES = np.array([0.02, 0.1, 0.25, 0.5, 0.8, 1.2, 1.7, 2.3, 3.0])
P_EDGES = np.log(np.array([1e-4, 1e-3, 3e-3, 0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995]))


def whole_law(out, batch, ends):
    """(decision, log p) of every whole legal move, in one order for all networks."""
    f = _factors(out, batch)
    n = batch.actor_ok.shape[0]
    b, a, k = batch.row_b, batch.row_actor, batch.row_kind
    e = torch.nonzero(batch.actor_ok[torch.arange(n), ends])[:, 0]
    last = ends[e]
    row = f.actor[b, a] + torch.where(k == KIND_RECRUIT, torch.zeros(()), f.type[b, a, k.clamp(max=1)])
    plain = batch.row_ok & (k != KIND_ATTACK)[:, None]
    r, h = torch.nonzero(plain, as_tuple=True)
    hr, w = batch.hit_row, f.weapon_ok
    i, j = torch.nonzero(w, as_tuple=True)
    lp = torch.cat([f.actor[e, last], row[r] + f.target[r, h], row[hr[i]] + f.target[hr[i], batch.hit_target[i]] + f.weapon[i, j]])
    return torch.cat([e, b[r], b[hr[i]]]).numpy(), lp.double().numpy()


def main():
    net, noisy, games, sides, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
    scales = [float(x) for x in sys.argv[6:]] or [1.0]
    load = lambda p: torch.load(p, map_location="cpu", weights_only=True)
    old, new = load(net), load(noisy)

    def moved(s):
        ck = {**old}
        for part in ("model_state", "encoder_state"):
            ck[part] = {n: (t + s * (new[part][n].to(t.dtype) - t) if t.is_floating_point() else t) for n, t in old[part].items()}
        return network_of(ck, CPU)

    nets = [moved(0.0)] + [moved(s * x) for x in scales for s in (1.0, -1.0)]
    encoder, model = nets[0]
    records = game_records([games])
    names = sorted(records)
    drawn = [names[i] for i in np.random.default_rng(3).choice(len(names), sides, replace=False)]
    table = np.zeros((3, len(scales), len(H_EDGES) + 1, len(P_EDGES) + 1))
    rows, begun = [], time.time()
    for i, name in enumerate(drawn):
        got = positions_of(
            read_record(records[name]),
            dict(encoder.unit_type_to_id),
            dict(encoder.faction_to_id),
            game=name,
            unit_row_version=encoder.unit_row_version,
            near=model.turn_form,
        )
        ps = got.sides[1 + i % 2]
        turns = turns_of(ps, [0.0] * len(ps))
        mem = [m.initial_memory(64)[None] for _, m in nets]
        for t, turn in enumerate(turns):
            layout = layout_of([turn.rows], 64, closing=t + 1 < len(turns))
            index = turn_index(layout, CPU)
            n = len(turn.positions)
            of = [choices_of(p.masks) for p in turn.positions]
            ends = torch.tensor([len(c.actor_ok) - 1 for c in of])
            choices = stage_choices(of, layout.A_max, layout.H_max, CPU)
            lps = []
            for j, (e, m) in enumerate(nets):
                with torch.no_grad():
                    o, wrote = m.forward_turns(e.embed_staged(e.stage_raws(list(turn.rows.raws), device=CPU)), index, MemoryBatch(padded=mem[j], counts=[64]))
                    d, lp = whole_law(o.float32(), choices, ends)
                    lps.append(lp)
                    if wrote is not None:
                        mem[j] = wrote.float()
            total = np.bincount(d, np.exp(lps[0]), n)
            assert np.abs(total - 1).max() < 1e-4, total
            add = lambda x: np.bincount(d, x, n)
            p = np.exp(lps[0])
            H = add(-p * lps[0])
            top = np.full(n, 0.0)
            np.maximum.at(top, d, p)
            hb, pb = np.searchsorted(H_EDGES, H)[d], np.searchsorted(P_EDGES, lps[0])
            row = [np.full(n, i), np.full(n, t), H, add(p * p), top, np.array([x.logp for x in turn.positions])]
            for s in range(len(scales)):
                up, down = lps[1 + 2 * s], lps[2 + 2 * s]
                mean = (np.exp(up) + np.exp(down)) / 2
                y = (up - down) / 2
                np.add.at(table[0, s], (hb, pb), mean - p)
                np.add.at(table[2, s], (hb, pb), p * (y - add(p * y)[d]) ** 2)
                np.add.at(table[1, s], (hb, pb), p)
                row += [add(p * (lps[0] - up)), add(p * (lps[0] - down)), add(-np.exp(up) * up), add(-np.exp(down) * down), add(-mean * np.log(np.maximum(mean, 1e-300)))]
            rows.append(np.stack(row, 1))
        if i % 4 == 3 or i + 1 == sides:
            r = np.concatenate(rows)
            np.savez(out, rows=r, table=table, scales=np.array(scales), H_EDGES=H_EDGES, P_EDGES=P_EDGES)
            print(
                f"{i + 1} game-sides, {len(r)} decisions, {len(r) / (time.time() - begun):.1f} a second; H {r[:, 2].mean():.3f}; "
                + "; ".join(
                    f"scale {x}: KL {r[:, 6 + 5 * s].mean():.4f} {r[:, 7 + 5 * s].mean():.4f}, H {r[:, 8 + 5 * s].mean():.3f} {r[:, 9 + 5 * s].mean():.3f}, mean law {r[:, 10 + 5 * s].mean():.3f}"
                    for s, x in enumerate(scales)
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
