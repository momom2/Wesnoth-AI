"""What a share of the value's lesson let into the shared layers would do to Adam's steps, weight by weight, from
grad_probe.py's sample (every 40th weight): the lesson's share of a step, what is left of the moves' pace, how fast
the lesson itself is learnt, and how long the steps stay larger than today's after it is let in at once.

Adam divides each weight's push by the root of its second moment. Those are read here from the game-sides
themselves, leaning on the tensor's mean by two game-sides' weight; a game-side's push is read against the others'.

The lesson's squared push is taken 1, 2 and 4 times as large against the moves' as on these game-sides. 2: the run's
game-sides are twice as long, and more decisions wash out the moves' noise and not a lasting error of the estimate.
4: a step also pools four game-sides, with the same effect.

    python push_sizes.py grads_6000.npz
"""

import ctypes
import sys

import numpy as np

REPO = "C:/Users/momom2/Desktop/perso/projects/wesnoth_ai"
SMALL = "C:/Users/momom2/wesnoth_runs/simple_loop/round_1024/pi.pt"
SHARES = (1, 0.5, 0.25, 0.1, 0.05)
AFTER = (5, 20, 100, 300, 1000)


def shared_sizes():
    """The number of weights of each shared tensor of the larger network, in grad_probe.py's order."""
    sys.path[:0] = [REPO, REPO + "/tools"]
    import torch

    from tools.sequence_setup import build_modules
    from wesnoth_ai.checkpoint_structure import saved_structure
    from wesnoth_ai.param_groups import named_model_parameters

    torch.set_num_threads(1)
    src = torch.load(SMALL, map_location="cpu", weights_only=True)
    with torch.device("meta"):
        encoder, model = build_modules(
            src["unit_type_to_id"], src["faction_to_id"], torch.device("meta"),
            {"d_model": 1024, "num_layers": 12, "num_heads": 16, "d_ff": 4096}, unit_row_version=3,
            weapon_target=saved_structure(src)["weapon_target"], attention_distance=True)
    return np.array([p.numel() for n, p in named_model_parameters(model, encoder)
                     if n.startswith(("encoder.", "model.encoder."))], float)


def main():
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    d = np.load(sys.argv[1])
    full = shared_sizes()
    drawn = np.maximum(1, full // 40).astype(int)
    first = np.concatenate([[0], np.cumsum(drawn)])[:-1]
    stands = np.repeat(full / drawn, drawn)                      # the weights a drawn one stands for
    sq = {k: d[k].astype(np.float32) ** 2 for k in ("moves", "result", "odds")}
    n = len(d["meta"])
    assert sq["moves"].shape[1] == drawn.sum()

    def second(k, sides):
        m = sq[k][sides].mean(0, dtype=np.float64)
        tensor = np.repeat(np.add.reduceat(m, first) / drawn, drawn)
        return (len(sides) * m + 2 * tensor) / (len(sides) + 2)

    def later(x):
        """The root of the steps' summed squares against today's, `AFTER` steps on, for a lesson whose squared push
        is x times the moves' in each tensor: Adam's first moment takes it in at 0.9, its second at 0.999."""
        m, v, out = np.zeros_like(x), np.ones_like(x), []
        for k in range(1, AFTER[-1] + 1):
            m, v = 0.81 * m + 0.01 * x, 0.999 * v + 0.001 * (1 + x)
            if k in AFTER:
                out.append(((full * (0.01 / 0.19 + m) / v).sum() / (full * 0.01 / 0.19).sum()) ** 0.5)
        return out

    tensors = {k: np.add.reduceat(sq[k].mean(0, dtype=np.float64), first) / drawn for k in sq}
    print(f"{n} game-sides; the steps' size against today's is read {', '.join(map(str, AFTER))} steps after")
    for k in ("odds", "result"):
        for times in (1, 2, 4):
            got = {w: np.zeros(4) for w in SHARES}
            for i in range(n):
                rest = [j for j in range(n) if j != i]
                a, b = second("moves", rest), times * second(k, rest)
                gm, gv = stands * sq["moves"][i], times * stands * sq[k][i]
                today, whole = (gm / np.sqrt(a)).sum(), (gv / np.sqrt(a + b)).sum()
                for w in SHARES:
                    v = a + w * w * b
                    got[w] += [(w * w * gv / v).sum(), (gm / v).sum(), (gm / np.sqrt(v)).sum() / today / n,
                               w * (gv / np.sqrt(v)).sum() / whole / n]
            print(f"{k}, its squared push taken {times} times")
            for w, x in got.items():
                sizes = later(w * w * times * tensors[k] / tensors["moves"])
                print(f"   share {w:4}: {x[0] / (x[0] + x[1]):4.0%} of a step; the moves' pace {x[2]:.2f}; the lesson's"
                      f" pace against share 1 {x[3]:.2f}; steps " + ", ".join(f"{s:.2f}" for s in sizes))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
