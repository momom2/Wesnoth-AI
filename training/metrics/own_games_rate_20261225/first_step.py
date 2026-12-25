"""How much more the luck of a settled optimizer moves play than a fresh optimizer's first step does, at the same length
(the 1.5 of docs/own_games_rate_prereg_20261225.md). On made-up networks: each picks among 40 moves, and a round is 24
games of 50 random positions whose moves are pushed by the game's random result, so there is nothing to learn. The
network stands still, and only the walk that Adam would take is followed.

    python first_step.py > first_step.txt      (one thread, about two minutes)
"""
import torch

RATE, ROUNDS, SETTLED = 1e-4, 100, 1000


def ratio(width: int, layers: int, uneven: bool) -> None:
    torch.manual_seed(7)
    sizes = [48] + [width] * layers + [40]
    net = [torch.randn(a, b) / a ** 0.5 for a, b in zip(sizes, sizes[1:])]
    kinds = torch.randn(12, 48)

    def positions(n):
        return kinds[torch.randint(12, (n,))] * 0.8 + 0.6 * torch.randn(n, 48)

    def choices(x, weights):
        for w in weights[:-1]:
            x = torch.nn.functional.gelu(x @ w) * 1.6
        return torch.log_softmax(x @ weights[-1], -1)

    probe = positions(3000)
    stands = choices(probe, net)

    def moved(change):
        """The KL to the network moved by `change`, over the squared length of the move."""
        there = choices(probe, [w + d for w, d in zip(net, change)])
        return float((stands.exp() * (stands - there)).sum(-1).mean()) / sum(float((d ** 2).sum()) for d in change)

    def gradient():
        weights = [w.clone().requires_grad_() for w in net]
        logp = choices(positions(1200), weights)
        move = torch.multinomial(logp.detach().exp(), 1)[:, 0]
        result = torch.randn(24) * (torch.rand(24) ** 3 * 4 if uneven else 1)
        (logp[torch.arange(1200), move] * result.repeat_interleave(50)).sum().backward()
        return [w.grad for w in weights]

    mean, square, walk = ([torch.zeros_like(w) for w in net] for _ in range(3))
    first, settled = [], []
    for t in range(1, SETTLED + 5 * ROUNDS + 1):
        g = gradient()
        if t % ROUNDS == 0:
            first.append(moved([10 * RATE * x.sign() for x in g]))
        for m, v, w, x in zip(mean, square, walk, g):
            m.lerp_(x, 0.1)
            v.lerp_(x ** 2, 0.001)
            if t > SETTLED:
                w += RATE * m / (v / (1 - 0.999 ** t)).sqrt()
        if t > SETTLED and t % ROUNDS == 0:
            settled.append(moved(walk))
            for w in walk:
                w.zero_()
    print(f"{layers} layers of {width}, games' weights {'uneven' if uneven else 'even'}: "
          f"{sum(settled) / len(settled) / (sum(first) / len(first)):.2f}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(f"the KL that {ROUNDS} rounds of settled steps make, over a first step's, at the same length:")
    for case in ((64, 1, False), (256, 2, False), (256, 3, False), (256, 2, True), (512, 3, False)):
        ratio(*case)
