"""Courses of the level under courses of the natural step's KL, by the survey's balance (algorithm.md, 5.2) in rounds of 256
games: Elo after 64 to 1,024 rounds from +190 (docs/design_constants.md, "The natural step's KL")."""
import math
K, E, X, P = 0.28, 81.0, 1.41, 1.83            # noise cost at rate 1e-5 and 128 games; Elo a factor e; the test's rate; lambda 0.95 over both
D = K * X * X                                  # Elo a round of 256 games at the test's own step
G = K * X * math.sqrt(2) * P                   # and what it gains at +195.1
KL1 = 0.0015                                   # the KL of one round's gradient at that step
print("noise costs %.3f Elo a round, %.0f a nat; gain at +195.1 %.3f; B = %.4f" % (D, D / KL1, G, E / 2 * KL1 / D))


def run(w, kl, start=190.0, rounds=(64, 128, 256, 512, 1024)):
    L, out = start, []
    for k in range(1, max(rounds) + 1):
        s = math.sqrt(kl(k, L, w) / KL1)
        L += G * w * s * math.exp(-(L - 195.1) / E) - D * s * s
        if k in rounds:
            out.append(round(L))
    return out


def best(k, L, w):
    return KL1 * (G * w * math.exp(-(L - 195.1) / E) / (2 * D)) ** 2


for w in (0.7, 1, 1.4, 2, 3):
    print("worth", w)
    for name, kl in (("best", best), ("0.0015 for good", lambda k, L, w: 0.0015), ("0.0025 for good", lambda k, L, w: 0.0025),
                     *((f"0.0025 until {n}", lambda k, L, w, n=n: 0.0025 * min(1, n / k)) for n in (22, 43, 86, 130))):
        print("   %-18s" % name, run(w, kl))
