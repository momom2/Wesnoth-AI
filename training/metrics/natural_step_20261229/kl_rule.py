"""The best KL of a natural step now, by the price of noise c: a round gains a sqrt(KL) - c KL Elo.

a comes from the running test's own gradients (after.py): Adam's displacement from round 16 to 24, of a KL of 0.0061, reads
+8.7 Elo along the gradients of rounds 25 to 30, its first-order gain less 2 c 0.0061; a round's gradient has a KL of 0.0015
under Adam. The natural step is worth so many times Adam's first order at the same KL, and a share of that order is real.
"""
CASES = ((1.2, 0.33), (1.5, 0.5), (2.0, 0.5), (3.2, 0.5), (3.2, 0.75))        # worth, share
KLS = (0.0025, 0.005, 0.01, 0.02)

if __name__ == "__main__":
    print("price | Adam's a | worth x share: a, best KL; Elo in 32 rounds at KL " + " ".join(map(str, KLS)))
    for c in (50, 81, 120, 160, 200, 250, 300, 371, 450):
        adam = (8.73 + 2 * c * 0.0061) / 8 / 0.0015 ** 0.5
        told = []
        for worth, share in CASES:
            a = adam * worth * share
            told.append(f"{worth} x {share}: {a:.0f}, {(a / (2 * c)) ** 2:.4f}; " + " ".join(f"{32 * (a * k ** 0.5 - c * k):+.0f}" for k in KLS))
        print(f"{c} | {adam:.0f} | " + " | ".join(told))
