"""How far Adam's weights travel in 1,000 steps on pure noise (levers.md, D1 and D2).

Plain numpy, no torch. Adam with the teaching's betas (0.9, 0.999), eps 0,
bias-corrected, on a gradient that is noise with or without a small constant
part. Reports, in units of lr:
  r      the rms update per coordinate (the logs' update_norm / (lr sqrt N));
  D      the norm of the summed 1,000 updates / sqrt(N T);
  naive  sqrt(T) x one step's norm / sqrt(N T) = r: the "independent steps" null;
  X      the distance from the weights to their 0.99 average after 1,000
         updates (steady state), / sqrt(N).
The teaching's numbers: lr 1e-4, N = 159,959,355, T = 1,000, so lr sqrt(N T)
is 40.0, lr sqrt(N) is 1.265, and the logged step norm 0.228 gives a naive
walk of 7.2.

Note added after verification (2026-12-19; docstring only, the output is
unchanged): the "at the run's scale" columns use the run's lr with the
simulation's own r, so their step norm is r x 1.265 (0.29 for Gaussian
noise), not the run's logged 0.229 (r = 0.18). At the run's step norm the
distance is D/naive x sqrt(1,000) x 0.229 = D/naive x 7.25: about 32 for
Gaussian noise and 44 / 96 / 152 for f = 0.001 / 0.01 / 0.04. X scales the
same way (about 6.7 for noise). See levers.md, D1 and D2, and v3_walk.txt.
"""
import numpy as np

B1, B2 = 0.9, 0.999
DECAY = 0.99
N, BURN, T = 2000, 2500, 1000
LR_SQRT_NT = 1e-4 * np.sqrt(159_959_355 * 1000)  # 40.0
LR_SQRT_N = 1e-4 * np.sqrt(159_959_355)  # 1.265


def walk(kind, f=0.0, seed=0):
    rng = np.random.default_rng(seed)
    m = np.zeros(N)
    v = np.zeros(N)
    mu = np.sqrt(f) * np.ones(N)  # a constant part with mu^2 = f (noise var 1)
    prev = rng.standard_normal(N)
    theta = np.zeros(N)
    avg = np.zeros(N)
    total = np.zeros(N)
    r2 = []
    for t in range(1, BURN + T + 1):
        if kind == "gauss":
            e = rng.standard_normal(N)
        elif kind == "t3":
            e = rng.standard_t(3, N) / np.sqrt(3.0)  # unit variance
        elif kind == "anti":
            z = rng.standard_normal(N)
            e = (z - 0.6 * prev) / np.sqrt(1 + 0.36)  # lag-1 corr -0.44
            prev = z
        g = mu + e
        m = B1 * m + (1 - B1) * g
        v = B2 * v + (1 - B2) * g * g
        mh = m / (1 - B1 ** t)
        vh = v / (1 - B2 ** t)
        u = mh / np.sqrt(vh)
        if t > BURN:
            total += u
            theta -= u
            avg = DECAY * avg + (1 - DECAY) * theta
            r2.append(np.mean(u * u))
    r = float(np.sqrt(np.mean(r2)))
    d = float(np.linalg.norm(total) / np.sqrt(N * T))
    x = float(np.linalg.norm(theta - avg) / np.sqrt(N))
    return r, d, x


print("kind   f      r (rms step)  D/(lr sqrt(NT))  D/naive  | at the run's scale: D   naive   X (to the 0.99 average)")
for kind, f in [("gauss", 0.0), ("t3", 0.0), ("anti", 0.0),
                ("gauss", 0.001), ("gauss", 0.01), ("gauss", 0.04)]:
    r, d, x = walk(kind, f)
    print(f"{kind:6s} {f:<6} {r:12.3f}  {d:15.3f}  {d / r:7.2f}  |  {LR_SQRT_NT * d:20.1f}  {LR_SQRT_NT * r:6.1f}  {LR_SQRT_N * x:8.1f}")
print("pure drift (every step one way, norm 0.228): D = 1,000 x 0.228 = 228; "
      "X = 99 steps of mean age x 0.228 = 22.6")
