"""Verifier's check (v3) of lv_adam_walk.py's references for D1/D2: the walk
of 1,000 Adam updates when the run's r = 0.18 (below 0.229) comes from
mechanisms other than cancellation: v lagging a falling gradient scale, and
coordinates that never get a gradient. Plain numpy, no torch, no repo import.
Adam betas (0.9, 0.999), eps 0, bias-corrected, as lv_adam_walk.py."""
import numpy as np

B1, B2 = 0.9, 0.999
N, BURN, T = 2000, 2500, 1000
LR = 1e-4
NP = 159_959_355
OBS_STEP = 0.2292          # mean update_norm over steps 3,926-4,925 (v1_curves.txt [E])


def walk(decay_per_1000=0.0, dead=0.0, anti=0.0, seed=0):
    rng = np.random.default_rng(seed)
    m = np.zeros(N)
    v = np.zeros(N)
    live = np.ones(N)
    live[: int(dead * N)] = 0.0
    prev = rng.standard_normal(N)
    total = np.zeros(N)
    theta = np.zeros(N)
    avg = np.zeros(N)
    r2 = []
    for t in range(1, BURN + T + 1):
        z = rng.standard_normal(N)
        e = (z - anti * prev) / np.sqrt(1 + anti * anti) if anti else z
        prev = z
        scale = np.exp(-0.5 * decay_per_1000 * t / 1000.0)   # variance falls by exp(-decay) per 1,000 steps
        g = live * scale * e
        m = B1 * m + (1 - B1) * g
        v = B2 * v + (1 - B2) * g * g
        u = (m / (1 - B1 ** t)) / np.sqrt(v / (1 - B2 ** t) + 1e-300)
        u[live == 0] = 0.0
        if t > BURN:
            total += u
            theta -= u
            avg = 0.99 * avg + 0.01 * theta
            r2.append(np.mean(u * u))
    r = float(np.sqrt(np.mean(r2)))
    d = float(np.linalg.norm(total) / np.sqrt(N * T))
    x = float(np.linalg.norm(theta - avg) / np.sqrt(N))
    return r, d, x


print("case                         r      D/naive  D at sim's r   D at the run's step norm  X(0.99 avg) at run's step")
for name, kw in [("gauss", {}),
                 ("v lag (var -25%/1000)", {"decay_per_1000": 0.29}),
                 ("8% dead", {"dead": 0.08}),
                 ("v lag + 8% dead", {"decay_per_1000": 0.29, "dead": 0.08}),
                 ("anti 0.2", {"anti": 0.2}),
                 ("anti 0.35", {"anti": 0.35})]:
    r, d, x = walk(**kw)
    sim_D = LR * np.sqrt(NP * T) * d
    ratio = d / r
    run_D = np.sqrt(T) * OBS_STEP * ratio            # the same ratio at the run's logged step norm
    run_X = OBS_STEP * x / r                          # X scaled from the sim's step to the run's
    print(f"{name:28s} {r:.3f}  {ratio:7.2f}  {sim_D:12.1f}  {run_D:22.1f}  {run_X:12.1f}")
print(f"naive sqrt(1000) x {OBS_STEP} = {np.sqrt(1000) * OBS_STEP:.1f}; steady drift 1000 x {OBS_STEP} = {1000 * OBS_STEP:.0f}")
