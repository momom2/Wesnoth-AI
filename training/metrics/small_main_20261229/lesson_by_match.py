"""Which lesson the small network's line takes, and how long its steps are, by the match along what the critic's rounds agree on
(docs/small_main_prereg_20261229.md, departure 11).

    python lesson_by_match.py [D [KL KL]]     D: the match's Elo, the network moved forward over the one moved back; KL: of each

The model is lambda_course.py's: a lesson pushes along the truth, of which it keeps a part, and along its estimate's error, which
stays. The match says how much of what the critic's rounds share is true, and so how large that error and the true signal are.
A round without the critic is a quarter shorter, so its lesson takes more steps in the same days.
"""
import sys

import numpy as np

PRICE, FADE, SHOWN = 182.0, 162.0, 0.9          # Elo a nat; the signal's fall by e, in Elo; the part of a first-order gain that games show
ROUND = 3950.0                                  # a round's gradient at λ 0.90 with the critic: its slope along its own step, Elo a root nat
SECONDS = {"critic": 970, "both": 730}          # a round of 1,000 games: play 270, critic 240, pass 440 with four products, the step and the rest 20
SHARED, ALONG, OVER_ONE = 122e3, 94.0, 3.0      # after the second long step: what the critic's rounds share; the slope of their sum; that over a single round's
DAYS = (1.3, 3, 7)
# keeps, the wrong part's square over the kept one's by the stored games, noise over the first (../critic_20261228/README.md)
LESSONS = {"critic 0.90": (.90, .27, 1.0), "critic 0.93": (.90, .19, 1.40), "critic 0.95": (.92, .15, 1.93), "critic 0.97": (.95, .12, 3.15),
           "both sides 0.90": (.77, .37, 1.10), "both sides 0.93": (.81, .22, 1.52), "both sides 0.95": (.84, .18, 2.08)}


def course(lesson: str, signal: float, wrong: float):
    """(Elo gained after each of DAYS, the KL of the first round's step)."""
    keeps, part, noise = LESSONS[lesson]
    length_of = ROUND * noise ** 0.5
    up = paid = aside = day = 0.0
    out, first = [], None
    while len(out) < len(DAYS):
        slope = signal ** 0.5 * np.exp(-up / FADE)
        own = SHOWN * keeps * slope ** 2 / length_of
        step = own / (2 * PRICE)
        first = first or step ** 2
        up, paid = up + own * step, paid + PRICE * step ** 2
        aside += step * ((wrong * part * signal) ** 0.5 * 0.92 - keeps * 2 * PRICE * aside) / length_of
        day += SECONDS[lesson.split()[0]] / 86400
        if day >= DAYS[len(out)]:
            out.append(up - paid - PRICE * aside ** 2)
    return out, first


def told(d: float, forward: float = 0.1, back: float = 0.1) -> None:
    slope = d / (forward ** 0.5 + back ** 0.5)
    q = slope / (SHOWN * ALONG)
    wrong = max(1 / (0.9 * q) - 1, 0.0) / LESSONS["critic 0.90"][1]
    runs = {k: course(k, q * SHARED / 0.9, wrong) for k in LESSONS}
    best = max(runs, key=lambda k: runs[k][0][1])
    along = min((slope / (2 * PRICE)) ** 2, 0.1)
    print(f"{d:+5.0f}: slope {slope:5.1f}, true {q:.2f}, wrong part {wrong:4.1f} times the stored games' | " +
          "  ".join(f"{k} {'/'.join(f'{x:.0f}' for x in g)} ({s:.4f})" for k, (g, s) in runs.items()) +
          f" | {best}; the step along: a KL of {along:.3f}, {slope * along ** 0.5 - PRICE * along:+.1f} Elo")


if __name__ == "__main__":
    print("the match | Elo after", DAYS, "days (the KL of a round's first step) | the best after", DAYS[1])
    for d in [float(sys.argv[1])] if len(sys.argv) in (2, 4) else range(10, 71, 5):
        told(d, *(float(x) for x in sys.argv[-2:] if len(sys.argv) > 2))
