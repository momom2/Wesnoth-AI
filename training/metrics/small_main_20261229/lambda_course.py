"""When self-play's λ should rise, by a model of the small network's line (README.md here, "λ over the days").

    python lambda_course.py

A lesson pushes along the true gradient (what it "keeps") and along a wrong direction, the estimate's error, which does not
fade while the network learns. A round's step has the length that is best for its slope and the price of noise. What has been
moved along the wrong direction costs that price too, and meets a slope back. All in Elo and root nats.
"""
import numpy as np

PRICE, FADE, SHOWN = 182.0, 162.0, 0.9          # Elo a nat of noise; the slope's fall by e, in Elo; the part of a first-order gain that games show
SLOPE, FIRST = 300.0, 20.0                      # the true gradient, Elo a root nat; along a round's own step (500 games, λ 0.95 over both sides' estimates)
ROUND, SECONDS = (1.05 * 0.48 / 2) ** 0.5, 970  # today's round against that one: root noise (1,000 games, the draw, the critic at 0.90); its time
# λ over the mean with the critic's estimates: keeps, the wrong part's square over the kept one's, noise over λ 0.90's
# (../critic_20261228/credit_by_event.py; "fade": changes over later fights count half)
LESSONS = {0.90: (.90, .27, 1.0), 0.93: (.90, .19, 1.40), 0.95: (.92, .15, 1.93), 0.97: (.95, .12, 3.15), 0.99: (1.08, .06, 8.47),
           "0.95 fade": (.97, .22, 1.43), "0.97 fade": (1.03, .12, 2.28)}
DAYS = (1.3, 3, 7, 14)
PLANS = {"0.90 all along": [(99, .90)], "0.93 all along": [(99, .93)], "0.95 all along": [(99, .95)], "0.97 all along": [(99, .97)],
         "0.90 to day 0.3, then 0.93": [(.3, .90), (99, .93)], "0.90 to day 0.3, then 0.95": [(.3, .90), (99, .95)],
         "0.90 to day 1, then 0.95": [(1, .90), (99, .95)], "0.90 to day 2, then 0.95": [(2, .90), (99, .95)],
         "0.90 to day 0.3, 0.93 to day 1.5, 0.95 to day 4, then 0.97": [(.3, .90), (1.5, .93), (4, .95), (99, .97)],
         "0.90 to day 0.3, then 0.95, fights fading": [(.3, .90), (99, "0.95 fade")],
         "0.90 to day 0.3, then 0.97, fights fading": [(.3, .90), (99, "0.97 fade")]}


def gained(plan, wrong: float):
    """Elo over the start after each of DAYS, the wrong part's square `wrong` times what was read."""
    day, up, paid, aside, out = 0.0, 0.0, 0.0, 0.0, []
    while len(out) < len(DAYS):
        keeps, part, noise = LESSONS[next(lesson for until, lesson in plan if day < until)]
        spread = 0.84 * SLOPE ** 2 / FIRST * ROUND * noise ** 0.5       # the root of a round's noise
        slope = SLOPE * np.exp(-up / FADE)
        own = SHOWN * keeps * slope ** 2 / spread
        length = own / (2 * PRICE)
        up, paid = up + own * length, paid + PRICE * length ** 2
        aside += length * ((wrong * part) ** 0.5 * 0.92 * SLOPE - keeps * 2 * PRICE * aside) / spread
        day += SECONDS / 86400
        if day >= DAYS[len(out)]:
            out.append(up - paid - PRICE * aside ** 2)
    return out


if __name__ == "__main__":
    print("Elo gained after", DAYS, "days, with half of the wrong part read | as read | twice | four times")
    for name, plan in PLANS.items():
        print(f"{name:60s}", " | ".join(" ".join(f"{x:4.0f}" for x in gained(plan, w)) for w in (.5, 1, 2, 4)))
