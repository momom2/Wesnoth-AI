"""The rule that halves self-play's rate (docs/own_games_rate_prereg_20261225.md): how often it fires, and the Elo it
leaves, by draws.

A round at r times the best rate gains G * r * (2 - r) Elo. A match every 16 rounds, its error 13 Elo. When the
straight line through the last matches at a rate does not rise, the rate is halved and the count of matches begins
again. One table per case, the forms of the rule side by side. Then the registered form alone: how soon it fires a second
time in a loop that has not yet read as training its network (the larger network's registration, item 25).

The loop's own kill criterion (two matches in a row more than three standard errors below the first) is left out. It ends
a loop begun at four times its best rate by round 160, so the second firing of that row never comes.
"""
import numpy as np

ERROR, EVERY, DRAWS = 13.0, 16, 20000
FORMS = {                                       # matches at this rate so far -> how many the line goes through (0: none)
    "never": lambda n: 0,
    "the last 11, as registered": lambda n: 11 if n >= 11 else 0,
    "the last 11 to 16": lambda n: min(n, 16) if n >= 11 else 0,
}
CASES = {                                       # Elo a round at the best rate, and how far up the lessons are used up
    "0.13 Elo a round at the best rate, for good": (0.13, None),
    "0.13 at first, the lessons used up 80 Elo above the start": (0.13, 80.0),
    "0.26 Elo a round at the best rate, for good": (0.26, None),
}


def slopes(y: np.ndarray) -> np.ndarray:
    x = np.arange(y.shape[1]) - (y.shape[1] - 1) / 2
    return y @ x / (x ** 2).sum()


def run(form, ratios: np.ndarray, gain: float, top, rounds: int, rng):
    """(Elo gained, times halved, the round at which the rule fired a second time with no line through the last twenty
    matches risen by more than three of its errors until then), one of each a draw."""
    n = len(ratios)
    r, elo, since, halved, second = ratios.copy(), np.zeros(n), np.zeros(n, int), np.zeros(n, int), np.full(n, np.inf)
    trains, error = np.zeros(n, bool), ERROR / np.sqrt(((np.arange(20) - 9.5) ** 2).sum())
    read = np.zeros((n, rounds // EVERY + 1))
    for k in range(read.shape[1]):
        if k:
            lessons = gain if top is None else gain * np.clip(1 - elo / top, 0, None)
            elo = elo + EVERY * (2 * lessons * r - gain * r ** 2)       # the luck's cost does not fade
        read[:, k] = elo + rng.normal(0, ERROR, n)
        if k >= 19:
            trains |= slopes(read[:, k - 19:k + 1]) > 3 * error
        held = k - since + 1
        for count in np.unique(held):
            if form(count):
                at = np.where(held == count)[0]
                fires = at[slopes(read[at, k - form(count) + 1:k + 1]) <= 0]
                r[fires] /= 2
                halved[fires] += 1
                second[fires[(halved[fires] == 2) & ~trains[fires]]] = k * EVERY
                since[fires] = k                                        # this match is the first at the new rate
    return elo, halved, second


def main() -> None:
    for case, (gain, top) in CASES.items():
        print(f"\n{case}")
        for name, form in FORMS.items():
            rng = np.random.default_rng(1)
            unsure = np.exp(rng.normal(0, 0.5, DRAWS))                  # the rate is off by a factor of 1.6, one sd
            after = [run(form, unsure, gain, top, rounds, rng)[0].mean() for rounds in (480, 960)]
            wrong = [(run(form, np.ones(DRAWS), gain, top, rounds, rng)[1] > 0).mean() for rounds in (160, 320, 480)]
            caught = [(run(form, np.full(DRAWS, 2.0), gain, top, rounds, rng)[1] > 0).mean() for rounds in (160, 320)]
            print(f"  {name:28s} Elo after 480 and 960 rounds {after[0]:6.1f} {after[1]:6.1f} | at the best rate, halved "
                  f"within 160, 320, 480 rounds {wrong[0]:.2f} {wrong[1]:.2f} {wrong[2]:.2f} | at twice it, within 160, "
                  f"320 {caught[0]:.2f} {caught[1]:.2f}")
    for matches in (11, 16, 20):
        x = np.arange(matches) - (matches - 1) / 2
        error = ERROR / EVERY / np.sqrt((x ** 2).sum())
        print(f"\n{matches} matches ({(matches - 1) * EVERY} rounds): the line's error {error:.3f} Elo a round; 0.13 is "
              f"{0.13 / error:.1f} of them", end="")
    print("\n\nthe last 11 to 16, fired a second time before the loop has read as training, by round 320, 480, 576:")
    for name, ratio, gain, top in (("0.13 Elo a round", 1.0, 0.13, None), ("0.10", 1.0, 0.10, None), ("0.05", 1.0, 0.05, None),
                                   ("0.13 at first, used up 80 Elo above the start", 1.0, 0.13, 80.0),
                                   ("0.13 at the best rate, begun at twice it", 2.0, 0.13, None),
                                   ("the same, begun at four times it", 4.0, 0.13, None), ("no gain at any rate", 1.0, 0.0, None)):
        second = run(FORMS["the last 11 to 16"], np.full(DRAWS, ratio), gain, top, 576, np.random.default_rng(1))[2]
        print(f"  {name:46s} " + " ".join(f"{(second <= rounds).mean():.3f}" for rounds in (320, 480, 576)))


if __name__ == "__main__":
    main()
