# Does a wider network take up the part of the judge's advice that is true? (December 31, 2026)

The judge's word on where a unit goes and on what is recruited is about 0.6 true when it is followed board by board: a player that followed it there
gained +51 ± 9 Elo of the +84 promised (`../lesson_truth_20261230/README.md`, the like match), and the misses on 463,000 walks say 0.56 to 0.61
(`../judge_sight_20261231/README.md`). The small network cannot follow it board by board. One step of its weights along these two parts of the advice was
promised 115 Elo a root nat on games it was not made from, and a match gave 21 ± 14: 0.18 ± 0.12 of it.

**The reckoning.** How much of the advice a network can take up by one step was read from the lesson on every choice (this morning, not recorded until
now): the promise that two halves of 1,250 games share is 19,500 Elo² a nat for the small network and 34,000 for one twice as wide, where a player
that follows the advice on each board by itself would have some 90,000. So the small network takes up 22% of its square, the wide one 38%. If the whole is 0.58
true and the small network's share only 0.18, then what it cannot hold must be about 0.69 true. That makes sense: a network that has climbed for as long as the judge
promised it something is left with the judge's errors in all that it can represent, and what is still true lies in what it cannot. So a wider network
should gain more by one step, and most of it from the part that is new to it. By these numbers: 1.31 times the promise, and 0.39 of it true, which is 61
Elo a root nat. If the truth did not grow with the size it would be 28.

The wide network's one step so far, +1 ± 9 Elo in a match, does not answer this. It was made from the judge's word on every choice, fights, ends and
which unit moves among them, and these are not true (0.05 to 0.16); and its solver was noisy.

## The test (registered at 18:55 on December 31, before any of it was run)

- **The lesson:** the words of the present judge (the mean of its weights after 32,000 games, `long_20261231/a/avg_0.99.pt`) right after each of eight
  moves drawn from the like of the one played: other walks of the same unit, other recruits. Fights and ends weigh nothing. This is what the merged
  pass does (0.84.0). The games: 800 of `pi_0006` against itself, drawn so (`like_06`).
- **The network:** `pi_0006` grown to twice its width (47,766,843 numbers), which plays as `pi_0006` does.
- **The step:** the natural step of a KL of 0.05 a decision, solved for each half of the games by ten products over 32 game-sides each, twice the last
  time's, and added up.
- **The match:** the network moved 0.1 nats forward against itself moved 0.1 back, 1,600 games, both sampling; 0.63 root nats lie between them.
- **What decides,** by the slope the match tells (one error is about 14 Elo a root nat):
  - 45 or more (a match of +28): the larger size frees what is true. The small network takes the same step from the same words and games as a control,
    and the next line of self-play is played by the size that gains more an hour of the card.
  - Under 15 (a match of +10): it does not. No larger network starts its own games by this lesson before the judge is better, and the judge's long
    teaching comes first.
  - Between: the control is played, and the two decide together.
- *Forecast:* a match of +30 ± 12.
