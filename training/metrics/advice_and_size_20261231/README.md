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

## The wide network: +42 ± 9 Elo (20:36 on December 31)

- **The match:** 896 to 704 for the network moved forward against the one moved back. The bar was +28, the forecast +30 ± 12.
- **What was promised:** the step made from one half of the games promises 122 Elo a root nat by the other half's games, the other one 136; by their own games
  they promise 326 and 339. So the square of the advice within this network's reach is some 43,000 Elo² a nat, and the whole step promises some 155 a root nat on games it
  was not made from. Asked for a KL of 0.05 it has 0.063 on other games of the network, so 0.71 root nats lie between the two players: a promise of 110 Elo.
- **0.38 ± 0.08 of it came true.** The reckoning above says 0.39, and 61 Elo a root nat asked; the match says 66 ± 14.
- *The pass:* 1,600 game-sides in 19 minutes, 303 decisions a second; each half's solution 8 minutes; 24% of the rows went back.

By the rule the larger size frees what is true. The small network takes the same step from the same words and games now, as the control: with this
judge and this lesson, which are both better than those of its own step this afternoon (+13 ± 9).

## The small network: +61 ± 9 Elo (21:19 on December 31). Size is not what frees the truth

- **The match:** 940 to 660 for the small network moved forward against itself moved back.
- **What was promised:** by the other half's games the two halves' steps promise 133 and 151 Elo a root nat, by their own 367 and 369. So the square of the advice within the small
  network's reach is some 52,000 Elo² a nat, no less than the wide one's 43,000. The whole step promises 171 a root nat on games it was not made from. Its KL is 0.058 where 0.05
  was asked, so 0.68 root nats lie between the two players: a promise of 117 Elo.
- **0.53 ± 0.08 of it came true:** 90 ± 13 Elo a root nat of the way really moved, where the wide network has 59 ± 12.
- *The pass* took 5.8 minutes for the 1,600 game-sides, and each half's solution 4.

**So the reckoning at the top of this page is wrong,** in both its parts. The small network is not full: of this lesson it takes up as much as the wide one, and what it takes up is at least as true. The two shares, 22%
and 38%, were read from another lesson (the judge's completed word on every choice) with a noisier solver.

What differs from this afternoon's step of the same network, which kept 0.18 ± 0.12 of its promise (+13 ± 9), is the judge, which has learned from 32,000 games more and is the mean of
its weights, and the draws, all eight from the like of the move played. This test cannot tell which of the two brought it.

**What follows, by the rule:** the next line of self-play is played by the size that gains more an hour of the card. From the 900 game-sides of a round of 500 games the small network's step should gain some 77 Elo a root
nat and the wide one's 51, so at best 10.8 and 4.7 Elo a round, in some 11 and 19 minutes: **the small network** (`../../../docs/small_like_prereg_20261231.md`). A wider one can be grown from it whenever it stops.
