# A light player makes the judge's games

Registered on January 1, 2027, at 18:29, before the light network is taught and before any of its games.

## Why

- What the judge tells of a move's worth grows with the games it has learned from: what it tells, squared, goes about as the number of games to the power 0.71 (`training/metrics/lesson_truth_20261230/README.md`). By the working theory that truth is what bounds a line's gain.
- The stored games run out: tonight the judge has learned from all 199,200 of them once, and a second sweep over them takes some two hours more. From then on every game that it learns from must be played first, and the play costs four times as much of the card as the learning (0.25 s a game for 0.06).
- A game for the judge alone need not be a game of the present player. The simple loop's first 464 rounds were played by networks up to 200 Elo weaker than today's, and 59,392 of those games taught the judge about as much as its law promises (+0.92 ± 0.41 thousandths told at λ 0.99).
- A much smaller network plays much faster. So it may make the judge's games. AlphaGo used a small fast policy beside its strong one in the same spirit, for its rollouts ([Silver et al. 2016](https://www.nature.com/articles/nature16961)). Here the light player decides nothing in the play of the network that is trained; it makes material for a part that only the training uses.

How fast lighter networks answer on this card (18:13 to 18:17, `training/metrics/turn_speed_20261228/bench_serve.py`, decisions a second with 32 and 64 decisions a batch):

| network | parameters | 32 a batch | 64 a batch |
|---|---|---|---|
| the small network | 15.8M | 2,305 | 2,396 |
| four of its eight layers | some 8M | 3,765 | 3,879 |
| three of its layers | some 6M | 4,460 | 4,587 |
| 256 wide, four layers | 3.2M | 4,983 | 5,566 |
| **128 wide, four layers** | 1.0M | 5,677 | 8,671 |

The play's processor side can ask for some 8,000 decisions a second at most, so a network lighter than the last would gain nothing.

## The test

1. **The light network:** 128 wide, four layers, four heads, 512 hidden neurons, fresh weights, in the turn form of the small network. It learns the whole laws and the win estimate of `small_judged`'s network after round 1 from the 4,000 stored games of `small_like` (`tools/pg_teach.py`, Adam at 1e-3, 1,200 steps of four game-sides or 16 minutes).
2. **Its level:** 800 games against the small network, both sampling. Nothing is decided by it.
3. **Its games:** 21,000 against itself, ended once they are decided but for a tenth of them, as in the lines. Their seconds a game are read.
4. **The judge:** it starts where the control started (`soap_on`, 32,000 games) and learns the 21,000 light games with the control's settings (a third of the readings, the map near units, λ 0.95).
5. **The exam:** the ten test sets, 7,200 games of today's network, which no judge in the comparison has learned from. The number is what a judge tells of walks and recruits at λ 0.99, with the fights' luck left out.

## What decides

The share r = (light - start) / (control - start), all three told of the same games. The control learned 21,000 games of the last lines' players.

A new game of the present player costs 0.25 s of play and 0.06 of learning, one of the light player some 0.08 and 0.06 by the speeds above. So the light player pays from a share of about 0.45 on.

- **r of 0.6 or more**, and the results alone (λ 1) not against it by two of their errors: once the stored games have had their second sweep, the judge's further games come from a light player, in the hours that no line uses.
- **0.3 to 0.6:** they teach, but hardly more cheaply. Four of the small network's own layers, which play more like it, may be tried once.
- **Under 0.3:** out.

*Expected:* 0.8 ± 0.25. The exam's own error on r is about 0.2, so a share near 0.6 stays open and is then read again with the next 21,000 games.

**Departure 1 (January 1, 18:59), before any game of it: the light network is three of the small network's own layers.** Fresh weights learn the laws too slowly: after 530 steps in nine minutes the 128-wide network stood 3.0 nats a decision from its teacher, where it had begun at 4.5, and would have needed hours. A network of the small one's first, fifth and last layer is taught in its place (Adam at 3e-4, 1,000 steps or 18 minutes). On this card it answers 4,460 to 4,587 decisions a second, 1.9 times as many as the small network. That is hardly less than the 128-wide one could have given: the play's processor side binds at some 5,000 to 6,000. A game should then cost some 0.13 s of play, and the light player pays from a share of about 0.6 on, **so the bar for taking it rises from 0.6 to 0.7**.

## Result
