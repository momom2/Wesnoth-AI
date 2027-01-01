# A judge that sees what its side sees, and a player that asks it (registered 2027-01-01, 19:52)

The judge that weighs self-play's moves sees the whole board (`tools/critic.py`; user ruling 2026-10-19: what only training uses may).
This test teaches one that sees what the side to move sees and no more, and asks two things of it.

1. **Is it the better judge for the lesson?** What the judge of today says of a walk holds what the player could not know: the
   enemy behind the fog. On average over the boards that look alike to the player it is still right, but each word carries a part that the
   player can do nothing with. In the lesson that part is noise.
2. **How much stronger is a player that asks it before it moves?** On December 31 a player that let a judge choose where its unit
   walks, and which unit it recruits, beat the same network alone by 51 ± 9 Elo. That judge saw the whole board, which no real
   player may ask, and it had learned 32,000 games. Today's have learned more than 200,000.

**Whether such a player is ever used in play, or becomes the reference, is the user's to decide.** By their rulings of 2026-10-19 and
2026-10-21 nothing beside the network decides play. This test only measures what it would be worth.

## What is new in the code (branch `feature/judge-own-view`)

- `tools/critic.py --own-view` reads each board as the side to move sees it. Of a walk or a recruit it reads the board that the
  side *expects*: nothing hidden stands in the way or comes in sight. On eight stored games 2,382 of 2,578 walks led to the very board that was
  expected, in every field; the other 196 uncovered a unit.
- `--taught-by FOLDER` teaches it by the words that the whole-board judge left on the same games, each moment's own word first, and with
  `--lam 0` by that word alone. So it learns what such boards are worth on average, by a reader that sees what it cannot. Its own later words
  would teach it less: the other side's do not know what this side knows.
- `training/metrics/own_view_judge_20270101/advised.py` plays the match. Its judge reads a sequence that begins at the present board.
  On eight games that told moves of one unit apart as reading along the whole turn does (correlation 0.97; 0.995 for recruits).

## The test

1. **Teaching.** From the long-taught judge (`whole`) with its optimizer's state, on 14 of the sets that it learned last: six matches between
   small networks and the eight rounds of `small_like`, 13,600 games. A third of the moments, the same at which `whole` read them
   before it learned from them; `--turned-lr 3e-4`. Some 15 to 20 minutes.
2. **Exam.** `like06`, `j01` and `j02`, 5,600 games that neither judge has learned from, with the moves drawn beside, each board as it lies, as
   `whole` reads them. The number is what a judge tells of them at λ = 0.99 (`results_told.py`), walks and recruits together. Some 11 minutes.
3. **Match.** The newest network of `small_judged` with this judge's advice against itself alone, both drawing their moves, 1,600 games on the
   seeds of December 31's match (842,000 on), by the same rule: of the eight likeliest walks of the drawn unit, or recruits, and
   the drawn one, each is taken with a chance of its share of the law times exp(half its word / 0.005). The judge reads from both ends. Some 20 minutes.

## What decides

- **The lesson.** Let r be what this judge tells over what `whole` tells. What `whole` tells counts hidden units too, so a smaller number may be
  worth more to the player. *r of 0.7 or more:* both judges' lessons are then computed on the same 2,400 games by halves, and the one whose halves agree
  more, for its own noise, teaches the line. *Under 0.7:* the lesson stays as it is.
- **The player.** *+60 Elo or more:* it is told to the user as a choice, with the time that it takes a move, and a second match is played at the
  reference's decode. *+30 to +60:* told, no second match. *Under +30:* out, and the reason is looked for.

I expect r = 0.85 ± 0.1, and a match of +90 ± 30.

**Departure 1 (20:08, before any of the three jobs ran): the forecast of the match.** Stored games can tell what such a rule is worth without playing
(`training/metrics/lesson_truth_20261230/README.md`, "What following a judge is worth, from stored games"). For `more_turned`, whose words come from the
whole board, this rule is worth some +45 Elo on the line's newest games. So I expect **+50 ± 15**, not +90 ± 30. The rule and the bars stay as they
are. The exam's words give the same reckoning for this judge before the match is played.

## Results

None yet.
