# Taking the luck of later moves out of a move's credit

Written on 2026-12-28 before the run.

Self-play credits a move with how the win estimate changes after it, each later change for less
than the one before (λ). Even with a perfect estimate those later changes are mostly luck: which
moves were drawn later on, by either side, and the dice. A 2026 preprint on self-play in card
games makes this point and removes the first kind (arXiv 2605.19235, "GAE falls short in
imperfect-information self-play", read in an agent's summary): the critic scores every legal
action, and a later decision then counts by its result less the score of the action taken. The
same idea is older for measuring players' strength (AIVAT, arXiv 1612.06915).

For a score q(s, a) of any kind, and π the law the move was drawn from,

    c = q(s, a) − Σ_a' π(a' | s) q(s, a')

has mean zero over the draw. Taken off every *later* decision's change, it leaves the mean of the
lesson as it was, whatever q is. The better q foresees the changes, the more of their noise goes.
A move rolls no dice, so what a move does to the estimate can be foreseen in principle; nobody has
tried it here. (The critics of 2026-10-09 were to rank the moves of one position and could not.
This asks less: a poor score takes off little and costs nothing but its time.)

**Where the noise lies** (stored games of rounds 1009 to 1040, the mean of both sides' estimates,
λ 0.95): 12% of a credit's squares are the decision's own change, 10% later attacks, 18% later
moves, 1% later recruits, 59% the changes from one own turn to the next. That last part is the
enemy's whole turn seen at once, plus the enemy's estimate catching up with one's own turn. A
critic that sees the whole board changes at each decision instead, so this test takes the critic's
estimates (`../critic_20261228`).

The policy's own log probability is no such score: centred, it explains less than 0.1% of the
changes of the estimate, for every kind of move.

## The test

`foresight.py` on the 1,326 games of rounds 1028 to 1040 whose whole laws are on disk (round
1040's network's, close to those the moves were drawn from), 64 games held out with both sides:

1. **The scores alone learn:** heads in the form of the policy's, on the frozen trunk of the player
   (`near5/pi_ema.pt`), from the board as the player sees it. This is what self-play could have
   almost for free: the server would send the scores with the moves' probabilities.
2. **The whole network learns** (`--whole`), only if the first reads between the bars.

**What is read:** the mean square of the credits at λ 0.95 on the held-out games with the later c's
taken off, as a share of what it was ("credit left"), and the share of the squared changes left by
kind of decision.

**What it decides.** By the survey's reckoning the time a given progress takes goes as the noise.

- Credit left at 0.70 or less with the scores alone: built into self-play's lesson, then games
  decide.
- Between 0.70 and 0.85: the whole network is taught, to see what a network of its own could
  bring; at 0.60 or less that is weighed against its time.
- Over 0.85: dropped.

**My forecast:** 0.80 with the scores alone, 0.65 with the whole network.

## Checked before the run

On the processor: the credit equals self-play's (`lambda_weights`) and the credit less the later
c's equals the sum by hand; the mean of c over every legal action of a decision is zero to 1e-4
(the laws are kept in half precision); the program runs from end to end on four games.

## Results

(none yet)
