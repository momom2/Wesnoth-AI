# The small network's next line: the same lesson in cheaper rounds (registered 2026-12-30)

**Status: registered before its first game; the length of its steps was set at 18:50 on December 30 by the rule below. It starts that evening from round 48 of `small_fifth`.**

The small network goes on learning from its own games (`board_turn_prereg_20261229.md`, "The same weights in the old view") as long as a day of it brings more than the larger network's start would lose by
waiting. This line does not change what a game is meant to teach. It changes what a round costs:

| | the line before | this one | what it saves |
|---|---|---|---|
| the network | 1,536 hidden neurons in every layer | those that are ever on, about 62% of them (`tools/narrow_network.py`) | the pass 1.16 and the server 1.14 times as fast |
| the learning pass's way back | over every row | over drawn rows (`--rows-under 0.008`, `../training/metrics/drawn_rows_20261230/README.md`) | the pass 1.75 times as fast, for 1.5% more noise |
| games a round | 1,000, 200 of them against past selves | 2,000, 400 of them against past selves | the start-up, the natural step and the last games, once in place of twice |
| the past selves | 65 of the 78 read every decision afresh | all of them read a turn once: those 65 put in the turn form untaught | 45 s of the card for a thousand games, in most rounds |
| games played out after the verdict | one in five | one in ten: as many in a round as before | 5% of the decisions, in the play and in the pass |

- **The past selves in the turn form** choose 0.2 to 0.4 nats a decision away from what they were, which makes them some 25 to 55 Elo weaker. They stand for other ways to play, and four of five games are not against
  them.
- **Games played out.** Read on stored games, where every game ends at the verdict a decision brings 1.55 times the pace squared of whole games, and 1.39 with a fifth played out
  (`../training/metrics/decided_games_20261229/README.md`): a tenth lies between, near 1.47.
- **What stays:** the lesson (λ 0.95 over both sides' estimates, the opponent's edge in games against past selves), games ended at an estimate of 0.9, four products in the natural step, whose metric is told
  by the pass's own groups, past selves drawn from the whole past. *Matches against the reference* come after rounds 16 and 32 and then every 32 rounds (every 16 until now): each takes as long as a round and decides nothing here.

**The step's length.** A step gains a·√KL − c·KL, and the best KL is (a / 2c)². With twice the games the gradient's noise halves, so a² doubles, and with it the best KL and its gain: a game teaches as much as
before. a is told by the line before: what the gradients of its rounds 33 to 48 read of each other's steps, plus 2c·√0.010 (`../training/metrics/step_length_20261230/README.md`), times the 0.8 that games have shown of it. With
c = 137 the KL is 2·(0.8·a / 274)²; if those readings are 0, as they are for steps of the best length, that is **0.0128, and 0.012 is taken.** Two matches at the reference's decode can make it longer, up to twice as long
(`../training/metrics/step_length_20261230/README.md`, "Does noise cost as much at the reference's decode?").

**The win estimate's rate.** The head that reads the estimate learns apart from the natural step, by one step of Adam a round at the loop's `--lr`. The same games in half as many rounds would teach it half as many steps, each from a
gradient with 1/√2 of the noise. At √2 times the rate it learns as much from a game and wanders as much as before: 2.8e-5 in place of 2e-5.

**Start:** the network of `small_fifth` after round 48, narrowed. Folder `small_quick`; code: branch `exp/kinds-quick`, main at 0.77.0 and beside it the recorder of the gradient's parts, which changes nothing in the training;
leg program `line_next.py`.

## What the line before is asked first

It stops after round 48 (its departure 2), 16 rounds after its steps became longer. 1,600 games of round 48's network against round 32's, both sampling, say whether those rounds brought something: *forecast* +17 ± 10. *At 0 or
more* this line starts from round 48's network with steps as above. *Under 0* its steps begin at half that KL, and the cause is looked for.

**What the line before said** (18:27 to 18:50 on December 30): **a KL of 0.0108.**

- Round 48's network against round 32's: -2.6 ± 8.7 Elo. So the steps begin at half the KL that the gradients tell. These read 8.2 of the steps of rounds 33 to 48, so a = 8.2 + 27.4 = 35.6 and the KL is 2·(0.8·35.6 / 274)² = 0.0216, half of it 0.0108.
- By all 48 rounds together a is nearer to 28.5 and the share that games show 0.7. The best KL for 2,000 games is then 0.009 to 0.012 anyway, so the half costs nothing.
- The two matches at the reference's decode do not make the steps longer: a nat of noise costs 94 there and 137 by sampling, and the lesson gains less there in the same measure
  (`../training/metrics/step_length_20261230/README.md`).
- *My forecast for rule 2 with these numbers:* +26 ± 9 in place of +30 ± 11. The bar stays at +9.
- **Four products over 8 games** stay as they are (`../training/metrics/natural_step_20261229/README.md`, "Are four products enough?").
- **The start network's hidden neurons stand in another order,** so that kernels which skip those that are off find less to do
  (`../training/metrics/products_on_20261230/README.md`). It plays as `small_fifth`'s round 48 does: a KL of 1e-9 from the narrowed network over 555 decisions.

## What decides

1. **The first round, before the second one starts:** the pass replays the play within its limits, the share of the rows that go on lies between 0.2 and 0.45, and the step reads a KL within a tenth of what is asked. If not, the
   line stops and the cause is looked for.
2. **After round 16** (32,000 games): 1,600 games against its start, both sampling. The line before gained 28 ± 9 Elo over its first 32,000 games. *My forecast:* +30 ± 11. *At +9 or more* it goes on; under that it stops, and the
   changes that touch the lesson at all are taken back one at a time: the drawn rows, the doubled round, the games played out.
3. **Afterwards, once a day:** 1,600 games against the network of a day before. The line goes on while a day brings 20 Elo or more. Under that the larger network takes the card, with this line's newest network as its teacher
   (`large_network_prereg_20261204.md`, item 26).

## What is read besides

- **The time of a round, by part.** *Forecast:* 1,050 s for 2,000 games, against 912 s for 1,000 before (and 1,100 s with the recorder). Rounds 1 and 2 play 96 games of a set at once, rounds 3 and 4 play 192: fewer and larger
  batches should save the card some 8% of the play. The quicker one stays.
- **The recorder** runs in the rounds that `weights_by_kind_prereg_20261230.md` asks for (its departure 2), if a form is still open after round 48.
- The steps by the other rounds' gradients: 0 ± 2.5 Elo a root nat if their length is right.
- The matches against the reference.

## Results

(Open.)
