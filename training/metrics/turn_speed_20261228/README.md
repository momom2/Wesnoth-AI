# The turn form made faster on the card

Measured on 2026-12-28, at a stop of the run, while the code of the turn form was made faster.
Nothing here decides about play: each change was kept once it gave the same answers in less
time. The network is the third test's (`docs/turn_sequence_prereg_20261228.md`), the small one;
the larger one is the average at step 10,795, untaught in this form (`../large_turns_20261228`).
Times are on the RX 6600 with the copies in the kernels' queue, unless said otherwise.

## The server

Milliseconds a batch, on batches cut from real games (`bench_serve.py`, `result/serve_*.json`,
`result/28g*.json`):

| network, decisions a batch | at first | closings merged | copies without a wait | batches overlapping | only the actors that may act | decisions a second then |
|---|---|---|---|---|---|---|
| small, 4 | 12.1 | 10.7 | 8.9 | 6.2 | 6.3 | 634 |
| small, 16 | 22.2 | 19.9 | 16.5 | 14.3 | 14.2 | 1,128 |
| small, 32 | 36.0 | 33.5 | 28.9 | 24.6 | 24.1 | 1,328 |
| small, 64 | 64.8 | 60.1 | 53.5 | 49.6 | 47.9 | 1,336 |
| larger, 13 | | | | 75.2 | 75.1 | 173 |
| larger, 32 | 205.6 | 194.1 | 188.1 | 188.7 | 185.9 | 172 |

- *Closings merged:* a turn that ends is closed into the memory inside the next batch, not in
  a forward of its own. *Batches overlapping:* the server lays out a batch while the card
  computes the one before.
- Every step gave the bits of the one before it: 216 of 216 batches of the small network and 54
  of 54 of the larger for the last column, 120 and 36 for the copies without a wait.
- Laying out only the actors that may act changes the time little and the memory much: at 64
  decisions a batch the small network's server kept 1,208 MB in place of 1,908.
- The first server in real games: 706 decisions a second with 96 games of the small network
  against itself (mean batch 33.7), 521 for 26 games between two networks on two servers.

**Where a batch's time goes** (`profile_serve.py`, `result/28g7_profile_small.json`,
`result/28g8_profile_larger.json`; each launch waited for, so more in all than above). Small
network, 16 decisions, 40.3 ms: matrix products 13.0, copies 5.0, sums 3.3, layer norms 1.3,
some forty kinds of small operation for the rest; by place, the products of the layers'
linears 10.8, the choice among legal moves 6.2, the layers' sums, norms and ReLU 3.5, the heads
2.7. Larger network, 13 decisions, 107.9 ms: products 64.2, copies 6.2, sums 5.8, layer
norms 2.2.

## The learning pass

Self-play's pass over the same 48 games (26,087 decisions, memories kept by the play), in
milliseconds a decision by group (`pass_ab.py`, `result/pass_ab.json`, `result/pass_reads.json`):

| code | group 1 | 2 | 3 | 4 | the pass, s | highest memory, MB |
|---|---|---|---|---|---|---|
| in the morning (e43cddd6) | 6.81 | 2.99 | 2.57 | 2.51 | 118 | |
| 0.66.1 (29fa0dd1) | 6.25 | 2.65 | 2.31 | 2.27 | 106 | 1,626 |
| rows read once each, heads on what is asked (17a3cfc3) | 5.56 | 2.34 | 2.05 | 2.02 | 96 | 1,374 |

- The first group's time holds the kernels' load and a group taken again after an overflow.
- 16,000, 20,000 and 24,000 rows a forward in place of 12,000: no decision faster, 1,754 to
  2,516 MB. 12,000 stays.
- **Two runs must give the same bits,** which the card's faster mode is checked by
  (`docs/large_network_prereg_20261204.md`, item 16). 0.66.1's did not in 6 of 140 tensors, the
  short tables' gradients, which it took as one product over all reads. Such a product
  repeats at 1,500 reads and at most widths not at 3,000 to 5,000 (40 repeats at each size, with
  other work in the queue; `result/tables.txt`); in blocks of 1,024 or 2,048 reads it always did,
  in blocks of 4,096 not. Blocks of 1,024 since 17a3cfc3: 140 of 140 tensors the same.
- rocBLAS's setting for atomic sums (`ROCBLAS_DEFAULT_ATOMICS_MODE=0`) changed nothing: PyTorch
  sets the mode at each call.
- A weighted draw of half the turns costs a decision the same time: 80 s in place of 107
  (`../turn_draw_20261228`).

**Where the pass's time went before 17a3cfc3** (`profile_pass.py`, `result/profile_pass.json`,
7,921 decisions, 28.5 s in operations): products 9.7 s, the turns' attention 6.8 (backward 5.3),
copies 2.1, sums 1.4, layer norms 1.3, the biases' gradients 0.8, tables 0.8, and the rest in
small operations. As the pass runs without waits, by my reckoning about 45% products, 32%
attention and 23% small operations.

## A round of 256 games, rehearsed

Two rounds of `scripts/simple_loop_local.py` from 29fa0dd1, with the settings of
`docs/turn_selfplay_prereg_20261228.md` (`result/round.jsonl`):

| round | games | play, s | pass, s | in all, s | decisions learned from | servers at most, MB |
|---|---|---|---|---|---|---|
| 1, both sets of games at once | 204 + 52 | 183 | 455, two groups of 20 again after overflows | 641 | 139,706 | 5,000 |
| 2, one set after the other | 204 + 52 | 203 | 328 | 536 | 114,747 | 2,458 |

The replay's check read 1.4e-5 and -1.1e-5 nats, against its limit of 1e-4.

## A third of a set's time went before its games were in flight

In the rehearsal the twelve players of a set of 204 games started one after the other over 40
of its 119 seconds, and on average 47 of the 96 games were in flight. The runner wrote each
game's order into its player's pipe. On Windows a pipe takes about 4 KB until its reader reads,
an order is about 800 bytes, and a player first reads once it has imported torch. So the runner
stood at each player in turn until that player was up. Shown on the old code with players that
read their first order after 2 s: with orders of 200 bytes the runner gave out 32 in 3.5 s, with
orders of 1,100 bytes in 12.5, held 2.5 s at each player (`result/players.txt`). It had always
done so, in matches too.

Since 807732f3 each player's orders are written by a thread, and the players start together:

- Twelve players made at once were up after 6 to 19 s in six trials, 12 on average; made one
  after the other, their orders written by threads, after 9 to 23 s, 19 on average. To make a
  process takes this machine between a millisecond and a second and a half.
- They end together too: in most trials in 0.5 to 3 s, in place of about 11 in the rehearsal.
- The pass starts one set of six helper processes at once, where it started two sets one after
  the other: its first games are replayed after 9.5 s in place of 16.

What that brings a round is read in the test of self-play (`docs/turn_selfplay_prereg_20261228.md`).

## What bounds a round on December 30

Read in rounds 32 to 37 of the small network's line `small_fifth` (1,000 games a round, 200 of them against a past self) and in one measurement of its own
(`../drawn_rows_20261230/result/outside.txt`).

**The card, in the play and in the pass.** By Windows' own counters the card is busy for 97 to 99% of a play, with three servers on it and with one, and for 98% of a pass. So nothing is left in a better
overlap of the host and the card: a round gets faster by asking the card for less.

**A server's batch,** the network of round 31 without its silent neurons, each batch launched while the one before it computes, milliseconds:

| decisions a batch | 8 | 16 | 32 | 54 |
|---|---|---|---|---|
| whole | 5.7 | 8.7 | 15.6 | 24.8 |
| without the eight layers | 3.5 | 4.0 | 4.9 | 5.8 |

Without the layers it is the host that bounds, so what the embedding, the choice among the legal moves and the heads take of the card is less than the lower line. By these times the batches of a round's play take 201 to 209 s of the card, and the
plays that they explain take 227 to 242.

**A past self in the old form costs 45 s a round.** The pool of past selves holds 78 networks, 65 of them from the simple loop, which read every decision afresh. In rounds 1, 12, 24, 35 and 36 the past self drawn plays in the turn form, and the play lasts 227 to 242 s from the servers'
readiness on; in the other 31 rounds it is one of the 65, and the play lasts 257 to 302, 280 in the middle. Its server answers some 36,000 decisions at about 1.8 ms each, where a turn-form network takes 0.5.

**The remedy, for the next line:** the past selves are put in the turn form as they are, without teaching. Over 203 decisions of two game-sides such a network's choices lie 0.18 (the simple loop's round 16), 0.28 (512) and 0.37 (1008) nats a decision from its old form's.
A nat costs about 150 Elo here, so they play some 25 to 55 Elo weaker and stay the opponents they were. The line that plays now keeps its pool, so that its match after round 64 judges one thing.

**A pass that tells the gradient's parts apart** (`docs/weights_by_kind_prereg_20261230.md`) costs more than its own time. The card stands idle for 1 to 1.5 s at each group's end (85% busy in all), and the round after it starts late: the 45 processes of the play are made one a second and none of them computes until some 43 s
after the pass has ended, so the servers are ready after 52 to 54 s in place of 8 to 9. **Why is not shown.** The disk is all but idle meanwhile, and starting a process is slow for as long as such a pass runs (0.4 s for the plainest program), and not while an ordinary pass runs (0.01 s). It goes away with the recording.

## Fewer rows a decision: not with the network as it is (read on December 30)

At each decision of a turn every unit, recruit and sighting enters anew, and of the hexes those that changed or lie within 5 of a change. Over 40 game-sides of round 32 that makes 131 rows a decision: 65 hexes around the changes, 30 of the turn's first view, 16 units, 7 recruits,
10 of the memory and 4 others. Most of these units and recruits are what they were one decision before, and only 210 of the 321 hexes in view are a legal target. So fewer could enter. Read on the processor: round 35's network under such a rule against itself under
today's, both with a memory of their own, over 12 game-sides of round 36 (1,891 decisions).

| what enters | rows | nats a decision from today's choices |
|---|---|---|
| units, recruits and sightings only when they may act or have changed | -11% | 0.45 ± 0.04 |
| of the hexes around the changes only the legal targets, the others once they are one | -10% | 0.57 ± 0.03 |
| both | -21% | 1.00 ± 0.05 |
| the hexes within 4 of a change, not 5 | -12% | 0.07 ± 0.01 |
| units as in the first line, and the hexes within 8 | +25% | 0.52 ± 0.04 |

A nat costs about 150 Elo here. So the network reads the board as it now is off the rows of units that cannot act and of hexes that are no target, and those cannot be left out. A radius of 4 would lose some 10 Elo at once for 9% of the time, about what those 9% bring in the days that this
network still has. **None is taken up.** A network taught anew in such a form would lose less, as the turn form's own tests showed.

## Each part of a round starts while the one before it runs (0.82.0, December 31)

A round is a play, the judge's reading, the learning pass and the step, one program after the other, and each took its time to load before it asked anything of the card. The loop now starts the next part's program while the one before it still runs (`tools/early.py`): it loads its modules, its settings and its worker processes and waits for the word.

*The trial:* three rounds of 240 games with the judge, eight drawn moves and a match before each play (`exp/line-six`, 034f429e). All of it came through. The card stands idle between two parts for

| | one after the other | started early |
|---|---|---|
| from the play's end to the judge's first games | 27 s | 8 s |
| from the judge's end to the pass's first group | 15 to 22 s | 10 s |
| from the pass's end to the end of the step | 11 to 16 s | 8 s |

Some 5 s of each are the guard's wait for a display reset to reach the log. What a play's own start costs now (54 s before) is not told by this trial, where a match came before each. The program that was to sample the memory in use ended after 90 s by a fault of its own; until then a waiting server held some 200 MB of the card. The line's first round is to be sampled again.

*Seen beside it:* ten products for the natural step take 121 s of the pass whatever the number of games: more than the 16 groups of such a small round, which took 82. (Since 0.85.0 a product costs half as much: `../natural_step_20261229/README.md`, "Cheaper products".)

## Where a round still waits (January 1, 2027)

A round of the line `small_like` (500 games, eight like draws, the judge, both lessons, ten products for the natural step) takes 640 to 720 s: the play 110 to 135, the judge some 180, the learning pass some 380. Read with the processes' times, thread by thread, and with a profile of the products (rounds 3 to 6). What it showed, and what was done about it:

**1. The natural step waited for games that the pass had just let go.** Its products are taken over 352 game-sides, 72% of them among those the gradient is made from. The pass now draws them when it begins and keeps their games as its groups bring them by. The step is the same. Some 20 s a round by reckoning.

**2. Games in few pieces.** The judge's workers sent each game to its main process as some 25,000 small arrays, 54 MB, 97 ms of that process's one thread to take apart. `wesnoth_ai/columns.py` lays the pieces of one kind end to end and sends each kind as one array. The same for the pass's games. Four games of the small network, number for number the same after the way:

| a game's way between two processes | before | in few pieces |
|---|---|---|
| for the judge: packed, unpacked | 52, 34 ms | 26, 9 ms |
| for the pass: packed, unpacked | 60, 15 ms | 20, 6 ms |

On the card, 128 games with their drawn boards (57,852 decisions):

| | before | in few pieces |
|---|---|---|
| the ten workers alone, no network | 11.9 s | 10.5 s |
| the judge reads them, games already there | 17.4 s | |
| both together, as in a round | 24.1 s | 21.9 s |
| the judge learns from them, both together | 27.6 s | 26.7 s |

So the card's own time is most of it, and the sending was a smaller brake than the profile of the main process alone had suggested. 8 to 10 s a round.

**3. Sums that waited for the card.** `torch.segment_reduce` checks the counts it is given by reading two numbers back, so the program stood still at each sum of a table's rows (`wesnoth_ai/tables.py`) until the card had done all before it: 5.6 to 7.5 s of a product's 8 to 10. With `offsets=` and `unsafe=True` there is no such check. A product takes 7.05, 9.03 and 7.59 s in place of 7.78, 10.25 and 8.33; a group of the gradient 1% less, with the same bits.
**Two more looks that gave little** (January 1).
- *How a program ends.* The judge's program is gone 1.7 s after its last word, 1.5 s when it leaves at once without taking itself apart. Nothing to gain.
- *The judge without the hidden neurons that it never uses* (57 to 65% of its hidden width is left, its words the same to 0.8 thousandths): it reads a game with its drawn moves in 0.123 s for 0.137 s, and learns from one in 0.172 s for 0.189 s. A tenth; not used yet.

*Found beside it:* what a program launches does not reach the card at once. Forty products of matrices had not begun 0.7 s after they were launched; Windows' runtime gathers launches until something asks for a result. `torch.cuda.current_stream().query()` sends them off without waiting (8 ms for the forty). The sums do that, so that the card gets its work in the same short stretches as before, when the check's reading sent it.

**4. A part started early was in the way of the one just begun.** The next part's program starts at the same moment as the part before it gets the card, and the imports of its ten worker processes filled all twelve threads for eight seconds, in which the judge waited 12 to 14 s for its first games. A tool started early now gives way for 25 s before it starts processes of its own (`give_way` in `tools/early.py`).

**No gain in:** the threads of the main process that spin while they wait (`KMP_BLOCKTIME=0`: the products' times the same to a hundredth, the judge's reading 2,738 decisions a second where the rounds before had 2,498 to 2,681). The gradient's own groups are bound by the card (0.4 s of a group's 7.4 are the host's), and so are the laws of the natural step.

*Left:* the guard waits 5 s after the judge and after the pass, so that a display reset caused by their last launch is in the log when it is read. The first groups of a pass follow each other as quickly as the later ones.

## Where the judge's time goes (January 1, 2027)

The judge (`tools/critic.py`) that reads the map near units alone, on 96 stored games. Each of its launches was waited for and timed, milliseconds a game:

| learning from a game | ms |
|---|---|
| the layers' products forward | 45.7 |
| their way back, over drawn rows | 21.0 |
| the weights' gradients | 18.0 |
| the attention forward | 14.7 |
| its way back, the queries' and the keys' | 10.7 + 9.7 |
| the norms | 14.7 |
| drawing the rows | 9.6 |
| **together** | **144** |

It learns from a game in 132.7 ms when nothing is waited for, so the card is busy all the time and the products, which run near its float16 peak, are half of it. With the whole map before it the same game takes 178.9 ms (the attention 59.2 for 35.1), and reading one with its drawn moves 151.2 for 114.0.

**Its forwards are filled with turns now** (0.92.0). A forward held the same turn, counted from the end, of each of the 16 games of a step, so the longest games' early turns went alone. A game's turns may stand in one forward as well, since the returns are worked out after it. On the same 96 games, as the program runs:

| | forwards a game | learning | reading with drawn moves |
|---|---|---|---|
| a turn of each game | 4.99 | 136.6 ms a game | 94.6 |
| **filled, 12,000 rows at most** | **2.38** | **128.0** | 94.2 |
| filled, 16,000 rows | | 128.2 | 95.7 |
| filled, 24,000 rows (2.6 GB of the card) | | 151.2 | 96.4 |

Its words are the same to the bit at 99.7% of 64,844 readings and at most 0.0012 apart at the others; estimates, returns and gradient are the same by the tests. So a forward with its way back costs some 3.3 ms of its own. I had hoped for 10 to 15% from a launch's fixed cost of 50 to 75 µs; that figure came from times taken with a wait at each launch, and without the waits it is some 24 µs.

**It reads fewer rows** (0.93.0, 08:48 on January 1). Its word comes from the global row alone, so two kinds of rows serve it less than they serve a player. A player's heads read each decision's own recruits and its row for the end of the turn; the judge reads a side's recruits again only when one of them changes (the gold for it, a hex that refused one), and has no row for the end. That is 14% of its rows. Three forms were tried on a judge that had learned the whole form, without teaching it (`like_06`, 800 games; what its words tell of the drawn walks and recruits by the whole form's own later words, in thousandths, of 6.31):

| what it reads | rows, million | told |
|---|---|---|
| **recruits once, no end row** | **25.9** | **+0.05 ± 0.08** |
| a hex again only where a unit changed, not beside it | 26.9 | -1.39 ± 0.43 |
| 16 memory rows a turn for 64 | 28.8 | -0.27 ± 0.19 |
| all three | 21.7 | -1.62 ± 0.46 |

The first is taken. On the same 96 games as above, and with the judge that lacks the hidden neurons it never uses (`tools/narrow_network.py`'s way, 65% of them left):

| | forwards a game | learning | reading with drawn moves |
|---|---|---|---|
| as before | 2.38 | 127.9 ms a game | 94.1 |
| **recruits once, no end row** | 2.09 | **115.1** | **81.2** |
| and 65% of the hidden neurons | 2.09 | 103.2 | 71.4 |

**Its optimizer stops the card for less** (0.96.0, 14:08 on January 1). In a teaching from a third of the readings the card is at work 88.6% of the time. Every 16 steps the optimizer (`wesnoth_ai/soap_after_adam.py`) looks for the axes of 60 matrices of 384 by 384 on the processor, and the card waits for them: 1.47 s beside the ten workers, four times in a set of 1,000 games that takes some 54 s. numpy's library spreads each matrix over twelve threads, which hinder each other: with one thread a matrix takes half as long (12.4 ms for 24.5). Four matrices at a time, one thread each, take **0.20 s** for all 60. The weights after 18 steps are the same to the bit. In the long teaching the card is at work 91 to 92% of the time.

Two such searches at a time end the process when the library uses threads of its own. So they run side by side only where the program was started with `OPENBLAS_NUM_THREADS=1`, which the runners give the judge (`scripts/local_machine.py`, `ONE_THREAD_TOOLS`).

**Its last layer computes the rows that are read and no others** (0.99.0, 17:38 on January 1). The judge's word comes from one row of each reading, the global one, and no later layer reads the last one's rows. So that layer's queries, its attention, its products and its norms are worked out for those rows alone, and the way back begins with them (`wesnoth_ai/turn_trunk.py`, `turn_trunk(..., read=)`). On 240 games of `small_like`'s eighth round, milliseconds a game, each the middle of three that lie within 0.3 of each other:

| | learning from a third of the readings | from all | reading with drawn moves, from both ends |
|---|---|---|---|
| every row of the last layer | 57.9 | 125.4 | 136.5 |
| **the rows that are read** | **55.4** | **120.2** | **127.0** |

Its words and the weights that it learned are the same to the bit.

**Fewer memory rows cost the judge a little of its sight** (read at 13:58 and 14:03 on January 1, without teaching it the leaner form). On 3,200 games, told of both walks and recruits at λ = 0.99 in thousandths: 64 memory rows 5.15 ± 0.51, 16 memory rows -0.16 ± 0.13, and 16 with no hex read again around a changed unit -1.28 ± 0.34. So the hexes stay. The memory rows are some 16% of the learning's time by the count of rows.

**Which rows the judge reads** (January 1, 12 games of `small_like`'s round 8, the map near units alone). A side's turn with a third of its readings: 197 rows of hexes (116 of them in its first view), 116 of units, 11 of recruits, 5 of the board as a whole and 64 of memory, 15,437 a game. With all its readings: 281, 343, 13, 15 and 64, 28,120 a game. A new row reads some 119 hexes, 23 units, 7 recruits, 1 of the board and the memory rows.

**Its attention heads stay** (read at 16:16 to 16:32 on January 1, without teaching it the leaner form: 35 turns of 7 games, 525 readings; a head's output replaced by its mean). Its words are 0.640 (rms) and change by 0.0485 within a turn. Without the 8 least used of the 96 heads a word's change is off by 0.0049, without 16 by 0.0109, without 24 by 0.0178, without 32 by 0.0245, without 48 by 0.0340. A quarter of the heads would save some 14% of its learning's time (by reckoning) and take more than a third of each change's size in errors, which it would have to learn again. Of the 16 least used five stand in the first layer, four in the third and three in the last.

**What its words lose in float16:** 0.0005 (rms), 0.0024 at most, against float32 on the processor.

**The test of a judge waits for the processor.** In its reading of games with drawn moves the card is at work 66.6% of the time, with ten workers that take 814% of a thread and the program itself 247%. A game with its drawn moves' boards takes a worker some 0.5 s, spread evenly over what it does.

## Where the policy's pass spends its time (January 1, 2027)

The pass of the small network with the newest lesson (like moves and what came after, drawn rows), six groups of 32 streams from `like_06`, 47,450 decisions at 145.9 rows each, 755 forwards. By itself it takes **0.984 ms a decision**. With each launch waited for, ms a decision:

| | ms |
|---|---|
| the attention forward | 0.129 |
| its way back, the keys' and the queries' | 0.128 + 0.089 |
| the layers' products forward | 0.196 |
| their way back, over drawn rows | 0.109 |
| the weights' gradients | 0.137 |
| the norms | 0.063 |
| drawing the rows | 0.044 |
| **the kernels together** | **0.895** |

Two fifths of it is attention, a third the products. Around the kernels: a batch built and sent 0.050, the embedding 0.034, the heads 0.030. The most of the card that it held was 1.2 GB.

**Turns drawn by their lesson: looked at, not built.** A turn's part of the gradient is as large as the weights of its decisions, and these are very uneven: half of the side-turns of a round of 2,400 games (73,992 of them, 14.2 decisions each) hold 94% of the weights' squares. On 93 turns walked alone the weights tell the size of a turn's own gradient very well (their logarithms correlate at 0.975), and what a turn hands back to the one before it through the memory is only 0.3 to 1.2% of the gradient's square. So turns could be drawn by their weights, each weighed by one over its chance:

| share of the rows walked | 1 | 0.7 | 0.6 | 0.5 | 0.4 |
|---|---|---|---|---|---|
| the gradient's variance | 1.00 | 1.00 | 1.08 | 1.32 | 1.72 |

But the way back already goes over drawn rows, so a turn of little weight costs 0.63 of the mean one, not 1. At 0.6 of the rows the pass would take three quarters of its time for 8% more variance, and variance times the whole round's time comes to 0.97 of today's. That is not worth the new parts. For the larger network's own games, where the pass is nearly the whole round, it would be about 0.9 and may be looked at again.

## What was reckoned and not built (January 1, 2027)

- **The play's processor side** takes 1.48 ms of one thread a decision (0.25 of it a stand-in for the server; of the rest the core's encoding 0.2 and the turn's rows 0.45), and an ask is 34 kB. Twelve workers could ask for some 8,000 decisions a second; the card answers 2,343.
- **A player's map cut to what is in play:** 0.96 of the rows a decision, 0.92 of the keys, 0.88 of their products; with the hexes read again within 3 in place of 5: 0.75, 0.92 and 0.69, a form that would have to be taught.
- **Decisions with a single legal choice** are 1.0% of all: leaving them out saves nothing.
- **Lists shared by neighbouring queries** in the attention's way back: 1.5% of the pass.

## The judge's teaching at a third of the readings (January 1, 2027, 18:38, not registered)

Learning from a third of a game's moments takes 47.8 ms a game on `small_like`'s eighth round, 46.9 of them in the kernels: the weights' gradients 6.2, the
attention's first product 6.0, the attention 5.7 on the way forward and 6.4 back, the feed-forward's two products 7.0, the norms 4.4, the products' way back 3.9, the attention's last product 2.3, the draw of the
rows 1.8. 21% of the rows go back. Half of it is the way forward, so no single large saving is left. Over the whole long teaching, where games differ, it is 61 to 64 ms a
game with the reading of the files, 0.36 to 0.38 ms a moment, and the card is at work 91 to 92% of the time.

## Where a small round's time goes (January 1 and 2, 2027)

`small_judged`'s fourth round, 500 games with moves drawn beside, took 709 s:

- **The games, 183 s.** The first ends after 18 s, nine in ten have ended after 136 s, so the last tenth takes a quarter of the time. Games that nobody can win now end after 2,000 commands (0.103.0).
- **The judge, 154 s:** 113 s read the games and the boards after the drawn moves, 32 s learn from a tenth of them.
- **The policy's pass, 370 s:** 216 s walk over 233,211 decisions, 133 s are the natural step, the rest is the value head and the files. Between two tools lie 6 to 8 s.

The natural step made again by itself, as it was then (153 s, other programs running beside it): nine products of 11.8 s each, 31 s for the policy's laws at the start, which every product needs, 11 s for the metric's
inverses, 4 s for two readings of the KL. Four of the nine products only say what of the step lies along ways that matches have settled: these now take a quarter of the games each (0.103.0). Nothing of
the 31 s can be saved by keeping the laws of the pass's own forward (an earlier form of this page said so): with 200 games against past selves every product reads the past selves' sides, which the pass itself never walks over.

The fifth round, 1,000 games without drawn moves, took 1,075 s: the games 311 s, the pass 542 s, of these 424 s for the walk over 472,449 decisions (0.90 ms each) and 93 s for the natural step.
