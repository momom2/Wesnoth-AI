# Products that leave out the hidden neurons that are off

Built, checked and timed on 2026-12-30.

**What was found.** Behind the ReLU of a layer's feed-forward part 2 to 6% of the small network's hidden neurons are on in a row (11 to 15% in the last layer). The others
are exactly 0 and add nothing to the product that follows, and on the way back their gradient is 0 too. The kernels multiplied all of them all the same. `../narrow_ff_20261230/README.md`
left skipping them "row by row" aside, because the card computes whole waves. That objection falls once a wave shares what it skips.

**How** (`wesnoth_ai/hip_trunk.py`, `product_on`). A wave takes 6 rows and up to 384 outputs. It reads the rows' hidden neurons in pairs, 32 pairs at a time, one a lane, and
notes in a mask which pairs are on in at least one of the 6 rows. Only for those does it read the weights and multiply. What it leaves out is 0 in all of its rows, and the pairs that stay are added
in the old order. **So the results are those of the whole product, to the bit.** Two products have such rows: the second linear, going forward, and the
first one's way back. At the narrowed network's widths the one is 28% of the layers' multiplications in a forward (33% at 1,536 hidden neurons), the other 14% of those on the way back.

**The products alone, on the card** (the eight layers together, on the on-patterns of stored turns; two runs in opposite orders, which agree to 2%; `result/alone.txt`):

| | whole | 6 rows a wave | 8 rows | 12 rows | 16 rows |
|---|---|---|---|---|---|
| the second linear, 12,000 rows | 4.76 ms | **2.18** | 2.26 | 2.5 | 2.8 |
| 7,000 rows | 2.87 | **1.25** | 1.36 | 1.5 | |
| 1,050 rows, a small batch of the server's | 0.77 | **0.49** | 0.54 | | |
| the first linear's way back, 3,240 drawn rows of 12,000 | 1.55 | **0.84** | 0.95 | | |

Fewer rows a wave share more of what they skip and read the weights more often. Taking two pairs a turn, to wait less for the weights, is no faster.

**The neurons' order counts too,** since a pair is read when either of its two is on. `pair_neurons.py` puts those that are on together side by side: the
share of the pairs that 8 rows need falls from 0.34 to 0.25 (read on game-sides that told nothing, `result/pairing.txt`). The network plays as before, up to rounding (a KL below 1e-8 nats a decision over 555). An order
nearly as good, each neuron beside the one it is on with most often (0.26), took another 14 to 17% off the times above: 1.80 ms for 12,000 rows and 0.72 for the way back.
`small_quick` starts from such a network.

**Tried and left:**
- *The weights' gradients the same way:* the first linear's takes 3.8 ms against 2.2, the second's 3.5 against 2.3. They are summed over rows, a neuron is on in some row of any
  few, and what is skipped does not pay for the search.
- *Single neurons in place of pairs:* by its instructions no better than pairs in a good order, and a row's bits then depend on the rows it shares a wave with.
- *The same on the way back through the second linear,* whose results are needed only where a neuron is on: 0.4% of a round by its count.

**In the larger network** 6.9% of the hidden values are on (two game-sides), and 8 rows need a quarter of the pairs (0.51 in the first layer, 0.04 in the last): `result/larger.txt`. There the second linear should take under a third of its time.

## In the whole network

The network that `small_quick` starts from, on the card, each tree twice in the order old, new, new, old (19:09 to 19:15; `result/whole.txt`):

| | whole products | those that skip | |
|---|---|---|---|
| the learning pass over drawn rows, 120 games, decisions a second without the first group | 1,184 and 1,269 | **1,308 and 1,322** | 1.04 to 1.10 |
| the server, 54 decisions a batch, two batches in flight | 2,143 and 2,140 | **2,343 and 2,346** | 1.09 |
| the same, 16 decisions a batch | 1,818 and 1,819 | **1,971 and 1,970** | 1.08 |

- **All 140 tensors of the pass's gradient are the same to the bit** in the four runs, and the card's memory is the same.
- A round of `small_quick` should take some 7% less time.
