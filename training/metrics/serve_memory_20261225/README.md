# What the larger network's own games hold of the card (registered 2026-12-25, read in part on 2026-12-26)

**What it is for.** The network's own games (step 7 of
`docs/large_network_prereg_20261204.md`) stand aside while the other programs
hold 3,300 MB of the card or more. Since the evening of 2026-12-24 they hold
about 3,700 MB, so those games would not run at all, where the teaching does.
Two parts of a round set that level:

- the games against a past self, which serve two networks of this size at
  once: 2,172 MB each (2026-12-14);
- the pass over the games, whose layers are all kept together: 4,003 MB at
  most in the teaching.

**Two changes.** Neither changes what is computed.

1. **A server gives up the trunk's float32 weights:** 577 MB of the
   network's 610, in MB of 2^20 bytes as every reading of the card here. On
   this card every forward it runs reads their float16 copy and nothing else
   (`WesnothModel.release_trunk_weights`, `tools/eval_inference_server.py`).
2. **The loop's pass can recompute the layers of its largest time steps**
   (`scripts/simple_loop_local.py --recompute-layers-from`), as the teaching
   does from step 9,000 on (item 19 there).

**What is read,** at a stop of the run, beside no other job on the card:

1. **The answers.** `tests/test_hip_kernels.py` under the ROCm venv. A small
   network's answers must be the same to the bit before and after the change,
   and the card must hold less by those weights' size. One failure, and the
   change is dropped.
2. **The memory.** `serve_memory.py`, five minutes each on the code of the
   run's pin and on this one: the games of a round against a past self,
   between the averages kept at steps 7,000 and 8,000. It decides: a server
   must hold at least 500 MB less than on the pin's code. Expected: 577 MB
   less, about 1,600 MB each.
3. **The pace** is noted from the servers' own counters, and decides nothing:
   the forwards are the same.
4. **The pass** (added on 2026-12-25 at 22:25, before any of these readings).
   `pass_memory.py`: the loop's pass over two games of the trial round
   (`../loop_trial_20261225/`) with some of its largest boards, first with
   every layer kept, then with those of the time steps of 2,750 tokens or more
   recomputed. It was to be read from the teaching, which recomputes them only
   while the other programs hold 3,400 MB or more. They hold less tonight.
   - What it holds sets the pass's part of the level. The two games
     (seeds 100001045 and 100001089, 2,127 decisions) have time steps of up
     to 4,417 tokens, where the trial round's largest has 3,774. So that part
     is never taken to be less than what the pass holds here with its largest
     time steps recomputed (added at 23:39, with the stop asked for and
     nothing read).
   - The two gradients should be the same to the bit. On this card that has
     been read with every time step's layers recomputed, not with some. Should
     a parameter's differ by more than 1 part in 1,000 of its size, neither the
     own games nor the teaching (item 19) recompute them in part until the
     cause is found.

**Then** the level of the network's own games is 8,176 MB less the round's
largest part, less 500 MB, rounded down to 100. The trial's whole round is the
measure: its games against a past self held 4,598 MB and its pass 3,774, each
less what these readings save on it (for the pass, see 4). Expected: about
3,900 MB, set by the pass.

## Read at the first stop of the night (2026-12-26, 00:12 to 00:36)

| Reading | On the pin's code | On this one |
|---|---|---|
| 1. The card's tests | | 29 pass |
| 2. The two servers | 2,468 and 2,369 MB | 2,516 and 2,496 MB |
| 3. Positions served in 270 s | 13,787 | 13,767 |
| 4. The pass, every layer kept | | 4,106 MB, 381 s |
| 4. The pass, the largest time steps recomputed | | 3,375 MB, 433 s |

- **The pass (4): all 188 parameters' gradients are the same to the bit,** and
  so are the forwards' sums. Half of this group's time steps are recomputed,
  for 14% more time. In the trial's round they hold 5% of the tokens, which
  makes about 1%. The pass's part of the level is 3,375 MB.
- **The servers (2) hold no less, because nothing had left the card.** The
  change's own condition passed over a network with the attention's distance
  term, and the larger network has that term. The card's test had a network
  without it, and the server said nothing. So the second reading repeats the
  first: it says how far two of them part, 175 MB for the two servers
  together.
- **Mended at 00:38.** The fused float16 loop serves such a network too, from
  the same copy alone, wherever the term has its kernel. The condition now
  asks for that kernel. The server says either way whether the weights left,
  and `tests/test_hip_distance.py` asks the first test's question of a network
  with the term.
- **Read again at the night's second stop, by the same rule:** the two servers
  must hold at least 1,000 MB less together than the 4,837 MB on the pin's
  code. Expected: about 3,700.

Running it, under the pause of `scripts/move_pin.py` or with the card free:

    $env:HIP_VISIBLE_DEVICES=1; .venv\Scripts\python.exe training\metrics\serve_memory_20261225\serve_memory.py <A> <B> <new folder> [--code <checkout>]
    $env:HIP_VISIBLE_DEVICES=1; .venv\Scripts\python.exe training\metrics\serve_memory_20261225\pass_memory.py <network> <its games> <new folder>
