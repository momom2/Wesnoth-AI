# What the larger network's own games hold of the card (registered 2026-12-25, read on 2026-12-26)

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
   network's 610, in MB of 2^20 bytes as every reading of the card here. Its
   forwards read their float16 copy and nothing else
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
  change let the weights go only where the fused float16 loop serves, which
  reads the copy alone, and it said nothing where it did not. The larger
  network never takes that loop, for two reasons:
  - the condition passed over a network with the attention's distance term.
    I mended that at 00:38 and took it for the cause;
  - the loop's kernels exist for widths of up to 768, and this network is
    1,024 wide. An independent reader of the code found that at 01:38, with
    the next reading half an hour away. It would have said no again.

  So the second reading repeats the first. It says how far two of them part:
  175 MB for the two servers together.
- **Changed at 01:45: a float16 server reads the copy on either loop,** and
  no condition is left. The larger network's plain loop cast its float32
  weights to float16 again in every forward, and held both until its end. It
  now reads the copy, as the training passes do (`wesnoth_ai/fp16_weights.py`):
  the same values to the bit, without the casts.
  - On the processor a network answers the same to the bit with its float32
    weights made unreadable (`tests/test_fp16_weights.py`).
  - The card's test asks it of a network 1,024 wide with the term, and of
    both kinds that the fused loop serves (`tests/test_hip_distance.py`,
    `tests/test_hip_kernels.py`).
- **Read again at the night's second stop, against another bar** (changed at
  01:55, before it). The two readings above are of the same thing, so one
  reading is off by about 125 MB, and the expected saving, 1,154 MB, would
  miss a bar of 1,000 three times in ten. The two servers must hold at least
  750 MB less together than those readings' mean, 4,925 MB. Expected: about
  3,770. The server's log says what its network holds before and after.

## Read at the second stop (2026-12-26, 02:13 to 02:19)

| Reading | The two readings before | Now |
|---|---|---|
| 1. The card's tests | 29 pass | 46 pass |
| The network in a server, by its log | 930 MB | 354 MB |
| 2. The two servers together | 4,837 and 5,012 MB | 4,779 MB (2,438 and 2,341) |
| 3. Positions served in 270 s | 13,787 and 13,767 | 14,254 |

- **The weights left the card, and the bar is missed all the same:** 146 MB
  less than the mean of the two readings before, where 750 were asked.
- **The cause: the card's runtime keeps what a process frees,** up to an eighth
  of the card, about 1,020 MB, and Windows counts it as the process's
  (`rocclr/device/pal/palsettings.cpp` and `palresource.cpp`, ROCm's public
  source). A server frees about 1,200 MB while it loads: the instance that
  training would use (640 MB), and now the float32 weights (577). So the change
  gave its memory to the runtime and not to the other programs.
- **Shown with memory alone** (`runtime_cache.py`, 02:46, beside the run). 512 MB
  were taken and freed, and torch held nothing any more:

  | The runtime's limit | At the start | With the 512 MB | Freed |
  |---|---|---|---|
  | its own | 142 MB | 656 MB | 656 MB |
  | `GPU_RESOURCE_CACHE_SIZE=64` | 142 MB | 656 MB | 206 MB |

- **I first took torch's own cache for the cause,** wrote a trim of it (2433f164)
  and had tested neither. An independent reader of the code pointed out that the
  numbers did not add up. The trim is taken out again.
- **3.5% more positions are served,** for the casts that are no longer made. The
  two readings before are 0.15% apart.

**Changed at 02:50: every server process starts with that limit at 64 MB**
(`tools/eval_inference_server.py`, `RUNTIME_KEEPS`). Its timeline also says now
what torch holds and has had in use at most.

**What decides at the third reading** (written before it): the two servers hold
at most 3,900 MB together, and serve at least 13,360 positions, 3% under the
first readings. From the two stops' numbers a server's serving takes 870 to
1,390 MB beside its network (354), the process's own 142 and the runtime's 64.
That makes 2,860 to 3,900 MB for the two; expected: about 3,300. Above it, the
account above is wrong too. **The level** then takes what the two servers hold in
that reading as the games' part, and the pass's 3,375 MB as the other.

## Read at the third stop (2026-12-26, 02:56 to 03:02)

| Reading | At first | At the second stop | Now |
|---|---|---|---|
| 1. The card's tests | 29 pass | 46 pass | 46 pass |
| 2. The two servers together | 4,837 and 5,012 MB | 4,779 MB | **2,904 MB** (1,454 and 1,450) |
| 3. Positions served in 270 s | 13,787 and 13,767 | 14,254 | 14,336 |

- **It passes:** 2,904 MB where at most 3,900 were allowed, and 14,336
  positions where at least 13,360 were asked, 4% more than at first.
- At the end torch held 1,086 and 1,092 MB in the two servers, and had had 649
  and 645 in use at most. The rest is the process's own (142 MB) and the
  runtime's.
- **The level of the network's own games is 4,300 MB,** where the chain had
  3,300 and the trial round allowed 3,000. The pass's 3,375 MB is the round's
  largest part now: 8,176 less that, less 500, is 4,301.
- The other programs held 3,860 MB at most over 190 hours of the teaching's
  steps (item 19 of the registration). Beside that the own games go on.

Running it, under the pause of `scripts/move_pin.py` or with the card free:

    $env:HIP_VISIBLE_DEVICES=1; .venv\Scripts\python.exe training\metrics\serve_memory_20261225\serve_memory.py <A> <B> <new folder> [--code <checkout>]
    $env:HIP_VISIBLE_DEVICES=1; .venv\Scripts\python.exe training\metrics\serve_memory_20261225\pass_memory.py <network> <its games> <new folder>
