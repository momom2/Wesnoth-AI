# Why launches that do not wait fault the RX 6600: the tests of 2026-12-16

The run sets `AMD_SERIALIZE_KERNEL=3`, so the runtime waits after each
launch, and that wait costs about a fifth of a step. Without it, October's
evaluator faulted the card
(`training/metrics/pg_fp16_20261030/README.md`). These are the two tests
that looked for the cause, with their programs and outputs. The
registration and the results are in
`docs/large_network_prereg_20261204.md` (the entries of 2026-12-16).

## What they found

- **The fault is reproduced on today's programs,** on the teaching's probe
  walk with the larger network.
- **It needs the copies between the host and the card.** With a wait after
  every such copy and after every selection through a mask or an index,
  the walk is clean with nothing else waited for: the own kernels, the
  matrix products, the element-wise operations and the gathers. With the
  copies released too, it faults at once.
- **How a copy goes wrong is not named.** A copy from a pinned buffer is
  not carried out when it is asked for, only when something forces the
  queue; the first test found no copy that arrived wrong, and it could
  not see a kernel that reads the destination too early.
- **One fault took the card's compute side down until a restart.**

## The copy test (00:12 to 00:17)

`async_hazard.py`, run by `run_async_hazard.ps1 -Labels k3,k0,k0c3`: copies,
matrix products as queued work, and comparisons. No kernel reads through
an index, so wrong data would show as a wrong value and not as a fault.

| reading | `k3`: each launch waits | `k0`: nothing waits | `k0c3`: copies wait |
|---|---:|---:|---:|
| copies from a temporary pinned buffer that arrived wrong, of 4,800 | 0 | 0 | 0 |
| events behind queued work that read complete at once, of 200 | 0 | 0 | 0 |
| a pinned block handed out again within a row of six, of 4,000 chances | 3,486 | 1,569 | 3,200 |
| a pinned buffer overwritten after its copy was asked: the later contents arrived, of 800 | 800 | 800 | 0 |
| a source that is not pinned: the contents as asked, of 160 | 160 | 160 | 160 |
| a 10 ms product: the call, then the wait after it (ms) | 11.6, 0.005 | 0.018, 11.7 | 0.033, 11.7 |

Outputs: `copy_test/`.

## The staged walk (00:39 to 00:43)

`fault_stages.py`, run by `run_fault_stages.ps1 -Runs ref,s0,...`: the
teaching's probe walk on its first group (3 game-sides, 489 decisions, 202
time steps), with a wait for the card forced after each operation, except
the families a stage releases. Each run is a fresh process.

| run | released | result | the walk (s) |
|---|---|---|---:|
| `ref` | none: the runtime waits at each launch | clean | 20.0 |
| `s0` | none: a wait after each operation | clean | 23.4 |
| `s0L` | none, with the laws' operations | clean | 23.9 |
| `s1L` | the own kernels | clean | 24.2 |
| `s2L` | and matrix products | clean | 23.8 |
| `s3L` | and the rest | clean | 15.8 |
| `s4L` | and gathers through an index | clean | 14.6 |
| `s5L` | and copies between the host and the card | launch failure, display reset | |

Every clean run read the same loss (1038.501220703125) and the same sum
over the laws (-2698401.1409057435). The fault was reported at the first
wait of a time step (`own_loss.legal_log_probs`, the rows taken from the
actor's logits), as in October. Outputs: `staged_walk/`.

## Running them again

Both need the card's compute side working, the training stopped, and no
program of the user's working on the card. A stage from `s5L` on can fault
the card, which then needs a restart of the machine: none is run again
before the cause is fixed in the code.

    powershell -File training\metrics\wait_cause_20261216\run_async_hazard.ps1 -Labels k3,k0,k0c3
    powershell -File training\metrics\wait_cause_20261216\run_fault_stages.ps1 -Runs ref,s0L,s4L

The outputs go to `%USERPROFILE%\wesnoth_runs\wait_cause_20261216\`.
