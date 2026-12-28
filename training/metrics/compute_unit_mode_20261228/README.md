# The kernels in compute-unit mode, and the fused loop for the larger network

Registered on 2026-12-28 before either ran on the card
(`docs/work_plan_20261228.md`, C). Two small changes; about three minutes of the
card at a stop of the run (`read_card.py`).

**1. `-mcumode`.** The card's compute units come in pairs that share their local
memory. By default a work group may spread over both units of a pair, and the
memory then serves one group's reads at a time. With this compiler option a
group stays on one unit and uses that unit's half, and both halves serve reads
at once: 1.7 times the bandwidth, measured by others on a larger card of the
family. The attention's kernels wait mostly for that memory
(`training/metrics/speed_survey_20261228/kernels.md`, A): the computation there
gives 19 to 27% off them, 4 to 6% of a teaching step. The program is otherwise
the same: compiled offline, both builds hold the same registers and no spill.

*Decides:* the same bits in every output and gradient over a real group of the
teaching, and at least 2% less time for a forward with its backward. Then every
kernel of the project is compiled so (`COMPILE_OPTIONS`, `wesnoth_ai/hip_kernels.py`).

**2. The fused loop at a width of 1,024.** Play and matches run the trunk through
kernels that add and normalise in one pass (`WesnothModel._run_hip_fp16_trunk`),
which existed up to a width of 768. The larger network's is 1,024, so it was
served by the plain loop. One more instance of the kernel lets it in: about 5 ms
of a batch of 157 by the same report.

*Decides:* less time for a full batch of 8, and outputs no further from float32's
than 1.5 times the plain loop's.

Before the reading, the kernels' own tests run on the card with the new build
(`tests/test_hip_kernels.py`, `tests/test_hip_distance.py`), whose fixed hashes
hold the bits of the attention and of the norms.

## Results (2026-12-28, 11:49 to 11:51, the run stopped; `result.json`)

The kernels' own tests passed on the card with the option: 46 of 46.

**1. `-mcumode`: adopted.** The attention of one layer over a real group of the
teaching (236 time steps, 395,587 rows; the best of five passes, each build
read twice):

| | `-O3` | with `-mcumode` | |
|---|---|---|---|
| the forward | 210.6 ms | 178.4 ms | 15.3% less |
| the forward with its backward | 1,141 ms | 1,047 ms | 8.3% less |

Every output and gradient has the same bits (one SHA-256 for the four
readings). A teaching step takes two forwards and a backward of twelve such
layers: about 1.5 s less a step of this size.

**2. The fused loop at 1,024: rejected.** A full batch of 8 takes
145.0 ms where the plain loop takes 147.3 (1.6% less, not the 3% expected), and
the win estimate strays 1.8 times as far from float32's as the plain loop's
(0.00078 against 0.00043; the limit was 1.5 times; the moves' scores 0.94 times). Its
kernel instance is taken out again; `read_card.py`'s second part needs it
(`LN_INSTANCE(8)` in `wesnoth_ai/hip_elementwise.py`, commit a36c7122).
