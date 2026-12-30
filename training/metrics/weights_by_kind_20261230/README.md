# Weights of its own for each kind of row, or for each faction

The question, the rule and the result are in `docs/weights_by_kind_prereg_20261230.md`. Here:

- `by_kind.py`: the reading, from the files that the line's passes keep (`parts_round_NNNN.pt`, 2 GB a round, not tracked; written by `wesnoth_ai/gradient_parts.py` on the
  branch `exp/weights-by-kind`);
- `simulated.txt`: the same reading on made-up lines whose answer is known (`by_kind.py --simulate`);
- `after48.txt`: its first reading, rounds 33 to 48.
