"""The parity-memory recipe's structural checkpoint keys
(docs/parity_memory_design_20260929.md, "Model interface").

Seven top-level keys, beside `relevant_set_hexes` and the other flags:

- `observation_parity` (bool): the encoder reads the parity observation and
  the network has its sighting stream and belief head. Sizes parameters.
- `memory_slots` (int): the learned memory's slot count, 0 for none. Sizes
  parameters.
- `relevant_set_version` (int): which relevant set the hex stream holds.
  Data flow, like the fog gate.
- `unit_row_version` (int): which unit and recruit rows the encoder reads
  (encoder.py, "The unit row, version 2"; docs/input_facts_design_20261124.md;
  "The unit row, version 3", docs/large_network_prereg_20261204.md). A
  version past 1 adds a parameter (`unit_feat_proj2`), as wide as the
  version's added columns.
- `weapon_target` (int): the width of the pointer by which a weapon's score
  reads its target (model.py `weapon_q_proj`, `weapon_k_proj`), 0 for a
  network that scores a weapon from the attacker's token alone. Sizes
  parameters.
- `attention_distance` (bool): the network's attention adds the distance
  term (wesnoth_ai/attention_distance.py). Adds a parameter
  (`distance_table`).
- `turn_form` (int): the network reads a side's turn as one sequence
  (wesnoth_ai/turn_form.py), and reads again, at each decision, the hexes
  at most this far from a unit that changed (turn_rows.NEAR); 0 reads each
  decision alone. Adds a parameter (`turn_age_embed`). True stands for 1.
- `hex_refresh` (bool): such a network brings the hexes up to date before
  its heads read them (wesnoth_ai/hex_refresh.py). Adds a layer
  (`hex_refresh.*`).

A checkpoint without them is obs8's lineage: False, 0, 1, 1, 0, False,
0 and False.

Older checkpoints also carry the weights of the auxiliary margin head
(`aux_score_head`), which the network does not have: `model_state_of`
hands out a checkpoint's model weights without exactly those keys.
"""
from __future__ import annotations

from typing import Dict

STRUCTURE_DEFAULTS: Dict[str, object] = {
    "observation_parity": False,
    "memory_slots": 0,
    "relevant_set_version": 1,
    "unit_row_version": 1,
    "weapon_target": 0,
    "attention_distance": False,
    "turn_form": 0,
    "hex_refresh": False,
}

# The auxiliary margin head's weights, present in the checkpoints that were
# saved with the head: no module of the network loads them.
RETIRED_MODEL_KEYS = ("aux_score_head.weight", "aux_score_head.bias")


def model_state_of(ckpt: Dict) -> Dict[str, object]:
    """The checkpoint's model weights, the RETIRED_MODEL_KEYS left out."""
    return {k: v for k, v in ckpt["model_state"].items() if k not in RETIRED_MODEL_KEYS}


def checkpoint_structure(model, encoder) -> Dict[str, object]:
    """The keys a checkpoint of this model and encoder records."""
    if bool(model.observation_parity) != bool(encoder.observation_parity):
        raise ValueError(f"the model (observation_parity={model.observation_parity}) and the "
                         f"encoder (observation_parity={encoder.observation_parity}) read "
                         f"different observations")
    return {"observation_parity": bool(encoder.observation_parity),
            "memory_slots": int(model.memory_slots),
            "relevant_set_version": int(encoder.relevant_set_version),
            "unit_row_version": int(encoder.unit_row_version),
            "weapon_target": int(model.weapon_target),
            "attention_distance": bool(model.attention_distance),
            "turn_form": int(model.turn_form),
            "hex_refresh": model.hex_refresh is not None}


def saved_structure(ckpt: Dict) -> Dict[str, object]:
    """The keys a checkpoint records, absent ones at obs8's values."""
    return {key: type(default)(ckpt.get(key, default))
            for key, default in STRUCTURE_DEFAULTS.items()}


def refuse_other_structure(ckpt: Dict, model, encoder, name: str) -> None:
    """Raise when the checkpoint's parameter-sizing keys differ from the
    modules it is loaded into: they cannot be reconciled by a partial load
    (build the policy with the checkpoint's own, as
    tools/eval_players.peek_checkpoint_arch does)."""
    saved = saved_structure(ckpt)
    built = checkpoint_structure(model, encoder)
    for key in ("observation_parity", "memory_slots", "unit_row_version", "weapon_target",
                "attention_distance", "turn_form", "hex_refresh"):
        if saved[key] != built[key]:
            raise RuntimeError(f"{name} was trained with {key}={saved[key]!r}; this policy is "
                               f"built with {built[key]!r}. Rebuild it with the checkpoint's own.")
