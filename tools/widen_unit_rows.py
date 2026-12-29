"""Give a checkpoint the next version of the unit rows, once.

**From version 1 to 2** (docs/input_facts_design_20261124.md, "What
changes in the code"). A network of unit row version 1 reads 109 columns
of each unit and recruit row; one of version 2 reads 341
(wesnoth_ai/encoder.py, "The unit row, version 2"). The 232 added columns
are read by a projection of their own, the encoder's `unit_feat_proj2`,
[d_model, 232], with no bias. This tool adds it at zero. The widened
network therefore computes exactly what the source computed: each unit
token gains a sum of zeros, until training moves the new weights.

**From version 2 to 3** (docs/large_network_prereg_20261204.md, step 2).
Version 3 has one more column, 342 in all: 1 on an advancement option, 0
on every other row. The same projection reads it, so `unit_feat_proj2`
gains a column of zeros, [d_model, 233]. On a position where no unit
waits for its side's choice the rows are version 2's and the widened
network computes exactly what the source computed. Where a unit waits,
the options' rows are no longer fresh units of the option's type but the
waiting unit as it would become, so the network's output moves there by
what its old weights read in those rows.

**From version 3 to 5** (docs/new_parts_prereg_20261229.md). Version 5 has
the marks of reach after version 3's columns, 8 on a hex row and 3 on a
unit row (encoder.py, "The marks of reach"). Two projections of their
own read them, `hex_mark_proj` and `unit_mark_proj`, which this tool adds
at zero, so the widened network computes exactly what the source
computed. (Version 4, the board laid for the second side, is no step on
this way.)

In every case it writes the source's fields with the weights widened, the new
`unit_row_version`, the running code's observation epoch, and
`unit_rows_widened` naming the source.

With `--state`, the simple loop's optimizer state (tools/pg_adam_step.py)
of the source is carried to the widened checkpoint.

- To version 2: the new parameter's name is added to it, with no moments.
  Adam then meets it as a parameter it has never stepped, and gives it its
  ordinary update at the loop's one learning rate. Every other
  parameter's moments and step counts are the source's.
- To version 5: none is carried. The state is made anew at the widened
  checkpoint (tools/pg_adam_step.py --begin-metric).
- To version 3: the projection's two moments gain a column of zeros, and
  its step count stays. Adam corrects its averages by a parameter's step
  count, so the new column's averages start empty under a correction that
  counts hundreds of steps: under a steady gradient its d_model weights
  move two to four times the learning rate a step over their first
  hundred steps (4.1 times at the twelfth, for a projection stepped 483
  times), and come down to it over some hundred more. Version 2 avoided
  that with a parameter of its own; version 3's column is part of the
  projection, and is read on advancement options only.

Refused (exit 3, nothing written): a checkpoint of version 4 or 5, or not
of the parity observation, a state that does not continue from the
checkpoint, or one beside a checkpoint of version 3.

    python tools/widen_unit_rows.py --checkpoint pi.pt --out pi_wide.pt \\
        [--state adam.pt --state-out adam_wide.pt]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from wesnoth_ai.checkpoint_structure import saved_structure  # noqa: E402
from wesnoth_ai.constants import OBSERVATION_EPOCH  # noqa: E402
from wesnoth_ai.encoder import (  # noqa: E402
    HEX_MARKS, UNIT_FEAT_DIM_PARITY, UNIT_FEAT_DIM_ROWS2, UNIT_FEAT_DIM_ROWS3, UNIT_FEAT_DIM_ROWS5, UNIT_MARKS)

log = logging.getLogger("widen_unit_rows")

EXIT_REFUSED = 3
BASE_WEIGHT = "unit_feat_proj.weight"            # in the checkpoint's encoder_state
NEW_WEIGHT = "unit_feat_proj2.weight"
PARAMETER = "encoder." + NEW_WEIGHT              # in the optimizer state's names
# Version 5's, with their columns.
MARK_WEIGHTS = {"hex_mark_proj.weight": len(HEX_MARKS), "unit_mark_proj.weight": len(UNIT_MARKS)}
ADDED_COLUMNS = UNIT_FEAT_DIM_ROWS2 - UNIT_FEAT_DIM_PARITY          # version 2's, 232
ADDED_COLUMNS_ROWS3 = UNIT_FEAT_DIM_ROWS3 - UNIT_FEAT_DIM_PARITY    # version 3's, 233
# The columns of a unit row, by version.
COLUMNS = {1: UNIT_FEAT_DIM_PARITY, 2: UNIT_FEAT_DIM_ROWS2, 3: UNIT_FEAT_DIM_ROWS3, 5: UNIT_FEAT_DIM_ROWS5}
NEXT = {1: 2, 2: 3, 3: 5}


class WidenRefused(ValueError):
    """The checkpoint or the state is not what this tool widens."""


def _atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _padded(t: torch.Tensor) -> torch.Tensor:
    """`t`, [d_model, version 2's added columns], with version 3's column of
    zeros appended."""
    pad = torch.zeros(t.shape[0], ADDED_COLUMNS_ROWS3 - ADDED_COLUMNS, dtype=t.dtype)
    return torch.cat([t, pad], dim=1)


def source_version(ck: Dict) -> int:
    """The unit row version of `ck`, a checkpoint this tool can widen."""
    structure = saved_structure(ck)
    if not structure["observation_parity"]:
        raise WidenRefused("the checkpoint does not read the parity observation, whose rows the versions widen")
    version = int(structure["unit_row_version"])
    if version not in NEXT:
        raise WidenRefused(f"the checkpoint is of unit row version {version}, which has none after it here")
    return version


def widen_checkpoint(ck: Dict, base_sha256: str) -> Dict:
    """`ck` as a checkpoint of the next unit row version (a new dict; the
    source's other weights are shared with `ck`)."""
    version = source_version(ck)
    state = ck["encoder_state"]
    out = dict(ck)
    if version == 1:
        base = state[BASE_WEIGHT]
        if base.shape[1] != UNIT_FEAT_DIM_PARITY or NEW_WEIGHT in state:
            raise WidenRefused(f"{BASE_WEIGHT} has {base.shape[1]} columns, not version 1's {UNIT_FEAT_DIM_PARITY}, "
                               f"or the checkpoint already holds {NEW_WEIGHT}")
        # The new weight goes last, where a version-2 encoder registers it.
        out["encoder_state"] = {**state, NEW_WEIGHT: torch.zeros(base.shape[0], ADDED_COLUMNS, dtype=base.dtype)}
    elif version == 3:
        d, dtype = state[NEW_WEIGHT].shape[0], state[NEW_WEIGHT].dtype
        out["encoder_state"] = {**state, **{n: torch.zeros(d, k, dtype=dtype) for n, k in MARK_WEIGHTS.items()}}
    else:
        wide = state.get(NEW_WEIGHT)
        if wide is None or wide.shape[1] != ADDED_COLUMNS:
            raise WidenRefused(f"{NEW_WEIGHT} is not version 2's [d_model, {ADDED_COLUMNS}]")
        out["encoder_state"] = {**state, NEW_WEIGHT: _padded(wide)}
    out["unit_row_version"] = NEXT[version]
    out["observation_epoch"] = int(OBSERVATION_EPOCH)
    out["unit_rows_widened"] = {"base_sha256": base_sha256, "from_columns": int(COLUMNS[version]),
                                "to_columns": int(COLUMNS[NEXT[version]])}
    if "unit_rows_widened" in ck:                        # the widening before this one
        out["unit_rows_widened"]["earlier"] = ck["unit_rows_widened"]
    return out


def widen_state(state: Dict, base_sha256: str, out_sha256: str, version: int = 1) -> Dict:
    """The optimizer state of the source checkpoint, of unit row version
    `version`, as the widened one's (module docstring). From version 1 the
    new parameter is named last, as the widened network lists it, without
    moments (Adam builds them at its first step). From version 2 the
    projection's moments gain the new column at zero."""
    if state.get("checkpoint_sha256") != base_sha256:
        raise WidenRefused("the optimizer's state does not continue from the checkpoint")
    names = list(state["names"])
    optimizer = dict(state["optimizer"])
    groups = [dict(g) for g in optimizer["param_groups"]]
    if len(groups) != 1 or list(groups[0]["params"]) != list(range(len(names))):
        raise WidenRefused("the optimizer's state is not one group over the named parameters in order")
    out = dict(state)
    if version == 1:
        if PARAMETER in names:
            raise WidenRefused(f"the optimizer's state already holds {PARAMETER}")
        groups[0]["params"] = list(groups[0]["params"]) + [len(names)]
        optimizer["param_groups"] = groups
        out["names"] = names + [PARAMETER]
    else:
        if PARAMETER not in names:
            raise WidenRefused(f"the optimizer's state does not hold {PARAMETER}")
        index = names.index(PARAMETER)
        moments = dict(optimizer["state"])
        if index in moments:                             # absent: a parameter Adam has not stepped yet
            entry = dict(moments[index])
            for key in ("exp_avg", "exp_avg_sq"):
                if tuple(entry[key].shape)[1:] != (ADDED_COLUMNS,):
                    raise WidenRefused(f"the optimizer's {key} of {PARAMETER} is not version 2's shape")
                entry[key] = _padded(entry[key])
            moments[index] = entry
        optimizer["state"] = moments
    out["optimizer"] = optimizer
    out["checkpoint_sha256"] = out_sha256
    return out


def widen(checkpoint: Path, out: Path, state: Optional[Path] = None, state_out: Optional[Path] = None) -> Dict:
    """The tool (module docstring); its record. Raises `WidenRefused`
    before anything is written."""
    from tools.eval_provenance import file_sha256
    if (state is None) != (state_out is None):
        raise WidenRefused("--state and --state-out go together")
    base_sha = file_sha256(checkpoint)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    version = source_version(ck)
    wide = widen_checkpoint(ck, base_sha)
    if state is not None and version == 3:
        raise WidenRefused("no state is carried to version 5: make one at the widened checkpoint (tools/pg_adam_step.py --begin-metric)")
    saved_state = None
    if state is not None:
        saved_state = torch.load(state, map_location="cpu", weights_only=True)
        widen_state(saved_state, base_sha, "", version)     # refuse before the checkpoint is written
    _atomic_save(wide, out)
    out_sha = file_sha256(out)
    columns: Tuple[int, int] = (int(COLUMNS[version]), int(COLUMNS[NEXT[version]]))
    record = {"base_sha256": base_sha, "checkpoint_sha256": out_sha,
              "from_version": version, "to_version": NEXT[version],
              "from_columns": columns[0], "to_columns": columns[1],
              "parameter": PARAMETER if version < 3 else ["encoder." + n for n in MARK_WEIGHTS], "observation_epoch": int(OBSERVATION_EPOCH), "state": None}
    if saved_state is not None:
        _atomic_save(widen_state(saved_state, base_sha, out_sha, version), state_out)
        record["state"] = {"step": int(saved_state["step"]), "sha256": file_sha256(state_out)}
    summary = out.with_name(out.stem + ".widen.json")
    tmp = summary.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, summary)
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--state", type=Path, default=None)
    ap.add_argument("--state-out", type=Path, default=None)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        record = widen(args.checkpoint, args.out, args.state, args.state_out)
    except WidenRefused as e:
        log.error("refused: %s", e)
        return EXIT_REFUSED
    with_state = "" if record["state"] is None else f", optimizer state at step {record['state']['step']}"
    log.info("widened %s -> %s (unit rows %d -> %d, %d -> %d columns)%s", args.checkpoint, args.out,
             record["from_version"], record["to_version"], record["from_columns"], record["to_columns"], with_state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
