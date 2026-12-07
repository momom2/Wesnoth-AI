"""A fresh network as a checkpoint of the loop's format: a shape and a
structure, the weights as the modules initialise them under a seed, and
the vocabularies of an existing checkpoint (the unit types and the factions
its rows are numbered by), so that the fresh network reads the same games.

Nothing of the source's weights or history is carried. The checkpoint's
`fresh` entry records the seed and the source of the vocabularies.

    python tools/fresh_network.py --vocabulary pi.pt --out fresh.pt --seed 20261204 \\
        --d-model 1024 --layers 12 --heads 16 --d-ff 4096 --unit-row-version 3 --attention-distance
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.sequence_setup import ARCH, build_modules  # noqa: E402
from wesnoth_ai.checkpoint_structure import checkpoint_structure, saved_structure  # noqa: E402
from wesnoth_ai.constants import OBSERVATION_EPOCH  # noqa: E402


def fresh_checkpoint(vocabulary: Path, arch: Dict[str, int], seed: int, unit_row_version: Optional[int] = None,
                     weapon_target: Optional[int] = None, attention_distance: bool = False) -> Dict:
    """The checkpoint of the module docstring. `unit_row_version` and
    `weapon_target` default to the vocabulary checkpoint's own."""
    from tools.eval_provenance import file_sha256
    src = torch.load(vocabulary, map_location="cpu", weights_only=True)
    structure = saved_structure(src)
    if not structure["observation_parity"] or not structure["memory_slots"]:
        raise ValueError(f"{vocabulary} is not of the parity-memory recipe, which the fresh network is built by")
    torch.manual_seed(seed)
    encoder, model = build_modules(
        src["unit_type_to_id"], src["faction_to_id"], torch.device("cpu"), {k: int(arch[k]) for k in ARCH},
        unit_row_version=structure["unit_row_version"] if unit_row_version is None else int(unit_row_version),
        weapon_target=structure["weapon_target"] if weapon_target is None else int(weapon_target),
        attention_distance=bool(attention_distance))
    return {"observation_epoch": int(OBSERVATION_EPOCH), "arch": {k: int(arch[k]) for k in ARCH},
            "relevant_set_hexes": True, "fog_hides_enemy_villages": True, "terrain_multi_hot": True,
            **checkpoint_structure(model, encoder),
            "model_state": model.state_dict(), "encoder_state": encoder.state_dict(),
            "unit_type_to_id": dict(src["unit_type_to_id"]), "faction_to_id": dict(src["faction_to_id"]),
            "fresh": {"seed": int(seed), "vocabulary_sha256": file_sha256(vocabulary),
                      "parameters": {"model": sum(p.numel() for p in model.parameters()),
                                     "encoder": sum(p.numel() for p in encoder.parameters())}}}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--vocabulary", type=Path, required=True, help="the checkpoint whose vocabularies are kept")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--d-model", type=int, default=ARCH["d_model"])
    ap.add_argument("--layers", type=int, default=ARCH["num_layers"])
    ap.add_argument("--heads", type=int, default=ARCH["num_heads"])
    ap.add_argument("--d-ff", type=int, default=ARCH["d_ff"])
    ap.add_argument("--unit-row-version", type=int, default=None, help="default: the vocabulary checkpoint's")
    ap.add_argument("--weapon-target", type=int, default=None, help="default: the vocabulary checkpoint's")
    ap.add_argument("--attention-distance", action="store_true", help="the attention's distance term")
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error(f"{args.out} exists: a fresh network is not written over a file")
    arch = {"d_model": args.d_model, "num_layers": args.layers, "num_heads": args.heads, "d_ff": args.d_ff}
    ck = fresh_checkpoint(args.vocabulary, arch, args.seed, args.unit_row_version, args.weapon_target,
                          args.attention_distance)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    torch.save(ck, tmp)
    os.replace(tmp, args.out)
    counts = ck["fresh"]["parameters"]
    print(f"{args.out}: {arch}, unit rows {ck['unit_row_version']}, weapon target {ck['weapon_target']}, "
          f"distance term {ck['attention_distance']}; {counts['model'] + counts['encoder']:,} parameters "
          f"(the model's {counts['model']:,}, the input encoder's {counts['encoder']:,})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
