"""Grow a network: a wider one that plays exactly as it does, to go on learning from.

    python tools/grow_network.py --checkpoint pi.pt --out wide.pt --times 2 --seed 20261229 [--attention-distance]

With `--times` T the stream between the layers, a layer's heads and hidden units, and the memory are T times as wide. Each
number of the source is held T times over there. A weight matrix between two such places is T times as wide and as high, and
one entry in T of it is set: a unit finds each of its inputs in T copies and reads one of them, drawn at random for every
weight of every copy of the unit; the other copies' weights are 0.

So each copy of a unit computes what the source's unit does, through the layer norms too (T copies have the mean and the
variance of one). The policy, the win estimate and the memory are the source's, to the rounding. But no two copies of a unit
read alike or are read alike, so their gradients differ from the first step on, and the zeros learn as any weight does.

This is the widening of Net2Net (Chen, Goodfellow and Shlens 2016, https://arxiv.org/abs/1511.05641), which divides the
weights among the copies evenly and adds noise so that they part. OpenAI Five grew so while it trained, from 43.8 to 156.7
million parameters (https://arxiv.org/abs/1912.06680).

The number of layers stays. `--attention-distance` gives a network without it the distance term
(wesnoth_ai/attention_distance.py), at 0, which changes nothing either until it learns.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.sequence_setup import build_modules, shape_of  # noqa: E402
from wesnoth_ai.checkpoint_structure import checkpoint_structure, model_state_of, saved_structure  # noqa: E402

WIDER = ("d_model", "num_heads", "d_ff")            # of the shape; the heads keep their own width
# Weights whose rows, or columns, are several streams side by side: the queries, keys and values; the memory's gate, which
# reads the trunk's row and the slot's old state.
PARTS = {"self_attn.in_proj_weight": (3, 1), "self_attn.in_proj_bias": (3,), "slot_memory.gate.weight": (1, 2)}
POINTER = ("target_q_proj.weight", "target_k_proj.weight")   # their product is over the root of the stream's width


def held(t: torch.Tensor, dim: int, times: int, parts: int = 1) -> torch.Tensor:
    """`times` copies of each part of `t` along `dim`, side by side."""
    return torch.cat([copy for part in t.chunk(parts, dim) for copy in [part] * times], dim)


def reading(t: torch.Tensor, times: int, parts: int, draw: torch.Generator) -> torch.Tensor:
    """A weight [out, in] over an input that is `held`: each entry at one of its input's copies, drawn at random."""
    width = t.shape[1] // parts
    column = torch.arange(t.shape[1])
    at = (column // width * times + torch.randint(times, t.shape, generator=draw)) * width + column % width
    return torch.zeros(t.shape[0], t.shape[1] * times, dtype=t.dtype).scatter_(1, at, t)


def grown_state(source: Mapping[str, torch.Tensor], wide: nn.Module, times: int, draw: torch.Generator) -> Dict[str, torch.Tensor]:
    """The state of `wide`, a module of the grown shape, that computes what `source` does. A tensor that the source does not
    have stays as `wide` has it."""
    linear = {f"{name}.weight" for name, m in wide.named_modules() if isinstance(m, nn.Linear)}
    out = {}
    for name, new in wide.state_dict().items():
        if name not in source:
            out[name] = new
            continue
        t = old = source[name]
        parts = next((p for end, p in PARTS.items() if name.endswith(end)), (1,) * old.dim())
        for dim in range(old.dim()):
            if new.shape[dim] == old.shape[dim]:
                continue
            reads = dim == 1 and (name in linear or name.endswith("in_proj_weight"))
            t = reading(t, times, parts[1], draw) if reads else held(t, dim, times, parts[dim])
        if name.endswith(POINTER):
            t = t * times ** -0.25
        if t.shape != new.shape:
            raise ValueError(f"{name}: {tuple(old.shape)} does not grow {times} times to {tuple(new.shape)}")
        out[name] = t.clone()
    left = set(source) - set(out)
    if left:
        raise ValueError(f"the grown network has no place for {sorted(left)}")
    return out


def grow_checkpoint(ck: Dict, times: int, seed: int, attention_distance: bool = False) -> Dict:
    """`ck` as a checkpoint of a network `times` times as wide."""
    if times < 2:
        raise ValueError(f"a network grows 2 times or more, not {times}")
    arch, structure = shape_of(ck), saved_structure(ck)
    arch.update({k: [times * n for n in arch[k]] if isinstance(arch[k], list) else times * arch[k] for k in WIDER})
    encoder, model = build_modules(ck["unit_type_to_id"], ck["faction_to_id"], torch.device("cpu"), arch,
                                   unit_row_version=structure["unit_row_version"], weapon_target=structure["weapon_target"],
                                   attention_distance=structure["attention_distance"] or attention_distance,
                                   turn_form=structure["turn_form"])
    draw = torch.Generator().manual_seed(seed)
    model.load_state_dict(grown_state(model_state_of(ck), model, times, draw))
    encoder.load_state_dict(grown_state(ck["encoder_state"], encoder, times, draw))
    return {**ck, "arch": arch, **checkpoint_structure(model, encoder), "model_state": model.state_dict(),
            "encoder_state": encoder.state_dict(),
            "grown": {"times": times, "seed": seed, "parameters": sum(p.numel() for m in (model, encoder) for p in m.parameters())}}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--times", type=int, required=True, help="how many times as wide")
    ap.add_argument("--seed", type=int, required=True, help="of the draw of which copy each weight reads")
    ap.add_argument("--attention-distance", action="store_true", help="add the distance term, at 0")
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error(f"{args.out} exists: a grown network is not written over a file")
    from tools.eval_provenance import file_sha256
    ck = grow_checkpoint(torch.load(args.checkpoint, map_location="cpu", weights_only=True), args.times, args.seed,
                         args.attention_distance)
    ck["grown"]["source_sha256"] = file_sha256(args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    torch.save(ck, tmp)
    os.replace(tmp, args.out)
    print(f"{args.out}: {ck['arch']}, {ck['grown']['parameters']:,} parameters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
