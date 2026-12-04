"""A checkpoint of another shape with freshly initialised weights, in the
loop's checkpoint format: every key of the source checkpoint (its
vocabulary, its structure flags) but the shape and the two states.
For timing only: the weights are random. CPU.

usage: make_random_ckpt.py <repo root> <source pi.pt> <out.pt> d_model layers heads d_ff [distance]

With `distance`, the network has the attention's distance term, its table
at random (unit scale) so that the term is not a table of zeros.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from tools.sequence_setup import ARCH, build_modules  # noqa: E402
from wesnoth_ai.checkpoint_structure import saved_structure  # noqa: E402

src, out = Path(sys.argv[2]), Path(sys.argv[3])
d_model, layers, heads, d_ff = (int(v) for v in sys.argv[4:8])
distance = len(sys.argv) > 8 and sys.argv[8] == "distance"
ck = torch.load(src, map_location="cpu", weights_only=True)
torch.manual_seed(20261204)
arch = {k: int(ck["arch"][k]) for k in ARCH}
arch.update(d_model=d_model, num_layers=layers, num_heads=heads, d_ff=d_ff)
structure = saved_structure(ck)
encoder, model = build_modules(ck["unit_type_to_id"], ck["faction_to_id"], torch.device("cpu"), arch,
                               unit_row_version=structure["unit_row_version"],
                               weapon_target=structure["weapon_target"], attention_distance=distance)
if distance:
    with torch.no_grad():
        model.distance_table.normal_()
new = dict(ck)
new["attention_distance"] = distance
new["arch"] = {**ck["arch"], **arch}
new["model_state"] = model.state_dict()
new["encoder_state"] = encoder.state_dict()
out.parent.mkdir(parents=True, exist_ok=True)
torch.save(new, out)
n_model = sum(p.numel() for p in model.parameters())
n_encoder = sum(p.numel() for p in encoder.parameters())
src_model = sum(v.numel() for v in ck["model_state"].values() if hasattr(v, "numel"))
src_encoder = sum(v.numel() for v in ck["encoder_state"].values() if hasattr(v, "numel"))
print(f"source: model {src_model:,} + input encoder {src_encoder:,} = {src_model + src_encoder:,} "
      f"(state entries, buffers included)")
print(f"{out.name}: shape {arch}; model {n_model:,} + input encoder {n_encoder:,} = {n_model + n_encoder:,} "
      f"parameters; {out.stat().st_size / 2 ** 20:.0f} MB on disk")
