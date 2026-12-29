"""new_parts.py against a gradient that is known: a tiny network with a distance table plays three short games, and the table's own
gradient, as the learning pass has it, is what the reading's sums by distance must come to.

    python check_new_parts.py [--device cuda]           on the processor by the kernels built for it (tests/host_kernels.py)
"""
import argparse
import contextlib
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
sys.path[:0] = [str(TREE), str(TREE / "tools"), str(TREE / "tests"), str(HERE)]
import new_parts  # noqa: E402
import pair_sums  # noqa: E402
from helpers import pg_games  # noqa: E402

from tools.pg_positions import decisions_of, read_record  # noqa: E402

SHAPE = {"d_model": 128, "num_heads": 4, "d_ff": 128, "num_layers": 2}


@contextlib.contextmanager
def on_the_processor():
    import host_kernels

    def launch(hip, fn, grid, threads, args, device):
        host_kernels.launched(*fn, grid, threads, args)
    with host_kernels.on_the_host(), mock.patch.object(pair_sums, "launch", launch):
        yield


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--device", default="cpu")
    device, t0, root = ap.parse_args().device, time.time(), Path(tempfile.mkdtemp(prefix="turn_games_"))
    with mock.patch.dict(pg_games.TINY_ARCH, SHAPE):
        vocab, encoder, model = pg_games.tiny_network(turn_form=5, attention_distance=True)
        with torch.no_grad():
            model.turn_age_embed.weight.normal_(generator=torch.Generator().manual_seed(3))
        net = pg_games.save_network(root / "net.pt", vocab, encoder, model)
        records = pg_games.selfplay_games(net, root / "games", [(1, 13), (1, 52), (1, 102)], {52: (0, 2)})
    np.savez(root / "critic.npz", critic_step=np.array(3),
             **{g: np.linspace(-0.9, 0.9, len(decisions_of(read_record(p)))).astype(np.float32) for g, p in records.items()})
    kept, whole = {}, new_parts.Reading.run

    def run(self):
        self.autocast = self.turns.autocast = torch.float16              # the pass has it on the card alone
        kept["result"] = whole(self)
        return kept["result"]
    with on_the_processor() if device == "cpu" else contextlib.nullcontext(), mock.patch.object(new_parts.Reading, "run", run):
        new_parts.read(SimpleNamespace(net=net, critic=str(root / "critic.npz"), out=root / "parts.npz", games=[str(root / "games")], share=0.7,
                                       lam=0.9, streams=2, group_decisions=20, workers=1, device=device))
    with np.load(root / "parts.npz") as z:
        mine = sum(z[f"pairs {i}"].astype(np.float64).sum(0) for i in range(SHAPE["num_layers"])) @ new_parts.tables()["distance"] / z["sides"].sum()
    own = kept["result"]["total"]["model.distance_table"].double().cpu().numpy().reshape(len(mine), 64)
    own = np.concatenate([own[:, :17], own[:, 17:63].sum(1, keepdims=True), own[:, 63:]], axis=1)
    off = np.abs(mine - own).max() / np.abs(own).max()
    new_parts.show([root / "parts.npz"])
    shutil.rmtree(root, True)
    print(f"{time.time() - t0:.0f} s: the sums by distance are the table's own gradient but for {off:.1e} of its largest number")
    return 0 if off < 1e-3 else 1


if __name__ == "__main__":
    sys.exit(main())
