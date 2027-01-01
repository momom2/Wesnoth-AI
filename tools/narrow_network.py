"""A network whose feed-forward layers keep only the hidden neurons it uses. It
plays as its source does, for less computing.

A hidden neuron that is on (above the ReLU's zero) in none of the rows a
network reads adds nothing to them and learns nothing: its gradient is zero.
Training leaves many such neurons behind, more in some layers than in others
(training/metrics/narrow_ff_20261230/README.md), and the kernels compute them
all the same. The tool reads stored games, a turn at a time as the learning pass
does, and sums up for each hidden neuron its spread in the layer's output: the
variance of its value times the squared length of its column of the second
weight, over the hexes' rows, the units' and the rest's apart. Each layer keeps
its most used neurons: as many as leave out at most `--lost` of the spread of
any kind of row, rounded up to a multiple of 128, as the card's kernels want
(wesnoth_ai/hip_trunk.py). A neuron that is left out stands at its mean from
then on, in the second linear's bias.

What it costs is read on other games: the KL from the source's whole law to the
new network's at each decision, each with its own memory of the game. It is
printed and kept in the checkpoint (`narrowed`) with the count.

    python tools/narrow_network.py --checkpoint PI.pt --games ROUND/games_self --out NARROW.pt

The games are such as the network plays: its own, or its last rounds'. The
checkpoint has a hidden width a layer (`arch["d_ff"]` a list).
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from functools import partial
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.pg_game_pass import game_records  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import positions_of, read_record  # noqa: E402
from tools.sequence_setup import MEMORY_SLOTS, shape_of  # noqa: E402
from tools.turn_walk import TurnWalk  # noqa: E402
from wesnoth_ai.checkpoint_structure import model_state_of  # noqa: E402
from wesnoth_ai.hip_trunk import WIDE  # noqa: E402
from wesnoth_ai.model_output import TokenKind  # noqa: E402

KINDS = ("hexes", "units", "the rest")
SIDES_AT_ONCE = 4               # the game-sides whose turns a forward holds together


class LayerUse(NamedTuple):
    """A layer's hidden neurons over the rows read."""
    spread: torch.Tensor        # [kinds, hidden] of the layer's output, by kind of row
    mean: torch.Tensor          # [hidden] each one's value, over all rows
    never: int                  # how many were on in no row


class NeuronUse:
    """Sums up what a network's hidden neurons do in every forward made inside the block (on the processor, where the
    trunk's layers are torch's modules)."""

    def __init__(self, model: nn.Module):
        self.layers = list(model.encoder.layers)
        self.rows = torch.zeros(len(KINDS), dtype=torch.float64)
        self.sums = [torch.zeros(2, len(KINDS), layer.linear1.out_features, dtype=torch.float64) for layer in self.layers]
        self._embed, self._of, self._hooks = model.token_kind_embed, None, []

    def __enter__(self) -> "NeuronUse":
        self._hooks = [self._embed.register_forward_pre_hook(self._next_rows)]      # a forward begins with its rows' kinds
        self._hooks += [layer.linear1.register_forward_hook(partial(self._read, i)) for i, layer in enumerate(self.layers)]
        return self

    def __exit__(self, *_) -> None:
        for hook in self._hooks:
            hook.remove()

    def _next_rows(self, _module, args) -> None:
        kind = torch.full_like(args[0], len(KINDS) - 1)
        kind[args[0] == TokenKind.HEX], kind[args[0] == TokenKind.UNIT] = 0, 1
        self._of = nn.functional.one_hot(kind, len(KINDS)).double()
        self.rows += self._of.sum(0)

    def _read(self, i: int, _module, _args, out: torch.Tensor) -> None:
        f = out.detach().double().relu()
        self.sums[i] += torch.stack([self._of.T @ f, self._of.T @ f.square()])

    def layer(self, i: int) -> LayerUse:
        total, squares = self.sums[i]
        n = self.rows[:, None].clamp_min(1.0)
        lengths = self.layers[i].linear2.weight.detach().double().square().sum(0)
        return LayerUse(spread=(squares / n - (total / n).square()).clamp_min(0.0) * lengths,
                        mean=total.sum(0) / self.rows.sum(), never=int((squares.sum(0) == 0).sum()))


def most_used(spread: torch.Tensor, lost: float, step: int = WIDE) -> torch.Tensor:
    """The neurons that a layer keeps, in ascending order, by their `spread` [kinds, hidden]: as many of the most used as
    leave out at most `lost` of any kind's, rounded up to a multiple of `step`. A neuron's use is its largest share of a
    kind's spread."""
    share = spread / spread.sum(1, keepdim=True).clamp_min(1e-300)
    order = share.amax(0).argsort(descending=True, stable=True)
    left_out = share[:, order].flip(1).cumsum(1).flip(1)            # [kinds, hidden], by how many are kept
    enough = torch.nonzero((left_out <= lost).all(0))
    hidden = share.shape[1]
    kept = max(1, int(enough[0])) if len(enough) else hidden
    return order[:min(hidden, -(-kept // step) * step)].sort().values


def narrowed(ck: Dict, kept: Sequence[torch.Tensor], means: Sequence[torch.Tensor]) -> Dict:
    """`ck` with the hidden neurons `kept` of each layer alone, the others at their `means`."""
    state = dict(model_state_of(ck))
    for i, (on, mean) in enumerate(zip(kept, means)):
        first, bias, second, after = (f"encoder.layers.{i}.{n}" for n in (
            "linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias"))
        off = torch.ones(len(mean), dtype=torch.bool)
        off[on] = False
        state[after] = (state[after].double() + state[second][:, off].double() @ mean[off]).to(state[after].dtype)
        state[first], state[bias], state[second] = state[first][on].clone(), state[bias][on].clone(), state[second][:, on].clone()
    return {**ck, "arch": {**shape_of(ck), "d_ff": [len(on) for on in kept]}, "model_state": state}


def drawn_sides(records: Dict[str, Path], encoder, model, count: int, seed: int) -> List[List]:
    """The positions of `count` game-sides, one of each game drawn, the two sides in turn."""
    names, out = sorted(records), []
    random.Random(seed).shuffle(names)
    for name in names:
        if len(out) == count:
            break
        game = positions_of(read_record(records[name]), dict(encoder.unit_type_to_id), dict(encoder.faction_to_id), game=name,
                            verify=False, unit_row_version=encoder.unit_row_version, near=model.turn_form)
        side = game.sides[1 + len(out) % 2]
        if side:
            out.append(side)
    if len(out) < count:
        raise ValueError(f"{len(records)} games hold {len(out)} game-sides to read, not {count}")
    return out


@torch.no_grad()
def walked(network: Tuple, sides: Sequence[Sequence], teacher: Optional[Tuple] = None) -> Tuple[int, torch.Tensor]:
    """(the decisions, the sums over them of the KLs from the `teacher`'s law of the moves and from its win estimate, zeros
    without one) of `network` reading the game-sides."""
    walk = TurnWalk(*network, torch.device("cpu"), autocast=None, slots=MEMORY_SLOTS, recompute=False, value_loss=False)
    walk.teachers = () if teacher is None else (teacher,)
    decisions, kls = 0, torch.zeros(2, dtype=torch.float64)
    for at in range(0, len(sides), SIDES_AT_ONCE):
        part = sides[at:at + SIDES_AT_ONCE]
        _, read = walk.forward(part, [[0.0] * len(side) for side in part], [0.0] * len(part))
        decisions += read["decisions"]
        kls += read.get("law_kls", 0.0)
    return decisions, kls


def narrow_checkpoint(ck: Dict, records: Dict[str, Path], lost: float, sides: int, check_sides: int, seed: int = 0,
                      step: int = WIDE) -> Dict:
    """`ck` narrowed by what it uses in `sides` game-sides, read against itself on `check_sides` others."""
    source = network_of(ck, torch.device("cpu"))
    if not source[1].turn_form:
        raise ValueError("the count walks the games a turn at a time: a network that reads a side's turn as one sequence")
    drawn = drawn_sides(records, *source, sides + check_sides, seed)
    with NeuronUse(source[1]) as use:
        decisions, _ = walked(source, drawn[:sides])
    layers = [use.layer(i) for i in range(len(use.layers))]
    kept = [most_used(layer.spread, lost, step) for layer in layers]
    out = narrowed(ck, kept, [layer.mean for layer in layers])
    out["narrowed"] = {"lost": lost, "sides": sides, "decisions": decisions, "rows": [int(n) for n in use.rows],
                       "from": [len(layer.mean) for layer in layers], "never_on": [layer.never for layer in layers]}
    if check_sides:
        read, kls = walked(network_of(out, torch.device("cpu")), drawn[sides:], teacher=source)
        out["narrowed"].update(check_decisions=read, kl=float(kls[0]) / read, value_kl=float(kls[1]) / read)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--games", type=Path, nargs="+", required=True, help="directories of game records")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lost", type=float, default=1e-4, help="the share of any kind of row's spread that a layer may leave out")
    ap.add_argument("--sides", type=int, default=64, help="the game-sides to count over")
    ap.add_argument("--check-sides", type=int, default=16, help="the game-sides to read the KL on")
    ap.add_argument("--seed", type=int, default=0, help="of the draw of the games")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error(f"{args.out} exists: a narrowed network is not written over a file")
    torch.set_num_threads(args.threads)
    from tools.eval_provenance import file_sha256
    ck = narrow_checkpoint(torch.load(args.checkpoint, map_location="cpu", weights_only=True), game_records(args.games),
                           args.lost, args.sides, args.check_sides, args.seed)
    ck["narrowed"]["source_sha256"] = file_sha256(args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    torch.save(ck, tmp)
    os.replace(tmp, args.out)
    print(f"{args.out}: hidden {ck['arch']['d_ff']}, {ck['narrowed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
