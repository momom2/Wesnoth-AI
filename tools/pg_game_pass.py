"""One gradient pass over a round's logged games, through whole game-sides
(docs/simple_loop_prereg_20261117.md; the rulings are in
docs/training_dynamics_theory_20261111.md, "The user's decisions").

For every game-side the checkpoint played (theta_k, at the pass's memory
slots, under the temperature-1 procedure with no offset), the pass sums

    sum_t w_t grad log pi(a_t | h_t)  -  sum_t grad CE(value head, z)

and divides by the game-sides: z the side's result (+1 a win, -1 a loss, 0
a game without a winner), log pi the masked joint law the player sampled
from (wesnoth_ai/pg_loss.py), refused decisions included as shadow rows
(tools/pg_positions.py).

The weight w_t is generalised advantage estimation's (`lambda_weights`,
wesnoth_ai/pg_loss.py), with no discount and the result as the only
reward, over the value head's readings v_t logged when each decision was
taken:

    w_t = sum_{k>=0} lam^k (v_{t+k+1} - v_{t+k}),

the reading after a side's last decision being z. At lam = 1 (the default)
it is z - v_t: v_t is a function of the history before a_t, so the first
sum is an unbiased policy gradient. Under 1 the later readings stand in for
part of the result, each later change counting for lam times the one before
it: the weight is less noisy, and the gradient is biased by whatever the
readings get wrong. With `both_estimates` the reading v_t is the mean of the
side's own and of the other side's latest one, sign turned
(`both_sides_estimates`, wesnoth_ai/pg_loss.py): both are functions of the
history before a_t, so at lam = 1 the first sum stays unbiased. They are
taught on games between equals. With `opponent_edge` the estimates of a game
against another network are those of a player as much better than it as the
games against it here say (`with_edge`, `fitted_edge`, wesnoth_ai/pg_loss.py):
else a favourite's fair gamble would count as costing nothing. So is the
estimate that stands for the result of a game that ended as decided
(tools/decided_games.py).

With `critic_estimates` neither player's readings weigh the decisions but a
critic's, a network of its own that training alone uses, sees the whole board
and learns from every decision (tools/critic.py, which wrote them). It has read
the board before and right after each decision of both sides, so a change is one
decision's and nobody else's, the end of a turn's too, and the sum runs over
both sides' decisions in the order they were played:

    w_t = sum_{k>=0} lam^k (after_{t+k} - before_{t+k}).

Where the play drew more moves like the one it made (tools/decision_log.py: the
same unit's walks, or recruits), the critic has read what each of them leads to
as well, and all of them are weighed by its word right after them, each against
the mean of them all (`weights_beside`, wesnoth_ai/pg_loss.py); lam then has no
part in it. So such a decision teaches where the unit goes or what is recruited,
not that this unit acts now. Where every draw was the move played, or there is
none like it, the decision teaches nothing. With `came_after` the move played
weighs that share of w_t more, at every decision: what came after it says
something of fights, of ends and of which unit acts too, but with all the dice in
between, so a small share is right (docs/small_like_prereg_20261231.md).

With `near_hexes` the last part of a walk, where the unit goes given that it
walks now, is not credited with all of w_t but with the changes of its own unit,
of fights against it and of what happens within that many hexes of where it set
out (wesnoth_ai/near_credit.py): those farther away tell nothing of it. They
weigh `near_share` in place of `came_after` or of the whole. Where more of the unit's
walks were drawn, those say how good the walk itself was, and only the changes after
it count here: its own holds the same with more noise, and above all what the word
changes by wherever the unit walks. Which unit acts, and that it walks, is weighed by
w_t as before.

With `dear_share` w_t weighs that share of itself on the parts of a decision where
a change costs the most strength and the returns promise little: whether a unit, a
recruit or the end is next, whether a unit attacks or walks, and what is recruited
and where (training/metrics/lesson_truth_20261230/README.md, "Credit by part").
Each part's gradient keeps its sign, so this sets the parts' steps, not their aim.

The memory's gradient is not cut: a group of game-sides runs from each
side's first decision to its last as one graph, so a write is credited
with every later decision of its side. Each time step's forward is
recomputed in the backward pass (torch.utils.checkpoint), and between a
step's two forwards nothing of it waits on the device: its inputs are
staged again from the positions, which the loader holds in main memory,
and the memory states it read wait there too (`_HeldMemories`). So the
device holds the weights, the gradient and one step's activations, however
long the group. The pass's total waits in main memory, and a group's
gradient is let go before the next group's is computed. With
`recompute_layers_from` each layer of the trunk is
recomputed in turn as well, in the steps of at least that many tokens
(WesnothModel.recompute_layers_from): the device then holds one layer's
activations of such a step, for one forward more of its trunk. The two
ways compute one gradient, and a caller that reads the device's room may
choose between them a group at a time (`keep_layers_together`).

With `rows_under` the trunk of a network that reads turns goes back over
drawn rows only (`DrawnRows`, wesnoth_ai/turn_trunk.py): the gradient is
right on average, a little noisier, and takes less time. The number is the
length of a row's gradient, of the summed loss before the loss scale, from
which the row always counts. The natural step's products go over every row.

With `played_memories` a group is walked once, from each side's last
decision to its first (`_walk_back`). The first of the two forwards above
gives the backward nothing but the memories the decisions read, and the
play had them: it kept them beside the records (tools/memory_log.py). So
each decision has one forward, at the memory it read in play, and its
backward at once, which hands the decision before it the loss's gradient
in that memory. It is the same uncut gradient, taken where the play was
and not where a forward of the pass's own would be: the two differ by the
rounding of the player's batches and of a float16 row. A group with a
game-side whose memories the play did not keep has the two forwards.

Game-sides are dealt to groups longest first, at most
`streams` to a group and at most `group_decisions` decisions (a game-side
longer than that is a group of its own), so a group's rows stay near
`streams` for most of its steps.

With `natural_kl` the pass also makes the policy's natural step along its
gradient, of that KL a decision (wesnoth_ai/natural_step.py), which the step
tool then takes in Adam's place. The metric that the groups' gradients tell,
METRIC_GROUPS of them at least where there are as many, gives a first solution of F x = gradient, and
`natural_products` products with the policy's own Fisher matrix F correct it
(wesnoth_ai/fisher_solve.py, tools/policy_curvature.py), each over as many
game-sides as `natural_games` games have, drawn by the checkpoint's digest.
No two see the same ones: a direction that some games happen to find flat
would be followed too far. As many others read the KL that the step makes,
and its length goes by that. Those that another network played (a past self's)
come first, since the gradient has nothing from them: a step leans towards
what its own games happened to show, so on them it looks longer than it is.
The groups' gradients tell F only where a credit goes to a whole decision. The
moves drawn beside the one played weigh on where a unit goes or what is
recruited and on nothing else: under them a gradient's covariance is that
lesson's own noise, and a metric told by it throws the rest of the policy far.
So with such moves SIGN_GROUPS of the groups are gone over once more, under
credits that know nothing of the game, a sign drawn for each decision: those
gradients have F for a covariance, whatever the lesson weighs.
`settled` names directions, a file each, along which matches have told how far
to go: what of the step lies along them in the metric F is taken out of it
(`fisher_solve.conjugate_to`), so the lesson moves the network only where
games have not yet judged. That takes a product for each of them, over a
quarter of the game-sides of the others, the same ones for all.

The value head is trained on the same games: at every decision, the
cross-entropy of its categorical law against z projected on its atoms, on
the trunk's global row detached (WesnothModel.value_logits_detached). Only
the value head and the material projection receive that gradient, and no
other parameter's gradient depends on it.

With `value_sweeps` the head has no gradient: the pass keeps the rows it read
and, at its end, teaches it on them by many steps (`taught`,
wesnoth_ai/value_teaching.py), over the checkpoint's games against itself. In a
game against another network a result says as much about that one. The step tool
then adds what the teaching moved.

A game-side another network played (a past self, in the games against one)
is left out and counted. A game-side of this checkpoint that was not
played as the pass's player (another procedure, memory size or a memory
reset each turn) is refused.

Exact checks fail the pass (exit 3), its sums written beside the output
as `<out stem>.refused.pt`:
- every decision the logs hold for the trained game-sides was trained;
- the replay identity: with d = logged log p - the pass's log p at each
  decision, half the mean of d squared is at most `replay_kl_limit`. It is
  the second-order reading of the KL from the law that played to the law
  the pass differentiates. Under float16 serving it read 5.7e-6 on round
  22's 2.45 million decisions and 5.8e-6 on 7,878 here; the limit is 1e-4,
  a root mean square d of 0.014 nats. The mean of d itself, the unbiased
  estimate tools/pg_pass.py holds to that limit over 5,000 games, is
  reported as `kl` and not held to it: over one round's decisions its
  sampling error is of the limit's order (it read 1.1e-4 on those 7,878).

And a third under `played_memories`, where the replay identity says nothing
of what the decisions wrote: the memory the pass writes at a decision must
be the one the side's next decision read in play. A side's gap is the
largest of these differences, squared, over the mean square of the memory's
own changes from one decision to the next, and `memory_gap`, the largest of
the game-sides', is at most MEMORY_GAP_LIMIT. On the tests' games it reads
2e-5, and 0.09 to 18 for a side whose rows are one decision out of place or
one of whose rows is the one before it, which the replay identity there
does not see. A refused decision wrote nothing in play: a side where the
next decision read anything else than it did stops the pass.

The log has a line of what the replay of a start's games counted
(tools/pg_positions.py): a warning when a count that should read 0 does not.

A pass that is stopped (the loop's runner stops it while the user's
programs hold the card and runs the same command again; a restart of the
machine) goes on from its last partial save, `<out stem>.partial.pt`:
tools/pg_partial.py says when a save is made, what a stop loses and which
saves are refused. On the CPU the result is then the same bit for bit,
its times aside (tests/test_pg_game_pass.py). On the card it is only as
exact as the card's backward is from one run to the next. The readings of
that are of the teaching's pass: a group's gradient taken in six fresh
processes, three of them under --copies-in-queue and three with each copy
waited for, was the same to the bit but for encoder.end_turn_token, whose
gradients the card then added in no fixed order: up to 83 of its 1,024
elements moved, by up to 555 float32 spacings, under both alike
(training/metrics/pause_f_20261219/README.md, "Its reading, by its rule").
Since then each row a step reads several times is looked up by calls whose
backward adds in a fixed order, and all of it (wesnoth_ai/tables.py).
No reading of the loop's own pass taken twice on the card is recorded.

Under --copies-in-queue the pass starts only in a process whose runtime
settings are that mode's (exit 1 otherwise): scripts/local_machine.py,
`tool_env`, makes them from the flag in the command. The mode says how the
card is waited for and is no part of the pass's config, so a partial save
is taken up under either: the readings above are one gradient in both.

grad.pt holds:

    names, total     the ascent direction per parameter (float32)
    game_sides, games, decisions, skipped_sides
    groups           per group: its game-sides, decisions, steps, seconds,
                     loss scale and its own gradient's norm per game-side
    norm             the total's norm
    norm_by_group    its norm over each group of parameters
                     (wesnoth_ai/param_groups.py): the value head's is the
                     cross-entropy's gradient, the others' the policy's
    replay           kl, half_mean_square, mean_abs, max_abs, limit; memory_gap
                     where groups were walked back
    value            the mean cross-entropy and the mean squared error of
                     the head's expectation against z, before the step
    weight           lam, both_estimates, under `opponent_edge` how much better than
                     each opponent, the weights' mean square and what it
                     is at lam = 1 over the side's own estimates
    step, natural    under --natural-kl, the policy's natural step by parameter,
                     and its figures: `kl` asked, `read`, the KL that games of no
                     product read of it, `slope`, its product with the gradient,
                     `gains`, the gradient's product with the solution after none,
                     one, ... all of the products with F, `stretch`, the KL read
                     over the one that the products told, `decisions` that read
                     it, `seconds`
    value_step       under --value-sweeps, what the teaching moved of the value
                     head, by parameter; its figures are `value`'s `taught`
    loss_scale, rate, checkpoint_sha256, config
    seconds, peak_memory_mb   this start's, and each stopped start's up to
                     its last save (what it did after that is done again)

and grad.json its scalars.

    python tools/pg_game_pass.py --checkpoint pi.pt --games DIR [DIR ...] --out grad.pt \\
        --device cuda --fp16 --packed-trunk --workers 6
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.critic import beside_in, estimates_in  # noqa: E402
from tools.early import give_way, started_early, wait_for_turn  # noqa: E402
from tools.memory_log import memory_path, read_memories  # noqa: E402
from tools.pg_loss_scale import LossScale  # noqa: E402
from tools.pg_partial import (SAVE_MINUTES, drop_partial, partial_of, pass_identity, pass_state, peak_mb,  # noqa: E402
                              save_progress)
from tools.pg_pass import REPLAY_KL_LIMIT, load_network, stage_step  # noqa: E402
from tools.pg_positions import (RECORD_SUFFIX, SELF_PLAY_PROCEDURE, ForeignGameError, PositionLoader,  # noqa: E402
                                disagreements, foreign_sides, logged_estimates, record_facts, start_processes)
from tools.pg_schedule import PGMemoryRouter  # noqa: E402
from tools.policy_curvature import ROWS_UNDER, SCALE, PolicyCurvature, PolicyWalk  # noqa: E402
from tools.turn_walk import ROWS, TurnWalk  # noqa: E402
from wesnoth_ai.fisher_solve import conjugate_to, solve  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run, to_device, to_host  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.natural_step import Metric, Preconditioner  # noqa: E402
from wesnoth_ai.near_credit import NO_EVENT, near_changes  # noqa: E402
from wesnoth_ai.param_groups import GROUP_ORDER, OWN_LOSS, group_of, named_model_parameters  # noqa: E402
from wesnoth_ai.pg_loss import (  # noqa: E402
    READINGS, PartWeights, add_readings, both_sides_estimates, fitted_edge, lambda_weights, later_changes, own_turns,
    signed_loss, weights_beside, with_edge,
)
from wesnoth_ai.sequence_streams import GameSide, Step  # noqa: E402
from wesnoth_ai.server_priors import KIND_ATTACK, KIND_MOVE  # noqa: E402
from wesnoth_ai.turn_trunk import DrawnRows  # noqa: E402
from wesnoth_ai.value_teaching import ReadSide, taught  # noqa: E402

log = logging.getLogger("pg_game_pass")

Said = Sequence[Tuple[int, float]]      # (its place in the game's log, the logged value estimate) of a game-side's decisions
EXIT_REFUSED = 3
METRIC_GROUPS = 48          # tell the natural step's metric: with more groups than twice that, not each one
SIGN_GROUPS = 8             # as many, under credits of a drawn sign, where the lesson weighs moves drawn beside
MEMORY_GAP_LIMIT = 0.01     # a difference a tenth of the memory's own change from one decision to the next


class GamePassRefused(RuntimeError):
    """An exact check failed; `result` carries the pass's sums."""

    def __init__(self, result: Dict, why: str):
        super().__init__(why)
        self.result = result


@dataclass
class GamePassConfig:
    streams: int = 32                       # game-sides a group holds at most
    group_decisions: int = 8192             # decisions a group holds at most (a longer game-side goes alone)
    slots: int = 64                         # the memory size the player played at
    workers: int = 0                        # replay processes (0: on the calling thread)
    fp16: bool = False                      # the device's float16 autocast, loss-scaled (CUDA only)
    packed: Optional[bool] = None           # None: the trunk the forward picks
    recompute: Optional[bool] = None        # recompute each step in the backward pass (default: on CUDA)
    # And each trunk layer in turn, in the recomputed steps of at least this many tokens (0: all; None: none).
    recompute_layers_from: Optional[int] = None
    verify: bool = True                     # check the records' fingerprints while replaying
    procedure: str = SELF_PLAY_PROCEDURE    # the procedure every trained game-side was played under
    replay_kl_limit: float = REPLAY_KL_LIMIT
    value_loss: bool = True                 # train the value head on z (module docstring)
    lam: float = 1.0                        # the weight's lambda (`lambda_weights`); 1: z - v_t
    both_estimates: bool = False            # v_t averages both sides' readings (`both_sides_estimates`)
    opponent_edge: bool = False             # v_t knows how much better than its opponent the network is (`with_edge`)
    critic_estimates: Optional[str] = None  # the changes are a critic's, from this file (tools/critic.py)
    came_after: float = 0.0                 # where moves were drawn beside: the share of w_t that the one played weighs besides
    near_hexes: int = 0                     # where a walk goes is credited with its unit's changes and those this near its start (0: with all)
    near_share: float = 1.0                 # how much these weigh, beside drawn moves or without
    dear_share: float = 1.0                 # of w_t on a decision's dear parts (`GamePass._parts`)
    played_memories: bool = False           # walk back over the memories the play kept (module docstring)
    turn_rows: int = ROWS                   # rows a forward holds at most, of a network that reads turns (turn_walk.py)
    rows_under: float = 0.0                 # the way back goes over drawn rows, those of a gradient this long always (0: over all)
    loss_scale: Optional[Dict] = None       # what the pass before reported of its loss scale: this one goes on from it
    natural_kl: float = 0.0                 # the KL a decision of the policy's natural step (0: none is made)
    natural_products: int = 4               # products with the Fisher matrix that the step is solved with
    natural_games: int = 8                  # games' worth of game-sides each of them is taken over, and as many that read the step's KL
    settled: Tuple[str, ...] = ()           # files of directions that the natural step leaves out: games have told how far to go there
    value_sweeps: int = 0                   # times the value head is taught the round's decisions (0: one gradient of `value_loss`)
    value_lam: float = 0.95                 # what it is taught at each: the lambda-return at this lambda (value_teaching.py)
    value_lr: float = 5e-4                  # Adam's rate at the teaching's first step


def _numbers(weight: Union[float, List[float], PartWeights]) -> Sequence[float]:
    """A decision's weights as plain numbers, of its parts the last one's alone."""
    if isinstance(weight, PartWeights):
        return [*weight.moves, weight.parts[-1]]
    return weight if isinstance(weight, list) else (weight,)


def deal_groups(lengths: Dict[GameSide, int], streams: int, group_decisions: int) -> List[List[GameSide]]:
    """The game-sides in groups, longest first (ties by name): a group
    closes at `streams` game-sides or when the next would take it past
    `group_decisions` decisions. A game-side without a decision is left
    out."""
    if streams < 1 or group_decisions < 1:
        raise ValueError(f"streams and group_decisions must be positive, got {streams} and {group_decisions}")
    order = sorted((g for g, n in lengths.items() if n > 0), key=lambda g: (-lengths[g], g.file, g.side))
    groups: List[List[GameSide]] = []
    held = 0
    for g in order:
        if not groups or len(groups[-1]) >= streams or held + lengths[g] > group_decisions:
            groups.append([])
            held = 0
        groups[-1].append(g)
        held += lengths[g]
    return groups


def own_sides(facts: Dict[str, Dict[int, dict]], checkpoint_sha256: str, slots: int,
              procedure: str) -> Tuple[Dict[GameSide, dict], int]:
    """(the facts of the game-sides `checkpoint_sha256` played, the number
    of game-sides another network played). One of the checkpoint's own that
    was not played as the pass's player, or whose result its record's winner
    contradicts, is refused."""
    mine = {g: {s: f for s, f in sides.items() if f["checkpoint_sha256"] == checkpoint_sha256}
            for g, sides in facts.items()}
    others = sum(len(sides) for sides in facts.values()) - sum(len(sides) for sides in mine.values())
    bad = foreign_sides(mine, checkpoint_sha256, slots, procedure)
    if bad:
        shown = "; ".join(f"{g.file} side {g.side}: {why}" for g, why in sorted(bad.items())[:5])
        raise ForeignGameError(f"{len(bad)} of the checkpoint's game-sides were not played at {slots} slots "
                               f"under {procedure}: {shown}")
    out = {}
    for game, sides in mine.items():
        for side, f in sides.items():
            z = f["z"]
            if z and (int(f["winner"]) == side) != (z > 0):
                raise ForeignGameError(f"{game} side {side}: the record's winner {f['winner']} contradicts "
                                       f"its result {z:+.0f}")
            out[GameSide(game, side)] = f
    return out, others


class _HeldMemories:
    """The memories a recomputed step reads, for its two forwards: the
    router's tensor, in the graph, for the first; from `release` on, a copy
    in main memory, which the second forward reads back. The values are the
    same, so the recomputed activations are."""
    __slots__ = ("counts", "padded", "host", "requires_grad")

    def __init__(self, mems: MemoryBatch):
        self.counts, self.padded = mems.counts, mems.padded
        self.host = to_host(mems.padded.detach())
        self.requires_grad = bool(mems.padded.requires_grad)

    def release(self) -> None:
        """The first forward is done: the device's tensor is let go."""
        self.padded = None

    def on(self, device: torch.device) -> MemoryBatch:
        padded = self.padded
        if padded is None:
            # A leaf that asks for a gradient where the first forward's
            # tensor did, so that the second forward saves the same tensors
            # in the same order (the checkpoint matches them by order).
            padded = to_device(self.host, device, pin=False).detach().requires_grad_(self.requires_grad)
        return MemoryBatch(padded=padded, counts=self.counts)


class GamePass:
    """The pass of the module docstring over `records` (game name -> record
    path). Given `network`, an (encoder, model) on `device`, the pass
    differentiates it where it stands and reads no checkpoint
    (tools/pg_teach.py, whose pass also picks its game-sides and its
    weights: `_sides`, `_weights`)."""

    both_ends = False           # the positions say what lays their board for its other end (tools/pg_positions.py)

    def __init__(self, checkpoint_path: Optional[Path], records: Dict[str, Path], device: torch.device,
                 config: GamePassConfig = GamePassConfig(), network=None):
        from tools.eval_provenance import file_sha256
        give_way()
        pool = start_processes(config.workers)             # they load while this process does
        self.config, self.device, self.records = config, device, records
        self.checkpoint_sha256 = None if network is not None else file_sha256(checkpoint_path)
        self.encoder, self.model = network if network is not None else load_network(checkpoint_path, torch.device("cpu"))
        facts = record_facts(dict(records), pool=pool)
        self.sides, self.skipped = self._sides(facts)
        self.lengths = {g: int(f["decisions"]) for g, f in self.sides.items()}
        self.others = {g: int(f["decisions"]) for g, f in ((GameSide(name, s), f) for name, of in facts.items() for s, f in of.items())
                       if g not in self.sides}
        self.z = {g: float(f["z"]) for g, f in self.sides.items()}
        self.groups = deal_groups(self.lengths, config.streams, config.group_decisions)
        if not self.groups:
            raise ValueError("the checkpoint played no decision of these games")
        games = {g.file for group in self.groups for g in group}
        self.loader = PositionLoader({g: records[g] for g in games}, dict(self.encoder.unit_type_to_id),
                                     dict(self.encoder.faction_to_id), verify=config.verify,
                                     unit_row_version=self.encoder.unit_row_version, near=self.model.turn_form,
                                     pool=pool, both_ends=self.both_ends)
        if started_early():
            self.loader.prefetch(sorted({g.file for group in self.groups[:2] for g in group}))
        wait_for_turn()                                     # the rest needs the card, or the critic's file
        if network is None:
            self.encoder.to(device), self.model.to(device)
        self.named = named_model_parameters(self.model, self.encoder)
        self.critic, self.beside = ((None, {}) if config.critic_estimates is None else
                                    (read(Path(config.critic_estimates)) for read in (estimates_in, beside_in)))
        self.edges: Dict[str, float] = {}                   # by game against another network: how much better this one is
        self.opponents: Dict[str, Dict] = {}                # the same by opponent, with the games it was read on
        if config.opponent_edge:
            self._fit_edges(facts, pool)
        cuda = device.type == "cuda"
        self.autocast = torch.float16 if cuda and config.fp16 else None
        self.recompute = cuda if config.recompute is None else bool(config.recompute)
        self.model.recompute_layers_from = config.recompute_layers_from if self.recompute else None
        self.loss_scale = None
        if config.fp16:
            self.loss_scale = LossScale() if config.loss_scale is None else LossScale.after(config.loss_scale)
        # A network that reads a side's turn as one sequence has a walk of its own (tools/turn_walk.py).
        self.turns = (TurnWalk(self.encoder, self.model, device, autocast=self.autocast, slots=config.slots,
                               recompute=self.recompute, value_loss=config.value_loss and not config.value_sweeps, rows=config.turn_rows)
                      if self.model.turn_form else None)
        if config.value_sweeps:
            if self.turns is None or self.model.has_value_material or not (config.both_estimates and config.value_loss):
                raise ValueError("the value head is taught by many steps for a network that reads turns, without the material's "
                                 "input, whose lesson reads both sides' estimates")
            self.turns.read_rows = True
        self.metric, self.sign = None, None                     # sign: the size of the credits drawn for the metric; None: the lesson's own
        if config.natural_kl > 0:
            if self.turns is None:
                raise ValueError("the natural step is made for a network that reads turns only (tools/policy_curvature.py)")
            self.metric = Metric({n: p.shape for n, p in self.policy.items()})
        self.settled = [torch.load(p, map_location="cpu", weights_only=True) for p in config.settled]
        if self.settled and (self.metric is None or any(set(w) != set(self.policy) for w in self.settled)):
            raise ValueError("what games have settled is left out of a natural step, by directions over all the policy's parameters")
        if (config.near_hexes or config.dear_share != 1) and (self.turns is None or self.critic is None):
            raise ValueError("a decision is credited by parts with a critic's word, for a network that reads turns only")
        if config.played_memories:
            kept = sum(self._kept(g) for g in self.groups)
            (log.info if kept == len(self.groups) else log.warning)(
                "the play kept the memories of %d of %d groups: the others have two forwards a decision",
                kept, len(self.groups))

    def _kept(self, group: Sequence[GameSide]) -> bool:
        """Whether the play kept the memories of every game-side of `group`."""
        return all(memory_path(self.records[g.file].parent, g.file, g.side).exists() for g in group)

    def _sides(self, facts: Dict[str, Dict[int, dict]]) -> Tuple[Dict[GameSide, dict], int]:
        """(the facts of the game-sides the pass trains, the number left
        out): the checkpoint's own (`own_sides`)."""
        return own_sides(facts, self.checkpoint_sha256, self.config.slots, self.config.procedure)

    def _fit_edges(self, facts: Dict[str, Dict[int, dict]], pool) -> None:
        """How much better the checkpoint is than each other network it
        played, by the results of these games and what both sides' estimates
        said at the start of each of its turns. Each game counts once."""
        against: Dict[str, List[GameSide]] = {}
        for g in self.sides:
            other = facts[g.file].get(3 - g.side)
            if other is not None and other["checkpoint_sha256"] not in (None, self.checkpoint_sha256):
                against.setdefault(other["checkpoint_sha256"], []).append(g)
        said = logged_estimates({g.file: self.records[g.file] for of in against.values() for g in of}, pool)
        for other, sides in sorted(against.items()):
            v, turns, won, counts = [], [], [], []
            for g in sides:
                own = said[g]
                read = self._read(g, own, said[GameSide(g.file, 3 - g.side)])
                turn = own_turns([at for at, _ in own])
                first = [i for i, t in enumerate(turn) if i == 0 or t != turn[i - 1]]
                v += [read[i] for i in first]
                turns += [turn[i] for i in first]
                won += [(1.0 + self.z[g]) / 2.0] * len(first)
                counts += [1.0 / len(first)] * len(first)
            edge = fitted_edge(v, turns, won, counts)
            self.edges.update({g.file: edge for g in sides})
            self.opponents[other[:12]] = {"edge": edge, "games": len(sides)}
        log.info("how much better than its opponents, in log-odds: %s", json.dumps(self.opponents))

    def _read(self, side: GameSide, own: Said, other: Said) -> List[float]:
        """v_t at each decision of `side` (module docstring): the critic's, or
        of the players' logged estimates, `side`'s `own` and the `other`'s."""
        if self.critic is not None:
            v = self.critic[side.file][0]
            return [float(v[at]) if side.side == 1 else -float(v[at]) for at, _ in own]
        return both_sides_estimates(own, other) if self.config.both_estimates else [v for _, v in own]

    def _weights(self, side: GameSide, rows: Sequence) -> List[Union[float, List[float], PartWeights]]:
        """The weight of each decision of one game-side, in play order
        (`lambda_weights` over `_read`, or `later_changes` of the critic's word;
        `with_edge` when asked); where moves were drawn beside the one played, a
        list, its own first (`weights_beside`); where its parts weigh apart (`_parts`), `PartWeights`."""
        end, edge, places = self.z[side], self.edges.get(side.file), [p.index for p in rows]
        turn = [] if edge is None else own_turns(places)
        if edge is not None and 0 < abs(end) < 1:           # it ended as decided: an estimate stands for its result
            end = with_edge([end], turn[-1:], edge)[0]
        if self.critic is None:
            v = self._read(side, [(p.index, p.v) for p in rows],
                           [(p.index, p.v) for p in self.loader.side(side.file, 3 - side.side)] if self.config.both_estimates else [])
            return lambda_weights(v if edge is None else with_edge(v, turn, edge), end, self.config.lam)
        before, after = self.critic[side.file].astype(np.float64) * (1.0 if side.side == 1 else -1.0)
        if edge is not None:                                # at the turn of the side's own that is on, or was the last
            on = np.asarray(turn)[np.maximum(np.searchsorted(places, np.arange(len(before)), side="right") - 1, 0)]
            before, after = (np.asarray(with_edge(x, on, edge)) for x in (before, after))
        after[-1] = end
        w = [float(x) for x in later_changes(after - before, self.config.lam)]      # plain: grad.pt's readers load nothing else
        out: List[Union[float, List[float], PartWeights]] = [w[at] for at in places]
        near = self._near(side, rows, after - before) if self.config.near_hexes else {}
        drawn_at, said = self.beside.get(side.file, (np.zeros(0), np.zeros(0)))
        for i, (at, p) in enumerate(zip(places, rows)):
            came, alike = w[at], [0.0]
            if p.beside is not None:
                if self.turns is None:
                    raise ValueError("the moves drawn beside are weighed for a network that reads turns only")
                own = said[slice(*np.searchsorted(drawn_at, (at, at + 1)))]
                if len(own) != len(p.beside):
                    raise ValueError(f"{side.file}: the critic read {len(own)} of the {len(p.beside)} moves drawn beside decision {at}'s")
                others = [float(x) if side.side == 1 else -float(x) for x in own]
                if edge is not None:
                    others = with_edge(others, [on[at]] * len(others), edge)
                came = self.config.came_after * w[at]
                if at < len(before) - 1:                    # after the last one stands the result, no word of the critic's
                    if p.beside:
                        alike = weights_beside(float(after[at]), others, [b[4] for b in p.beside])
                    if i in near:                           # the draws say how good the walk itself was, with less noise
                        near[i] -= float(after[at]) - float(before[at])
            parts = self._parts(p, came, near.get(i))
            if parts is not None:
                out[i] = PartWeights(alike, parts)
            else:
                out[i] = came if len(alike) == 1 else [alike[0] + came, *alike[1:]]
        return out

    def _parts(self, p, came: float, near: Optional[float]) -> Optional[List[float]]:
        """What the returns weigh on each part of a decision (`own_loss.PARTS`), `came` being their weight on the whole of it and
        `near` what of them is near a walk; None where they weigh the same on all."""
        if self.config.dear_share == 1 and near is None:
            return None
        dear = self.config.dear_share * came
        if p.action[1] not in (KIND_ATTACK, KIND_MOVE):
            return [dear] * 4
        return [dear, came, dear, came if near is None else self.config.near_share * near]

    def _near(self, side: GameSide, rows: Sequence, changes: np.ndarray) -> Dict[int, float]:
        """By the place among `rows` of each walk of a game-side: what of the later `changes` of the critic's word is its own unit's
        or near (`near_changes`)."""
        walks = [i for i, p in enumerate(rows) if p.event != NO_EVENT and p.action[1] == KIND_MOVE]
        if not walks:
            return {}
        both = [(p.index, p.event) for s in (1, 2) for p in self.loader.side(side.file, s)]
        events = np.array([event for _, event in sorted(both)], dtype=np.int64)
        near = near_changes(changes, events, [rows[i].index for i in walks], self.config.lam, self.config.near_hexes)
        return {i: float(x) for i, x in zip(walks, near)}            # plain: grad.pt's readers load nothing else

    def _signs(self, side: GameSide, rows: Sequence) -> List[float]:
        """Credits that know nothing of the game: all of one size, a sign drawn for each decision."""
        drawn = random.Random(f"{self.checkpoint_sha256} {Path(side.file).name} {side.side}")
        return [drawn.choice((-self.sign, self.sign)) for _ in rows]

    def _under_signs(self, group: Sequence[GameSide], size: float) -> Tuple[Dict[str, torch.Tensor], float]:
        """The group's gradient under drawn signs, and how many, for the metric. They are walked back at `size`, the
        lesson's own, for which the drawn rows are set."""
        read, self.turns.read_rows, self.sign = self.turns.read_rows, False, size
        try:
            grad, r = self._group_gradient(group)
        finally:
            self.turns.read_rows, self.sign = read, None
        return {n: g / size for n, g in grad.items()}, float(r["decisions"])

    @property
    def policy(self) -> Dict[str, torch.nn.Parameter]:
        """The parameters that the policy's gradient moves, by name."""
        return {n: p for n, p in self.named if group_of(n) not in OWN_LOSS}

    def _curvature(self, sides: Sequence[GameSide]) -> PolicyCurvature:
        """The policy's Fisher matrix over `sides`, of the pass's own or of others'."""
        c, lengths = self.config, {**self.others, **self.lengths}
        walk = PolicyWalk(self.encoder, self.model, self.device, autocast=self.autocast, slots=c.slots,
                          recompute=self.recompute, value_loss=False, rows=c.turn_rows)
        groups = deal_groups({g: lengths[g] for g in sides}, c.streams, c.group_decisions)
        return PolicyCurvature(walk, self.policy, [[self.loader.side(g.file, g.side) for g in group] for group in groups],
                               None if self.loss_scale is None else LossScale(scale=SCALE),
                               rows_under=ROWS_UNDER if c.rows_under else 0.0, seed=f"{self.checkpoint_sha256} {sides[0]}")

    @cached_property
    def natural_sets(self) -> List[List[GameSide]]:
        """The game-sides that read the natural step's KL, then those of each product, last the fewer ones of the settled ways:
        drawn, first those that the gradient has nothing from; few in all are used again. None where no natural step is made."""
        if self.metric is None:
            return []
        drawn, pool = random.Random(self.checkpoint_sha256), []
        for some in (self.others, self.lengths):
            some = sorted(g for g, k in some.items() if k > 0)
            drawn.shuffle(some)
            pool += some
        n = min(2 * self.config.natural_games, len(pool))
        sizes = [n] * (1 + self.config.natural_products) + [(n + 3) // 4] * bool(self.config.settled)
        return [[pool[(k * n + i) % len(pool)] for i in range(size)] for k, size in enumerate(sizes)]

    @cached_property
    def natural_games(self) -> Set[str]:
        return {g.file for of in self.natural_sets for g in of}

    def _natural(self, total: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """(the policy's natural step along the pass's gradient, its figures): module docstring."""
        begun, c, sets = time.time(), self.config, list(self.natural_sets)
        apart = sum(g in self.others for of in sets for g in of) / sum(map(len, sets))
        self.loader.prefetch(self.natural_games)                # those that no group has brought by
        reader, per_square, rows, went, tried = self._curvature(sets.pop(0)), 0.0, 0, 0, 0
        b = reader.flat.vector(total)

        def product(d: torch.Tensor) -> torch.Tensor:
            nonlocal per_square, rows, went, tried
            curvature = self._curvature(sets.pop(0))
            # The first direction is the metric's own solution, d'F d by it d'b: that tells where to look for its length.
            curvature.per_square = per_square or max(float(torch.dot(d, b) / torch.dot(d, d)) / 2, 0.0)
            w, per_square = curvature.product(d), curvature.per_square
            rows, went, tried = rows + curvature.rows, went + curvature.went, tried + curvature.tried
            return w

        got = solve(b, Preconditioner(self.metric, self.device), product, c.natural_products)
        x, settled = got.x, None
        if self.settled:                                        # the share of the step's KL that lay along them goes with it
            few = self._curvature(sets.pop(0))
            x, out = conjugate_to(got.x, got.image, [reader.flat.vector(w) for w in self.settled], few.product)
            settled = out / float(torch.dot(b, got.x))
            rows, went, tried = rows + few.rows, went + few.went, tried + few.tried
        slope = float(torch.dot(b, x))                          # x'F x by the products
        length = told = (2 * c.natural_kl / slope) ** 0.5 if slope > 0 else float("nan")
        for again in (True, True, False):
            read = reader.kl(length * x)
            if not again or abs(read / c.natural_kl - 1) < 0.1:
                break
            length *= (c.natural_kl / read) ** 0.5
        figures = {"kl": c.natural_kl, "read": read, "slope": length * slope, "gains": got.gains,
                   "stretch": read / c.natural_kl * (told / length) ** 2, "decisions": reader.decisions, "apart": apart,
                   "share": went / rows if rows else None, "tried": tried, "settled": settled, "seconds": time.time() - begun}
        log.info("the natural step: %s", json.dumps(figures))
        return reader.flat.tensors(length * x), figures

    def _teach_value(self, read: Dict[str, Dict]) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """(what the teaching moves of the value head, by parameter; its figures), over the
        games of which the pass kept what the head read on both sides (`_keep_read`)."""
        games = []
        for name in sorted({key[2:] for key in read}):
            if f"1 {name}" in read and f"2 {name}" in read:
                games.append(tuple(ReadSide(**read[f"{side} {name}"], z=self.z[GameSide(name, side)]) for side in (1, 2)))
        if not games:
            raise ValueError("the checkpoint played no game against itself: nothing to teach the value head")
        c = self.config
        step, figures = taught(self.model.value_head, self.model._value_atoms, games, sweeps=c.value_sweeps, lam=c.value_lam,
                               lr=c.value_lr, device=self.device)
        log.info("the value head's teaching: %s", json.dumps(figures))
        return {f"model.value_head.{n}": d for n, d in step.items()}, figures

    def _keep_read(self, group: Sequence[GameSide], rows: Sequence[torch.Tensor], read: Dict[str, Dict]) -> None:
        """Into `read`, for the partial save and the teaching: what the value head read at each decision of the
        group's game-sides whose other side is the checkpoint's too."""
        for g, x in zip(group, rows):
            if GameSide(g.file, 3 - g.side) in self.sides:
                places = torch.tensor([p.index for p in self.loader.side(g.file, g.side)], dtype=torch.int32)
                read[f"{g.side} {g.file}"] = {"places": places, "rows": x}

    # ---- one time step ----------------------------------------------------
    def _step(self, positions, mems, w, z, logged):
        """The step's signed loss, its new memories and its readings: the
        log probabilities' differences from the logged ones, the value
        head's cross-entropies and its squared errors. The positions are
        staged here, so a recomputed step stages them for each of its
        forwards and leaves no staging on the device between the two."""
        staged = self.encoder.stage_raws([p.raw for p in positions], device=self.device)
        batch = stage_step(positions, staged, self.model, self.device)
        if isinstance(mems, _HeldMemories):
            mems = mems.on(self.device)
        sink: List[dict] = []
        # Under float16 the trunk's linears read their float16 weights from a copy made once a change of the
        # weights, not cast in each forward: the same gradient to the bit (wesnoth_ai/fp16_weights.py).
        with self.model.autocast_with_copy(self.device.type, self.autocast, self.autocast is not None):
            streams = self.encoder.embed_staged(staged)
            with self.model.keeping_head_inputs(sink):
                out = self.model.forward_embedded(streams, memory=mems, packed=self.config.packed)
            value_logits = self.model.value_logits_detached(sink[-1]) if self.config.value_loss else None
        loss, diff, ce, error = signed_loss(out.float32(), value_logits, batch, w, z, logged)
        return loss, out.memory_padded, diff, ce, error

    def _rows_of(self, group: Sequence[GameSide]) -> Tuple[List, List, Tuple[float, float]]:
        """The group's positions and the weight of each, a list a game-side,
        and the sums of the weights' squares (the pass's, and those of the
        result less the side's own estimate)."""
        rows = [self.loader.side(g.file, g.side) for g in group]
        for g, r in zip(group, rows):
            if len(r) != self.lengths[g]:
                raise RuntimeError(f"{g.file} side {g.side}: {len(r)} positions replayed for {self.lengths[g]} "
                                   f"logged decisions")
        # A refused decision is in its side's chain like any other: its
        # estimate was logged, and the side decided again at once.
        weights = [self._weights(g, r) if self.sign is None else self._signs(g, r) for g, r in zip(group, rows)]
        squares = (sum(a * a for ws in weights for w in ws for a in _numbers(w)),
                   sum((self.z[g] - p.v) ** 2 for g, r in zip(group, rows) for p in r))
        return rows, weights, squares

    def _targets(self, group: Sequence[GameSide], live: Sequence[int], positions, weights, t: int):
        """What a time step's loss reads beside its positions, on the device:
        the results, the weights and the logged log probabilities."""
        z = to_device(torch.tensor([self.z[group[i]] for i in live]), self.device, pin=False)
        w = to_device(torch.tensor([weights[i][t] for i in live]), self.device, pin=False)
        logged = to_device(torch.tensor([p.logp for p in positions], dtype=torch.float64), self.device,
                           pin=False)
        return w, z, logged

    def _forward_group(self, group: Sequence[GameSide]) -> Tuple[torch.Tensor, Dict]:
        """The group's loss, every game-side from its first decision to its
        last, and its readings."""
        rows, weights, squares = self._rows_of(group)
        if self.turns is not None:
            total, readings = self.turns.forward(rows, weights, [self.z[g] for g in group])
            return total, {**readings, "squares": squares}
        router = PGMemoryRouter(self.model, self.device, {})
        total = torch.zeros((), device=self.device)
        sums = torch.zeros(READINGS, dtype=torch.float64, device=self.device)
        n = shadow = steps_run = 0
        for t in range(max(len(r) for r in rows)):
            live = [i for i, r in enumerate(rows) if t < len(r)]
            steps = [Step(slot=i, game_side=group[i], offset=t, k=self.config.slots, starts=t == 0) for i in live]
            positions = [rows[i][t] for i in live]
            w, z, logged = self._targets(group, live, positions, weights, t)
            if self.recompute:
                held = _HeldMemories(router.batch(steps))
                loss, mem_padded, diff, ce, error = checkpoint(self._step, positions, held, w, z, logged,
                                                               use_reentrant=False)
                held.release()
            else:
                loss, mem_padded, diff, ce, error = self._step(positions, router.batch(steps), w, z, logged)
            total = total + loss
            router.wrote(steps, mem_padded, [p.shadow for p in positions])
            add_readings(sums, diff, ce, error)
            n += len(live)
            shadow += sum(p.shadow for p in positions)
            steps_run += 1
        return total, {"sums": sums, "decisions": n, "shadow": shadow, "steps": steps_run, "squares": squares}

    def _walk_back(self, group: Sequence[GameSide], scale: float) -> Tuple[torch.Tensor, Dict]:
        """The group's loss and readings, as `_forward_group`'s; `scale`
        times its gradient is added to the parameters' (module docstring).
        `owed`: for each side, that gradient in the memory it held after the
        decision being walked, summed over the later decisions that read it.
        A refused decision reads what the next one reads: its own write was
        undone in play. The readings have `memory_gap` too (module docstring)."""
        rows, weights, squares = self._rows_of(group)
        slots, d, steps = self.config.slots, self.model.d_model, max(len(r) for r in rows)
        kept = [len(r) if self.turns is None else len({p.turn for p in r}) for r in rows]
        read = [read_memories(self.records[g.file].parent, g.file, g.side, (k, slots, d)) for g, k in zip(group, kept)]
        if self.turns is not None:
            total, readings = self.turns.walk_back(rows, weights, [self.z[g] for g in group], read, scale)
            return total, {**readings, "squares": squares}
        for g, r, kept in zip(group, rows, read):
            for t, p in enumerate(r[:-1]):
                if p.shadow and not np.array_equal(kept[t], kept[t + 1]):
                    raise ValueError(f"{g.file} side {g.side}: decision {t} was refused, and the next one read "
                                     f"another memory than it did")
        # Up to its first decision that was not refused, a side reads the learned initial memory.
        first = [next((t for t, p in enumerate(r) if not p.shadow), len(r)) for r in rows]
        owed, after = (torch.zeros(len(group), slots, d, device=self.device) for _ in range(2))
        total = torch.zeros((), device=self.device)
        sums = torch.zeros(READINGS, dtype=torch.float64, device=self.device)
        # A side's largest difference between a memory written and the next one read, and its memory's own changes.
        apart, changed = (torch.zeros(len(group), dtype=torch.float64, device=self.device) for _ in range(2))
        n = shadow = 0
        for t in reversed(range(steps)):
            live = [i for i, r in enumerate(rows) if t < len(r)]
            positions = [rows[i][t] for i in live]
            w, z, logged = self._targets(group, live, positions, weights, t)
            facts = to_device(torch.tensor([live, [t <= first[i] for i in live], [not p.shadow for p in positions],
                                            [t + 1 < len(rows[i]) for i in live]]), self.device, pin=False)
            at, (starts, wrote, more) = facts[0], facts[1:, :, None, None].bool()
            held = to_device(torch.from_numpy(np.stack([read[i][t] for i in live]).astype(np.float32)),
                             self.device).requires_grad_()
            memory = torch.where(starts, self.model.initial_memory(slots).to(self.device), held)
            loss, written, diff, ce, error = self._step(
                positions, MemoryBatch(padded=memory, counts=[slots] * len(live)), w, z, logged)
            later = owed.index_select(0, at)
            torch.autograd.backward((loss * scale, written), (None, later * wrote))
            owed.index_copy_(0, at, held.grad + later * ~wrote)
            with torch.no_grad():
                following = after.index_select(0, at)
                off, own = (((x.double() - following) ** 2 * (wrote & more)).sum((1, 2)) for x in (written, memory))
                apart.index_copy_(0, at, torch.maximum(apart.index_select(0, at), off))
                changed.index_add_(0, at, own)
                after.index_copy_(0, at, memory)
            total += loss.detach()
            add_readings(sums, diff, ce, error)
            n += len(live)
            shadow += sum(p.shadow for p in positions)
        writes = torch.tensor([sum(not p.shadow for p in r[:-1]) for r in rows])
        gap = to_host(apart) * writes / to_host(changed).clamp_min(1e-30)            # 0: a side of one decision
        return total, {"sums": sums, "decisions": n, "shadow": shadow, "steps": steps, "squares": squares,
                       "memory_gap": float(gap.max())}

    def _group_gradient(self, group: Sequence[GameSide]) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """The group's ascent direction per parameter (summed over its
        decisions) and its readings, `loss` the group's summed loss among
        them. Under fp16 the loss is multiplied by
        the loss scale before the backward and the gradients divided by it
        after (a power of two: exact); a group whose gradient is not finite
        is run again at half the scale."""
        while True:
            scale = None if self.loss_scale is None else self.loss_scale.scale
            drawn = None
            if self.config.rows_under:                  # the same draws if the group is run again, now or by a pass taken up
                drawn = DrawnRows(self.config.rows_under * (scale or 1.0),
                                  f"{self.checkpoint_sha256} {group[0].file} {group[0].side}",
                                  len(self.model.encoder.layers), self.device)
            self.model.drawn_rows = drawn
            if self.config.played_memories and self._kept(group):
                loss, readings = self._walk_back(group, 1.0 if scale is None else scale)
            else:
                loss, readings = self._forward_group(group)
                (loss if scale is None else loss * scale).backward()
            self.model.drawn_rows = None
            readings["loss"] = float(loss.detach())
            if drawn is not None:
                readings["rows"], readings["went"] = drawn.rows, drawn.counts()
                if not any(readings["went"]):
                    raise RuntimeError("no row was drawn: the kernels of the trunk (wesnoth_ai/turn_trunk.py) did not run")
            grads = [(n, p) for n, p in self.named if p.grad is not None]
            finite = bool(torch.stack([torch.isfinite(p.grad).all() for _, p in grads]).all())
            if scale is not None and not finite:
                for _, p in grads:
                    p.grad = None
                self.loss_scale.overflowed()
                log.info("a group's gradient overflowed: run again at loss scale %g", self.loss_scale.scale)
                continue
            if scale is not None:
                self.loss_scale.finite()
            out = {}
            for n, p in grads:
                g = -p.grad.float()                       # the ascent direction
                out[n] = g if scale is None else g / scale
                p.grad = None
            readings["scale"] = scale
            readings["finite"] = finite
            return out, readings

    def _drawn(self, groups: Sequence[Dict]) -> Optional[Dict]:
        """How many of the rows the way back went over, by the groups' figures: the share of each draw of the trunk, the last
        layer's output first, and of them all."""
        if not self.config.rows_under:
            return None
        rows, went = sum(g["rows"] for g in groups), np.sum([g["went"] for g in groups], 0)
        return {"under": self.config.rows_under, "share": float(went.mean() / rows), "by_draw": [float(n) for n in went / rows]}

    def _clock(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def keep_layers_together(self, together: bool) -> None:
        """How the groups from here on recompute a step: its layers kept
        together whatever `config.recompute_layers_from` says, or in turn
        as it says. One gradient either way (module docstring): together
        takes more of the device's memory, in turn one forward more."""
        in_turn = self.config.recompute_layers_from if self.recompute and not together else None
        self.model.recompute_layers_from = in_turn

    def group_gradients(self, start: int = 0):
        """Each group from `start` on, in the groups' order: (its index, the
        group, its ascent direction, its readings, its seconds). The games
        of the group and of the next are replayed ahead, and the games that
        neither a later group nor the natural step needs dropped. The caller
        closes the loader."""
        for _, p in self.named:
            p.grad = None
        for k in range(start, len(self.groups)):
            group, following = self.groups[k], self.groups[min(k + 1, len(self.groups) - 1)]
            self.loader.prefetch({g.file for g in group} | {g.file for g in following})
            begun = self._clock()
            grad, r = self._group_gradient(group)
            seconds = self._clock() - begun
            yield k, group, grad, r, seconds
            del grad, r                                   # the caller's to keep: the next group has the room
            self.loader.keep_only({g.file for g in following} | self.natural_games)

    # ---- the pass ----------------------------------------------------------
    def _add(self, total: Dict[str, torch.Tensor], grad: Dict[str, torch.Tensor]) -> float:
        """Adds a group's gradient into `total`, in main memory: float32
        additions in the groups' order, as the device made them before
        2026-12-18. The gradient's norm, read where it stands."""
        square = torch.zeros((), dtype=torch.float64, device=self.device)
        for n, g in grad.items():
            total[n] += to_host(g)
            square += (g.double() ** 2).sum()
        return float(square.sqrt())

    def run(self, partial: Optional[Path] = None, save_every_s: float = 60.0 * SAVE_MINUTES) -> Dict:
        """The pass; the grad.pt dict (module docstring). Raises
        `GamePassRefused`, which carries the dict, when an exact check
        fails. With `partial`, the pass goes on from the save there and
        saves there every `save_every_s` seconds (module docstring)."""
        t0 = time.time()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        identity = pass_identity(self.checkpoint_sha256, self.device, asdict(self.config), self.groups,
                                 self.lengths, self.z)
        s = pass_state(partial, identity, self.named, len(self.groups))       # a save another pass made is refused
        if s["loss_scale"] is not None:
            self.loss_scale = LossScale(**s["loss_scale"])
        if s.get("metric"):
            self.metric.load_state_dict(s["metric"])
        told = max(1, len(self.groups) // (SIGN_GROUPS if self.beside else METRIC_GROUPS))      # each how many-th group tells the metric
        total, groups = s["total"], s["groups"]
        sums = to_device(s["sums"], self.device, pin=False)     # |d|, max |d|, d, d^2, CE, error^2
        saved = time.monotonic()
        for k, group, grad, r, seconds in self.group_gradients(s["done"]):
            norm = self._add(total, grad)
            if "read" in r:
                self._keep_read(group, r["read"], s.setdefault("read", {}))
            if self.metric is not None and k % told == 0:
                noise = r["squares"][0]
                if self.beside:
                    del grad
                    grad, noise = self._under_signs(group, (noise / r["decisions"]) ** 0.5 or 1.0)
                self.metric.take(grad, noise)
            del grad                                            # the next group's gradient has the room
            sums[[0, 2, 3, 4, 5]] += r["sums"][[0, 2, 3, 4, 5]]
            sums[1] = torch.maximum(sums[1], r["sums"][1])
            s["decisions"] += r["decisions"]
            s["shadow"] += r["shadow"]
            # The weights' squares: the pass's, and at lambda 1 over the side's own estimates.
            s["squares"] = [a + b for a, b in zip(s["squares"], r["squares"])]
            groups.append({"game_sides": len(group), "decisions": r["decisions"], "steps": r["steps"],
                           "seconds": seconds, "scale": r["scale"], "finite": r["finite"],
                           "norm_per_side": norm / len(group),
                           **{k: r[k] for k in ("memory_gap", "rows", "went") if k in r}})
            s["done"] = k + 1
            log.info("group %d of %d: %d game-sides, %d decisions, %d steps, %.0f s (%.1f decisions/s)",
                     k + 1, len(self.groups), len(group), r["decisions"], r["steps"], seconds,
                     r["decisions"] / max(seconds, 1e-9))
            if partial is not None and s["done"] < len(self.groups) and time.monotonic() - saved >= save_every_s:
                if self.metric is not None:
                    s["metric"] = self.metric.state_dict()
                save_progress(partial, s, identity, sums, self.loss_scale, t0, self.device, len(self.groups))
                saved = time.monotonic()
        n_sides = sum(len(g) for g in self.groups)
        # Divided on the device, a parameter at a time, as before: a CUDA or
        # ROCm build divides by a number as a product by its reciprocal
        # (aten/src/ATen/native/cuda/BinaryDivTrueKernel.cu), the CPU by a
        # division, so a division in main memory could move last bits.
        total = {n: to_host(to_device(t, self.device, pin=False) / n_sides) for n, t in total.items()}
        step, natural = (None, None) if self.metric is None else self._natural(total)
        self.loader.close()
        value_step, value_taught = self._teach_value(s["read"]) if self.config.value_sweeps else (None, None)
        off = disagreements(self.loader.counts)            # each should read 0 (tools/pg_positions.py)
        (log.warning if off else log.info)("the replay of this start's games counted %s%s",
                                           json.dumps(dict(sorted(self.loader.counts.items()))),
                                           f" (not 0: {', '.join(off)})" if off else "")
        decisions, shadow, squares = s["decisions"], s["shadow"], s["squares"]
        by_group: Dict[str, float] = {}
        for n, t in total.items():
            by_group[group_of(n)] = by_group.get(group_of(n), 0.0) + float((t.double() ** 2).sum())
        rows = max(1, decisions)
        spent = sum(g["seconds"] for g in groups)
        result = {
            "names": [n for n, _ in self.named], "total": total,
            "norm": float(torch.sqrt(sum((t.double() ** 2).sum() for t in total.values()))),
            "norm_by_group": {g: by_group[g] ** 0.5 for g in GROUP_ORDER if g in by_group},
            "finite": all(g["finite"] for g in groups),
            "game_sides": n_sides, "games": len({g.file for group in self.groups for g in group}),
            "decisions": int(decisions), "shadow": int(shadow), "skipped_sides": int(self.skipped),
            "groups": groups,
            "replay": {"kl": float(sums[2]) / rows, "half_mean_square": 0.5 * float(sums[3]) / rows,
                       "mean_abs": float(sums[0]) / rows, "max_abs": float(sums[1]),
                       "limit": float(self.config.replay_kl_limit)},
            "value": {"cross_entropy": float(sums[4]) / rows, "squared_error": float(sums[5]) / rows,
                      **({"taught": value_taught} if value_taught else {})},
            "weight": {"lam": float(self.config.lam), "both_estimates": bool(self.config.both_estimates),
                       **({"came_after": float(self.config.came_after)} if self.config.came_after else {}),
                       **({"near_hexes": int(self.config.near_hexes), "near_share": float(self.config.near_share)} if self.config.near_hexes else {}),
                       **({"dear_share": float(self.config.dear_share)} if self.config.dear_share != 1 else {}),
                       **({"critic": True} if self.critic is not None else {}),
                       **({"opponents": self.opponents} if self.opponents else {}),
                       "mean_square": squares[0] / rows,
                       "mean_square_at_1": squares[1] / rows},
            "drawn": self._drawn(groups),
            "step": step, "natural": natural, "value_step": value_step,
            "loss_scale": None if self.loss_scale is None else self.loss_scale.summary(),
            "seconds": s["seconds"] + time.time() - t0,
            "rate": {"decisions_per_second": decisions / max(spent, 1e-9), "seconds": spent},
            "peak_memory_mb": peak_mb(self.device, s),
            "checkpoint_sha256": self.checkpoint_sha256, "config": asdict(self.config),
        }
        gaps = [g["memory_gap"] for g in groups if "memory_gap" in g]
        if gaps:
            result["replay"]["memory_gap"] = float(np.max(gaps))               # not a number if one of them is not
        expected = sum(self.lengths.values())
        if decisions != expected:
            raise GamePassRefused(result, f"the pass trained {decisions} decisions of the logs' {expected}")
        if not result["replay"]["half_mean_square"] <= result["replay"]["limit"]:
            raise GamePassRefused(result, f"the replay's second-order KL {result['replay']['half_mean_square']:.3g} "
                                          f"nats per decision exceeds its limit {result['replay']['limit']:.3g} "
                                          f"({json.dumps(result['replay'])})")
        if not result["replay"].get("memory_gap", 0.0) <= MEMORY_GAP_LIMIT:
            raise GamePassRefused(result, f"a game-side's memories kept by the play are not those the pass writes: "
                                          f"a gap of {result['replay']['memory_gap']:.3g}, over "
                                          f"{MEMORY_GAP_LIMIT:g}")
        if natural is not None and not 0.5 < natural["read"] / natural["kl"] < 2:
            raise GamePassRefused(result, f"the natural step makes a KL of {natural['read']:.3g} a decision where "
                                          f"{natural['kl']:g} was asked for")
        return result


SUMMARY_KEYS = ("game_sides", "games", "decisions", "shadow", "skipped_sides", "norm", "norm_by_group", "finite",
                "groups",
                "replay", "value", "weight", "drawn", "natural", "loss_scale", "seconds", "rate", "peak_memory_mb",
                "checkpoint_sha256", "config")


def save_grad(result: Dict, out: Path) -> None:
    """Atomic: a temporary file, then a rename; beside it `<out stem>.json`,
    the result's scalars (`SUMMARY_KEYS`), readable without torch."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(result, tmp)
    os.replace(tmp, out)
    summary = out.with_suffix(".json")
    tmp = summary.with_name(summary.name + ".tmp")
    tmp.write_text(json.dumps({k: result.get(k) for k in SUMMARY_KEYS}, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, summary)


def game_records(dirs: Sequence[Path]) -> Dict[str, Path]:
    """Every game record of the match directories, by its stem; a stem two
    directories share is refused."""
    out: Dict[str, Path] = {}
    for d in dirs:
        for p in sorted(Path(d).glob("*" + RECORD_SUFFIX)):
            stem = p.name[:-len(RECORD_SUFFIX)]
            if stem in out:
                raise ValueError(f"two records answer to {stem}: {out[stem]} and {p}")
            out[stem] = p
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True, help="theta_k, the network that played the games")
    ap.add_argument("--games", type=Path, nargs="+", required=True, help="directories of the game records")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    defaults = GamePassConfig()
    ap.add_argument("--streams", type=int, default=defaults.streams, help="game-sides a group holds at most")
    ap.add_argument("--group-decisions", type=int, default=defaults.group_decisions,
                    help="decisions a group holds at most")
    ap.add_argument("--slots", type=int, default=defaults.slots, help="the memory size the player played at")
    ap.add_argument("--workers", type=int, default=defaults.workers, help="replay processes")
    ap.add_argument("--fp16", action="store_true", help="the device's float16 autocast with a loss scale")
    ap.add_argument("--loss-scale-from", type=Path, default=None, metavar="GRAD_JSON",
                    help="under --fp16, start at the loss scale at which the pass of this report ended")
    ap.add_argument("--packed-trunk", action="store_true",
                    help="the packed trunk (tools/pg_pass.py); default: the trunk the forward picks")
    ap.add_argument("--recompute-layers-from", type=int, default=None, metavar="TOKENS",
                    help="recompute each trunk layer in turn in the steps of at least this many tokens "
                         "(0: every step; default: none): less of the device's memory, one forward more")
    ap.add_argument("--played-memories", action="store_true",
                    help="walk each game-side back over the memories its play kept beside the record "
                         "(run_elo_batch --log-memories): one forward a decision, not two")
    ap.add_argument("--replay-kl-limit", type=float, default=REPLAY_KL_LIMIT)
    ap.add_argument("--no-value-loss", action="store_true", help="leave the value head untrained")
    ap.add_argument("--lam", type=float, default=defaults.lam,
                    help="the weight's lambda: each later change of the value estimate counts for this much of "
                         "the one before it (1: the result less the estimate)")
    ap.add_argument("--came-after", type=float, default=defaults.came_after, metavar="SHARE",
                    help="where the play drew moves beside the one it made, the critic's word on them weighs whatever --lam is; "
                         "with this the move played weighs SHARE of what came after it besides, by --lam, and so do fights and ends")
    ap.add_argument("--near-hexes", type=int, default=defaults.near_hexes, metavar="HEXES",
                    help="where a walk goes is credited with what its own unit does and meets afterwards and with what happens this "
                         "near the hex it set out from, not with the rest of the board (0: with everything)")
    ap.add_argument("--near-share", type=float, default=defaults.near_share, metavar="SHARE",
                    help="how much that weighs, by --lam, where --came-after weighs the rest and where nothing was drawn beside")
    ap.add_argument("--dear-share", type=float, default=defaults.dear_share, metavar="SHARE",
                    help="what came after a move weighs SHARE of itself on the parts of the decision where a change costs most and "
                         "which it tells little of: a unit, a recruit or the end; attack or walk; what is recruited and where")
    ap.add_argument("--turn-rows", type=int, default=ROWS,
                    help="rows a forward holds at most, of a network that reads a side's turn as one sequence "
                         "(tools/turn_walk.py): less of the device's memory, the same gradient")
    ap.add_argument("--rows-under", type=float, default=defaults.rows_under, metavar="LENGTH",
                    help="the way back goes over drawn rows: one whose gradient is shorter than this with the chance of its "
                         "length over it (0: over every row)")
    ap.add_argument("--value-sweeps", type=int, default=defaults.value_sweeps, metavar="N",
                    help="the value head is taught by many steps at the pass's end, N times over the decisions of the games "
                         "against itself (wesnoth_ai/value_teaching.py; 0: its gradient is summed for the step tool's one step)")
    ap.add_argument("--value-lam", type=float, default=defaults.value_lam,
                    help="with --value-sweeps: the lambda of the returns it is taught (1: the bare results)")
    ap.add_argument("--value-lr", type=float, default=defaults.value_lr, help="with --value-sweeps: Adam's rate at its first step")
    ap.add_argument("--both-estimates", action="store_true",
                    help="the value estimate of a decision is the mean of its side's own and the other side's "
                         "latest one, sign turned")
    ap.add_argument("--critic-estimates", type=Path, default=None, metavar="FILE",
                    help="a decision is weighed by what a critic said before and after it, which FILE holds (tools/critic.py)")
    ap.add_argument("--opponent-edge", action="store_true",
                    help="in games against another network the value estimates know how much better than it this one "
                         "is, by the results of those games")
    ap.add_argument("--natural-kl", type=float, default=defaults.natural_kl, metavar="KL",
                    help="also make the policy's natural step of this KL a decision along the gradient (0: none)")
    ap.add_argument("--natural-products", type=int, default=defaults.natural_products, metavar="N",
                    help="products with the policy's Fisher matrix that the step is solved with")
    ap.add_argument("--natural-games", type=int, default=defaults.natural_games, metavar="N",
                    help="games each of them is taken over, and as many others that read the step's KL")
    ap.add_argument("--settled", nargs="+", default=[], metavar="WAY.pt",
                    help="directions that the natural step leaves out: matches have told how far to go along each")
    ap.add_argument("--limit-games", type=int, default=0, help="the first N games only (a timing run; 0: all)")
    ap.add_argument("--no-verify", action="store_true", help="skip the records' fingerprints")
    ap.add_argument("--copies-in-queue", action="store_true",
                    help="the card's copies go in the kernels' queue and nothing waits for a launch: refused "
                         "unless the runtime's settings are that mode's (scripts/local_machine.py)")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    if not (0.0 <= args.lam <= 1.0 and 0.0 <= args.value_lam <= 1.0):
        ap.error("--lam and --value-lam must lie in 0..1")
    if args.settled and not args.natural_kl:
        ap.error("--settled goes with --natural-kl: it is taken out of the natural step")
    if args.came_after < 0 or (args.came_after and args.critic_estimates is None):
        ap.error("--came-after is 0 at least, and goes with --critic-estimates")
    if args.near_hexes < 0 or args.near_share < 0 or (args.near_hexes and args.critic_estimates is None):
        ap.error("--near-hexes and --near-share are 0 at least, and go with --critic-estimates")
    if args.dear_share <= 0 or (args.dear_share != 1 and args.critic_estimates is None):
        ap.error("--dear-share is above 0, and goes with --critic-estimates")
    if args.value_sweeps < 0 or not args.value_lr > 0:
        ap.error("--value-sweeps is 0 at least, and --value-lr positive")
    if args.natural_kl < 0 or args.rows_under < 0 or args.natural_products < 1 or args.natural_games < 1:
        ap.error("--natural-kl and --rows-under are 0 at least, --natural-products and --natural-games 1")
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if args.copies_in_queue:
        from scripts.local_machine import copies_in_queue_refusal
        why = copies_in_queue_refusal(os.environ)
        if why:
            log.error("PG_GAME_PASS_NOT_STARTED %s", why)
            return 1
        let_copies_run()                                   # a part is staged while the card computes the one before
    records = game_records(args.games)
    if args.limit_games > 0:
        records = dict(list(records.items())[:args.limit_games])
    config = GamePassConfig(streams=args.streams, group_decisions=args.group_decisions, slots=args.slots,
                            workers=args.workers, fp16=args.fp16, packed=True if args.packed_trunk else None,
                            verify=not args.no_verify, replay_kl_limit=args.replay_kl_limit,
                            value_loss=not args.no_value_loss, lam=args.lam, both_estimates=args.both_estimates,
                            opponent_edge=args.opponent_edge,
                            critic_estimates=None if args.critic_estimates is None else str(args.critic_estimates),
                            came_after=args.came_after, near_hexes=args.near_hexes, near_share=args.near_share,
                            dear_share=args.dear_share,
                            natural_kl=args.natural_kl, natural_products=args.natural_products,
                            natural_games=args.natural_games, settled=tuple(args.settled),
                            recompute_layers_from=args.recompute_layers_from, turn_rows=args.turn_rows,
                            rows_under=args.rows_under,
                            value_sweeps=args.value_sweeps, value_lam=args.value_lam, value_lr=args.value_lr,
                            played_memories=args.played_memories, loss_scale=None if args.loss_scale_from is None
                            else json.loads(args.loss_scale_from.read_text(encoding="utf-8"))["loss_scale"])
    partial = partial_of(args.out)
    try:
        result = GamePass(args.checkpoint, records, torch.device(args.device), config).run(partial)
    except GamePassRefused as e:
        refused = args.out.with_name(f"{args.out.stem}.refused.pt")
        save_grad(e.result, refused)
        drop_partial(partial)
        log.error("PG_GAME_PASS_REFUSED %s; the sums are in %s", e, refused)
        return EXIT_REFUSED
    save_grad(result, args.out)
    drop_partial(partial)
    log.info("PG_GAME_PASS_DONE %d game-sides (%d skipped), %d decisions, %d groups in %.0f s; norm %.4g; "
             "replay %s; value %s; weight %s; peak %s MB",
             result["game_sides"], result["skipped_sides"], result["decisions"], len(result["groups"]),
             result["seconds"], result["norm"], json.dumps(result["replay"]), json.dumps(result["value"]),
             json.dumps(result["weight"]),
             None if result["peak_memory_mb"] is None else round(result["peak_memory_mb"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
