"""Teach a network the play of the simple loop's stored games
(docs/large_network_prereg_20261204.md, "What is built", part 4).

The teaching is the loop's own whole-game pass (tools/pg_game_pass.py) with
one change, the weight of a decision: 1, where the loop weighs by the
result less the value estimate. Over the game-sides it is given, the pass's
loss is

    - sum_t log pi(a_t | h_t)  +  sum_t CE(value head, z)

the cross-entropy of the network's law against the action the player took
(a refused decision included, as the loop includes it), and the loop's
value loss: the head's categorical law against the side's result z, on the
trunk's global row detached. The memory's gradient is not cut, as in the
loop.

The players sampled their actions at temperature 1 from the laws they
logged. So the first sum estimates the cross-entropy of the network's law
against the players' laws, and what it leaves above the logged log
probabilities (`teacher_kl`) estimates the KL from a player's law to the
network's: 0 for a network that plays as its teachers did.

**Whose play.** `round_games` reads the rounds of a simple-loop run: the
game-sides taught are those each round's own pass trained on, the sides
its network played (round_NNNN/grad.json names it). A past self's side is
left out.

**The sample.** The games are shuffled once by --seed. The first
--probe-games are held out and never taught. The others are taken in
order, never twice: --chunk-games games at a time are dealt into groups of
at most --streams game-sides of near lengths (`deal_groups`), and the
groups taken in a shuffled order.

**The step.** One Adam step a group (the loop's optimizer,
tools/pg_adam_step.py: one learning rate for every parameter, no weight
decay, no clipping), along the group's gradient divided by its decisions.
The learning rate rises linearly over the first --warmup steps. It is constant
after, or falls along a half cosine to a twentieth at step --fall-until
(LAST_RATE), where it stays. The weights of record and the optimizer's moments are
float32 on the CPU; the device holds a copy for the pass.

**The probe.** Before the first step, every --probe-every steps and when
the tool ends, the held-out games are read forward only: the same loss, a
decision, on the same games each time (probe.jsonl). A step's own
readings (log.jsonl) are taken before the step on games not yet taught, so
they are held-out readings too, but of other games each step, and a
group's length moves them.

**Whole laws** (--teacher, for a network that reads a side's turn as one
sequence, which --turn-form makes of the start). A decision is then taught
the whole legal law of the teacher and its law of the win estimate, in the
place of the player's move and the result: the loss is the two KLs
(tools/turn_walk.py). Every side of the games is taught, whoever played it.
The teacher reads each turn on the device beside the network it teaches, from
the same staged rows, so the two have to read a turn alike (`READS_ALIKE`).
With more than one teacher, or with --teachers-both-ends, which has each read a
board from its other end too (wesnoth_ai/board_turn.py), the law taught is the
one on which all the readings agree, their normalized geometric mean.
The readings against the played moves are taken all the same, with the two
KLs beside them (`law_kl`, `value_law_kl`).

**The card's room.** --recompute-layers-from has the pass recompute each
layer in turn at the time steps of that many tokens or more: less of the
device's memory, one forward more of those (tools/pg_game_pass.py). "In
turn" below means so. With --keep-layers-under-mb as well, the tool
reads before each step what the other programs hold on the card
(`card_memory`). Under that many MB the step keeps its layers
together, and so does every step after it while the reading stays under
--keep-layers-until-mb: the same number unless given, and a higher one
keeps a reading near the level from turning the choice at every step.
The gradient is the same either way, so nothing that is taught depends
on the choice. A step's line of log.jsonl records it (`layers_together`,
`others_mb`), and what the tool's own process held on the card before
the step (`own_mb`: torch keeps its pool, so that is the most it held
over the steps before).

A process that has kept its layers together takes none in turn, because
the card's driver keeps part of what the process frees (read on
2026-12-14: a step in turn then held 353 MB more than in a fresh
process). At a reading that says to turn back, or with no reading, the
tool saves its state and ends (exit 7), and scripts/teach_legs_local.py
starts it again: the new process takes its layers in turn.

**Drawn rows.** With --rows-under the way back of a network that reads
turns goes over drawn rows of each layer only (wesnoth_ai/turn_trunk.py,
`DrawnRows`): less time a step for a little more noise in its gradient,
whose mean is the same. A step's line says what share of the rows went on
(`rows_went`).

**The EMA reading** (tools/pg_ema.py), off unless --ema-decays names
some. An average of the weights of record at each decay, kept in main
memory and moved after every step. Every --ema-probe-every steps, after
the probe and its barrier, each is written into the device's network,
read on the probe's games, and the weights of record are written back and
checked there bit for bit. A reading only: what is taught, the lines of
log.jsonl and probe.jsonl, state.pt and pi.pt are as without it.

**What stops it.**
- a STOP file in --out, read between steps: the state is saved (exit 2);
- the card's room, above: the state is saved, with no probe and no pi.pt,
  since the teaching goes on at once (exit 7);
- --steps or --minutes of this start, --until-step steps in all, or the
  games' end (exit 0);
- a gradient that is not finite, or the caller's `guard` naming a reason (a
  display reset on the desktop, scripts/teach_local.py): the step is not
  taken, the state as of the step before is saved and a STOP file written
  (exit 5);
- the barrier: a probe reads the policy's cross-entropy above the first
  probe's (exit 6, a STOP file);
- the EMA's probe finding the device's weights other than the weights of
  record, before it or after it (exit 5, a STOP file).

In --out: config.json (a later start with another configuration is
refused); state.pt, written whole and renamed (the network, the optimizer,
where the sample stands); log.jsonl, one line a step; probe.jsonl, one
line a probe; pi.pt, the network as a checkpoint the players load, written
when the tool ends. With the EMA: ema.pt, the averages, saved after each
state.pt; probe_ema.jsonl, one line an average's probe; pi_ema_<decay>.pt,
each average as pi.pt is, written with it, and a copy of each in
ema/step_NNNNNN/ where it was probed at that step. At each chunk's end,
and when the tool leaves inside one, teach.log has a line of what the
replay of its games counted (tools/pg_positions.py) and of the seconds the
steps waited for them; the probe's games have theirs at a process's first
probe.

**Ended from outside** (scripts/teach_legs_local.py, when the machine's
user takes the GPU; a restart of the machine), the tool goes on from
state.pt, saved every --save-minutes: the steps taken since are taught
again. Their lines leave the logs at the next start for
log.retaken.jsonl, probe.retaken.jsonl and probe_ema.retaken.jsonl, each
with `retaken`: the step that start went on from, and when. A step's line
there and its line in the log read the same group, at the same weights for
the first step taken again: what a start changes, read for nothing. A last
line cut short is dropped.

    python tools/pg_teach.py --start fresh.pt --run <simple_loop> --rounds 609 1027 --out DIR \\
        --lr 1e-4 --warmup 100 --seed 20261204 --device cuda --fp16 --packed-trunk --minutes 120
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from scripts.local_machine import write_stop  # noqa: E402
from tools.pg_adam_step import BETA1, BETA2, EPS, group_norms, norm, squares  # noqa: E402
from tools.pg_ema import EMA_PROBE_EVERY, ROWS as EMA_ROWS, TeachingEMA, atomic_save, settings_refused  # noqa: E402
from tools.pg_game_pass import GamePass, GamePassConfig, game_records, own_sides  # noqa: E402
from tools.pg_loss_scale import LossScale  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import disagreements  # noqa: E402
from tools.sequence_setup import shape_of  # noqa: E402
from wesnoth_ai.checkpoint_structure import checkpoint_structure, saved_structure  # noqa: E402
from wesnoth_ai.constants import OBSERVATION_EPOCH  # noqa: E402
from wesnoth_ai.host_copy import copy_into, to_host  # noqa: E402
from wesnoth_ai.param_groups import named_model_parameters  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402
from wesnoth_ai.turn_form import turn_form_of  # noqa: E402
from wesnoth_ai.turn_rows import NEAR  # noqa: E402

log = logging.getLogger("pg_teach")


def card_memory() -> Optional[Tuple[float, float]]:
    """(the MB that other programs hold on the card now, the MB this
    process holds on it): Windows' counters (scripts/gpu_yield.py). This
    process is the one that holds the teaching's share. None when they
    cannot be read."""
    from scripts.gpu_yield import gpu_memory, others_memory_mb
    memory = gpu_memory(timeout_s=30.0)
    if not memory[0]:
        return None
    pid = os.getpid()
    own = max((mb for (_, p), mb in memory[1].items() if p == pid), default=0.0)
    return others_memory_mb(memory, {pid}), own

EXIT_STOP, EXIT_FAILED, EXIT_BARRIER, EXIT_ROOM = 2, 5, 6, 7


def _rows(path: Path) -> List[Dict]:
    """A .jsonl file's rows; none without the file. A last line that is
    not whole is left out: the tool was ended while it wrote it."""
    if not path.is_file():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
    return rows


def retaken_name(name: str) -> str:
    """The file that keeps the rows a log of the run drops at a start
    (`Teaching._trim`): log.jsonl's go to log.retaken.jsonl."""
    stem, _, suffix = name.rpartition(".")
    return f"{stem}.retaken.{suffix}"


def round_games(run: Path, first: int, last: int) -> Tuple[Dict[str, Path], Dict[str, str]]:
    """({game: its record}, {game: the sha256 of the network whose sides are
    taught}) over the rounds first..last of a simple-loop run: the records
    of round_NNNN/games_self and games_past, and the checkpoint the round's
    pass differentiated (round_NNNN/grad.json)."""
    records: Dict[str, Path] = {}
    players: Dict[str, str] = {}
    for n in range(first, last + 1):
        d = Path(run) / f"round_{n:04d}"
        summary = d / "grad.json"
        if not summary.is_file():
            raise FileNotFoundError(f"{summary}: the round's pass left no summary, so its player is not known")
        sha = json.loads(summary.read_text(encoding="utf-8"))["checkpoint_sha256"]
        for stem, path in game_records([d / "games_self", d / "games_past"]).items():
            if stem in records:
                raise ValueError(f"two records answer to {stem}: {records[stem]} and {path}")
            records[stem] = path
            players[stem] = sha
    return records, players


def games_digest(players: Dict[str, str]) -> str:
    """The sha256 of the games' names and players: a start over other games
    is another teaching."""
    h = hashlib.sha256()
    for game in sorted(players):
        h.update(f"{game}\t{players[game]}\n".encode("utf-8"))
    return h.hexdigest()


def step_readings(r: Dict) -> Dict[str, float]:
    """A group's readings a decision, from the pass's sums: the policy's
    cross-entropy (the loss is minus the log probabilities' sum plus the
    value head's cross-entropies), the KL estimate from the players' laws,
    the value head's cross-entropy and squared error, and the squared error
    of the estimates the players logged. Taught whole laws, whose loss is
    their two KLs, it has these too: `law_kl` and `value_law_kl`. `rows_went`:
    the share of the rows that the way back went over, where it drew them."""
    n = max(1, int(r["decisions"]))
    sums = [float(x) for x in r["sums"]]
    out = {"policy_ce": (r["loss"] - sums[4]) / n, "teacher_kl": sums[2] / n, "value_ce": sums[4] / n,
           "value_se": sums[5] / n, "teacher_value_se": r["squares"][1] / n}
    if "law_kls" in r:                       # sums[2]: the logged log probabilities less the network's
        kl, value_kl = (float(x) for x in r["law_kls"])
        out.update(policy_ce=(sums[2] - r["logged"]) / n, law_kl=kl / n, value_law_kl=value_kl / n)
    if "went" in r:
        out["rows_went"] = sum(r["went"]) / len(r["went"]) / r["rows"]
    return out


def laws_said(row: Dict) -> str:
    """What a line of the log says of the two KLs, where the loss is theirs."""
    return (f"KL from the teacher's laws {row['law_kl']:.4f}, its win estimate's {row['value_law_kl']:.4f}; "
            if "law_kl" in row else "")


class TeachPass(GamePass):
    """The loop's pass with weight 1 on every decision, on a network held in
    memory, over the game-sides `players` names (game -> the sha256 of the
    network whose sides are taught). Its groups stand in an order shuffled
    by `order_seed`. It holds no replay check: the logged probabilities are
    another network's. `teachers`: the (encoder, model) of each network whose
    laws the decisions are taught in place of the players' moves; `both_ends`:
    they read each board from its other end too."""

    def __init__(self, network, records: Dict[str, Path], players: Dict[str, str], device: torch.device,
                 config: GamePassConfig, order_seed: str, teachers: Sequence[Tuple] = (), both_ends: bool = False):
        self.players, self.teachers, self.both_ends = dict(players), tuple(teachers), bool(both_ends)
        super().__init__(None, records, device, config, network=network)
        if self.teachers:
            self.turns.teachers, self.turns.both_ends = self.teachers, self.both_ends
        random.Random(order_seed).shuffle(self.groups)

    def _sides(self, facts):
        if self.teachers:                       # they have a law at every decision, whoever took it
            return {GameSide(g, side): f for g, of in facts.items() for side, f in of.items()}, 0
        sides: Dict[GameSide, dict] = {}
        others = 0
        for sha in sorted({self.players[g] for g in facts}):
            mine, skipped = own_sides({g: f for g, f in facts.items() if self.players[g] == sha}, sha,
                                      self.config.slots, self.config.procedure)
            sides.update(mine)
            others += skipped
        return sides, others

    def _weights(self, side, rows):
        return [1.0] * len(rows)

    def read(self) -> Dict[str, float]:
        """`step_readings` over every group, forward only: nothing is
        trained and no gradient is kept. The games' positions stay in the
        loader, so a second reading replays nothing."""
        recompute, self.recompute = self.recompute, False
        total: Dict = {}
        try:
            with torch.no_grad():
                for group in self.groups:
                    loss, r = self._forward_group(group)
                    for name, x in {**r, "loss": loss}.items():
                        total[name] = total.get(name, 0.0) + to_host(torch.as_tensor(x)).double()
        finally:
            self.recompute = recompute
        total = {name: [float(v) for v in x] if x.dim() else float(x) for name, x in total.items()}
        return {"game_sides": len(self.sides), "decisions": int(total["decisions"]), **step_readings(total)}


LAST_RATE = 0.05                            # of the learning rate, at --fall-until: the small network's teaching (tools/turn_teach.py)

# What makes a turn's rows: a teacher reads those of the network it teaches.
READS_ALIKE = ("turn_form", "unit_row_version", "relevant_set_version", "observation_parity", "unit_type_to_id",
               "faction_to_id")


def teacher_beside(path: Path, taught: Dict, device: torch.device) -> Tuple:
    """The (encoder, model) at `path`, to teach the network of the checkpoint `taught`."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    its, own = ({**c, **saved_structure(c)} for c in (ck, taught))
    if not own["turn_form"]:
        raise ValueError("whole laws are taught to a network that reads a side's turn as one sequence")
    differ = [k for k in READS_ALIKE if its[k] != own[k]]
    if differ:
        raise ValueError(f"{path} does not read a turn as the network it would teach: {', '.join(differ)} differ")
    return tuple(m.requires_grad_(False) for m in network_of(ck, device))


@dataclass(frozen=True)
class TeachConfig:
    start_sha256: str                       # the network the teaching starts from
    games: int                              # the games it samples, the probe's among them
    games_digest: str                       # `games_digest` of them
    seed: int                               # the sample's order
    lr: float
    warmup: int                             # steps over which the learning rate rises linearly (0: none)
    chunk_games: int = 64                   # games dealt into groups at a time
    streams: int = 4                        # game-sides a group holds at most
    group_decisions: int = 8192             # decisions a group holds at most
    slots: int = 64                         # the memory size the players played at
    fp16: bool = False                      # the device's float16 autocast, loss-scaled (CUDA only)
    packed: Optional[bool] = None           # None: the trunk the forward picks
    probe_games: int = 8                    # games held out for the probe, the first of the sample's order
    probe_every: int = 25                   # steps between two probes (0: no probe)
    fall_until: int = 0                     # the step by which the learning rate has fallen to LAST_RATE of it (0: it stays)
    turn_form: int = 0                      # the start is made to read a side's turn as one sequence (turn_form_of)
    teacher_sha256: str = ""                # the network whose whole laws are taught ("": the players' moves are); several: +
    teachers_both_ends: bool = False        # they read each board from its other end too


class Teaching:
    """The teaching of the module docstring in `out`: begun from the
    checkpoint `start`, or gone on from `out`/state.pt."""

    def __init__(self, out: Path, start: Path, records: Dict[str, Path], players: Dict[str, str],
                 config: TeachConfig, device: torch.device, workers: int = 0, verify: bool = True,
                 recompute_layers_from: Optional[int] = None, keep_layers_under_mb: float = 0.0,
                 keep_layers_until_mb: float = 0.0,
                 card: Callable[[], Optional[Tuple[float, float]]] = card_memory,
                 ema_decays: Sequence[float] = (), ema_probe_every: int = 0, teachers: Sequence[Path] = (),
                 turn_rows: int = GamePassConfig.turn_rows, rows_under: float = 0.0):
        # The EMA reading's settings (tools/pg_ema.py), outside the config too: they change nothing taught.
        refused = settings_refused(ema_decays, config.probe_every, ema_probe_every)
        if refused:
            raise ValueError(refused)
        self.out, self.config, self.device = Path(out), config, device
        self.records, self.players = dict(records), dict(players)
        self.workers, self.verify = int(workers), bool(verify)
        # How the pass computes the gradient, not what is taught: outside the config that a going-on is held to.
        self.recompute_layers_from, self.turn_rows, self.rows_under = recompute_layers_from, int(turn_rows), float(rows_under)
        # A step starts keeping its layers together when `card` reads the others at less than the first (0: every
        # step as set above), and the steps after it go on while it reads them at less than the second.
        self.keep_layers_under_mb, self.card = float(keep_layers_under_mb), card
        self.keep_layers_until_mb = max(float(keep_layers_until_mb), self.keep_layers_under_mb)
        self._together = False
        self.out.mkdir(parents=True, exist_ok=True)
        self._hold_config()
        order = sorted(self.records)
        random.Random(config.seed).shuffle(order)
        self.probe_games, self.order = order[:config.probe_games], order[config.probe_games:]
        state_path = self.out / "state.pt"
        state = torch.load(state_path, map_location="cpu", weights_only=True) if state_path.is_file() else None
        ck = state["checkpoint"] if state else torch.load(start, map_location="cpu", weights_only=True)
        if config.turn_form:
            ck = turn_form_of(ck, config.turn_form)
        self.encoder, self.model = network_of(ck, device)
        self.teachers = [teacher_beside(Path(t), ck, device) for t in teachers]
        self.named = named_model_parameters(self.model, self.encoder)
        self.names = [n for n, _ in self.named]
        # What a checkpoint holds beside the weights, and the entries of the
        # two states that are not trained (buffers): saved as they stand.
        self._head = {"observation_epoch": int(OBSERVATION_EPOCH),
                      "arch": shape_of(ck),
                      "relevant_set_hexes": True, "fog_hides_enemy_villages": True, "terrain_multi_hot": True,
                      **checkpoint_structure(self.model, self.encoder),
                      "unit_type_to_id": dict(ck["unit_type_to_id"]), "faction_to_id": dict(ck["faction_to_id"])}
        trained = set(self.names)
        self._fixed = {owner: {k: to_host(v.detach()).clone() for k, v in module.state_dict().items()
                               if f"{owner}.{k}" not in trained}
                       for owner, module in (("model", self.model), ("encoder", self.encoder))}
        self.master = [torch.nn.Parameter(to_host(p.detach(), torch.float32, copy=True)) for _, p in self.named]
        self.opt = torch.optim.Adam(self.master, lr=config.lr, betas=(BETA1, BETA2), eps=EPS, maximize=True)
        self.loss_scale = LossScale() if config.fp16 else None
        self.step = self.chunk = self.group = self.decisions = 0
        if state:
            if list(state["names"]) != self.names:
                raise ValueError(f"{state_path} holds the optimizer of other parameters")
            self.opt.load_state_dict(state["optimizer"])
            self.step, self.chunk, self.group = int(state["step"]), int(state["chunk"]), int(state["group"])
            self.decisions = int(state["decisions"])
            if self.loss_scale is not None and state.get("loss_scale"):
                self.loss_scale.scale = self.loss_scale.smallest = float(state["loss_scale"])
        self._probe_pass: Optional[TeachPass] = None
        self.probes = {int(r["step"]): r for r in self._trim("probe.jsonl")}
        steps = self._trim("log.jsonl")
        if len(steps) != self.step:
            log.warning("log.jsonl holds %d of the state's %d steps", len(steps), self.step)
        ema_rows = self._trim(EMA_ROWS)             # at every start: lines of steps taught again move off, EMA or not
        self.ema: Optional[TeachingEMA] = None
        if ema_decays:
            if ema_probe_every and not (config.probe_every and self.probe_games):
                log.info("the EMA is kept and exported but not probed: the teaching has no probe to read beside")
                ema_probe_every = 0
            self.ema = TeachingEMA(self.out, self.names, self.master, self.step, ema_decays, ema_probe_every,
                                   ema_rows)

    # ---- what the run holds on disk ---------------------------------------
    def _hold_config(self) -> None:
        path = self.out / "config.json"
        mine = asdict(self.config)
        if path.is_file():
            added = {f.name: f.default for f in fields(TeachConfig)
                     if f.name in ("fall_until", "turn_form", "teacher_sha256", "teachers_both_ends")}
            held = {**added, **json.loads(path.read_text(encoding="utf-8"))}      # a run from before they existed
            if held != mine:
                differ = sorted(k for k in set(held) | set(mine) if held.get(k) != mine.get(k))
                raise ValueError(f"{path} holds another teaching: {', '.join(differ)} differ")
        elif (self.out / "state.pt").exists():
            raise ValueError(f"{self.out} holds a state and no config.json")
        else:
            path.write_text(json.dumps(mine, indent=1) + "\n", encoding="utf-8")

    def _trim(self, name: str) -> List[Dict]:
        """The rows of a log of the run up to the state's step, the log
        written again with them alone. The rows of steps after it were
        taken after the last save, and the steps are taken again: those
        rows move to the log's `retaken_name` (module docstring). A last
        line cut short is dropped."""
        path = self.out / name
        rows = _rows(path)
        kept = [r for r in rows if int(r["step"]) <= self.step]
        text = "".join(json.dumps(r) + "\n" for r in kept)
        held = path.read_text(encoding="utf-8") if path.is_file() else text
        if held != text:
            later = [r for r in rows if int(r["step"]) > self.step]
            self._keep_retaken(name, later)
            done = []
            if later:
                done.append(f"{len(later)} of its rows, of steps after the last save, moved to {retaken_name(name)}")
            if sum(1 for line in held.splitlines() if line.strip()) > len(rows):
                done.append("a last line cut short dropped")
            log.info("%s written again: %s", name, "; ".join(done) or "the same rows, laid out as the tool writes them")
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
        return kept

    def _keep_retaken(self, name: str, rows: List[Dict]) -> None:
        """`rows` added to the log's `retaken_name`, each marked with the
        step this start goes on from; a row already there (a start ended
        before it wrote the log again) is not added twice."""
        path = self.out / retaken_name(name)
        held = _rows(path)
        seen = {json.dumps({k: v for k, v in r.items() if k != "retaken"}, sort_keys=True) for r in held}
        mark = {"from_step": self.step, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        new = [{**r, "retaken": mark} for r in rows if json.dumps(r, sort_keys=True) not in seen]
        if new:
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in held + new), encoding="utf-8")
            os.replace(tmp, path)

    def _append(self, name: str, row: Dict) -> None:
        with open(self.out / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def _states(self, weights: Optional[Sequence[torch.Tensor]] = None
                ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """(the model's state, the encoder's) from the weights of record,
        or from `weights` in their order (an average's: tools/pg_ema.py)."""
        states = {owner: dict(fixed) for owner, fixed in self._fixed.items()}
        for name, m in zip(self.names, self.master if weights is None else weights):
            owner, _, key = name.partition(".")
            states[owner][key] = m.detach()
        return states["model"], states["encoder"]

    def checkpoint(self, weights: Optional[Sequence[torch.Tensor]] = None) -> Dict:
        """The network as a checkpoint the players load (`_states`)."""
        model_state, encoder_state = self._states(weights)
        c = self.config
        return {**self._head, "model_state": model_state, "encoder_state": encoder_state,
                "teaching": {"step": self.step, "decisions": self.decisions, "start_sha256": c.start_sha256,
                             "lr": c.lr, "warmup": c.warmup, "fall_until": c.fall_until, "seed": c.seed, "games_digest": c.games_digest}}

    def save(self) -> None:
        atomic_save({"checkpoint": self.checkpoint(), "names": self.names, "optimizer": self.opt.state_dict(),
                     "step": self.step, "chunk": self.chunk, "group": self.group, "decisions": self.decisions,
                     "loss_scale": None if self.loss_scale is None else self.loss_scale.scale},
                    self.out / "state.pt")
        if self.ema is not None:
            self.ema.save(self.step)
        log.info("saved at step %d (chunk %d, group %d)", self.step, self.chunk, self.group)

    def export(self) -> Path:
        path = self.out / "pi.pt"
        atomic_save(self.checkpoint(), path)
        if self.ema is not None:
            self.ema.export(self.checkpoint, self.step)
        return path

    # ---- the pass, the step and the probe ---------------------------------
    def _pass(self, games: Sequence[str], order_seed: str, workers: int) -> TeachPass:
        c = self.config
        config = GamePassConfig(streams=c.streams, group_decisions=c.group_decisions, slots=c.slots,
                                workers=workers, fp16=c.fp16, packed=c.packed, verify=self.verify,
                                recompute_layers_from=self.recompute_layers_from, turn_rows=self.turn_rows,
                                rows_under=self.rows_under)
        p = TeachPass((self.encoder, self.model), {g: self.records[g] for g in games},
                      {g: self.players[g] for g in games}, self.device, config, order_seed, self.teachers,
                      c.teachers_both_ends)
        if self.loss_scale is not None:
            p.loss_scale = self.loss_scale           # one scale for the whole teaching, not one a chunk
        return p

    def _layers(self, chunk_pass: TeachPass) -> Optional[Dict]:
        """Chooses how the next step recomputes its layers and tells the
        pass (module docstring, "The card's room"). What the step's line
        records of it: {} where the choice is not asked for, and None
        when this process, which kept its layers together, must end for a
        fresh one to take them in turn."""
        if self.keep_layers_under_mb <= 0 or self.recompute_layers_from is None:
            return {}
        held, own = self.card() or (None, None)
        level = self.keep_layers_until_mb if self._together else self.keep_layers_under_mb
        together = held is not None and held < level
        if together != self._together:
            reading = "no reading of the card" if held is None else f"the other programs hold {held:,.0f} MB"
            log.info("from step %d a step's layers are %s: %s (the level is %.0f MB)", self.step + 1,
                     "kept together" if together else "recomputed in turn", reading, level)
            if not together:
                return None
        self._together = together
        chunk_pass.keep_layers_together(together)
        return {"layers_together": together, "others_mb": held, "own_mb": own}

    def _replayed(self, what: str, loader) -> None:
        """teach.log's line of what the replay of `what`'s games counted in
        this process (`loader`'s counts: tools/pg_positions.py,
        `positions_of`) and of the seconds the steps waited for positions,
        which their `seconds` include (none for the probe's, replayed on
        this thread within its first reading). A count other than the
        tallies (a replayed position that disagrees with its log, a logged
        estimate that is not finite) makes it a warning: each should read
        0."""
        counts = dict(sorted(loader.counts.items()))
        off = disagreements(counts)
        (log.warning if off else log.info)(
            "%s replayed in this process: %s; %.1f s waiting for positions%s", what, json.dumps(counts),
            loader.wait_seconds, f" (not 0: {', '.join(off)})" if off else "")

    def _leave_for_room(self) -> int:
        """Ends at a step's edge for a fresh process to take the layers
        in turn: the state alone, since the teaching goes on at once."""
        self.save()
        log.info("PG_TEACH_ROOM at step %d, %d decisions taught", self.step, self.decisions)
        return EXIT_ROOM

    def learning_rate(self, step: int) -> float:
        """The learning rate of step `step` (the first is 1)."""
        c = self.config
        if step <= c.warmup or not c.fall_until:
            return c.lr * min(1.0, step / max(1, c.warmup))
        part = min(1.0, (step - c.warmup) / max(1, c.fall_until - c.warmup))
        return c.lr * (LAST_RATE + (1 - LAST_RATE) * 0.5 * (1 + math.cos(math.pi * part)))

    def _apply(self, grad: Dict[str, torch.Tensor], decisions: int) -> Dict:
        """One Adam step along `grad` (an ascent direction summed over
        `decisions`) divided by its decisions, on the weights of record,
        copied to the device after; the step's norms."""
        lr = self.learning_rate(self.step + 1)
        for g in self.opt.param_groups:
            g["lr"] = lr
        mean = {}
        for name, m in zip(self.names, self.master):
            g = grad.get(name)
            m.grad = None if g is None else to_host(g / decisions, torch.float32)
            if g is not None:
                mean[name] = m.grad
        before = [m.detach().clone() for m in self.master]
        self.opt.step()
        update = {name: m.detach() - b for name, m, b in zip(self.names, self.master, before)}
        with torch.no_grad():
            for (_, p), m in zip(self.named, self.master):
                copy_into(p, m)
        self.model.weights_changed()
        for m in self.master:
            m.grad = None
        self.step += 1
        self.decisions += decisions
        if self.ema is not None:
            self.ema.update()                      # reads the weights of record, writes nothing read here
        update_sums = squares(update)              # read once for the norm and the groups' norms
        return {"lr": lr, "grad_norm": norm(squares(mean)), "update_norm": norm(update_sums),
                "update_norms": group_norms(update_sums)}

    def probe(self) -> Optional[str]:
        """Read the held-out games at the present step, once a step
        (probe.jsonl); the barrier's reason when the reading is above the
        first probe's."""
        if not self.config.probe_every or not self.probe_games or self.step in self.probes:
            return None
        probe_pass, first = self._held_out()
        t0 = time.perf_counter()
        row = {"step": self.step, **probe_pass.read(), "seconds": time.perf_counter() - t0,
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        self._append("probe.jsonl", row)
        self.probes[self.step] = row
        if first:                                   # after the row is kept; later readings count nothing
            self._replayed("the probe's games", probe_pass.loader)
        log.info("probe at step %d: %d game-sides, %d decisions in %.0f s; %spolicy CE %.4f, KL from the players "
                 "%.4f, value CE %.4f (squared error %.3f, the players' %.3f)", self.step, row["game_sides"],
                 row["decisions"], row["seconds"], laws_said(row), row["policy_ce"], row["teacher_kl"],
                 row["value_ce"], row["value_se"], row["teacher_value_se"])
        first = self.probes[min(self.probes)]
        taught, name = (("law_kl", "KL from the teacher's laws") if "law_kl" in row
                        else ("policy_ce", "cross-entropy"))
        if row[taught] > first[taught]:
            return (f"the probe at step {self.step} reads the policy's {name} at {row[taught]:.4f} nats "
                    f"a decision, above the first probe's {first[taught]:.4f} (step {first['step']})")
        return None

    def _held_out(self) -> Tuple[TeachPass, bool]:
        """(the pass over the probe's games, whether this call built it): it
        is built by the first reading of a process, the probe's or the
        EMA's, whose caller then writes the games' replay line."""
        first = self._probe_pass is None
        if first:
            self._probe_pass = self._pass(self.probe_games, "probe", 0)
        return self._probe_pass, first

    def _probes(self) -> Optional[int]:
        """The probe, then the EMA's where it is due (tools/pg_ema.py,
        `TeachingEMA.probe`): the exit status of a stop either one calls
        for, the barrier's first; None to go on."""
        why = self.probe()
        if why:
            return self._halt(why, EXIT_BARRIER)
        if self.ema is None or not self.ema.due(self.step):
            return None
        probe_pass, first = self._held_out()
        why = self.ema.probe(self.step, self.named, self.model, probe_pass.read, self.probes.get(self.step),
                             self.device)
        if first:
            self._replayed("the probe's games", probe_pass.loader)
        return self._halt(why, EXIT_FAILED) if why else None

    def _halt(self, why: str, code: int) -> int:
        """Stop for a reason that a plain restart must not ignore: a STOP
        file holds it."""
        log.error("PG_TEACH_STOPPED %s", why)
        write_stop(self.out, why)
        self.save()
        self.export()
        return code

    def _end(self, word: str, code: int) -> int:
        """Leave at a step's edge: a last probe, the state, the checkpoint."""
        halted = self._probes()
        if halted is not None:
            return halted
        self.save()
        self.export()
        log.info("PG_TEACH_%s at step %d, %d decisions taught", word, self.step, self.decisions)
        return code

    # ---- the run ----------------------------------------------------------
    def run(self, steps: int = 0, minutes: float = 0.0, save_minutes: float = 120.0,
            guard: Optional[Callable[[], Optional[str]]] = None, until_step: int = 0) -> int:
        """Teach until `steps` more steps (0: no limit), `minutes` (0: no
        limit), `until_step` steps in all (0: no limit), a STOP file, the
        games' end or a stop (module docstring): the exit status. `guard`
        is asked after each group's gradient and before its step; a reason
        it returns stops the run with that step not taken."""
        if (self.out / "STOP").exists():
            log.error("PG_TEACH_STOPPED a STOP file stands in %s: nothing is run", self.out)
            return EXIT_STOP
        if until_step and self.step >= until_step:
            return self._end("LIMIT", 0)
        begun = saved = time.monotonic()
        taken = 0
        size = self.config.chunk_games
        while self.chunk * size < len(self.order):
            games = self.order[self.chunk * size:(self.chunk + 1) * size]
            chunk_pass = self._pass(games, f"{self.config.seed}:{self.chunk}", self.workers)
            log.info("chunk %d: %d games, %d game-sides taught in %d groups (%d sides of other players left out)",
                     self.chunk, len(games), len(chunk_pass.sides), len(chunk_pass.groups), chunk_pass.skipped)
            try:
                gradients = chunk_pass.group_gradients(self.group)
                while True:
                    if self.step % max(1, self.config.probe_every) == 0:
                        halted = self._probes()
                        if halted is not None:
                            return halted
                    # Chosen only where a group is left: a reading at a chunk's end would be no step's.
                    layers = self._layers(chunk_pass) if self.group < len(chunk_pass.groups) else {}
                    if layers is None:
                        return self._leave_for_room()
                    try:
                        k, group, grad, r, seconds = next(gradients)
                    except StopIteration:
                        break
                    except FloatingPointError as e:          # the loss scale's floor (tools/pg_loss_scale.py)
                        return self._halt(f"step {self.step + 1}: {e}", EXIT_FAILED)
                    why = guard() if guard is not None else None
                    if why is None and not r["finite"]:
                        why = f"the gradient of step {self.step + 1} is not finite"
                    if why:
                        return self._halt(why, EXIT_FAILED)
                    t0 = time.perf_counter()
                    applied = self._apply(grad, int(r["decisions"]))
                    del grad
                    self.group = k + 1
                    row = {"step": self.step, "chunk": self.chunk, "group": k, "game_sides": len(group),
                           "decisions": int(r["decisions"]), "shadow": int(r["shadow"]), "time_steps": int(r["steps"]),
                           **step_readings(r), **applied, "loss_scale": r["scale"], "seconds": seconds, **layers,
                           "apply_seconds": time.perf_counter() - t0, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
                    self._append("log.jsonl", row)
                    log.info("step %d: %d game-sides, %d decisions in %.0f s; %spolicy CE %.4f, KL from the players "
                             "%.4f, value CE %.4f (squared error %.3f, the players' %.3f); lr %.3g, update %.3g",
                             self.step, len(group), row["decisions"], seconds, laws_said(row), row["policy_ce"],
                             row["teacher_kl"],
                             row["value_ce"], row["value_se"], row["teacher_value_se"], row["lr"],
                             row["update_norm"])
                    taken += 1
                    now = time.monotonic()
                    if (self.out / "STOP").exists():
                        return self._end("STOP", EXIT_STOP)
                    if ((steps and taken >= steps) or (minutes and now - begun >= 60.0 * minutes)
                            or (until_step and self.step >= until_step)):
                        return self._end("LIMIT", 0)
                    if now - saved >= 60.0 * save_minutes:
                        self.save()
                        saved = now
            finally:
                chunk_pass.loader.close()                # first: the replay's workers end whatever the line does
                self._replayed(f"chunk {self.chunk}", chunk_pass.loader)
            self.chunk += 1
            self.group = 0
        return self._end("DONE", 0)


def main(argv: Optional[List[str]] = None, guard: Optional[Callable[[], Optional[str]]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--start", type=Path, required=True, help="the network the teaching starts from")
    ap.add_argument("--run", type=Path, required=True, help="the simple-loop run whose rounds hold the games")
    ap.add_argument("--rounds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--warmup", type=int, required=True, help="steps of the learning rate's linear rise (0: none)")
    ap.add_argument("--fall-until", type=int, default=0, metavar="STEP",
                    help=f"the learning rate falls along a half cosine to {LAST_RATE} of it at this step (0: it stays)")
    ap.add_argument("--seed", type=int, required=True, help="the sample's order")
    defaults = TeachConfig("", 0, "", 0, 0.0, 0)
    ap.add_argument("--chunk-games", type=int, default=defaults.chunk_games)
    ap.add_argument("--streams", type=int, default=defaults.streams, help="game-sides a step holds at most")
    ap.add_argument("--group-decisions", type=int, default=defaults.group_decisions)
    ap.add_argument("--slots", type=int, default=defaults.slots)
    ap.add_argument("--probe-games", type=int, default=defaults.probe_games, help="games held out for the probe")
    ap.add_argument("--probe-every", type=int, default=defaults.probe_every, help="steps between probes (0: none)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--turn-form", type=int, nargs="?", default=0, const=NEAR, metavar="NEAR",
                    help="teach the start to read a side's turn as one sequence, in which the hexes at most NEAR from a "
                         f"unit that changed are read again (wesnoth_ai/turn_form.py; NEAR alone: {NEAR})")
    ap.add_argument("--teacher", type=Path, nargs="+", default=[], metavar="CHECKPOINT",
                    help="for a network of that form: teach the whole laws of this one, in place of the players' "
                         "moves and the results; of several, the law on which they agree")
    ap.add_argument("--teachers-both-ends", action="store_true",
                    help="each teacher reads a board from its other end too, and they teach the law on which all readings agree")
    ap.add_argument("--turn-rows", type=int, default=GamePassConfig.turn_rows,
                    help="rows a forward of turns holds at most (less of the device's memory; the same gradient)")
    ap.add_argument("--rows-under", type=float, default=0.0, metavar="LENGTH",
                    help="the way back of a network that reads turns goes over drawn rows: those of a gradient this long "
                         "always, a shorter one's with its share of that length as the chance (0: over all)")
    ap.add_argument("--fp16", action="store_true", help="the device's float16 autocast with a loss scale")
    ap.add_argument("--packed-trunk", action="store_true")
    ap.add_argument("--workers", type=int, default=3, help="replay processes")
    ap.add_argument("--recompute-layers-from", type=int, default=None, metavar="TOKENS",
                    help="recompute each trunk layer in turn in the steps of at least this many tokens "
                         "(0: every step; default: none): less of the device's memory, one forward more")
    ap.add_argument("--keep-layers-under-mb", type=float, default=0.0, metavar="MB",
                    help="with --recompute-layers-from: a step starts keeping its layers together when the "
                         "card's other programs hold less than this, read before the step (0: never)")
    ap.add_argument("--keep-layers-until-mb", type=float, default=0.0, metavar="MB",
                    help="the steps after it go on keeping them while the others hold less than this (default: "
                         "--keep-layers-under-mb); at more, the tool ends for a fresh process to take them in "
                         "turn (exit 7)")
    ap.add_argument("--ema-decays", type=float, nargs="*", default=[], metavar="DECAY",
                    help="keep an average of the weights at each of these decays as a reading (tools/pg_ema.py; "
                         "default: none, and nothing of it runs)")
    ap.add_argument("--ema-probe-every", type=int, default=EMA_PROBE_EVERY,
                    help="steps between the averages' probes, a multiple of --probe-every (0: kept and exported, "
                         "never probed)")
    ap.add_argument("--no-verify", action="store_true", help="skip the records' fingerprints")
    ap.add_argument("--steps", type=int, default=0, help="stop after this many steps of this start (0: no limit)")
    ap.add_argument("--minutes", type=float, default=0.0, help="stop after this long (0: no limit)")
    ap.add_argument("--until-step", type=int, default=0,
                    help="stop once the teaching has taken this many steps in all (0: no limit)")
    ap.add_argument("--save-minutes", type=float, default=120.0, help="the state is saved this often")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    if 0 < args.fall_until <= args.warmup:
        ap.error("--fall-until lies after --warmup")
    if not args.lr > 0 or args.warmup < 0 or args.rounds[0] > args.rounds[1]:
        ap.error("--lr must be positive, --warmup not negative, and --rounds FIRST at most LAST")
    if args.keep_layers_under_mb > 0 and args.recompute_layers_from is None:
        ap.error("--keep-layers-under-mb chooses between the two ways of --recompute-layers-from: give that too")
    if args.keep_layers_until_mb and not args.keep_layers_until_mb >= args.keep_layers_under_mb > 0:
        ap.error("--keep-layers-until-mb goes with --keep-layers-under-mb and is at least as large")
    refused = settings_refused(args.ema_decays, args.probe_every, args.ema_probe_every)
    if refused:
        ap.error(refused)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(name)s %(levelname)s %(message)s")
    from tools.eval_provenance import file_sha256
    records, players = round_games(args.run, *args.rounds)
    config = TeachConfig(start_sha256=file_sha256(args.start), games=len(records),
                         games_digest=games_digest(players), seed=args.seed, lr=args.lr, warmup=args.warmup,
                         fall_until=args.fall_until,
                         chunk_games=args.chunk_games, streams=args.streams, group_decisions=args.group_decisions,
                         slots=args.slots, fp16=args.fp16, packed=True if args.packed_trunk else None,
                         probe_games=args.probe_games, probe_every=args.probe_every, turn_form=args.turn_form,
                         teacher_sha256="+".join(file_sha256(t) for t in args.teacher),
                         teachers_both_ends=args.teachers_both_ends)
    log.info("%d games of rounds %d to %d; config %s", len(records), *args.rounds, json.dumps(asdict(config)))
    teaching = Teaching(args.out, args.start, records, players, config, torch.device(args.device),
                        workers=args.workers, verify=not args.no_verify,
                        recompute_layers_from=args.recompute_layers_from,
                        keep_layers_under_mb=args.keep_layers_under_mb,
                        keep_layers_until_mb=args.keep_layers_until_mb,
                        ema_decays=args.ema_decays, ema_probe_every=args.ema_probe_every, teachers=args.teacher,
                        turn_rows=args.turn_rows, rows_under=args.rows_under)
    return teaching.run(steps=args.steps, minutes=args.minutes, save_minutes=args.save_minutes, guard=guard,
                        until_step=args.until_step)


if __name__ == "__main__":
    raise SystemExit(main())
