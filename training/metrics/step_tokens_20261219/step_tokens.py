"""step_tokens.py: the packed trunk's tokens at each time step of the
teaching's steps, counted on the CPU without running the network
(README.md).

A step of the teaching (tools/pg_teach.py) is one group of game-sides, run
from each side's first decision to its last: at time step t the pass stages
the positions of the sides still live at t, one row each, and the packed
trunk's input holds, for each row, its hexes, units, recruits and sightings,
its memory slots, one global token and one end_turn token
(wesnoth_ai/packed_trunk.py, `build_packed_layout`). This tool rebuilds the
group the teaching took for a logged step with the teaching's own classes,
replays its games with the teaching's own loader, stages every time step's
positions with the encoder's own staging and lays them out with the model's
own packed index, then reads the layout's length, which is the first
dimension of the trunk's input (tests/test_step_tokens_20261219.py holds
the two equal on a real pass).

How a step's group is rebuilt (line numbers of the teaching's code at
9bb85614; the logic they cite is the same at every commit the teaching has
run on, which the count's agreement with all its logged steps reads):
- the games: `round_games` over the run's rounds, every game name sorted
  and shuffled by the configuration's seed, the first `probe_games` held
  out (tools/pg_teach.py:310-312, `Teaching.__init__`); chunk c is the
  taught games c*chunk_games to (c+1)*chunk_games (pg_teach.py:581-582);
- the groups: a `TeachPass` over the chunk's games with the teaching's
  settings and order seed "<seed>:<chunk>" (pg_teach.py:434-443,
  `Teaching._pass`; pg_teach.py:583), which picks each round's own
  game-sides (`TeachPass._sides`), deals them longest first
  (tools/pg_game_pass.py:177-193, `deal_groups`) and shuffles the groups
  (pg_teach.py:237); the logged step's `group` indexes that list
  (pg_teach.py:612);
- each time step: the live rows as `GamePass._forward_group` takes them
  (pg_game_pass.py:337-340), each with the pass's memory size
  (`Step(k=config.slots)`, pg_game_pass.py:339).

The network itself is a stand-in: the checkpoint's vocabularies and
structure (unit row, weapon pointer, distance term, memory, parity
observation) at a tiny width, or at the checkpoint's own width with
`--width checkpoint`. Staging and the layout read no weight and no width.

Each logged step's decisions, time steps, game-sides and refused rows are
held against its log.jsonl row, and each chunk's games, game-sides, groups
and left-out sides against teach.log's line for it; a disagreement is
written into the output and counted, never dropped.

Beside a running teaching: run as a program, the process lowers itself to
Idle priority (`idle_priority`; on Windows the replay's processes it starts
inherit the class), each process on one thread unless the thread variables
are set (`one_thread`); the replay runs on --workers processes (the main
process waits on them), so 3 workers are 4 processes in all. While a STOP file stands in
--watch, or no LEG_OPEN, it pauses between groups with no replay running
and starts nothing; it goes on when the STOP file is gone and LEG_OPEN
stands. The output is written a step at a time, and a new start goes on
after the steps it holds.

    python training/metrics/step_tokens_20261219/step_tokens.py --teaching <teaching dir> \\
        --out <steps.jsonl> [--steps 4001-4295] [--chunks 50-63] [--workers 3] [--watch <teaching dir>] [--no-lists]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tools.pg_game_pass import GamePass, GamePassConfig  # noqa: E402
from tools.pg_teach import TeachPass, games_digest, round_games  # noqa: E402
from tools.sequence_setup import ARCH, build_modules  # noqa: E402
from wesnoth_ai.checkpoint_structure import saved_structure  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402

CPU = torch.device("cpu")
# The stand-in's width when the checkpoint's own is not asked for: the suite's tiny network's
# (tests/helpers/pg_games.py, TINY_ARCH). Nothing counted here reads it.
TINY_WIDTH = {"d_model": 32, "num_layers": 1, "num_heads": 2, "d_ff": 64}
# teach.log's line for a chunk (pg_teach.py:584-585).
CHUNK_LINE = re.compile(r"chunk (\d+): (\d+) games, (\d+) game-sides taught in (\d+) groups "
                        r"\((\d+) sides of other players left out\)")
# The fields of a log.jsonl row a rebuilt group is held to.
HELD = ("game_sides", "decisions", "time_steps", "shadow")
# The per-step table's columns (checks.py's `table`, adjusted_reading.py): each step's sums, without its lists.
TABLE = ("step", "chunk", "group", "game_sides", "decisions", "time_steps", "shadow", "tokens_sum", "tokens_sq_sum",
         "tokens_max", "staged_sum", "staged_max", "side_sq_sum", "rows_longest_sq_sum", "seconds_logged",
         "layers_together", "agrees")
PAUSE_SECONDS = 30.0
# The thread pools a process may start, each held to one thread by `one_thread`.
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS")


# ---------------------------------------------------------------------------
# The teaching's sample
# ---------------------------------------------------------------------------

@dataclass
class Sample:
    """The teaching's games: `order` the taught ones in the teaching's
    order (the probe's left out), `players` the network whose sides each
    game teaches."""
    config: Dict
    records: Dict[str, Path]
    players: Dict[str, str]
    order: List[str]

    def chunk(self, c: int) -> List[str]:
        size = int(self.config["chunk_games"])
        return self.order[c * size:(c + 1) * size]


def teaching_command(teaching: Path) -> Dict:
    """--start, --run and --rounds of the newest start in teach.log (the
    runner's '==== <time> <python> scripts/teach_local.py -- <arguments>'
    lines)."""
    lines = [line for line in (teaching / "teach.log").read_text(encoding="utf-8", errors="replace").splitlines()
             if line.startswith("==== ") and " -- " in line]
    if not lines:
        raise ValueError(f"{teaching / 'teach.log'} names no start of the teaching")
    words = lines[-1].split(" -- ", 1)[1].split()
    found = {"start": Path(words[words.index("--start") + 1]), "run": Path(words[words.index("--run") + 1])}
    i = words.index("--rounds")
    found["rounds"] = (int(words[i + 1]), int(words[i + 2]))
    return found


def teaching_sample(config: Dict, run: Path, first: int, last: int) -> Sample:
    """The sample `Teaching.__init__` draws (pg_teach.py:310-312), held to
    the configuration's count and digest of the games."""
    records, players = round_games(run, first, last)
    if len(records) != int(config["games"]) or games_digest(players) != config["games_digest"]:
        raise ValueError(f"rounds {first} to {last} of {run} hold {len(records)} games of digest "
                         f"{games_digest(players)[:12]}, the teaching's configuration {config['games']} of "
                         f"{str(config['games_digest'])[:12]}")
    order = sorted(records)
    random.Random(config["seed"]).shuffle(order)
    return Sample(config=dict(config), records=records, players=players, order=order[int(config["probe_games"]):])


def stand_in_network(checkpoint: Path, own_width: bool = False):
    """(encoder, model) of the checkpoint's vocabularies and structure, as
    tools/pg_pass.py's `network_of` builds them, untrained: at the
    checkpoint's width with `own_width`, else at `TINY_WIDTH`."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    structure = saved_structure(ck)
    width = {k: int(ck["arch"][k]) for k in ARCH} if own_width else dict(TINY_WIDTH)
    encoder, model = build_modules(ck["unit_type_to_id"], ck["faction_to_id"], CPU, width,
                                   unit_row_version=structure["unit_row_version"],
                                   weapon_target=structure["weapon_target"],
                                   attention_distance=structure["attention_distance"])
    if model.memory_slots != int(structure["memory_slots"]) or not structure["observation_parity"]:
        raise ValueError(f"{checkpoint}: memory {structure['memory_slots']} and parity "
                         f"{structure['observation_parity']}, not the recipe's {model.memory_slots} and True")
    return encoder.eval(), model.eval()


def pass_config(config: Dict, workers: int, verify: bool) -> GamePassConfig:
    """The pass's settings as `Teaching._pass` sets them (pg_teach.py:436-438):
    the layers' recomputation chooses no token and is left out."""
    if config.get("packed") is not True:
        raise ValueError("the teaching did not run the packed trunk: its trunk's input is not counted here")
    return GamePassConfig(streams=int(config["streams"]), group_decisions=int(config["group_decisions"]),
                          slots=int(config["slots"]), workers=workers, fp16=bool(config["fp16"]),
                          packed=True, verify=verify)


def chunk_pass(sample: Sample, network, chunk: int, workers: int, verify: bool = True) -> TeachPass:
    """Chunk `chunk`'s pass as the teaching builds it (pg_teach.py:582-583)."""
    games = sample.chunk(chunk)
    if not games:
        raise ValueError(f"chunk {chunk} holds no game: the teaching has {len(sample.order)} taught games")
    return TeachPass(network, {g: sample.records[g] for g in games}, {g: sample.players[g] for g in games},
                     CPU, pass_config(sample.config, workers, verify), f"{sample.config['seed']}:{chunk}")


# ---------------------------------------------------------------------------
# A group's tokens
# ---------------------------------------------------------------------------

@dataclass
class GroupTokens:
    """A group's time steps as the pass stages them: per time step, the
    packed trunk's input rows (`tokens`), the encoder's staged stream
    tokens among them (`staged`: hexes, units, recruits and sightings; the
    rest is each row's memory slots, global and end_turn tokens), the
    game-sides live (`rows`), the sum over those of a side's tokens squared
    (`side_squares`: the varlen attention's own work goes with it) and the
    most tokens one side holds (`longest`)."""
    sides: List[Tuple[str, int, int]]
    decisions: int
    shadow: int
    tokens: List[int] = field(default_factory=list)
    staged: List[int] = field(default_factory=list)
    rows: List[int] = field(default_factory=list)
    side_squares: List[int] = field(default_factory=list)
    longest: List[int] = field(default_factory=list)

    @property
    def time_steps(self) -> int:
        return len(self.tokens)

    def summary(self) -> Dict:
        t, s = np.asarray(self.tokens, dtype=np.int64), np.asarray(self.staged, dtype=np.int64)
        rows, longest = np.asarray(self.rows, dtype=np.int64), np.asarray(self.longest, dtype=np.int64)
        return {"game_sides": len(self.sides), "decisions": self.decisions, "time_steps": self.time_steps,
                "shadow": self.shadow, "tokens_sum": int(t.sum()), "tokens_sq_sum": int((t * t).sum()),
                "tokens_max": int(t.max()), "staged_sum": int(s.sum()), "staged_max": int(s.max()),
                "side_sq_sum": int(sum(self.side_squares)), "rows_longest_sq_sum": int((rows * longest * longest).sum())}


def step_tokens(the_pass: GamePass, positions: Sequence) -> Tuple[int, int, np.ndarray]:
    """(the packed trunk's input rows, the staged stream tokens among them,
    each row's tokens) of one time step of `the_pass` over `positions`: the
    encoder's staging (`GameStateEncoder.stage_raws`, as `GamePass._step`
    stages, pg_game_pass.py:295) and the model's packed index of the batch
    (`WesnothModel.trunk_index`, the layout `_forward_embedded_packed`
    builds), each row at the pass's memory size."""
    staged = the_pass.encoder.stage_raws([p.raw for p in positions], device=CPU)
    index = the_pass.model.trunk_index(staged.sizes, staged.sighting_counts, [the_pass.config.slots] * len(positions),
                                       CPU, packed=True)
    cu = np.asarray(index.layout.cu_seqlens, dtype=np.int64)
    streams = sum(u + r + h for u, r, h in staged.sizes) + sum(staged.sighting_counts or ())
    return int(cu[-1]), int(streams), np.diff(cu)


def group_tokens(the_pass: GamePass, group: Sequence[GameSide]) -> GroupTokens:
    """The group's time steps, its rows taken as `GamePass._forward_group`
    takes them (pg_game_pass.py:324-340)."""
    rows = [the_pass.loader.side(g.file, g.side) for g in group]
    for g, r in zip(group, rows):
        if len(r) != the_pass.lengths[g]:
            raise RuntimeError(f"{g.file} side {g.side}: {len(r)} positions replayed for {the_pass.lengths[g]} "
                               f"logged decisions")
    out = GroupTokens(sides=[(g.file, int(g.side), len(r)) for g, r in zip(group, rows)],
                      decisions=sum(len(r) for r in rows), shadow=sum(int(p.shadow) for r in rows for p in r))
    for t in range(max(len(r) for r in rows)):
        positions = [r[t] for r in rows if t < len(r)]
        total, streams, per_side = step_tokens(the_pass, positions)
        out.tokens.append(total)
        out.staged.append(streams)
        out.rows.append(len(positions))
        out.side_squares.append(int((per_side * per_side).sum()))
        out.longest.append(int(per_side.max()))
    return out


# ---------------------------------------------------------------------------
# The logs
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> List[Dict]:
    """A .jsonl file's rows, a last line cut short left out (pg_teach.py:161, `_rows`)."""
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


def chunk_lines(teaching: Path) -> Dict[int, set]:
    """Per chunk, the (games, game-sides, groups, left-out sides) teach.log's
    lines give it (one a start of the chunk; all should agree)."""
    out: Dict[int, set] = {}
    path = teaching / "teach.log"
    if path.is_file():
        for m in CHUNK_LINE.finditer(path.read_text(encoding="utf-8", errors="replace")):
            out.setdefault(int(m.group(1)), set()).add(tuple(int(m.group(i)) for i in range(2, 6)))
    return out


def ranges(text: Optional[str]) -> Optional[set]:
    """'1-10,20' as {1..10, 20}; None for None."""
    if text is None:
        return None
    out = set()
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


# ---------------------------------------------------------------------------
# The run over logged steps
# ---------------------------------------------------------------------------

def leg_closed(watch: Optional[Path]) -> bool:
    """A STOP file stands in `watch`, or no LEG_OPEN: the teaching is in a stop."""
    return watch is not None and ((watch / "STOP").exists() or not (watch / "LEG_OPEN").exists())


def wait_for_leg(watch: Optional[Path], say: Callable[[str], None]) -> None:
    if not leg_closed(watch):
        return
    say(f"paused: a STOP file or no LEG_OPEN in {watch}")
    t0 = time.monotonic()
    while leg_closed(watch):
        time.sleep(PAUSE_SECONDS)
    say(f"resumed after {time.monotonic() - t0:.0f} s")


def count_steps(sample: Sample, network, logged: Sequence[Dict], out: Path, workers: int, verify: bool = True,
                chunks_seen: Optional[Dict[int, set]] = None, watch: Optional[Path] = None,
                with_lists: bool = True, say: Callable[[str], None] = print) -> Dict:
    """Each logged step's group rebuilt and counted, a line of `out` a step
    (steps already there are skipped). The disagreements found: rows whose
    held fields differ from the log, chunks whose counts differ from
    teach.log's."""
    done = {int(r["step"]) for r in read_jsonl(out)}
    todo = sorted((r for r in logged if int(r["step"]) not in done), key=lambda r: int(r["step"]))
    by_chunk: Dict[int, List[Dict]] = {}
    for r in todo:
        by_chunk.setdefault(int(r["chunk"]), []).append(r)
    found = {"steps": 0, "row_mismatches": [], "chunk_mismatches": [], "seconds": 0.0}
    out.parent.mkdir(parents=True, exist_ok=True)
    for chunk, rows in sorted(by_chunk.items()):
        rows.sort(key=lambda r: int(r["group"]))
        the_pass = None
        try:
            for i, row in enumerate(rows):
                if leg_closed(watch) and the_pass is not None:
                    the_pass.loader.close()                    # nothing of the replay runs through a stop
                    the_pass = None
                wait_for_leg(watch, say)
                t0 = time.perf_counter()
                if the_pass is None:
                    the_pass = chunk_pass(sample, network, chunk, workers, verify)
                    mine = (len(sample.chunk(chunk)), len(the_pass.sides), len(the_pass.groups), the_pass.skipped)
                    seen = (chunks_seen or {}).get(chunk)
                    if seen is not None and seen != {mine}:
                        found["chunk_mismatches"].append({"chunk": chunk, "rebuilt": mine, "teach_log": sorted(seen)})
                        say(f"chunk {chunk}: rebuilt {mine}, teach.log {sorted(seen)}")
                k = int(row["group"])
                group = the_pass.groups[k]
                after = the_pass.groups[int(rows[i + 1]["group"])] if i + 1 < len(rows) else []
                the_pass.loader.prefetch({g.file for g in group} | {g.file for g in after})
                counted = group_tokens(the_pass, group)
                the_pass.loader.keep_only({g.file for g in after})
                seconds = time.perf_counter() - t0
                s = counted.summary()
                logged_fields = {f: int(row[f]) for f in HELD}
                agree = all(s[f] == logged_fields[f] for f in HELD)
                line = {"step": int(row["step"]), "chunk": chunk, "group": k, **s, "agrees": agree,
                        "logged": logged_fields, "seconds_logged": row.get("seconds"),
                        "layers_together": row.get("layers_together"), "count_seconds": seconds,
                        "sides": counted.sides}
                if with_lists:
                    line.update(tokens=counted.tokens, staged=counted.staged, rows=counted.rows,
                                side_squares=counted.side_squares, longest=counted.longest)
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(line) + "\n")
                found["steps"] += 1
                found["seconds"] += seconds
                if not agree:
                    found["row_mismatches"].append(int(row["step"]))
                    say(f"step {row['step']}: rebuilt {[s[f] for f in HELD]}, logged {list(logged_fields.values())}")
                say(f"step {row['step']} (chunk {chunk}, group {k}): {s['decisions']} decisions, "
                    f"{s['time_steps']} time steps, {s['tokens_sum']:,} tokens, the most {s['tokens_max']:,}; "
                    f"{'agrees' if agree else 'DISAGREES'}; {seconds:.1f} s")
        finally:
            if the_pass is not None:
                the_pass.loader.close()
    return found


def one_thread() -> None:
    """This process on one thread, and the replay's processes it starts
    (they inherit the variables), unless the caller set the variables."""
    for name in THREAD_VARIABLES:
        os.environ.setdefault(name, "1")
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))


def idle_priority() -> None:
    """This process at Idle priority (CLAUDE.md, "CPU diagnostics beside a
    run"). On Windows a process started by an idle one gets its class
    (CreateProcess), so the replay's processes run at Idle too."""
    import psutil
    me = psutil.Process()
    me.nice(psutil.IDLE_PRIORITY_CLASS if sys.platform == "win32" else 19)


def main(argv: Optional[List[str]] = None) -> int:
    one_thread()
    ap = argparse.ArgumentParser(description="The packed trunk's tokens of each time step of the teaching's steps.")
    ap.add_argument("--teaching", type=Path, required=True, help="the teaching's folder (config.json, log.jsonl)")
    ap.add_argument("--out", type=Path, required=True, help="a .jsonl, a line a step; goes on after its steps")
    ap.add_argument("--steps", help="the logged steps to count, as '1-10,20' (default: all)")
    ap.add_argument("--chunks", help="only the steps of these chunks, as '50-63'")
    ap.add_argument("--run", type=Path, help="the simple-loop run (default: teach.log's newest start)")
    ap.add_argument("--rounds", type=int, nargs=2, metavar=("FIRST", "LAST"), help="default: teach.log's")
    ap.add_argument("--start", type=Path, help="the checkpoint whose vocabularies encode (default: teach.log's)")
    ap.add_argument("--width", choices=("tiny", "checkpoint"), default="tiny",
                    help="the stand-in network's width (nothing counted reads it)")
    ap.add_argument("--workers", type=int, default=3, help="replay processes")
    ap.add_argument("--no-verify", action="store_true", help="skip the records' fingerprints (the teaching checks them)")
    ap.add_argument("--no-lists", action="store_true", help="write each step's sums only, not its time steps")
    ap.add_argument("--watch", type=Path, help="pause while a STOP file stands here or no LEG_OPEN")
    args = ap.parse_args(argv)
    command = teaching_command(args.teaching) if not (args.run and args.rounds and args.start) else {}
    run, rounds, start = (args.run or command["run"], tuple(args.rounds or command["rounds"]),
                          args.start or command["start"])
    config = json.loads((args.teaching / "config.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    sample = teaching_sample(config, run, *rounds)
    network = stand_in_network(start, own_width=args.width == "checkpoint")
    print(f"{len(sample.records)} games, {len(sample.order)} taught; the stand-in built in "
          f"{time.perf_counter() - t0:.1f} s", flush=True)
    steps, chunks = ranges(args.steps), ranges(args.chunks)
    logged = [r for r in read_jsonl(args.teaching / "log.jsonl")
              if (steps is None or int(r["step"]) in steps) and (chunks is None or int(r["chunk"]) in chunks)]
    found = count_steps(sample, network, logged, args.out, args.workers, verify=not args.no_verify,
                        chunks_seen=chunk_lines(args.teaching), watch=args.watch, with_lists=not args.no_lists,
                        say=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))
    print(json.dumps({**found, "seconds_a_step": found["seconds"] / max(1, found["steps"]),
                      "row_mismatches": len(found["row_mismatches"]),
                      "chunk_mismatches": len(found["chunk_mismatches"])}), flush=True)
    return 0 if not found["row_mismatches"] and not found["chunk_mismatches"] else 1


if __name__ == "__main__":
    idle_priority()
    raise SystemExit(main())
