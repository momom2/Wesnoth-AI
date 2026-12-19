"""Exponential moving averages of the teaching's weights, as a reading only
(tools/pg_teach.py, "The EMA reading"; BACKLOG.md, R11).

The question: whether the step-to-step noise that the constant learning
rate leaves in the weights costs the teaching. On the same held-out games
the probe's KL from the players moved by up to 0.055 nats between steps 4
to 14 apart, as much as 1,000 to 2,000 steps of its progress (the
teaching's probe.jsonl to step 4,500, read on 2026-12-19). An average of
the weights keeps little of a noise that turns over within a few steps,
for a lag of its mean age along the path's drift.

**What is kept.** One average a decay (`EMA_DECAYS`), each a float32 copy
of the weights of record in main memory (640 MB a decay at the larger
network's 160M parameters), moved after every Adam step toward the weights
of record the step left (wesnoth_ai/weight_ema.py at `WARMUP`). It reads
the host's weights of record, so nothing comes off the card for it, and it
writes nothing the step reads.

**Its probe.** Every --ema-probe-every steps (`EMA_PROBE_EVERY` by
default, a multiple of the probe's cadence, so these are probe steps too),
after the probe of the weights of record and its barrier, each average is
written into the network's parameters, read on the same held-out games
through the same pass, and the weights of record are written back
(`TeachingEMA.probe`).
The parameters are checked bit for bit against the weights of record before
the first write and after the last: a difference stops the teaching (exit
5, a STOP file), its state saved from the host. Each average's reading is a
line of probe_ema.jsonl.

**Its files.** ema.pt, saved after each state.pt, and loaded only where its
step and its fingerprint of the weights are the state's: an average that
cannot go on starts again from the weights of record, and its lines say why
(`start`). pi_ema_<decay>.pt, written beside pi.pt each time pi.pt is, in
pi.pt's form, with a copy kept in ema/step_NNNNNN/. The teaching's own files
are as without it: config.json, state.pt, log.jsonl's keys, probe.jsonl and
pi.pt, and every step to the bit (tests/test_pg_ema.py).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from wesnoth_ai.host_copy import copy_into
from wesnoth_ai.weight_ema import WeightEMA, scheduled_decay

log = logging.getLogger("pg_ema")

# Two decays, a 5x range of time constants (mean ages 99 and 499 steps). At the
# KL's fall of 0.8e-4 to 1.2e-4 nats a step (read over steps 2,401-4,500), the
# lag costs about 0.01 nats at 0.99 and 0.04 to 0.06 at 0.998, while of a noise
# that turns over in about 5 steps they keep 22% and 10% of its standard
# deviation. So 0.998 reads below 0.99 only if a slower noise matters.
EMA_DECAYS = (0.99, 0.998)
# Steps between the averages' probes, a multiple of the run's probe cadence
# (100). A probe of the held-out games takes about 130 s, so two every 200
# steps cost about 1.3% of the steps' time.
EMA_PROBE_EVERY = 200
# The schedule's warm-up (wesnoth_ai/weight_ema.py): the plain mean of every
# weight since the average began, until the decay binds (after 98 updates at
# 0.99, 498 at 0.998). TensorFlow's 10 reaches 0.998 only after 4,490.
WARMUP = 2.0
EMA_FILE = "ema.pt"
ROWS = "probe_ema.jsonl"


def atomic_save(obj, path: Path) -> None:
    """`obj` saved at `path` whole: written beside it, then renamed over it
    (every file of the teaching's that torch writes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def settings_refused(decays: Sequence[float], probe_every: int, ema_probe_every: int) -> Optional[str]:
    """Why the averages' settings cannot run beside a probe every
    `probe_every` steps; None when they can."""
    bad = [d for d in decays if not 0.0 < d < 1.0]
    if bad:
        return f"--ema-decays: a decay is in (0, 1), got {bad[0]}"
    if len(set(decays)) != len(decays):
        return "--ema-decays names a decay twice"
    if ema_probe_every < 0:
        return f"--ema-probe-every is not negative, got {ema_probe_every}"
    if decays and ema_probe_every and probe_every > 0 and ema_probe_every % probe_every:
        return (f"--ema-probe-every {ema_probe_every} is not a multiple of --probe-every {probe_every}: the "
                f"averages' probe reads beside the probe of the same step")
    return None


def schedule_facts(decay: float, updates: int) -> Tuple[float, float]:
    """(mean_age, effective_iterates) of an average after `updates` updates
    at `WARMUP`: the mean age in steps of the weights it holds,
    a_{t+1} = d_t (a_t + 1), and the number of weights a plain mean holds for
    the same sum of squared shares S, 1/S with S_{t+1} = d_t^2 S_t +
    (1 - d_t)^2. Functions of the count alone, so nothing is saved for
    them."""
    age, square = 0.0, 1.0
    for t in range(updates):
        d = scheduled_decay(decay, WARMUP, t)
        age, square = d * (age + 1.0), d * d * square + (1.0 - d) ** 2
    return age, 1.0 / square


def fingerprint(names: Sequence[str], master: Sequence[torch.Tensor]) -> str:
    """The sha256 of the weights' names, shapes, types and bytes."""
    h = hashlib.sha256()
    for name, m in zip(names, master):
        t = m.detach()
        h.update(f"{name}\t{tuple(t.shape)}\t{t.dtype}\n".encode("utf-8"))
        h.update(t.reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def _differ(named: Sequence[Tuple[str, torch.Tensor]], master: Sequence[torch.Tensor]) -> Optional[str]:
    """The name of the first parameter that is not its weight of record to
    the bit, compared as stored (so NaN and -0.0 too), one parameter at a
    time off the device; None when every one is."""
    for (name, p), m in zip(named, master):
        held, m = p.detach().cpu(), m.detach()
        if (held.dtype != m.dtype or held.shape != m.shape
                or not torch.equal(held.view(torch.int32), m.view(torch.int32))):
            return name
    return None


def _write(named: Sequence[Tuple[str, torch.Tensor]], tensors: Sequence[torch.Tensor], model) -> None:
    """`tensors` into the parameters in place, by the copy the teaching
    makes of its weights each step (wesnoth_ai/host_copy.py), and the
    network's frozen weight copies told (WesnothModel.weights_changed)."""
    with torch.no_grad():
        for (_, p), t in zip(named, tensors):
            copy_into(p, t)
    model.weights_changed()


class TeachingEMA:
    """The averages of the module docstring over the weights of record
    `master` (float32 on the host, in `names`' order) of a teaching in `out`
    at step `step`, gone on from `out`/ema.pt where it can be. Each average
    is probed every `probe_every` steps (0: never). `rows`: probe_ema.jsonl's
    lines up to the state's step."""

    def __init__(self, out: Path, names: Sequence[str], master: Sequence[torch.Tensor], step: int,
                 decays: Sequence[float], probe_every: int, rows: Sequence[Dict]):
        self.out, self.names, self.master = Path(out), list(names), list(master)
        self.probe_every = int(probe_every)
        self.probed = {(int(r["step"]), float(r["decay"])) for r in rows}
        named = list(zip(self.names, self.master))
        held, why = self._held(step)
        self.averages: Dict[float, WeightEMA] = {}
        self.starts: Dict[float, Tuple[int, str]] = {}          # decay -> (the step it began at, why there)
        for decay in map(float, decays):
            ema = self.averages[decay] = WeightEMA(named, decay, warmup=WARMUP)
            entry = held.get(decay)
            unfit = why or ("a new decay" if entry is None else self._unfit(entry))
            if unfit:
                self.starts[decay] = (step, unfit)
                log.warning("the EMA at decay %s starts from the weights of record at step %d: %s", decay, step, unfit)
                continue
            ema.average, ema.updates = list(entry["average"]), int(entry["updates"])
            self.starts[decay] = (int(entry["start_step"]), str(entry["start"]))
            log.info("the EMA at decay %s goes on from %s: %d updates since step %d", decay, EMA_FILE, ema.updates,
                     self.starts[decay][0])
        dropped = sorted(set(held) - set(self.averages))
        if dropped:
            log.info("%s's averages at decays %s are no longer kept", EMA_FILE, ", ".join(map(str, dropped)))

    # ---- ema.pt -----------------------------------------------------------
    def _held(self, step: int) -> Tuple[Dict[float, Dict], str]:
        """({decay: its saved entry} of an ema.pt the averages can go on
        from at `step`, ""), or ({}, why none can)."""
        path = self.out / EMA_FILE
        if not path.is_file():
            return {}, f"no {EMA_FILE}"
        try:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            at, names, warmup = int(saved["step"]), list(saved["names"]), float(saved["warmup"])
            sha, held = str(saved["fingerprint"]), {float(a["decay"]): a for a in saved["averages"]}
        except Exception as e:           # noqa: BLE001 - a file not whole or not this tool's: the averages start again
            return {}, f"{EMA_FILE} does not read ({type(e).__name__}: {e})"
        if at != step:
            return {}, f"{EMA_FILE} at step {at}, the state at {step}"
        if names != self.names:
            return {}, f"{EMA_FILE} holds other parameters"
        if warmup != WARMUP:
            return {}, f"{EMA_FILE}'s warm-up is {warmup}"
        if sha != fingerprint(self.names, self.master):
            return {}, "fingerprint differs"
        return held, ""

    def _unfit(self, entry: Dict) -> str:
        """Why a saved average does not fit the weights of record; "" when
        it does."""
        average = entry.get("average")
        if (not {"updates", "start_step", "start"} <= set(entry) or not isinstance(average, list)
                or len(average) != len(self.master)
                or any(not isinstance(a, torch.Tensor) or a.dtype != torch.float32 or a.shape != m.shape
                       for a, m in zip(average, self.master))):
            return f"{EMA_FILE}'s average does not fit the weights"
        return ""

    def save(self, step: int) -> None:
        """ema.pt, written whole and renamed: the averages at `step`, with
        the fingerprint of the weights of record they go on from. Written
        after state.pt: a kill between the two leaves an ema.pt of the save
        before, and the averages start again at the next start."""
        atomic_save({"step": int(step), "names": self.names, "fingerprint": fingerprint(self.names, self.master),
                     "warmup": WARMUP,
                     "averages": [{"decay": d, "average": e.average, "updates": e.updates,
                                   "start_step": self.starts[d][0], "start": self.starts[d][1]}
                                  for d, e in self.averages.items()]},
                    self.out / EMA_FILE)

    # ---- the steps, the probe and the checkpoints ------------------------
    def update(self) -> None:
        """After each applied step, the weights of record final."""
        for ema in self.averages.values():
            ema.update()

    def due(self, step: int) -> List[float]:
        """The decays whose probe falls at `step` and is not read yet."""
        if self.probe_every <= 0 or step % self.probe_every:
            return []
        return [d for d in self.averages if (step, d) not in self.probed]

    def probe(self, step: int, named: Sequence[Tuple[str, torch.Tensor]], model,
              read: Callable[[], Dict[str, float]], raw_row: Optional[Dict], device: torch.device) -> Optional[str]:
        """Each average due at `step` written into the parameters `named`
        (the network `model`'s, on `device`) and read by `read` (the held-out
        games' reading, tools/pg_teach.py `TeachPass.read`), the weights of
        record written back after the last, whatever the reads do. A line
        of probe_ema.jsonl a reading, beside `raw_row`, the weights of
        record's reading at the step. The reason to stop when the
        parameters are not the weights of record to the bit before the
        first write (nothing is written then) or after the last; None
        otherwise."""
        due = self.due(step)
        if not due:
            return None
        begun = time.perf_counter()
        name = _differ(named, self.master)
        if name:
            return f"before the EMA's probe at step {step} the card's {name} differs from the weights of record"
        readings = []
        # No draw is made on this path; the fork makes its absence hold by construction.
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            try:
                for decay in due:
                    _write(named, self.averages[decay].average, model)
                    t0 = time.perf_counter()
                    readings.append((decay, read(), time.perf_counter() - t0))
            finally:
                _write(named, self.master, model)
        name = _differ(named, self.master)
        # Each line's share of the writes and the checks, so that the lines of a step add up to them.
        swap = (time.perf_counter() - begun - sum(s for _, _, s in readings)) / len(readings)
        for decay, reading, seconds in readings:
            self._keep(self._row(step, decay, reading, raw_row, seconds, swap))
        if name:
            return f"after the EMA's probe at step {step} the card's {name} was not restored to the weights of record"
        return None

    def _row(self, step: int, decay: float, reading: Dict[str, float], raw_row: Optional[Dict], seconds: float,
             swap: float) -> Dict:
        ema = self.averages[decay]
        start_step, start = self.starts[decay]
        age, iterates = schedule_facts(decay, ema.updates)
        return {"step": step, "decay": decay, "updates": ema.updates, "start_step": start_step, "start": start,
                "mean_age": age, "effective_iterates": iterates,
                "raw_teacher_kl": None if raw_row is None else raw_row["teacher_kl"], **reading,
                "seconds": seconds, "swap_seconds": swap, "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    def _keep(self, row: Dict) -> None:
        with open(self.out / ROWS, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        self.probed.add((row["step"], row["decay"]))
        raw = row["raw_teacher_kl"]
        log.info("EMA probe at step %d, decay %s (%d updates, mean age %.0f steps): KL from the players %.4f%s; "
                 "policy CE %.4f, value CE %.4f; %.0f s, %.2f s writing and checking the weights", row["step"],
                 row["decay"], row["updates"], row["mean_age"], row["teacher_kl"],
                 "" if raw is None else f" against the weights of record's {raw:.4f} ({row['teacher_kl'] - raw:+.4f})",
                 row["policy_ce"], row["value_ce"], row["seconds"], row["swap_seconds"])

    def export(self, checkpoint: Callable[..., Dict], step: int) -> None:
        """pi_ema_<decay>.pt beside pi.pt, each average as the checkpoint
        `checkpoint(weights=...)` makes of it (pi.pt's form), its `teaching`
        naming the average; and a copy of each in ema/step_NNNNNN/, which a
        later export leaves."""
        kept = self.out / "ema" / f"step_{step:06d}"
        for decay, ema in self.averages.items():
            ck = checkpoint(weights=ema.average)
            age, iterates = schedule_facts(decay, ema.updates)
            ck["teaching"]["ema"] = {"decay": decay, "warmup": WARMUP, "updates": ema.updates,
                                     "start_step": self.starts[decay][0], "mean_age": age,
                                     "effective_iterates": iterates}
            path = self.out / f"pi_ema_{decay}.pt"
            atomic_save(ck, path)
            kept.mkdir(parents=True, exist_ok=True)
            tmp = kept / (path.name + ".tmp")
            shutil.copyfile(path, tmp)
            os.replace(tmp, kept / path.name)
