"""Inference seam for the actor/learner split (plan §3.1b, stage B1).

The MCTS search touches the neural nets through a tiny, fixed surface:
`encoder.encode(gs) -> EncodedState`, `model(encoded) -> ModelOutput`,
and `model.forward_batch([encoded,...]) -> [ModelOutput,...]`. This
module provides drop-in duck-types for that surface so the forward
pass can be RELOCATED to another process without touching `mcts.py`:

  actor process                          server process (owns GPU)
  -------------                          -------------------------
  RemoteEncoder.encode(gs):              InferenceServer.infer(raw):
    raw = encode_raw(gs, vocab)            enc = encode_from_raw(raw)   # trained
    enc = build_light_encoded(raw)         out = model(enc)
    enc._raw = raw   ----- raw ----->       return out.cpu()
    return enc                       <----- ModelOutput (CPU) -----

Why the cut is at `RawEncoded` (not `EncodedState`):
  * `encode` is two phases. Phase 1 (`encode_raw`, a free function) is
    pure-Python/numpy, weight-free, and picklable -- it was explicitly
    built for cross-process transport. Phase 2 (`encode_from_raw`) runs
    the TRAINED embeddings/projections, so it must live with the
    parameters (the server).
  * The action sampler downstream of the leaf forward
    (`enumerate_legal_actions_with_priors`) only reads RawEncoded's
    Python fields (positions / ids / types), the small `*_is_ours`
    flag arrays, and the stream COUNTS (U/R/H) -- never the dense
    `d_model` token tensors (those are model-only). So the actor can
    build a "light" EncodedState that carries exactly those fields plus
    width-1 placeholder token tensors (whose only use is `.size(1)`).
  * Vocab discipline: the actor's `encode_raw` uses a FROZEN, shared
    vocab; unseen names fall to the overflow bucket rather than
    mutating the dict (encoder.py:encode_raw). Pre-seed + freeze the
    vocab before spawning actors so the server's embedding rows line up.

The server returns ModelOutput on CPU: the actor's sampler builds its
legality masks on its local (CPU) device and combines them with the
returned logits, so the logits must be CPU too (and CUDA tensors don't
pickle across a process boundary anyway).

In stage B1 the "transport" is an in-process `InferenceServer` -- this
is verified loss-less by `test_inference_seam` (identical ModelOutput
and identical legal-action priors vs the direct path). Stage B2 swaps
the transport for an IPC client to a real server process; the seam
above is unchanged.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import logging
import os
import threading
import time
from typing import Dict, List, Optional, Protocol, Tuple

import numpy as np
import torch

from wesnoth_ai.classes import GameState
from wesnoth_ai.encoder import EncodedState, RawEncoded, encode_raw
from wesnoth_ai.memory import MemoryBatch
from wesnoth_ai.model import ModelOutput, autocast_dtype
from wesnoth_ai.stage_timing import stage

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def move_model_output(out: ModelOutput, device: torch.device) -> ModelOutput:
    """Return a copy of `out` with every tensor field moved to
    `device` (non-tensor fields, e.g. num_units, passed through).
    Used to bring server outputs back to the actor's CPU device and to
    make them picklable across a process boundary."""
    kw = {}
    for f in dataclasses.fields(out):
        v = getattr(out, f.name)
        kw[f.name] = v.to(device) if torch.is_tensor(v) else v
    return type(out)(**kw)


def batched_outputs_to_cpu(outs: List[ModelOutput]) -> List[ModelOutput]:
    """Move a whole batch of (device-resident) ModelOutputs to CPU
    with ONE device->host transfer per tensor FIELD: per field,
    flatten every sample's tensor to 1D, cat on-device (one kernel),
    one .cpu(), then split+reshape host-side (shapes/dtypes are
    per-sample and preserved; a field is same-dtype across samples).
    Semantically identical to per-sample move_model_output -- pinned
    by test_batched_outputs_to_cpu_matches_per_sample -- but 9
    transfers per batch instead of 9xB serialized syncs."""
    if not outs:
        return []
    cpu = torch.device("cpu")
    fields = dataclasses.fields(outs[0])
    tensor_names = [f.name for f in fields
                    if torch.is_tensor(getattr(outs[0], f.name))]
    per_field: Dict[str, List[torch.Tensor]] = {}
    for name in tensor_names:
        ts = [getattr(o, name) for o in outs]
        shapes = [t.shape for t in ts]
        flat = torch.cat([t.reshape(-1) for t in ts]).to(cpu)
        parts = flat.split([t.numel() for t in ts])
        per_field[name] = [p.reshape(s) for p, s in zip(parts, shapes)]
    rebuilt = []
    for i, o in enumerate(outs):
        kw = {}
        for f in fields:
            v = getattr(o, f.name)
            kw[f.name] = (per_field[f.name][i]
                          if f.name in per_field else v)
        rebuilt.append(type(o)(**kw))
    return rebuilt


def output_to_wire(out: ModelOutput):
    """ModelOutput -> plain-numpy payload for mp-queue transport.

    Plain numpy arrays pickle INLINE into the queue byte stream;
    torch tensors instead route through torch.multiprocessing's
    tensor-sharing machinery -- one staged shm file (+fd) per tensor
    per message under the 'file_system' strategy. At ~9 tensors per
    ModelOutput that constant cost is what capped the old per-leaf
    protocol at ~200 req/s with the GPU idle (and fed the
    2026-07-03 fd-leak incident under 'file_descriptor').

    A priors reply (legal_compact set) carries only what the actor
    reads -- the value head, the moves-left head, the actor kinds
    and the compact actions -- as one tuple; its placeholder logits
    are rebuilt by `output_from_wire` (the serve thread used to
    convert a dozen fields per leaf, 2.1 ms of its host time per
    16-leaf batch, docs/box_specs.md "The post-review box run")."""
    compact = getattr(out, "legal_compact", None)
    if compact is not None:
        return ("c", int(out.num_units), int(out.num_recruits),
                _host_np(out.value), _host_np(out.value_logits), _host_np(out.cliffness),
                _host_np(out.moves_left),
                _host_np(out.actor_kind).astype("int8"), compact, _host_np(out.memory))
    w = {}
    for f in dataclasses.fields(out):
        v = getattr(out, f.name)
        if torch.is_tensor(v):
            w[f.name] = ("t", v.detach().cpu().numpy())
        else:
            w[f.name] = ("p", v)
    return w


def _dump_failed_batch(raws, packs) -> None:
    """With WESNOTH_GRAPHED_DUMP=<dir> set, the (RawEncoded, PackedMasks)
    pairs of a batch the graphed path failed on go to a pickle there,
    for tools/bench_serve_graph.py --replay-dump."""
    import pickle
    d = os.environ.get("WESNOTH_GRAPHED_DUMP")
    if not d:
        return
    try:
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"graphed_fail_{os.getpid()}_{threading.get_ident()}_{time.time():.0f}.pkl")
        with open(path, "wb") as f:
            pickle.dump([(dataclasses.replace(r) if dataclasses.is_dataclass(r) else r, m)
                         for r, m in zip(raws, packs)], f)
        log.error("graphed serve: the failing batch is in %s", path)
    except Exception:                                # noqa: BLE001 -- best effort
        log.exception("graphed serve: could not dump the failing batch")


def _host_np(t: Optional[torch.Tensor]):
    return None if t is None else t.detach().cpu().numpy()


_PLACEHOLDER_LOGITS: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}


def placeholder_logits(A: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The zero logits a priors reply carries for its A actor slots
    (`[1, A]` and `[1, A, 0]`), built once per A: nothing reads their
    values (the compact actions replace the logit heads), so every
    reply of that width shares them."""
    pair = _PLACEHOLDER_LOGITS.get(A)
    if pair is None:
        pair = _PLACEHOLDER_LOGITS[A] = (torch.zeros(1, A), torch.zeros(1, A, 0))
    return pair


def output_from_wire(w) -> ModelOutput:
    """Inverse of output_to_wire (actor side). torch.from_numpy is
    zero-copy; MCTS only reads these tensors."""
    if isinstance(w, tuple) and w and w[0] == "c":
        _, U, R, value, value_logits, cliffness, ml, kinds, compact, memory = w
        flat, empty = placeholder_logits(U + R + 1)
        return ModelOutput(
            actor_logits=flat, actor_kind=torch.from_numpy(kinds.astype("int64")),
            type_logits=empty, target_logits=empty, weapon_logits=empty,
            value=None if value is None else torch.from_numpy(value),
            value_logits=None if value_logits is None else torch.from_numpy(value_logits),
            cliffness=None if cliffness is None else torch.from_numpy(cliffness),
            num_units=U, num_recruits=R,
            moves_left=None if ml is None else torch.from_numpy(ml),
            legal_compact=compact, memory=None if memory is None else torch.from_numpy(memory))
    kw = {}
    for name, (tag, v) in w.items():
        kw[name] = torch.from_numpy(v) if tag == "t" else v
    return ModelOutput(**kw)


class LightEncoded(EncodedState):
    """`build_light_encoded`'s EncodedState: the positions, ids, types and
    flags set at once, the placeholder token tensors, the ownership
    tensors and the position index built on first read. A worker's
    decision under server-side priors reads the token widths, the
    positions and the types (`server_priors.pack_masks`,
    `compact_action`); the rest only the list path's sampler, which
    builds them when it reads them. Read-only, as every encoded state."""

    def __getattr__(self, name: str):
        # Called only for an attribute not set yet: one of the lazy fields.
        build = _LIGHT_FIELDS.get(name)
        state = self.__dict__
        if build is None or "_light_raw" not in state:
            raise AttributeError(name)
        value = build(state["_light_raw"], state["_light_device"])
        state[name] = value
        return value


def _placeholder(n: int, device) -> torch.Tensor:
    return torch.zeros((1, n, 1), device=device)


# The lazy fields of a LightEncoded, each from (raw, device).
_LIGHT_FIELDS = {
    "hex_tokens": lambda raw, dev: _placeholder(len(raw.hex_positions), dev),
    "unit_tokens": lambda raw, dev: _placeholder(len(raw.unit_positions), dev),
    "recruit_tokens": lambda raw, dev: _placeholder(len(raw.recruit_types), dev),
    "global_token": lambda raw, dev: _placeholder(1, dev),
    "end_turn_token": lambda raw, dev: _placeholder(1, dev),
    "pos_to_hex": lambda raw, dev: {(p.x, p.y): j for j, p in enumerate(raw.hex_positions)},
    "unit_is_ours": lambda raw, dev: torch.from_numpy(raw.unit_is_ours).to(dev).unsqueeze(0),
    "recruit_is_ours": lambda raw, dev: torch.from_numpy(raw.recruit_is_ours).to(dev).unsqueeze(0),
}


def build_light_encoded(
    raw: RawEncoded, device: torch.device,
) -> EncodedState:
    """Build the EncodedState the ACTION SAMPLER needs from a
    RawEncoded, WITHOUT the trained dense embeddings (those live on the
    server). The `*_tokens` are width-1 placeholders -- the sampler
    only ever reads their `.size(1)` (the stream length) and `.device`,
    never their values. Everything the sampler actually consumes (the
    Python position/id/type lists, the `*_is_ours` flags, the
    visible-unit set, the pos->hex map, the hex-basis flag the
    sampler's relevant-set tripwires read) is reconstructed exactly
    from `raw`, the tensors and the map on first read (`LightEncoded`)."""
    enc = object.__new__(LightEncoded)
    enc.__dict__.update(
        _light_raw=raw, _light_device=device,
        hex_positions=raw.hex_positions, unit_positions=raw.unit_positions,
        unit_ids=raw.unit_ids, recruit_types=raw.recruit_types,
        recruit_is_ours_np=raw.recruit_is_ours, hex_subset=bool(raw.hex_subset),
        material=None, observation=getattr(raw, "observation", None), sighting_tokens=None)
    return enc


# ---------------------------------------------------------------------
# Transport protocol + in-process server
# ---------------------------------------------------------------------

class InferenceTransport(Protocol):
    """What RemoteModel needs from whatever sits behind the seam."""
    def infer(self, raw: RawEncoded) -> ModelOutput: ...
    def infer_batch(self, raws: List[RawEncoded]) -> List[ModelOutput]: ...


class ServeGate:
    """Readers and one writer over the served weights. A serve thread
    holds the gate SHARED for one batch; a weight publication holds it
    EXCLUSIVE for its load, so no batch is ever forwarded through half
    a state_dict. Readers overlap with each other; a pending writer
    blocks new readers until it has run, so a publication cannot be
    starved by two serve threads handing the gate back and forth. The
    continuous pool (tools/actor_stream.py) publishes while serving;
    the barrier pool publishes between iterations, when the gate has
    no readers and costs nothing."""

    def __init__(self):
        self._cv = threading.Condition()
        self._readers = 0
        self._writer_waiting = 0
        self._writer = False

    @contextlib.contextmanager
    def shared(self):
        with self._cv:
            while self._writer or self._writer_waiting:
                self._cv.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cv:
                self._readers -= 1
                if self._readers == 0:
                    self._cv.notify_all()

    @contextlib.contextmanager
    def exclusive(self):
        with self._cv:
            self._writer_waiting += 1
            try:
                while self._writer or self._readers:
                    self._cv.wait()
                self._writer = True
            finally:
                self._writer_waiting -= 1
        try:
            yield
        finally:
            with self._cv:
                self._writer = False
                self._cv.notify_all()


class InferenceServer:
    """Owns the trained encoder + model and turns RawEncoded into
    ModelOutput. Runs `encode_from_raw` (phase 2, trained embeddings)
    then the model forward, returning the output on `output_device`
    (CPU by default -- see module docstring).

    This is the SAME object the B2 server process runs; in B1 it's
    called in-process by RemoteModel for the parity test."""

    def __init__(
        self, model, encoder, *,
        device: Optional[torch.device] = None,
        output_device: Optional[torch.device] = None,
        autocast_bf16: Optional[bool] = None,
        packed_embed: bool = False,
        graphed=None,
    ):
        self._model = model
        self._encoder = encoder
        # The static-shape path (wesnoth_ai/graphed_serve.GraphedServe):
        # a priors batch that fits one of its buckets is served from a
        # CUDA graph; the rest take the eager path below. An instance
        # serves every thread through its lock; a zero-argument factory
        # gives each serve thread its own instance (own buffers and
        # graphs), so one thread's wait for the device never holds the
        # other's staging.
        self._graphed_factory = graphed if callable(graphed) else None
        self._graphed = None if callable(graphed) else graphed
        self._graphed_by_thread: Dict[int, object] = {}
        self._graphed_lock = threading.Lock()
        # Packed embed (design note section 14): the batch's token
        # embeddings come from one pinned buffer and are ordered on the
        # device (encoder.encode_from_raw_embedded + model.forward_embedded)
        # instead of being built as padded streams and packed after.
        self._packed_embed = bool(packed_embed)
        self._device = device or next(model.parameters()).device
        self._out_dev = output_device or torch.device("cpu")
        # None: follow the model's `infer_autocast_bf16`. The actor
        # pool sets it explicitly so the generation path runs bf16
        # while the learner's own in-process probes keep the model's
        # setting (fp32 unless the policy was loaded with infer_bf16).
        self._autocast_bf16 = autocast_bf16
        # Every batch forwards under the gate's shared side; a weight
        # publication into this model takes its exclusive side (the
        # actor pool hands the gate to the policy that publishes).
        self.gate = ServeGate()

    def _graphed_serve(self):
        """This thread's GraphedServe, or None."""
        if self._graphed_factory is None:
            return self._graphed
        tid = threading.get_ident()
        g = self._graphed_by_thread.get(tid)
        if g is None:
            with self._graphed_lock:
                g = self._graphed_by_thread.get(tid)
                if g is None:
                    g = self._graphed_by_thread[tid] = self._graphed_factory()
        return g

    def graphed_summary(self) -> Optional[Dict]:
        """The graphed instances' counters (per thread when there are
        several), None when the path is off."""
        insts = ([self._graphed] if self._graphed is not None
                 else list(self._graphed_by_thread.values()))
        if not insts:
            return None
        if len(insts) == 1:
            return insts[0].summary()
        return {f"thread{i}": g.summary() for i, g in enumerate(insts)}

    def _use_bf16(self) -> bool:
        if self._device.type != "cuda":
            return False
        if self._autocast_bf16 is None:
            return bool(getattr(self._model, "infer_autocast_bf16", False))
        return bool(self._autocast_bf16)

    def infer(self, raw: RawEncoded) -> ModelOutput:
        with torch.no_grad():
            enc = self._encoder.encode_from_raw(raw, device=self._device)
            out = self._model(enc)
        return move_model_output(out, self._out_dev)

    def infer_batch(self, raws, stats: Optional[Dict[str, float]] = None) -> List[ModelOutput]:
        """`raws`: RawEncoded items, or (RawEncoded, PackedMasks) pairs
        for server-side priors (wesnoth_ai/server_priors.py). Mixed
        lists are refused: one batch, one protocol. `stats`, when
        given on a CUDA device, accumulates the priors protocol's
        device-stream milliseconds (encode, forward, priors) under
        "gpu_ms" and the host seconds of its stages under t_encode,
        t_forward (launches), t_priors (launches), t_finish (the one
        wait for the device) and t_reply (building the outputs)."""
        if not raws:
            return []
        with self.gate.shared():
            return self._infer_batch(raws, stats)

    def _infer_batch(self, raws, stats: Optional[Dict[str, float]] = None) -> List[ModelOutput]:
        paired = [isinstance(r, tuple) for r in raws]
        if any(paired):
            if not all(paired):
                raise ValueError("infer_batch: mixed raw and (raw, masks) items")
            memories = [r[2] if len(r) > 2 else None for r in raws]
            return self._infer_with_priors([r[0] for r in raws], [r[1] for r in raws], stats,
                                           memories=memories)
        with torch.no_grad():
            encs = self._encoder.encode_from_raw_batch(
                raws, device=self._device)
            outs = self._model.forward_batch(
                encs, autocast_bf16=self._use_bf16())
            if (self._out_dev.type == "cpu"
                    and outs and torch.is_tensor(outs[0].actor_logits)
                    and outs[0].actor_logits.device.type != "cpu"):
                # Coalesced device->host: one flatten-cat + one .cpu()
                # per FIELD per batch (9 transfers) instead of one
                # sync per field per sample (9xB -- ~414 serialized
                # cudaMemcpy per 46-leaf batch = the 11.9ms/leaf
                # serve ceiling measured on the 4090, 2026-07-22).
                return batched_outputs_to_cpu(outs)
        return [move_model_output(o, self._out_dev) for o in outs]

    def _checked_memories(self, memories) -> Optional[list]:
        """The batch's `MemoryState`s for a model with a memory, None for a
        model without one. A leaf without a memory for a model with one,
        or the reverse, is refused."""
        slots = int(getattr(self._model, "memory_slots", 0) or 0)
        given = [m is not None for m in (memories or [])]
        if not slots:
            if any(given):
                raise ValueError("memory sent to a model without a memory")
            return None
        if not memories or not all(given):
            raise ValueError(f"a model with a memory ({slots} slots) needs every leaf's memory")
        return list(memories)

    def _memory_batch(self, memories) -> Optional[MemoryBatch]:
        """The eager forward's memory states, padded [B, K_max, d] on the
        device: each leaf's state, or its learned initial memory at a
        game-side's first decision, zeros past its slot count (as
        `SlotMemory.batch` pads them). The states cross to the device in
        one transfer from one pinned buffer, not one blocking copy each."""
        if memories is None:
            return None
        d, slots = int(self._model.d_model), int(self._model.memory_slots)
        states = []
        for m in memories:
            s = m.state
            if s is not None:
                s = np.asarray(s.detach().cpu() if torch.is_tensor(s) else s, dtype=np.float32)
                if s.ndim != 2 or s.shape[1] != d or s.shape[0] > slots:
                    raise ValueError(f"a memory state is [k <= {slots}, {d}], got {tuple(s.shape)}")
            states.append(s)
        # A state's slot count is its rows; the initial memory's, the player's k.
        counts = [int(m.k) if s is None else int(s.shape[0]) for m, s in zip(memories, states)]
        cuda = self._device.type == "cuda"
        host = torch.zeros((len(states), max(counts, default=0), d), dtype=torch.float32,
                           pin_memory=cuda)
        hv = host.numpy()
        for b, s in enumerate(states):
            if s is not None:
                hv[b, :counts[b]] = s
        padded = host.to(self._device, non_blocking=True) if cuda else host
        for b, s in enumerate(states):
            if s is None and counts[b]:
                padded[b, :counts[b]] = self._model.initial_memory(counts[b]).to(self._device)
        return MemoryBatch(padded=padded, counts=counts)

    def _infer_with_priors(self, raws, packs, stats=None, memories=None) -> List[ModelOutput]:
        """`_serve_priors` as one ModelOutput per leaf: the compact legal
        actions, value and cliffness, placeholder logits (the actor never
        reads them) and, with a memory, the leaf's new state."""
        batch = self._serve_priors(raws, packs, stats, memories)
        return [batch.output(b) for b in range(len(raws))]

    def serve_priors(self, items, stats: Optional[Dict[str, float]] = None,
                     memory_batch: Optional[MemoryBatch] = None) -> "ServedBatch":
        """The priors protocol's batch on (RawEncoded, PackedMasks) pairs,
        or triples with a MemoryState, as host arrays (`ServedBatch`):
        what `infer_batch` returns per leaf, without a ModelOutput per
        leaf (the eval server writes its replies from these arrays).
        `memory_batch`: the batch's memory states already on the device
        (the states the server keeps, tools/serve_stage.py `ServerMemory`);
        the items' memories are then the server's handles, and the new
        states stay on the device (`ServedBatch.device_memory`)."""
        if not items:
            raise ValueError("serve_priors: empty batch")
        if not all(isinstance(it, tuple) for it in items):
            raise ValueError("serve_priors takes (raw, masks[, memory]) items")
        memories = [it[2] if len(it) > 2 else None for it in items]
        with self.gate.shared():
            return self._serve_priors([it[0] for it in items], [it[1] for it in items], stats,
                                      memories, memory_batch=memory_batch)

    def _serve_priors(self, raws, packs, stats=None, memories=None,
                      memory_batch: Optional[MemoryBatch] = None) -> "ServedBatch":
        """Batched forward + masked softmaxes on the device; the compact
        legal actions, the head outputs and the new memory states come
        back as host arrays (the head outputs in the priors' one
        device->host transfer). Eagerly, the parity observation and the
        memory run the embedded path (the padded one has no sighting
        stream).

        On CUDA with `stats`, a pair of stream events brackets encode
        + forward + priors: the elapsed milliseconds are the stream's
        wall time between the two records, i.e. device work plus any
        gap where the stream waited for the host to launch (and, with
        several serve threads on one stream, the others' interleaved
        work). The host seconds per stage are recorded on CUDA only:
        off the device, launching and waiting are not separable."""
        from wesnoth_ai.server_priors import start_priors
        model = self._model
        bf16 = self._use_bf16()
        timing = stats is not None and self._device.type == "cuda"
        if timing:
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_start.record()
        t0 = time.perf_counter()
        graphed = None
        memories = self._checked_memories(memories)
        extended = bool(getattr(model, "extended_streams", False))
        gserve = self._graphed_serve()
        if gserve is not None and (memory_batch is not None) != bool(getattr(gserve, "device_memory", False)):
            # The states the server keeps are on the device; a graphed path
            # built for host states serves the other batches only.
            gserve = None
        new_memory = memory_counts = None
        device_memory = None
        if gserve is not None:
            try:
                graphed = gserve.infer(raws, packs, memories, device_states=memory_batch)
            except Exception:                        # noqa: BLE001 -- the eager path serves from here on
                log.exception("graphed serve failed on a batch of %d; serving eager from now on",
                              len(raws))
                _dump_failed_batch(raws, packs)
                self._graphed = self._graphed_factory = None
                self._graphed_by_thread.clear()
        if graphed is not None:
            compact, actor_kind, sizes = graphed.compact, graphed.actor_kind, graphed.sizes
            extras = dict(graphed.extras)
            if graphed.memory is not None and memory_batch is not None:
                device_memory = graphed.memory
            elif graphed.memory is not None:
                new_memory = graphed.memory
                memory_counts = [int(m.k) for m in memories]
            t1 = t2 = t3 = t4 = time.perf_counter()
            if timing:
                # The graphed path waited for the device inside `infer`;
                # an event recorded after that must still complete before
                # elapsed_time reads it (else "device not ready").
                ev_end.record()
                ev_end.synchronize()
        else:
            with torch.no_grad():
                states = memory_batch if memory_batch is not None else self._memory_batch(memories)
                if self._packed_embed or extended:
                    streams = self._encoder.encode_from_raw_embedded(raws, device=self._device)

                    def forward():
                        return model.forward_embedded(streams, memory=states)
                else:
                    streams = self._encoder.encode_from_raw_padded(raws, device=self._device)

                    def forward():
                        return model.forward_streams(*streams)
                t1 = time.perf_counter()
                if bf16:
                    with torch.autocast("cuda", dtype=autocast_dtype(model)):
                        padded = forward().float32()
                else:
                    padded = forward()
                t2 = time.perf_counter()
                # The head outputs the forward computed (a priors-only model
                # computes none of them, `infer_priors_only`).
                names = [n for n in ("value", "value_logits", "cliffness", "moves_left")
                         if getattr(padded, n) is not None]
                ride = [getattr(padded, n) for n in names]
                # The new memory states ride in the priors' one transfer,
                # unless the server keeps them.
                if padded.memory_padded is not None and memory_batch is None:
                    ride.append(padded.memory_padded.float())
                pending = start_priors(padded, packs, ride)
                if memory_batch is not None:
                    device_memory = padded.memory_padded
                if timing:
                    ev_end.record()
                t3 = time.perf_counter()
                compact, host = pending.finish()
                t4 = time.perf_counter()
            if padded.memory_padded is not None and memory_batch is None:
                new_memory, host = host[-1], host[:-1]
                memory_counts = padded.memory_counts
            extras = dict(zip(names, host))
            actor_kind, sizes = padded.actor_kind, padded.sizes
        if timing:
            stats["gpu_ms"] = stats.get("gpu_ms", 0.0) + ev_start.elapsed_time(ev_end)
        batch = ServedBatch(compact=compact, extras=extras, actor_kind=actor_kind.cpu().numpy(),
                            sizes=[tuple(s) for s in sizes], memory=new_memory,
                            memory_counts=None if memory_counts is None else list(memory_counts),
                            device_memory=device_memory)
        if timing:
            t5 = time.perf_counter()
            for key, dt in (("t_encode", t1 - t0), ("t_forward", t2 - t1), ("t_priors", t3 - t2),
                            ("t_finish", t4 - t3), ("t_reply", t5 - t4)):
                stats[key] = stats.get(key, 0.0) + dt
        return batch


@dataclasses.dataclass
class ServedBatch:
    """One priors batch on the host: per leaf its compact legal actions
    and sizes (U, R, H); the head outputs by name ([B, ...] arrays:
    value, value_logits, cliffness, and moves_left when the model has
    it); the actor kinds [B, A_max] (int64); the new
    memory states [B, K, d] (float32, leaf b's first memory_counts[b]
    rows) or None for a model without a memory, or one whose states the
    server keeps: those stay on the device (`device_memory`)."""
    compact: List
    extras: Dict[str, np.ndarray]
    actor_kind: np.ndarray
    sizes: List[Tuple[int, int, int]]
    memory: Optional[np.ndarray] = None
    memory_counts: Optional[List[int]] = None
    device_memory: Optional[torch.Tensor] = None

    def wire(self, b: int) -> tuple:
        """Leaf b's priors tuple: what `output_to_wire(self.output(b))`
        returns, without the ModelOutput."""
        U, R, _H = self.sizes[b]
        x = self.extras

        def row(name):
            a = x.get(name)
            return None if a is None else a[b:b + 1]
        return ("c", int(U), int(R), row("value"), row("value_logits"), row("cliffness"),
                row("moves_left"),
                self.actor_kind[b:b + 1, :U + R + 1].astype("int8"), self.compact[b],
                None if self.memory is None else self.memory[b, :self.memory_counts[b]])

    def output(self, b: int) -> ModelOutput:
        """Leaf b's ModelOutput: placeholder logits, the compact actions."""
        U, R, _H = self.sizes[b]
        A = U + R + 1
        flat, empty = placeholder_logits(A)
        x = self.extras

        def row(name):
            a = x.get(name)
            return None if a is None else torch.from_numpy(a[b:b + 1])
        return ModelOutput(
            actor_logits=flat, actor_kind=torch.from_numpy(self.actor_kind[b:b + 1, :A]),
            type_logits=empty, target_logits=empty, weapon_logits=empty,
            value=row("value"), value_logits=row("value_logits"), cliffness=row("cliffness"),
            num_units=U, num_recruits=R, moves_left=row("moves_left"),
            legal_compact=self.compact[b],
            memory=(None if self.memory is None
                    else torch.from_numpy(self.memory[b, :self.memory_counts[b]])))


# ---------------------------------------------------------------------
# A copy of the inference pair in another process (the serve processes
# of tools/actor_pool.py)
# ---------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class InferenceBlueprint:
    """Constructor arguments that rebuild a learner's inference model
    and encoder elsewhere, read off the live modules so the copy's
    state_dict keys and shapes match the learner's. Weights travel
    separately (pack_inference_state / load_inference_state)."""
    model_kwargs: Dict
    encoder_kwargs: Dict


def inference_blueprint(model, encoder) -> InferenceBlueprint:
    layer = model.encoder.layers[0]
    return InferenceBlueprint(
        model_kwargs=dict(
            d_model=int(model.d_model), num_layers=len(model.encoder.layers),
            num_heads=int(layer.self_attn.num_heads),
            d_ff=int(layer.linear1.out_features), dropout=float(layer.dropout.p),
            max_attacks=int(model.max_attacks),
            moves_left=bool(model.has_moves_left), gbc=bool(model.has_gbc),
            value_material=bool(model.has_value_material),
            observation_parity=bool(model.observation_parity),
            memory_slots=int(model.memory_slots),
            weapon_target=int(model.weapon_target),
            attention_distance=bool(model.attention_distance)),
        encoder_kwargs=dict(d_model=int(encoder.d_model),
                            relevant_set_hexes=bool(encoder.relevant_set_hexes),
                            fog_hides_enemy_villages=bool(getattr(encoder, "fog_hides_enemy_villages", False)),
                            terrain_multi_hot=bool(getattr(encoder, "terrain_multi_hot", False)),
                            observation_parity=bool(encoder.observation_parity),
                            relevant_set_version=int(encoder.relevant_set_version),
                            unit_row_version=int(encoder.unit_row_version)))


def build_inference_pair(blueprint: InferenceBlueprint, device: torch.device) -> Tuple:
    """A fresh (model, encoder) at the blueprint's architecture, in eval
    mode on `device`, with random weights until load_inference_state."""
    from wesnoth_ai.encoder import GameStateEncoder
    from wesnoth_ai.model import WesnothModel
    model = WesnothModel(**blueprint.model_kwargs).to(device).eval()
    encoder = GameStateEncoder(**blueprint.encoder_kwargs).to(device).eval()
    return model, encoder


def pack_inference_state(model, encoder) -> bytes:
    """Both state_dicts as one torch.save byte string: a single
    message on a control queue, every dtype supported, no shared-memory
    or CUDA IPC handle whose lifetime the sender would have to manage
    (see ActorPool.sync_servers)."""
    buf = io.BytesIO()
    torch.save({"model": model.state_dict(), "encoder": encoder.state_dict()}, buf)
    return buf.getvalue()


def load_inference_state(blob: bytes, model, encoder, device: torch.device) -> None:
    state = torch.load(io.BytesIO(blob), map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    encoder.load_state_dict(state["encoder"])
    model.eval()
    encoder.eval()


# ---------------------------------------------------------------------
# Actor-side duck-types (passed to mcts_search in place of encoder/model)
# ---------------------------------------------------------------------

class RemoteEncoder:
    """Duck-types `encoder.encode`. Builds a RawEncoded against a
    FROZEN, shared vocab (no growth), then a light EncodedState carrying
    that RawEncoded on `._raw` for RemoteModel to ship. Holds no trained
    parameters."""

    def __init__(
        self, type_to_id: Dict[str, int], faction_to_id: Dict[str, int],
        *, device: Optional[torch.device] = None,
        relevant_set: bool = False,
        server_priors: bool = False,
        fog_hides_enemy_villages: bool = False,
        terrain_multi_hot: bool = False,
        observation_parity: bool = False,
        relevant_set_version: int = 1,
        unit_row_version: int = 1,
    ):
        self._type_to_id = type_to_id
        self._faction_to_id = faction_to_id
        self._fog_hides_enemy_villages = bool(fog_hides_enemy_villages)
        self.terrain_multi_hot = bool(terrain_multi_hot)
        # The parity observation and its relevant set, which only the Rust
        # core builds: the state encoded must be a view of a core.
        self.observation_parity = bool(observation_parity)
        self.relevant_set_version = int(relevant_set_version)
        # The unit and recruit rows the served network reads (encoder.py,
        # "The unit row, version 2").
        self.unit_row_version = int(unit_row_version)
        self._device = device or torch.device("cpu")
        # Server-side priors: the actor packs the legality masks at
        # encode time and RemoteModel ships them with the leaf.
        self._server_priors = bool(server_priors)
        # Action-space basis (project round-2 C3: hardcoded False
        # made pool actors encode full-board while an inherited
        # --relevant-set-hexes put the learner on the relevant-set
        # basis -- with no tripwire on this path).
        self._relevant_set = bool(relevant_set)

    def raw_of(self, game_state: GameState) -> RawEncoded:
        """The RawEncoded `encode` ships for `game_state` (a memory player
        keeps it for the learner, tools/memory_trace.py); with server-side
        priors the core builds the packed masks beside it."""
        return encode_raw(
            game_state,
            type_to_id=self._type_to_id,
            faction_to_id=self._faction_to_id,
            relevant_set=self._relevant_set,
            fog_hides_enemy_villages=self._fog_hides_enemy_villages,
            terrain_multi_hot=self.terrain_multi_hot,
            observation_parity=self.observation_parity,
            relevant_set_version=self.relevant_set_version,
            masks=self._server_priors,
            unit_row_version=self.unit_row_version,
        )

    def encode(self, game_state: GameState) -> EncodedState:
        with stage("encode_raw"):
            raw = self.raw_of(game_state)
        with stage("light_encoded"):
            enc = build_light_encoded(raw, self._device)
        # Stash the wire payload for RemoteModel; EncodedState is a
        # plain dataclass (no __slots__), so this attribute sticks.
        enc._raw = raw
        if self._server_priors:
            from wesnoth_ai.server_priors import pack_masks
            with stage("masks"):
                enc._masks = pack_masks(enc, game_state)
        return enc


class RemoteModel:
    """Duck-types `model(encoded)` and `model.forward_batch(list)` by
    forwarding the stashed RawEncoded(s) through a transport (an
    in-process InferenceServer in B1; an IPC client in B2)."""

    def __init__(self, transport: InferenceTransport):
        self._t = transport

    @property
    def memory_slots(self) -> Optional[int]:
        """The served model's memory slots, as its server's hello says
        (0: no memory); None when the transport carries no hello."""
        hello = getattr(self._t, "hello", None)
        if not isinstance(hello, dict):
            return None
        return int(hello.get("memory_slots", 0) or 0)

    @staticmethod
    def _payload(encoded: EncodedState, memory=None):
        masks = getattr(encoded, "_masks", None)
        if memory is not None:
            if masks is None:
                raise ValueError("a memory travels with server-side priors only")
            return (encoded._raw, masks, memory)
        return encoded._raw if masks is None else (encoded._raw, masks)

    def __call__(self, encoded: EncodedState, memory=None) -> ModelOutput:
        """`memory`: the player's `MemoryState` for a model with a memory."""
        payload = self._payload(encoded, memory)
        if isinstance(payload, tuple):
            return self._t.infer_batch([payload])[0]
        return self._t.infer(payload)

    def forward_batch(self, encoded_list: List[EncodedState],
                      memory: Optional[List] = None) -> List[ModelOutput]:
        """`memory`: one `MemoryState` per position for a model with a
        memory, None for a model without one (the local model's
        `forward_batch` takes the same)."""
        if memory is None:
            return self._t.infer_batch([self._payload(e) for e in encoded_list])
        if len(memory) != len(encoded_list):
            raise ValueError(f"{len(memory)} memories for {len(encoded_list)} positions")
        return self._t.infer_batch([self._payload(e, m) for e, m in zip(encoded_list, memory)])
