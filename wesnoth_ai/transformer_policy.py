"""Learned policy driven by a transformer over tokenized state.

Registers in ``policy.py``'s registry as ``--policy transformer``.

Lifecycle used by game_manager:
  1. ``select_action(game_state, game_label=L)`` — forward pass, samples
     an action, appends a `Transition` (with grad-tracked log_prob,
     value, entropy) to the policy's per-(game_label, side) pending list.
     Returns the action dict.
  2. ``observe(game_label, side, reward, done)`` — called after the
     next state arrives; adds `reward` to the last pending transition
     for that (game, side). If `done=True`, the trajectory is moved
     from pending into the training queue.
  3. ``train_step()`` — runs one REINFORCE+baseline gradient update
     over all queued trajectories; clears the queue. Called between
     batches of games by game_manager.

Checkpointing: save/load serialize model weights, encoder weights,
and the encoder's name→id dict (so recruit and unit tokens keep
addressing the same rows across sessions). An architecture dict is
stored so load can refuse an incompatible model.
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from wesnoth_ai.action_sampler import sample_action
from wesnoth_ai.checkpoint_structure import (checkpoint_structure, model_state_of, refuse_other_structure,
                                             saved_structure)
from wesnoth_ai.constants import OBSERVATION_EPOCH
from wesnoth_ai.classes import GameState
from wesnoth_ai.device import describe
from wesnoth_ai.encoder import GameStateEncoder
from wesnoth_ai.model import WesnothModel
from wesnoth_ai.trainer import Trainer, TrainerConfig, Transition, TrainStats


# Disable PyTorch's "better transformer" MHA fast path. The fused op
# it dispatches to (aten::_transformer_encoder_layer_fwd) is not
# registered in torch-directml, so every forward silently falls back
# to CPU (with per-layer PCI-e round-trips) — the opposite of what we
# want by moving to GPU. The slow path uses primitive ops (linear,
# bmm, softmax) that DML implements natively, so we pay a ~10-20% hit
# on CPU-only runs in exchange for unblocking the GPU path. Call it
# once at module import so it's in effect before any model is built.
try:
    torch.backends.mha.set_fastpath_enabled(False)
except AttributeError:
    # Older PyTorch without this toggle; nothing to disable.
    pass


class TransformerPolicy:
    """Learned policy — conforms to the ``Policy`` Protocol and exposes
    the optional training hooks ``observe`` and ``train_step``."""

    trainable = True

    def __init__(
        self,
        # Default arch sized for self-play training on the cluster
        # GPU (L40s, 40 GB). 26M params puts us in the lower band of
        # AlphaZero-class capacity (~46M). We started at 0.54M
        # (d=128, L=3, H=4, ff=256) for fast supervised iteration on
        # a laptop CPU; once self-play moved to the cluster we scaled
        # ~50× in one step rather than hand-titrating intermediate
        # sizes — see the model-size analysis in BACKLOG / session
        # log of 2026-05-09. The supervised checkpoint at the old
        # arch is incompatible (load_checkpoint raises on
        # `_arch` mismatch); self-play starts from random init and
        # rebuilds. Cluster CPU/laptop callers can still pass the
        # smaller config explicitly via kwargs.
        d_model: int = 512,
        num_layers: int = 8,
        num_heads: int = 8,
        d_ff: int = 2048,
        device=None,
        trainer_config: Optional[TrainerConfig] = None,
        moves_left: bool = False,
        gbc: bool = False,
        relevant_set_hexes: bool = False,
        infer_bf16: bool = False,
        infer_compile: bool = False,
        value_material: bool = False,
        fog_hides_enemy_villages: bool = True,
        terrain_multi_hot: bool = True,
        observation_parity: bool = False,
        memory_slots: int = 0,
        relevant_set_version: int = 1,
        unit_row_version: int = 1,
        weapon_target: int = 0,
        attention_distance: bool = False,
        turn_form: int = 0,
        hex_refresh: bool = False,
    ):
        # Default device is CPU. DML runs work for rollout (single-sample
        # forwards are competitive with CPU once the MHA/TransformerEncoder
        # fast paths are off), but training on the RX 6600 via DirectML
        # triggered "The GPU device instance has been suspended" (Windows
        # TDR) ~90s into the first train_step — even at batch=4 with the
        # two-pass trainer. The backward-heavy workload on this driver /
        # DML-plugin combination is unstable for our model. Code paths
        # remain in place: pass `device=` explicitly for rollout-only
        # experiments (tools/device_select.py resolves "dml").
        self._device = (
            device if device is not None else torch.device("cpu")
        )
        self._logger = logging.getLogger("transformer_policy")
        self._logger.info(f"TransformerPolicy device: {describe(self._device)}")

        # Batch size: empirically DML at B=4 crashes the AMD driver
        # ("GPU device instance has been suspended") on the first
        # train_step. Ablation 2026-05-16: B=3 also crashes; B=2 is
        # stable across multiple runs and ~40% faster on train_step
        # than B=1. Sweet spot at B=2 -- big enough to amortize some
        # of DML's per-kernel-launch overhead, small enough that
        # the per-chunk command-list growth stays under whatever
        # internal limit trips the AMD driver. CPU stays at B=1
        # (batched MHA doesn't speed up on these shapes; see
        # trainer.py config note). CUDA gets the larger batch via
        # the explicit `trainer_config` arg used by the cluster job.
        if trainer_config is None:
            is_dml = "privateuseone" in str(self._device)
            trainer_config = TrainerConfig(train_batch_size=2 if is_dml else 1)

        self._moves_left = bool(moves_left)
        self._value_material = bool(value_material)
        self._gbc = bool(gbc)
        # Relevant-hex stream (docs/archive/autonomous_run.md cycles 16-19). Changes
        # the ACTION SPACE's index basis, so BOTH encoders must agree -- a
        # split would make replayed target_idx meaningless.
        self._relevant_set_hexes = bool(relevant_set_hexes)
        # Global feature 5 under fog: a fresh network counts only the
        # enemy villages the mover can see (Wesnoth never shows the
        # true count); load_checkpoint restores a checkpoint's own
        # setting, so the seed's lineage keeps the encoding it was
        # trained with (docs/data_contamination_20260908.md 3).
        self._fog_hides_enemy_villages = bool(fog_hides_enemy_villages)
        # The hex's terrain as its full set (encoder.terrain_tokens): a
        # fresh network reads it; a loaded checkpoint keeps its own
        # setting (load_checkpoint), absent = the one-class view.
        self._terrain_multi_hot = bool(terrain_multi_hot)
        # The parity-memory recipe (docs/parity_memory_design_20260929.md):
        # the parity observation's encoder and network, the memory's slot
        # count, and the relevant set's version. The first two size
        # parameters, so a checkpoint must be loaded into a policy built
        # with its own (load_checkpoint refuses another); the version is
        # data flow and a checkpoint's own wins on load.
        self._observation_parity = bool(observation_parity)
        self._memory_slots = int(memory_slots)
        self._relevant_set_version = int(relevant_set_version)
        # Which unit and recruit rows the encoders read (encoder.py, "The
        # unit row, version 2"). Version 2 adds a parameter, so a checkpoint
        # loads only into a policy built with its own (load_checkpoint
        # refuses another).
        self._unit_row_version = int(unit_row_version)
        # The width of the pointer by which a weapon's score reads its
        # target (model.py), 0 for none: a parameter, like the row version.
        self._weapon_target = int(weapon_target)
        # The attention's distance term (wesnoth_ai/attention_distance.py): a
        # parameter of the network, like the pointer.
        self._attention_distance = bool(attention_distance)
        self._turn_form = int(turn_form)
        self._hex_refresh = bool(hex_refresh)
        self._encoder = GameStateEncoder(
            d_model=d_model,
            relevant_set_hexes=self._relevant_set_hexes,
            fog_hides_enemy_villages=self._fog_hides_enemy_villages,
            terrain_multi_hot=self._terrain_multi_hot,
            observation_parity=self._observation_parity,
            relevant_set_version=self._relevant_set_version,
            unit_row_version=self._unit_row_version).to(self._device)
        self._model = WesnothModel(
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            moves_left=self._moves_left,
            gbc=self._gbc,
            value_material=self._value_material,
            observation_parity=self._observation_parity,
            memory_slots=self._memory_slots,
            weapon_target=self._weapon_target,
            attention_distance=self._attention_distance,
            turn_form=self._turn_form,
            hex_refresh=self._hex_refresh,
        ).to(self._device)
        self._trainer = Trainer(
            self._model,
            encoder=self._encoder,
            config=trainer_config,
            device=self._device,
        )

        # ---- Inference snapshot (the option-b fix) -------------------
        # `_inference_model` / `_inference_encoder` are SECOND instances
        # of the same architecture. select_action runs forwards on
        # them; train_step mutates `_model` / `_encoder` in place AND
        # snapshots the post-step state_dict into the inference copies
        # under `_snapshot_lock`. This eliminates the prior race where
        # a rollout forward overlapping `optimizer.step()` could see
        # half-updated weights ("split-brain" — layer 1 from step N+1,
        # layer 5 from step N).
        #
        # Memory cost: doubles inference-side parameter footprint
        # (~3 MB at d_model=128, 3 layers; ~30 MB at d_model=512,
        # 6 layers). Negligible vs activation memory during a forward.
        #
        # Vocab dicts (`unit_type_to_id`, `faction_to_id`) are SHARED
        # BY REFERENCE between trainer and inference encoders -- they
        # only ever grow (append-only on new unit types), so sharing
        # is safe under CPython's GIL for the read-mostly access
        # pattern. New types registered during a rollout become
        # visible to the trainer's encoder too.
        self._inference_encoder = GameStateEncoder(
            d_model=d_model,
            relevant_set_hexes=self._relevant_set_hexes,
            fog_hides_enemy_villages=self._fog_hides_enemy_villages,
            terrain_multi_hot=self._terrain_multi_hot,
            observation_parity=self._observation_parity,
            relevant_set_version=self._relevant_set_version,
            unit_row_version=self._unit_row_version).to(self._device)
        self._inference_model = WesnothModel(
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            moves_left=self._moves_left,
            value_material=self._value_material,
            # The inference copy carries the gbc heads too: the
            # snapshot swap is a strict load_state_dict, so the two
            # models must have identical key sets. (has_gbc also
            # populates the ctx tap on this copy's forwards -- three
            # tensor references, no extra compute.)
            gbc=self._gbc,
            observation_parity=self._observation_parity,
            memory_slots=self._memory_slots,
            weapon_target=self._weapon_target,
            attention_distance=self._attention_distance,
            turn_form=self._turn_form,
            hex_refresh=self._hex_refresh,
        ).to(self._device)
        self._inference_encoder.load_state_dict(self._encoder.state_dict())
        self._inference_model.load_state_dict(self._model.state_dict())
        # The UNCOMPILED inference module. torch.compile's wrapper
        # rejects plain-keyed state dicts on load_state_dict (torch
        # 2.5.1: OptimizedModule expects _orig_mod.-prefixed keys --
        # crashed load_checkpoint on every compiled box, 2026-08-29),
        # so weight snapshots always load into THIS handle; the
        # compiled wrapper shares its parameters and sees the update.
        self._inference_base = self._inference_model
        # Share the vocab dicts (by reference). New types added by
        # either side appear in both.
        self._inference_encoder.unit_type_to_id = self._encoder.unit_type_to_id
        self._inference_encoder.faction_to_id   = self._encoder.faction_to_id
        # Inference always in eval mode -- never trained directly.
        self._inference_encoder.eval()
        self._inference_model.eval()
        # Opt-in inference speedups (2026-08-05 throughput program,
        # CLI --infer-bf16 / --infer-compile). Applied to the
        # INFERENCE instance only; the trainer's model keeps fp32
        # eager. bf16 is a flag the model's forward checks (outputs
        # cast back to fp32 there); compile wraps the module --
        # load_state_dict delegates to _orig_mod, so the per-step
        # weight snapshot keeps working. Both no-op on CPU/Windows
        # (compile needs a working inductor backend; guarded).
        self._infer_bf16 = bool(infer_bf16)
        if self._infer_bf16:
            self._inference_model.infer_autocast_bf16 = True
            # Always announced: precision is part of what any
            # downstream measurement measured (user ruling
            # 2026-08-28: compile+bf16 default, logged when used).
            self._logger.info("inference bf16 autocast ON")
        self._infer_compiled = False
        if infer_compile:
            try:
                import os as _os
                import shutil as _shutil
                from pathlib import Path as _Path
                # torch.compile failures are LAZY: the wrap below
                # succeeds even where inductor cannot build, and the
                # error then fires at the FIRST FORWARD -- observed
                # 2026-08-29 killing a spool worker (gcc-less
                # container) whose death hung the learner on a pipe.
                # So (a) require a C compiler UP FRONT, loudly; (b)
                # tell dynamo to fall back to eager on any residual
                # compile error instead of raising mid-game.
                if not any(_shutil.which(c)
                           for c in ("gcc", "cc", "clang", "cl")):
                    raise RuntimeError(
                        "no C compiler on PATH (inductor needs one; "
                        "apt-get install gcc g++)")
                from torch import _dynamo as _td
                _td.config.suppress_errors = True
                # Persistent kernel cache: compiling costs ~10-14s
                # per shape bucket PER PROCESS (bench_infer
                # 2026-08-28); a shared on-disk cache lets later
                # processes (each eval game is one) reuse kernels.
                _os.environ.setdefault(
                    "TORCHINDUCTOR_CACHE_DIR",
                    str(_Path.home() / ".cache" / "wai_inductor"))
                self._inference_model = torch.compile(
                    self._inference_model, mode="reduce-overhead")
                self._infer_compiled = True
                self._logger.info("inference model torch.compile'd "
                                  "(reduce-overhead)")
            except Exception as e:                       # noqa: BLE001
                self._logger.warning(
                    f"--infer-compile unavailable, staying eager: {e}")

        import threading
        # Unified policy lock. Protects ALL shared mutable state:
        # _pending, _queue, _last_state_id, _decision_step, the
        # inference snapshot read/write in select_action /
        # _snapshot_inference_weights, and the queue-drain phase of
        # train_step. Held briefly per call. NOT held during the
        # trainer's gradient compute (heavy work) -- workers calling
        # select_action / observe during that compute window run
        # concurrently with the gradient pass and only contend with
        # each other on this lock.
        #
        # RLock so a single thread can re-enter (e.g.
        # select_action's body invokes _snapshot_inference_weights
        # paths in tests that pre-acquire the lock).
        self._lock = threading.RLock()

        # Trainer mutex: serializes the heavy gradient-compute phase
        # of train_step. Two concurrent train_step calls would both
        # backward() on _model and corrupt each other's autograd
        # buffers (PyTorch raises "variable needed for gradient
        # computation has been modified by an inplace operation").
        # Distinct from _lock so workers calling select_action /
        # observe still run concurrently with gradient compute --
        # the snapshot design's whole point. Acquire order when
        # both are held: _trainer_lock first, then _lock (no
        # reverse-order acquirer exists).
        self._trainer_lock = threading.Lock()

        # Pending transitions keyed by (game_label, side). Each entry
        # is a growing list; the most-recent Transition is the one
        # that `observe` will attach a reward to when called.
        self._pending: Dict[Tuple[str, int], List[Transition]] = {}

        # Trajectories completed (terminal reward received) and
        # awaiting the next train_step.
        self._queue: List[List[Transition]] = []

        # Debug-mode tripwire: id() of the most recent GameState passed
        # to select_action per (game_label, side). If two consecutive
        # calls pass the SAME object id, the caller is reusing a live
        # state that will be mutated in place by sim.step -- breaking
        # the trainer's re-forward. See the contract in
        # `select_action`'s docstring. Only populated under __debug__,
        # so production runs (`python -O`) skip the bookkeeping.
        self._last_state_id: Dict[Tuple[str, int], int] = {}

        # Per-Python-decision counter: training progress, persisted via
        # save_checkpoint / load_checkpoint.
        self._decision_step: int = 0

        # Architecture record (for checkpoint compat checks).
        self._arch = {
            "d_model":     d_model,
            "num_layers":  num_layers,
            "num_heads":   num_heads,
            "d_ff":        d_ff,
        }

        # Eval mode avoids dropout noise during rollout; Trainer.step
        # flips to train() for its backward pass.
        self._encoder.eval()
        self._model.eval()

    # ------------------------------------------------------------------
    # Policy Protocol
    # ------------------------------------------------------------------

    def select_action(
        self,
        game_state: GameState,
        *,
        game_label: str = "default",
        sim=None,
    ) -> Dict:
        """Forward pass + sample + record pending Transition.

        Runs under torch.no_grad(): we only need the sampled indices
        at collection time, not the grad graph. The trainer re-forwards
        the stored game_state at training time. This is the key
        memory-saving move — see trainer.py's docstring.

        ====================================================================
        STATE SNAPSHOT CONTRACT (read this before adding a new caller):
        ====================================================================
        `game_state` MUST be a stable snapshot that won't be mutated
        between the call returning and the next `train_step()`. The
        Transition stores a REFERENCE to it, and `train_step` re-forwards
        the model on that exact reference to recover log-probs and entropy
        on the SAME inputs the sampling pass saw.

        Two specific failure modes if you pass a live mutable state:

          1. `WesnothSim.step()` swaps `gs.map.units` / `gs.sides` /
             `gs.global_info` in place. If you pass `sim.gs` directly
             rather than `copy.deepcopy(sim.gs)`, the trainer's re-forward
             walks a DIFFERENT state than the sampler did. The legality
             mask now masks out the slot the sampler picked, log_prob
             collapses to -inf, and the policy loss explodes (or worse,
             silently produces nonsense gradients).

          2. The rollout's recruit count diffs (prev, post): if
             `prev IS post` after `sim.step` mutates in place, every
             recruit reads as failed.

        Both `tools/selfplay_game.py:play_one_game` and
        `tools/sim_demo_game.py` deepcopy `sim.gs` before each call.

        In debug mode (PYTHONOPTIMIZE not set / -O not passed) we keep an
        id() of the most recent state per (game_label, side) and assert
        the next call passes a different id; this catches the "I forgot
        to deepcopy" bug at the first decision after the regression
        instead of in a corrupt loss six hours into a training run.
        """
        # The whole select_action body is one critical section under
        # `_lock`: debug tripwire + forward + decision-step bump +
        # pending append. Holding the lock for the full body
        # serializes concurrent select_action calls (no win on CPU
        # anyway given the GIL during pure-Python pieces of forward),
        # and crucially serializes against train_step's queue drain
        # / snapshot swap. The trainer's gradient compute itself
        # runs LOCK-FREE -- workers can call observe + select_action
        # while gradient compute is in flight; they only contend on
        # this lock with each other and with the brief queue-drain /
        # snapshot phases of train_step.
        with self._lock:
            if __debug__:
                side_dbg = game_state.global_info.current_side
                key_dbg = (game_label, side_dbg)
                prev_id = self._last_state_id.get(key_dbg)
                if prev_id is not None and prev_id == id(game_state):
                    raise RuntimeError(
                        f"select_action got the SAME GameState object as the "
                        f"previous call for ({game_label!r}, side={side_dbg}). "
                        f"This means the caller didn't deepcopy before "
                        f"sim.step() and the Transition's stored state will "
                        f"diverge from what train_step re-forwards on. See "
                        f"the state-snapshot contract docstring above."
                    )
                self._last_state_id[key_dbg] = id(game_state)

            with torch.no_grad():
                encoded = self._inference_encoder.encode(game_state)
                output = self._inference_model(encoded)
                sampled = sample_action(encoded, output, game_state)
            self._decision_step += 1

            side = game_state.global_info.current_side
            key = (game_label, side)
            self._pending.setdefault(key, []).append(Transition(
                game_state=game_state,
                actor_idx=sampled.actor_idx,
                target_idx=sampled.target_idx,
                weapon_idx=sampled.weapon_idx,
                type_idx=sampled.type_idx,
            ))
            return sampled.action

    # ------------------------------------------------------------------
    # Inference snapshot (option-b)
    # ------------------------------------------------------------------

    def serve_gate_exclusive(self):
        """The exclusive side of the inference server's ServeGate when
        an actor pool serves this policy's snapshot (the pool sets
        `_serve_gate` on start), else a no-op context. Every load into
        the inference copies goes through it, so a serve thread's batch
        never forwards through half a publication."""
        gate = getattr(self, "_serve_gate", None)
        return gate.exclusive() if gate is not None else contextlib.nullcontext()

    def release_trained_instance(self) -> None:
        """Moves the instance `train_step` trains off the device, for a
        process that only serves (tools/eval_inference_server.py): the
        device then holds the inference instance alone. For the larger
        network that is 640 MB of a card (read on 2026-12-14). Nothing
        trains or loads a checkpoint through this policy afterwards."""
        self._model.to("cpu")
        self._encoder.to("cpu")
        if self._device.type == "cuda":
            torch.cuda.empty_cache()

    def _snapshot_inference_weights(self) -> None:
        """Copy the current trainer-side `_model` / `_encoder`
        state_dict into the inference copies. Held under `_lock` for
        the duration of the load (~ms) so any concurrent
        `select_action` either waits or runs to completion on the
        previous snapshot.

        Uses `state_dict()` (which returns references to the live
        tensors) wrapped in `load_state_dict(...)` (which COPIES
        in place). The copy is the atomicity boundary -- after
        load_state_dict returns, the inference model has a
        consistent post-step view.
        """
        with self._lock, self.serve_gate_exclusive():
            # Load into the UNCOMPILED base module (see ctor note:
            # the compiled wrapper rejects plain keys but shares
            # parameters with the base, so it sees the update).
            base = getattr(self, "_inference_base",
                           self._inference_model)
            # WesnothModel.load_state_dict bumps its weight version;
            # the compiled packed trunk's native-dtype weight copy
            # (packed_trunk.PackedTrunkWeights) refreshes from it at
            # its next forward.
            base.load_state_dict(self._model.state_dict())
            self._inference_encoder.load_state_dict(self._encoder.state_dict())
            base.eval()
            self._inference_encoder.eval()

    def watch_vocab_growth(self) -> None:
        """Arm mid-run vocab-growth logging on BOTH encoders. The
        training and inference encoders share the same vocab dicts, but
        either may be the one that registers a new name (REINFORCE via
        `_encoder`, MCTS leaf expansion via `_inference_encoder`), so arm
        both. Call after warm-start so the initial roster is silent and a
        genuinely new type during self-play is surfaced. See
        `Encoder.watch_vocab_growth`."""
        self._encoder.watch_vocab_growth()
        self._inference_encoder.watch_vocab_growth()

    # ------------------------------------------------------------------
    # Trainable-policy hooks (game_manager uses these)
    # ------------------------------------------------------------------

    def observe(
        self,
        game_label: str,
        side: int,
        reward: float,
        done: bool = False,
    ) -> None:
        """Attach `reward` to the last pending transition for
        (game_label, side). If `done`, seal the trajectory and queue
        it for training. Thread-safe: held under `_lock` so concurrent
        worker threads can safely call this without losing rewards
        or corrupting `_pending` / `_queue`."""
        with self._lock:
            key = (game_label, side)
            pending = self._pending.get(key)
            if not pending:
                return
            pending[-1].reward += reward
            if done:
                pending[-1].done = True
                self._queue.append(pending)
                del self._pending[key]

    def drop_pending(self, game_label: str) -> None:
        """Forget all pending transitions for a game (called when a
        game errors out mid-run and never reaches a terminal).
        Thread-safe: under `_lock`."""
        with self._lock:
            keys = [k for k in self._pending if k[0] == game_label]
            for k in keys:
                del self._pending[k]
            if __debug__:
                # Drop the debug tripwire entries for this game too, so
                # the next game with the same label gets a fresh slate.
                stale = [k for k in self._last_state_id if k[0] == game_label]
                for k in stale:
                    del self._last_state_id[k]

    def finalize_game(self, game_label: str, winner: int,
                      final_gs=None,
                      midgame: bool = False) -> None:
        """No-op for REINFORCE. The MCTS-mode policy wrapper
        (`tools.mcts_policy.MCTSPolicy`) overrides this to seal
        per-game `MCTSExperience` lists with the terminal-z derived
        from `winner`. Defining it here as a no-op lets the rollout
        loop call it unconditionally without `hasattr`-checking."""

    def train_step(self) -> TrainStats:
        """Apply one gradient update over queued trajectories.

        SAFE TO RUN IN A WORKER THREAD while the main thread's
        rollout loop continues. The concurrency contract:
          * We only pop from the FRONT of self._queue; main-thread
            observe() only appends to the END. list.pop(0) and
            list.append() are both atomic under the GIL, so neither
            corrupts the other regardless of interleaving.
          * `self._pending` is only touched by the main thread (in
            `select_action` / `observe`), never by us — no race.
          * Model weights are mutated HERE on `_model` / `_encoder`,
            but `select_action` runs on the SEPARATE `_inference_model`
            / `_inference_encoder` instances. The mutation is
            invisible to rollouts until we end this method by
            calling `_snapshot_inference_weights()`, which does an
            atomic `load_state_dict` swap under `_snapshot_lock`.
            A rollout that overlaps the gradient compute reads the
            previous-snapshot weights consistently; a rollout that
            overlaps the snapshot swap waits ~ms on the lock and
            then reads either the old or new snapshot in full
            (never split-brain across layers).

        Queue management: we drain OLDEST trajectories first (FIFO) up
        to max_transitions_per_step, leaving any excess for the next
        call. A safety cap then trims the remaining queue to 2x the
        per-step budget so it can't grow unboundedly if rollouts out-
        pace training forever; the dropped trajectories are the oldest
        (most off-policy), which is the right set to lose.
        """
        if not self._queue:
            return TrainStats()
        t0 = time.perf_counter()

        target = self._trainer.config.max_transitions_per_step
        taken: List[List[Transition]] = []
        trans_count = 0
        # Drain phase under `_lock`: workers running observe()
        # concurrently can keep appending to _queue while we
        # pop/drop. We hold the lock briefly here (a few ms at
        # most); release it before the heavy gradient compute so
        # workers don't block on it.
        with self._lock:
            while self._queue and trans_count < target:
                try:
                    traj = self._queue.pop(0)
                except IndexError:
                    break  # shouldn't happen under the lock
                taken.append(traj)
                trans_count += len(traj)

            # Safety cap: if the tail of the queue has more than
            # `target` transitions of unprocessed data still
            # sitting there, drop the oldest. Rollouts producing
            # data faster than training can keep up means older
            # samples are becoming progressively more off-policy;
            # training on them later hurts more than losing them.
            max_remaining = target
            dropped_trajs = 0
            dropped_trans = 0
            def _remaining_trans():
                return sum(len(t) for t in self._queue)
            while self._queue and _remaining_trans() > max_remaining:
                try:
                    t = self._queue.pop(0)
                except IndexError:
                    break
                dropped_trajs += 1
                dropped_trans += len(t)

            queued_after = len(self._queue)
        msg = (
            f"train_step starting: drained {len(taken)} trajectories "
            f"({trans_count} transitions); queue has {queued_after} "
            f"trajectories remaining"
        )
        if dropped_trajs:
            msg += (f" (dropped {dropped_trajs} stale trajectories / "
                    f"{dropped_trans} transitions to bound queue)")
        # DEBUG: the "rolled N games" line in sim_self_play.run_iteration
        # already conveys this for the cluster log path. Keep this
        # available for low-level debugging without polluting steady-
        # state logs (one line per iter * thousands of iters = MB of
        # log noise).
        self._logger.debug(msg)

        if not taken:
            return TrainStats()

        # Serialize gradient compute + snapshot under _trainer_lock.
        # Two concurrent callers of train_step would both backward()
        # on the same _model and corrupt each other's autograd
        # graph; we therefore allow only one trainer at a time. The
        # snapshot is INSIDE the same critical section because
        # _snapshot_inference_weights reads _model.state_dict() --
        # if another trainer.step were already running, that read
        # would race with optimizer.step's in-place tensor writes.
        # _lock (the rollout lock) is NOT held here -- that's the
        # whole point of the snapshot design: workers' select_action
        # / observe run concurrently with gradient compute, only
        # blocking briefly on the load_state_dict step inside
        # _snapshot_inference_weights.
        with self._trainer_lock:
            self._model.train()
            self._encoder.train()
            try:
                stats = self._trainer.step(taken)
            finally:
                self._model.eval()
                self._encoder.eval()
            # Snapshot the freshly-updated weights into the
            # inference copies. _snapshot_inference_weights acquires
            # _lock briefly so a concurrent select_action either
            # waits ~ms on the load_state_dict swap or runs on the
            # previous snapshot. Vocab dicts share by reference
            # (no copy needed; both encoders see the same Python
            # dict).
            self._snapshot_inference_weights()
        # Keep the historical log key names so dashboards don't break.
        n_transitions_total = trans_count
        dt = time.perf_counter() - t0
        # DEBUG: duplicates the `train_step in N.Ns trajectories=...
        # loss=...` line in sim_self_play.run_iteration that the
        # cluster log already carries. Keep as DEBUG so direct
        # train_step callers (tests, ad-hoc scripts that don't go
        # through run_iteration) can opt in with --log-level DEBUG.
        self._logger.debug(
            "train_step done in %.2fs: "
            "%d trajectories / %d transitions "
            "(of %d queued, capped by trainer) "
            "total_loss=%.4f policy=%.4f value=%.4f entropy=%.4f "
            "mean_return=%.4f grad_norm=%.4f",
            dt, stats.n_trajectories, stats.n_transitions, n_transitions_total,
            stats.total_loss, stats.policy_loss, stats.value_loss,
            stats.entropy, stats.mean_return, stats.grad_norm,
        )
        return stats

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: Path, extra_meta=None) -> None:
        """`extra_meta` (dict) is stored under "training_meta": the
        continuation state that is not weights or optimizer moments
        -- e.g. the value trust-region controller's lambda and the
        paired-label estimates (user ruling 2026-09-02: every
        checkpoint carries what a resumed/forked arm needs to start
        where this one's training was, not at a guess)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write: save to a temp file, keep one rolling backup of the
        # prior good checkpoint, then os.replace (atomic rename) into place.
        # A long self-play campaign runs on rented SPOT/preemptible GPUs where
        # a kill mid-`torch.save` would otherwise truncate the ONLY checkpoint
        # (a run that resumes from and saves to one path, as
        # sim_self_play's --checkpoint-in/-out allow), losing the whole paid run. os.replace is atomic on the same
        # filesystem; the `.bak` gives the resume path a fallback if the
        # primary is somehow corrupt. Mirrors tools/supervised_train.py.
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            {
                "arch":            self._arch,
                # Kept OUT of `arch` (which is strict-compared on load,
                # and old checkpoints lack the key); the moves-left head
                # partial-loads via the EXPECTED_MISSING whitelist.
                "moves_left":      self._moves_left,
                "value_material":  self._value_material,
                "gbc":             self._gbc,
                "relevant_set_hexes": self._relevant_set_hexes,
                "fog_hides_enemy_villages": self._fog_hides_enemy_villages,
                "terrain_multi_hot": self._terrain_multi_hot,
                **checkpoint_structure(self._model, self._encoder),
                # The sim's observation semantics at training time.
                # Weights encode the distribution they were trained on,
                # so a checkpoint from an earlier epoch is playing a
                # slightly different game; `load_checkpoint` says so.
                "observation_epoch": int(OBSERVATION_EPOCH),
                "model_state":     self._model.state_dict(),
                "encoder_state":   self._encoder.state_dict(),
                "unit_type_to_id": dict(self._encoder.unit_type_to_id),
                "faction_to_id":   dict(self._encoder.faction_to_id),
                "optimizer_state": self._trainer.optimizer.state_dict(),
                "decision_step":   self._decision_step,
                "training_meta":   dict(extra_meta or {}),
            },
            tmp,
        )
        if path.exists():
            bak = path.with_suffix(path.suffix + ".bak")
            try:
                os.replace(path, bak)
            except OSError:
                # A missing/unreplaceable prior checkpoint must not block
                # the new save; the tmp->path replace below is what matters.
                pass
        os.replace(tmp, path)
        self._logger.info(f"Saved checkpoint to {path}")

    def set_terrain_multi_hot(self, on: bool) -> None:
        """Data flow, not weights (like the fog gate): the encoder's
        hex stream carries terrain masks and the table is read as a
        multi-hot. A checkpoint's setting wins on load."""
        self._terrain_multi_hot = bool(on)
        self._encoder.terrain_multi_hot = bool(on)
        self._inference_encoder.terrain_multi_hot = bool(on)

    def set_relevant_set_hexes(self, on: bool) -> None:
        """The hex stream's basis, which is also the action space's index
        basis: both encoders use the same (a checkpoint's setting wins on
        load)."""
        self._relevant_set_hexes = bool(on)
        self._encoder.relevant_set_hexes = bool(on)
        self._inference_encoder.relevant_set_hexes = bool(on)

    def set_fog_hides_enemy_villages(self, on: bool) -> None:
        """Both encoders read global feature 5 the same way."""
        self._fog_hides_enemy_villages = bool(on)
        self._encoder.fog_hides_enemy_villages = bool(on)
        self._inference_encoder.fog_hides_enemy_villages = bool(on)

    def set_relevant_set_version(self, version: int) -> None:
        """Both encoders build the same relevant set (data flow, like the
        fog gate: a checkpoint's own wins on load)."""
        self._relevant_set_version = int(version)
        self._encoder.relevant_set_version = int(version)
        self._inference_encoder.relevant_set_version = int(version)

    def load_checkpoint(self, path: Path, *, strict: bool = False) -> None:
        """Load weights from a checkpoint.

        `strict=False` (default): tolerate mismatched submodules. If the
        model's architecture changed (added a head, resized an
        embedding), `load_state_dict(..., strict=False)` warns about
        missing/unexpected keys and loads the rest. The optimizer
        state is then dropped (it's keyed by parameter id and won't
        align with a partially-loaded model). This lets us iterate on
        architecture without throwing away every prior cluster
        checkpoint.

        `strict=True`: every key must match. Restores the prior
        behavior; useful for production resumption where any
        mismatch is genuinely a bug.

        Arch-record check: top-level dimensions (d_model, num_layers,
        ...) MUST still match in both modes. Loading weights into a
        smaller transformer than the checkpoint would silently
        truncate; `_arch` mismatch is always a hard error.
        """
        path = Path(path)
        # Load to CPU first, then move tensors to the model's device
        # via load_state_dict + .to(...). torch.load's `map_location`
        # path is broken on torch-directml 0.2.5: it passes a
        # torch.device to torch_directml.device() which expects an
        # int index -> `TypeError: '>=' not supported between
        # instances of 'torch.device' and 'int'`. CPU-first avoids
        # the whole DML map_location code path; the subsequent
        # load_state_dict transfers tensors to the model's actual
        # device (already on DML if that's what we picked). Slightly
        # slower (one extra CPU->device copy) but the alternative is
        # a torch-directml crash. Re-evaluate when torch-directml
        # ships a fix.
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        # Continuation metadata (see save_checkpoint): stashed for
        # the policy layer, which decides whether it applies.
        self.last_loaded_meta = dict(ckpt.get("training_meta") or {})
        # The fog gate of global feature 5 is data flow, not weights:
        # the checkpoint's setting wins over the constructor's (a
        # checkpoint without the key was trained on the true count).
        self.set_fog_hides_enemy_villages(bool(ckpt.get("fog_hides_enemy_villages", False)))
        # Same contract: a checkpoint without the key was trained on the
        # one-class terrain view and keeps it.
        self.set_terrain_multi_hot(bool(ckpt.get("terrain_multi_hot", False)))
        # And the hex basis: a policy built without it and loaded from a
        # relevant-set checkpoint encoded the full board and saved the
        # checkpoint that way (the 2026-09-29 train/serve review).
        ck_basis = bool(ckpt.get("relevant_set_hexes", False))
        if ck_basis != self._relevant_set_hexes:
            self._logger.warning("%s uses the %s hex basis; the policy was built with the other, "
                                 "and takes the checkpoint's", Path(path).name,
                                 "relevant-set" if ck_basis else "full-board")
        self.set_relevant_set_hexes(ck_basis)
        # A checkpoint's weights encode the observations the sim
        # produced while it trained. Loading one from an earlier epoch
        # is legitimate and necessary -- re-baselining a reference
        # player after a visibility change is exactly that -- so this
        # WARNS rather than refuses. What it prevents is quoting an old
        # Elo number against a new one without noticing they were
        # measured in different games (constants.OBSERVATION_EPOCH).
        ck_epoch = int(ckpt.get("observation_epoch", 1))
        if ck_epoch != int(OBSERVATION_EPOCH):
            self._logger.warning(
                "%s was trained under observation epoch %d; this sim is %d. "
                "The weights encode a different observation distribution, so "
                "any match against a checkpoint from another epoch is "
                "CROSS-BUILD: re-measure, do not chain numbers "
                "(see constants.OBSERVATION_EPOCH).",
                Path(path).name, ck_epoch, OBSERVATION_EPOCH)
        saved_arch = ckpt.get("arch", {})
        for k, v in self._arch.items():
            if saved_arch.get(k) != v:
                raise RuntimeError(
                    f"Checkpoint arch mismatch on '{k}': "
                    f"saved={saved_arch.get(k)!r} vs current={v!r}. "
                    f"Architecture dimensions can't be resolved by "
                    f"partial loading -- rebuild the policy with the "
                    f"saved arch instead."
                )
        # The parity-memory recipe's keys (wesnoth_ai/checkpoint_structure):
        # the observation, the memory and the unit row's version decide which
        # parameters there are and must match; the relevant set's version is
        # data flow and follows the checkpoint.
        refuse_other_structure(ckpt, self._model, self._encoder, Path(path).name)
        self.set_relevant_set_version(saved_structure(ckpt)["relevant_set_version"])
        # Pre-C51 checkpoints (pre-2026-05-10) saved a 1-scalar
        # value head; current model has the 51-atom C51 head. The
        # tensors are shape-incompatible -- strip them from the
        # checkpoint's state_dict so the rest loads, and let
        # `strict=False`'s missing-key path surface the value-head
        # gap (which the EXPECTED_MISSING_KEYS_BY_LABEL whitelist
        # acknowledges below). Without this, every legacy
        # checkpoint resume errors with "size mismatch for
        # value_head.2.weight" and the partial-load contract is
        # meaningless. ENCODER state is unaffected.
        # The auxiliary margin head's weights, which older checkpoints
        # carry, are left out by name (checkpoint_structure); any other
        # key the model lacks is unexpected.
        model_state = model_state_of(ckpt)
        pre_c51 = False
        if not strict:
            vh_w = model_state.get("value_head.2.weight", None)
            if vh_w is not None and vh_w.shape[0] == 1:
                # Pre-C51 scalar head -- drop both bias + weight.
                self._logger.warning(
                    "checkpoint predates the C51 value head "
                    "(scalar value_head); partial-load keeps the "
                    "trunk + actor head but the value head is "
                    "left at random C51 init. Cliffness output "
                    "is uncalibrated until re-training picks up "
                    "the C51 head."
                )
                model_state.pop("value_head.2.weight", None)
                model_state.pop("value_head.2.bias", None)
                pre_c51 = True

        model_res = self._model.load_state_dict(
            model_state, strict=strict)
        encoder_state = dict(ckpt["encoder_state"])
        if not strict:
            # 2026-07-11: pad legacy encoder tensors that grew in the
            # observation upgrade (village-ownership dynamic flags,
            # neutral-scenery side code). Shared helper so the tools
            # that load encoder state directly get the same shim.
            from wesnoth_ai.encoder import pad_legacy_encoder_state
            padded = pad_legacy_encoder_state(
                encoder_state, self._encoder)
            for k in ("dynamic_flag_proj.weight", "side_embed.weight"):
                if (k in padded and k in encoder_state
                        and padded[k].shape != encoder_state[k].shape):
                    self._logger.info(
                        f"padded legacy {k} "
                        f"{tuple(encoder_state[k].shape)} -> "
                        f"{tuple(padded[k].shape)} "
                        "(new features start at zero)")
            encoder_state = padded
        encoder_res = self._encoder.load_state_dict(
            encoder_state, strict=strict)
        if not strict:
            # Surface what didn't load. PyTorch returns a
            # _IncompatibleKeys named-tuple with `missing_keys` and
            # `unexpected_keys` attributes; both empty means a clean
            # load.
            #
            # EXPECTED_MISSING_KEYS_BY_LABEL holds the *known*
            # additions across the model since the oldest checkpoint
            # version we still resume from. Anything missing outside
            # this set is a SILENT regression -- something we added
            # to the model without bumping the checkpoint format,
            # which would silently degrade behavior on resume.
            # Treat as a warning rather than an error to keep
            # research velocity (a new layer pre-training-cycle is
            # fine), but log loudly enough that a CI grep would
            # catch it.
            EXPECTED_MISSING_KEYS_BY_LABEL = {
                "model": {
                    # Per-actor action-type head landed 2026-04-28 (C.1).
                    # Pre-C.1 checkpoints had a single-layer linear:
                    "type_head.weight", "type_head.bias",
                    # Post-C.1 the head is a 2-layer MLP:
                    "type_head.0.weight", "type_head.0.bias",
                    "type_head.2.weight", "type_head.2.bias",
                    # Distributional value head atoms (C51 landed
                    # 2026-05-10; pre-C51 checkpoints have a 1-scalar
                    # value_head and we partial-load):
                    "value_head.2.weight", "value_head.2.bias",
                    "_value_atoms",
                    # Moves-left head (Lc0-style, 2026-07-04): a
                    # moves-left model resumed from a checkpoint without
                    # it partial-loads with this head fresh.
                    "moves_left_head.weight", "moves_left_head.bias",
                    # Material input of the value head (2026-09-08):
                    # zero-initialized, so a model warm-started from a
                    # checkpoint without it starts at that checkpoint.
                    "material_proj.weight", "material_proj.bias",
                    # GBC event heads (2026-08-14, docs/archive/gbc_spec.md);
                    # same partial-load story: a gbc-on model resumed
                    # from a pre-gbc checkpoint grafts fresh heads.
                    "gbc_heads.pred_embed.weight",
                    "gbc_heads.head_a.0.weight",
                    "gbc_heads.head_a.0.bias",
                    "gbc_heads.head_a.2.weight",
                    "gbc_heads.head_a.2.bias",
                },
                "encoder": {
                    # Dynamic hex flags (recruit_rejected etc.)
                    # landed after the encoder was originally shipped.
                    "dynamic_flag_proj.weight",
                },
            }
            for label, res in (("model", model_res), ("encoder", encoder_res)):
                miss = list(getattr(res, "missing_keys", []) or [])
                extra = list(getattr(res, "unexpected_keys", []) or [])
                expected = EXPECTED_MISSING_KEYS_BY_LABEL.get(label, set())
                unexpected_missing = [
                    k for k in miss if k not in expected]
                if miss or extra:
                    self._logger.warning(
                        f"partial {label} load: {len(miss)} missing key(s), "
                        f"{len(extra)} unexpected key(s). Missing: "
                        f"{miss[:5]}{'...' if len(miss) > 5 else ''}. "
                        f"Unexpected: {extra[:5]}"
                        f"{'...' if len(extra) > 5 else ''}.")
                if unexpected_missing:
                    self._logger.error(
                        f"UNEXPECTED missing {label} keys (not in the "
                        f"known-additions whitelist): {unexpected_missing}. "
                        f"This likely means a new layer was added to "
                        f"the model without bumping the checkpoint "
                        f"format -- resumed training silently uses "
                        f"random-init weights for these params. If "
                        f"this is intentional, add the keys to "
                        f"EXPECTED_MISSING_KEYS_BY_LABEL in "
                        f"transformer_policy.load_checkpoint."
                    )
        # Vocab restore -- IN PLACE, never rebind. The inference
        # encoder shares these dict OBJECTS by reference (see
        # __init__); rebinding the attribute orphans that reference,
        # leaving the inference encoder on an empty vocab that then
        # re-grows its own conflicting ids during rollouts -- trained
        # embedding rows get read under the WRONG unit identities
        # (observed 2026-07-02: a warm-started MCTS run logged
        # "vocab grew" for every type already in the checkpoint).
        self._encoder.unit_type_to_id.clear()
        self._encoder.unit_type_to_id.update(ckpt["unit_type_to_id"])
        from wesnoth_ai.encoder import MAX_UNIT_TYPES, names_on_overflow_row
        shared = names_on_overflow_row(self._encoder.unit_type_to_id)
        if len(shared) > 1:
            self._logger.warning(
                f"{path}: {len(shared)} of its {len(self._encoder.unit_type_to_id)} unit "
                f"types share the overflow row of a {MAX_UNIT_TYPES}-row type embedding "
                f"(it was trained so and plays so): {', '.join(shared[:4])}, ...")
        # Faction vocab — present in checkpoints saved after faction
        # conditioning landed. Older checkpoints lack it; fall back to
        # the encoder's default-seeded vocab so names still resolve.
        if "faction_to_id" in ckpt:
            self._encoder.faction_to_id.clear()
            self._encoder.faction_to_id.update(ckpt["faction_to_id"])
        if "optimizer_state" in ckpt and not pre_c51:
            try:
                self._trainer.optimizer.load_state_dict(ckpt["optimizer_state"])
                from wesnoth_ai.train_perf import reassert_step_kernel
                reassert_step_kernel(self._trainer.optimizer)
                # Legacy checkpoints whose encoder tensors we padded
                # above carry old-shaped Adam moments; repair them or
                # the first step() crashes on the broadcast.
                from wesnoth_ai.encoder import repair_optimizer_state_shapes
                repair_optimizer_state_shapes(
                    self._trainer.optimizer, log=self._logger)
            except Exception as e:
                self._logger.warning(
                    f"Couldn't restore optimizer state: {e}. Training "
                    f"will re-accumulate momentum from scratch."
                )
        elif pre_c51:
            # Pre-C51 checkpoints carry AdamW exp_avg / exp_avg_sq
            # for the scalar value_head.2 ([1, d_model]); blindly
            # loading them into the C51 head's optimizer slot
            # ([K_ATOMS, d_model]) doesn't fail at load time but
            # crashes on the first optimizer.step()'s broadcast
            # (RuntimeError: output with shape [1, 128] doesn't
            # match the broadcast shape [51, 128]). Safer to skip
            # the whole optimizer state and let AdamW initialize
            # fresh momentum buffers at C51 shape. Cost: one warm-
            # up's worth of momentum lost; trivial vs the train
            # crash.
            self._logger.warning(
                "skipping optimizer-state restore on pre-C51 "
                "checkpoint (shape mismatch would crash AdamW "
                "on first step); momentum re-accumulates from "
                "scratch.")
        # Decision counter -- absent on pre-C.3 checkpoints (default 0).
        self._decision_step = int(ckpt.get("decision_step", 0))
        # Sync the inference snapshot to the freshly-loaded weights.
        # Without this, select_action would keep using whatever
        # initial-random weights _inference_model started with, and
        # the policy wouldn't reflect the loaded checkpoint until
        # after the FIRST train_step.
        self._snapshot_inference_weights()
        self._logger.info(
            f"Loaded checkpoint from {path} "
            f"(decision_step={self._decision_step})")

