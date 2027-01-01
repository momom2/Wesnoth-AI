"""Policy-and-value network for the Wesnoth AI.

Consumes an `EncodedState` (five token streams) and emits:

- **actor logits**: per possible actor token (unit, recruit, end_turn),
  a scalar "should I act as this".
- **target logits**: per actor × per hex, a pointer-network score —
  "given I'm acting as actor *a*, how much do I want to target hex *h*".
- **weapon logits**: per actor × per attack slot (MAX_ATTACKS=4).
  Meaningful only when actor is a unit and target contains an enemy.
  Not conditioned on target yet — a Phase 3.2 refinement.
- **value**: scalar state value (for policy-gradient baseline).

The sampler (action_sampler.py) consumes this to build an action dict.

Scale: Caves of the Basilisk is ~1700 hexes + ~30 units + ~14 recruits =
~1750 tokens. At d_model=128, 3 layers, 4 heads, one forward pass is
~50ms on the RX 6600 via DirectML (see memory/user_gpu_setup.md).

Phase 3.1 deliberately keeps this small. When training plateaus we
can grow d_model, add layers, add unit-attack/resistance features, and
condition the weapon head on the target. All changes localized here.

The output containers and the fixed vocabulary (ModelOutput,
PaddedOutput, TokenKind, ActorKind, UnitActionType, MAX_ATTACKS, the
value support) live in wesnoth_ai/model_output.py; the padded-stream
helpers in wesnoth_ai/padded_streams.py. Both are re-exported here.

The parity-memory recipe (docs/parity_memory_design_20260929.md, the
"Model interface" section lists the calls): `observation_parity` adds
the sighting stream's token kind and the belief head (one logit per hex
token); `memory_slots` adds the learned memory (wesnoth_ai/memory.py),
whose active slots enter the trunk as tokens and are written back after
it. Sightings and memory slots sit between the recruits and the global
token and are never actors or targets. With both off the network is
obs8's, parameter for parameter.
"""

from __future__ import annotations

import contextlib
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from wesnoth_ai.attention_distance import DISTANCE_ENTRIES, NO_PLACE_CODE, DistanceTerm, stream_places
from wesnoth_ai.encoder import EncodedState
from wesnoth_ai.hip_distance import hip_distance_applies, hip_distance_attention
from wesnoth_ai.memory import MemoryBatch, MemoryState, SlotMemory, stream_row_index
from wesnoth_ai.model_output import (
    MAX_ATTACKS, VALUE_N_ATOMS, VALUE_V_MAX, VALUE_V_MIN, ActorKind, ModelOutput,
    PaddedOutput, TokenKind, UnitActionType,
)
from wesnoth_ai.packed_trunk import (
    CompiledPackedTrunk, EmbeddedStreams, PackedEmbeddedIndex, PackedTrunkWeights, WindowHeadIndex,
    batch_counts,
    build_packed_layout, check_packed_trunk_supported, host_to_device,
    packed_attention, packed_trunk, padded_gather_index, varlen_attention_applies,
)
from wesnoth_ai.hip_elementwise import (
    hip_add_layer_norm, hip_add_layer_norm_applies, hip_bias_relu_, hip_elementwise_bias_applies,
)
from wesnoth_ai.hip_kernels import hip_varlen_applies, hip_varlen_attention, hip_varlen_bias_applies
from wesnoth_ai.material import MATERIAL_SCALE
from wesnoth_ai.profile_regions import region
from wesnoth_ai.padded_streams import (ExtraStreams, PaddedIndex, check_sighting_stream,
                                       extra_streams, material_batch, memory_batch, pad_encoded_places,
                                       pad_encoded_streams, pad_sighting_streams, padded_index,
                                       padded_trunk_index, random_padded_streams, stream_widths)
from wesnoth_ai.tables import Table, add_rows, look_up
from wesnoth_ai.trunk_modes import CompiledBlock, TrunkMode, check_trunk_mode_supported, run_trunk
from wesnoth_ai.turn_trunk import DrawnRows, TrunkWeights, linears_of, trunk_serves, turn_trunk, wants_gradient
from wesnoth_ai.turn_form import TurnHeadIndex, TurnIndex, turn_tokens
from wesnoth_ai.turn_rows import N_AGES
from wesnoth_ai.fp8_inference import Fp8TrunkWeights, check_fp8_inference_supported, make_fp8_trunk_layers
from wesnoth_ai.fp16_weights import RegionCasts, copy_block, linear_halves

__all__ = [
    "WesnothModel", "autocast_dtype",
    # Re-exports: importers and pickles address these through this module.
    "ModelOutput", "PaddedOutput", "TokenKind", "ActorKind", "UnitActionType",
    "MAX_ATTACKS", "VALUE_N_ATOMS", "VALUE_V_MIN", "VALUE_V_MAX", "random_padded_streams",
]


def autocast_dtype(model) -> torch.dtype:
    """The dtype of `model`'s inference autocast (its
    `infer_autocast_dtype`; bfloat16 for a model built before it existed)."""
    return getattr(model, "infer_autocast_dtype", torch.bfloat16)


def _check_packed_index(prebuilt: PackedEmbeddedIndex, sizes, sightings, mem) -> None:
    """A prebuilt packed index was built for this batch's per-row counts:
    its segments and memory rows are laid out row by row."""
    counts = batch_counts(sizes, sightings, mem.counts if mem is not None else None)
    if counts != prebuilt.counts:
        raise ValueError(f"a packed trunk index built for another batch: counts {prebuilt.counts}, "
                         f"the batch's {counts}")


class WesnothModel(nn.Module):
    """Transformer over all token streams + four heads."""

    def __init__(
        self,
        d_model:     int = 128,
        num_layers:  int = 3,
        num_heads:   int = 4,
        d_ff:        Union[int, Sequence[int]] = 256,        # every layer's hidden width, or one a layer (tools/narrow_network.py)
        # dropout=1e-4 (not 0) to disable PyTorch's TransformerEncoderLayer
        # "better-transformer" fast path. That path invokes the fused op
        # `_transformer_encoder_layer_fwd`, which is NOT implemented on
        # torch-directml — DML silently falls back to CPU and shuttles
        # every activation over PCI-e on each layer. Any dropout > 0 in
        # the layer's config gates the fast path off (see PyTorch
        # nn.TransformerEncoderLayer source); 1e-4 is effectively no
        # noise (expectation shift well under float32 precision) but
        # keeps every forward on the GPU.
        dropout:     float = 1e-4,
        max_attacks: int = MAX_ATTACKS,
        moves_left:  bool = False,
        gbc:         bool = False,
        value_material: bool = False,
        # The parity-memory recipe (module docstring): the sighting
        # stream and the belief head; the learned memory's slot count
        # (0 = none).
        observation_parity: bool = False,
        memory_slots: int = 0,
        # The weapon's score reads the target: the width of its pointer
        # (constants.WEAPON_TARGET_RANK), 0 for a network that scores a
        # weapon from the attacker's token alone.
        weapon_target: int = 0,
        # The attention's distance term (wesnoth_ai/attention_distance.py):
        # a learned number per head and hex distance, added to every pair's
        # attention score in every layer.
        attention_distance: bool = False,
        # A side's turn read as one sequence (wesnoth_ai/turn_form.py): how
        # far from a unit that changed the hexes are read again, 0 for a
        # network that reads each decision alone.
        turn_form: int = 0,
    ):
        super().__init__()
        self.d_model     = d_model
        self.max_attacks = max_attacks
        self.has_moves_left = bool(moves_left)
        self.has_gbc = bool(gbc)
        self.has_value_material = bool(value_material)
        self.observation_parity = bool(observation_parity)
        self.memory_slots = int(memory_slots)
        if self.memory_slots < 0:
            raise ValueError(f"memory_slots must be >= 0, got {memory_slots}")
        # GBC event-prediction heads (docs/archive/gbc_spec.md, value-head
        # repair role): built only when `gbc=True`, so the default
        # model is byte-identical. Params ride model.parameters()
        # (optimizer) and state_dict (checkpoint) automatically.
        if self.has_gbc:
            from wesnoth_ai.gbc import GBCHeads
            self.gbc_heads = GBCHeads(d_model)
        else:
            self.gbc_heads = None

        # Distinguish streams at attention time. The sighting and memory
        # rows exist only in a model that reads those streams, so obs8's
        # table keeps its shape.
        self.token_kind_embed = Table(
            TokenKind.COUNT_EXTENDED if self.extended_streams else TokenKind.COUNT, d_model)

        self.d_ff = int(d_ff) if isinstance(d_ff, int) else tuple(int(n) for n in d_ff)
        hidden = (self.d_ff,) * num_layers if isinstance(self.d_ff, int) else self.d_ff
        if len(hidden) != num_layers:
            raise ValueError(f"{num_layers} layers, and {len(hidden)} hidden widths: {hidden}")

        def layer_of(width: int) -> nn.TransformerEncoderLayer:
            return nn.TransformerEncoderLayer(
                d_model=d_model, nhead=num_heads,
                dim_feedforward=width, dropout=dropout,
                batch_first=True,
            )
        # enable_nested_tensor=False is required for CPU throughput with
        # src_key_padding_mask: PyTorch's nested-tensor path is a prototype
        # that's ~2× SLOWER than dense on CPU in 1.18-era torch. Our
        # padding is small (most samples in a batch are similar sizes),
        # so eating a bit of wasted compute on pad positions is much
        # cheaper than going through the nested path.
        self.encoder = nn.TransformerEncoder(
            layer_of(hidden[0]), num_layers=num_layers, enable_nested_tensor=False,
        )
        for i, width in enumerate(hidden):
            if width != hidden[0]:
                self.encoder.layers[i] = layer_of(width)
        # Packed varlen trunk for batched inference (docs/
        # gpu_forward_design_20260904.md section 5.3; wesnoth_ai/
        # packed_trunk.py). Off until measured on the box. When on, it
        # serves only the calls a varlen kernel can take (flash on CUDA,
        # bf16/fp16; the HIP kernel on ROCm, fp16; see
        # _packed_trunk_applies); every other call keeps the padded trunk.
        self.infer_packed_trunk = False
        # Whether the fused fp16 loop folds the linears' biases into its
        # kernels (_run_hip_fp16_trunk). Off by default since 2026-10-30:
        # the fold hung the RX 6600 through the policy-gradient tools'
        # Python-built layout (2026-10-29, training/metrics/pg_fp16_20261030),
        # its cause is not found, and a hang costs a reboot. The unfolded
        # loop is the one that served stage 1; the server's A/B measured the
        # fold within a +17% (training/metrics/pipelined_serve_20261029).
        # A caller that has checked its route sets it True.
        self.fold_biases = False
        # The dtype of the inference autocast that infer_autocast_bf16 (and
        # a caller's autocast_bf16) switches on: bfloat16, or float16 on a
        # GPU without bf16 matrix units (an RDNA2 card runs bf16 matmuls at
        # a fifth of fp16's rate, training/metrics/local_gpu_20261028; the
        # server's --infer-fp16). The bf16-only modes below stay off under
        # float16 (_bf16_inference).
        self.infer_autocast_dtype = torch.bfloat16
        # Compiled variant of the packed trunk (design note section 13;
        # packed_trunk.CompiledPackedTrunk): the layer loop as one
        # inductor graph over a native-dtype (bf16 on CUDA) copy of the
        # encoder's weights. Requires infer_packed_trunk. Set through
        # configure_packed_compile (backend, mode) or directly;
        # warmup_packed_compile compiles before serving;
        # packed_compile_active says whether compiled code serves.
        self.infer_compile_packed = False
        # Inference that reads the policy alone (a raw player at self-play
        # generation, tools/eval_inference_server.py --priors-only): the
        # heads skip the value, its distribution, the optional heads and the
        # belief head, whose outputs come back None. The policy heads run as
        # they do otherwise, so their outputs are the same bits. Ignored in
        # training mode.
        self.infer_priors_only = False
        # The trainer's trunk modes at inference (wesnoth_ai/trunk_modes.py),
        # under a bf16 autocast, over a bf16 copy of the weights
        # (_weight_copy): the residual stream in bf16, layer norms included,
        # without the autocast's float32 stream and its two casts per layer
        # (the server's --bf16-residual); the first feed-forward linear, its
        # bias and the ReLU in one cuBLASLt call (--fused-relu). Rounding
        # changes: the bf16 stream's outputs differ from the float32
        # stream's in their last bits, and the fused ReLU's on CUDA wherever
        # cuBLASLt takes another algorithm for the RELU_BIAS epilogue, so a
        # game played under either is another game. Ignored in training
        # mode and without a bf16 autocast.
        self.infer_bf16_residual = False
        self.infer_fused_relu = False
        # The packed trunk's linear layers on e4m3 operands over the bf16
        # residual stream (wesnoth_ai/fp8_inference.py; the server's
        # --fp8-inference): another rounding, for generation only. Under a
        # bf16 autocast in eval mode only; compiled with infer_compile_packed.
        self.infer_fp8 = False
        # Where a gradient is taken through packed_trunk over at least this
        # many tokens (0: always; None: never), recompute each layer's
        # forward in the backward pass (packed_trunk.packed_trunk): the same
        # arithmetic, one layer's activations held at a time. The whole-game
        # pass sets it (tools/pg_game_pass.py).
        self.recompute_layers_from: Optional[int] = None
        # Lets a gradient go back through the turn form's trunk over drawn rows (turn_trunk.DrawnRows); None: over every row.
        self.drawn_rows: Optional[DrawnRows] = None
        self._fp8_weights: Optional[Fp8TrunkWeights] = None
        self._fp8_compile: Optional[CompiledPackedTrunk] = None
        self._weights_version = 0        # bumped by load_state_dict; the copies follow it
        # The frozen weight copies by (linear dtype, norm dtype).
        self._weight_copies: Dict[Tuple[torch.dtype, torch.dtype], PackedTrunkWeights] = {}
        self._packed_compile: Optional[CompiledPackedTrunk] = None
        self._compiled_weights: Optional[PackedTrunkWeights] = None   # the copy the compiled loop last read
        self._trunk_casts: Optional[RegionCasts] = None    # an open autocast_with_copy block's float16 weights
        self._trunk_weights: Optional[TrunkWeights] = None  # the turn form's, laid out for its kernels (turn_layers)
        self._released_on: Optional[torch.device] = None   # where release_trunk_weights left the copy alone
        # The packed trunk's training variants (wesnoth_ai/trunk_modes.py),
        # set by the sequence trainer through set_trunk_mode; None runs
        # packed_trunk as before.
        self.trunk_mode: Optional[TrunkMode] = None
        self._trunk_block: Optional[CompiledBlock] = None

        # Heads.
        self.actor_head     = nn.Linear(d_model, 1)
        # Per-actor sub-type head. Reads each actor token's
        # contextualized embedding and predicts P(ATTACK / MOVE | actor).
        # Only meaningful for UNIT slots; for RECRUIT and END_TURN
        # the sampler ignores it (their action type is fixed by
        # actor kind). Old checkpoints lack this Linear and
        # initialize fresh under load_checkpoint(strict=False).
        self.type_head      = nn.Linear(d_model, UnitActionType.COUNT)
        # Pointer-network projections: query from actor, key from hex.
        self.target_q_proj  = nn.Linear(d_model, d_model, bias=False)
        self.target_k_proj  = nn.Linear(d_model, d_model, bias=False)
        self.weapon_head    = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, max_attacks),
        )
        # Distributional value head (C51-style categorical). Reads
        # the contextualized [CLS] global token (built specifically
        # to carry state-summary signal); earlier mean-pooled
        # variants diluted by 1700× over all token positions.
        #
        # The head outputs raw logits over K bins on fixed support
        # [V_MIN, V_MAX]; softmax in `forward` produces a probability
        # distribution Z(s). The scalar value the rest of the
        # codebase reads is `E[Z(s)]`. Cliffness — a free
        # heteroscedastic uncertainty estimate — is `std(Z(s))`.
        #
        # No `tanh`: the bin support is bounded by construction;
        # softmax can't put mass outside [V_MIN, V_MAX]. Categorical
        # CE in the trainer (vs. MSE on a tanh scalar) trains both
        # the distribution mean AND its spread — wider returns at a
        # state push the network toward a wider predicted
        # distribution.
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, VALUE_N_ATOMS),
        )
        # Bin support, registered as a buffer so it (a) saves with
        # the checkpoint and (b) moves with `.to(device)`.
        self.register_buffer(
            "_value_atoms",
            torch.linspace(VALUE_V_MIN, VALUE_V_MAX, VALUE_N_ATOMS),
        )
        # Optional moves-left head (Lc0-style): predicts the fraction
        # of the turn budget remaining from the global token, sigmoid-
        # bounded to (0, 1). Built only when `moves_left` is on, so
        # the default arch (and existing checkpoints) are unchanged.
        self.moves_left_head = (
            nn.Linear(d_model, 1) if self.has_moves_left else None)
        # Material as an input of the value head (2026-09-08 study,
        # docs/value_head_study_20260907.md): a zero-initialized
        # projection of the scalar added to the global context before
        # the head, so a model warm-started from a checkpoint without
        # it starts exactly at that checkpoint. Built only when
        # `value_material` is on; the policy heads never see it.
        self.material_proj = nn.Linear(1, d_model) if self.has_value_material else None
        if self.material_proj is not None:
            nn.init.zeros_(self.material_proj.weight)
            nn.init.zeros_(self.material_proj.bias)
        # The belief head (design "The belief head"): per hex token, the
        # logit that an enemy unit the side cannot see stands there.
        self.belief_head = nn.Linear(d_model, 1) if self.observation_parity else None
        # The learned memory (wesnoth_ai/memory.py). Built last, so the
        # parameters before it draw from the generator as without it.
        self.slot_memory = SlotMemory(d_model, self.memory_slots) if self.memory_slots else None
        # The weapon's score reads the target (docs/blindspot_audit_20261125.md,
        # gap 3; user ruling 2026-11-25). Without it a unit's weapon is
        # scored from its own token, the same whichever enemy it strikes:
        #     P(unit u attacks hex h with weapon w)
        #         = P(u) P(attack | u) P(h | u, attack) P(w | u)
        # With it the last factor is P(w | u, h): the per-unit score gains a
        # pointer's term, the form the target's own score has, one query per
        # weapon slot from the attacker's token against one key from the
        # target hex's token:
        #     weapon_head(u)[w] + q_w(u) . k(h) / sqrt(R)
        # The key's map starts at zero, so the term is zero and a network
        # given these two maps plays as its source does until they train.
        # Built after everything else, so the parameters before them draw
        # from the generator as without them.
        self.weapon_target = int(weapon_target)
        self.weapon_q_proj = self.weapon_k_proj = None
        if self.weapon_target:
            self.weapon_q_proj = nn.Linear(d_model, max_attacks * self.weapon_target)
            self.weapon_k_proj = nn.Linear(d_model, self.weapon_target, bias=False)
            nn.init.zeros_(self.weapon_k_proj.weight)
        # The attention's distance term (wesnoth_ai/attention_distance.py;
        # the user's choice of 2026-12-04): one table for every layer, zero
        # at the start, so the network begins as the one without it. Such a
        # network runs the packed trunk alone (`_packed_choice`).
        self.attention_distance = bool(attention_distance)
        self.register_parameter("distance_table", nn.Parameter(torch.zeros(num_heads, DISTANCE_ENTRIES))
                                if self.attention_distance else None)
        # A side's turn read as one sequence (wesnoth_ai/turn_form.py): the
        # vector a row takes by when it entered, zero at the start, so the
        # network begins as the one that reads each decision alone. Such a
        # network runs `forward_turns` and no other forward.
        self.turn_form = int(turn_form)
        self.turn_age_embed = Table(N_AGES, d_model) if self.turn_form else None
        if self.turn_form:
            nn.init.zeros_(self.turn_age_embed.weight)

    @property
    def extended_streams(self) -> bool:
        """The model reads the sighting or the memory stream."""
        return self.observation_parity or self.memory_slots > 0

    def initial_memory(self, k: int) -> torch.Tensor:
        """float32 [k, d]: a game-side's memory before its first decision,
        k in 0..memory_slots active slots (wesnoth_ai/memory.py)."""
        if self.slot_memory is None:
            raise ValueError("this model has no memory (memory_slots=0)")
        return self.slot_memory.initial_state(k)

    def _weapon_pointer(self, weapon_logits: torch.Tensor, actor_ctx: torch.Tensor, hex_ctx: torch.Tensor,
                        keys: Optional[torch.Tensor] = None):
        """(weapon_actor_logits, weapon_logits, weapon_q, weapon_k) of the
        outputs: for a network whose weapon score reads the target, the
        per-actor scores under their own name, None in `weapon_logits`'s
        place, the queries [B, A, W, R] and the keys [B, H, R]
        (model_output.weapon_logits_for); otherwise the scores as they
        are. `keys`: a turn-form network's, computed already."""
        if self.weapon_q_proj is None:
            return None, weapon_logits, None, None
        B, A = actor_ctx.shape[0], actor_ctx.shape[1]
        q = self.weapon_q_proj(actor_ctx).view(B, A, self.max_attacks, self.weapon_target)
        return weapon_logits, None, q, self.weapon_k_proj(hex_ctx) if keys is None else keys

    def _value_input(self, g: torch.Tensor, material: Optional[torch.Tensor]) -> torch.Tensor:
        """The value head's input: the global context, plus the
        material projection when the model carries one."""
        if self.material_proj is None:
            return g
        if material is None:
            raise ValueError("a value_material model needs EncodedState.material "
                             "(the packed embed and the server priors paths do "
                             "not carry it)")
        return g + self.material_proj(material.to(g.dtype) / MATERIAL_SCALE)

    def forward(self, encoded: "EncodedState",
                memory: Optional[object] = None) -> ModelOutput:
        """One state's outputs. `memory`: the side's memory state, float32
        [k, d], or a `MemoryState` (a player's: None state for the
        game-side's first decision), required by a model with memory
        slots; the output's `memory` is the state after this decision. A
        model reading the parity-memory streams runs the batched path with
        one sample."""
        if isinstance(memory, MemoryState):
            memory = self.initial_memory(memory.k) if memory.state is None else memory.state
        if self.extended_streams or self.attention_distance:
            states = None if memory is None else [memory]
            return self.forward_padded([encoded], memory=states).sample(0)
        if memory is not None:
            raise ValueError("memory state passed to a model without memory slots")
        # Opt-in bf16 inference autocast (2026-08-05 throughput
        # program; the 15M profile put forward at 53% of rollout at
        # 20.7ms/leaf batch-1). Set `model.infer_autocast_bf16 = True`
        # (CLI --infer-bf16) to run the trunk+heads in bf16 on CUDA;
        # OUTPUTS are cast back to float32 in _finalize_output so
        # numpy consumers (action_sampler) never see bf16. Inference
        # only: `self.training` forwards keep full fp32 -- the
        # trainer's loss math is untouched.
        if (getattr(self, "infer_autocast_bf16", False)
                and not self.training
                and encoded.hex_tokens.device.type == "cuda"):
            import dataclasses
            low = autocast_dtype(self)
            with torch.autocast("cuda", dtype=low):
                out = self._forward_impl(encoded)
            return dataclasses.replace(out, **{
                f.name: v.float()
                for f in dataclasses.fields(out)
                if isinstance((v := getattr(out, f.name)), torch.Tensor)
                and v.dtype == low})
        return self._forward_impl(encoded)

    def _forward_impl(self, encoded: "EncodedState") -> ModelOutput:
        device = encoded.hex_tokens.device
        d      = self.d_model

        H = encoded.hex_tokens.size(1)
        U = encoded.unit_tokens.size(1)
        R = encoded.recruit_tokens.size(1)

        # Apply token-kind embedding to each stream.
        def with_kind(tokens, kind):
            if tokens.size(1) == 0:
                return tokens
            kind_vec = self.token_kind_embed.weight[kind]  # [d]
            return tokens + kind_vec  # broadcast over seq & batch

        hex_in      = with_kind(encoded.hex_tokens,      TokenKind.HEX)
        unit_in     = with_kind(encoded.unit_tokens,     TokenKind.UNIT)
        recruit_in  = with_kind(encoded.recruit_tokens,  TokenKind.RECRUIT)
        global_in   = with_kind(encoded.global_token,    TokenKind.GLOBAL)
        end_turn_in = with_kind(encoded.end_turn_token,  TokenKind.END_TURN)

        # Concatenate. Order fixed: hex, unit, recruit, global, end_turn.
        x = torch.cat([hex_in, unit_in, recruit_in, global_in, end_turn_in], dim=1)
        x = self.encoder(x)  # [1, H+U+R+2, d]

        # Split contextualized embeddings back out.
        hex_ctx      = x[:, :H]
        unit_ctx     = x[:, H : H + U]
        recruit_ctx  = x[:, H + U : H + U + R]
        global_ctx   = x[:, H + U + R : H + U + R + 1]   # [1, 1, d]
        end_turn_ctx = x[:, H + U + R + 1 : H + U + R + 2]

        # Actor-slot tokens, same order used by actor_kind.
        actor_ctx = torch.cat([unit_ctx, recruit_ctx, end_turn_ctx], dim=1)
        # Shape: [1, A, d] where A = U + R + 1.

        actor_kind = torch.tensor(
            [ActorKind.UNIT] * U
            + [ActorKind.RECRUIT] * R
            + [ActorKind.END_TURN],
            device=device, dtype=torch.long,
        ).unsqueeze(0)  # [1, A]

        actor_logits = self.actor_head(actor_ctx).squeeze(-1)  # [1, A]

        # Per-actor sub-type logits (ATTACK / MOVE). Computed for ALL
        # actor slots; sampler / reforward consult only the UNIT
        # slots' values (R and END_TURN slots have meaningless type
        # logits). Shape [1, A, T].
        type_logits = self.type_head(actor_ctx)

        # Target logits: pointer attention from each actor to each hex.
        # For empty hex_ctx we emit a [1, A, 0] tensor gracefully.
        if H == 0:
            target_logits = torch.zeros(
                actor_ctx.size(0), actor_ctx.size(1), 0,
                device=device, dtype=actor_ctx.dtype,
            )
        else:
            q = self.target_q_proj(actor_ctx)      # [1, A, d]
            k = self.target_k_proj(hex_ctx)        # [1, H, d]
            target_logits = (q @ k.transpose(-1, -2)) / (d ** 0.5)  # [1, A, H]

        weapon_logits = self.weapon_head(actor_ctx)  # [1, A, max_attacks]
        weapon_actor_logits, weapon_logits, weapon_q, weapon_k = self._weapon_pointer(
            weapon_logits, actor_ctx, hex_ctx)

        # Distributional value head: read the contextualized global
        # token, emit K logits over the bin support, derive scalar
        # mean (`value`) and std (`cliffness`) from the resulting
        # distribution. Trainer uses `value_logits` directly for the
        # categorical-CE loss; rollout/MCTS read `value` and
        # `cliffness`.
        value_logits = self.value_head(
            self._value_input(global_ctx.squeeze(1), encoded.material))  # [B, K]
        value_probs  = F.softmax(value_logits, dim=-1)            # [B, K]
        atoms = self._value_atoms                                 # [K]
        value = (value_probs * atoms).sum(dim=-1, keepdim=True)   # [B, 1]
        var_v = ((value_probs * atoms.pow(2)).sum(dim=-1, keepdim=True)
                 - value.pow(2)).clamp_min(0)
        cliffness = var_v.sqrt()                                  # [B, 1]

        # The moves-left head reads a DETACHED global token (user
        # ruling 2026-09-01: telemetry-only — the head trains, the
        # trunk receives no gradient from it).
        moves_left = None
        if self.moves_left_head is not None:
            moves_left = torch.sigmoid(
                self.moves_left_head(
                    global_ctx.squeeze(1).detach()))              # [B, 1]

        # marginal_type_logits is now a lazy property on ModelOutput
        # (optimization #2) -- not computed here; the sole reader is a
        # test, and self-play/training never touch it.
        return ModelOutput(
            actor_logits=actor_logits,
            actor_kind=actor_kind,
            type_logits=type_logits,
            target_logits=target_logits,
            weapon_logits=weapon_logits,
            weapon_actor_logits=weapon_actor_logits, weapon_q=weapon_q, weapon_k=weapon_k,
            value=value,
            value_logits=value_logits,
            cliffness=cliffness,
            num_units=U,
            num_recruits=R,
            moves_left=moves_left,
            # GBC tap: references only, populated only when the gbc
            # heads exist (trainer loss path; eval models stay None).
            unit_ctx=unit_ctx if self.has_gbc else None,
            hex_ctx=hex_ctx if self.has_gbc else None,
            global_ctx=global_ctx if self.has_gbc else None,
        )

    # ------------------------------------------------------------------
    # Batched forward — one transformer pass for many states at once,
    # with NO per-sample kernel launches (2026-09-04 rewrite: the
    # per-sample cat/matmul loop of the old version cost ~10 launches
    # per leaf and capped the inference server near 600 leaves/s on a
    # 4090; docs/box_specs.md "Pipeline baseline"). Per-sample
    # ModelOutputs are VIEWS into batched tensors.
    # ------------------------------------------------------------------

    def forward_batch(self, encoded_list, autocast_bf16: Optional[bool] = None,
                      packed: Optional[bool] = None,
                      memory: Optional[Sequence[torch.Tensor]] = None):
        """Run one padded transformer forward over B encoded states.

        Returns a list of B per-sample ModelOutput objects with the
        EXACT shapes the single-sample path produces (views into the
        batched head outputs), so downstream code needs no changes.
        `autocast_bf16` overrides the model's `infer_autocast_bf16`
        for this call (the inference server's own switch); `packed`
        overrides the packed-trunk selection (see forward_streams);
        `memory` holds each sample's memory state (forward_streams).
        """
        B = len(encoded_list)
        if B == 0:
            return []
        if memory is not None and len(memory) != B:
            raise ValueError(f"{len(memory)} memory states for {B} samples")
        if memory is not None:
            # A player's `MemoryState` (None state: the game-side's first
            # decision) or the state itself, as `forward` takes them.
            memory = [m if not isinstance(m, MemoryState)
                      else self.initial_memory(m.k) if m.state is None else m.state
                      for m in memory]
        if B == 1 and autocast_bf16 is None and packed is None:
            return [self.forward(encoded_list[0], memory=None if memory is None else memory[0])]
        padded = self.forward_padded(encoded_list, autocast_bf16=autocast_bf16, packed=packed,
                                     memory=memory)
        return padded.samples()

    def forward_padded(self, encoded_list, autocast_bf16: Optional[bool] = None,
                       packed: Optional[bool] = None,
                       memory: Optional[Sequence[torch.Tensor]] = None) -> "PaddedOutput":
        """The batched computation behind forward_batch: every head is
        applied once to padded [B, ...] tensors; actor slots are laid
        out per sample in the canonical compact order (units |
        recruits | end_turn) by one gather, so a per-sample output is
        a view. Launch count is independent of B.

        Runs under the same bf16 autocast as `forward` when
        `infer_autocast_bf16` is set (2026-09-04: the batched path ran
        fp32 eager, 1.5 ms per 714-token sample on a 4090, flat from
        batch 4 to 64); outputs are cast back to float32."""
        device = encoded_list[0].hex_tokens.device
        use_bf16 = (getattr(self, "infer_autocast_bf16", False)
                    if autocast_bf16 is None else bool(autocast_bf16))
        if use_bf16 and not self.training and device.type == "cuda":
            with torch.autocast("cuda", dtype=autocast_dtype(self)):
                out = self._forward_padded_impl(encoded_list, packed, memory)
            return out.float32()
        return self._forward_padded_impl(encoded_list, packed, memory)

    def _forward_padded_impl(self, encoded_list, packed: Optional[bool] = None,
                             memory: Optional[Sequence[torch.Tensor]] = None) -> "PaddedOutput":
        sighting, counts = pad_sighting_streams(encoded_list, self.d_model)
        places = pad_encoded_places(encoded_list) if self.attention_distance else None
        return self.forward_streams(*pad_encoded_streams(encoded_list, self.d_model),
                                    packed=packed, material=material_batch(encoded_list),
                                    sighting_batch=sighting, sighting_counts=counts,
                                    memory=memory, places=places)

    def forward_streams(self, hex_batch, unit_batch, recruit_batch, global_batch,
                        end_turn_batch, sizes, packed: Optional[bool] = None,
                        material: Optional[torch.Tensor] = None, *,
                        sighting_batch: Optional[torch.Tensor] = None,
                        sighting_counts: Optional[Sequence[int]] = None,
                        memory: Optional[Sequence[torch.Tensor]] = None,
                        index: Optional[PaddedIndex] = None,
                        places: Optional[torch.Tensor] = None) -> "PaddedOutput":
        """Batched forward over already-padded streams ([B, L_max, d]
        each, WITHOUT token-kind embeddings) and per-sample sizes
        (U_b, R_b, H_b). The inference server feeds this straight from
        encoder.encode_from_raw_padded; forward_padded feeds it from
        EncodedStates. Same bf16 policy as forward_padded when called
        through it; callers that come here directly autocast themselves.

        `packed`: None selects the packed trunk where `infer_packed_trunk`
        and the flash varlen kernel apply (_packed_trunk_applies); True
        forces the packed code path (per-segment SDPA off the kernel's
        domain, for tests); False forces the padded trunk.

        The parity-memory streams: `sighting_batch` [B, S_max, d] with
        `sighting_counts` (required with `observation_parity`), and
        `memory`, each sample's state, float32 [k_b, d] (required with
        memory slots). The output then carries `belief_logits` and the
        new states in `memory`.

        `index`: the padded trunk's index arrays already on the device
        (`trunk_index`); built here otherwise.

        `places`: for a network with the distance term, the codes of the
        hex, unit, recruit and sighting slots, int32 [B, H_max + U_max +
        R_max + S_max] (padded_streams.pad_encoded_places)."""
        if self.infer_compile_packed and not self.infer_packed_trunk:
            raise ValueError("infer_compile_packed requires infer_packed_trunk")
        extras = extra_streams(self, len(sizes), hex_batch.device, sighting_batch,
                               sighting_counts, memory)
        if self._packed_choice(packed, hex_batch):
            if index is not None:
                raise ValueError("a padded trunk index reached the packed trunk")
            return self._forward_streams_packed(hex_batch, unit_batch, recruit_batch,
                                                global_batch, end_turn_batch, sizes,
                                                material=material, extras=extras, places=places)
        d = self.d_model
        device = hex_batch.device
        U_max, R_max, H_max = unit_batch.size(1), recruit_batch.size(1), hex_batch.size(1)
        S_max, K_max = (extras.S_max, extras.K_max) if extras is not None else (0, 0)
        kk = self.token_kind_embed.weight
        if H_max:
            hex_batch = hex_batch + kk[TokenKind.HEX]
        if U_max:
            unit_batch = unit_batch + kk[TokenKind.UNIT]
        if R_max:
            recruit_batch = recruit_batch + kk[TokenKind.RECRUIT]
        global_batch = global_batch + kk[TokenKind.GLOBAL]
        end_turn_batch = end_turn_batch + kk[TokenKind.END_TURN]
        blocks = [hex_batch, unit_batch, recruit_batch]
        if S_max:
            blocks.append(extras.sighting + kk[TokenKind.SIGHTING])
        if K_max:
            blocks.append(self.slot_memory.tokens(extras.memory) + kk[TokenKind.MEMORY])
        x = torch.cat(blocks + [global_batch, end_turn_batch], dim=1)

        # Key-padding mask and the compact actor gather index, built
        # host-side in numpy (padded_streams.padded_trunk_index) and
        # moved once, or given already on the device.
        if index is None:
            pad_np, idx_np, kind_np = padded_trunk_index(
                sizes, H_max, U_max, R_max,
                sightings=extras.sighting_counts if extras is not None else None, S_max=S_max,
                memory=extras.memory_counts if extras is not None else None, K_max=K_max)
            pad_mask = torch.from_numpy(pad_np).to(device)
            actor_idx = torch.from_numpy(idx_np).to(device)
            actor_kind = torch.from_numpy(kind_np)          # stays on CPU
        else:
            index.check((H_max, U_max, R_max, S_max, K_max),
                        batch_counts(sizes, extras.sighting_counts if extras is not None else None,
                                     extras.memory_counts if extras is not None else None))
            pad_mask, actor_idx, actor_kind = index.pad_mask, index.actor, index.actor_kind

        x = self.encoder(x, src_key_padding_mask=pad_mask)   # [B, seq_len, d]
        o = H_max + U_max + R_max + S_max + K_max           # the global token's slot
        hex_ctx = x[:, :H_max]
        global_ctx = x[:, o:o + 1]                           # [B, 1, d]
        actor_ctx = torch.gather(x, 1, actor_idx.unsqueeze(-1).expand(-1, -1, d))  # [B, A_max, d]
        new_memory = None
        if extras is not None and extras.memory is not None:
            new_memory = self.slot_memory.write(x[:, o - K_max:o], extras.memory)
        return self._heads(actor_ctx, hex_ctx, global_ctx, actor_kind, sizes,
                           unit_ctx=x[:, H_max:H_max + U_max] if self.has_gbc else None,
                           material=material, memory_padded=new_memory,
                           memory_counts=extras.memory_counts if extras is not None else None)

    def _packed_trunk_applies(self, x: torch.Tensor) -> bool:
        """The packed trunk serves a call when it is switched on, the
        model is in eval mode, and the in-projections will produce a
        dtype a varlen kernel takes on the device: bf16/fp16 inputs, or
        fp32 inputs under a bf16/fp16 autocast (torch.is_autocast_enabled
        takes the device type: torch 2.5.1 torch/csrc/autograd/init.cpp
        :559-580), flash on CUDA and the HIP kernel on ROCm (fp16).
        Everything else keeps the padded trunk."""
        if not (getattr(self, "infer_packed_trunk", False) and not self.training
                and x.device.type == "cuda"):
            return False
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        head_dim = self.d_model // self.encoder.layers[0].self_attn.num_heads
        return varlen_attention_applies(x.device, dtype, head_dim)

    def _packed_choice(self, packed: Optional[bool], x: torch.Tensor) -> bool:
        """The trunk of a forward_streams or forward_embedded call: the
        caller's choice, and for none the packed trunk where it applies. A
        network with the distance term runs the packed trunk alone: the
        padded trunk's attention carries no such term. A turn-form network
        reads whole turns (`forward_turns`), never a decision alone."""
        if self.turn_form:
            raise ValueError("a turn-form network reads a side's turn as one sequence: forward_turns")
        if self.attention_distance:
            if packed is False:
                raise NotImplementedError("a network with the distance term runs the packed trunk; the "
                                          "padded trunk's attention carries no such term")
            return True
        return self._packed_trunk_applies(x) if packed is None else bool(packed)

    def _forward_streams_packed(self, hex_batch, unit_batch, recruit_batch, global_batch,
                                end_turn_batch, sizes,
                                material: Optional[torch.Tensor] = None,
                                extras: Optional[ExtraStreams] = None,
                                places: Optional[torch.Tensor] = None) -> "PaddedOutput":
        """forward_streams on the packed layout (design note section 5.3;
        the index arrays follow section 4.3). One gather packs the real
        tokens of the padded streams into [total, d] and one embedding
        lookup adds the token kinds; _packed_trunk_heads does the rest.
        Every index array is built host-side and shipped in one pinned
        non-blocking copy: nothing here synchronizes with the host."""
        d = self.d_model
        B = len(sizes)
        H_max, U_max, R_max = hex_batch.size(1), unit_batch.size(1), recruit_batch.size(1)
        S_max, K_max = (extras.S_max, extras.K_max) if extras is not None else (0, 0)
        layout = build_packed_layout(
            sizes, H_max, U_max, R_max, TokenKind, ActorKind,
            sightings=extras.sighting_counts if extras is not None else None,
            memory=extras.memory_counts if extras is not None else None,
            S_max=S_max, K_max=K_max)
        index = layout.to_device(hex_batch.device)
        blocks = [hex_batch, unit_batch, recruit_batch]
        if S_max:
            blocks.append(extras.sighting)
        if K_max:
            blocks.append(self.slot_memory.tokens(extras.memory))
        L = H_max + U_max + R_max + S_max + K_max + 2
        padded = torch.cat(blocks + [global_batch, end_turn_batch], dim=1).reshape(B * L, d)
        x = look_up(padded, index.src) + self.token_kind_embed(index.kind)   # [total, d]
        distance = None
        if self.attention_distance:
            if places is None or tuple(places.shape) != (B, L - K_max - 2):
                raise ValueError("a network with the distance term needs the codes of its hex, unit, "
                                 "recruit and sighting slots (EncodedState.places; forward_streams' `places`)")
            nowhere = places.new_full((B, K_max + 2), NO_PLACE_CODE)     # the memory, global and end_turn slots
            distance = DistanceTerm(self.distance_table,
                                    torch.cat([places, nowhere], dim=1).reshape(B * L).index_select(0, index.src))
        return self._packed_trunk_heads(x, index, layout, sizes, H_max, U_max, R_max,
                                        material=material, extras=extras, distance=distance)

    def forward_embedded(self, streams: EmbeddedStreams,
                         packed: Optional[bool] = None,
                         material: Optional[torch.Tensor] = None,
                         memory: Optional[Sequence[torch.Tensor]] = None,
                         index=None) -> "PaddedOutput":
        """Batched forward over stream-ordered token embeddings
        (encoder.encode_from_raw_embedded; the server's packed-embed
        path and the imitation trainer's). With the packed trunk, one
        gather orders the rows into the packed layout (the memory rows
        inserted before the globals) and no padded tensor is built at
        all. With the padded trunk, one gather lays them out as the
        padded streams (zeros at the pads, as pad_sequence fills them)
        and forward_streams runs unchanged. Same PaddedOutput as
        forward_streams on the same streams; `packed`, `material` and
        `memory` as in forward_streams, the sighting counts from
        `streams`. `index`: the batch's `trunk_index` for this trunk,
        already on the device (a caller that runs the forward twice builds
        it once); built here otherwise."""
        if self.infer_compile_packed and not self.infer_packed_trunk:
            raise ValueError("infer_compile_packed requires infer_packed_trunk")
        tokens, sizes = streams.tokens, streams.sizes
        sight_counts = streams.sighting_counts
        B, d = len(sizes), self.d_model
        H_max, U_max, R_max, S_max, _ = stream_widths(sizes, sight_counts)
        check_sighting_stream(self, sight_counts, B)
        if self._packed_choice(packed, tokens):
            if index is not None and not isinstance(index, PackedEmbeddedIndex):
                raise ValueError("a padded trunk index reached the packed trunk")
            return self._forward_embedded_packed(streams, H_max, U_max, R_max, S_max,
                                                 material, memory, prebuilt=index)
        if index is not None and not isinstance(index, PaddedIndex):
            raise ValueError("a packed trunk index reached the padded trunk")
        L = H_max + U_max + R_max + S_max + 2
        if index is None:
            idx = host_to_device(padded_gather_index(sizes, H_max, U_max, R_max,
                                                     sightings=sight_counts, S_max=S_max),
                                 tokens.device)
        else:
            idx = index.gather
        rows = look_up(torch.cat([tokens, tokens.new_zeros(1, d)]), idx).view(B, L, d)
        o = H_max + U_max + R_max
        g = o + S_max                                        # the global token's slot
        return self.forward_streams(rows[:, :H_max], rows[:, H_max:H_max + U_max],
                                    rows[:, H_max + U_max:o], rows[:, g:g + 1], rows[:, g + 1:],
                                    sizes, packed=False, material=material,
                                    sighting_batch=rows[:, o:g] if sight_counts is not None else None,
                                    sighting_counts=sight_counts, memory=memory, index=index)

    def trunk_index(self, sizes, sighting_counts: Optional[Sequence[int]],
                    memory_counts: Optional[Sequence[int]], device: torch.device,
                    packed: bool):
        """The index arrays of a forward_embedded call on a batch of these
        sizes (U_b, R_b, H_b), sighting counts and memory slot counts (None
        for a stream the model does not read), on `device`, built host-side
        and copied without a host synchronization: a `PaddedIndex` for the
        padded trunk, a `PackedEmbeddedIndex` for the packed one."""
        if not packed:
            return padded_index(sizes, sightings=sighting_counts, memory=memory_counts, device=device)
        H_max, U_max, R_max, S_max, K_max = stream_widths(sizes, sighting_counts, memory_counts)
        layout = build_packed_layout(sizes, H_max, U_max, R_max, TokenKind, ActorKind,
                                     source="streams", sightings=sighting_counts,
                                     memory=memory_counts, S_max=S_max, K_max=K_max)
        rows = (host_to_device(stream_row_index(memory_counts, K_max), device)
                if memory_counts is not None and K_max else None)
        return PackedEmbeddedIndex(layout=layout, index=layout.to_device(device), memory_rows=rows,
                                   counts=batch_counts(sizes, sighting_counts, memory_counts))

    def _forward_embedded_packed(self, streams: EmbeddedStreams, H_max: int, U_max: int,
                                 R_max: int, S_max: int, material, memory,
                                 prebuilt: Optional[PackedEmbeddedIndex] = None) -> "PaddedOutput":
        """forward_embedded on the packed trunk: the memory tokens join the
        stream rows before the globals, one gather orders every row into
        the packed layout."""
        tokens, sizes = streams.tokens, streams.sizes
        mem = memory_batch(self, memory, len(sizes), tokens.device)
        n_before_globals = sum(u + r + h for u, r, h in sizes) + sum(streams.sighting_counts or ())
        if prebuilt is not None:
            _check_packed_index(prebuilt, sizes, streams.sighting_counts, mem)
        with region("order"):
            if mem is not None and mem.K_max:
                rows = None if prebuilt is None else prebuilt.memory_rows
                tokens = torch.cat([tokens[:n_before_globals], self.slot_memory.stream_rows(mem, rows),
                                    tokens[n_before_globals:]])
        if prebuilt is None:
            layout = build_packed_layout(sizes, H_max, U_max, R_max, TokenKind, ActorKind,
                                         source="streams", sightings=streams.sighting_counts,
                                         memory=mem.counts if mem is not None else None,
                                         S_max=S_max, K_max=mem.K_max if mem is not None else 0)
            index = layout.to_device(tokens.device)
        else:
            layout, index = prebuilt.layout, prebuilt.index
        distance = None
        with region("order"):
            x = look_up(tokens, index.src) + self.token_kind_embed(index.kind)
            if self.attention_distance:
                if streams.positions is None:
                    raise ValueError("a network with the distance term needs the staged batch's position "
                                     "fields (EmbeddedStreams.positions, as GameStateEncoder.embed_staged sets)")
                places = stream_places(streams.positions, sizes, streams.sighting_counts, tokens.shape[0])
                distance = DistanceTerm(self.distance_table, places.index_select(0, index.src))
        extras = (ExtraStreams(sighting=None, sighting_counts=streams.sighting_counts, memory=mem)
                  if streams.sighting_counts is not None or mem is not None else None)
        return self._packed_trunk_heads(x, index, layout, sizes, H_max, U_max, R_max,
                                        material=material, extras=extras, distance=distance)

    def _packed_trunk_heads(self, x, index, layout, sizes, H_max, U_max, R_max,
                            material: Optional[torch.Tensor] = None,
                            extras: Optional[ExtraStreams] = None,
                            distance: Optional[DistanceTerm] = None) -> "PaddedOutput":
        """The trunk on packed tokens x [total, d] (token kinds added),
        then the heads on the actor / hex / global (and unit, for GBC)
        contexts laid out in the padded shapes by index_select, so the
        heads and PaddedOutput are the padded path's; the memory write
        on the memory slots' outputs."""
        if not getattr(self, "_packed_trunk_checked", False):
            check_packed_trunk_supported(self.encoder)
            self._packed_trunk_checked = True
        d = self.d_model
        B = len(sizes)
        A_max = U_max + R_max + 1
        if self.infer_compile_packed and self.training:
            raise ValueError("the compiled packed trunk (infer_compile_packed) serves inference only: its "
                             "attention op has no backward and its weights are a frozen copy")
        if self.attention_distance and distance is None:
            raise ValueError("a network with the distance term reaches its trunk with the term (the tokens' "
                             "places): this caller built none")
        with region("trunk"):
            x = (self._inference_layers(x, index) if distance is None
                 else self._distance_layers(x, index, distance))
        with region("gather"):
            actor_ctx = x.index_select(0, index.actor).view(B, A_max, d)
            hex_ctx = x.index_select(0, index.hex).view(B, H_max, d)
            global_ctx = x.index_select(0, index.glob).view(B, 1, d)
            unit_ctx = x.index_select(0, index.unit).view(B, U_max, d) if self.has_gbc else None
        new_memory = None
        if extras is not None and extras.memory is not None:
            with region("memory_write"):
                h_memory = x.index_select(0, index.memory).view(B, extras.K_max, d)
                new_memory = self.slot_memory.write(h_memory, extras.memory)
        with region("heads"):
            return self._heads(actor_ctx, hex_ctx, global_ctx, torch.from_numpy(layout.actor_kind),
                               sizes, unit_ctx, material=material, memory_padded=new_memory,
                               memory_counts=extras.memory_counts if extras is not None else None)

    def packed_step_trunk(self, before: Sequence[torch.Tensor], after: Sequence[torch.Tensor],
                          memory: MemoryBatch, index: PackedEmbeddedIndex
                          ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """One time step of the window-batched sequence trainer
        (tools/sequence_window_batched.py): the packed trunk on the step's
        stream tokens, `before` the memory (hex, unit, recruit and sighting
        rows) and `after` it (the globals and the end_turn row), with the
        memory's tokens between them, and the memory's write. Returns the
        trunk's output [total, d] in the packed layout of `index` and the new
        memory [B, K_max, d]; the heads run later, over a window's outputs
        (`window_heads`)."""
        if not getattr(self, "_packed_trunk_checked", False):
            check_packed_trunk_supported(self.encoder)
            self._packed_trunk_checked = True
        if self.infer_compile_packed or self.has_gbc or self.attention_distance:
            raise ValueError("the window-batched trunk runs the eager packed trunk of a model without GBC heads "
                             "and without the distance term")
        rows = [self.slot_memory.stream_rows(memory, index.memory_rows)] if memory.K_max else []
        tokens = torch.cat(list(before) + rows + list(after))
        x = look_up(tokens, index.index.src) + self.token_kind_embed(index.index.kind)
        x = self._packed_layers(x, index.index)
        new_memory = None
        if memory.K_max:
            h_memory = x.index_select(0, index.index.memory).view(len(memory.counts), memory.K_max, self.d_model)
            new_memory = self.slot_memory.write(h_memory, memory)
        return x, new_memory

    def set_trunk_mode(self, mode: Optional[TrunkMode]) -> None:
        """The packed trunk's training variants from here on (None or an
        inactive mode: packed_trunk as before); a compiled mode builds its
        CompiledBlock, which compiles at its first call."""
        if mode is not None and mode.active:
            if self.attention_distance:
                raise NotImplementedError("the packed trunk's training variants carry no distance term")
            check_packed_trunk_supported(self.encoder)
            check_trunk_mode_supported(self.encoder, mode)
        self.trunk_mode = mode if mode is not None and mode.active else None
        self._trunk_block = (CompiledBlock(mode.compile_backend)
                             if self.trunk_mode is not None and mode.compile_backend is not None else None)

    def trunk_block_stats(self) -> Optional[dict]:
        return None if self._trunk_block is None else self._trunk_block.stats()

    def _packed_layers(self, x: torch.Tensor, index) -> torch.Tensor:
        """The packed trunk's layers on x [total, d]: packed_trunk, or its
        training variant when one is set (set_trunk_mode)."""
        if self.trunk_mode is None:
            return packed_trunk(self.encoder, x, index, **self._trunk_options())
        return run_trunk(self.encoder, x, index, self.trunk_mode, self._trunk_block)

    def _trunk_options(self) -> dict:
        """packed_trunk's `recompute_layers_from`, and the float16 weights
        of an `autocast_with_copy` block or of a server that holds no
        others, each named only where it is set: the call is the plain one
        everywhere else."""
        options = {} if self.recompute_layers_from is None else {"recompute_layers_from": self.recompute_layers_from}
        casts = self._trunk_casts if self._released_on is None else self._served_half
        if casts is not None:
            options["casts"] = casts
        return options

    def _inference_layers(self, x: torch.Tensor, index) -> torch.Tensor:
        """The packed trunk's layers on x [total, d] for _packed_trunk_heads:
        the fp8 loop or the inference trunk modes where they apply, the
        compiled loop with infer_compile_packed, the fused fp16 loop on a
        ROCm GPU, _packed_layers otherwise."""
        if self.infer_fp8 and self._bf16_inference(x):
            return self._run_fp8_trunk(x, index)
        if not self.infer_compile_packed and self._hip_fp16_inference(x):
            return self._run_hip_fp16_trunk(x, index)
        mode = self._inference_trunk_mode(x)
        if mode is not None:
            return self._run_inference_trunk_mode(x, index, mode)
        if self.infer_compile_packed:
            return self._run_compiled_packed_trunk(x, index)
        return self._packed_layers(x, index)

    def _distance_layers(self, x: torch.Tensor, index, distance: DistanceTerm) -> torch.Tensor:
        """`_inference_layers` of a network with the distance term: the
        fused fp16 loop on a ROCm GPU where the distance kernel serves,
        packed_trunk otherwise. The other trunks (the fp8 loop, the bf16
        trunk modes, the compiled loop, the training variants) carry no such
        term and are refused."""
        if (self.infer_fp8 or self.infer_compile_packed or self.infer_bf16_residual or self.infer_fused_relu
                or self.trunk_mode is not None):
            raise NotImplementedError("a network with the distance term runs packed_trunk or the fused fp16 "
                                      "loop: not the fp8 loop, the bf16 trunk modes, the compiled loop or a "
                                      "training trunk mode")
        head_dim = self.d_model // self.encoder.layers[0].self_attn.num_heads
        # The fused loop has no backward: a gradient wanted by the table alone takes packed_trunk too.
        table_grad = torch.is_grad_enabled() and self.distance_table.requires_grad
        if (not table_grad and self._hip_fp16_inference(x)
                and hip_distance_applies(x.device, torch.float16, head_dim)):
            return self._run_hip_fp16_trunk(x, index, distance)
        return packed_trunk(self.encoder, x, index, distance, **self._trunk_options())

    def window_heads(self, x: torch.Tensor, index: WindowHeadIndex) -> "PaddedOutput":
        """The heads over a window's trunk outputs `x` (each time step's
        `packed_step_trunk` output, concatenated): every row of every step
        laid out at the window's widths (`packed_trunk.window_head_index`),
        the padded slots pointing at their row's end_turn token as in one
        batch's layout."""
        d = self.d_model
        n = len(index.sizes)
        actor_ctx = x.index_select(0, index.actor).view(n, index.A_max, d)
        hex_ctx = x.index_select(0, index.hex).view(n, index.H_max, d)
        global_ctx = x.index_select(0, index.glob).view(n, 1, d)
        return self._heads(actor_ctx, hex_ctx, global_ctx, index.actor_kind, index.sizes, None)

    def turn_heads(self, x: torch.Tensor, index: "TurnHeadIndex",
                   reads: Optional[torch.Tensor] = None) -> "PaddedOutput":
        """The heads of a turn-form network over the trunk's outputs `x` of
        the rows that enter with each decision, a decision's in a row.
        `reads` [n, H_max, width]: what turn_form.hex_reads gives of each
        decision's hexes in force, a player's. None for whole turns, whose hex
        rows are all in `x`: the outputs then hold their keys by row
        (PaddedOutput.hex_row)."""
        d, n = self.d_model, len(index.sizes)
        actor_ctx = x.index_select(0, index.actor).view(n, index.A_max, d)
        global_ctx = x.index_select(0, index.glob).view(n, 1, d)
        by_row = None if reads is not None else (x.index_select(0, index.hex_at), index.hex_row.view(n, index.H_max))
        return self._heads(actor_ctx, None, global_ctx, index.actor_kind, index.sizes, None, reads=reads, by_row=by_row)

    def turn_layers(self, x: torch.Tensor, index, distance: Optional[DistanceTerm]) -> torch.Tensor:
        """The trunk's layers on the rows of turns, or on a player's new
        rows: under the float16 autocast by the trunk's own kernels where
        they serve (wesnoth_ai/turn_trunk.py), packed_trunk everywhere
        else."""
        kind, backward = x.device.type, wants_gradient(self.encoder, x, distance)
        if (torch.is_autocast_enabled(kind) and torch.get_autocast_dtype(kind) == torch.float16
                and trunk_serves(self.encoder, x.device, distance is not None, backward)):
            return turn_trunk(self.encoder, x, index, distance, self._kernels_weights(x.device, backward), packed_attention,
                              self.recompute_layers_from, self.drawn_rows)
        return packed_trunk(self.encoder, x, index, distance, **self._trunk_options())

    def _kernels_weights(self, device: torch.device, backward: bool) -> TrunkWeights:
        """The trunk's weights laid out for its kernels, made again where the
        weight version or any parameter of the encoder moved."""
        w = self._trunk_weights
        if w is None or not w.holds(self.encoder, device, self._weights_version, backward):
            self._trunk_weights = None                       # the old ones leave the card first
            w = self._trunk_weights = TrunkWeights(self.encoder, device, self._weights_version, backward)
        return w

    def _runs_by_kernels(self, device: torch.device, backward: bool) -> bool:
        """Whether `turn_layers` runs this network's trunk by its own
        kernels under the float16 autocast on `device`."""
        return bool(self.turn_form) and trunk_serves(self.encoder, device, self.attention_distance, backward)

    def forward_turns(self, streams: EmbeddedStreams, index: TurnIndex,
                      memory: MemoryBatch) -> Tuple["PaddedOutput", Optional[torch.Tensor]]:
        """A turn-form network's forward over whole turns
        (wesnoth_ai/turn_form.py): every decision's outputs, in the turns'
        order, and the memory each turn writes [turns, slots, d] (None for
        an index without the closing block). `streams`: the turns' new rows
        embedded (turn_rows.TurnRows.raws, staged turn after turn);
        `memory`: what each turn reads."""
        x = self._turn_trunk(streams, index, memory)
        written = None
        if index.closing is not None:
            with region("memory_write"):
                h = x.index_select(0, index.closing).view(len(memory.counts), memory.K_max, self.d_model)
                written = self.slot_memory.write(h, memory)
        with region("heads"):
            return self.turn_heads(x, index.heads), written

    def turn_values(self, streams: EmbeddedStreams, index: TurnIndex, memory: MemoryBatch,
                    units: Optional[Tuple[nn.Module, torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        """The value head's logits [decisions, atoms] over whole turns, and
        nothing else of `forward_turns`: a critic's forward (tools/critic.py).
        `units`: a layer from a row to the atoms, rows, and whose decision's
        each one is; what the layer makes of them is added up into theirs."""
        x = self._turn_trunk(streams, index, memory)
        with region("heads"):
            word = self.value_head(self._value_input(x.index_select(0, index.heads.glob), None))
            if units is None:
                return word
            layer, rows, of = units
            with torch.autocast(x.device.type, enabled=False):
                return word.float() + add_rows(layer(x.index_select(0, rows).float()), of, len(word))

    def _turn_trunk(self, streams: EmbeddedStreams, index: TurnIndex, memory: MemoryBatch) -> torch.Tensor:
        """The trunk's outputs of the turns' rows, in the turns' order."""
        if not self.turn_form:
            raise ValueError("this network reads each decision alone: forward_embedded")
        if not getattr(self, "_packed_trunk_checked", False):
            check_packed_trunk_supported(self.encoder)
            self._packed_trunk_checked = True
        with region("order"):
            x, distance = turn_tokens(self, streams, index, memory)
        with region("trunk"):
            return self.turn_layers(x, index, distance)

    # ------------------------------------------------------------------
    # Compiled packed trunk (design note section 13)
    # ------------------------------------------------------------------

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Every weight publication goes through here (the policy's
        inference snapshot, checkpoint loads); the version tells the
        compiled packed trunk to refresh its native-dtype copy."""
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._weights_version += 1
        return result

    def weights_changed(self) -> None:
        """The parameters were written in place, not through load_state_dict
        (tools/pg_eval.py's moved copies): the frozen weight copies of the
        packed trunks refresh at their next use. A deep copy carries the
        source's copies, so without this a moved copy's fused fp16 loop
        would serve the source's weights."""
        self._weights_version += 1

    def configure_packed_compile(self, *, backend="inductor",
                                 mode: Optional[str] = None) -> CompiledPackedTrunk:
        """Turns infer_compile_packed on with these torch.compile options
        (mode None is inductor's default, no CUDA graphs;
        "max-autotune-no-cudagraphs" adds the GEMM templates)."""
        if not self.infer_packed_trunk:
            raise ValueError("infer_compile_packed requires infer_packed_trunk")
        check_packed_trunk_supported(self.encoder)
        layer = self.encoder.layers[0]
        self._packed_compile = CompiledPackedTrunk(layer.activation, layer.norm1.eps,
                                                   backend=backend, mode=mode)
        self._weight_copies.clear()
        self._compiled_weights = None
        self._fp8_compile = None             # rebuilt from these options at its first call
        self.infer_compile_packed = True
        return self._packed_compile

    def warmup_packed_compile(self, shapes=None) -> dict:
        """Compiles the packed trunk on synthetic batches before serving.
        `shapes`: (B, hexes, units, recruits) per batch; the defaults
        bracket production on CUDA (under the server's bf16 autocast)
        and stay small on CPU. Returns packed_compile_stats()."""
        if self._packed_compile is None:
            self.configure_packed_compile()
        device = self._value_atoms.device
        cuda = device.type == "cuda"
        if shapes is None:
            shapes = ((16, 1300, 30, 7), (8, 700, 2, 0)) if cuda else ((4, 40, 3, 2), (2, 25, 2, 0))
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
            for B, H, U, R in shapes:
                sizes = [(max(1, U - b % 3), max(0, R - b % 2), max(1, H - 7 * b))
                         for b in range(B)]
                self.forward_streams(*random_padded_streams(sizes, self.d_model, device),
                                     packed=True, **self._warmup_extras(B, device))
        return self.packed_compile_stats()

    def _warmup_extras(self, B: int, device: torch.device) -> dict:
        """forward_streams' parity-memory arguments for a warmup batch: a
        few sightings, and every slot active."""
        kw = {}
        if self.observation_parity:
            kw["sighting_counts"] = [b % 3 for b in range(B)]
            kw["sighting_batch"] = torch.randn(B, 2, self.d_model, device=device)
        if self.slot_memory is not None:
            kw["memory"] = [self.initial_memory(self.memory_slots).detach() for _ in range(B)]
        return kw

    @property
    def packed_compile_active(self) -> bool:
        return self._packed_compile is not None and self._packed_compile.active

    def packed_compile_stats(self) -> dict:
        """The compiled loop's stats: the fp8 loop's under infer_fp8."""
        if self.infer_fp8:
            if self._fp8_compile is None:
                return {"active": False, "fp8": True}
            return {**self._fp8_compile.stats(), "fp8": True, "weights_dtype": "float8_e4m3fn"}
        if self._packed_compile is None:
            return {"active": False}
        stats = self._packed_compile.stats()
        w = self._compiled_weights
        stats["weights_dtype"] = str(w.dtype).replace("torch.", "") if w is not None else None
        return stats

    def _bf16_inference(self, x: torch.Tensor) -> bool:
        """Eval mode under a bf16 autocast on x's device: where the
        inference trunk switches apply."""
        dev = x.device.type
        return (not self.training and torch.is_autocast_enabled(dev)
                and torch.get_autocast_dtype(dev) == torch.bfloat16)

    def _hip_fp16_inference(self, x: torch.Tensor) -> bool:
        """Eval mode under an fp16 autocast on a GPU the HIP kernels serve at
        this width (wesnoth_ai/hip_kernels.py: a ROCm build), with affine
        layer norms, and no gradient wanted (the fused loop has no backward
        and reads a frozen copy of the weights; a pass that differentiates
        an eval-mode forward, tools/pg_pass.py, takes packed_trunk): where
        _run_hip_fp16_trunk applies."""
        if self.training or x.device.type != "cuda" or not torch.is_autocast_enabled("cuda") \
                or torch.get_autocast_dtype("cuda") != torch.float16:
            return False
        if torch.is_grad_enabled() and (x.requires_grad
                                        or any(p.requires_grad for p in self.encoder.parameters())):
            return False
        norms = [n for layer in self.encoder.layers for n in (layer.norm1, layer.norm2)]
        if any(n.weight is None or n.bias is None for n in norms):
            return False
        head_dim = self.d_model // self.encoder.layers[0].self_attn.num_heads
        return (hip_add_layer_norm_applies(x.device, self.d_model)
                and hip_varlen_applies(x.device, torch.float16, head_dim))

    def _run_hip_fp16_trunk(self, x: torch.Tensor, index,
                            distance: Optional[DistanceTerm] = None) -> torch.Tensor:
        """The packed trunk's layers in the fp16 autocast's numerics on fused
        kernels: the linears on an fp16 copy of the weights (the autocast
        casts the same values every call), the attention by the HIP varlen
        kernel, and each residual add with its layer norm and the result's
        fp16 rounding (the next linear's input) in one kernel, the residual
        stream in float32 as under the autocast. Per layer of a 48-leaf
        batch on the RX 6600 the add, norm and cast took 0.97 ms unfused and
        0.52 fused (2026-10-28).

        The linears run without their biases, each added by the kernel that
        reads the output (ROCm's addmm adds a bias in a pass of its own,
        training/metrics/hip_bias_fold_20261029/README.md): the
        in-projection's as the attention loads q, k and v, the
        out-projection's and the second feed-forward linear's in the add and
        norm, and the first feed-forward linear's in one bias and ReLU pass
        where the activation is a ReLU. Where the attention's bias variant
        or the row-wise kernels' bias variants are not served, the linears
        take their biases as before. Returns float32 rows.

        `distance`: the distance term of a network that has one. Its kernel
        has no bias variant, so the linears then take their biases."""
        w = self._weight_copy(torch.float16, torch.float32, x.device)
        total = x.shape[0]
        fold = (distance is None and getattr(self, "fold_biases", False)
                and hip_varlen_bias_applies(x.device, w.layers[0][0].shape[2])
                and hip_elementwise_bias_applies(x.device, self.d_model))
        with torch.autocast("cuda", enabled=False):
            h32 = x.float()
            h16 = h32.half()
            for layer, (qkv_w, qkv_b, out_w, out_b, ln1_w, ln1_b, ff1_w, ff1_b, ff2_w, ff2_b,
                        ln2_w, ln2_b) in zip(self.encoder.layers, w.layers):
                _, heads, head_dim, E = qkv_w.shape
                qkv = F.linear(h16, qkv_w.view(3 * E, E),
                               None if fold or qkv_b is None else qkv_b.view(3 * E))
                q, k, v = qkv.view(total, 3, heads, head_dim).unbind(1)
                if distance is not None:
                    ctx = hip_distance_attention(q, k, v, index.cu_seqlens, index.max_len, distance)
                else:
                    ctx = hip_varlen_attention(q, k, v, index.cu_seqlens, index.max_len,
                                               bias=qkv_b if fold else None)
                sa = F.linear(ctx.view(total, E), out_w, None if fold else out_b)
                h32, h16 = hip_add_layer_norm(h32, sa, ln1_w, ln1_b, layer.norm1.eps,
                                              y_bias=out_b if fold else None)
                if (fold and ff1_b is not None and ff1_w.shape[0] % 8 == 0
                        and (layer.activation is F.relu or isinstance(layer.activation, nn.ReLU))):
                    a = hip_bias_relu_(F.linear(h16, ff1_w), ff1_b)
                else:
                    a = layer.activation(F.linear(h16, ff1_w, ff1_b))
                ff = F.linear(a, ff2_w, None if fold else ff2_b)
                h32, h16 = hip_add_layer_norm(h32, ff, ln2_w, ln2_b, layer.norm2.eps,
                                              y_bias=ff2_b if fold else None)
            if w.final_norm is not None:
                h32 = F.layer_norm(h32, (h32.shape[-1],), w.final_norm[0], w.final_norm[1],
                                   self.encoder.norm.eps)
        return h32

    def _inference_trunk_mode(self, x: torch.Tensor) -> Optional[TrunkMode]:
        """infer_bf16_residual and infer_fused_relu as a trainer's trunk mode,
        or None where they do not apply: both off, training mode, or no
        bf16 autocast."""
        if not (self.infer_bf16_residual or self.infer_fused_relu) or not self._bf16_inference(x):
            return None
        return TrunkMode(bf16_residual=self.infer_bf16_residual, fused_relu=self.infer_fused_relu)

    def fp8_weights(self, device: torch.device) -> Fp8TrunkWeights:
        """The fp8 loop's weight copy (wesnoth_ai/fp8_inference.py): built on
        first use and for a new device, refreshed in place when the weight
        version moved."""
        w = self._fp8_weights
        if w is None or w.device != device:
            check_fp8_inference_supported(self.encoder, device)
            w = self._fp8_weights = Fp8TrunkWeights.build(self.encoder, device, self._weights_version)
        elif w.version != self._weights_version:
            w.refresh(self.encoder, self._weights_version)
        return w

    def _run_fp8_trunk(self, x: torch.Tensor, index) -> torch.Tensor:
        """The fp8 layer loop on the bf16 stream, eager, or compiled with
        infer_compile_packed (its own CompiledPackedTrunk, of the bf16
        loop's backend and mode). Returns bf16 rows; the heads read them
        under the caller's autocast."""
        w = self.fp8_weights(x.device)
        with torch.autocast(x.device.type, enabled=False):
            x = x.to(torch.bfloat16)
            if not self.infer_compile_packed:
                eps = self.encoder.layers[0].norm1.eps
                return make_fp8_trunk_layers(eps)(x, index.cu_seqlens, index.max_len, w.layers, w.final_norm)
            if self._fp8_compile is None:
                if self._packed_compile is None:
                    self.configure_packed_compile()
                layer = self.encoder.layers[0]
                self._fp8_compile = CompiledPackedTrunk(
                    layer.activation, layer.norm1.eps, backend=self._packed_compile.backend,
                    mode=self._packed_compile.mode, loop=make_fp8_trunk_layers(layer.norm1.eps))
            return self._fp8_compile.run(x, index, w)

    def _run_inference_trunk_mode(self, x: torch.Tensor, index, mode: TrunkMode) -> torch.Tensor:
        """`mode` over the bf16 weight copy, its layer norms in the residual
        stream's dtype: run_trunk eager, or the compiled loop with
        infer_compile_packed for the bf16 stream (inductor fuses the ReLU
        itself, so the fused ReLU is not compiled). Returns rows in the
        residual stream's dtype; the heads read them under the caller's
        autocast, the memory's write in float32."""
        stream = torch.bfloat16 if mode.bf16_residual else torch.float32
        w = self._weight_copy(torch.bfloat16, stream, x.device)
        if not self.infer_compile_packed:
            return run_trunk(self.encoder, x, index, mode, weights=w)
        if mode.fused_relu:
            raise ValueError("infer_fused_relu is an eager call: the compiled loop fuses the ReLU itself")
        with torch.autocast(x.device.type, enabled=False):
            return self._run_compiled(x.to(torch.bfloat16), index, w)

    def _run_compiled_packed_trunk(self, x, index):
        """The compiled loop over the native-dtype weight copy: the
        autocast dtype where one is active (bf16 on the server), the
        input's otherwise (fp32 on CPU), the layer norms in float32."""
        dev = x.device.type
        dtype = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else x.dtype
        return self._run_compiled(x, index, self._weight_copy(dtype, torch.float32, x.device))

    def _run_compiled(self, x: torch.Tensor, index, w: PackedTrunkWeights) -> torch.Tensor:
        if self._packed_compile is None:
            self.configure_packed_compile()
        self._compiled_weights = w
        return self._packed_compile.run(x, index, w)

    def _weight_copy(self, dtype: torch.dtype, norm_dtype: torch.dtype,
                     device: torch.device) -> PackedTrunkWeights:
        """The frozen copy of the trunk's weights, linears in `dtype` and
        layer norms in `norm_dtype`: built on first use and for a new
        device, refreshed in place when the weight version moved."""
        key = (dtype, norm_dtype)
        w = self._weight_copies.get(key)
        if w is None or w.device != device:
            w = self._weight_copies[key] = PackedTrunkWeights.build(
                self.encoder, dtype, device, self._weights_version, norm_dtype=norm_dtype)
        elif w.version != self._weights_version:
            w.refresh(self.encoder, self._weights_version)
        return w

    @contextlib.contextmanager
    def keeping_head_inputs(self, sink: List[dict]):
        """Within the block, each call of the heads appends its arguments to
        `sink`, whichever trunk produced them, so `heads_from` can run
        another network's heads on this trunk's rows: networks that differ
        in their heads' parameters alone share one trunk (tools/pg_eval.py)."""
        previous, self._head_sink = getattr(self, "_head_sink", None), sink
        try:
            yield sink
        finally:
            self._head_sink = previous

    @contextlib.contextmanager
    def autocast_with_copy(self, device_type: str, dtype: Optional[torch.dtype], enabled: bool):
        """torch.autocast(device_type, dtype, enabled). In a float16 block
        where that gives autocast's values and gradient to the bit
        (wesnoth_ai/fp16_weights.py, `reads_copy`), the packed trunk's
        linears read their float16 weights from the frozen copy the fused
        fp16 loop reads (`_weight_copy`) instead of casting their
        parameters; the gradient lands in the parameters' `.grad`. A trunk
        that runs by its own kernels (`turn_layers`) reads neither."""
        if (enabled and dtype == torch.float16
                and self._runs_by_kernels(self._weights_device(), torch.is_grad_enabled())):
            with torch.autocast(device_type, dtype=dtype):
                yield
            return
        with copy_block(device_type, dtype, enabled, self.encoder, self._fresh_fp16_copy) as casts:
            previous = self._trunk_casts
            if casts is not None:
                self._trunk_casts = casts
            try:
                yield
            finally:
                self._trunk_casts = previous

    def _fresh_fp16_copy(self) -> PackedTrunkWeights:
        """The float16 copy `autocast_with_copy` reads, made again first
        where the weight version or any parameter of the encoder moved since
        it was made: an in-place write nobody announced is seen too. After
        release_trunk_weights it stays where that left it."""
        w = self._weight_copy(torch.float16, torch.float32, self._weights_device())
        if not w.holds(self.encoder):
            w.refresh(self.encoder, self._weights_version)
        return w

    def _weights_device(self) -> torch.device:
        """Where the trunk's weights are read: the encoder's device, also
        after release_trunk_weights."""
        return next(self.encoder.parameters()).device if self._released_on is None else self._released_on

    def release_trunk_weights(self, device: torch.device) -> None:
        """For a process that only serves, on the packed trunk under the
        float16 autocast (tools/eval_inference_server.py): moves the float32
        weights of the trunk's linears off `device`. Every forward then reads
        their float16 copy: the fused fp16 loop as before, packed_trunk in
        place of the autocast's casts, whose values the copy has to the bit;
        or the trunk's kernels their own layout of them (`turn_layers`).
        For the larger network that is 577 MB of the 610 its weights take
        (MB of 2**20 bytes, as Windows' count is read). A forward outside
        that autocast or on the padded trunk fails afterwards: its weights
        have another dtype or are on another device than its input."""
        self._released_on = torch.zeros(0, device=device).device      # with its index, as a batch's tensors name it
        if self._runs_by_kernels(self._released_on, backward=False):
            self._kernels_weights(self._released_on, backward=False)
        else:
            self._weight_copy(torch.float16, torch.float32, self._released_on)
        for p in (p for layer in self.encoder.layers for pair in linears_of(layer) for p in pair if p is not None):
            p.data = p.data.cpu()
        torch.cuda.empty_cache()

    def _served_half(self, p: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """packed_trunk's `casts` after release_trunk_weights: a linear's
        weight or bias in the float16 copy. It carries no gradient."""
        if torch.is_grad_enabled():
            raise RuntimeError("a network whose float32 weights were released only serves: no gradient")
        copy = self._weight_copy(torch.float16, torch.float32, self._released_on)
        return None if p is None else linear_halves(self.encoder, copy)[id(p)][1]

    def heads_from(self, inputs: dict) -> "PaddedOutput":
        """This network's heads on arguments `keeping_head_inputs` kept."""
        return self._heads(**inputs)

    def value_rows(self, inputs: dict) -> torch.Tensor:
        """The rows [B, d] that the value head reads, from arguments
        `keeping_head_inputs` kept: the trunk's global row, detached."""
        return self._value_input(inputs["global_ctx"].detach().squeeze(1), inputs["material"])

    def value_logits_detached(self, inputs: dict) -> torch.Tensor:
        """The value head's logits [B, K] on `value_rows`: a loss on them
        trains the value head (and the material projection) and nothing
        below it (tools/pg_game_pass.py)."""
        return self.value_head(self.value_rows(inputs))

    def _heads(self, actor_ctx, hex_ctx, global_ctx, actor_kind, sizes,
               unit_ctx, material: Optional[torch.Tensor] = None,
               memory_padded: Optional[torch.Tensor] = None,
               memory_counts: Optional[List[int]] = None,
               reads: Optional[torch.Tensor] = None,
               by_row: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> "PaddedOutput":
        """The four heads on contextualized actor [B, A_max, d], hex
        [B, H_max, d] and global [B, 1, d] rows, whichever trunk produced
        them; the belief head on the hex rows when the model has one.
        The new memory states ride along. `reads` or `by_row`, the hex rows
        [rows, d] and each hex's row in force [B, H_max]: a turn-form
        network's (`turn_heads`), in `hex_ctx`'s place (None there)."""
        sink = getattr(self, "_head_sink", None)
        if sink is not None:
            sink.append(dict(actor_ctx=actor_ctx, hex_ctx=hex_ctx, global_ctx=global_ctx, actor_kind=actor_kind,
                             sizes=sizes, unit_ctx=unit_ctx, material=material, memory_padded=memory_padded,
                             memory_counts=memory_counts))
        d = self.d_model
        device, dtype = actor_ctx.device, actor_ctx.dtype
        B, A_max, _ = actor_ctx.shape
        H_max = (by_row[1] if by_row is not None else hex_ctx if reads is None else reads).size(1)
        actor_logits = self.actor_head(actor_ctx).squeeze(-1)           # [B, A_max]
        type_logits = self.type_head(actor_ctx)                          # [B, A_max, T]
        weapon_logits = self.weapon_head(actor_ctx)                      # [B, A_max, W]
        keys, rows = None, {}
        if by_row is not None:
            target_logits, (hexes, hex_row) = None, by_row
            rows = dict(hex_row=hex_row, target_q=self.target_q_proj(actor_ctx), target_k=self.target_k_proj(hexes))
            keys = None if self.weapon_k_proj is None else self.weapon_k_proj(hexes)
        elif H_max == 0:
            target_logits = torch.zeros(B, A_max, 0, device=device, dtype=dtype)
        else:
            q = self.target_q_proj(actor_ctx)                            # [B, A_max, d]
            if reads is None:
                k = self.target_k_proj(hex_ctx)                          # [B, H_max, d]
            else:
                k, keys = torch.split(reads, [d, reads.shape[2] - d], dim=2)
            target_logits = torch.bmm(q, k.transpose(1, 2)) / (d ** 0.5)  # [B, A_max, H_max]
        weapon_actor_logits, weapon_logits, weapon_q, weapon_k = self._weapon_pointer(
            weapon_logits, actor_ctx, hex_ctx, keys)

        if self.infer_priors_only and not self.training:
            value_logits = value = cliffness = moves_left = belief_logits = None
        else:
            g = global_ctx.squeeze(1)
            value_logits = self.value_head(self._value_input(g, material))   # [B, K]
            value_probs = F.softmax(value_logits, dim=-1)
            atoms = self._value_atoms
            value = (value_probs * atoms).sum(dim=-1, keepdim=True)          # [B, 1]
            var_v = ((value_probs * atoms.pow(2)).sum(dim=-1, keepdim=True)
                     - value.pow(2)).clamp_min(0)
            cliffness = var_v.sqrt()
            moves_left = (torch.sigmoid(self.moves_left_head(g.detach()))
                          if self.moves_left_head is not None else None)
            belief_logits = (self.belief_head(hex_ctx).squeeze(-1)             # [B, H_max]
                             if self.belief_head is not None and hex_ctx is not None else None)
        return PaddedOutput(
            actor_logits=actor_logits, actor_kind=actor_kind, type_logits=type_logits,
            target_logits=target_logits, weapon_logits=weapon_logits, value=value,
            value_logits=value_logits, cliffness=cliffness, moves_left=moves_left,
            weapon_actor_logits=weapon_actor_logits, weapon_q=weapon_q, weapon_k=weapon_k,
            sizes=[tuple(s) for s in sizes],
            unit_ctx=unit_ctx,
            hex_ctx=hex_ctx if self.has_gbc else None,
            global_ctx=global_ctx if self.has_gbc else None,
            belief_logits=belief_logits, memory_padded=memory_padded,
            memory_counts=None if memory_counts is None else list(memory_counts), **rows)
