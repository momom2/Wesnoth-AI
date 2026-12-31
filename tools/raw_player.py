"""Raw-policy player with a joint sampling temperature (no search).

The legacy raw player (`TransformerPolicy.select_action`) samples the
factored chain actor -> type -> target -> weapon at temperature 1,
i.e. from the policy's full distribution over every legal action.
This player enumerates every legal action with its joint prior (the
same `enumerate_legal_actions_with_priors` search reads) and picks

    p(a) proportional to prior(a) ** (1 / temperature)   if temperature > 0
    a = argmax prior(a)                                   if temperature = 0

At temperature 1 it equals the legacy player in distribution (chain
rule). It exists for the raw-argmax control: every eval before
2026-09-04 compared search (argmax of visits after 30 decisions)
against the SAMPLED raw policy, so "search improves the seed" was
never separated from "argmax beats sampling".

Before the choice, the end_turn offset shifts end_turn's logit
(`shift_end_turn_prior`).

With `log_decisions`, each decision is logged (tools/decision_log.py):
the sampled action, the network's raw law over the legal list (before
the temperature and the offset) and the value head's reading;
`pop_decision_log` hands a finished game's entries to the caller, who
records them. Logging reads the law only: the choices and the random
draws are the same with it on or off. With `log_memories` too, the
memory each logged decision read is kept beside its entry
(`pop_memory_log`, tools/memory_log.py). With `log_beside`, that many
more actions are drawn from the raw law at each logged decision, with a
generator of their own, and stand in its entry: none of them is played.

Result provenance: `tools/eval_procedure.procedure_of` tags this
player "raw:t<temperature>"; the legacy sampler stays "raw".
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from tools.decision_log import compact_columns, decision_entry, drawn_beside, finish_log, value_of
from tools.memory_log import memory_row
from wesnoth_ai.action_sampler import enumerate_legal_actions_with_priors
from wesnoth_ai.memory import MemoryState
from wesnoth_ai.stage_timing import stage


def shift_end_turn_prior(priors: np.ndarray, is_end: np.ndarray, offset: float) -> np.ndarray:
    """The joint priors after adding `offset` to the end_turn ACTOR
    logit, exactly: end_turn's prior is its actor mass p, and the other
    actors' masses scale by one common factor under a softmax, so
    p' = sigmoid(logit(p) + offset) and every non-end prior scales by
    (1 - p') / (1 - p). The attribution arm of the actor-level test
    (docs/training_signal_panel_20260905.md, test 1): the same nudge the
    mini-category gate applies on the server, applied on the client to
    whatever priors it was given."""
    if not offset or not is_end.any():
        return priors
    out = np.array(priors, dtype=np.float64, copy=True)
    p_end = float(out[is_end].sum())
    if p_end <= 0.0 or p_end >= 1.0:
        return out
    logit = np.log(p_end) - np.log1p(-p_end) + float(offset)
    p_new = 1.0 / (1.0 + np.exp(-logit))
    out[is_end] *= p_new / p_end
    out[~is_end] *= (1.0 - p_new) / (1.0 - p_end)
    return out


def pick_index(priors: np.ndarray, temperature: float,
               rng: np.random.Generator) -> int:
    """Index of the chosen action: argmax at temperature 0, else a
    draw proportional to prior ** (1 / temperature)."""
    if temperature <= 0.0:
        return int(priors.argmax())
    logp = np.log(np.maximum(priors, 1e-300)) / temperature
    logp -= logp.max()
    p = np.exp(logp)
    p /= p.sum()
    return int(rng.choice(len(priors), p=p))


def model_memory_slots(base) -> Optional[int]:
    """The memory slots of the model a policy base runs: 0 for a model
    without a memory, None when it does not say (a served model whose
    transport carries no hello)."""
    model = getattr(base, "_inference_model", None)
    slots = getattr(model, "memory_slots", None)
    return None if slots is None else int(slots or 0)


class RawPolicyPlayer:
    """Same duck type the eval loop drives (`_PolicyPair`):
    select_action / drop_pending / drop_last_pending. Records no
    training targets; logs its decisions when asked (`log_decisions`)."""

    trainable = False
    # It reads the state only while it decides and keeps nothing of it,
    # so a game loop hands it the simulator's own view instead of a
    # snapshot (`eval_players._decision_state`).
    reads_state_only = True

    def __init__(self, base, temperature: float,
                 seed: Optional[int] = None, forbid_end_turn: bool = False,
                 compact_selection: bool = True,
                 end_turn_offset: float = 0.0, memory_slots: Optional[int] = None,
                 log_decisions: bool = False, log_memories: bool = False, log_beside: int = 0):
        if temperature < 0.0:
            raise ValueError("temperature must be >= 0 (0 = argmax)")
        self._base = base
        self.temperature = float(temperature)
        self._rng = np.random.default_rng(seed)
        # end_turn is one legal action among the others of the joint
        # argmax or sample; `end_turn_offset` shifts its actor logit
        # before the choice (shift_end_turn_prior).
        self.end_turn_offset = float(end_turn_offset)
        # The continue-edit proposer of tools/turn_gap.py: keep acting
        # while any non-end action is legal (end_turn only when nothing
        # else is).
        self.forbid_end_turn = bool(forbid_end_turn)
        # Behind a shared inference server the model output carries the
        # legal actions as compact arrays (server-side priors); picking
        # on those and materializing one action skips building every
        # LegalActionPrior, a quarter of the worker's Python per
        # decision (2026-09-11 worker profile). Same choice, same rng
        # draws (tests/test_server_priors.py); False forces the list.
        self.compact_selection = bool(compact_selection)
        # A model with a memory (docs/parity_memory_design_20260929.md,
        # "Serving and play"): the active slots this player reads and
        # writes, and each side's state per game, from the side's previous
        # decision to its next (a bounced recruit decided again is one more
        # decision). None: a model without a memory.
        model_slots = model_memory_slots(base)
        if memory_slots is None and model_slots:
            raise ValueError(f"the model carries a memory of {model_slots} slots: name the slots this "
                             f"player uses (memory_slots=0 plays it without its memory)")
        self.memory_slots = None if memory_slots is None else int(memory_slots)
        self._memories: Dict[Tuple[str, int], object] = {}
        # Per game, the last decision's (side key, memory before it).
        self._undo: Dict[str, Tuple[Tuple[str, int], object]] = {}
        # Per game, the decision log's entries so far (tools/decision_log.py).
        self.log_decisions = bool(log_decisions)
        self._decision_logs: Dict[str, List[dict]] = {}
        # Per game and side, the memory each of these entries read.
        self.log_memories = bool(log_memories)
        if self.log_memories and not (self.log_decisions and self.memory_slots):
            raise ValueError("log_memories keeps the memory of each logged decision: it needs log_decisions "
                             "and a player with a memory")
        self._memory_logs: Dict[str, Dict[int, List[np.ndarray]]] = {}
        self.log_beside = int(log_beside)
        if self.log_beside and not self.log_decisions:
            raise ValueError("log_beside draws at each logged decision: it needs log_decisions")
        self._beside_rng = np.random.default_rng(None if seed is None else [int(seed), 1])

    def _select_compact(self, compact, encoded) -> Tuple[Dict, Optional[int]]:
        """(the choice on the compact arrays, its index in them; None when
        nothing is legal)."""
        from wesnoth_ai.server_priors import KIND_END_TURN, compact_action
        n = len(compact.prior)
        if n == 0:
            return {"type": "end_turn"}, None
        idx = np.arange(n)
        if self.forbid_end_turn:
            acting = idx[compact.kind != KIND_END_TURN]
            if len(acting):
                idx = acting
        priors = np.asarray(compact.prior, dtype=np.float64)[idx]
        pick = int(idx[self._choose(priors, np.asarray(compact.kind)[idx] == KIND_END_TURN)])
        return compact_action(compact, pick, encoded), pick

    def _choose(self, priors: np.ndarray, is_end: np.ndarray) -> int:
        """The index chosen among `priors` at the player's temperature,
        after the end_turn offset."""
        priors = shift_end_turn_prior(priors, is_end, self.end_turn_offset)
        return pick_index(priors, self.temperature, self._rng)

    def select_action(self, game_state, *, game_label: str = "default",
                      sim=None) -> Dict:
        base = self._base
        # The inference model is read per call: elo_eval_game swaps a
        # forward-counting proxy onto the base before play.
        with base._lock:
            base._decision_step += 1
        with torch.no_grad():
            encoded = base._inference_encoder.encode(game_state)
            output = self._forward(base, encoded, game_label, game_state)
            compact = getattr(output, "legal_compact", None)
            if compact is not None and self.compact_selection:
                with stage("select"):
                    action, pick = self._select_compact(compact, encoded)
                if pick is not None and self.log_decisions:
                    self._log(game_label, game_state, sim, output, {
                        "actor": compact.actor, "kind": compact.kind, "target": compact.target,
                        "weapon": compact.weapon, "prior": compact.prior}, pick)
                return action
            legal = enumerate_legal_actions_with_priors(encoded, output, game_state)
        if not legal:
            return {"type": "end_turn"}
        idx = np.arange(len(legal))
        if self.forbid_end_turn:
            acting = [i for i, la in enumerate(legal) if la.action.get("type") != "end_turn"]
            idx = np.array(acting) if acting else idx
        priors = np.array([legal[i].prior for i in idx], dtype=np.float64)
        is_end = np.array([legal[i].action.get("type") == "end_turn" for i in idx])
        pick = int(idx[self._choose(priors, is_end)])
        if self.log_decisions:
            self._log(game_label, game_state, sim, output, compact_columns(legal), pick)
        return legal[pick].action

    def _log(self, game_label: str, game_state, sim, output, arrays: Dict, pick: int) -> None:
        """The decision's entry into the game's log: the legal list as
        compact arrays (actor, kind, target, weapon, prior), the index
        chosen in it, and the command count the decision starts at."""
        if sim is None:
            raise ValueError("a logged decision needs the simulator: its entry names the command it emits")
        entry = decision_entry(side=int(game_state.global_info.current_side),
                               at=len(sim.command_history), actor=arrays["actor"],
                               kind=arrays["kind"], target=arrays["target"], weapon=arrays["weapon"],
                               prior=arrays["prior"], pick=pick, value=value_of(output))
        if self.log_beside:
            entry["beside"] = drawn_beside(pick=pick, times=self.log_beside, rng=self._beside_rng, **{
                k: arrays[k] for k in ("actor", "kind", "target", "weapon", "prior")})
        self._decision_logs.setdefault(game_label, []).append(entry)
        if self.log_memories:
            self._log_memory(game_label, output)

    def last_value(self, game_label: str) -> float:
        """The value head's reading at the last decision logged for the
        game, in the deciding side's frame; NaN before one."""
        logged = self._decision_logs.get(game_label)
        return logged[-1]["v"] if logged else float("nan")

    def _log_memory(self, game_label: str, output) -> None:
        """The memory the decision just logged read."""
        (_, side), read = self._undo[game_label]
        self._memory_logs.setdefault(game_label, {}).setdefault(side, []).append(memory_row(read, output.memory))

    def pop_decision_log(self, game_label: str, n_commands: int) -> List[dict]:
        """The decisions of game `game_label`, which ended with
        `n_commands` commands, in the order they were made and with
        `cmd` and `refused` final (`decision_log.finish_log`), handed
        over once; `decision_log.merge_logs` joins the players' logs."""
        return finish_log(self._decision_logs.pop(game_label, []), n_commands)

    def pop_memory_log(self, game_label: str) -> Dict[int, np.ndarray]:
        """Per side this player decided for in game `game_label`, what each
        entry of its decision log read of its memory, in the log's order
        (tools/memory_log.py), handed over once."""
        return {side: np.stack(rows) for side, rows in self._memory_logs.pop(game_label, {}).items()}

    def _forward(self, base, encoded, game_label: str, game_state):
        """The model's output, the side's memory read and written when the
        model has one."""
        if self.memory_slots is None:
            return base._inference_model(encoded)
        key = (game_label, int(game_state.global_info.current_side))
        output = base._inference_model(encoded, memory=MemoryState(self.memory_slots,
                                                                   self._memories.get(key)))
        if output.memory is None:
            raise RuntimeError("a player with a memory got no memory back from its model")
        self._undo[game_label] = (key, self._memories.get(key))
        self._memories[key] = output.memory
        return output

    def advance_memory(self, game_state, *, game_label: str = "default") -> None:
        """The side to move's memory read and written at a decision this
        player does not choose (a corpus game's history, a recorded turn
        replayed): the forward a decision runs, without the choice."""
        if self.memory_slots is None:
            return
        with torch.no_grad():
            encoded = self._base._inference_encoder.encode(game_state)
            self._forward(self._base, encoded, game_label, game_state)
        self._undo.pop(game_label, None)

    def memory_of(self, game_label: str, side: int):
        """The memory `side` holds in game `game_label`: what its last
        decision wrote, None before its first."""
        return self._memories.get((game_label, int(side)))

    def set_memory(self, game_label: str, side: int, state) -> None:
        """Start `side` of game `game_label` from `state` (a memory
        carried over from another player of the same game), None for the
        learned initial memory."""
        key = (game_label, int(side))
        if state is None:
            self._memories.pop(key, None)
        else:
            self._memories[key] = state

    def drop_pending(self, game_label: str) -> None:
        """The game is over: its sides' memories go (its decision log
        stays for `pop_decision_log`)."""
        for key in [k for k in self._memories if k[0] == game_label]:
            del self._memories[key]
        self._undo.pop(game_label, None)

    def drop_last_pending(self, game_label: str) -> bool:
        """The last decision was refused (a recruit the engine bounces) and
        is decided again: the side's memory goes back to what it was
        before it. The engine records nothing for a refused recruit
        (`menu_handler::do_recruit`, src/menu_events.cpp:350-370, 1.18.4),
        so the corpus holds no position there. The decision log keeps the
        refused decision, marked `refused`: it was sampled."""
        log = self._decision_logs.get(game_label)
        if log:
            log[-1]["refused"] = True
        undo = self._undo.pop(game_label, None)
        if undo is not None:
            key, before = undo
            if before is None:
                self._memories.pop(key, None)
            else:
                self._memories[key] = before
        return True
