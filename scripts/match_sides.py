"""The two sides of a match (scripts/match_local.py): side B, the
reference as `tools/reference_player.py --flags b` gives it, as --t1
plays it, or the opponent of --against in its place; side A, the
candidate, its decode checked against the reference's."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from tools.eval_provenance import effective_memory


@dataclass
class Reference:
    """Side B: the reference as `tools/reference_player.py --flags b` gives
    it, or under --against another checkpoint in its place (`sha256` is
    then that file's, and None for the reference itself)."""
    label: str
    spec: str
    memory: Optional[int]
    end_turn_offset: float
    flags: List[str]
    sha256: Optional[str] = None


def parse_reference(flags: List[str]) -> Reference:
    """The reference's flags, read; a flag match_local does not know (a new
    option of the reference) is refused, since the candidate would not take
    it."""
    if len(flags) % 2:
        raise SystemExit(f"REFERENCE_FLAGS: not flag-value pairs: {flags}")
    d = dict(zip(flags[0::2], flags[1::2]))
    known = {"--label-b", "--spec-b", "--memory-b", "--raw-end-turn-offset-b"}
    if set(d) - known or not {"--label-b", "--spec-b"} <= set(d):
        raise SystemExit(f"REFERENCE_FLAGS: {flags}: this script knows {sorted(known)}, "
                         f"label and spec required")
    memory = int(d["--memory-b"]) if "--memory-b" in d else None
    return Reference(d["--label-b"], d["--spec-b"], memory, float(d.get("--raw-end-turn-offset-b", 0.0)),
                     list(flags))


def sampled(ref: Reference) -> Reference:
    """The reference as --t1 plays it: relabelled <label>t1, its end_turn
    offset dropped, its checkpoint and memory kept."""
    label, flags = f"{ref.label}t1", []
    for k, v in zip(ref.flags[0::2], ref.flags[1::2]):
        if k == "--raw-end-turn-offset-b":
            continue
        flags += [k, label if k == "--label-b" else v]
    return Reference(label, ref.spec, ref.memory, 0.0, flags, ref.sha256)


def opponent(ref: Reference, label: str, spec: Path, slots: int, sha256: str) -> Reference:
    """Side B under --against: the checkpoint `spec` under `label`, at the
    reference's memory slots and end_turn offset. A checkpoint with fewer
    memory slots than the reference plays is refused: the two sides would
    not play the same decode."""
    if ref.memory is not None and slots < ref.memory:
        raise SystemExit(f"--against: {spec} has {_slots(slots or None)}, and side B plays the reference's "
                         f"{_slots(ref.memory)}")
    flags: List[str] = []
    for k, v in zip(ref.flags[0::2], ref.flags[1::2]):
        flags += [k, label if k == "--label-b" else str(spec) if k == "--spec-b" else v]
    return Reference(label, str(spec), ref.memory, ref.end_turn_offset, flags, sha256)


@dataclass
class Candidate:
    """Side A: the checkpoint (an absolute path, its SHA-256), the --memory-a
    it is given (None: no flag), the memory slots it then plays (None: no
    memory), its end_turn offset, and how that decode differs from the
    reference's."""
    label: str
    spec: str
    sha256: str
    memory: Optional[int]
    plays: Optional[int]
    end_turn_offset: float
    diffs: List[str]

    def flags(self) -> List[str]:
        out = ["--label-a", self.label, "--spec-a", self.spec]
        if self.memory is not None:
            out += ["--memory-a", str(self.memory)]
        if self.end_turn_offset:
            out += ["--raw-end-turn-offset-a", str(self.end_turn_offset)]
        return out


def _slots(n: Optional[int]) -> str:
    return "no memory" if n is None else f"{n} memory slots"


def candidate_decode(ref: Reference, slots: int, memory: Optional[int], end_turn_offset: Optional[float],
                     allow: bool) -> Tuple[Optional[int], Optional[int], float, List[str]]:
    """(the --memory-a to pass, None for none; the slots the candidate then
    plays, None for no memory; the end_turn offset; how this decode differs
    from the reference's) for a checkpoint of `slots` memory slots under the
    --memory and --end-turn-offset given (None: the reference's). Without
    `allow`, any difference is refused."""
    eo = ref.end_turn_offset if end_turn_offset is None else float(end_turn_offset)
    if memory is None:
        # The reference's slots when the checkpoint has them; else all of its own.
        memory = ref.memory if (ref.memory is not None and slots >= ref.memory) else None
    try:
        plays = effective_memory(slots, memory)
    except ValueError as e:
        raise SystemExit(f"--memory: {e}") from e
    diffs = []
    if eo != ref.end_turn_offset:
        diffs.append(f"end_turn offset {eo:g}, the reference's {ref.end_turn_offset:g}")
    if plays != ref.memory:
        diffs.append(f"{_slots(plays)}, the reference's {_slots(ref.memory)}")
    if diffs and not allow:
        raise SystemExit("DECODE_DIFFERS: the candidate would play " + "; ".join(diffs)
                         + ". Pass --allow-decode-change to measure it so (the Elo then measures the "
                           "weights and the decode together).")
    return memory, plays, eo, diffs
