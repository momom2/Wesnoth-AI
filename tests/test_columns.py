"""Objects sent between processes in few pieces (wesnoth_ai/columns.py)."""
from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai.columns import packed, unpacked  # noqa: E402


@dataclass(frozen=True, slots=True)
class Mask:
    bits: np.ndarray
    n: int


@dataclass
class Step:
    feats: np.ndarray
    ids: np.ndarray
    masks: Mask
    now_and_then: Optional[np.ndarray] = None
    never: Optional[np.ndarray] = None


@dataclass
class Game:
    name: str
    turns: List[List[Step]]
    sides: Dict[int, List[Step]]
    number: np.ndarray


def same(a, b) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
    if is_dataclass(a):
        return all(same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    return len(a) == len(b) and all(map(same, a, b)) if isinstance(a, (list, tuple)) else a == b


def arrays_in(data: bytes) -> int:
    """The arrays that a pickle builds."""
    built = []

    class Counting(pickle.Unpickler):
        def find_class(self, module, name):
            found = super().find_class(module, name)
            return (lambda *a: built.append(name) or found(*a)) if name in ("_reconstruct", "_frombuffer") else found

    import io
    Counting(io.BytesIO(data)).load()
    return len(built)


def test_an_object_comes_back_as_it_was_from_few_arrays():
    rng = np.random.default_rng(0)

    def step(i: int) -> Step:
        return Step(rng.random((i % 5, 7), dtype=np.float32), rng.integers(9, size=i % 5), Mask(rng.integers(255, size=(3, 1 + i % 3), dtype=np.uint8), i),
                    rng.random(2) if i % 2 else None)

    steps = [step(i) for i in range(60)]
    game = Game("a game", [steps[:7], [], steps[7:8], steps[8:30]], {1: steps[30:50], 2: []}, np.array(3.5))
    data = pickle.dumps(packed(game), protocol=4)
    got = unpacked(pickle.loads(data))
    assert same(got, game) and not same(got, Game("another", game.turns, game.sides, game.number))
    # Its own number, the arrays that some steps have only, and a column a field: the turns' steps and the sides'.
    mixed = sum(s.now_and_then is not None for s in steps[:50])
    assert arrays_in(data) == 1 + mixed + 2 * 3 < arrays_in(pickle.dumps(game, protocol=4)) / 3
    got.turns[0][1].feats[:] = 1.0                       # a view that can be written
    assert same(got.turns[0][2], game.turns[0][2])


def test_what_is_not_alike_is_sent_as_it_is():
    for what in ([], {}, [np.zeros(2), np.zeros((2, 2))], [np.zeros(2), np.zeros(2, np.float32)], [Mask(np.zeros(1), 1), 2, None],
                 {"a": [1, 2.0]}, [{"a": 1}, {"b": 1}], (np.ones(3), "x"), [[], [np.ones(1)]]):
        assert same(unpacked(pickle.loads(pickle.dumps(packed(what)))), what)
