"""Objects sent between processes in few pieces.

A game read for the judge holds a thousand readings of some twenty small arrays each, one for the pass four hundred with their
masks. Pickled as they are, the process that receives them builds every array anew, and holds Python's lock meanwhile, which the
thread that feeds the card waits for (training/metrics/turn_speed_20261228/README.md, "Games in few pieces"). `packed` holds
what is alike by field: the arrays that a field has in all the objects of a list end to end in one, with their lengths.
`unpacked` cuts them again: the same object, whose arrays are views of the columns.

Followed are lists, dicts and dataclass objects; arrays and objects are put together where they are of one type. Anything else is
sent as it is.
"""
from __future__ import annotations

import dataclasses
from itertools import accumulate
from typing import Dict, List, Sequence

import numpy as np


def packed(what: object) -> object:
    return _column([what])


def unpacked(column: object) -> object:
    return _rows(column)[0]


def _column(values: List) -> object:
    """`values`, any number of them, in the fewest pieces."""
    if not values:
        return values
    first = values[0]
    if any(type(v) is not type(first) for v in values):
        return values
    if isinstance(first, np.ndarray):
        return _Arrays(values) if first.ndim and len({(v.dtype, v.ndim) for v in values}) == 1 else values
    if isinstance(first, list):
        return _Lists(values)
    if isinstance(first, dict):
        return _Fields(None, list(first), values) if all(list(v) == list(first) for v in values) else values
    if dataclasses.is_dataclass(first) and not isinstance(first, type):
        return _Fields(type(first), [f.name for f in dataclasses.fields(first)], values)
    return values


def _rows(column: object) -> List:
    return column if isinstance(column, list) else column.rows()


def _cut(whole: Sequence, ends: Sequence[int]) -> List:
    out, start = [], 0
    for end in ends:
        out.append(whole[start:end])
        start = end
    return out


class _Arrays:
    """Arrays of one type and as many dimensions, end to end along the first where the others agree."""

    def __init__(self, arrays: Sequence[np.ndarray]):
        self.shapes = None if len({a.shape[1:] for a in arrays}) == 1 else [a.shape for a in arrays]
        parts = arrays if self.shapes is None else [a.reshape(-1) for a in arrays]
        self.whole, self.ends = np.concatenate(parts), list(accumulate(map(len, parts)))

    def rows(self) -> List[np.ndarray]:
        parts = _cut(self.whole, self.ends)
        return parts if self.shapes is None else [a.reshape(s) for a, s in zip(parts, self.shapes)]


class _Lists:
    """Lists end to end."""

    def __init__(self, lists: Sequence[List]):
        self.whole, self.ends = _column([x for some in lists for x in some]), list(accumulate(map(len, lists)))

    def rows(self) -> List[List]:
        return _cut(_rows(self.whole), self.ends)


class _Fields:
    """Objects of one dataclass `of`, or dicts of the same keys (None), field by field."""

    def __init__(self, of, names: List, values: Sequence):
        self.of, self.size = of, len(values)
        self.fields: Dict[object, object] = {n: _column([v[n] if of is None else getattr(v, n) for v in values]) for n in names}

    def rows(self) -> List:
        names, columns, put = list(self.fields), [_rows(c) for c in self.fields.values()], object.__setattr__
        if self.of is None:
            return [dict(zip(names, (c[i] for c in columns))) for i in range(self.size)]
        out = []
        for i in range(self.size):
            new = object.__new__(self.of)
            for name, column in zip(names, columns):
                put(new, name, column[i])
            out.append(new)
        return out
