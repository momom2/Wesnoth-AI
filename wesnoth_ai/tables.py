"""Rows read from a table, with a gradient that comes out whole, and the
same each time, on a GPU.

The tables' rows are read many times over: a token kind's row once for each
of its tokens, a map column's once for each of its hexes. Two of PyTorch's
backwards do not repeat then, or do not give the whole gradient (torch
2.14.0, aten/src/ATen/native/cuda):
- `index_select`'s adds the gradients of a row read twice in the order the
  card reaches them (Indexing.cu, index_add_cuda_impl).
- An embedding's (Embedding.cu, embedding_backward_feature_kernel) loads the
  row numbers a batch at a time: 512 on an AMD card, 1,024 on another. No
  barrier stands between the last comparisons with one batch and the loading
  of the next. A group of threads that falls behind there compares with the
  wrong numbers, and its 32 numbers of one row's gradient are lost
  (training/metrics/embedding_race_20261227/README.md). Past 3,072 reads a
  small table is added to by atomics, "which are non-deterministic"
  (EmbeddingBackwardKernel.cu).

So neither is used here. A short table's gradient is a matrix product: the
reads' one-hot matrix [rows, reads] times theirs [reads, d], a block of reads
at a time. Over all the reads of a batch in one product, the library takes a
kernel that does not repeat either (from 3,000 to 5,000 reads) or one ten
times slower (from 7,000; training/metrics/turn_speed_20261228/README.md). A
long table's is torch.segment_reduce's sum over the reads put in the order of
their rows, one thread a number (SegmentReduce.cu): a thread takes the reads
of a row one by one, which is slow where a row has thousands. Where every row
is read once, the gradient is the reads' in the rows' order (`take_each`). The
rows read are `index_select`'s to the bit.
"""
from __future__ import annotations

import torch
import torch.nn as nn

SHORT = 256         # the most rows whose gradient is a product, however many reads
SMALL = 1 << 21     # the most rows times reads of a longer table whose gradient is one
BLOCK = 1024        # the reads a product takes


def _summed(values: torch.Tensor, index: torch.Tensor, rows: int) -> torch.Tensor:
    """[rows, ...]: the sum of the rows of `values` by their number in `index`,
    in order, in float32."""
    times = torch.zeros(rows, dtype=torch.int64, device=index.device).index_add_(0, index, torch.ones_like(index))
    ends = torch.cat([times.new_zeros(1), times.cumsum(0)])
    in_order = values.index_select(0, torch.argsort(index, stable=True)).float()
    # `unsafe` leaves out the checks of the counts, each a number read back from the card: this thread stood still for them
    # through most of a pass, and the card then while the thread made the next forward ready. The question asked of the
    # stream sends the card what is queued, which it would take up at the next wait (Windows' runtime gathers launches).
    summed = torch.segment_reduce(in_order, "sum", offsets=ends, unsafe=True)
    if summed.is_cuda:
        torch.cuda.current_stream(summed.device).query()
    return summed


class _Take(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, index):
        ctx.save_for_backward(index)
        ctx.rows = x.shape[0]
        return x.index_select(0, index)

    @staticmethod
    def backward(ctx, grad):
        return _summed(grad, ctx.saved_tensors[0], ctx.rows).to(grad.dtype), None


def _summed_by_products(values: torch.Tensor, index: torch.Tensor, rows: int) -> torch.Tensor:
    """`_summed` [rows, d] of `values` [reads, d], in their own type: no
    backward here runs under autocast."""
    n, d = values.shape
    whole = n - n % BLOCK
    rest = values.new_zeros((rows, n - whole)).scatter_(0, index[None, whole:], 1) @ values[whole:]
    if not whole:
        return rest
    reads = values.new_zeros((whole // BLOCK, rows, BLOCK)).scatter_(1, index[:whole].view(-1, 1, BLOCK), 1)
    return torch.bmm(reads, values[:whole].view(-1, BLOCK, d)).sum(0) + rest


class _TakeOfFew(_Take):
    @staticmethod
    def backward(ctx, grad):
        return _summed_by_products(grad, ctx.saved_tensors[0], ctx.rows), None


class _TakeEach(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, index, back):
        ctx.save_for_backward(back)
        return x.index_select(0, index)

    @staticmethod
    def backward(ctx, grad):
        return grad.index_select(0, ctx.saved_tensors[0]), None, None


class _Add(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, index, rows):
        ctx.save_for_backward(index)
        return _summed(values, index, rows).to(values.dtype)

    @staticmethod
    def backward(ctx, grad):
        return grad.index_select(0, ctx.saved_tensors[0]), None, None


def look_up(table: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """The rows of `table` [n, d] at `index` (any shape): [*index.shape, d]."""
    of = _TakeOfFew if table.shape[0] <= SHORT or table.shape[0] * index.numel() <= SMALL else _Take
    return of.apply(table, index.reshape(-1)).view(*index.shape, table.shape[1])


def take_each(x: torch.Tensor, index: torch.Tensor, back: torch.Tensor) -> torch.Tensor:
    """`x.index_select(0, index)` for an `index` that reads every row of x
    once. `back`: the read of each row (index[back[i]] = i)."""
    return _TakeEach.apply(x, index, back)


def add_rows(values: torch.Tensor, index: torch.Tensor, rows: int) -> torch.Tensor:
    """`zeros(rows, ...).index_add(0, index, values)`, which comes out the same
    each time."""
    return _Add.apply(values, index, rows)


class Table(nn.Embedding):
    """An embedding whose rows are read by `look_up`."""

    def forward(self, index: torch.Tensor) -> torch.Tensor:
        return look_up(self.weight, index)
