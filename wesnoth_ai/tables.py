"""Rows read from a table, with a gradient that comes out the same each
time on a GPU.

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
So a read that will be trained through is made in calls of one batch each.
The values read are the same to the bit.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

READS = 512         # the most a call reads: one batch of the smaller kind


def look_up(table: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """The rows of `table` [n, d] at `index` (any shape): [*index.shape, d]."""
    if not (table.requires_grad and torch.is_grad_enabled()) or index.numel() <= READS:
        return F.embedding(index, table)
    rows = torch.cat([F.embedding(part, table) for part in index.reshape(-1).split(READS)])
    return rows.view(*index.shape, table.shape[1])


class _Rows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, index):
        ctx.save_for_backward(index)
        ctx.rows = x.shape[0]
        return x.index_select(0, index)

    @staticmethod
    def backward(ctx, grad):
        index, = ctx.saved_tensors
        times = torch.zeros(ctx.rows, dtype=torch.int64, device=index.device).index_add_(0, index, torch.ones_like(index))
        in_order = grad.index_select(0, torch.argsort(index, stable=True))
        return torch.segment_reduce(in_order.float(), "sum", lengths=times).to(grad.dtype), None


def take_rows(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """`x.index_select(0, index)` for an `index` that reads rows many times: the
    gradients of a row's reads are added in the order of the reads, by one
    thread a number (SegmentReduce.cu), so the sum comes out the same each
    time."""
    return _Rows.apply(x, index)


class Table(nn.Embedding):
    """An embedding whose rows are read by `look_up`."""

    def forward(self, index: torch.Tensor) -> torch.Tensor:
        return look_up(self.weight, index)
