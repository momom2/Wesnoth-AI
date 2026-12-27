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


class Table(nn.Embedding):
    """An embedding whose rows are read by `look_up`."""

    def forward(self, index: torch.Tensor) -> torch.Tensor:
        return look_up(self.weight, index)
