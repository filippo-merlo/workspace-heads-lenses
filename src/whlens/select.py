"""The rule that says which heads carry a concept, used for reading and for editing.

A head carries concept ``c`` when ``c`` ranks high in the head's own lens readout. The
rank is ``1 +`` the number of tokens whose score is strictly higher than the score of
the concept's best candidate token, over the full vocabulary (ties count in the
concept's favour, as in the released J++ evaluation code). Ties in rank between heads
are broken by the best candidate's score minus the head's mean score over the
vocabulary, divided by the head's standard deviation.

Each head is compared only with itself, so the rule does not depend on the width of a
head or on the overall scale of a lens.
"""

from __future__ import annotations

import torch


def concept_ranks(scores: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    """Rank of the best candidate in each row: ``scores [H, V]``, ``candidates [C] -> [H]``."""
    if candidates.numel() == 0:
        raise ValueError("a concept needs at least one candidate token")
    best = scores[:, candidates].max(dim=1, keepdim=True).values
    return 1 + (scores > best).sum(dim=1)


def concept_zscores(scores: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    """``(best candidate score - row mean) / row std`` for each row, ``[H]``."""
    best = scores[:, candidates].max(dim=1).values
    return (best - scores.mean(dim=1)) / scores.std(dim=1)


def top_heads(ranks: torch.Tensor, zscores: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the ``k`` heads with the best rank, ties broken by the larger z-score."""
    if not 0 < k <= ranks.numel():
        raise ValueError(f"k={k} out of range for {ranks.numel()} heads")
    if ranks.shape != zscores.shape:
        raise ValueError("ranks and zscores differ in shape")
    # Sort by z-score descending first, then stably by rank ascending.
    by_z = torch.argsort(zscores, descending=True, stable=True)
    by_rank = torch.argsort(ranks[by_z], stable=True)
    return by_z[by_rank][:k]


def heads_within_rank(ranks: torch.Tensor, zscores: torch.Tensor, cutoff: int) -> torch.Tensor:
    """Indices of every head whose rank is at most ``cutoff``, in the order of :func:`top_heads`.

    The result can be empty. It is always a prefix of the full :func:`top_heads` order.
    """
    if cutoff < 1:
        raise ValueError(f"cutoff={cutoff} must be at least 1")
    n = int((ranks <= cutoff).sum())
    return top_heads(ranks, zscores, ranks.numel())[:n]
