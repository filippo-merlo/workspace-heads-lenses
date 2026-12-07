"""Lens matrices from the merged fit sums.

* J-pre, J-post, R-pre, R-post: ``J = sums[anchor] / n_positions``. The output of the
  last block is the target, so its ``post`` lens is the identity.
* J++ experts (post anchors of the R run): expert ``e`` of block ``l`` is
  ``expert_sums[e] / count[e]`` when it received at least ``min_expert_positions`` fit
  positions; any other expert is replaced by the pooled lens of that block, which is
  R-post (Ayonrinde and Lindsey, 2026; the replacement rule is our design choice).
* J++-post: ``sum_e w_e J_e`` with the learned weights ``w`` (unit L2, signs allowed).

All matrices are fp32, ``[d_model, d_model]``, applied as ``J @ h``.
"""

from __future__ import annotations

from pathlib import Path

import torch

from whlens.fit import FitSums


class LensSums:
    """Merged sums of one run, loaded once; lenses are built on request."""

    def __init__(self, path: Path):
        self.fit, self.info = FitSums.load(path)
        self.n_blocks = max(b for _, b in self.fit.sums) + 1

    def lens(self, kind: str, block: int) -> torch.Tensor:
        if kind == "post" and block == self.n_blocks - 1:
            return torch.eye(self.fit.sums[("pre", 0)].shape[0])
        return self.fit.lens((kind, block))

    def experts(self, block: int, min_positions: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``(experts [E, d, d], replaced [E] bool)`` for a ``post`` anchor."""
        counts = self.fit.expert_counts[block]
        replaced = counts < min_positions
        pooled = self.lens("post", block)
        experts = torch.empty_like(self.fit.expert_sums[block])
        for e in range(experts.shape[0]):
            experts[e] = pooled if bool(replaced[e]) else self.fit.expert_sums[block][e] / float(counts[e])
        return experts, replaced


def combine(experts: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """``sum_e w_e J_e``."""
    return torch.einsum("e,eij->ij", weights.to(experts), experts)
