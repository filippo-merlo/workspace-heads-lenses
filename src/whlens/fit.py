"""Fitting the Jacobian lenses: one backward pass per output row block, many anchors.

Following Gurnee et al. (2026, Methods, The Jacobian Lens), the lens at an anchor is

    J = mean over prompts and source positions t of  sum_{t' >= t} d h_L[t'] / d h[t],

where ``h_L`` is the output of the last block (before the final norm). For each chunk
of ``dim_batch`` output dimensions, the prompt is run once with batch size
``dim_batch``; batch element ``b`` gets a one-hot cotangent on output dimension
``start + b`` at every valid target position at once, and one backward pass gives
row ``start + b`` of the summed Jacobian at every anchor and every source position.
The number of backward passes depends only on ``d_model``, so recording several anchors
costs no extra passes.

Valid positions (sources and targets) are ``skip_first .. seq_len - 2``: the first
positions can act as attention sinks, and the last position has no target after it.
Every fit prompt has the same length, so the mean over all source positions equals the
mean over prompts of the per-prompt means.

The sums are kept in fp32 and divided at the end:

* pooled: ``J_anchor = sums[anchor] / n_positions``;
* J++ experts (post anchors only): ``J_e = expert_sums[e] / expert_counts[e]``. Each
  source position adds its gradient to the expert of its own cluster. The experts
  weighted by their counts add up to the pooled ``post`` lens of the same run.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from whlens.anchors import Anchor, Recorder
from whlens.lrp import lrp_rules
from whlens.model import LensModel
from whlens.router import BlockRouter

logger = logging.getLogger(__name__)


def valid_positions(seq_len: int, skip_first: int) -> torch.Tensor:
    """Indices ``skip_first .. seq_len - 2``; fails if there are none."""
    positions = torch.arange(skip_first, seq_len - 1)
    if positions.numel() == 0:
        raise ValueError(f"seq_len {seq_len} leaves no valid position after skip_first {skip_first}")
    return positions


def fit_anchors(n_blocks: int) -> list[Anchor]:
    """``pre`` in every block and ``post`` in every block but the last (the target)."""
    return [("pre", b) for b in range(n_blocks)] + [("post", b) for b in range(n_blocks - 1)]


@dataclass
class FitSums:
    """Running sums of one fit run (or one shard of it)."""

    lrp: bool
    sums: dict[Anchor, torch.Tensor]
    n_positions: int = 0
    n_prompts: int = 0
    expert_sums: dict[int, torch.Tensor] = field(default_factory=dict)
    expert_counts: dict[int, torch.Tensor] = field(default_factory=dict)

    @classmethod
    def empty(cls, anchors: list[Anchor], d_model: int, *, lrp: bool, expert_blocks: list[int],
              n_experts: int, device) -> FitSums:
        return cls(
            lrp=lrp,
            sums={a: torch.zeros(d_model, d_model, dtype=torch.float32, device=device) for a in anchors},
            expert_sums={
                b: torch.zeros(n_experts, d_model, d_model, dtype=torch.float32, device=device)
                for b in expert_blocks
            },
            expert_counts={b: torch.zeros(n_experts, dtype=torch.long, device=device) for b in expert_blocks},
        )

    def lens(self, anchor: Anchor) -> torch.Tensor:
        return self.sums[anchor] / self.n_positions

    def experts(self, block: int) -> torch.Tensor:
        counts = self.expert_counts[block]
        if bool((counts == 0).any()):
            raise ValueError(f"block {block}: an expert received no position")
        return self.expert_sums[block] / counts[:, None, None].to(self.expert_sums[block].dtype)

    def merge(self, other: FitSums) -> FitSums:
        if other.lrp != self.lrp or set(other.sums) != set(self.sums) or set(other.expert_sums) != set(self.expert_sums):
            raise ValueError("cannot merge fits with different settings")
        return FitSums(
            lrp=self.lrp,
            sums={a: self.sums[a] + other.sums[a].to(self.sums[a].device) for a in self.sums},
            n_positions=self.n_positions + other.n_positions,
            n_prompts=self.n_prompts + other.n_prompts,
            expert_sums={b: self.expert_sums[b] + other.expert_sums[b].to(self.expert_sums[b].device)
                         for b in self.expert_sums},
            expert_counts={b: self.expert_counts[b] + other.expert_counts[b].to(self.expert_counts[b].device)
                           for b in self.expert_counts},
        )

    def save(self, path: Path, metadata: dict) -> None:
        tensors = {f"{k}.{b}": v.contiguous().cpu() for (k, b), v in self.sums.items()}
        tensors |= {f"experts.{b}": v.contiguous().cpu() for b, v in self.expert_sums.items()}
        tensors |= {f"counts.{b}": v.cpu() for b, v in self.expert_counts.items()}
        info = {"lrp": self.lrp, "n_positions": self.n_positions, "n_prompts": self.n_prompts} | metadata
        save_file(tensors, str(path), metadata={"info": json.dumps(info)})

    @classmethod
    def load(cls, path: Path) -> tuple[FitSums, dict]:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as handle:
            info = json.loads(handle.metadata()["info"])
        tensors = load_file(str(path))
        sums, expert_sums, expert_counts = {}, {}, {}
        for key, value in tensors.items():
            kind, block = key.split(".")
            if kind == "experts":
                expert_sums[int(block)] = value
            elif kind == "counts":
                expert_counts[int(block)] = value
            else:
                sums[(kind, int(block))] = value
        fit = cls(lrp=info["lrp"], sums=sums, n_positions=info["n_positions"], n_prompts=info["n_prompts"],
                  expert_sums=expert_sums, expert_counts=expert_counts)
        return fit, info


def add_prompt(
    model: LensModel,
    input_ids: torch.Tensor,
    fit: FitSums,
    *,
    skip_first: int,
    dim_batch: int,
    routers: dict[int, BlockRouter] | None,
) -> None:
    """Add one prompt's Jacobian rows to ``fit`` in place.

    ``routers`` gives the cluster of each source position at the blocks in
    ``fit.expert_sums``; it must cover exactly those blocks.
    """
    if input_ids.shape[0] != 1:
        raise ValueError("one prompt at a time")
    expert_blocks = sorted(fit.expert_sums)
    if sorted(routers or {}) != expert_blocks:
        raise ValueError(f"routers cover {sorted(routers or {})}, experts need {expert_blocks}")
    anchors = sorted(fit.sums, key=lambda a: (a[1], a[0] == "post"))
    target = ("post", model.n_blocks - 1)
    d_model = model.d_model
    positions = valid_positions(input_ids.shape[1], skip_first).to(model.device)
    n_valid = positions.numel()

    with Recorder(model.blocks, [*anchors, target], root_graph=True) as recorder, torch.enable_grad():
        with lrp_rules(model.hf_model) if fit.lrp else contextlib.nullcontext():
            model.forward(input_ids.expand(dim_batch, -1))
        out = recorder.activations[target]
        sources = [recorder.activations[a] for a in anchors]

        onehots = {}
        for block in expert_blocks:
            activation = recorder.activations[("post", block)][0, positions].detach()
            labels = routers[block].assign(activation)
            onehots[block] = torch.nn.functional.one_hot(labels, fit.expert_sums[block].shape[0]).float()
            fit.expert_counts[block] += onehots[block].sum(0).long().to(fit.expert_counts[block].device)

        rows = torch.arange(dim_batch, device=out.device)
        cotangent = torch.zeros_like(out)
        n_passes = math.ceil(d_model / dim_batch)
        for index, start in enumerate(range(0, d_model, dim_batch)):
            n_dims = min(dim_batch, d_model - start)
            cotangent.zero_()
            cotangent[rows[:n_dims, None], positions[None, :], start + rows[:n_dims, None]] = 1.0
            grads = torch.autograd.grad(out, sources, grad_outputs=cotangent,
                                        retain_graph=index < n_passes - 1)
            for anchor, grad in zip(anchors, grads, strict=True):
                at_valid = grad[:n_dims, positions].float()  # [n_dims, n_valid, d_model]
                fit.sums[anchor][start:start + n_dims] += at_valid.sum(dim=1).to(fit.sums[anchor].device)
                kind, block = anchor
                if kind == "post" and block in onehots:
                    per_expert = torch.einsum("nvd,ve->end", at_valid, onehots[block])
                    fit.expert_sums[block][:, start:start + n_dims] += per_expert.to(fit.expert_sums[block].device)
            del grads
    fit.n_positions += n_valid
    fit.n_prompts += 1
