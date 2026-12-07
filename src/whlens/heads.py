"""Heads: their slices of the output projection, their writes, and their lens readouts.

For block ``l`` with output projection ``W_O`` (``[d_model, n_heads * head_dim]``, no
bias), head ``h`` owns the columns ``C_h = h*head_dim .. (h+1)*head_dim - 1``. Both block
types lay the heads out head by head:

* attention: ``attn_output.reshape(..., -1)`` of ``[..., n_heads, head_dim]``, then the
  sigmoid output gate, then ``o_proj``;
* Gated DeltaNet: the gated RMSNorm output ``[..., n_value_heads, head_v_dim]`` reshaped
  to ``[..., -1]``, then ``out_proj``.

A head's write is ``w = W_O[:, C_h] z_h``. The writes of a block's heads add up to the
token mixer's output exactly, because ``W_O`` is linear and has no bias.

A lens ``J`` (``[d_model, d_model]``, fitted on the residual stream) reads a head as
``W_U (g * (J w))``, where ``g`` is the final RMSNorm's gain. Qwen3.5's RMSNorm scales
by ``1 + weight``. The norm's division by the root mean square is one positive number
per vector, so it changes no rank and is left out.
"""

from __future__ import annotations

import torch

from whlens.anchors import output_projection
from whlens.model import ATTENTION, LensModel


def head_geometry(model: LensModel, block: int) -> tuple[int, int]:
    """``(n_heads, head_dim)`` of one block, read from the module itself."""
    module = model.blocks[block]
    if model.block_types[block] == ATTENTION:
        attention = module.self_attn
        n_heads = attention.config.num_attention_heads
        head_dim = attention.head_dim
    else:
        deltanet = module.linear_attn
        n_heads = deltanet.num_v_heads
        head_dim = deltanet.head_v_dim
    width = output_projection(module).in_features
    if n_heads * head_dim != width:
        raise ValueError(f"block {block}: {n_heads} x {head_dim} != projection input {width}")
    return n_heads, head_dim


def output_weight(model: LensModel, block: int) -> torch.Tensor:
    """``W_O`` of a block, ``[d_model, n_heads * head_dim]``; fails if it has a bias."""
    projection = output_projection(model.blocks[block])
    if projection.bias is not None:
        raise ValueError(f"block {block}: the output projection has a bias")
    return projection.weight


def head_writes(model: LensModel, block: int, z: torch.Tensor) -> torch.Tensor:
    """Each head's write: ``z [..., n_heads*head_dim] -> [..., n_heads, d_model]``.

    Computed in fp32.
    """
    n_heads, head_dim = head_geometry(model, block)
    weight = output_weight(model, block).float()  # [d_model, n_heads*head_dim]
    z_heads = z.float().reshape(*z.shape[:-1], n_heads, head_dim)
    weight_heads = weight.reshape(weight.shape[0], n_heads, head_dim)
    return torch.einsum("...hk,dhk->...hd", z_heads, weight_heads)


def final_norm_gain(model: LensModel) -> torch.Tensor:
    """The final RMSNorm's elementwise gain ``1 + weight`` (Qwen3.5 convention), fp32."""
    norm = model.final_norm
    if type(norm).__name__ != "Qwen3_5RMSNorm":
        raise ValueError(f"gain convention written for Qwen3_5RMSNorm, not {type(norm).__name__}")
    return 1.0 + norm.weight.float()


def readout_scores(
    model: LensModel, lens: torch.Tensor | None, vectors: torch.Tensor
) -> torch.Tensor:
    """Vocabulary scores ``W_U (g * (J v))`` for vectors ``[..., d_model]``, fp32.

    ``lens=None`` is the Logit lens (``J`` is the identity).
    """
    vectors = vectors.float()
    transported = vectors if lens is None else vectors @ lens.float().T
    scaled = transported * final_norm_gain(model).to(transported.device)
    return scaled @ model.lm_head.weight.float().T.to(scaled.device)
