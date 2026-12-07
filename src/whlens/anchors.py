"""Recording activations at the three points of a block the study uses.

Qwen3.5's decoder block computes (transformers 5.15, ``Qwen3_5DecoderLayer.forward``)::

    residual = x
    h = token_mixer(input_layernorm(x))     # <- the output projection's input is ``z``
    x_pre = residual + h                     # ``pre``: before the MLP
    x_post = x_pre + mlp(post_attention_layernorm(x_pre))   # ``post``: block output

``z`` is the input of ``self_attn.o_proj`` or ``linear_attn.out_proj``; it holds the
heads' coordinates side by side. ``pre`` is the input of ``post_attention_layernorm``.
``post`` is the block's output. ``z`` and ``pre`` are module inputs, so they are captured
with forward pre-hooks.

For a fit, the earliest recorded activation is made the root of the autograd graph: it
has no history (all parameters are frozen) and is set to require grad, so the graph
covers exactly the part of the network after it.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import torch
from torch import nn

Kind = Literal["z", "pre", "post"]
Anchor = tuple[Kind, int]

_ORDER = {"z": 0, "pre": 1, "post": 2}


def execution_order(anchor: Anchor) -> tuple[int, int]:
    kind, block = anchor
    return (block, _ORDER[kind])


def output_projection(block: nn.Module) -> nn.Linear:
    """The projection a block's heads feed: ``o_proj`` or ``out_proj``."""
    if hasattr(block, "self_attn"):
        return block.self_attn.o_proj
    if hasattr(block, "linear_attn"):
        return block.linear_attn.out_proj
    raise ValueError(f"{type(block).__name__} has neither self_attn nor linear_attn")


class Recorder:
    """Capture activations at a set of anchors during one forward pass.

    Captured tensors are not detached, so they can be passed to ``torch.autograd.grad``.
    Use under ``torch.no_grad()`` with ``root_graph=False`` for plain reading.
    """

    def __init__(self, blocks: nn.ModuleList, anchors: Iterable[Anchor], *, root_graph: bool):
        self.blocks = blocks
        self.anchors = sorted(set(anchors), key=execution_order)
        if not self.anchors:
            raise ValueError("no anchors requested")
        for kind, block in self.anchors:
            if kind not in _ORDER or not 0 <= block < len(blocks):
                raise ValueError(f"bad anchor {(kind, block)}")
        self.root = self.anchors[0] if root_graph else None
        self.activations: dict[Anchor, torch.Tensor] = {}
        self._handles: list = []

    def _store(self, anchor: Anchor, tensor: torch.Tensor) -> None:
        if anchor == self.root:
            if not tensor.is_leaf:
                raise RuntimeError(
                    f"{anchor} has autograd history, so it cannot root the graph; "
                    "is some parameter not frozen?"
                )
            tensor.requires_grad_(True)
        self.activations[anchor] = tensor

    def __enter__(self) -> Recorder:
        for anchor in self.anchors:
            kind, index = anchor
            block = self.blocks[index]
            if kind == "post":
                handle = block.register_forward_hook(
                    lambda _m, _a, out, _x=anchor: self._store(
                        _x, out if torch.is_tensor(out) else out[0]
                    )
                )
            else:
                module = output_projection(block) if kind == "z" else block.post_attention_layernorm
                handle = module.register_forward_pre_hook(
                    lambda _m, args, _x=anchor: self._store(_x, args[0])
                )
            self._handles.append(handle)
        return self

    def __exit__(self, *exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []
