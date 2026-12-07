"""Loading Qwen3.5 as a text model, and the facts about it that the study relies on.

A :class:`LensModel` holds the Hugging Face model, its tokenizer and direct handles to the
parts the lenses use: the blocks, the final normalization and the unembedding. Every
parameter is frozen, so a fit can root its autograd graph at an activation
(:mod:`whlens.anchors`).

Qwen3.5 has two kinds of block. A Gated DeltaNet block has ``linear_attn`` and an
attention block has ``self_attn``. Both feed their heads into an output projection with
no bias, and both are followed by the same pre-norm MLP.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from torch import nn

logger = logging.getLogger(__name__)

#: Block types as Qwen3.5's config names them.
DELTANET = "linear_attention"
ATTENTION = "full_attention"


@dataclass
class LensModel:
    """A frozen causal language model and its parts."""

    hf_model: nn.Module
    tokenizer: object
    blocks: nn.ModuleList
    final_norm: nn.Module
    lm_head: nn.Module
    block_types: tuple[str, ...]

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    @property
    def d_model(self) -> int:
        return self.lm_head.weight.shape[1]

    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run the text stack; returns the final residual stream after the final norm.

        Fits read the last block's output through a hook instead, i.e. before the norm.
        """
        output = self.hf_model.model(input_ids=input_ids, use_cache=False)
        return output.last_hidden_state

    def logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """The model's own next-token logits at every position."""
        return self.hf_model(input_ids=input_ids, use_cache=False).logits

    def encode(self, text: str, *, max_tokens: int) -> torch.Tensor:
        """Token ids ``[1, seq]`` of raw text, truncated to ``max_tokens``.

        No chat template. Qwen3.5's tokenizer adds no beginning-of-sequence token, and
        :func:`load_model` checks that this stays true.
        """
        encoded = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_tokens
        )
        return encoded.input_ids.to(self.device)


def freeze(hf_model: nn.Module) -> nn.Module:
    """Evaluation mode and ``requires_grad=False`` on every parameter."""
    hf_model.eval()
    for parameter in hf_model.parameters():
        parameter.requires_grad_(False)
    return hf_model


def wrap(hf_model: nn.Module, tokenizer) -> LensModel:
    """A :class:`LensModel` around a loaded Qwen3.5 causal LM (text stack at ``.model``)."""
    freeze(hf_model)
    text_config = hf_model.config.get_text_config()
    blocks = hf_model.model.layers
    block_types = tuple(text_config.layer_types)
    if len(blocks) != len(block_types):
        raise ValueError(f"{len(blocks)} blocks but {len(block_types)} layer types")
    for index, (block, kind) in enumerate(zip(blocks, block_types, strict=True)):
        if kind == DELTANET and not hasattr(block, "linear_attn"):
            raise ValueError(f"block {index} is typed {kind} but has no linear_attn")
        if kind == ATTENTION and not hasattr(block, "self_attn"):
            raise ValueError(f"block {index} is typed {kind} but has no self_attn")
        if kind not in (DELTANET, ATTENTION):
            raise ValueError(f"block {index} has unknown type {kind!r}")
    return LensModel(
        hf_model=hf_model,
        tokenizer=tokenizer,
        blocks=blocks,
        final_norm=hf_model.model.norm,
        lm_head=hf_model.lm_head,
        block_types=block_types,
    )


def load_model(model_config: dict, device: str) -> LensModel:
    """Load the text model named in the ``model`` section of the study config.

    Checks every architectural fact the config states against the loaded model, so a
    different checkpoint fails here instead of producing a plausible lens.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, model_config["dtype"])
    logger.info("loading %s at %s in %s", model_config["hf_model_id"], model_config["revision"], dtype)
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_config["hf_model_id"], revision=model_config["revision"], dtype=dtype
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(
        model_config["hf_model_id"], revision=model_config["revision"]
    )
    if tokenizer("a").input_ids != tokenizer("a", add_special_tokens=False).input_ids:
        raise ValueError("the tokenizer adds special tokens to raw text; the fit assumes it does not")
    model = wrap(hf_model, tokenizer)
    check_facts(model, model_config)
    return model


def check_facts(model: LensModel, model_config: dict) -> None:
    """Fail unless the loaded model has the architecture the study config describes."""
    attention_blocks = [i for i, k in enumerate(model.block_types) if k == ATTENTION]
    facts = {
        "n_blocks": (model.n_blocks, model_config["n_blocks"]),
        "d_model": (model.d_model, model_config["d_model"]),
        "attention_blocks": (attention_blocks, list(model_config["attention_blocks"])),
    }
    for name, (found, expected) in facts.items():
        if found != expected:
            raise ValueError(f"{name}: model has {found}, config says {expected}")
    from whlens.heads import head_geometry

    for index in range(model.n_blocks):
        n_heads, head_dim = head_geometry(model, index)
        if model.block_types[index] == ATTENTION:
            expected = (model_config["attention_heads"], model_config["attention_head_dim"])
        else:
            expected = (model_config["deltanet_heads"], model_config["deltanet_head_dim"])
        if (n_heads, head_dim) != expected:
            raise ValueError(f"block {index}: heads {(n_heads, head_dim)}, config says {expected}")
