"""A tiny random Qwen3.5 with both block types, for CPU tests.

Blocks 0 and 2 are Gated DeltaNet blocks with 8 value heads of width 4. Blocks 1 and 3
are attention blocks with 4 query heads of width 8. Like the real model, DeltaNet heads
are more and narrower than attention heads, and both projections are 32 wide.
"""

from __future__ import annotations

import torch

from whlens.model import wrap

D_MODEL = 32
VOCAB = 64


def tiny_model(*, dtype=torch.float32, seed: int = 0):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(seed)
    config = Qwen3_5TextConfig(
        hidden_size=D_MODEL,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        vocab_size=VOCAB,
        max_position_embeddings=128,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        linear_num_value_heads=8,
        linear_num_key_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        attention_bias=False,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    hf_model = Qwen3_5ForCausalLM(config).to(dtype)
    with torch.no_grad():
        # Non-trivial gains, so the 1 + w norm convention is exercised.
        for block in hf_model.model.layers:
            block.input_layernorm.weight.copy_(torch.linspace(-0.2, 0.4, D_MODEL))
            block.post_attention_layernorm.weight.copy_(torch.linspace(0.3, -0.1, D_MODEL))
            if hasattr(block, "linear_attn"):
                block.linear_attn.norm.weight.copy_(torch.linspace(0.5, 1.5, 4))
        hf_model.model.norm.weight.copy_(torch.linspace(-0.3, 0.9, D_MODEL))
    return wrap(hf_model, tokenizer=None)


def prompt_ids(seed: int, length: int = 12) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (1, length), generator=generator)
