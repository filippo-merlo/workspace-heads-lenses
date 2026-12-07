"""The LRP backward rules of the R lens and the J++ lens, on Qwen3.5.

Blank, Bhatia and Nanda (2026, Methods) change three local rules of the backward pass.
Ayonrinde and Lindsey (2026, Appendix I, Table 5) give their scope on a Qwen model:
the LN rule on the residual-stream RMSNorms, the identity and half rules on the gated
MLPs, and the plain gradient through attention, Gated DeltaNet and linear layers.

* LN rule: the factor ``1 / rms(x)`` of each residual-stream RMSNorm is held constant.
* Identity rule: SiLU's gradient becomes ``sigmoid(x)``, i.e. ``x * sigmoid(x)`` with
  ``sigmoid(x)`` held constant.
* Half rule: the gradient of ``act(gate) * up`` is halved, so each factor gets half.

Every rule changes the backward pass only. The patched forwards compute the same values
in the same order as transformers 5.15, so every activation stays bitwise the same.

Norms inside ``self_attn`` (``q_norm``, ``k_norm``) and inside ``linear_attn`` (the gated
RMSNorm) keep the plain gradient.
"""

from __future__ import annotations

import contextlib
import types

import torch


class _HalveGradient(torch.autograd.Function):
    """Identity forward; gradient divided by two."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad / 2


class _SiluIdentityRule(torch.autograd.Function):
    """``act_fn(x)`` forward; backward ``grad * sigmoid(x)``."""

    @staticmethod
    def forward(ctx, act_fn, x):
        ctx.save_for_backward(x)
        return act_fn(x)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return None, grad * torch.sigmoid(x)


def _rms_norm_ln_rule(self, x):
    """``Qwen3_5RMSNorm.forward`` (transformers 5.15) with ``1 / rms`` detached."""
    x_float = x.float()
    output = x_float * torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + self.eps).detach()
    output = output * (1.0 + self.weight.float())
    return output.type_as(x)


def _mlp_identity_half(self, x):
    """``down(act(gate(x)) * up(x))`` with the identity and half rules."""
    activated = _SiluIdentityRule.apply(self.act_fn, self.gate_proj(x))
    return self.down_proj(_HalveGradient.apply(activated * self.up_proj(x)))


_INSIDE_MIXER = frozenset({"self_attn", "linear_attn"})


def plan(hf_model) -> tuple[list[tuple[str, torch.nn.Module, object]], list[str]]:
    """``([(name, module, new_forward)], [names kept plain])``.

    Fails on any norm or MLP class this module has no rule for, because a rule that is
    silently not applied would turn an R fit back into a J fit.
    """
    patches, plain = [], []
    for name, module in hf_model.named_modules():
        cls = type(module).__name__
        inside_mixer = not _INSIDE_MIXER.isdisjoint(name.split("."))
        if cls == "Qwen3_5MLP":
            if module.config.hidden_act != "silu":
                raise ValueError(f"identity rule written for SiLU, not {module.config.hidden_act}")
            patches.append((name, module, _mlp_identity_half))
        elif cls == "Qwen3_5RMSNorm":
            if inside_mixer:
                plain.append(name)
            else:
                patches.append((name, module, _rms_norm_ln_rule))
        elif cls == "Qwen3_5RMSNormGated":
            if not inside_mixer:
                raise ValueError(f"gated norm outside a DeltaNet block at {name}")
            plain.append(name)
        elif cls.endswith(("RMSNorm", "LayerNorm", "MLP")):
            raise ValueError(f"no LRP rule for {cls} at {name}")
    if not any(f is _mlp_identity_half for _, _, f in patches):
        raise ValueError("no gated MLP found; the LRP rules would change nothing")
    return patches, plain


@contextlib.contextmanager
def lrp_rules(hf_model):
    """Install the LRP rules for the duration of the block."""
    patches, _ = plan(hf_model)
    previous = [module.__dict__.get("forward") for _, module, _ in patches]
    for _, module, forward in patches:
        module.forward = types.MethodType(forward, module)
    try:
        yield
    finally:
        for (_, module, _), before in zip(patches, previous, strict=True):
            del module.forward
            if before is not None:
                module.forward = before
