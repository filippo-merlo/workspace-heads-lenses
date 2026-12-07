"""Editing heads: concept directions in a head's coordinates and the clamped swap.

**Direction.** The direction of concept token ``c`` in the coordinates of head ``(l, h)``
is ``a = W_O[:, C_h]^T J_l^T (g * W_U[c])``, and ``W_O[:, C_h]^T (g * W_U[c])`` for the
Logit lens. Directions are scaled to unit length, so no lens is favoured by the size of
its vectors.

**Swap** (Gurnee et al., 2026, Technical details of J-lens use cases). With
``V = [a_s a_t]`` and ``V^+`` its pseudoinverse, the clean pass gives coordinates
``c = V^+ z_h`` at every position. On the edited pass, ``z_h`` is replaced by
``z_h + V (c* - V^+ z_h)`` with ``c* = alpha * (c_t, c_s)``, the clean coordinates in
swapped order. The part of ``z_h`` outside the span of ``V`` is unchanged. A pair whose
directions are nearly parallel (``|cos| > 0.999``) makes ``V^+`` ill-conditioned, so that
head is skipped and recorded, as in the released J++ code.

**Edit size.** Each edited head adds ``W_O[:, C_h] (z'_h - z_h)`` to the residual
stream. The sum over all edited heads, at each edited position, is the edit's direct
change to the residual stream; its norm is averaged over the edited positions.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from whlens.anchors import output_projection
from whlens.heads import head_geometry, output_weight
from whlens.model import LensModel

NEAR_PARALLEL_ABS_COSINE = 0.999


def swap_token(tokenizer, concept: str) -> int | None:
    """The one token of a concept: leading space in its own casing first, then the bare
    form, then lower case and capitalized forms, each with and without a space."""
    stripped = concept.strip()
    ordered = [" " + stripped, stripped, " " + stripped.lower(), stripped.lower(),
               " " + stripped.capitalize(), stripped.capitalize()]
    for surface in dict.fromkeys(ordered):
        ids = tokenizer(surface, add_special_tokens=False).input_ids
        if len(ids) == 1:
            return int(ids[0])
    return None


def formatting_ids(tokenizer, vocab_size: int) -> list[int]:
    """Tokens that are not words: no letter or digit, or special or added tokens."""
    decoded = tokenizer.batch_decode([[i] for i in range(vocab_size)])
    ids = {i for i, text in enumerate(decoded) if not any(ch.isalnum() for ch in text)}
    ids |= {int(i) for i in (tokenizer.all_special_ids or [])}
    ids |= {int(i) for i in tokenizer.get_added_vocab().values()}
    return sorted(i for i in ids if i < vocab_size)


def head_directions(model: LensModel, lens: torch.Tensor | None, gain: torch.Tensor, unembed: torch.Tensor,
                    block: int, heads: list[int], token_ids: list[int]) -> torch.Tensor:
    """Unit directions ``[len(heads), len(token_ids), head_dim]``, fp32."""
    n_heads, head_dim = head_geometry(model, block)
    vectors = unembed[token_ids].float() * gain  # [T, d]
    pulled = vectors if lens is None else vectors @ lens.float()  # rows are J^T (g * W_U[c])
    weight = output_weight(model, block).float().reshape(-1, n_heads, head_dim)[:, heads]  # [d, n, k]
    directions = torch.einsum("td,dnk->ntk", pulled, weight)
    return directions / directions.norm(dim=-1, keepdim=True)


@dataclass
class HeadEdit:
    head: int
    atoms: torch.Tensor  # [head_dim, 2], unit columns (source, target)
    targets: torch.Tensor  # [P, 2], coordinates at the edited positions


def swap_edit(head: int, source: torch.Tensor, target: torch.Tensor, clean_z: torch.Tensor, alpha: float) -> HeadEdit | None:
    """The clamp of one head; ``clean_z [P, head_dim]`` at the edited positions.
    ``None`` when the two directions are nearly parallel."""
    if float((source @ target).abs()) > NEAR_PARALLEL_ABS_COSINE:
        return None
    atoms = torch.stack([source, target], dim=1)
    coordinates = clean_z.float() @ torch.linalg.pinv(atoms).T  # [P, 2]
    return HeadEdit(head, atoms, alpha * coordinates[:, [1, 0]])


class HeadSwap:
    """Apply head edits during one forward pass (batch size 1), at ``positions``.

    ``edits`` maps a block to its head edits. ``write_change`` holds, after the pass, the
    summed direct change to the residual stream at the edited positions, ``[P, d_model]``.
    """

    def __init__(self, model: LensModel, edits: dict[int, list[HeadEdit]], positions: torch.Tensor):
        self.model = model
        self.edits = edits
        self.positions = positions
        self.write_change: torch.Tensor | None = None
        self._handles: list = []

    def _hook(self, block: int):
        n_heads, head_dim = head_geometry(self.model, block)
        weight = output_weight(self.model, block).float()

        def hook(_module, args):
            z = args[0]
            if z.shape[0] != 1:
                raise ValueError("HeadSwap expects batch size 1")
            edited = z.clone()
            positions = self.positions.to(z.device)
            for edit in self.edits[block]:
                columns = slice(edit.head * head_dim, (edit.head + 1) * head_dim)
                z_h = z[0, positions, columns].float()
                atoms = edit.atoms.to(z.device)
                delta = (edit.targets.to(z.device) - z_h @ torch.linalg.pinv(atoms).T) @ atoms.T
                edited[0, positions, columns] = (z_h + delta).to(z.dtype)
                realised = edited[0, positions, columns].float() - z_h
                change = realised @ weight[:, columns].T
                self.write_change = change if self.write_change is None else self.write_change + change
            return (edited, *args[1:])

        return hook

    def __enter__(self) -> HeadSwap:
        for block in self.edits:
            module = output_projection(self.model.blocks[block])
            self._handles.append(module.register_forward_pre_hook(self._hook(block)))
        return self

    def __exit__(self, *exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def mean_edit_norm(self) -> float:
        if self.write_change is None:
            return 0.0
        return float(self.write_change.norm(dim=-1).mean())


def word_rank(logits: torch.Tensor, formatting_mask: torch.Tensor, ids: list[int]) -> int:
    """Best rank of ``ids`` among word tokens (formatting tokens removed)."""
    masked = logits.float().masked_fill(formatting_mask, float("-inf"))
    best = masked[ids].max()
    return int((masked > best).sum()) + 1
