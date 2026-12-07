"""Checks of the head swap on the tiny model."""

from __future__ import annotations

import torch

from tests.tiny import prompt_ids, tiny_model
from whlens.anchors import Recorder, output_projection
from whlens.edit import HeadSwap, swap_edit
from whlens.heads import head_geometry, output_weight


def clean_z(model, ids, blocks):
    with torch.no_grad(), Recorder(model.blocks, [("z", b) for b in blocks], root_graph=False) as rec:
        logits = model.logits(ids)
    return logits, {b: rec.activations[("z", b)][0].clone() for b in blocks}


def random_unit(n, generator):
    v = torch.randn(n, generator=generator, dtype=torch.float64)
    return v / v.norm()


def build(model, z, plan, alpha, positions, generator):
    """plan: {block: [heads]} -> edits with random directions."""
    edits = {}
    for block, heads in plan.items():
        _, head_dim = head_geometry(model, block)
        edits[block] = []
        for h in heads:
            s, t = random_unit(head_dim, generator), random_unit(head_dim, generator)
            clean = z[block][positions, h * head_dim:(h + 1) * head_dim]
            edits[block].append(swap_edit(h, s.float(), t.float(), clean, alpha))
    return edits


def edited_z(model, ids, swap, blocks):
    """z after the edit: the recorder's pre-hooks are registered after the swap's."""
    with torch.no_grad(), swap, Recorder(model.blocks, [("z", b) for b in blocks], root_graph=False) as rec:
        logits = model.logits(ids)
    return logits, {b: rec.activations[("z", b)][0].clone() for b in blocks}


def test_clamping_to_unswapped_clean_coordinates_changes_nothing():
    model = tiny_model(dtype=torch.float64)
    ids = prompt_ids(3)
    positions = torch.arange(1, ids.shape[1])
    logits, z = clean_z(model, ids, [0, 1])
    generator = torch.Generator().manual_seed(0)
    edits = build(model, z, {0: [1, 5], 1: [2]}, 1.0, positions, generator)
    for block_edits in edits.values():
        for edit in block_edits:
            edit.targets = edit.targets[:, [1, 0]]  # undo the swap: clamp to the clean values
    swap = HeadSwap(model, edits, positions)
    new_logits, _ = edited_z(model, ids, swap, [0, 1])
    torch.testing.assert_close(new_logits, logits, rtol=1e-5, atol=1e-5)
    assert swap.mean_edit_norm() < 1e-5


def test_swap_sets_coordinates_and_leaves_the_rest_alone():
    model = tiny_model(dtype=torch.float64)
    ids = prompt_ids(4)
    positions = torch.arange(1, ids.shape[1])
    _, z = clean_z(model, ids, [0])
    generator = torch.Generator().manual_seed(1)
    edits = build(model, z, {0: [2]}, 2.0, positions, generator)
    swap = HeadSwap(model, edits, positions)
    _, z_new = edited_z(model, ids, swap, [0])
    _, head_dim = head_geometry(model, 0)
    edit = edits[0][0]
    cols = slice(2 * head_dim, 3 * head_dim)
    atoms = edit.atoms.double()
    pinv = torch.linalg.pinv(atoms)
    # Block 0 is the first block, so its clean input is unchanged by the edit.
    torch.testing.assert_close(z_new[0][positions, cols] @ pinv.T, edit.targets.double(), rtol=1e-6, atol=1e-6)
    projector = torch.eye(head_dim, dtype=torch.float64) - atoms @ pinv
    torch.testing.assert_close(z_new[0][positions, cols] @ projector.T, z[0][positions, cols] @ projector.T)
    torch.testing.assert_close(z_new[0][0], z[0][0])  # position 0 untouched
    other = torch.ones(z[0].shape[1], dtype=torch.bool)
    other[cols] = False
    torch.testing.assert_close(z_new[0][:, other], z[0][:, other])  # other heads untouched
    expected = ((z_new[0][positions, cols] - z[0][positions, cols]) @ output_weight(model, 0)[:, cols].T).norm(dim=-1).mean()
    assert abs(swap.mean_edit_norm() - float(expected)) < 1e-6


def test_the_hook_sits_on_the_output_projection_input():
    model = tiny_model()
    assert output_projection(model.blocks[0]) is model.blocks[0].linear_attn.out_proj
    assert output_projection(model.blocks[1]) is model.blocks[1].self_attn.o_proj


def test_nearly_parallel_directions_are_skipped():
    s = torch.tensor([1.0, 0.0, 0.0])
    assert swap_edit(0, s, s, torch.zeros(2, 3), 1.0) is None
