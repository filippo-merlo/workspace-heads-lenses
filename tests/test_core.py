"""Checks of the model wrapper, heads, LRP rules and the fit, on the tiny model."""

from __future__ import annotations

import pytest
import torch

from tests.tiny import D_MODEL, prompt_ids, tiny_model
from whlens.anchors import Recorder
from whlens.fit import FitSums, add_prompt, fit_anchors, valid_positions
from whlens.heads import final_norm_gain, head_geometry, head_writes, readout_scores
from whlens.lrp import lrp_rules
from whlens.router import fit_block_router

SKIP = 2


def run_fit(model, prompts, anchors, *, lrp, routers=None, dim_batch=8):
    expert_blocks = sorted(routers or {})
    fit = FitSums.empty(anchors, D_MODEL, lrp=lrp, expert_blocks=expert_blocks, n_experts=3, device="cpu")
    for ids in prompts:
        add_prompt(model, ids, fit, skip_first=SKIP, dim_batch=dim_batch, routers=routers)
    return fit


def test_valid_positions():
    assert valid_positions(128, 16).tolist() == list(range(16, 127))
    assert valid_positions(128, 16).numel() == 111  # J++ post, Appendix I, Table 5
    with pytest.raises(ValueError):
        valid_positions(17, 16)


def test_head_geometry_both_block_types():
    model = tiny_model()
    assert [head_geometry(model, b) for b in range(4)] == [(8, 4), (4, 8), (8, 4), (4, 8)]


def test_head_writes_add_up_to_mixer_output():
    model = tiny_model(dtype=torch.float64)
    ids = prompt_ids(0)
    mixer_out = {}
    handles = []
    for b, block in enumerate(model.blocks):
        mixer = block.self_attn if hasattr(block, "self_attn") else block.linear_attn
        handles.append(mixer.register_forward_hook(
            lambda _m, _a, out, _b=b: mixer_out.__setitem__(_b, out[0] if isinstance(out, tuple) else out)))
    with torch.no_grad(), Recorder(model.blocks, [("z", b) for b in range(4)], root_graph=False) as rec:
        model.forward(ids)
    for h in handles:
        h.remove()
    for b in range(4):
        writes = head_writes(model, b, rec.activations[("z", b)].double())
        # head_writes computes in fp32; compare at fp32 precision.
        torch.testing.assert_close(writes.sum(dim=-2).double(), mixer_out[b].double(), rtol=1e-5, atol=1e-6)


def test_pre_anchor_is_residual_plus_mixer():
    model = tiny_model(dtype=torch.float64)
    ids = prompt_ids(1)
    anchors = [("pre", 2), ("post", 1), ("z", 2)]
    with torch.no_grad(), Recorder(model.blocks, anchors, root_graph=False) as rec:
        model.forward(ids)
    mixer = head_writes(model, 2, rec.activations[("z", 2)]).sum(-2).double()
    torch.testing.assert_close(rec.activations[("pre", 2)], rec.activations[("post", 1)] + mixer,
                               rtol=1e-5, atol=1e-6)


def test_lrp_keeps_forward_bitwise_and_changes_backward():
    model = tiny_model()
    ids = prompt_ids(2)
    with torch.no_grad():
        plain = model.logits(ids)
        with lrp_rules(model.hf_model):
            ruled = model.logits(ids)
    assert torch.equal(plain, ruled)
    j = run_fit(model, [ids], [("pre", 0)], lrp=False).lens(("pre", 0))
    r = run_fit(model, [ids], [("pre", 0)], lrp=True).lens(("pre", 0))
    assert not torch.allclose(j, r, rtol=1e-3, atol=1e-5)


def test_fit_matches_finite_differences():
    """Column j of J at pre_1, against central differences along e_j.

    pre_1 is the residual after block 1's token mixer is added, so adding eps * e_j to
    the mixer's output at position t moves pre_1 at t by exactly eps * e_j.
    """
    model = tiny_model(dtype=torch.float64)
    ids = prompt_ids(3, length=10)
    lens = run_fit(model, [ids], [("pre", 1)], lrp=False).lens(("pre", 1))
    positions = valid_positions(ids.shape[1], SKIP)
    # Qwen3.5's RMSNorm computes in fp32 even in an fp64 model, so a very small step is
    # swamped by roundoff; at 1e-3 the central difference agrees with autograd to ~4e-6.
    eps = 1e-3
    mixer = model.blocks[1].self_attn  # block 1 is an attention block

    def summed_target(t, column, sign):
        def hook(_m, _a, output):
            out = output[0].clone()
            out[0, t, column] += sign * eps
            return (out, *output[1:])

        handle = mixer.register_forward_hook(hook)
        with torch.no_grad(), Recorder(model.blocks, [("post", 3)], root_graph=False) as rec:
            model.forward(ids)
        handle.remove()
        return rec.activations[("post", 3)][0, positions].sum(0)

    for column in (0, 7, 31):
        estimate = torch.zeros(D_MODEL, dtype=torch.float64)
        for t in positions.tolist():
            estimate += (summed_target(t, column, 1.0) - summed_target(t, column, -1.0)) / (2 * eps)
        estimate /= positions.numel()
        # The sums are kept in fp32; compare at fp32 precision.
        torch.testing.assert_close(lens[:, column].double(), estimate, rtol=0, atol=2e-5)


def test_two_anchors_in_one_pass_equal_separate_fits():
    model = tiny_model()
    prompts = [prompt_ids(4), prompt_ids(5)]
    joint = run_fit(model, prompts, [("pre", 1), ("post", 1)], lrp=True)
    for anchor in [("pre", 1), ("post", 1)]:
        alone = run_fit(model, prompts, [anchor], lrp=True)
        torch.testing.assert_close(joint.lens(anchor), alone.lens(anchor), rtol=0, atol=0)


def test_dim_batch_does_not_change_the_fit():
    model = tiny_model()
    prompts = [prompt_ids(6)]
    a = run_fit(model, prompts, fit_anchors(4), lrp=False, dim_batch=8)
    b = run_fit(model, prompts, fit_anchors(4), lrp=False, dim_batch=5)
    for anchor in a.sums:
        torch.testing.assert_close(a.lens(anchor), b.lens(anchor), rtol=1e-6, atol=1e-7)


def _routers(model, blocks, seed):
    jpp = {"pca_dim": 4, "n_experts": 3, "kmeans_seed": seed, "kmeans_max_iterations": 50,
           "kmeans_tolerance": 1e-6}
    routers = {}
    for b in blocks:
        acts = []
        for s in range(10, 14):
            with torch.no_grad(), Recorder(model.blocks, [("post", b)], root_graph=False) as rec:
                model.forward(prompt_ids(s))
            acts.append(rec.activations[("post", b)][0, SKIP:-1])
        routers[b] = fit_block_router(torch.cat(acts), jpp)
    return routers


def test_experts_weighted_by_counts_equal_pooled_post():
    model = tiny_model()
    routers = _routers(model, [0, 2], seed=0)
    prompts = [prompt_ids(7), prompt_ids(8), prompt_ids(9)]
    fit = run_fit(model, prompts, fit_anchors(4), lrp=True, routers=routers)
    for b in (0, 2):
        counts = fit.expert_counts[b]
        assert int(counts.sum()) == fit.n_positions
        pooled = (fit.experts(b) * counts[:, None, None]).sum(0) / counts.sum()
        torch.testing.assert_close(pooled, fit.lens(("post", b)), rtol=1e-5, atol=1e-6)


def test_shards_merge_to_the_whole_fit(tmp_path):
    model = tiny_model()
    routers = _routers(model, [1], seed=1)
    prompts = [prompt_ids(20), prompt_ids(21), prompt_ids(22)]
    whole = run_fit(model, prompts, fit_anchors(4), lrp=True, routers=routers)
    first = run_fit(model, prompts[:1], fit_anchors(4), lrp=True, routers=routers)
    rest = run_fit(model, prompts[1:], fit_anchors(4), lrp=True, routers=routers)
    first.save(tmp_path / "a.safetensors", {"shard": 0})
    loaded, info = FitSums.load(tmp_path / "a.safetensors")
    assert info["shard"] == 0
    merged = loaded.merge(rest)
    assert merged.n_positions == whole.n_positions and merged.n_prompts == 3
    for anchor in whole.sums:
        torch.testing.assert_close(merged.lens(anchor), whole.lens(anchor), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(merged.experts(1), whole.experts(1), rtol=1e-6, atol=1e-7)
    assert torch.equal(merged.expert_counts[1], whole.expert_counts[1])


def test_logit_readout_ranks_like_the_model_unembedding():
    model = tiny_model(dtype=torch.float64)
    vectors = torch.randn(5, D_MODEL, dtype=torch.float64)
    scores = readout_scores(model, None, vectors).double()
    with torch.no_grad():
        reference = model.lm_head(model.final_norm(vectors))
    rms = vectors.pow(2).mean(-1, keepdim=True).add(model.final_norm.eps).sqrt()
    torch.testing.assert_close(scores / rms, reference, rtol=1e-6, atol=1e-8)
    assert torch.equal(final_norm_gain(model), 1.0 + model.final_norm.weight.float())
