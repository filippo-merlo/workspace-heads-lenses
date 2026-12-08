"""Checks of the head selection rule and the router."""

from __future__ import annotations

import torch

from whlens.router import fit_block_router
from whlens.select import concept_ranks, concept_zscores, heads_within_rank, top_heads


def test_rank_counts_strictly_higher_scores_and_takes_best_candidate():
    scores = torch.tensor([[0.0, 3.0, 1.0, 2.0], [5.0, 1.0, 1.0, 0.0]])
    assert concept_ranks(scores, torch.tensor([2])).tolist() == [3, 2]
    assert concept_ranks(scores, torch.tensor([2, 3])).tolist() == [2, 2]
    # A tie with another token counts in the concept's favour.
    assert concept_ranks(scores, torch.tensor([1])).tolist() == [1, 2]


def test_rank_is_unchanged_by_scaling_a_head():
    scores = torch.randn(6, 50, generator=torch.Generator().manual_seed(0))
    scaled = scores * torch.tensor([1.0, 3.0, 0.1, 7.0, 1.0, 2.5])[:, None]
    c = torch.tensor([4, 9])
    assert torch.equal(concept_ranks(scores, c), concept_ranks(scaled, c))
    torch.testing.assert_close(concept_zscores(scores, c), concept_zscores(scaled, c))


def test_top_heads_orders_by_rank_then_zscore():
    ranks = torch.tensor([3, 1, 1, 2, 1])
    z = torch.tensor([9.0, 1.0, 5.0, 0.0, 2.0])
    assert top_heads(ranks, z, 4).tolist() == [2, 4, 1, 3]


def test_heads_within_rank_keeps_every_head_at_or_above_the_cutoff():
    ranks = torch.tensor([3, 1, 1, 2, 1, 7])
    z = torch.tensor([9.0, 1.0, 5.0, 0.0, 2.0, 4.0])
    assert heads_within_rank(ranks, z, 1).tolist() == [2, 4, 1]
    assert heads_within_rank(ranks, z, 2).tolist() == [2, 4, 1, 3]
    assert heads_within_rank(ranks, z, 6).tolist() == [2, 4, 1, 3, 0]
    assert heads_within_rank(torch.tensor([4, 5]), torch.tensor([0.0, 1.0]), 3).tolist() == []


def test_router_recovers_separated_clusters():
    generator = torch.Generator().manual_seed(0)
    centres = torch.eye(16)[:3] * 10
    points = torch.cat([c + 0.1 * torch.randn(40, 16, generator=generator) for c in centres])
    jpp = {"pca_dim": 4, "n_experts": 3, "kmeans_seed": 0, "kmeans_max_iterations": 100,
           "kmeans_tolerance": 1e-6}
    router = fit_block_router(points, jpp)
    labels = router.assign(points)
    for group in labels.reshape(3, 40):
        assert group.unique().numel() == 1
    assert labels.reshape(3, 40)[:, 0].unique().numel() == 3


def test_routers_round_trip_through_a_file(tmp_path):
    from whlens.router import BlockRouter, load_routers, save_routers

    generator = torch.Generator().manual_seed(0)
    routers = {b: BlockRouter(mean=torch.randn(6, generator=generator),
                              components=torch.randn(6, 3, generator=generator),
                              centroids=torch.randn(4, 3, generator=generator)) for b in (0, 2)}
    save_routers(routers, tmp_path / "r.safetensors", {"n": 1})
    loaded, info = load_routers(tmp_path / "r.safetensors")
    assert info == {"n": 1} and sorted(loaded) == [0, 2]
    points = torch.randn(10, 6, generator=generator)
    for b in routers:
        assert torch.equal(loaded[b].assign(points), routers[b].assign(points))
