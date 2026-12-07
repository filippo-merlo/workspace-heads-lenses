"""Checks of the items, the J++ weight objective and the lens building of Stage 3."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.tiny import D_MODEL, tiny_model
from whlens.fit import FitSums
from whlens.heads import final_norm_gain
from whlens.items import Item, load_items, load_two_hop, next_token_matches, readout_position, split_dev_test
from whlens.jpp import build_pairs, learn_weights, macro_mean, margins, single_expert_scores, weighted_scores
from whlens.lenses import LensSums
from whlens.select import concept_ranks


def make_items(counts: dict[str, int]) -> list[Item]:
    return [Item(s, f"{s}-{i}", "p", None, ("x",)) for s, n in counts.items() for i in range(n)]


def jpp_reference_split(items, seed, fraction):
    """The released J++ rule, written out independently, for ``never_dev`` empty."""
    by_set = {}
    for item in items:
        by_set.setdefault(item.set_name, []).append(item)
    rng = np.random.default_rng(seed)
    dev = set()
    for name in sorted(by_set):
        order = rng.permutation(len(by_set[name])).tolist()
        dev |= {by_set[name][i].key for i in order[: max(1, int(fraction * len(by_set[name])))]}
    return dev


def test_split_matches_the_released_rule_without_exclusions():
    items = make_items({"typo": 96, "multihop": 41, "poetry": 7})
    for seed in range(3):
        dev, test = split_dev_test(items, seed=seed, dev_fraction=0.2, never_dev=set())
        assert {i.key for i in dev} == jpp_reference_split(items, seed, 0.2)
        assert len(dev) + len(test) == len(items) and not {i.key for i in dev} & {i.key for i in test}


def test_split_keeps_never_dev_items_in_test_and_keeps_the_share():
    items = make_items({"multihop": 50, "typo": 30})
    never = {("multihop", f"multihop-{i}") for i in range(30)}
    dev, _ = split_dev_test(items, seed=0, dev_fraction=0.2, never_dev=never)
    assert not {i.key for i in dev} & never
    assert sum(i.set_name == "multihop" for i in dev) == 10
    assert sum(i.set_name == "typo" for i in dev) == 6


def test_correctness_rule():
    assert next_token_matches(" Atl", "Atlantic")
    assert next_token_matches("2", "20")
    assert not next_token_matches("  ", "Atlantic")
    assert not next_token_matches(" atl", "Atlantic")
    assert not next_token_matches(" Paris", "Par")


class CharTokenizer:
    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def test_readout_position_last_newline_for_poetry_only():
    ids = torch.tensor([[ord(c) for c in "ab\ncd\nef"]])
    assert readout_position(ids, CharTokenizer(), "poetry") == 5
    assert readout_position(ids, CharTokenizer(), "typo") == 7


def test_released_files_have_the_expected_counts_and_overlap():
    items = load_items(["multihop", "multilingual", "typo", "association", "poetry"])
    counts = {s: sum(i.set_name == s for i in items) for s in ("multihop", "multilingual", "typo", "association", "poetry")}
    assert counts == {"multihop": 93, "multilingual": 107, "typo": 96, "association": 102, "poetry": 98}
    two_hop = {e["prompt"].strip() for e in load_two_hop()}
    assert len(load_two_hop()) == 90
    # 30 multihop items ask the question of a two-hop prompt, 29 with identical text. Two
    # two-hop prompts differ from a multihop item only by a trailing space.
    assert sum(i.prompt.strip() in two_hop for i in items if i.set_name == "multihop") == 30
    assert sum(i.prompt in {e["prompt"] for e in load_two_hop()} for i in items if i.set_name == "multihop") == 29


def test_margin_is_nonnegative_exactly_when_rank_is_within_k():
    generator = torch.Generator().manual_seed(0)
    scores = torch.randn(6, 50, generator=generator).round(decimals=1)  # ties included
    excluded = torch.zeros(50, dtype=torch.bool)
    excluded[[3, 7, 11]] = True
    cands = [{"a": [1, 2]}, {"a": [5]}, {"a": [9, 20], "b": [30]}, {"a": [0]}, {"a": [44]}, {"a": [12, 13]}]
    pairs = build_pairs(cands, ["s"] * 6, "cpu")
    for k in (1, 3, 10):
        margin, _ = margins(scores, pairs, excluded, k)
        masked = scores.masked_fill(excluded, float("-inf"))
        for q in range(pairs.item.numel()):
            ids = pairs.candidates[q].unique()
            rank = int(concept_ranks(masked[pairs.item[q]][None], ids)[0])
            assert (margin[q] >= 0) == (rank <= k)


def test_scores_rank_like_the_model_final_norm():
    model = tiny_model()
    x = torch.randn(5, D_MODEL)
    with torch.no_grad():
        model_scores = model.final_norm(x) @ model.lm_head.weight.T
    ours = (x * final_norm_gain(model)) @ model.lm_head.weight.T
    rms = x.pow(2).mean(-1, keepdim=True).add(model.final_norm.eps).sqrt()
    torch.testing.assert_close(ours / rms, model_scores, rtol=1e-5, atol=1e-5)


def test_learned_weights_are_never_below_the_best_single_expert():
    generator = torch.Generator().manual_seed(1)
    expert_scores = torch.randn(12, 4, 40, generator=generator)
    cands = [{"a": [int(torch.randint(40, (1,), generator=generator))]} for _ in range(12)]
    pairs = build_pairs(cands, ["s", "t"] * 6, "cpu")
    excluded = torch.zeros(40, dtype=torch.bool)
    config = {"weight_k": 5, "weight_learning_rate": 0.05, "weight_steps": 20, "weight_exact_every": 5,
              "weight_top_n_start": 2, "weight_temperature": 0.1}
    learned = learn_weights(expert_scores, pairs, excluded, config)
    assert learned.dev_score >= float(single_expert_scores(expert_scores, pairs, excluded, 5).max())
    assert abs(float(learned.weights.norm()) - 1.0) < 1e-5
    margin, _ = margins(weighted_scores(expert_scores, learned.weights), pairs, excluded, 5)
    assert float(macro_mean((margin >= 0).float(), pairs)) == pytest.approx(learned.dev_score)


def test_thin_experts_are_replaced_by_the_pooled_lens(tmp_path):
    d = 3
    fit = FitSums.empty([("pre", 0), ("post", 0), ("pre", 1)], d, lrp=True, expert_blocks=[0], n_experts=3, device="cpu")
    fit.expert_sums[0] = torch.arange(27, dtype=torch.float32).reshape(3, d, d)
    fit.expert_counts[0] = torch.tensor([60, 10, 70])
    fit.sums[("post", 0)] = fit.expert_sums[0].sum(0)
    fit.n_positions, fit.n_prompts = 140, 1
    fit.save(tmp_path / "r.safetensors", {})
    sums = LensSums(tmp_path / "r.safetensors")
    experts, replaced = sums.experts(0, 50)
    assert replaced.tolist() == [False, True, False]
    torch.testing.assert_close(experts[1], fit.sums[("post", 0)] / 140)
    torch.testing.assert_close(experts[2], fit.expert_sums[0][2] / 70)
    torch.testing.assert_close(sums.lens("post", 1), torch.eye(d))
