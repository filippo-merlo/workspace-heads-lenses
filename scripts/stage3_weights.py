"""Stage 3, steps 2 and 3: learn the J++ weights and run the fit check.

For each split seed:

1. **Weights.** For every block with a ``post`` anchor, the J++ experts (an expert with
   fewer than ``jpp.min_expert_positions`` fit positions replaced by R-post) are
   weighted by :func:`whlens.jpp.learn_weights` on the dev items, reading each item's
   block output at its readout position. Written to
   ``results/stage3/jpp_weights_seed{seed}.json``.
2. **Fit check.** The Logit lens, J-post, R-post and J++-post read the block outputs of
   the test items at the blocks of ``fit_check.blocks``. A pair (item, intermediate)
   counts at its best rank over those blocks, with Readout Filtering. Recall@1 and
   recall@k are reported per set and as the mean over the five sets, both over pairs and
   over items (the mean over an item's intermediates first). Every pair's best rank and
   per-block ranks go to ``results/stage3/fit_check_ranks_seed{seed}.jsonl``.

Usage: python scripts/stage3_weights.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict

import torch
from safetensors import safe_open

from whlens.config import REPO_ROOT, load_config
from whlens.heads import final_norm_gain
from whlens.items import load_items, non_semantic_ids, scoreable
from whlens.jpp import build_pairs, learn_weights, single_expert_scores
from whlens.lenses import LensSums, combine
from whlens.model import load_model

logger = logging.getLogger("stage3_weights")


def scores_of(transported: torch.Tensor, gain: torch.Tensor, unembed: torch.Tensor) -> torch.Tensor:
    """``W_U (g * x)`` for rows ``x [..., d]``."""
    return (transported * gain) @ unembed.T


def ranks_of(scores: torch.Tensor, candidates: list[int], excluded: torch.Tensor) -> int:
    masked = scores.masked_fill(excluded, float("-inf"))
    best = masked[candidates].max()
    return int((masked > best).sum()) + 1


def summarize(rows: list[dict], lens_names: list[str], set_names: list[str], ks: list[int]) -> dict:
    """Recall per set and macro, pair- and item-weighted, from per-pair best ranks."""
    out = {}
    for lens in lens_names:
        out[lens] = {}
        for k in ks:
            for weighting in ("pair", "item"):
                per_set = {}
                for set_name in set_names:
                    pairs = [r for r in rows if r["set"] == set_name]
                    hits = [r["best_rank"][lens] <= k for r in pairs]
                    if weighting == "pair":
                        per_set[set_name] = sum(hits) / len(hits)
                    else:
                        by_item = defaultdict(list)
                        for r, h in zip(pairs, hits, strict=True):
                            by_item[r["item"]].append(h)
                        per_set[set_name] = sum(sum(v) / len(v) for v in by_item.values()) / len(by_item)
                out[lens][f"recall@{k}_{weighting}"] = {"macro": sum(per_set.values()) / len(per_set), **per_set}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    config = load_config()
    jpp_config, check_config, items_config = config["jpp"], config["fit_check"], config["items"]
    results = REPO_ROOT / "results" / "stage3"
    device = torch.device(args.device)

    model = load_model(config["model"], args.device)
    tokenizer = model.tokenizer
    unembed = model.lm_head.weight.float()
    gain = final_norm_gain(model).to(device)
    vocab = unembed.shape[0]

    # Readout Filtering spares the candidates of every item of the five sets.
    _, all_candidates, _ = scoreable(load_items(items_config["reading_sets"]), tokenizer)
    spared = {i for by_int in all_candidates.values() for ids in by_int.values() for i in ids}
    excluded_ids = non_semantic_ids(tokenizer, vocab, spared)
    excluded = torch.zeros(vocab, dtype=torch.bool, device=device)
    excluded[excluded_ids] = True
    logger.info("Readout Filtering removes %d of %d tokens", len(excluded_ids), vocab)

    split_file = json.loads((results / "splits.json").read_text())
    candidates = {tuple(key.split("/", 1)): v for key, v in split_file["candidates"].items()}
    residual_path = REPO_ROOT / "artifacts" / "stage3" / "residuals.safetensors"
    with safe_open(str(residual_path), framework="pt") as handle:
        keys = [tuple(k) for k in json.loads(handle.metadata()["keys"])]
        residuals = {int(name.split(".")[1]): handle.get_tensor(name) for name in handle.keys()}
    index_of = {key: i for i, key in enumerate(keys)}

    j_sums = LensSums(REPO_ROOT / "artifacts" / "stage2" / "j_sums.safetensors")
    r_sums = LensSums(REPO_ROOT / "artifacts" / "stage2" / "r_sums.safetensors")
    weight_blocks = sorted(r_sums.fit.expert_sums)
    check_blocks = check_config["blocks"]
    ks = [1, check_config["k"]]
    summary = {"n_excluded_tokens": len(excluded_ids), "seeds": {}}

    for seed in items_config["split_seeds"]:
        split = split_file["splits"][str(seed)]
        dev_keys = [tuple(k) for k in split["dev"]]
        test_keys = [tuple(k) for k in split["test"]]
        dev_index = torch.tensor([index_of[k] for k in dev_keys])
        pairs = build_pairs([candidates[k] for k in dev_keys], [k[0] for k in dev_keys], device)

        weights, jpp_lenses = {}, {}
        for block in weight_blocks:
            experts, replaced = r_sums.experts(block, jpp_config["min_expert_positions"])
            experts = experts.to(device)
            h = residuals[block][dev_index].to(device)
            transported = torch.einsum("pd,eid->pei", h, experts)
            expert_scores = scores_of(transported, gain, unembed)  # [P, E, V]
            learned = learn_weights(expert_scores, pairs, excluded, jpp_config)
            singles = single_expert_scores(expert_scores, pairs, excluded, jpp_config["weight_k"])
            weights[block] = {"weights_unit_l2": learned.weights.tolist(), "dev_score": learned.dev_score,
                              "start": learned.start, "step": learned.step,
                              "single_expert_dev_scores": singles.tolist(),
                              "replaced_by_pooled": replaced.tolist(),
                              "fit_positions": r_sums.fit.expert_counts[block].tolist()}
            if block in check_blocks:
                jpp_lenses[block] = combine(experts, learned.weights.to(device))
            logger.info("seed %d block %d: singles %s -> %.3f (%s, step %d)", seed, block,
                        [round(s, 3) for s in singles.tolist()], learned.dev_score, learned.start, learned.step)
            del experts, transported, expert_scores
        (results / f"jpp_weights_seed{seed}.json").write_text(json.dumps(
            {"seed": seed, "n_dev_items": len(dev_keys), "n_dev_pairs": int(pairs.item.numel()),
             "jpp": jpp_config, "blocks": {str(b): w for b, w in weights.items()}}, indent=1))

        lens_names = ["logit", "j_post", "r_post", "jpp_post"]
        rows = []
        for key in test_keys:
            for intermediate, ids in candidates[key].items():
                rows.append({"set": key[0], "item": key[1], "intermediate": intermediate,
                             "ranks": {lens: {} for lens in lens_names}})
        test_index = torch.tensor([index_of[k] for k in test_keys])
        for block in check_blocks:
            h = residuals[block][test_index].to(device)
            matrices = {"logit": None, "j_post": j_sums.lens("post", block).to(device),
                        "r_post": r_sums.lens("post", block).to(device), "jpp_post": jpp_lenses[block]}
            for lens, matrix in matrices.items():
                transported = h if matrix is None else h @ matrix.T
                all_scores = scores_of(transported, gain, unembed)
                row = 0
                for item_pos, key in enumerate(test_keys):
                    for ids in candidates[key].values():
                        rows[row]["ranks"][lens][block] = ranks_of(all_scores[item_pos], ids, excluded)
                        row += 1
                del all_scores
        for row in rows:
            row["best_rank"] = {lens: min(row["ranks"][lens].values()) for lens in lens_names}
        with open(results / f"fit_check_ranks_seed{seed}.jsonl", "w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary["seeds"][str(seed)] = {
            "n_test_items": len(test_keys), "n_test_pairs": len(rows),
            "recall": summarize(rows, lens_names, items_config["reading_sets"], ks),
            "mean_dev_score_jpp": sum(w["dev_score"] for w in weights.values()) / len(weights),
        }
        logger.info("seed %d: %s", seed, json.dumps({l: summary["seeds"][str(seed)]["recall"][l][f"recall@{ks[1]}_pair"]["macro"]
                                                     for l in lens_names}))
    (results / "fit_check.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
