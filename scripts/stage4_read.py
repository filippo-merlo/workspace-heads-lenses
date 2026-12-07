"""Stage 4, Experiment 1: reading single heads.

For every kept reading item (dev and test), every head of every block is read at the
item's readout position with every lens: the Logit lens, J-pre, J-post, R-pre, R-post,
and the J++-post lens of each split seed. For each pair (item, intermediate), the rank of
the intermediate's best candidate in each head's readout, over the full vocabulary, is
saved (``artifacts/stage4/read_ranks.npz``). A pair is a hit for a lens when some head
ranks it first.

Chance: each pair is also scored against an intermediate of another kept item of the
same set, drawn with a fixed seed. A draw that shares a candidate token with the item's
own intermediates is redrawn.

The summary (``results/stage4/read.json``) uses each split's test items only: pass@1 per
set and as the mean over the five sets, the chance rate, the best head of each block,
and DeltaNet heads and attention heads apart. J++-post on split ``s`` is the lens whose
weights were learned on that split's dev items.

Usage: python scripts/stage4_read.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import logging
import random

import numpy as np
import torch

from whlens.anchors import Recorder
from whlens.config import REPO_ROOT, load_config
from whlens.heads import final_norm_gain, head_geometry, head_writes
from whlens.items import load_items
from whlens.lenses import LensSums, lens_set
from whlens.model import ATTENTION, load_model
from whlens.select import concept_ranks

logger = logging.getLogger("stage4_read")


def draw_chance(pairs: list[dict], seed: int) -> list[list[int]]:
    """For each pair, the candidates of an intermediate of another item in its set."""
    rng = random.Random(seed)
    by_set: dict[str, list[dict]] = {}
    for pair in pairs:
        by_set.setdefault(pair["set"], []).append(pair)
    own = {}
    for pair in pairs:
        own.setdefault((pair["set"], pair["item"]), set()).update(pair["candidates"])
    out = []
    for pair in pairs:
        pool = [p for p in by_set[pair["set"]] if p["item"] != pair["item"]
                and not set(p["candidates"]) & own[(pair["set"], pair["item"])]]
        out.append(rng.choice(pool)["candidates"])
    return out


def rates(hits: np.ndarray, pairs: list[dict], mask: np.ndarray, set_names: list[str]) -> dict:
    per_set = {}
    for set_name in set_names:
        rows = np.array([p["set"] == set_name for p in pairs]) & mask
        per_set[set_name] = {"hits": int(hits[rows].sum()), "n": int(rows.sum())}
    macro = float(np.mean([v["hits"] / v["n"] for v in per_set.values()]))
    return {"macro": macro, **per_set}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    config = load_config()
    items_config = config["items"]
    device = torch.device(args.device)
    results = REPO_ROOT / "results" / "stage4"
    artifacts = REPO_ROOT / "artifacts" / "stage4"
    results.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)

    model = load_model(config["model"], args.device)
    gain = final_norm_gain(model).to(device)
    unembed = model.lm_head.weight.float()
    sites = [(b, h) for b in range(model.n_blocks) for h in range(head_geometry(model, b)[0])]
    is_attention = np.array([model.block_types[b] == ATTENTION for b, _ in sites])
    site_block = np.array([b for b, _ in sites])

    split_file = json.loads((REPO_ROOT / "results" / "stage3" / "splits.json").read_text())
    prompts = {i.key: i.prompt for i in load_items(items_config["reading_sets"])}
    keys = [tuple(k.split("/", 1)) for k in split_file["readout_positions"]]
    pairs = [{"set": k[0], "item": k[1], "intermediate": intermediate, "candidates": ids}
             for k in keys for intermediate, ids in split_file["candidates"][f"{k[0]}/{k[1]}"].items()]
    chance = draw_chance(pairs, seed=0)

    j_sums = LensSums(REPO_ROOT / "artifacts" / "stage2" / "j_sums.safetensors")
    r_sums = LensSums(REPO_ROOT / "artifacts" / "stage2" / "r_sums.safetensors")
    seeds = items_config["split_seeds"]
    lenses = {}
    for seed in seeds:
        weights = json.loads((REPO_ROOT / "results" / "stage3" / f"jpp_weights_seed{seed}.json").read_text())
        built = lens_set(j_sums, r_sums, weights, config["jpp"]["min_expert_positions"], device)
        if seed == seeds[0]:
            lenses |= {name: m for name, m in built.items() if name != "jpp_post"}
        lenses[f"jpp_post_seed{seed}"] = built["jpp_post"]
    del j_sums, r_sums
    names = list(lenses)
    ranks = {name: np.zeros((len(pairs), len(sites)), dtype=np.int32) for name in names}
    chance_ranks = {name: np.zeros((len(pairs), len(sites)), dtype=np.int32) for name in names}

    row = 0
    for index, key in enumerate(keys):
        ids = model.encode(prompts[key], max_tokens=items_config["max_prompt_tokens"])
        position = split_file["readout_positions"][f"{key[0]}/{key[1]}"]
        with torch.no_grad(), Recorder(model.blocks, [("z", b) for b in range(model.n_blocks)], root_graph=False) as rec:
            model.forward(ids)
        writes = [head_writes(model, b, rec.activations[("z", b)][0, position]) for b in range(model.n_blocks)]
        item_rows = [r for r in range(row, len(pairs)) if (pairs[r]["set"], pairs[r]["item"]) == key]
        for name in names:
            columns = 0
            for b in range(model.n_blocks):
                matrix = lenses[name][b]
                transported = writes[b] if matrix is None else writes[b] @ matrix.T
                scores = (transported * gain) @ unembed.T  # [H, V]
                width = scores.shape[0]
                for r in item_rows:
                    own = torch.tensor(pairs[r]["candidates"], device=device)
                    other = torch.tensor(chance[r], device=device)
                    ranks[name][r, columns:columns + width] = concept_ranks(scores, own).cpu().numpy()
                    chance_ranks[name][r, columns:columns + width] = concept_ranks(scores, other).cpu().numpy()
                columns += width
        row = item_rows[-1] + 1
        if (index + 1) % 25 == 0:
            logger.info("read %d/%d items", index + 1, len(keys))

    np.savez_compressed(artifacts / "read_ranks.npz", **{f"rank_{n}": ranks[n] for n in names},
                        **{f"chance_{n}": chance_ranks[n] for n in names}, site_block=site_block,
                        is_attention=is_attention)
    (artifacts / "read_pairs.json").write_text(json.dumps(
        [{k: v for k, v in p.items()} | {"chance_candidates": c} for p, c in zip(pairs, chance, strict=True)],
        ensure_ascii=False))

    set_names = items_config["reading_sets"]
    summary = {"n_sites": len(sites), "splits": {}}
    for seed in seeds:
        test = {tuple(k) for k in split_file["splits"][str(seed)]["test"]}
        mask = np.array([(p["set"], p["item"]) in test for p in pairs])
        out = {"n_test_pairs": int(mask.sum())}
        for name in names:
            if name.startswith("jpp_post") and name != f"jpp_post_seed{seed}":
                continue
            label = "jpp_post" if name.startswith("jpp_post") else name
            best = ranks[name].min(axis=1)
            out[label] = {
                "pass1": rates(best == 1, pairs, mask, set_names),
                "chance": rates(chance_ranks[name].min(axis=1) == 1, pairs, mask, set_names),
                "deltanet_only": rates(ranks[name][:, ~is_attention].min(axis=1) == 1, pairs, mask, set_names),
                "attention_only": rates(ranks[name][:, is_attention].min(axis=1) == 1, pairs, mask, set_names),
                "per_block_pass1_macro": [
                    rates(ranks[name][:, site_block == b].min(axis=1) == 1, pairs, mask, set_names)["macro"]
                    for b in range(model.n_blocks)],
            }
        summary["splits"][str(seed)] = out
    (results / "read.json").write_text(json.dumps(summary, indent=1))
    main_split = summary["splits"][str(seeds[0])]
    logger.info("pass@1 macro: %s", {n: round(main_split[n]["pass1"]["macro"], 3) for n in main_split if n != "n_test_pairs"})


if __name__ == "__main__":
    main()
