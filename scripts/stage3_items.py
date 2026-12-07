"""Stage 3, step 1: grade the reading items, split them, and record their residuals.

1. Every item of the five reading sets is run through Qwen3.5-9B as raw text. The
   greedy next token decides correctness (rule in :mod:`whlens.items`). A reply of
   ``reply_tokens`` greedy tokens is also saved, for reading only. Every item's record
   goes to ``results/stage3/answers.jsonl``.
2. The kept items (correct, or from a set with no question) that have a scoreable
   intermediate are split into dev and test, once per seed in ``items.split_seeds``.
   Multihop items whose prompt is also a two-hop editing prompt are never dev items.
3. For every kept item, the output of every block at the readout position is saved
   (fp32) to ``artifacts/stage3/residuals.safetensors``.

Usage: python scripts/stage3_items.py --device cuda:0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import save_file

from whlens.anchors import Recorder
from whlens.config import REPO_ROOT, load_config
from whlens.items import (ITEMS_DIR, load_items, load_two_hop, next_token_matches, readout_position, scoreable,
                          split_dev_test)
from whlens.model import load_model

logger = logging.getLogger("stage3_items")


@torch.no_grad()
def greedy_reply(model, ids: torch.Tensor, n_tokens: int) -> list[int]:
    """Greedy tokens by full forward passes (no cache), so the plain forward path is used."""
    out = []
    for _ in range(n_tokens):
        next_id = int(model.logits(ids)[0, -1].argmax())
        out.append(next_id)
        ids = torch.cat([ids, torch.tensor([[next_id]], device=ids.device)], dim=1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    config = load_config()
    items_config = config["items"]
    results = REPO_ROOT / "results" / "stage3"
    artifacts = REPO_ROOT / "artifacts" / "stage3"
    results.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)

    model = load_model(config["model"], args.device)
    tokenizer = model.tokenizer
    items = load_items(items_config["reading_sets"])
    max_tokens = items_config["max_prompt_tokens"]

    records, kept_by_correctness = [], []
    for index, item in enumerate(items):
        ids = model.encode(item.prompt, max_tokens=max_tokens)
        if ids.shape[1] >= max_tokens:
            raise ValueError(f"{item.key} reaches {max_tokens} tokens; it may be truncated")
        reply_ids = greedy_reply(model, ids, items_config["reply_tokens"])
        predicted = tokenizer.decode([reply_ids[0]])
        expected = item.correctness_target()
        correct = None if expected is None else next_token_matches(predicted, expected)
        records.append({"set": item.set_name, "item": item.name, "expected": expected, "predicted": predicted,
                        "correct": correct, "reply": tokenizer.decode(reply_ids)})
        if correct is not False:
            kept_by_correctness.append(item)
        if (index + 1) % 50 == 0:
            logger.info("graded %d/%d", index + 1, len(items))
    with open(results / "answers.jsonl", "w") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    kept, candidates, dropped = scoreable(kept_by_correctness, tokenizer)
    # Same question as a two-hop editing prompt, ignoring surrounding whitespace (two differ
    # only by a trailing space).
    two_hop_prompts = {entry["prompt"].strip() for entry in load_two_hop()}
    never_dev = {item.key for item in kept if item.set_name == "multihop" and item.prompt.strip() in two_hop_prompts}
    splits = {}
    for seed in items_config["split_seeds"]:
        dev, test = split_dev_test(kept, seed=seed, dev_fraction=items_config["dev_fraction"], never_dev=never_dev)
        splits[str(seed)] = {"dev": [list(i.key) for i in dev], "test": [list(i.key) for i in test]}

    blocks = list(range(model.n_blocks))
    rows = {b: [] for b in blocks}
    positions = []
    for item in kept:
        ids = model.encode(item.prompt, max_tokens=max_tokens)
        position = readout_position(ids, tokenizer, item.set_name)
        positions.append(position)
        with torch.no_grad(), Recorder(model.blocks, [("post", b) for b in blocks], root_graph=False) as rec:
            model.forward(ids)
        for b in blocks:
            rows[b].append(rec.activations[("post", b)][0, position].float().cpu())
    save_file({f"post.{b}": torch.stack(rows[b]) for b in blocks}, str(artifacts / "residuals.safetensors"),
              metadata={"keys": json.dumps([list(i.key) for i in kept])})

    per_set = {}
    for set_name in items_config["reading_sets"]:
        graded = [r for r in records if r["set"] == set_name]
        per_set[set_name] = {
            "n_items": len(graded),
            "n_correct": sum(r["correct"] is True for r in graded),
            "n_graded": sum(r["correct"] is not None for r in graded),
            "n_kept": sum(i.set_name == set_name for i in kept),
            "n_pairs_kept": sum(len(candidates[i.key]) for i in kept if i.set_name == set_name),
            "n_distinct_predictions": len(Counter(r["predicted"] for r in graded)),
            "most_common_prediction": Counter(r["predicted"] for r in graded).most_common(1)[0],
        }
    item_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ITEMS_DIR.glob("*.json"))}
    report = {
        "per_set": per_set,
        "dropped_intermediates": dropped,
        "never_dev": sorted(list(k) for k in never_dev),
        "n_two_hop_prompts_in_multihop": sum(i.prompt.strip() in two_hop_prompts for i in items if i.set_name == "multihop"),
        "split_sizes": {seed: {s: {"dev": sum(k[0] == s for k in v["dev"]), "test": sum(k[0] == s for k in v["test"])}
                               for s in items_config["reading_sets"]} for seed, v in splits.items()},
        "item_file_sha256": item_hashes,
    }
    (results / "splits.json").write_text(json.dumps({"splits": splits, "candidates": {
        f"{k[0]}/{k[1]}": v for k, v in candidates.items()}, "readout_positions": {
        f"{i.set_name}/{i.name}": p for i, p in zip(kept, positions, strict=True)}}, indent=1, ensure_ascii=False))
    (results / "items.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    logger.info("per set: %s", json.dumps(per_set, ensure_ascii=False))


if __name__ == "__main__":
    main()
