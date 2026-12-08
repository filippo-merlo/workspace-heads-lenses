"""Stage 4, Experiment 2: editing heads.

Two tasks, raw-text prompts, the edit at every position except 0:

* **Verbal report.** For each of the 14 categories, the prompt is
  ``Think of a {category}. Answer in one word:``. The model's top word at the colon is
  the source concept. Every candidate of the category that is not among the model's top
  10 words there, and is not the answer, is a target (one trial each). Success: the target
  becomes the top word. Control: an unrelated swap, the source swapped for a word from a
  fixed list of unrelated nouns, scored against the same target. All 14 categories are
  run and kept here; the report counts only the categories whose answer is a member of
  the category (see ``scripts/stage4_report.py``).
* **Intermediate replacement.** The 90 two-hop prompts. The intermediate is swapped for
  its replacement; success: the answer after the replacement becomes the top word.
  Controls: the answer swapped for the answer after the replacement (can the edit work at
  these heads?), and the intermediate swapped for an unrelated word, scored against the
  answer after the replacement (chance).

For each prompt and lens, the heads are the band's heads that rank the source concept
highest in their own readout at the last prompt token (rank rule of
:mod:`whlens.select`); the controls use the same heads. A trial counts only when the
clean answer is the top word. Words are ranked with formatting tokens removed.

Each lens is run at ``alpha = 1`` with every head count in ``editing.head_counts_curve``
and at ``alpha = 2`` with ``editing.n_heads`` heads. Every trial is written to
``results/stage4/edit_{lens}.jsonl``.

With ``--rank-cutoffs``, the heads are instead every band head whose readout ranks the
source concept at or above each cutoff in ``editing.rank_cutoffs`` (no cap, so the
number of heads differs by trial and lens; it can be zero, and then the model runs
unedited). Each cutoff is run at every strength in ``editing.rank_cutoff_alphas``.
Trials go to ``results/stage4_rank/edit_{lens}.jsonl`` with a ``rank_cutoff`` field.

Usage: python scripts/stage4_edit.py --device cuda:0 --lenses logit j_pre [--rank-cutoffs]
"""

from __future__ import annotations

import argparse
import json
import logging
import random

import torch

from whlens.anchors import Recorder
from whlens.config import REPO_ROOT, load_config
from whlens.edit import HeadSwap, formatting_ids, head_directions, swap_edit, swap_token, word_rank
from whlens.heads import final_norm_gain, head_geometry, head_writes
from whlens.items import ITEMS_DIR, candidate_ids, load_two_hop
from whlens.lenses import LENS_NAMES, LensSums, lens_set
from whlens.model import load_model
from whlens.select import concept_ranks, concept_zscores, heads_within_rank, top_heads

logger = logging.getLogger("stage4_edit")

UNRELATED = ("table", "window", "pencil", "carpet", "engine", "ladder", "button", "pillow", "basket", "mirror")
VERBAL_PROMPT = "Think of a {category}. Answer in one word:"


def build_trials(tokenizer, clean_logits: dict[str, torch.Tensor], formatting_mask: torch.Tensor) -> list[dict]:
    """All trials, in a fixed order; ``clean_logits`` maps each prompt to its last-token logits."""
    rng = random.Random(0)
    trials = []
    categories = json.loads((ITEMS_DIR / "verbal-report.json").read_text())["candidates"]
    for category, words in categories.items():
        prompt = VERBAL_PROMPT.format(category=category)
        logits = clean_logits[prompt]
        top_word = int(logits.float().masked_fill(formatting_mask, float("-inf")).argmax())
        answer = tokenizer.decode([top_word]).strip()
        answer_ids = candidate_ids(tokenizer, answer)
        for word in words:
            ids = candidate_ids(tokenizer, word)
            if not ids:
                logger.warning("verbal report %s: candidate %r has no single-token form", category, word)
                continue
            if set(ids) & set(answer_ids) or word_rank(logits, formatting_mask, ids) <= 10:
                continue
            base = {"task": "verbal_report", "item": category, "prompt": prompt, "selection_concept": answer,
                    "success": word, "baseline": answer}
            trials.append(base | {"variant": "main", "source": answer, "target": word})
            trials.append(base | {"variant": "unrelated", "source": answer, "target": rng.choice(UNRELATED)})
    for entry in load_two_hop():
        base = {"task": "replacement", "item": entry["name"], "prompt": entry["prompt"],
                "selection_concept": entry["intermediate"], "success": entry["swap_answer"], "baseline": entry["answer"]}
        trials.append(base | {"variant": "main", "source": entry["intermediate"], "target": entry["swap_to"]})
        trials.append(base | {"variant": "answer", "source": entry["answer"], "target": entry["swap_answer"]})
        trials.append(base | {"variant": "unrelated", "source": entry["intermediate"], "target": rng.choice(UNRELATED)})
    return trials


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--lenses", nargs="+", choices=LENS_NAMES, required=True)
    parser.add_argument("--rank-cutoffs", action="store_true",
                        help="choose heads by rank cutoff (editing.rank_cutoffs) instead of a fixed count")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    config = load_config()
    edit_config = config["editing"]
    device = torch.device(args.device)
    results = REPO_ROOT / "results" / ("stage4_rank" if args.rank_cutoffs else "stage4")
    results.mkdir(parents=True, exist_ok=True)

    model = load_model(config["model"], args.device)
    tokenizer = model.tokenizer
    gain = final_norm_gain(model).to(device)
    unembed = model.lm_head.weight.float()
    vocab = unembed.shape[0]
    formatting_mask = torch.zeros(vocab, dtype=torch.bool, device=device)
    formatting_mask[formatting_ids(tokenizer, vocab)] = True
    band = list(range(edit_config["band_first"], edit_config["band_last"] + 1))
    band_sites = [(b, h) for b in band for h in range(head_geometry(model, b)[0])]
    # Each setting is (alpha, head count) or, with --rank-cutoffs, (alpha, rank cutoff).
    if args.rank_cutoffs:
        settings = [(a, k) for a in edit_config["rank_cutoff_alphas"] for k in edit_config["rank_cutoffs"]]
    else:
        settings = [(1.0, n) for n in edit_config["head_counts_curve"]] + [(2.0, edit_config["n_heads"])]
    max_heads = len(band_sites) if args.rank_cutoffs else max(n for _, n in settings)

    seed = config["items"]["split_seeds"][0]
    weights = json.loads((REPO_ROOT / "results" / "stage3" / f"jpp_weights_seed{seed}.json").read_text())
    j_sums = LensSums(REPO_ROOT / "artifacts" / "stage2" / "j_sums.safetensors")
    r_sums = LensSums(REPO_ROOT / "artifacts" / "stage2" / "r_sums.safetensors")
    all_lenses = lens_set(j_sums, r_sums, weights, config["jpp"]["min_expert_positions"], device)
    lenses = {name: all_lenses[name] for name in args.lenses}
    del all_lenses, j_sums, r_sums

    prompts = [VERBAL_PROMPT.format(category=c) for c in
               json.loads((ITEMS_DIR / "verbal-report.json").read_text())["candidates"]]
    prompts += [e["prompt"] for e in load_two_hop()]
    clean = {}
    for prompt in dict.fromkeys(prompts):
        ids = model.encode(prompt, max_tokens=config["items"]["max_prompt_tokens"])
        with torch.no_grad(), Recorder(model.blocks, [("z", b) for b in band], root_graph=False) as rec:
            logits = model.logits(ids)[0, -1].float()
        clean[prompt] = {"ids": ids, "logits": logits, "z": {b: rec.activations[("z", b)][0].clone() for b in band}}
    trials = build_trials(tokenizer, {p: c["logits"] for p, c in clean.items()}, formatting_mask)
    logger.info("%d trials", len(trials))

    for lens_name, lens in lenses.items():
        out = open(results / f"edit_{lens_name}.jsonl", "w", buffering=1)  # line-buffered: records reach disk as they are written
        selections: dict[tuple[str, str], list[int]] = {}
        selection_ranks: dict[tuple[str, str], torch.Tensor] = {}
        setting_key = "rank_cutoff" if args.rank_cutoffs else "n_heads"
        for index, trial in enumerate(trials):
            record = {"lens": lens_name, **{k: v for k, v in trial.items() if k != "prompt"}}
            c = clean[trial["prompt"]]
            success_ids = candidate_ids(tokenizer, trial["success"])
            baseline_ids = candidate_ids(tokenizer, trial["baseline"])
            source_token, target_token = swap_token(tokenizer, trial["source"]), swap_token(tokenizer, trial["target"])
            if not success_ids or not baseline_ids or source_token is None or target_token is None:
                for alpha, n in settings:
                    out.write(json.dumps(record | {"alpha": alpha, setting_key: n, "dropped": True}) + "\n")
                continue
            clean_baseline_rank = word_rank(c["logits"], formatting_mask, baseline_ids)
            clean_success_rank = word_rank(c["logits"], formatting_mask, success_ids)
            key = (trial["prompt"], trial["selection_concept"])
            if key not in selections:
                selection_ids = torch.tensor(candidate_ids(tokenizer, trial["selection_concept"]), device=device)
                ranks, zs = [], []
                for b in band:
                    writes = head_writes(model, b, c["z"][b][-1])
                    transported = writes if lens[b] is None else writes @ lens[b].T
                    scores = (transported * gain) @ unembed.T
                    ranks.append(concept_ranks(scores, selection_ids))
                    zs.append(concept_zscores(scores, selection_ids))
                selections[key] = top_heads(torch.cat(ranks).cpu(), torch.cat(zs).cpu(), max_heads).tolist()
                selection_ranks[key] = torch.cat(ranks).cpu()
            chosen = selections[key]
            positions = torch.arange(1, c["ids"].shape[1])
            for alpha, setting in settings:
                if args.rank_cutoffs:
                    within = heads_within_rank(selection_ranks[key], torch.zeros(len(band_sites)), setting)
                    n = len(within)
                    if set(within.tolist()) != set(chosen[:n]):
                        raise RuntimeError("rank-cutoff heads are not a prefix of the ranked heads")
                else:
                    n = setting
                heads_by_block: dict[int, list[int]] = {}
                for site in chosen[:n]:
                    b, h = band_sites[site]
                    heads_by_block.setdefault(b, []).append(h)
                edits, skipped = {}, []
                for b, heads in heads_by_block.items():
                    _, head_dim = head_geometry(model, b)
                    directions = head_directions(model, lens[b], gain, unembed, b, heads, [source_token, target_token])
                    for i, h in enumerate(heads):
                        edit = swap_edit(h, directions[i, 0], directions[i, 1],
                                         c["z"][b][positions, h * head_dim:(h + 1) * head_dim], alpha)
                        if edit is None:
                            skipped.append([b, h])
                        else:
                            edits.setdefault(b, []).append(edit)
                swap = HeadSwap(model, edits, positions)
                with torch.no_grad(), swap:
                    logits = model.logits(c["ids"])[0, -1].float()
                masked = logits.masked_fill(formatting_mask, float("-inf"))
                record_setting = record | {
                    "alpha": alpha, setting_key: setting, "n_heads": n, "dropped": False,
                    "eligible": clean_baseline_rank == 1,
                    "clean_baseline_word_rank": clean_baseline_rank,
                    "clean_success_word_rank": clean_success_rank,
                    "success_word_rank": word_rank(logits, formatting_mask, success_ids),
                    "baseline_word_rank": word_rank(logits, formatting_mask, baseline_ids),
                    "edited_top_word": tokenizer.decode([int(masked.argmax())]),
                    "clean_top_word": tokenizer.decode([int(c["logits"].masked_fill(formatting_mask, float("-inf")).argmax())]),
                    "edit_norm": swap.mean_edit_norm(),
                    "heads": [list(band_sites[s]) for s in chosen[:n]],
                    "head_ranks": [int(selection_ranks[key][s]) for s in chosen[:n]],
                    "skipped_heads": skipped,
                    "source_token": source_token, "target_token": target_token,
                }
                out.write(json.dumps(record_setting, ensure_ascii=False) + "\n")
            if (index + 1) % 50 == 0:
                logger.info("%s: %d/%d trials", lens_name, index + 1, len(trials))
        out.close()


if __name__ == "__main__":
    main()
