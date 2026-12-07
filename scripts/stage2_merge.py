"""Stage 2, step 3: merge the shards of each run and check them.

For each run (J and R):

1. Every fit prompt is used exactly once across the shards, with the SHA-256 the
   corpus gives now, and every shard ran with the same settings and code.
2. The merged sums are finite.
3. Repeat check: the last shard was run a second time from scratch. The two runs are
   compared anchor by anchor, as the largest absolute difference relative to the largest
   absolute entry of that anchor's sum.
4. R run only: the experts weighted by their counts add up to the pooled ``post`` sums,
   and the number of fit positions per expert is recorded (the J++ code drops an expert
   with fewer than ``jpp.min_expert_positions``; that rule is applied when the weights
   are learned, in Stage 3).

The merged sums are written to ``artifacts/stage2/{j,r}_sums.safetensors`` and the checks
to ``results/stage2/merge.json``.

Usage: python scripts/stage2_merge.py --shards artifacts/stage2/shards --n-shards 8 \
    --out artifacts/stage2 --report results/stage2/merge.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import torch

from whlens.config import load_config
from whlens.corpus import load_records
from whlens.fit import FitSums

logger = logging.getLogger("stage2_merge")

SAME_ACROSS_SHARDS = ("run", "n_shards", "fit", "routers_sha256", "git_commit")


def relative_difference(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / a.abs().max())


def merge_run(run: str, shard_dir: Path, n_shards: int, expected_sha: list[str]) -> tuple[FitSums, dict]:
    merged, infos = None, []
    for shard in range(n_shards):
        fit, info = FitSums.load(shard_dir / f"{run}_{shard}.safetensors")
        infos.append(info)
        merged = fit if merged is None else merged.merge(fit)
        del fit
    for key in SAME_ACROSS_SHARDS:
        values = {json.dumps(info[key], sort_keys=True) for info in infos}
        if len(values) != 1:
            raise ValueError(f"run {run}: shards differ in {key}: {values}")
    indices = [i for info in infos for i in info["prompt_indices"]]
    if sorted(indices) != list(range(len(expected_sha))):
        raise ValueError(f"run {run}: prompts used {sorted(indices)}")
    for info in infos:
        for index, sha in zip(info["prompt_indices"], info["prompt_sha256"], strict=True):
            if sha != expected_sha[index]:
                raise ValueError(f"run {run}: prompt {index} hash differs from the corpus")
    if merged.n_prompts != len(expected_sha):
        raise ValueError(f"run {run}: merged {merged.n_prompts} prompts")
    for anchor, total in merged.sums.items():
        if not torch.isfinite(total).all():
            raise FloatingPointError(f"run {run}: non-finite sums at {anchor}")
    for block, total in merged.expert_sums.items():
        if not torch.isfinite(total).all():
            raise FloatingPointError(f"run {run}: non-finite expert sums at block {block}")
    seconds = [s for info in infos for s in info["seconds_per_prompt"]]
    report = {
        "n_prompts": merged.n_prompts,
        "n_positions": merged.n_positions,
        "git_commit": infos[0]["git_commit"],
        "routers_sha256": infos[0]["routers_sha256"],
        "seconds_per_prompt_mean": sum(seconds) / len(seconds),
        "gpu_hours": sum(seconds) / 3600,
        "peak_gpu_gib_max": max(info["peak_gpu_gib"] for info in infos),
    }
    return merged, report


def repeat_check(run: str, shard_dir: Path, n_shards: int) -> dict:
    name = f"{run}_{n_shards - 1}"
    first, first_info = FitSums.load(shard_dir / f"{name}.safetensors")
    second, second_info = FitSums.load(shard_dir / f"{name}_repeat.safetensors")
    if first_info["prompt_sha256"] != second_info["prompt_sha256"]:
        raise ValueError(f"{name}: the repeat used other prompts")
    pooled = {f"{k}.{b}": relative_difference(first.sums[(k, b)], second.sums[(k, b)]) for (k, b) in first.sums}
    experts = {str(b): relative_difference(first.expert_sums[b], second.expert_sums[b]) for b in first.expert_sums}
    counts_equal = all(torch.equal(first.expert_counts[b], second.expert_counts[b]) for b in first.expert_counts)
    bitwise = all(torch.equal(first.sums[a], second.sums[a]) for a in first.sums)
    return {
        "shard": name,
        "bitwise_equal_pooled": bitwise,
        "max_relative_difference_pooled": max(pooled.values()),
        "max_relative_difference_experts": max(experts.values()) if experts else None,
        "expert_counts_equal": counts_equal,
        "per_anchor": pooled,
    }


def expert_checks(fit: FitSums) -> dict:
    worst, counts = 0.0, {}
    for block, expert_sums in fit.expert_sums.items():
        pooled = fit.sums[("post", block)]
        worst = max(worst, relative_difference(pooled, expert_sums.sum(0)))
        counts[str(block)] = fit.expert_counts[block].tolist()
        if int(fit.expert_counts[block].sum()) != fit.n_positions:
            raise ValueError(f"block {block}: expert counts add up to {int(fit.expert_counts[block].sum())}")
    return {"max_relative_difference_experts_vs_pooled_post": worst, "fit_positions_per_expert": counts}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--n-shards", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    config = load_config()
    records = load_records(config["fit"], config["fit"]["n_prompts"])
    expected_sha = [hashlib.sha256(r.encode()).hexdigest() for r in records]

    report = {}
    for run in ("j", "r"):
        merged, report[run] = merge_run(run, args.shards, args.n_shards, expected_sha)
        report[run]["repeat"] = repeat_check(run, args.shards, args.n_shards)
        if run == "r":
            report[run] |= expert_checks(merged)
        merged.save(args.out / f"{run}_sums.safetensors",
                    {"run": run, "git_commit": report[run]["git_commit"],
                     "routers_sha256": report[run]["routers_sha256"]})
        logger.info("run %s: %s", run, {k: v for k, v in report[run].items() if k != "repeat"})
        del merged
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
