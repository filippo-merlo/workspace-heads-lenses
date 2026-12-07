"""Stage 2, step 2: one shard of the J run or the R run.

A shard is a contiguous slice of the fit prompts: shard ``i`` of ``n`` takes prompts
``i * P / n .. (i + 1) * P / n`` (``P`` must divide evenly). The shard's running sums
(:class:`whlens.fit.FitSums`) are saved with the indices and SHA-256 of its prompts, so
the merge can check that every prompt was used exactly once.

* J run: plain gradient, ``pre`` and ``post`` anchors.
* R run: LRP rules, the same anchors, plus the J++ expert sums at every ``post`` anchor,
  routed by the clusters of step 1.

Usage:
  python scripts/stage2_fit.py --run j --shard 0 --n-shards 8 --device cuda:0 \
      --out artifacts/stage2/shards/j_0.safetensors [--routers artifacts/stage2/routers.safetensors]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import time
from pathlib import Path

import torch

from whlens.config import load_config
from whlens.corpus import load_records
from whlens.fit import FitSums, add_prompt, fit_anchors
from whlens.model import load_model
from whlens.router import load_routers

logger = logging.getLogger("stage2_fit")


def git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                          cwd=Path(__file__).resolve().parents[1]).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", choices=["j", "r"], required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--n-shards", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--routers", type=Path, help="required for the R run")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    config = load_config()
    fit_config = config["fit"]
    lrp = args.run == "r"

    n_prompts = fit_config["n_prompts"]
    if n_prompts % args.n_shards or not 0 <= args.shard < args.n_shards:
        raise ValueError(f"cannot take shard {args.shard} of {args.n_shards} from {n_prompts} prompts")
    size = n_prompts // args.n_shards
    indices = list(range(args.shard * size, (args.shard + 1) * size))

    routers, router_info = None, None
    expert_blocks: list[int] = []
    if lrp:
        if args.routers is None:
            raise ValueError("the R run needs --routers")
        routers, router_info = load_routers(args.routers)
        expert_blocks = sorted(routers)

    model = load_model(config["model"], args.device)
    if lrp and expert_blocks != list(range(model.n_blocks - 1)):
        raise ValueError(f"routers cover blocks {expert_blocks}, need every post anchor")
    records = load_records(fit_config, n_prompts)
    fit = FitSums.empty(fit_anchors(model.n_blocks), model.d_model, lrp=lrp, expert_blocks=expert_blocks,
                        n_experts=config["jpp"]["n_experts"], device=model.device)
    seconds = []
    for index in indices:
        ids = model.encode(records[index], max_tokens=fit_config["max_tokens"])
        if ids.shape[1] != fit_config["max_tokens"]:
            raise ValueError(f"prompt {index} has {ids.shape[1]} tokens, expected {fit_config['max_tokens']}")
        start = time.perf_counter()
        add_prompt(model, ids, fit, skip_first=fit_config["skip_first"], dim_batch=fit_config["dim_batch"],
                   routers=routers)
        torch.cuda.synchronize(model.device)
        seconds.append(time.perf_counter() - start)
        logger.info("run %s shard %d: prompt %d done in %.0f s", args.run, args.shard, index, seconds[-1])

    for anchor, total in fit.sums.items():
        if not torch.isfinite(total).all():
            raise FloatingPointError(f"non-finite sums at {anchor}")
    for block, total in fit.expert_sums.items():
        if not torch.isfinite(total).all():
            raise FloatingPointError(f"non-finite expert sums at block {block}")

    metadata = {
        "run": args.run,
        "shard": args.shard,
        "n_shards": args.n_shards,
        "prompt_indices": indices,
        "prompt_sha256": [hashlib.sha256(records[i].encode()).hexdigest() for i in indices],
        "fit": fit_config,
        "routers_sha256": (hashlib.sha256(args.routers.read_bytes()).hexdigest() if lrp else None),
        "seconds_per_prompt": seconds,
        "peak_gpu_gib": torch.cuda.max_memory_allocated(model.device) / 2**30,
        "git_commit": git_commit(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_suffix(".partial")
    fit.save(partial, metadata)
    partial.rename(args.out)
    logger.info("saved %s: %s", args.out, json.dumps({k: metadata[k] for k in ("run", "shard", "peak_gpu_gib")}))


if __name__ == "__main__":
    main()
