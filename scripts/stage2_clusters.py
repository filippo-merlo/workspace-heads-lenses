"""Stage 2, step 1: the J++ clusters (forward passes only).

Ayonrinde and Lindsey (2026, Methods; Appendix I) cluster block-output activations of
1,000 WikiText-103 sequences. Their released code takes the first 1,000 records of the
same loader that gives the fit prompts (so the 64 fit prompts are among them), and keeps
exactly the positions the fit routes. We do the same:

* records: the first ``jpp.cluster_n_prompts`` records of :func:`whlens.corpus.load_records`;
* positions: ``valid_positions(seq_len, fit.skip_first)`` of each record, truncated to
  ``fit.max_tokens`` tokens; a record too short to leave a valid position is skipped and
  counted;
* blocks: every block with a ``post`` fit anchor (all but the last).

The model's activations are bf16, so they are kept in bf16 on the GPU and cast to fp32
only per block, which loses nothing.

Usage: python scripts/stage2_clusters.py --device cuda:0 --out artifacts/stage2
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

from whlens.anchors import Recorder
from whlens.config import load_config
from whlens.corpus import load_records
from whlens.fit import valid_positions
from whlens.model import load_model
from whlens.router import fit_block_router, save_routers

logger = logging.getLogger("stage2_clusters")


def git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                          cwd=Path(__file__).resolve().parents[1]).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    config = load_config()
    fit_config, jpp_config = config["fit"], config["jpp"]

    model = load_model(config["model"], args.device)
    records = load_records(fit_config, jpp_config["cluster_n_prompts"])
    blocks = list(range(model.n_blocks - 1))
    anchors = [("post", b) for b in blocks]
    pooled = {b: [] for b in blocks}
    skipped = 0
    start = time.perf_counter()
    for index, text in enumerate(records):
        ids = model.encode(text, max_tokens=fit_config["max_tokens"])
        try:
            positions = valid_positions(ids.shape[1], fit_config["skip_first"]).to(model.device)
        except ValueError:
            skipped += 1
            continue
        with torch.no_grad(), Recorder(model.blocks, anchors, root_graph=False) as recorder:
            model.forward(ids)
        for b in blocks:
            pooled[b].append(recorder.activations[("post", b)][0, positions].clone())
        if (index + 1) % 100 == 0:
            logger.info("forward %d/%d records", index + 1, len(records))
    n_points = sum(chunk.shape[0] for chunk in pooled[0])
    logger.info("collected %d positions from %d records (%d skipped) in %.0f s",
                n_points, len(records) - skipped, skipped, time.perf_counter() - start)

    routers, cluster_sizes = {}, {}
    for b in blocks:
        activations = torch.cat(pooled.pop(b)).float()
        if not torch.isfinite(activations).all():
            raise FloatingPointError(f"block {b}: non-finite activations")
        router = fit_block_router(activations, jpp_config)
        sizes = torch.bincount(router.assign(activations), minlength=jpp_config["n_experts"])
        routers[b] = router
        cluster_sizes[b] = sizes.tolist()
        logger.info("block %d: cluster sizes %s", b, cluster_sizes[b])
        del activations

    record_hashes = [hashlib.sha256(r.encode()).hexdigest() for r in records]
    metadata = {
        "n_records": len(records),
        "n_skipped": skipped,
        "n_positions": n_points,
        "records_sha256": hashlib.sha256("".join(record_hashes).encode()).hexdigest(),
        "jpp": jpp_config,
        "skip_first": fit_config["skip_first"],
        "max_tokens": fit_config["max_tokens"],
        "git_commit": git_commit(),
    }
    save_routers(routers, args.out / "routers.safetensors", metadata)
    report = metadata | {"cluster_sizes": cluster_sizes, "seconds": time.perf_counter() - start}
    (args.out / "routers.json").write_text(json.dumps(report, indent=2))
    logger.info("saved routers for %d blocks", len(routers))


if __name__ == "__main__":
    main()
