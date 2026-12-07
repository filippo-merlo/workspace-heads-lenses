"""Stage 1 checks on Qwen3.5-9B: head sums, fit timing, and the width check.

1. Head sums. On 4 fit prompts, the heads' writes of every block must add up to the
   token mixer's output.
2. Timing pilot. Two prompts each through the J run and the R run (all anchors, and the
   J++ expert sums in the R run), with the dim_batch of the study config. Records
   seconds per prompt and peak GPU memory. The two-prompt sums are saved for step 3.
3. Width check. On 20 WikiText records outside the fit and cluster sets, read every head
   at the last token and choose the top 64 heads for 100 random concept tokens, with the
   rank rule and with a cosine rule. A fair rule picks DeltaNet heads at their base rate
   (768 of 896 heads; 384 of the 448 heads in the editing band).

Usage: python scripts/stage1_checks.py --device cuda:0 --out results/stage1
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch

from whlens.anchors import Recorder
from whlens.config import load_config
from whlens.corpus import load_records
from whlens.fit import FitSums, add_prompt, fit_anchors, valid_positions
from whlens.heads import final_norm_gain, head_geometry, head_writes, output_weight
from whlens.model import ATTENTION, load_model
from whlens.router import fit_block_router
from whlens.select import concept_ranks, concept_zscores, top_heads

logger = logging.getLogger("stage1")


def head_sum_check(model, prompts) -> dict:
    worst_exact, worst_model = 0.0, 0.0
    for ids in prompts:
        mixer_out, handles = {}, []
        for b, block in enumerate(model.blocks):
            mixer = block.self_attn if model.block_types[b] == ATTENTION else block.linear_attn
            handles.append(mixer.register_forward_hook(
                lambda _m, _a, out, _b=b: mixer_out.__setitem__(_b, out[0] if isinstance(out, tuple) else out)))
        with torch.no_grad(), Recorder(model.blocks, [("z", b) for b in range(model.n_blocks)], root_graph=False) as rec:
            model.forward(ids)
        for h in handles:
            h.remove()
        for b in range(model.n_blocks):
            z = rec.activations[("z", b)][0]
            summed = head_writes(model, b, z).sum(-2)
            exact = z.float() @ output_weight(model, b).float().T
            scale = exact.norm(dim=-1).max()
            worst_exact = max(worst_exact, float((summed - exact).norm(dim=-1).max() / scale))
            worst_model = max(worst_model, float((summed - mixer_out[b][0].float()).norm(dim=-1).max() / scale))
    return {"max_relative_error_vs_fp32_projection": worst_exact,
            "max_relative_error_vs_model_bf16_output": worst_model}


def timing(model, config, prompts, *, lrp: bool, routers) -> tuple[FitSums, dict]:
    fit_config = config["fit"]
    expert_blocks = sorted(routers) if lrp else []
    fit = FitSums.empty(fit_anchors(model.n_blocks), model.d_model, lrp=lrp, expert_blocks=expert_blocks,
                        n_experts=config["jpp"]["n_experts"], device=model.device)
    torch.cuda.reset_peak_memory_stats(model.device)
    seconds = []
    for ids in prompts:
        torch.cuda.synchronize(model.device)
        start = time.perf_counter()
        add_prompt(model, ids, fit, skip_first=fit_config["skip_first"], dim_batch=fit_config["dim_batch"],
                   routers=routers if lrp else None)
        torch.cuda.synchronize(model.device)
        seconds.append(time.perf_counter() - start)
    for anchor, total in fit.sums.items():
        if not torch.isfinite(total).all():
            raise FloatingPointError(f"non-finite sums at {anchor}")
    return fit, {"lrp": lrp, "seconds_per_prompt": seconds, "dim_batch": fit_config["dim_batch"],
                 "peak_gpu_gib": torch.cuda.max_memory_allocated(model.device) / 2**30}


def pilot_routers(model, config, prompts) -> dict:
    """Routers fitted on the pilot prompts only; used for timing, not for the study."""
    positions = valid_positions(prompts[0].shape[1], config["fit"]["skip_first"]).to(model.device)
    anchors = [("post", b) for b in range(model.n_blocks - 1)]
    pooled = {a: [] for a in anchors}
    for ids in prompts:
        with torch.no_grad(), Recorder(model.blocks, anchors, root_graph=False) as rec:
            model.forward(ids)
        for a in anchors:
            pooled[a].append(rec.activations[a][0, positions].float())
    return {b: fit_block_router(torch.cat(pooled[("post", b)]), config["jpp"]) for (_, b) in anchors}


def width_check(model, config, prompts, lenses: dict, n_concepts: int, k: int) -> dict:
    band = range(config["editing"]["band_first"], config["editing"]["band_last"] + 1)
    sites = [(b, h) for b in range(model.n_blocks) for h in range(head_geometry(model, b)[0])]
    is_deltanet = torch.tensor([model.block_types[b] != ATTENTION for b, _ in sites])
    in_band = torch.tensor([b in band for b, _ in sites])
    generator = torch.Generator().manual_seed(0)
    concepts = torch.randperm(model.lm_head.weight.shape[0], generator=generator)[:n_concepts]
    gain = final_norm_gain(model)
    unembed = model.lm_head.weight.float()
    results = {}
    for name, lens in lenses.items():
        shares = {"rank_all": [], "rank_band": [], "cosine_all": [], "cosine_band": []}
        for ids in prompts:
            with torch.no_grad(), Recorder(model.blocks, [("z", b) for b in range(model.n_blocks)], root_graph=False) as rec:
                model.forward(ids)
            scores, cosines = [], []
            directions = (unembed[concepts.to(unembed.device)] * gain)  # [C, d_model]
            for b in range(model.n_blocks):
                z = rec.activations[("z", b)][0, -1].float()
                writes = head_writes(model, b, z)  # [n_heads, d_model]
                transported = writes if lens is None else writes @ lens[b].float().T
                scores.append((transported * gain) @ unembed.T)
                n_heads, head_dim = head_geometry(model, b)
                pulled = directions if lens is None else directions @ lens[b].float()  # J^T (g * W_U[c])
                w_o = output_weight(model, b).float().reshape(-1, n_heads, head_dim)
                a = torch.einsum("cd,dhk->chk", pulled, w_o)  # [C, n_heads, head_dim]
                z_heads = z.reshape(n_heads, head_dim)
                cosines.append(torch.nn.functional.cosine_similarity(a, z_heads[None], dim=-1))  # [C, n_heads]
            scores = torch.cat(scores)  # [896, V]
            cosines = torch.cat(cosines, dim=1)  # [C, 896]
            for c_index, concept in enumerate(concepts.tolist()):
                candidates = torch.tensor([concept], device=scores.device)
                ranks = concept_ranks(scores, candidates).cpu()
                zs = concept_zscores(scores, candidates).cpu()
                chosen_all = top_heads(ranks, zs, k)
                band_index = torch.nonzero(in_band).flatten()
                chosen_band = band_index[top_heads(ranks[band_index], zs[band_index], k)]
                cos = cosines[c_index].cpu()
                cos_all = torch.argsort(cos, descending=True)[:k]
                cos_band = band_index[torch.argsort(cos[band_index], descending=True)[:k]]
                shares["rank_all"].append(float(is_deltanet[chosen_all].float().mean()))
                shares["rank_band"].append(float(is_deltanet[chosen_band].float().mean()))
                shares["cosine_all"].append(float(is_deltanet[cos_all].float().mean()))
                shares["cosine_band"].append(float(is_deltanet[cos_band].float().mean()))
        results[name] = {key: sum(v) / len(v) for key, v in shares.items()}
    results["base_rate_all"] = float(is_deltanet.float().mean())
    results["base_rate_band"] = float(is_deltanet[in_band].float().mean())
    results["n_prompts"], results["n_concepts"], results["k"] = len(prompts), n_concepts, k
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dim-batch", type=int, required=True,
                        help="Jacobian rows per backward pass; changes speed and memory only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    config = load_config()
    config["fit"]["dim_batch"] = args.dim_batch
    fit_config = config["fit"]

    model = load_model(config["model"], args.device)
    records = load_records(fit_config, config["jpp"]["cluster_n_prompts"] + 20)
    fit_ids = [model.encode(r, max_tokens=fit_config["max_tokens"]) for r in records[: fit_config["n_prompts"]]]
    lengths = sorted({ids.shape[1] for ids in fit_ids})
    report = {"fit_prompt_lengths": lengths}
    if lengths != [fit_config["max_tokens"]]:
        raise ValueError(f"fit prompts have lengths {lengths}, expected all {fit_config['max_tokens']}")

    report["head_sums"] = head_sum_check(model, fit_ids[:4])
    logger.info("head sums: %s", report["head_sums"])

    routers = pilot_routers(model, config, fit_ids[:2])
    j_fit, report["timing_j"] = timing(model, config, fit_ids[:2], lrp=False, routers=None)
    logger.info("J timing: %s", report["timing_j"])
    _, report["timing_r"] = timing(model, config, fit_ids[:2], lrp=True, routers=routers)
    logger.info("R timing: %s", report["timing_r"])

    pilot_pre = {b: j_fit.lens(("pre", b)) for b in range(model.n_blocks)}
    held_out = [model.encode(r, max_tokens=fit_config["max_tokens"]) for r in records[-20:]]
    report["width_check"] = width_check(model, config, held_out, {"logit": None, "j_pre_pilot": pilot_pre},
                                        n_concepts=100, k=config["editing"]["n_heads"])
    logger.info("width check: %s", report["width_check"])
    (args.out / "checks.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
