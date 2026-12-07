"""The J++ expert weights (Ayonrinde and Lindsey, 2026, Methods).

For each block, one weight per expert is learned on the dev items. The objective is the
hit rate of the residual-stream readout at that block alone: a pair (item, intermediate)
is a hit when its rank, with Readout Filtering, is ``k`` or better. Hit rates are taken
within each set and averaged over the sets with equal weight. The search follows the
released J++ code (commit ``d7efc0d``); its details are our design choices:

* **Linear scores.** The readout of ``x`` is ``W_U (g * x) / rms(x)``. Multiplying by
  ``rms(x) > 0`` changes no rank, so the scores ``L_pe = W_U (g * J_e x_p)`` of each
  expert are computed once, and the scores under weights ``w`` are ``sum_e w_e L_pe``.
* **Hit margin.** A pair is a hit exactly when its best candidate score minus the
  ``k``-th largest score is ``>= 0``.
* **Smooth surrogate.** ``sigmoid(margin / (temperature * spread))``, where ``spread`` is
  the standard deviation of the item's scores over the vocabulary, before filtering.
* **Search.** Adam on the negative surrogate, weights kept at unit L2 norm, from three
  starts: all experts equal, the best single expert alone, and the top ``n`` experts
  equal. The exact objective is evaluated every few steps; the iterate with the highest
  exact objective (ties: higher surrogate) is kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Pairs:
    """The (item, intermediate) pairs of a list of items: ``item [Q]`` indexes the items,
    ``candidates [Q, C]`` is padded by repeating the first id, ``group [Q]`` is the set."""

    item: torch.Tensor
    candidates: torch.Tensor
    group: torch.Tensor
    group_names: tuple[str, ...]


def build_pairs(candidates_per_item: list[dict[str, list[int]]], set_names: list[str], device) -> Pairs:
    group_names = tuple(sorted(set(set_names)))
    item, lists, group = [], [], []
    for index, (by_intermediate, set_name) in enumerate(zip(candidates_per_item, set_names, strict=True)):
        for ids in by_intermediate.values():
            item.append(index)
            lists.append(list(ids))
            group.append(group_names.index(set_name))
    width = max(len(ids) for ids in lists)
    padded = [ids + [ids[0]] * (width - len(ids)) for ids in lists]
    return Pairs(torch.tensor(item, device=device), torch.tensor(padded, device=device),
                 torch.tensor(group, device=device), group_names)


def margins(scores: torch.Tensor, pairs: Pairs, excluded: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(best candidate - k-th largest, spread)`` per pair; ``scores [P, V]``, ``excluded [V]``."""
    spread = scores.std(dim=1).detach()
    masked = scores.masked_fill(excluded[None, :], float("-inf"))
    per_pair = masked[pairs.item]
    best = per_pair.gather(1, pairs.candidates).amax(dim=1)
    kth = per_pair.topk(k, dim=1).values[:, -1]
    return best - kth, spread[pairs.item]


def macro_mean(values: torch.Tensor, pairs: Pairs) -> torch.Tensor:
    n_groups = len(pairs.group_names)
    sums = torch.zeros(n_groups, device=values.device, dtype=values.dtype).index_add_(0, pairs.group, values)
    counts = torch.zeros(n_groups, device=values.device, dtype=values.dtype).index_add_(
        0, pairs.group, torch.ones_like(values))
    return (sums / counts).mean()


def weighted_scores(expert_scores: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """``sum_e w_e L_pe``: ``expert_scores [P, E, V]`` -> ``[P, V]``."""
    total = torch.zeros(expert_scores.shape[0], expert_scores.shape[2], device=expert_scores.device)
    for e in range(expert_scores.shape[1]):
        total = total + weights[e] * expert_scores[:, e]
    return total


def single_expert_scores(expert_scores: torch.Tensor, pairs: Pairs, excluded: torch.Tensor, k: int) -> torch.Tensor:
    out = []
    for e in range(expert_scores.shape[1]):
        margin, _ = margins(expert_scores[:, e], pairs, excluded, k)
        out.append(float(macro_mean((margin >= 0).float(), pairs)))
    return torch.tensor(out)


def starting_points(scores: torch.Tensor, top_n: int) -> dict[str, torch.Tensor]:
    n = scores.numel()
    order = sorted(range(n), key=lambda e: (-float(scores[e]), e))
    best = torch.zeros(n)
    best[order[0]] = 1.0
    top = torch.zeros(n)
    top[order[:top_n]] = 1.0
    return {"uniform": torch.ones(n), "select_best": best, "mean_top": top}


@dataclass(frozen=True)
class Learned:
    weights: torch.Tensor  # unit L2, fp32, CPU
    dev_score: float
    start: str
    step: int


def learn_weights(expert_scores: torch.Tensor, pairs: Pairs, excluded: torch.Tensor, jpp_config: dict) -> Learned:
    k = jpp_config["weight_k"]
    starts = starting_points(single_expert_scores(expert_scores, pairs, excluded, k), jpp_config["weight_top_n_start"])
    best: tuple[float, float, Learned] | None = None
    for name, initial in starts.items():
        weights = (initial / initial.norm()).to(expert_scores.device).clone().requires_grad_(True)
        optimizer = torch.optim.Adam([weights], lr=jpp_config["weight_learning_rate"])
        steps = jpp_config["weight_steps"]
        for step in range(steps + 1):
            unit = weights / weights.norm()
            margin, spread = margins(weighted_scores(expert_scores, unit), pairs, excluded, k)
            surrogate = macro_mean(torch.sigmoid(margin / (jpp_config["weight_temperature"] * spread)), pairs)
            if step % jpp_config["weight_exact_every"] == 0 or step == steps:
                exact = float(macro_mean((margin.detach() >= 0).float(), pairs))
                candidate = (exact, float(surrogate.detach()), Learned(unit.detach().cpu().clone(), exact, name, step))
                if best is None or candidate[:2] > best[:2]:
                    best = candidate
            if step == steps:
                break
            optimizer.zero_grad()
            (-surrogate).backward()
            optimizer.step()
    assert best is not None
    return best[2]
