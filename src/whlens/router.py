"""Clusters of block-output activations, for the J++ experts.

Ayonrinde and Lindsey (2026, Methods; Appendix I): for each block, scale each activation
to unit length, subtract the mean, project onto the top 64 principal components, and run
k-means with 8 clusters from a k-means++ start. Each fit position then goes to the expert
of its nearest centroid. The steps below follow their released code: the principal
components come from the covariance of the unit-length activations, and k-means is
Lloyd's algorithm on the projections.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BlockRouter:
    """The routing of one block: ``mean [d_model]``, ``components [d_model, D]``,
    ``centroids [E, D]``, all fp32."""

    mean: torch.Tensor
    components: torch.Tensor
    centroids: torch.Tensor

    def project(self, activations: torch.Tensor) -> torch.Tensor:
        """Unit length, centred, projected: ``[..., d_model] -> [..., D]``."""
        x = activations.float()
        x = x / x.norm(dim=-1, keepdim=True)
        return (x - self.mean.to(x.device)) @ self.components.to(x.device)

    def assign(self, activations: torch.Tensor) -> torch.Tensor:
        """Expert index of each activation, ``[n] -> long [n]``."""
        projected = self.project(activations)
        return torch.cdist(projected, self.centroids.to(projected.device)).argmin(dim=-1)


def fit_pca(points: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(mean, components)`` from the covariance of ``points [P, N]``, top ``dim`` first."""
    n_points, width = points.shape
    if not 0 < dim <= width:
        raise ValueError(f"pca dim {dim} out of range for width {width}")
    mean = points.mean(dim=0)
    centred = points - mean
    covariance = centred.T @ centred / (n_points - 1)
    _, eigenvectors = torch.linalg.eigh(covariance)  # ascending eigenvalues
    return mean, eigenvectors[:, -dim:].flip(dims=[1])


def _kmeans_plusplus(points: torch.Tensor, k: int, generator: torch.Generator) -> torch.Tensor:
    first = int(torch.randint(points.shape[0], (1,), generator=generator, device=points.device))
    centroids = [points[first]]
    for _ in range(k - 1):
        squared = torch.cdist(points, torch.stack(centroids)).pow(2).min(dim=1).values
        if not bool((squared > 0).any()):
            raise ValueError("every point coincides with a chosen centroid")
        centroids.append(points[int(torch.multinomial(squared, 1, generator=generator))])
    return torch.stack(centroids)


def kmeans(
    points: torch.Tensor, k: int, *, seed: int, max_iterations: int, tolerance: float
) -> torch.Tensor:
    """Lloyd's k-means from a k-means++ start; returns the centroids ``[k, D]``.

    An empty cluster is re-seeded to the point farthest from its centroid, as in the
    released J++ code.
    """
    if points.shape[0] < k:
        raise ValueError(f"need at least {k} points, got {points.shape[0]}")
    generator = torch.Generator(device=points.device).manual_seed(seed)
    centroids = _kmeans_plusplus(points, k, generator)
    for _ in range(max_iterations):
        distances = torch.cdist(points, centroids)
        labels = distances.argmin(dim=1)
        updated = []
        for cluster in range(k):
            members = labels == cluster
            if members.any():
                updated.append(points[members].mean(dim=0))
            else:
                updated.append(points[int(distances.gather(1, labels[:, None]).argmax())])
        updated = torch.stack(updated)
        shift = (updated - centroids).norm(dim=1).max()
        centroids = updated
        if shift < tolerance:
            break
    return centroids


def fit_block_router(activations: torch.Tensor, jpp_config: dict) -> BlockRouter:
    """The router of one block from its activations at the fit positions ``[P, d_model]``."""
    x = activations.float()
    x = x / x.norm(dim=-1, keepdim=True)
    mean, components = fit_pca(x, jpp_config["pca_dim"])
    centroids = kmeans(
        (x - mean) @ components,
        jpp_config["n_experts"],
        seed=jpp_config["kmeans_seed"],
        max_iterations=jpp_config["kmeans_max_iterations"],
        tolerance=jpp_config["kmeans_tolerance"],
    )
    return BlockRouter(mean=mean, components=components, centroids=centroids)


def save_routers(routers: dict[int, BlockRouter], path, metadata: dict) -> None:
    """Write the routers of several blocks to one safetensors file."""
    import json

    from safetensors.torch import save_file

    tensors = {}
    for block, router in routers.items():
        tensors[f"mean.{block}"] = router.mean.contiguous().cpu()
        tensors[f"components.{block}"] = router.components.contiguous().cpu()
        tensors[f"centroids.{block}"] = router.centroids.contiguous().cpu()
    save_file(tensors, str(path), metadata={"info": json.dumps(metadata)})


def load_routers(path) -> tuple[dict[int, BlockRouter], dict]:
    """The routers and metadata written by :func:`save_routers`."""
    import json

    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), framework="pt") as handle:
        info = json.loads(handle.metadata()["info"])
    tensors = load_file(str(path))
    blocks = sorted({int(key.split(".")[1]) for key in tensors})
    routers = {
        b: BlockRouter(mean=tensors[f"mean.{b}"], components=tensors[f"components.{b}"],
                       centroids=tensors[f"centroids.{b}"])
        for b in blocks
    }
    return routers, info
