"""Batch Active Experimental Design for selecting k calibration anchors from a chemical series.

Compares:
1. Random selection
2. Pure chemical diversity (MaxMin Tanimoto distance)
3. CALM-Cell Joint Chem-Bio Log-Determinant (Greedy MAP-DPP / D-Optimal) selection
"""

from __future__ import annotations

from typing import List
import numpy as np


def select_anchors_random(n_candidates: int, k: int, seed: int = 0) -> List[int]:
    rng = np.random.default_rng(seed)
    k = min(k, n_candidates)
    return rng.choice(n_candidates, size=k, replace=False).tolist()


def select_anchors_maxmin(sim_matrix: np.ndarray, k: int, seed: int = 0) -> List[int]:
    """Kennard-Stone / MaxMin chemical diversity selector on Tanimoto distance (1 - sim)."""
    n = sim_matrix.shape[0]
    k = min(k, n)
    dist = 1.0 - sim_matrix
    rng = np.random.default_rng(seed)
    # Start with compound having highest average similarity (medoid) to anchor the center
    first = int(np.argmax(sim_matrix.mean(axis=1) + rng.normal(0, 1e-6, size=n)))
    selected = [first]

    min_dist_to_selected = dist[first].copy()
    for _ in range(1, k):
        min_dist_to_selected[selected] = -1.0
        nxt = int(np.argmax(min_dist_to_selected))
        selected.append(nxt)
        min_dist_to_selected = np.minimum(min_dist_to_selected, dist[nxt])
    return selected


def select_anchors_joint_logdet(
    chem_sim_matrix: np.ndarray,
    prior_latent_preds: np.ndarray,
    k: int,
    alpha_bio: float = 0.5,
    noise_var: float = 0.05,
) -> List[int]:
    """Greedy D-Optimal / MAP-DPP batch design over joint chemical + foundation-model kernel.

    Maximizes log det(I + K_S / noise_var), selecting k molecules that jointly span:
      - Distinct chemical substructures (chem_sim_matrix)
      - Diverse predicted biological pathway directions from the zero-shot virtual-cell prior
    """
    n = chem_sim_matrix.shape[0]
    k = min(k, n)

    # Cosine/RBF kernel over zero-shot foundation model latent pathway predictions
    z = prior_latent_preds - prior_latent_preds.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    z_norm = z / np.maximum(norms, 1e-8)
    k_bio = 0.5 * (z_norm @ z_norm.T + 1.0)

    joint_kernel = (1.0 - alpha_bio) * chem_sim_matrix + alpha_bio * k_bio
    gram = joint_kernel / max(noise_var, 1e-6) + np.eye(n, dtype=np.float64)
    # Greedy log-det selection is chaotic under near-ties: BLAS-level (~1e-15) differences in the
    # z_norm @ z_norm.T product flipped argmax choices across machines and changed the selected
    # panel entirely. Rounding the Gram matrix makes the selection reproducible across platforms.
    gram = np.round(gram, 9)

    # Fast Cholesky greedy MAP-DPP maximization of log det(gram_S)
    cis = np.zeros((k, n), dtype=np.float64)
    di2s = np.diag(gram).copy()
    selected: List[int] = []

    for it in range(k):
        j = int(np.argmax(di2s))
        selected.append(j)
        if it == k - 1:
            break
        cj = cis[:it, j]
        ei = (gram[j] - cj @ cis[:it]) / np.sqrt(max(di2s[j], 1e-12))
        cis[it] = ei
        di2s -= ei ** 2
        di2s[selected] = -np.inf

    return selected
