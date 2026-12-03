"""Chemical-series splitting and Transcriptional Cliff mining.

Supports RDKit Morgan fingerprints + Bemis-Murcko scaffolds when RDKit is installed,
with a deterministic SMILES character n-gram Tanimoto fallback for lightweight environments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np

try:
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False


@dataclass
class CliffPair:
    idx_a: int
    idx_b: int
    chem_similarity: float
    lfc_correlation: float
    delta_lfc_norm: float


def compute_chemical_fingerprints(smiles_list: Sequence[str], n_bits: int = 2048) -> np.ndarray:
    """Return binary fingerprint matrix of shape (N, n_bits)."""
    if HAS_RDKIT:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
        fps = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
        for i, smi in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(smi) if smi else None
            if mol is not None:
                fps[i] = gen.GetFingerprintAsNumPy(mol)
        return fps

    # Deterministic SMILES 3/4-gram hashed binary fingerprint fallback
    fps = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        s = f"^{smi or ''}$"
        for k in (2, 3, 4):
            for pos in range(max(0, len(s) - k + 1)):
                gram = s[pos : pos + k]
                bucket = hash(gram) % n_bits
                fps[i, bucket] = 1.0
    return fps


def tanimoto_similarity_matrix(fps: np.ndarray) -> np.ndarray:
    """Compute all-pairs Tanimoto similarity in [0, 1] from binary fingerprints (N, B)."""
    intersection = fps @ fps.T
    bit_counts = fps.sum(axis=1, keepdims=True)
    union = bit_counts + bit_counts.T - intersection
    sim = np.divide(intersection, np.maximum(union, 1e-8))
    np.fill_diagonal(sim, 1.0)
    return sim.astype(np.float32)


def cluster_chemical_series(
    smiles_list: Sequence[str],
    sim_threshold: float = 0.45,
    min_cluster_size: int = 12,
) -> Tuple[Dict[int, List[int]], np.ndarray]:
    """Greedy Taylor-Butina leader clustering on Tanimoto similarity.

    Returns:
        clusters: dict mapping cluster_id -> compound indices (filtered by min_cluster_size)
        sim_matrix: (N, N) Tanimoto similarity matrix
    """
    fps = compute_chemical_fingerprints(smiles_list)
    sim_matrix = tanimoto_similarity_matrix(fps)
    n = len(smiles_list)
    unassigned = set(range(n))
    raw_clusters: List[List[int]] = []

    while unassigned:
        # Pick compound with largest number of unassigned neighbors >= sim_threshold
        best_leader = max(
            unassigned,
            key=lambda i: sum(1 for j in unassigned if sim_matrix[i, j] >= sim_threshold),
        )
        members = [j for j in unassigned if sim_matrix[best_leader, j] >= sim_threshold]
        raw_clusters.append(sorted(members))
        unassigned.difference_update(members)

    clusters = {
        cid: members
        for cid, members in enumerate(sorted(raw_clusters, key=len, reverse=True))
        if len(members) >= min_cluster_size
    }
    return clusters, sim_matrix


def pearson_corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Pearson correlation matrix between rows of a (N, G) and b (M, G)."""
    a_c = a - a.mean(axis=1, keepdims=True)
    b_c = b - b.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(a_c, axis=1, keepdims=True) * np.linalg.norm(b_c, axis=1, keepdims=True).T
    return (a_c @ b_c.T) / np.maximum(denom, 1e-8)


def mine_transcriptional_cliffs(
    sim_matrix: np.ndarray,
    lfc_matrix: np.ndarray,
    indices: Sequence[int] | None = None,
    min_chem_sim: float = 0.65,
    max_lfc_corr: float = 0.20,
    min_effect_norm: float = 1.0,
    subtract_mean_shift: bool = True,
) -> List[CliffPair]:
    """Identify structurally similar compound pairs with divergent transcriptional responses.

    Subtracts the shared mean-shift response by default (matching CellGemma's residual
    modeling) so generic treatment stress does not mask opposite pathway effects.
    """
    idx = np.asarray(indices if indices is not None else np.arange(len(lfc_matrix)))
    sub_sim = sim_matrix[np.ix_(idx, idx)]
    raw_lfc = lfc_matrix[idx]
    sub_lfc = raw_lfc - raw_lfc.mean(axis=0, keepdims=True) if subtract_mean_shift else raw_lfc
    norms = np.linalg.norm(sub_lfc, axis=1)
    corr = pearson_corr_rows(sub_lfc, sub_lfc)

    cliffs: List[CliffPair] = []
    m = len(idx)
    for i in range(m):
        for j in range(i + 1, m):
            if sub_sim[i, j] >= min_chem_sim and corr[i, j] <= max_lfc_corr:
                if max(norms[i], norms[j]) >= min_effect_norm:
                    delta_norm = float(np.linalg.norm(sub_lfc[i] - sub_lfc[j]))
                    cliffs.append(
                        CliffPair(
                            idx_a=int(idx[i]),
                            idx_b=int(idx[j]),
                            chem_similarity=float(sub_sim[i, j]),
                            lfc_correlation=float(corr[i, j]),
                            delta_lfc_norm=delta_norm,
                        )
                    )
    cliffs.sort(key=lambda c: c.delta_lfc_norm, reverse=True)
    return cliffs
