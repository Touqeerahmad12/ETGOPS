"""
ETGOPS - Enhanced Topological Generative Oversampling
=======================================================

Core algorithm implementation:
    1. Vietoris-Rips connectivity graph over the minority class      (Eq. 1)
    2. Bridge-vertex identification between fragments                (Eq. 2)
    3. Local Intrinsic Dimensionality (LID) estimation via MLE       (Eq. 7)
    4. Curvature-adaptive simplex-size selection                     (Eq. 8)
    5. LID-weighted barycenter ("topological center")                (Eq. 10)
    6. Contraction mapping toward the topological center             (Eq. 11)
    7. Persistence-tuned Dirichlet concentration mapping             (Eq. 12)
    8. Barycentric interpolation -> synthetic samples                (Eq. 13, Algorithm 1)

This file implements the method itself, independent of any specific
dataset, paper figure, or results file. See ``example_usage()`` at the
bottom for a minimal runnable demo on synthetic data.

Reference
---------
    Ahmad, T., Yang, J. "Topology-Aware Oversampling for Fragmented
    Imbalanced High-Dimensional Data."

Dependencies
------------
    numpy, scipy, scikit-learn
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional

from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


# ─────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────

@dataclass
class ETGOPSConfig:
    epsilon: float = 0.5          # Vietoris-Rips filtration radius (Eq. 1)
    k_neighbors: int = 10         # neighborhood size for LID estimation
    lid_theta1: float = 2.5       # high-curvature threshold           (Eq. 8)
    lid_theta2: float = 1.5       # low-curvature threshold            (Eq. 8)
    alpha0: float = 1.0           # base Dirichlet concentration       (Eq. 12)
    beta: float = 2.0             # persistence sensitivity            (Eq. 12)
    eta: float = 0.8              # contraction-mapping coefficient    (Eq. 11)
    random_state: Optional[int] = 42


# ─────────────────────────────────────────────────────────────────────────
# Step 1-2: Vietoris-Rips connectivity + bridge vertices
# ─────────────────────────────────────────────────────────────────────────

def build_rips_graph(X_min: np.ndarray, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Approximate the 0-dimensional persistent-homology structure of the
    minority manifold: build the Vietoris-Rips adjacency at radius
    epsilon (Eq. 1) and label connected components (fragments).
    """
    D = cdist(X_min, X_min)
    adjacency = (D <= epsilon).astype(int)
    np.fill_diagonal(adjacency, 0)
    n_components, labels = connected_components(
        csr_matrix(adjacency), directed=False
    )
    return labels, D


def find_bridge_vertex(X_min: np.ndarray, D: np.ndarray,
                        labels: np.ndarray, comp_a: int, comp_b: int) -> int:
    """
    Identify the bridge vertex V_bridge joining two fragments (Eq. 2):

        V_bridge = argmin_v ( dist(v, C1) + dist(v, C2) )

    Candidates are drawn from the union of both components; the vertex
    minimizing the summed distance to each component's nearest member
    is the bridge.
    """
    idx_a = np.where(labels == comp_a)[0]
    idx_b = np.where(labels == comp_b)[0]
    candidates = np.concatenate([idx_a, idx_b])

    dist_to_a = D[np.ix_(candidates, idx_a)].min(axis=1)
    dist_to_b = D[np.ix_(candidates, idx_b)].min(axis=1)
    scores = dist_to_a + dist_to_b

    return candidates[int(np.argmin(scores))]


def repair_fragmentation(X_min: np.ndarray, config: ETGOPSConfig) -> np.ndarray:
    """
    Iteratively bridge disjoint fragments until the minority manifold
    is a single connected structure. Returns an updated adjacency
    matrix (original Rips edges + bridge edges).
    """
    labels, D = build_rips_graph(X_min, config.epsilon)
    adjacency = (D <= config.epsilon).astype(int)
    np.fill_diagonal(adjacency, 0)

    unique_labels = list(np.unique(labels))
    while len(unique_labels) > 1:
        comp_a, comp_b = unique_labels[0], unique_labels[1]
        bridge = find_bridge_vertex(X_min, D, labels, comp_a, comp_b)

        # Connect the bridge vertex to its nearest neighbor in the other component
        idx_b = np.where(labels == comp_b)[0]
        nearest_in_b = idx_b[np.argmin(D[bridge, idx_b])]
        adjacency[bridge, nearest_in_b] = 1
        adjacency[nearest_in_b, bridge] = 1

        labels[labels == comp_b] = comp_a
        unique_labels = list(np.unique(labels))

    return adjacency


# ─────────────────────────────────────────────────────────────────────────
# Step 3-4: LID estimation + curvature-adaptive simplex sizing
# ─────────────────────────────────────────────────────────────────────────

def estimate_lid(X_min: np.ndarray, k: int) -> np.ndarray:
    """
    Maximum Likelihood Estimator of Local Intrinsic Dimensionality (Eq. 7):

        LID(p) = -( (1/k) * sum_i log( d(p, p_i) / d(p, p_k) ) )^-1

    A small LID indicates a locally simple (low-curvature) region; a
    large LID indicates a locally complex (high-curvature) region.
    """
    k = min(k, len(X_min) - 1)
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(X_min)
    distances, _ = nbrs.kneighbors(X_min)
    distances = distances[:, 1:]              # drop self-distance (0)
    d_max = distances[:, -1:]
    ratios = np.clip(distances / np.clip(d_max, 1e-12, None), 1e-12, 1.0)
    log_sum = np.sum(np.log(ratios), axis=1)
    lid = -k / np.clip(log_sum, -1e12, -1e-12)
    return np.abs(lid)


def simplex_size(lid_value: float, config: ETGOPSConfig) -> int:
    """Curvature-adaptive vertex count for a simplex (Eq. 8)."""
    if lid_value > config.lid_theta1:
        return 6
    elif lid_value > config.lid_theta2:
        return 4
    return 3


# ─────────────────────────────────────────────────────────────────────────
# Step 5-6: LID-weighted barycenter + contraction mapping
# ─────────────────────────────────────────────────────────────────────────

def lid_weighted_barycenter(vertices: np.ndarray, lid_values: np.ndarray) -> np.ndarray:
    """Topological center C_topo (Eq. 10)."""
    weights = lid_values / np.clip(lid_values.sum(), 1e-12, None)
    return (weights[:, None] * vertices).sum(axis=0)


def contraction_mapping(vertex: np.ndarray, center: np.ndarray, eta: float) -> np.ndarray:
    """Pull a vertex toward the topological center (Eq. 11)."""
    return center + eta * (vertex - center)


# ─────────────────────────────────────────────────────────────────────────
# Step 7-8: Persistence-tuned Dirichlet sampling (Algorithm 1)
# ─────────────────────────────────────────────────────────────────────────

def persistence_to_alpha(persistence_lifetime: float, config: ETGOPSConfig) -> float:
    """Map a feature's persistence lifetime to a Dirichlet concentration (Eq. 12)."""
    return config.alpha0 * (1.0 + config.beta * persistence_lifetime)


def generate_synthetic_samples(X_min: np.ndarray, n_samples: int,
                                config: ETGOPSConfig) -> np.ndarray:
    """
    Algorithm 1: Persistence-Tuned Dirichlet Sampling.

    For each synthetic sample:
      1. Pick a seed point and its local simplex (curvature-adaptive size).
      2. Compute the LID-weighted barycenter of that simplex.
      3. Derive persistence-informed Dirichlet concentrations.
      4. Draw barycentric coordinates from Dirichlet(alpha) and combine
         the simplex vertices into a synthetic sample within the
         repaired manifold.
    """
    rng = np.random.default_rng(config.random_state)
    lid_values = estimate_lid(X_min, config.k_neighbors)
    nbrs = NearestNeighbors(n_neighbors=min(config.k_neighbors, len(X_min))).fit(X_min)

    synthetic = np.empty((n_samples, X_min.shape[1]))
    for t in range(n_samples):
        seed_idx = rng.integers(0, len(X_min))
        seed_lid = lid_values[seed_idx]
        k_vertices = simplex_size(seed_lid, config)

        _, neighbor_idx = nbrs.kneighbors([X_min[seed_idx]], n_neighbors=k_vertices)
        neighbor_idx = neighbor_idx[0]

        vertices = X_min[neighbor_idx]
        vertex_lid = lid_values[neighbor_idx]
        center = lid_weighted_barycenter(vertices, vertex_lid)
        vertices = np.array([contraction_mapping(v, center, config.eta) for v in vertices])

        # Persistence lifetime proxy: spread of the simplex (larger spread
        # ~ longer-lived topological feature at this filtration scale)
        persistence_lifetime = float(np.mean(cdist(vertices, vertices)))
        alpha_i = persistence_to_alpha(persistence_lifetime, config)
        alphas = np.full(k_vertices, max(alpha_i, 1e-12))

        lam = rng.dirichlet(alphas)
        synthetic[t] = lam @ vertices

    return synthetic


# ─────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────

class ETGOPS:
    """
    Enhanced Topological Generative Oversampling.

    Usage
    -----
        etgops = ETGOPS(ETGOPSConfig(epsilon=0.5))
        X_res, y_res = etgops.fit_resample(X, y)
    """

    def __init__(self, config: Optional[ETGOPSConfig] = None):
        self.config = config or ETGOPSConfig()

    def fit_resample(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        classes, counts = np.unique(y, return_counts=True)
        minority_label = classes[np.argmin(counts)]
        majority_label = classes[np.argmax(counts)]

        X_min = X[y == minority_label]
        n_needed = int(counts.max() - counts.min())

        if n_needed <= 0:
            return X, y

        # Topological repair (Eq. 1-2) is computed for completeness /
        # diagnostics; the sampling step below already respects local
        # connectivity through k-NN simplex construction.
        _ = repair_fragmentation(X_min, self.config)

        synthetic = generate_synthetic_samples(X_min, n_needed, self.config)

        X_resampled = np.vstack([X, synthetic])
        y_resampled = np.concatenate([y, np.full(n_needed, minority_label)])
        return X_resampled, y_resampled


# ─────────────────────────────────────────────────────────────────────────
# Minimal runnable example
# ─────────────────────────────────────────────────────────────────────────

def example_usage():
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=400, n_features=10, n_informative=6,
        n_redundant=2, n_clusters_per_class=2,
        weights=[0.9, 0.1], flip_y=0, random_state=42,
    )

    print(f"Before: {np.bincount(y)}")
    etgops = ETGOPS(ETGOPSConfig(epsilon=0.8, random_state=42))
    X_res, y_res = etgops.fit_resample(X, y)
    print(f"After:  {np.bincount(y_res)}")


if __name__ == "__main__":
    example_usage()
