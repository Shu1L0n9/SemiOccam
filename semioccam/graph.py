"""Equal-weight k-NN graph construction (paper: undirected 20-NN union)."""

from __future__ import annotations

import numpy as np
from scipy import sparse


def exact_knn(
    database: np.ndarray,
    queries: np.ndarray,
    k: int,
    exclude_self: bool,
    chunk: int = 512,
) -> np.ndarray:
    """Exact Euclidean k-NN with deterministic tie-breaking (index order).

    Uses CUDA when available; otherwise runs on CPU torch / NumPy.
    """
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    db = torch.from_numpy(np.ascontiguousarray(database, dtype=np.float32)).to(device)
    out = np.empty((len(queries), k), dtype=np.int64)
    keep = max(64, k)
    n = db.shape[0]
    for start in range(0, len(queries), chunk):
        block = torch.from_numpy(
            np.ascontiguousarray(queries[start : start + chunk], dtype=np.float32)
        ).to(device)
        dist = torch.cdist(block, db)
        if exclude_self:
            rows = torch.arange(dist.shape[0], device=device)
            cols = torch.arange(start, start + dist.shape[0], device=device)
            dist[rows, cols] = float("inf")
        values, indices = torch.topk(dist, keep, largest=False)
        values_c = values.detach().cpu().numpy()
        indices_c = indices.detach().cpu().numpy()
        for row in range(dist.shape[0]):
            order = np.lexsort((indices_c[row], values_c[row]))
            if values_c[row, order[k - 1]] == values_c[row, order[-1]]:
                dist_row = dist[row].detach().cpu().numpy()
                full = np.lexsort((np.arange(n), dist_row))
                out[start + row] = full[:k]
            else:
                out[start + row] = indices_c[row, order[:k]]
        del dist, values, indices, block
    return out


def binary_union_graph(neighbor_idx: np.ndarray) -> sparse.csr_matrix:
    """Undirected unweighted graph from directed k-NN indices."""
    n, k = neighbor_idx.shape
    rows = np.repeat(np.arange(n), k)
    cols = neighbor_idx.reshape(-1)
    keep = rows != cols
    graph = sparse.coo_matrix(
        (np.ones(int(keep.sum()), dtype=np.float64), (rows[keep], cols[keep])),
        shape=(n, n),
    )
    graph.sum_duplicates()
    graph = graph.tocsr()
    graph.data[:] = 1.0
    undirected = graph.maximum(graph.T).tocsr()
    undirected.setdiag(0)
    undirected.eliminate_zeros()
    return undirected


def build_train_graph(z_train: np.ndarray, k: int = 20) -> sparse.csr_matrix:
    neighbors = exact_knn(z_train, z_train, k=k, exclude_self=True)
    return binary_union_graph(neighbors)
