"""Poisson soft-label scores on an equal-weight training graph."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def laplacian_kernel(weight, degree: np.ndarray) -> tuple[np.ndarray, int]:
    """Orthonormal null vectors of the normalized Laplacian (one per component)."""
    count, labels = connected_components(weight, directed=False, return_labels=True)
    basis = []
    for comp in range(int(count)):
        mask = labels == comp
        vec = np.zeros(weight.shape[0], dtype=np.float64)
        vec[mask] = np.sqrt(np.maximum(degree[mask], 0.0))
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            basis.append(vec / norm)
    if not basis:
        return np.zeros((weight.shape[0], 0), dtype=np.float64), int(count)
    return np.stack(basis, axis=1), int(count)


def _jacobi_pcg_numpy(
    matrix,
    rhs: np.ndarray,
    tol: float,
    max_iter: int = 30000,
    max_restarts: int = 200,
    kernel: np.ndarray | None = None,
) -> tuple[np.ndarray, int, float, int]:
    """CPU Jacobi preconditioned CG matching the paper's normalized-Laplacian solve."""
    matrix = matrix.tocsr().astype(np.float64)
    rhs = np.ascontiguousarray(rhs, dtype=np.float64)
    diagonal = np.maximum(np.asarray(matrix.diagonal(), dtype=np.float64).ravel(), 1e-12)
    inv_diag = (1.0 / diagonal)[:, None]

    kernel_basis = None
    if kernel is not None and np.size(kernel) > 0:
        kernel_basis = np.ascontiguousarray(kernel, dtype=np.float64)
        if kernel_basis.ndim == 1:
            kernel_basis = kernel_basis[:, None]

    def project(mat: np.ndarray) -> np.ndarray:
        if kernel_basis is None:
            return mat
        return mat - kernel_basis @ (kernel_basis.T @ mat)

    solution = np.zeros_like(rhs)
    residual = project(rhs.copy())
    direction = residual * inv_diag
    product = np.sum(residual * direction, axis=0)
    best = solution.copy()
    best_error = float(np.linalg.norm(residual))
    used = 0
    restarts = 0
    steps_since_restart = 0

    def restart() -> float:
        nonlocal solution, residual, direction, product, steps_since_restart, restarts, best, best_error
        restarts += 1
        residual = project(rhs - matrix @ solution)
        direction = residual * inv_diag
        product = np.sum(residual * direction, axis=0)
        steps_since_restart = 0
        error = float(np.linalg.norm(residual))
        if error < best_error:
            best_error = error
            best = solution.copy()
        return error

    for iteration in range(1, max_iter + 1):
        error = float(np.linalg.norm(residual))
        used = iteration
        if error < tol:
            best = solution.copy()
            best_error = error
            break
        if steps_since_restart >= 100:
            error = restart()
            if error < tol or restarts > max_restarts:
                break
            continue
        projected = project(matrix @ direction)
        curvature = np.sum(direction * projected, axis=0)
        direction_energy = np.maximum(np.sum(direction * direction, axis=0), 1e-30)
        bad_curvature = (not np.isfinite(curvature).all()) or np.any(curvature <= 1e-14 * direction_energy)
        if bad_curvature:
            error = restart()
            if error < tol or restarts > max_restarts:
                break
            continue
        step = product / curvature
        solution = solution + direction * step
        residual = project(residual - projected * step)
        error = float(np.linalg.norm(residual))
        if np.isfinite(error) and error < best_error:
            best_error = error
            best = solution.copy()
        if error < tol:
            break
        preconditioned = residual * inv_diag
        product_new = np.sum(residual * preconditioned, axis=0)
        beta = np.zeros_like(product_new)
        alive = product > 1e-18
        beta[alive] = product_new[alive] / product[alive]
        direction = project(preconditioned + direction * beta)
        product = product_new
        steps_since_restart += 1

    solution = project(best)
    true_residual = project(rhs - matrix @ solution)
    true_error = float(np.linalg.norm(true_residual))
    return solution, used, true_error, restarts


def _solve_pcg(weight, labeled_rows, y_lab, n_classes: int) -> np.ndarray:
    matrix = weight.tocsr().astype(np.float64)
    matrix = (matrix - sparse.diags(matrix.diagonal())).tocsr()
    matrix.eliminate_zeros()
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    kernel, _ = laplacian_kernel(matrix, degree)
    half = sparse.diags(1.0 / np.sqrt(np.maximum(degree, 1e-12)))
    normalized = (sparse.eye(matrix.shape[0], format="csr") - half @ matrix @ half).tocsr()
    onehot = np.zeros((len(y_lab), n_classes), dtype=np.float64)
    onehot[np.arange(len(y_lab)), y_lab] = 1.0
    source = np.zeros((matrix.shape[0], n_classes), dtype=np.float64)
    source[labeled_rows] = onehot - onehot.mean(axis=0)
    rhs = np.asarray(half @ source)
    raw, _, residual, _ = _jacobi_pcg_numpy(normalized, rhs, tol=1e-3, max_iter=30000, max_restarts=200, kernel=kernel)
    if residual > 1.05e-3:
        raw, _, residual, _ = _jacobi_pcg_numpy(
            normalized, rhs, tol=5e-3, max_iter=40000, max_restarts=300, kernel=kernel
        )
    if residual > 5.25e-3:
        raise RuntimeError(f"Poisson PCG failed with residual={residual:.3e}")
    scores = np.asarray(half @ raw)
    return scores


def solve_poisson(weight, labeled_rows, y_lab, n_classes: int) -> np.ndarray:
    """Return N x C Poisson scores on the training graph.

    Prefers the optional ``graphlearning`` package when installed (same path as
    the paper experiments for graphs with < 80k nodes); otherwise uses the
    bundled normalized-Laplacian PCG solver.
    """
    labeled_rows = np.asarray(labeled_rows, dtype=np.int64)
    y_lab = np.asarray(y_lab, dtype=np.int64)
    scores = None
    if weight.shape[0] < 80000:
        try:
            import graphlearning as gl  # type: ignore

            scores = np.asarray(gl.ssl.poisson(weight).fit(labeled_rows, y_lab), dtype=np.float64)
        except Exception:
            scores = None
    if scores is None:
        scores = _solve_pcg(weight, labeled_rows, y_lab, n_classes)
    if scores.shape != (weight.shape[0], n_classes) or not np.isfinite(scores).all():
        raise RuntimeError("Poisson scores are unusable")
    return scores
