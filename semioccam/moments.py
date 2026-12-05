"""Entropy-weighted soft labels and per-class shrinkage Gaussians."""

from __future__ import annotations

import numpy as np
from scipy import linalg


def softmax_rows(scores: np.ndarray) -> np.ndarray:
    shifted = scores - scores.max(axis=1, keepdims=True)
    out = np.exp(shifted)
    out /= np.maximum(out.sum(axis=1, keepdims=True), 1e-300)
    return out


def row_standardize(scores: np.ndarray) -> np.ndarray:
    centered = scores - scores.mean(axis=1, keepdims=True)
    scale = centered.std(axis=1, keepdims=True)
    return centered / np.maximum(scale, 1e-8)


def entropy_weight(posterior: np.ndarray, n_classes: int, gamma: float) -> np.ndarray:
    entropy = -np.sum(posterior * np.log(np.maximum(posterior, 1e-300)), axis=1)
    confidence = np.clip(1.0 - entropy / np.log(n_classes), 0.0, 1.0)
    return confidence**gamma


def make_targets(
    scores,
    labeled_rows,
    y_lab,
    n_classes: int,
    temperature: float,
    gamma: float,
):
    """Softmax at ``temperature``; labeled rows are hard one-hots with gate 1."""
    standardized = row_standardize(np.asarray(scores, dtype=np.float64))
    reference = softmax_rows(standardized)
    if temperature == 0.0:
        posterior = np.zeros_like(reference)
        posterior[np.arange(len(standardized)), np.argmax(standardized, axis=1)] = 1.0
        weight = entropy_weight(reference, n_classes, gamma)
        soft_peak = posterior
    else:
        posterior = softmax_rows(standardized / float(temperature))
        weight = entropy_weight(posterior, n_classes, gamma)
        soft_peak = posterior
    posterior = posterior.copy()
    weight = weight.copy()
    labeled_rows = np.asarray(labeled_rows, dtype=np.int64)
    y_lab = np.asarray(y_lab, dtype=np.int64)
    posterior[labeled_rows] = 0.0
    posterior[labeled_rows, y_lab] = 1.0
    weight[labeled_rows] = 1.0
    unlabeled = np.ones(len(weight), dtype=bool)
    unlabeled[labeled_rows] = False
    stats = {
        "gate_mean": float(weight[unlabeled].mean()) if unlabeled.any() else 1.0,
        "gate_floor": float(np.mean(weight[unlabeled] < 0.02)) if unlabeled.any() else 0.0,
        "peak": float(soft_peak[unlabeled].max(axis=1).mean()) if unlabeled.any() else 1.0,
    }
    return posterior, weight, stats


def class_moments(features: np.ndarray, weight: np.ndarray, posterior: np.ndarray):
    """Weighted class means and scatter matrices (CPU NumPy; CUDA if available)."""
    soft = np.ascontiguousarray(weight[:, None] * posterior, dtype=np.float64)
    feats = np.ascontiguousarray(features, dtype=np.float64)
    n_classes = posterior.shape[1]
    dim = features.shape[1]
    try:
        import torch

        if torch.cuda.is_available():
            feats_t = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))
            soft_t = torch.from_numpy(np.ascontiguousarray(weight[:, None] * posterior, dtype=np.float32))
            acc = torch.zeros((n_classes, dim, dim), dtype=torch.float64, device="cuda")
            mass = torch.zeros(n_classes, dtype=torch.float64, device="cuda")
            mean_acc = torch.zeros((n_classes, dim), dtype=torch.float64, device="cuda")
            for start in range(0, len(features), 4096):
                block = feats_t[start : start + 4096].cuda()
                column = soft_t[start : start + 4096].cuda()
                acc += torch.einsum("bc,bi,bj->cij", column, block, block).double()
                mass += column.sum(dim=0).double()
                mean_acc += column.double().T @ block.double()
            means = mean_acc / mass.clamp_min(1e-12)[:, None]
            for cls in range(n_classes):
                acc[cls] -= mass[cls] * torch.outer(means[cls], means[cls])
            torch.cuda.synchronize()
            scatter = 0.5 * (acc + acc.transpose(1, 2))
            return scatter.cpu().numpy(), mass.cpu().numpy(), means.cpu().numpy()
    except Exception:
        pass

    mass = soft.sum(axis=0)
    mean_acc = soft.T @ feats
    means = mean_acc / np.maximum(mass[:, None], 1e-12)
    scatter = np.zeros((n_classes, dim, dim), dtype=np.float64)
    for start in range(0, len(features), 4096):
        block = feats[start : start + 4096]
        column = soft[start : start + 4096]
        for cls in range(n_classes):
            w = column[:, cls]
            if not np.any(w):
                continue
            scatter[cls] += (block * w[:, None]).T @ block
    for cls in range(n_classes):
        scatter[cls] -= mass[cls] * np.outer(means[cls], means[cls])
        scatter[cls] = 0.5 * (scatter[cls] + scatter[cls].T)
    return scatter, mass, means


def blend_covariance(scatter, mass, eta: float, ridge: float) -> list[np.ndarray]:
    total = float(np.sum(mass))
    pooled = np.sum(scatter, axis=0) / max(total, 1e-12)
    matrices = []
    dim = pooled.shape[0]
    eye = np.eye(dim)
    for cls in range(len(mass)):
        empirical = scatter[cls] / max(float(mass[cls]), 1e-12)
        sigma = (1.0 - eta) * empirical + eta * pooled + ridge * eye
        matrices.append(0.5 * (sigma + sigma.T))
    return matrices


def factor_qda(means, alpha, matrices):
    dim = means.shape[1]
    inv = np.empty((len(matrices), dim, dim), dtype=np.float32)
    scalar = np.empty(len(matrices), dtype=np.float32)
    for cls, sigma in enumerate(matrices):
        chol, lower = linalg.cho_factor(sigma, lower=True, check_finite=True)
        solved = linalg.cho_solve((chol, lower), np.eye(dim))
        solved = 0.5 * (solved + solved.T)
        logdet = float(2.0 * np.sum(np.log(np.diag(chol))))
        inv[cls] = solved
        scalar[cls] = np.log(max(float(alpha[cls]), 1e-300)) - 0.5 * logdet
    return np.ascontiguousarray(inv), np.ascontiguousarray(scalar)


def predict_qda(features, means, inv, scalar) -> np.ndarray:
    """Argmax of class-conditional quadratic scores."""
    feats = np.ascontiguousarray(features, dtype=np.float32)
    means = np.ascontiguousarray(means, dtype=np.float32)
    inv = np.ascontiguousarray(inv, dtype=np.float32)
    scalar = np.ascontiguousarray(scalar, dtype=np.float32)
    try:
        import torch

        if torch.cuda.is_available():
            host = torch.from_numpy(feats).cuda()
            mean_t = torch.from_numpy(means).cuda()
            inv_t = torch.from_numpy(inv).cuda()
            scalar_t = torch.from_numpy(scalar).cuda()
            pred = []
            for start in range(0, len(feats), 1024):
                block = host[start : start + 1024]
                diff = block[:, None, :] - mean_t[None, :, :]
                quad = torch.einsum("ncd,cde,nce->nc", diff, inv_t, diff)
                pred.append(torch.argmax(-0.5 * quad + scalar_t, dim=1).cpu().numpy())
            return np.concatenate(pred).astype(np.int64)
    except Exception:
        pass

    pred = np.empty(len(feats), dtype=np.int64)
    for start in range(0, len(feats), 1024):
        block = feats[start : start + 1024]
        diff = block[:, None, :] - means[None, :, :]
        quad = np.einsum("ncd,cde,nce->nc", diff, inv, diff)
        pred[start : start + len(block)] = np.argmax(-0.5 * quad + scalar, axis=1)
    return pred


def fit_mg(
    features,
    scores,
    labeled_rows,
    y_lab,
    n_classes: int,
    temperature: float,
    gamma: float,
    eta: float,
    ridge: float,
):
    posterior, weight, stats = make_targets(
        scores, labeled_rows, y_lab, n_classes, temperature, gamma
    )
    scatter, mass, means = class_moments(features, weight, posterior)
    alpha = mass / max(float(mass.sum()), 1e-12)
    matrices = blend_covariance(scatter, mass, eta, ridge)
    inv, scalar = factor_qda(means, alpha, matrices)
    return {
        "posterior": posterior,
        "gate": weight,
        "stats": stats,
        "means": np.ascontiguousarray(means, dtype=np.float32),
        "alpha": np.ascontiguousarray(alpha, dtype=np.float32),
        "inv": inv,
        "scalar": scalar,
    }
