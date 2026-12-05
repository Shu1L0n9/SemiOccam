"""Public SemiOccam classifier: fit / predict / save / load."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .defaults import DEFAULTS
from .features import apply_pca_l2, fit_pca_l2
from .graph import build_train_graph
from .moments import fit_mg, predict_qda
from .poisson import solve_poisson


class SemiOccam:
    """Frozen-encoder SemiOccam (paper method).

    Training uses the unlabeled training pool for PCA, the 20-NN graph, and
    Poisson soft labels. At inference time only the saved PCA + class-conditional
    Gaussians are required — no graph, no unlabeled pool, no training features.
    """

    def __init__(
        self,
        pca_dim: int = DEFAULTS["pca_dim"],
        knn_k: int = DEFAULTS["knn_k"],
        temperature: float = DEFAULTS["temperature"],
        gamma: float = DEFAULTS["gamma"],
        eta: float = DEFAULTS["eta"],
        ridge: float = DEFAULTS["ridge"],
        pca_random_state: int = DEFAULTS["pca_random_state"],
    ):
        self.pca_dim = int(pca_dim)
        self.knn_k = int(knn_k)
        self.temperature = float(temperature)
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.ridge = float(ridge)
        self.pca_random_state = int(pca_random_state)

        self.pca_components_: np.ndarray | None = None
        self.pca_mean_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.inv_: np.ndarray | None = None
        self.scalar_: np.ndarray | None = None
        self.n_classes_: int | None = None
        self.meta_: dict[str, Any] = {}

    @property
    def is_fitted(self) -> bool:
        return self.means_ is not None and self.pca_components_ is not None

    def fit(
        self,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        labeled_indices: np.ndarray,
        *,
        precomputed_pca: bool = False,
    ) -> "SemiOccam":
        """Fit SemiOccam on frozen features.

        Parameters
        ----------
        train_features:
            Training-pool features, shape ``(N, D)``. By default these are raw
            DINOv2 CLS vectors; set ``precomputed_pca=True`` if they are already
            PCA-256 + L2 features.
        train_labels:
            Labels for the full training pool (``-1`` allowed for unlabeled).
        labeled_indices:
            Indices into ``train_features`` that carry supervision.
        """
        train_features = np.asarray(train_features)
        train_labels = np.asarray(train_labels, dtype=np.int64)
        labeled_indices = np.asarray(labeled_indices, dtype=np.int64)
        if labeled_indices.ndim != 1 or len(labeled_indices) == 0:
            raise ValueError("labeled_indices must be a non-empty 1-D array")

        y_lab = train_labels[labeled_indices]
        if np.any(y_lab < 0):
            raise ValueError("Labeled indices must have non-negative class labels")
        n_classes = int(y_lab.max()) + 1
        counts = np.bincount(y_lab, minlength=n_classes)
        if np.any(counts == 0):
            raise ValueError(f"Missing classes in labeled set: {counts.tolist()}")

        if precomputed_pca:
            z_train = np.ascontiguousarray(train_features, dtype=np.float32)
            self.pca_components_ = None
            self.pca_mean_ = None
        else:
            z_train, _, components, mean = fit_pca_l2(
                train_features,
                dim=self.pca_dim,
                random_state=self.pca_random_state,
            )
            self.pca_components_ = components
            self.pca_mean_ = mean

        print(f"[SemiOccam] building {self.knn_k}-NN graph on {len(z_train)} nodes...", flush=True)
        weight = build_train_graph(z_train, k=self.knn_k)
        print(f"[SemiOccam] solving Poisson soft labels (nnz={weight.nnz})...", flush=True)
        scores = solve_poisson(weight, labeled_indices, y_lab, n_classes)
        print("[SemiOccam] fitting entropy-weighted shrinkage Gaussians...", flush=True)
        pack = fit_mg(
            z_train,
            scores,
            labeled_indices,
            y_lab,
            n_classes,
            temperature=self.temperature,
            gamma=self.gamma,
            eta=self.eta,
            ridge=self.ridge,
        )
        self.means_ = pack["means"]
        self.inv_ = pack["inv"]
        self.scalar_ = pack["scalar"]
        self.n_classes_ = n_classes
        self.meta_ = {
            "n_train": int(len(z_train)),
            "n_labeled": int(len(labeled_indices)),
            "n_classes": n_classes,
            "feature_dim_in": int(train_features.shape[1]),
            "pca_dim": int(z_train.shape[1]),
            "knn_k": self.knn_k,
            "temperature": self.temperature,
            "gamma": self.gamma,
            "eta": self.eta,
            "ridge": self.ridge,
            "gate_mean": pack["stats"]["gate_mean"],
            "precomputed_pca": bool(precomputed_pca),
        }
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Project raw features with the training PCA and L2-normalize."""
        if self.pca_components_ is None or self.pca_mean_ is None:
            if self.meta_.get("precomputed_pca"):
                return np.ascontiguousarray(features, dtype=np.float32)
            raise RuntimeError("Classifier has no PCA; call fit() or load() first")
        return apply_pca_l2(features, self.pca_components_, self.pca_mean_)

    def predict(self, features: np.ndarray, *, already_projected: bool = False) -> np.ndarray:
        """Predict class labels for feature rows.

        By default ``features`` are raw DINOv2 vectors; PCA from the checkpoint
        is applied automatically. Pass ``already_projected=True`` if the rows
        are already PCA-256 + L2 features.
        """
        if not self.is_fitted:
            raise RuntimeError("SemiOccam is not fitted")
        z = features if already_projected else self.transform(features)
        return predict_qda(z, self.means_, self.inv_, self.scalar_)

    def save(self, path: str | Path) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Nothing to save; call fit() first")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "means": self.means_,
            "inv": self.inv_,
            "scalar": self.scalar_,
            "n_classes": np.asarray(self.n_classes_, dtype=np.int64),
            "pca_dim": np.asarray(self.pca_dim, dtype=np.int64),
            "knn_k": np.asarray(self.knn_k, dtype=np.int64),
            "temperature": np.asarray(self.temperature, dtype=np.float64),
            "gamma": np.asarray(self.gamma, dtype=np.float64),
            "eta": np.asarray(self.eta, dtype=np.float64),
            "ridge": np.asarray(self.ridge, dtype=np.float64),
            "pca_random_state": np.asarray(self.pca_random_state, dtype=np.int64),
        }
        if self.pca_components_ is not None:
            payload["pca_components"] = self.pca_components_
            payload["pca_mean"] = self.pca_mean_
        np.savez_compressed(path, **payload)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SemiOccam":
        path = Path(path)
        blob = np.load(path, allow_pickle=False)
        obj = cls(
            pca_dim=int(blob["pca_dim"]),
            knn_k=int(blob["knn_k"]),
            temperature=float(blob["temperature"]),
            gamma=float(blob["gamma"]),
            eta=float(blob["eta"]),
            ridge=float(blob["ridge"]),
            pca_random_state=int(blob["pca_random_state"]),
        )
        obj.means_ = np.asarray(blob["means"])
        obj.inv_ = np.asarray(blob["inv"])
        obj.scalar_ = np.asarray(blob["scalar"])
        obj.n_classes_ = int(blob["n_classes"])
        if "pca_components" in blob.files:
            obj.pca_components_ = np.asarray(blob["pca_components"])
            obj.pca_mean_ = np.asarray(blob["pca_mean"])
            obj.meta_ = {"precomputed_pca": False}
        else:
            obj.meta_ = {"precomputed_pca": True}
        return obj
