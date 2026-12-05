"""Frozen DINOv2 feature extraction and train-fit PCA-256 + L2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from .defaults import DEFAULTS


def l2_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def fit_pca_l2(
    train_x: np.ndarray,
    test_x: np.ndarray | None = None,
    dim: int = DEFAULTS["pca_dim"],
    random_state: int = DEFAULTS["pca_random_state"],
):
    """Fit PCA on the training pool only; L2-normalize projected rows."""
    pca = PCA(n_components=dim, svd_solver="randomized", random_state=random_state)
    train_z = l2_rows(pca.fit_transform(np.asarray(train_x, dtype=np.float64)))
    train_z = np.ascontiguousarray(train_z, dtype=np.float32)
    components = np.ascontiguousarray(pca.components_, dtype=np.float32)
    mean = np.ascontiguousarray(pca.mean_, dtype=np.float32)
    test_z = None
    if test_x is not None:
        test_z = l2_rows((np.asarray(test_x, dtype=np.float64) - pca.mean_) @ pca.components_.T)
        test_z = np.ascontiguousarray(test_z, dtype=np.float32)
    return train_z, test_z, components, mean


def apply_pca_l2(x: np.ndarray, components: np.ndarray, mean: np.ndarray) -> np.ndarray:
    projected = (np.asarray(x, dtype=np.float64) - np.asarray(mean, dtype=np.float64)) @ np.asarray(
        components, dtype=np.float64
    ).T
    return np.ascontiguousarray(l2_rows(projected), dtype=np.float32)


def load_feature_file(path: str | Path):
    """Load a ``.pt`` feature cache written by ``scripts/extract_features.py``."""
    import torch

    path = Path(path)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict):
        raise ValueError(f"Unexpected feature file format: {path}")

    if "train_features" in blob:
        train_x = np.asarray(blob["train_features"], dtype=np.float32)
        train_y = np.asarray(blob["train_labels"], dtype=np.int64)
        test_x = np.asarray(blob["test_features"], dtype=np.float32)
        test_y = np.asarray(blob["test_labels"], dtype=np.int64)
        return train_x, train_y, test_x, test_y

    # Nested schema used by older SemiOccam dumps.
    train = blob["train"]
    test = blob["test"]
    train_x = np.asarray(train["features"], dtype=np.float32)
    train_y = np.asarray(train["labels"], dtype=np.int64)
    test_x = np.asarray(test["features"], dtype=np.float32)
    test_y = np.asarray(test["labels"], dtype=np.int64)
    return train_x, train_y, test_x, test_y


def _dinov2_transform(image_size: int):
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def extract_dinov2(
    images,
    batch_size: int = 32,
    image_size: int = DEFAULTS["image_size"],
    model_name: str = DEFAULTS["backbone"],
    device: str | None = None,
) -> np.ndarray:
    """Extract frozen DINOv2 ViT-L/14 CLS features from PIL/ndarray images."""
    import torch
    from timm import create_model
    from torch.utils.data import DataLoader, Dataset

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    class _ListDataset(Dataset):
        def __init__(self, items, transform):
            self.items = items
            self.transform = transform

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            from PIL import Image

            item = self.items[idx]
            if isinstance(item, Image.Image):
                image = item.convert("RGB")
            else:
                arr = np.asarray(item)
                if arr.dtype != np.uint8:
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
                if arr.ndim == 2:
                    arr = np.stack([arr] * 3, axis=-1)
                image = Image.fromarray(arr)
            return self.transform(image)

    transform = _dinov2_transform(image_size)
    loader = DataLoader(
        _ListDataset(images, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.startswith("cuda"),
    )
    model = create_model(model_name, pretrained=True, num_classes=0)
    model = model.to(device).eval()
    chunks = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            chunks.append(model(batch).detach().cpu())
    return torch.cat(chunks, dim=0).numpy().astype(np.float32)
