"""Minimal dataset loaders and label splits for CIFAR-10/100 and CleanSTL-10."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


CLEANSTL_HF = "Shu1L0n9/CleanSTL-10"
CLEANSTL_URL = f"https://huggingface.co/datasets/{CLEANSTL_HF}"


def create_label_split(train_labels, labels_per_class: int, seed: int) -> np.ndarray:
    """Sample ``labels_per_class`` indices per class (paper DatasetManager rule).

    Uses ``torch.Generator(seed + class_id)`` so nested budgets drawn with the
    same seed share a common prefix when ``labels_per_class`` increases.
    """
    labels = np.asarray(train_labels)
    if hasattr(labels, "numpy"):
        labels = labels.numpy()
    labels = np.asarray(labels, dtype=np.int64)

    class_indices: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels.tolist()):
        if int(label) == -1:
            continue
        class_indices[int(label)].append(idx)

    labeled: list[int] = []
    for cls in sorted(class_indices):
        indices = class_indices[cls]
        if len(indices) < labels_per_class:
            raise ValueError(
                f"Class {cls} has only {len(indices)} samples; need {labels_per_class}"
            )
        perm = torch.randperm(
            len(indices), generator=torch.Generator().manual_seed(int(seed) + int(cls))
        )
        selected = perm[:labels_per_class].tolist()
        labeled.extend(indices[i] for i in selected)
    return np.asarray(labeled, dtype=np.int64)


def load_cifar(name: str, root: str | Path = "./data"):
    """Return train/test uint8 images (N,H,W,C) and int64 labels."""
    from torchvision import datasets

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    name = name.lower()
    if name == "cifar10":
        train = datasets.CIFAR10(root=str(root), train=True, download=True)
        test = datasets.CIFAR10(root=str(root), train=False, download=True)
    elif name == "cifar100":
        train = datasets.CIFAR100(root=str(root), train=True, download=True)
        test = datasets.CIFAR100(root=str(root), train=False, download=True)
    else:
        raise ValueError(f"Unknown CIFAR dataset: {name}")
    train_x = np.asarray(train.data)
    train_y = np.asarray(train.targets, dtype=np.int64)
    test_x = np.asarray(test.data)
    test_y = np.asarray(test.targets, dtype=np.int64)
    return train_x, train_y, test_x, test_y


def load_cleanstl10(root: str | Path | None = None, use_huggingface: bool = True):
    """Load CleanSTL-10 (deduplicated STL-10) labeled / unlabeled / test splits.

    Preferred path: Hugging Face ``Shu1L0n9/CleanSTL-10``.
    Fallback: torchvision STL-10 + ``stl-10_duplicate_indices.csv`` filter.
    """
    if use_huggingface:
        try:
            return _load_cleanstl_hf()
        except Exception as exc:  # pragma: no cover - network / auth dependent
            print(f"Hugging Face CleanSTL-10 load failed ({exc}); falling back to local dedup.")
    return _load_cleanstl_local(root or "./data")


def _load_cleanstl_hf():
    from datasets import load_dataset
    from PIL import Image

    ds = load_dataset(CLEANSTL_HF)
    def pack(split_name: str, allow_unlabeled: bool = False):
        split = ds[split_name]
        images = []
        labels = []
        for row in split:
            img = row.get("png") or row.get("image")
            if not isinstance(img, Image.Image):
                img = Image.fromarray(np.asarray(img))
            images.append(img.convert("RGB"))
            lab = row.get("cls", row.get("label", -1))
            labels.append(int(lab))
        y = np.asarray(labels, dtype=np.int64)
        if not allow_unlabeled and np.any(y < 0):
            raise RuntimeError(f"{split_name} contains unlabeled rows")
        return images, y

    train_lab_x, train_lab_y = pack("train_labeled")
    train_unlab_x, train_unlab_y = pack("train_unlabeled", allow_unlabeled=True)
    test_x, test_y = pack("test")
    # Fit pool = labeled + unlabeled (CleanSTL paper setup).
    train_images = list(train_lab_x) + list(train_unlab_x)
    train_y = np.concatenate(
        [train_lab_y, np.full(len(train_unlab_x), -1, dtype=np.int64)]
        if np.all(train_unlab_y < 0)
        else [train_lab_y, train_unlab_y]
    )
    # If HF unlabeled already carries -1, keep them; labeled indices are 0..4999.
    if len(train_y) != len(train_images):
        train_y = np.concatenate([train_lab_y, np.full(len(train_unlab_x), -1, dtype=np.int64)])
    return train_images, train_y, test_x, test_y, {
        "source": CLEANSTL_HF,
        "url": CLEANSTL_URL,
        "n_labeled": int(len(train_lab_x)),
        "n_unlabeled": int(len(train_unlab_x)),
        "n_test": int(len(test_x)),
    }


def _load_cleanstl_local(root: str | Path):
    """Build CleanSTL-10 by dropping STL-10 unlabeled rows listed in the CSV."""
    from torchvision import datasets

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    csv_path = Path(__file__).resolve().parents[1] / "stl-10_duplicate_indices.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Download CleanSTL-10 from {CLEANSTL_URL} "
            "or place stl-10_duplicate_indices.csv next to README.md."
        )
    # CSV "Train Index" is into the combined STL-10 train(5k)+unlabeled(100k) pool.
    dup_train = set()
    with open(csv_path, "r", encoding="utf-8") as handle:
        header = handle.readline()
        for line in handle:
            parts = [p.strip() for p in line.split(",")]
            if not parts or not parts[0]:
                continue
            try:
                dup_train.add(int(float(parts[0])))
            except ValueError:
                continue

    labeled = datasets.STL10(root=str(root), split="train", download=True)
    unlabeled = datasets.STL10(root=str(root), split="unlabeled", download=True)
    test = datasets.STL10(root=str(root), split="test", download=True)

    train_images = []
    train_y = []
    for i in range(len(labeled)):
        img, y = labeled[i]
        train_images.append(img)
        train_y.append(int(y))
    kept_unlab = 0
    for i in range(len(unlabeled)):
        global_idx = 5000 + i
        if global_idx in dup_train:
            continue
        img, _ = unlabeled[i]
        train_images.append(img)
        train_y.append(-1)
        kept_unlab += 1
    test_images = [test[i][0] for i in range(len(test))]
    test_y = np.asarray([int(test[i][1]) for i in range(len(test))], dtype=np.int64)
    return train_images, np.asarray(train_y, dtype=np.int64), test_images, test_y, {
        "source": "local_stl10_dedup",
        "url": CLEANSTL_URL,
        "n_labeled": 5000,
        "n_unlabeled": kept_unlab,
        "n_test": int(len(test_images)),
        "duplicate_csv": str(csv_path),
    }
