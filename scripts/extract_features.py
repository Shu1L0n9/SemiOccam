#!/usr/bin/env python3
"""Extract frozen DINOv2 ViT-L/14 features for CIFAR-10 / CIFAR-100 / CleanSTL-10."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semioccam.data import load_cifar, load_cleanstl10
from semioccam.defaults import DEFAULTS
from semioccam.features import extract_dinov2


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["cifar10", "cifar100", "cleanstl10"], default="cifar10")
    p.add_argument("--data-root", type=str, default="./data")
    p.add_argument("--output", type=str, default=None, help="Output .pt path")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--image-size", type=int, default=DEFAULTS["image_size"])
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(
        args.output
        or f"./data/vit/{args.dataset}/{args.dataset}_vit_features.pt"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.dataset in {"cifar10", "cifar100"}:
        train_x, train_y, test_x, test_y = load_cifar(args.dataset, args.data_root)
        print(f"Extracting train ({len(train_x)})...", flush=True)
        train_features = extract_dinov2(train_x, batch_size=args.batch_size, image_size=args.image_size)
        print(f"Extracting test ({len(test_x)})...", flush=True)
        test_features = extract_dinov2(test_x, batch_size=args.batch_size, image_size=args.image_size)
        info = {"dataset": args.dataset, "num_classes": int(train_y.max()) + 1}
    else:
        train_images, train_y, test_images, test_y, meta = load_cleanstl10(args.data_root)
        print(f"Extracting CleanSTL train ({len(train_images)})...", flush=True)
        train_features = extract_dinov2(train_images, batch_size=args.batch_size, image_size=args.image_size)
        print(f"Extracting CleanSTL test ({len(test_images)})...", flush=True)
        test_features = extract_dinov2(test_images, batch_size=args.batch_size, image_size=args.image_size)
        info = meta

    torch.save(
        {
            "train_features": torch.from_numpy(train_features),
            "train_labels": torch.from_numpy(train_y.astype("int64")),
            "test_features": torch.from_numpy(test_features),
            "test_labels": torch.from_numpy(test_y.astype("int64")),
            "dataset_info": info,
            "model_name": DEFAULTS["backbone"],
        },
        out,
    )
    print(f"Saved {out}")
    print(f"train {tuple(train_features.shape)} test {tuple(test_features.shape)}")


if __name__ == "__main__":
    main()
