#!/usr/bin/env python3
"""Fit SemiOccam, save the deployable classifier, and optionally score the test set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semioccam import SemiOccam
from semioccam.data import create_label_split
from semioccam.features import load_feature_file


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100", "cleanstl10"])
    p.add_argument(
        "--feature-file",
        type=str,
        default=None,
        help="Path to .pt features from scripts/extract_features.py",
    )
    p.add_argument("--labels-per-class", type=int, default=4)
    p.add_argument("--seed", type=int, default=200)
    p.add_argument("--save", type=str, default="./checkpoints/semioccam.npz")
    p.add_argument("--pred-out", type=str, default=None, help="Optional .npy of test predictions")
    p.add_argument("--skip-eval", action="store_true")
    return p.parse_args()


def default_feature_path(dataset: str) -> Path:
    return Path(f"./data/vit/{dataset}/{dataset}_vit_features.pt")


def main():
    args = parse_args()
    feature_path = Path(args.feature_file or default_feature_path(args.dataset))
    if not feature_path.exists():
        raise SystemExit(
            f"Feature file not found: {feature_path}\n"
            f"Run: python scripts/extract_features.py --dataset {args.dataset}"
        )

    train_x, train_y, test_x, test_y = load_feature_file(feature_path)
    labeled = create_label_split(train_y, args.labels_per_class, args.seed)
    print(
        f"dataset={args.dataset} L={args.labels_per_class} seed={args.seed} "
        f"labeled={len(labeled)} train={len(train_x)} test={len(test_x)}",
        flush=True,
    )

    clf = SemiOccam()
    clf.fit(train_x, train_y, labeled)
    save_path = clf.save(args.save)
    print(f"saved classifier -> {save_path}", flush=True)

    result = {
        "dataset": args.dataset,
        "feature_file": str(feature_path),
        "labels_per_class": args.labels_per_class,
        "seed": args.seed,
        "n_labeled": int(len(labeled)),
        "checkpoint": str(save_path),
        "meta": clf.meta_,
    }

    if not args.skip_eval:
        pred = clf.predict(test_x)
        acc = float((pred == test_y).mean() * 100.0)
        result["test_top1"] = acc
        print(f"test top-1 accuracy (same process): {acc:.2f}%", flush=True)
        if args.pred_out:
            pred_path = Path(args.pred_out)
            pred_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(pred_path, pred)
            result["pred_out"] = str(pred_path)

    report = Path(args.save).with_suffix(".json")
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {report}", flush=True)


if __name__ == "__main__":
    main()
