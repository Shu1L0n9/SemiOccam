#!/usr/bin/env python3
"""Load a saved SemiOccam classifier and evaluate on test features.

Inference depends only on the frozen feature file + the saved .npz checkpoint
(no training graph / unlabeled pool required).
"""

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
from semioccam.features import load_feature_file


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--feature-file", type=str, required=True)
    p.add_argument(
        "--compare-pred",
        type=str,
        default=None,
        help="Optional .npy predictions from training process for consistency check",
    )
    p.add_argument("--pred-out", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    _, _, test_x, test_y = load_feature_file(args.feature_file)
    clf = SemiOccam.load(args.checkpoint)
    pred = clf.predict(test_x)
    acc = float((pred == test_y).mean() * 100.0)
    print(f"test top-1 accuracy: {acc:.2f}%", flush=True)

    payload = {
        "checkpoint": str(args.checkpoint),
        "feature_file": str(args.feature_file),
        "test_top1": acc,
        "n_test": int(len(test_y)),
    }

    if args.compare_pred:
        ref = np.load(args.compare_pred)
        match = bool(np.array_equal(pred, ref))
        n_diff = int(np.sum(pred != ref))
        payload["predictions_identical"] = match
        payload["n_diff"] = n_diff
        print(f"prediction consistency vs {args.compare_pred}: identical={match} n_diff={n_diff}", flush=True)
        if not match:
            raise SystemExit("Predictions after reload differ from the training-process predictions")

    if args.pred_out:
        out = Path(args.pred_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, pred)
        payload["pred_out"] = str(out)

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
