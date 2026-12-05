# SemiOccam

Minimal, runnable implementation of **SemiOccam** from the paper:

> *SemiOccam: A Robust Semi-Supervised Image Recognition Network Using Sparse Labels*

Public method name: **`SemiOccam`** only.

Pipeline:

1. Freeze **DINOv2 ViT-L/14** and extract CLS features  
2. Fit **PCA → 256** on the training pool and **L2-normalize**  
3. Build an **equal-weight 20-NN** undirected graph  
4. Compute **Poisson soft labels**  
5. Fit **entropy-weighted shrinkage Gaussians** per class  

Default hyperparameters (paper): `T=0.25`, `gamma=2`, `eta=0.8`, `lambda=0.01`.

---

## Install

```bash
git clone https://github.com/Shu1L0n9/SemiOccam.git
cd SemiOccam
python -m pip install -r requirements.txt
```

First run downloads:

- CIFAR-10 via `torchvision` (under `./data/`)
- DINOv2 weights via `timm` (cached by torch/timm)

GPU is recommended for feature extraction and k-NN. The classifier fit also runs on CPU.

---

## Quick start (CIFAR-10, 4 labels/class, seed 200)

From the repository root:

```bash
# 1) Extract frozen DINOv2 features (once; slow on CPU)
python scripts/extract_features.py --dataset cifar10

# 2) Fit SemiOccam, save classifier, score the official test set
python scripts/train.py \
  --dataset cifar10 \
  --labels-per-class 4 \
  --seed 200 \
  --save checkpoints/cifar10_l4_seed200.npz \
  --pred-out checkpoints/cifar10_l4_seed200_pred.npy

# 3) Fresh process: load checkpoint + features only (no training graph)
python scripts/evaluate.py \
  --checkpoint checkpoints/cifar10_l4_seed200.npz \
  --feature-file data/vit/cifar10/cifar10_vit_features.pt \
  --compare-pred checkpoints/cifar10_l4_seed200_pred.npy
```

Artifacts:

| Path | Role |
|------|------|
| `data/vit/cifar10/cifar10_vit_features.pt` | Frozen train/test features |
| `checkpoints/cifar10_l4_seed200.npz` | Deployable classifier (PCA + Gaussians) |
| `checkpoints/cifar10_l4_seed200_pred.npy` | Test predictions from the training process |

Inference needs **only** the feature file (or a live encoder) and the `.npz` checkpoint.

### Expected numbers

- **This README demo** reports a **single split** (`seed=200`, `L=4`).  
- The paper table reports the **mean ± std over 10 nested splits** (seeds `200–209`), which for CIFAR-10 at 4 labels/class is about **98.75%** top-1 for SemiOccam.  
- Do not treat the single-seed demo as the paper mean.

---

## Python API

```python
from semioccam import SemiOccam
from semioccam.data import create_label_split
from semioccam.features import load_feature_file

train_x, train_y, test_x, test_y = load_feature_file("data/vit/cifar10/cifar10_vit_features.pt")
labeled = create_label_split(train_y, labels_per_class=4, seed=200)

clf = SemiOccam()
clf.fit(train_x, train_y, labeled)
clf.save("checkpoints/cifar10_l4_seed200.npz")

clf2 = SemiOccam.load("checkpoints/cifar10_l4_seed200.npz")
pred = clf2.predict(test_x)   # applies saved PCA automatically
print((pred == test_y).mean())
```

---

## Datasets

### CIFAR-10 / CIFAR-100

Downloaded automatically by `torchvision` into `--data-root` (default `./data`).

```bash
python scripts/extract_features.py --dataset cifar100
python scripts/train.py --dataset cifar100 --labels-per-class 4 --seed 200 \
  --save checkpoints/cifar100_l4_seed200.npz
```

### CleanSTL-10

Deduplicated STL-10 release (train/test exact-hash duplicates removed):

- Dataset: [https://huggingface.co/datasets/Shu1L0n9/CleanSTL-10](https://huggingface.co/datasets/Shu1L0n9/CleanSTL-10)
- Duplicate index list shipped here: `stl-10_duplicate_indices.csv`

```bash
python -m pip install datasets
python scripts/extract_features.py --dataset cleanstl10
python scripts/train.py --dataset cleanstl10 --labels-per-class 4 --seed 100 \
  --feature-file data/vit/cleanstl10/cleanstl10_vit_features.pt \
  --save checkpoints/cleanstl10_l4_seed100.npz
```

If Hugging Face is unavailable, the loader can rebuild CleanSTL-10 from torchvision STL-10 using `stl-10_duplicate_indices.csv`.

---

## Layout

```
semioccam/               # library (SemiOccam + helpers)
scripts/
  extract_features.py    # DINOv2 feature extraction
  train.py               # fit + save (+ optional test score)
  evaluate.py            # load checkpoint and evaluate
stl-10_duplicate_indices.csv
requirements.txt
LICENSE                  # Apache-2.0
```

---

## Citation

If you use this code or CleanSTL-10, please cite the SemiOccam paper.
