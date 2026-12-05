"""Paper-locked SemiOccam hyperparameters."""

DEFAULTS = {
    "pca_dim": 256,
    "pca_random_state": 0,
    "knn_k": 20,
    "temperature": 0.25,
    "gamma": 2.0,
    "eta": 0.8,
    "ridge": 1e-2,
    "backbone": "vit_large_patch14_reg4_dinov2.lvd142m",
    "image_size": 518,
}
