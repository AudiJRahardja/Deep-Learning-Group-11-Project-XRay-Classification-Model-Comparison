"""Sanity-check one batch and save augmentation / input-variant previews.  python -m src.preview"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import CLASSES, IMAGENET_MEAN, IMAGENET_STD, CXRDataset, to_model_input

OUT = "results/data_audit"


def denorm(x):
    x = to_model_input(x[None])[0]
    x = x.permute(1, 2, 0).numpy() * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    return np.clip(x, 0, 1)


def main():
    torch.manual_seed(42)
    ds = CXRDataset("splits/train.csv", "data", train=True, variant="full")
    xu8, y = next(iter(DataLoader(ds, 32, shuffle=True, num_workers=0)))
    x = to_model_input(xu8)
    info = dict(batch_shape=list(x.shape), dtype=str(x.dtype), min=float(x.min()), max=float(x.max()),
                mean=float(x.mean()), std=float(x.std()), labels_in_batch={CLASSES[i]: int((y == i).sum()) for i in range(4)},
                channels_identical=bool(torch.allclose(x[:, 0] * IMAGENET_STD[0] + IMAGENET_MEAN[0],
                                                       x[:, 1] * IMAGENET_STD[1] + IMAGENET_MEAN[1], atol=1e-5)))
    json.dump(info, open(f"{OUT}/batch_sanity.json", "w"), indent=2)
    print(json.dumps(info, indent=2))

    # augmentation preview: 1 image per class, original + 5 augmented draws
    fig, ax = plt.subplots(4, 6, figsize=(12, 8.6))
    val_ds = CXRDataset("splits/train.csv", "data", train=False)
    for r, c in enumerate(range(4)):
        idx = int(np.nonzero(ds.df.label_idx.values == c)[0][0])
        ax[r, 0].imshow(denorm(val_ds[idx][0])); ax[r, 0].set_title(f"{CLASSES[c]}\noriginal", fontsize=8)
        for k in range(1, 6):
            ax[r, k].imshow(denorm(ds[idx][0])); ax[r, k].set_title(f"augmented #{k}", fontsize=8)
    for a in ax.flat: a.axis("off")
    plt.tight_layout(); plt.savefig(f"{OUT}/augmentation_preview.png", dpi=100); plt.close()

    # input variants preview (used by E3 / E6)
    fig, ax = plt.subplots(4, 3, figsize=(7.5, 10))
    for r, c in enumerate(range(4)):
        idx = int(np.nonzero(ds.df.label_idx.values == c)[0][1])
        for k, v in enumerate(["full", "lungs_removed", "lungs_only"]):
            d = CXRDataset("splits/train.csv", "data", train=False, variant=v)
            ax[r, k].imshow(denorm(d[idx][0])); ax[r, k].set_title(f"{CLASSES[c]} | {v}", fontsize=8); ax[r, k].axis("off")
    plt.tight_layout(); plt.savefig(f"{OUT}/input_variants_preview.png", dpi=100); plt.close()


if __name__ == "__main__":
    main()
