"""Dataset with input variants: full, lungs_removed, lungs_only (via the provided lung masks)."""
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

CLASSES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
VARIANTS = ("full", "lungs_removed", "lungs_only")


def build_transform(train: bool, img_size: int = 224, resize: bool = True):
    ops = [T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BILINEAR)] if resize else []
    if train:
        # Same augmentation for all classes. No horizontal flip (it would move the heart to the right).
        ops += [
            T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1), fill=0),
            T.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    # Workers return uint8 [1,H,W]; grayscale->3 channels + ImageNet normalisation run on the GPU in
    # `to_model_input` (identical maths to Grayscale(3)+ToTensor+Normalize, 12x less inter-process data).
    ops += [T.PILToTensor()]
    return T.Compose(ops)


def to_model_input(x_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 [B,1,H,W] -> float [B,3,H,W], scaled to [0,1], grayscale replicated to 3 channels, ImageNet-normalised."""
    x = x_uint8.float().div_(255.0).expand(-1, 3, -1, -1)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def apply_variant(img: Image.Image, mask_path: str, variant: str) -> Image.Image:
    if variant == "full":
        return img
    mask = Image.open(mask_path).convert("L").resize(img.size, Image.NEAREST)
    m = (np.asarray(mask) > 127).astype(np.uint8)
    a = np.asarray(img)
    if variant == "lungs_removed":
        a = a * (1 - m)
    elif variant == "lungs_only":
        a = a * m
    else:
        raise ValueError(variant)
    return Image.fromarray(a.astype(np.uint8), mode="L")


def apply_variant_arrays(img: np.ndarray, mask: np.ndarray, variant: str) -> np.ndarray:
    if variant == "lungs_removed":
        return img * (1 - mask)
    if variant == "lungs_only":
        return img * mask
    return img


class CXRDataset(Dataset):
    """Uses the pre-resized uint8 cache (data/cache/<split>_img224.npy, built by src.build_cache) when it exists,
    otherwise the original PNGs. The cache rows are in the same order as splits/<split>.csv."""

    def __init__(self, csv_path, root, train=False, variant="full", img_size=224, use_cache=True):
        assert variant in VARIANTS
        self.df = pd.read_csv(csv_path)
        self.labels = self.df.label_idx.values.astype(int)
        self.root = root
        self.variant = variant
        split = os.path.splitext(os.path.basename(csv_path))[0]
        self.cache = (f"{root}/cache/{split}_img{img_size}.npy", f"{root}/cache/{split}_mask{img_size}.npy")
        self.use_cache = use_cache and all(os.path.exists(p) for p in self.cache)
        self.tf = build_transform(train, img_size, resize=not self.use_cache)
        self._img = self._mask = None
        if self.use_cache:
            # Loaded once into shared memory; DataLoader workers receive a handle, not a copy.
            # (Random memmap reads from the HDD were seek-bound at ~100-400 img/s.)
            self._img = torch.from_numpy(np.load(self.cache[0])).share_memory_()
            if variant != "full":
                self._mask = torch.from_numpy(np.load(self.cache[1])).share_memory_()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        if self.use_cache:
            a = self._img[i].numpy()
            if self._mask is not None:
                a = apply_variant_arrays(a, self._mask[i].numpy(), self.variant)
            img = Image.fromarray(a, mode="L")
        else:
            r = self.df.iloc[i]
            img = Image.open(f"{self.root}/{r.image_path}").convert("L")
            img = apply_variant(img, f"{self.root}/{r.mask_path}", self.variant)
        return self.tf(img), int(self.labels[i])
