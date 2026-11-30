"""One-time cache: each split resized to 224x224 (image: bilinear, mask: nearest) into uint8 .npy files.
Why: data/ lives on a spinning HDD; random reads of ~21k small PNGs capped the DataLoader at ~100 img/s.
The resize is the first (deterministic) step of the pipeline anyway; augmentation still happens on the fly.
python -m src.build_cache"""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

SIZE = 224
ROOT = "data"
OUT = "data/cache"


def load(paths):
    ip, mp = paths
    img = Image.open(f"{ROOT}/{ip}").convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    m = Image.open(f"{ROOT}/{mp}").convert("L").resize((SIZE, SIZE), Image.NEAREST)
    return np.asarray(img, np.uint8), (np.asarray(m) > 127).astype(np.uint8)


def main():
    os.makedirs(OUT, exist_ok=True)
    for split in ("train", "val", "test"):
        df = pd.read_csv(f"splits/{split}.csv")
        with Pool(10) as p:
            res = p.map(load, list(zip(df.image_path, df.mask_path)), chunksize=64)
        np.save(f"{OUT}/{split}_img{SIZE}.npy", np.stack([r[0] for r in res]))
        np.save(f"{OUT}/{split}_mask{SIZE}.npy", np.stack([r[1] for r in res]))
        print(split, len(df))


if __name__ == "__main__":
    main()
