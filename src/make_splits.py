"""Stratified 70/15/15 split (seed 42) of the de-duplicated manifest -> splits/{train,val,test}.csv"""
import os

import pandas as pd
from sklearn.model_selection import train_test_split

from src.dataset import CLASSES

SEED = 42


def main():
    m = pd.read_csv("results/data_audit/manifest.csv")
    m = m[m.keep][["image_path", "mask_path", "cls", "label_idx", "file"]].reset_index(drop=True)
    train, rest = train_test_split(m, test_size=0.30, stratify=m.label_idx, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest.label_idx, random_state=SEED)
    os.makedirs("splits", exist_ok=True)
    for name, d in [("train", train), ("val", val), ("test", test)]:
        d.sort_values(["label_idx", "file"]).to_csv(f"splits/{name}.csv", index=False)
    tab = pd.DataFrame({n: d.cls.value_counts() for n, d in [("train", train), ("val", val), ("test", test)]}).reindex(CLASSES)
    tab["total"] = tab.sum(axis=1)
    tab.loc["Total"] = tab.sum()
    tab.index.name = "class"
    tab.to_csv("results/split_counts.csv")
    assert not (set(train.file) & set(val.file) or set(train.file) & set(test.file) or set(val.file) & set(test.file))
    print(tab.to_string())


if __name__ == "__main__":
    main()
