"""Data audit -> results/data_audit/.  python -m src.data_audit
Checks readability, size/mode per class, near-duplicates (pHash), class x source, sample grid."""
import json
import os
from collections import Counter
from multiprocessing import Pool

import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.dataset import CLASSES

ROOT = "data"
DS = "COVID-19_Radiography_Dataset"
OUT = "results/data_audit"
PHASH_THRESHOLD = 2  # stage 1: Hamming distance on 64-bit pHash <= 2 -> candidate pair
MAD_THRESHOLD = 10.0  # stage 2: mean abs. pixel difference (64x64 grayscale, 0-255) <= 10 -> confirmed duplicate
# Threshold chosen by visual inspection: all candidate pairs up to MAD 9.8 were the same image (re-encoded/cropped copies);
# from MAD 10.9 upward they were different patients. See near_duplicate_examples.png.
# (pHash alone at d=2 matched visibly different patients: CXRs look alike at 8x8 DCT resolution.)


def inspect(args):
    cls, fname = args
    ip, mp = f"{DS}/{cls}/images/{fname}", f"{DS}/{cls}/masks/{fname}"
    rec = dict(cls=cls, file=fname, image_path=ip, mask_path=mp, readable=True, err="")
    try:
        im = Image.open(f"{ROOT}/{ip}"); im.load()
        rec.update(width=im.size[0], height=im.size[1], mode=im.mode)
        rec["phash"] = str(imagehash.phash(im.convert("L")))
        mk = Image.open(f"{ROOT}/{mp}"); mk.load()
        rec.update(mask_w=mk.size[0], mask_h=mk.size[1],
                   mask_frac=float((np.asarray(mk.convert("L")) > 127).mean()))
    except Exception as e:  # noqa: BLE001
        rec.update(readable=False, err=repr(e))
    return rec


def near_dup_pairs(hashes, thr):
    bits = np.array([int(h, 16) for h in hashes], dtype=np.uint64)
    pairs = []
    for i in range(len(bits) - 1):
        d = np.bitwise_count(bits[i + 1:] ^ bits[i])
        for j in np.nonzero(d <= thr)[0]:
            pairs.append((i, i + 1 + int(j), int(d[j])))
    return pairs


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(c, f) for c in CLASSES for f in sorted(os.listdir(f"{ROOT}/{DS}/{c}/images"))]
    with Pool(10) as p:
        df = pd.DataFrame(p.map(inspect, jobs, chunksize=200))
    df["label_idx"] = df.cls.map({c: i for i, c in enumerate(CLASSES)})

    # 1. unreadable + size/mode
    df[~df.readable].to_csv(f"{OUT}/unreadable.csv", index=False)
    ok = df[df.readable].reset_index(drop=True)
    stats = (ok.assign(size=ok.width.astype(str) + "x" + ok.height.astype(str),
                       mask_size=ok.mask_w.astype(str) + "x" + ok.mask_h.astype(str))
             .groupby(["cls", "size", "mode", "mask_size"]).size().rename("count").reset_index())
    stats.to_csv(f"{OUT}/image_size_mode.csv", index=False)
    ok.groupby("cls").mask_frac.describe().to_csv(f"{OUT}/mask_area_fraction.csv")

    # 2. near-duplicates
    cand = near_dup_pairs(ok.phash.tolist(), PHASH_THRESHOLD)

    def small(k):
        return np.asarray(Image.open(f"{ROOT}/{ok.image_path[k]}").convert("L").resize((64, 64), Image.BILINEAR), dtype=float)
    pdf = pd.DataFrame([dict(ia=i, ib=j, a=ok.file[i], a_cls=ok.cls[i], b=ok.file[j], b_cls=ok.cls[j], hamming=d,
                             mad=float(np.abs(small(i) - small(j)).mean())) for i, j, d in cand])
    pdf["confirmed"] = pdf.mad <= MAD_THRESHOLD
    pdf.drop(columns=["ia", "ib"]).to_csv(f"{OUT}/near_duplicate_candidates.csv", index=False)
    pairs = [(r.ia, r.ib, r.hamming) for r in pdf[pdf.confirmed].itertuples()]
    parent = list(range(len(ok)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, j, _ in pairs:
        parent[find(i)] = find(j)
    ok["cluster"] = [find(i) for i in range(len(ok))]
    csize = ok.cluster.map(ok.cluster.value_counts())
    n_cls = ok.groupby("cluster").cls.nunique()
    ok["conflict"] = ok.cluster.map(n_cls) > 1
    # keep the first file of each single-label cluster; drop all members of cross-class clusters
    first = ~ok.duplicated("cluster", keep="first")
    ok["keep"] = first & ~ok.conflict
    ok["drop_reason"] = np.where(ok.keep, "", np.where(ok.conflict, "cross_class_duplicate", "within_class_duplicate"))
    summary = ok.groupby("cls").agg(original=("file", "size"), in_dup_clusters=("cluster", lambda s: int((csize[s.index] > 1).sum())),
                                    removed=("keep", lambda s: int((~s).sum())), kept=("keep", "sum")).reset_index()
    summary.to_csv(f"{OUT}/dedup_summary.csv", index=False)
    ok.drop(columns=["phash"]).to_csv(f"{OUT}/manifest.csv", index=False)

    # 3. class x source (metadata URL)
    meta = []
    for c in CLASSES:
        m = pd.read_excel(f"{ROOT}/{DS}/{c}.metadata.xlsx")
        m.columns = [x.strip().upper() for x in m.columns]
        meta.append(m.assign(cls=c))
    meta = pd.concat(meta)
    meta.to_csv(f"{OUT}/metadata_all.csv", index=False)
    ct = pd.crosstab(meta.URL.fillna("(missing)"), meta.cls, margins=True)
    ct.to_csv(f"{OUT}/class_by_source.csv")

    # 4. sample grid, 4 per class (seeded)
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(4, 4, figsize=(10, 10.5))
    for r, c in enumerate(CLASSES):
        sub = ok[ok.cls == c].iloc[rng.choice((ok.cls == c).sum(), 4, replace=False)]
        for k, (_, row) in enumerate(sub.iterrows()):
            ax[r, k].imshow(Image.open(f"{ROOT}/{row.image_path}").convert("L"), cmap="gray")
            ax[r, k].set_title(f"{c}\n{row.file}", fontsize=7); ax[r, k].axis("off")
    plt.tight_layout(); plt.savefig(f"{OUT}/sample_grid.png", dpi=110); plt.close()

    # near-duplicate examples for visual verification of the threshold
    if len(pdf):
        ex = pd.concat([pdf[pdf.confirmed].sort_values("mad", ascending=False).head(4),
                        pdf[~pdf.confirmed].sort_values("mad").head(4)])
        fig, ax = plt.subplots(len(ex), 2, figsize=(5, 2.6 * len(ex)))
        ax = np.atleast_2d(ax)
        for r, (_, row) in enumerate(ex.iterrows()):
            for k, (f, c) in enumerate([(row.a, row.a_cls), (row.b, row.b_cls)]):
                ax[r, k].imshow(Image.open(f"{ROOT}/{DS}/{c}/images/{f}").convert("L"), cmap="gray")
                ax[r, k].set_title(f"{f} d={row.hamming} mad={row.mad:.1f} {'DUP' if row.confirmed else 'not dup'}", fontsize=7); ax[r, k].axis("off")
        plt.tight_layout(); plt.savefig(f"{OUT}/near_duplicate_examples.png", dpi=100); plt.close()

    # hamming distance histogram 0..6 (to justify threshold)
    hist = Counter(d for _, _, d in near_dup_pairs(ok.phash.tolist(), 6))
    json.dump(dict(phash_threshold=PHASH_THRESHOLD, mad_threshold=MAD_THRESHOLD, n_unreadable=int((~df.readable).sum()),
                   n_candidate_pairs=len(pdf), n_confirmed_pairs=len(pairs),
                   n_confirmed_cross_class_pairs=int((pdf.confirmed & (pdf.a_cls != pdf.b_cls)).sum()), pair_count_by_hamming_0_to_6={str(k): hist[k] for k in sorted(hist)},
                   n_kept=int(ok.keep.sum()), n_removed=int((~ok.keep).sum()),
                   n_cross_class_files_removed=int(ok.conflict.sum())),
              open(f"{OUT}/audit_summary.json", "w"), indent=2)
    print(summary.to_string(index=False)); print(stats.to_string(index=False)); print(ct.to_string())
    print(open(f"{OUT}/audit_summary.json").read())


if __name__ == "__main__":
    main()
