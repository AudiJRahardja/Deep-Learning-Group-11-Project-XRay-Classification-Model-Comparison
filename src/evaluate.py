"""Evaluate a finished run on the VALIDATION set (test set stays untouched).
python -m src.evaluate --run <id>     -> results/<id>/{metrics.json, val_predictions.csv, confusion_matrix.png, curves.png}
python -m src.evaluate --summary      -> results/summary.csv (all evaluated runs)"""
import argparse
import glob
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from src.dataset import CLASSES, CXRDataset, to_model_input
from src.models import build_model, count_params

SHORT = {"COVID": "COVID-19", "Lung_Opacity": "Lung Opacity", "Normal": "Normal", "Viral Pneumonia": "Viral Pneumonia"}


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        x = to_model_input(x.to(device, non_blocking=True))
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(x)
        probs.append(out.float().softmax(1).cpu()); ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


@torch.no_grad()
def latency_ms(model, ds, device, amp, n=100, warmup=10):
    """Single-image GPU latency: preprocessing on GPU + forward pass, batch size 1, data already in memory."""
    model.eval()
    xs = [ds[i][0][None] for i in range(n + warmup)]
    times = []
    for k, x in enumerate(xs):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        xi = to_model_input(x.to(device))
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            model(xi)
        if device == "cuda":
            torch.cuda.synchronize()
        if k >= warmup:
            times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times)), float(np.mean(times))


def plot_curves(hist, cfg, summ, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, (col, name) in enumerate([("loss", "Loss (class-weighted CE)" if cfg["loss"] == "weighted_ce" else "Loss (CE)"),
                                     ("macro_f1", "Macro F1")]):
        ax[k].plot(hist.epoch, hist[f"train_{col}"], "o-", label="train (augmented, train mode)")
        ax[k].plot(hist.epoch, hist[f"val_{col}"], "s-", label="validation")
        if cfg.get("pretrained") and cfg.get("freeze_epochs", 0) > 0:
            ax[k].axvline(cfg["freeze_epochs"] + 0.5, color="gray", ls=":", lw=1)
            ax[k].text(cfg["freeze_epochs"] + 0.55, ax[k].get_ylim()[1], "backbone unfrozen", fontsize=7,
                       va="top", color="gray")
        ax[k].axvline(summ["best_epoch"], color="green", ls="--", lw=1, label=f"best epoch ({summ['best_epoch']})")
        ax[k].set_xlabel("epoch"); ax[k].set_title(name); ax[k].set_xticks(hist.epoch); ax[k].grid(alpha=.3)
        ax[k].legend(fontsize=8)
    fig.suptitle(f"{cfg['id']}: {cfg['model']} | input={cfg['variant']} | loss={cfg['loss']}", fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def plot_cm(cm, run_id, path):
    cmn = cm / cm.sum(1, keepdims=True)
    labels = [SHORT[c] for c in CLASSES]
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n({cmn[i, j]:.1%})", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > .6 else "black")
    ax.set_xticks(range(4), labels, rotation=30, ha="right"); ax.set_yticks(range(4), labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{run_id}: validation confusion matrix\n(count, row-normalised = recall)", fontsize=9)
    plt.colorbar(im, fraction=.046); plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def evaluate(run_id):
    out = Path("results") / run_id
    cfg = json.load(open(out / "config.json"))
    summ = json.load(open(out / "train_summary.json"))
    hist = pd.read_csv(out / "history.csv")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = cfg["amp"] and device == "cuda"
    model = build_model(cfg["model"], len(CLASSES), pretrained=False)
    ck = torch.load(Path("checkpoints") / run_id / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"]); model.to(device)

    ds = CXRDataset(f"{cfg['splits_dir']}/val.csv", cfg["data_root"], train=False, variant=cfg["variant"],
                    img_size=cfg["img_size"])
    probs, y = predict(model, DataLoader(ds, 64, shuffle=False, num_workers=0), device, amp)
    pred = probs.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(4), zero_division=0)
    cm = confusion_matrix(y, pred, labels=range(4))
    lat_med, lat_mean = latency_ms(model, ds, device, amp)
    m = dict(run=run_id, split="val", model=cfg["model"], variant=cfg["variant"], loss=cfg["loss"],
             n_val=int(len(y)), accuracy=float(accuracy_score(y, pred)),
             macro_f1=float(f1_score(y, pred, average="macro")),
             per_class={c: dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(s[i]))
                        for i, c in enumerate(CLASSES)},
             confusion_matrix=cm.tolist(), n_params=count_params(model),
             train_time_s=summ["train_time_s"], epochs_run=summ["epochs_run"], best_epoch=summ["best_epoch"],
             early_stopped=summ["early_stopped"], checkpoint_epoch=int(ck["epoch"]),
             inference_ms_per_image_median=lat_med, inference_ms_per_image_mean=lat_mean,
             inference_setup=f"{cfg.get('gpu') or device}, batch 1, AMP={amp}, GPU preprocessing + forward, median of 100",
             overfit_gap_best_epoch=dict(  # train metrics are measured with augmentation + dropout active
                 train_macro_f1=float(hist.train_macro_f1[summ["best_epoch"] - 1]),
                 val_macro_f1=float(hist.val_macro_f1[summ["best_epoch"] - 1])))
    assert abs(m["macro_f1"] - ck["val_macro_f1"]) < 2e-3, "re-evaluated F1 differs from training-time F1"
    json.dump(m, open(out / "metrics.json", "w"), indent=2)
    pd.DataFrame(dict(image_path=ds.df.image_path, true=[CLASSES[i] for i in y], pred=[CLASSES[i] for i in pred],
                      **{f"p_{c}": probs[:, i] for i, c in enumerate(CLASSES)})).to_csv(out / "val_predictions.csv", index=False)
    plot_cm(cm, run_id, out / "confusion_matrix.png")
    plot_curves(hist, cfg, summ, out / "curves.png")
    print(json.dumps({k: v for k, v in m.items() if k not in ("per_class", "confusion_matrix")}, indent=2))
    write_summary()


def write_summary():
    rows = []
    for f in sorted(glob.glob("results/*/metrics.json")):
        m = json.load(open(f))
        row = dict(run=m["run"], model=m["model"], variant=m["variant"], loss=m["loss"], accuracy=m["accuracy"],
                   macro_f1=m["macro_f1"], **{f"recall_{c}": m["per_class"][c]["recall"] for c in CLASSES},
                   **{f"f1_{c}": m["per_class"][c]["f1"] for c in CLASSES},
                   n_params=m["n_params"], train_time_s=m["train_time_s"], epochs_run=m["epochs_run"],
                   best_epoch=m["best_epoch"], inference_ms_median=m["inference_ms_per_image_median"])
        rows.append(row)
    order = ["baseline", "e1", "e2", "e3", "e4", "e5", "e6"]
    df = pd.DataFrame(rows)
    df["_o"] = df.run.map(lambda r: order.index(r) if r in order else 99)
    df.sort_values("_o").drop(columns="_o").to_csv("results/summary.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    evaluate(a.run) if a.run else write_summary()
