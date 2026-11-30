"""Config-driven training.  python -m src.train --config configs/<id>.yaml [--smoke] [--benchmark N]"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.dataset import CLASSES, CXRDataset, to_model_input
from src.models import build_model, count_params, set_backbone_trainable

DEFAULTS = dict(
    model="baseline_cnn", pretrained=False, variant="full", loss="weighted_ce",
    epochs=10, patience=3, batch_size=32, img_size=224, weight_decay=1e-4,
    lr=1e-3,            # scratch model lr / phase-2 lr for pretrained models
    head_lr=1e-3, freeze_epochs=0,  # phase 1 for pretrained models
    num_workers=4, seed=42, amp=True, data_root="data", splits_dir="splits",
)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True  # speed; tiny nondeterminism in conv algos is accepted and documented


def load_cfg(path):
    cfg = dict(DEFAULTS)
    cfg.update(yaml.safe_load(open(path)))
    cfg["id"] = cfg.get("id", Path(path).stem)
    return cfg


def class_weights(train_csv):
    counts = pd.read_csv(train_csv).label_idx.value_counts().reindex(range(len(CLASSES))).values.astype(float)
    w = 1.0 / counts
    w = w / w.sum() * len(CLASSES)  # normalised so the mean weight is 1
    return torch.tensor(w, dtype=torch.float32), counts


def run_epoch(model, loader, crit, device, amp, optimizer=None, scaler=None, scheduler=None,
              frozen_backbone=False, max_batches=None):
    train = optimizer is not None
    model.train(train)
    if train and frozen_backbone:
        model.features.eval()  # keep pretrained BN statistics fixed while the backbone is frozen
    tot_loss, n, preds, ys = 0.0, 0, [], []
    data_wait, t_last = 0.0, time.time()
    with torch.set_grad_enabled(train):
        for b, (x, y) in enumerate(loader):
            data_wait += time.time() - t_last
            if max_batches and b >= max_batches:
                break
            x = to_model_input(x.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                out = model(x)
                loss = crit(out.float(), y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if scheduler is not None:
                    scheduler.step()
            tot_loss += loss.item() * len(y); n += len(y)
            preds.append(out.argmax(1).cpu()); ys.append(y.cpu())
            t_last = time.time()
    p, t = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return dict(loss=tot_loss / n, acc=float((p == t).mean()), data_wait_s=data_wait,
                macro_f1=float(f1_score(t, p, average="macro", labels=range(len(CLASSES)), zero_division=0)))


def _worker_init(_):
    torch.set_num_threads(1)  # avoid CPU oversubscription across workers


def make_loaders(cfg):
    sd, root = cfg["splits_dir"], cfg["data_root"]
    tr = CXRDataset(f"{sd}/train.csv", root, train=True, variant=cfg["variant"], img_size=cfg["img_size"])
    va = CXRDataset(f"{sd}/val.csv", root, train=False, variant=cfg["variant"], img_size=cfg["img_size"])
    g = torch.Generator(); g.manual_seed(cfg["seed"])
    kw = dict(num_workers=cfg["num_workers"], pin_memory=True, persistent_workers=cfg["num_workers"] > 0,
              worker_init_fn=_worker_init)
    return (DataLoader(tr, cfg["batch_size"], shuffle=True, drop_last=True, generator=g, **kw),
            DataLoader(va, cfg["batch_size"] * 2, shuffle=False, **kw))


def benchmark(cfg, n_batches):
    device = "cuda"
    model = build_model(cfg["model"], len(CLASSES), cfg["pretrained"]).to(device)
    tl, vl = make_loaders(cfg)
    w, _ = class_weights(f"{cfg['splits_dir']}/train.csv")
    crit = nn.CrossEntropyLoss(weight=w.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(enabled=cfg["amp"])
    # warm-up: on Windows each spawned worker needs a few seconds to start, so wait until all are alive
    t_w = time.time()
    run_epoch(model, vl, crit, device, cfg["amp"], max_batches=3 * cfg["num_workers"])
    run_epoch(model, tl, crit, device, cfg["amp"], opt, scaler, max_batches=4 * cfg["num_workers"])
    print(f"worker start-up + warm-up: {time.time() - t_w:.0f}s")
    torch.cuda.synchronize(); t0 = time.time()
    r = run_epoch(model, tl, crit, device, cfg["amp"], opt, scaler, max_batches=n_batches)
    torch.cuda.synchronize(); t_train = (time.time() - t0) / n_batches
    print("train data wait s/batch", r["data_wait_s"] / n_batches)
    t0 = time.time()
    nv = min(n_batches, len(vl)); run_epoch(model, vl, crit, device, cfg["amp"], max_batches=nv)
    torch.cuda.synchronize(); t_val = (time.time() - t0) / nv
    epoch_s = t_train * len(tl) + t_val * len(vl)
    res = dict(model=cfg["model"], n_batches=n_batches, train_s_per_batch=t_train, val_s_per_batch=t_val,
               train_batches_per_epoch=len(tl), val_batches_per_epoch=len(vl), est_epoch_s=epoch_s,
               est_run_s_at_max_epochs=epoch_s * cfg["epochs"],
               peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9)
    print(json.dumps(res, indent=2))
    os.makedirs("results/benchmarks", exist_ok=True)
    json.dump(res, open(f"results/benchmarks/{cfg['id']}.json", "w"), indent=2)


def train(cfg, smoke=False):
    seed_everything(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = cfg["amp"] and device == "cuda"
    run_id = cfg["id"] + ("_smoke" if smoke else "")
    out_dir, ck_dir = Path("results") / run_id, Path("checkpoints") / run_id
    out_dir.mkdir(parents=True, exist_ok=True); ck_dir.mkdir(parents=True, exist_ok=True)
    epochs = 1 if smoke else cfg["epochs"]
    max_b = 20 if smoke else None

    tl, vl = make_loaders(cfg)
    w, counts = class_weights(f"{cfg['splits_dir']}/train.csv")
    crit = nn.CrossEntropyLoss(weight=w.to(device) if cfg["loss"] == "weighted_ce" else None)
    model = build_model(cfg["model"], len(CLASSES), cfg["pretrained"]).to(device)
    scaler = torch.amp.GradScaler(enabled=amp)

    cfg_out = dict(cfg, run_id=run_id, device=device,
                   gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
                   torch=torch.__version__, n_params=count_params(model),
                   class_weights=dict(zip(CLASSES, w.tolist())), train_counts=dict(zip(CLASSES, counts.tolist())),
                   train_size=len(tl.dataset), val_size=len(vl.dataset), smoke=smoke)
    json.dump(cfg_out, open(out_dir / "config.json", "w"), indent=2)

    freeze = cfg["freeze_epochs"] if cfg["pretrained"] else 0

    def make_opt_sched(phase2_epochs, lr, params):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg["weight_decay"])
        steps = max(1, phase2_epochs * (max_b or len(tl)))
        return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    if freeze > 0:
        set_backbone_trainable(model, False)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=cfg["head_lr"], weight_decay=cfg["weight_decay"])
        sched = None
    else:
        opt, sched = make_opt_sched(epochs, cfg["lr"], model.parameters())

    hist, best, bad, t_start = [], -1.0, 0, time.time()
    for ep in range(1, epochs + 1):
        phase = "head_only" if ep <= freeze else ("finetune_all" if cfg["pretrained"] else "scratch")
        if cfg["pretrained"] and ep == freeze + 1 and freeze > 0:
            set_backbone_trainable(model, True)
            opt, sched = make_opt_sched(epochs - freeze, cfg["lr"], model.parameters())
        lr_now = opt.param_groups[0]["lr"]
        t0 = time.time()
        trm = run_epoch(model, tl, crit, device, amp, opt, scaler, sched, frozen_backbone=(phase == "head_only"),
                        max_batches=max_b)
        vam = run_epoch(model, vl, crit, device, amp, max_batches=max_b)
        row = dict(epoch=ep, phase=phase, lr_start=lr_now, train_loss=trm["loss"], train_acc=trm["acc"],
                   train_macro_f1=trm["macro_f1"], val_loss=vam["loss"], val_acc=vam["acc"],
                   val_macro_f1=vam["macro_f1"], epoch_time_s=time.time() - t0)
        hist.append(row); pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
        improved = vam["macro_f1"] > best
        if improved:
            best, bad = vam["macro_f1"], 0
            torch.save(dict(model=model.state_dict(), epoch=ep, val_macro_f1=best, cfg=cfg), ck_dir / "best.pt")
        else:
            bad += 1
        print(f"[{run_id}] ep {ep}/{epochs} {phase} train loss {trm['loss']:.4f} f1 {trm['macro_f1']:.4f} | "
              f"val loss {vam['loss']:.4f} acc {vam['acc']:.4f} f1 {vam['macro_f1']:.4f} "
              f"{'*' if improved else ''} ({row['epoch_time_s']:.0f}s)", flush=True)
        if bad >= cfg["patience"]:
            print(f"[{run_id}] early stopping at epoch {ep}", flush=True)
            break
    train_time = time.time() - t_start
    best_ep = int(pd.DataFrame(hist).val_macro_f1.idxmax()) + 1
    json.dump(dict(train_time_s=train_time, epochs_run=len(hist), best_epoch=best_ep, best_val_macro_f1=best,
                   early_stopped=len(hist) < epochs, max_epochs=epochs),
              open(out_dir / "train_summary.json", "w"), indent=2)
    print(f"[{run_id}] done in {train_time:.0f}s, best val macro F1 {best:.4f} at epoch {best_ep}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true", help="1 epoch, 20 batches, sanity check")
    ap.add_argument("--benchmark", type=int, default=0, help="time N training batches and exit")
    a = ap.parse_args()
    c = load_cfg(a.config)
    benchmark(c, a.benchmark) if a.benchmark else train(c, a.smoke)
