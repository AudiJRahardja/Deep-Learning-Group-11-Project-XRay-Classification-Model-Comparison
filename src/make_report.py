"""Build docs/progress_report.md (+ .docx) from files produced by the pipeline.
All numbers are read from results/ and splits/; the hand-written interpretation lives in docs/analysis.md
(it must not introduce numbers that are not in the auto-generated tables/facts).
python -m src.make_report"""
import json
import os
import re
import shutil
from pathlib import Path

import pandas as pd

from src.dataset import CLASSES

R = Path("results")
REP = Path("docs")
FIG = REP / "figures"
NAME = {"COVID": "COVID-19", "Lung_Opacity": "Lung Opacity", "Normal": "Normal", "Viral Pneumonia": "Viral Pneumonia"}
PLAN = [  # id, change, reference, why
    ("Baseline", "custom 4-block CNN, trained from scratch", "–", "minimum reference"),
    ("E1", "architecture: MobileNetV2, ImageNet-pretrained", "Baseline", "does transfer learning help?"),
    ("E2", "loss: plain CE (no class weights)", "E1", "effect of imbalance handling on minority classes"),
    ("E3", "input: lungs removed (mask area blacked out)", "E1",
     "shortcut test: a high score here means the model uses cues outside the lungs"),
    ("E4", "architecture: DenseNet121", "E1", "heavier backbone with a CXR track record"),
    ("E5", "architecture: EfficientNet-B0", "E1", "accuracy per parameter"),
    ("E6", "input: lungs only", "E1", "does restricting the input to the lungs keep performance?"),
]


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def fmt_time(s):
    return f"{int(s // 60)} min {int(round(s % 60))} s"


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(out)


def run_status(rid):
    d = R / rid
    if (d / "metrics.json").exists():
        return "done"
    if (d / "history.csv").exists():
        return "started, not finished/evaluated"
    return "planned"


def load_metrics(rid):
    p = R / rid / "metrics.json"
    return json.load(open(p)) if p.exists() else None


def run_facts(rid, m):
    """Plain-language facts computed from history.csv and metrics.json."""
    h = pd.read_csv(R / rid / "history.csv")
    cfg = json.load(open(R / rid / "config.json"))
    be = m["best_epoch"]
    last = h.iloc[-1]
    vmin_ep = int(h.val_loss.idxmin()) + 1
    f = [f"Ran {m['epochs_run']} of max {cfg['epochs']} epochs"
         + (" (stopped early: no val macro-F1 gain for "
            f"{cfg['patience']} epochs)" if m["early_stopped"] else "")
         + f"; best val macro F1 at epoch {be}; training time {fmt_time(m['train_time_s'])}.",
         f"At the best epoch: train macro F1 {h.train_macro_f1[be - 1]:.3f} vs val macro F1 {h.val_macro_f1[be - 1]:.3f} "
         f"(gap {h.train_macro_f1[be - 1] - h.val_macro_f1[be - 1]:+.3f}); train loss {h.train_loss[be - 1]:.3f} vs "
         f"val loss {h.val_loss[be - 1]:.3f}. (Train metrics are measured during training, with augmentation and dropout on.)",
         f"Lowest val loss at epoch {vmin_ep} ({h.val_loss.min():.3f}); val loss at the last epoch {last.val_loss:.3f}; "
         f"train loss went from {h.train_loss.iloc[0]:.3f} (epoch 1) to {last.train_loss:.3f} (epoch {int(last.epoch)})."]
    cm = pd.DataFrame(m["confusion_matrix"], index=CLASSES, columns=CLASSES)
    off = [(cm.loc[t, p], t, p) for t in CLASSES for p in CLASSES if t != p and cm.loc[t, p] > 0]
    off.sort(reverse=True)
    conf = "; ".join(f"{NAME[t]} → {NAME[p]}: {n} ({pct(n / cm.loc[t].sum())} of true {NAME[t]})" for n, t, p in off[:3])
    f.append(f"Largest confusions (true → predicted): {conf}.")
    return f


def compare_facts(a_id, b_id):
    a, b = load_metrics(a_id), load_metrics(b_id)
    if not (a and b):
        return []
    rec = ", ".join(f"{NAME[c]} {b['per_class'][c]['recall'] - a['per_class'][c]['recall']:+.3f}" for c in CLASSES)
    return [f"{b_id.upper()} vs {a_id.upper() if a_id != 'baseline' else 'Baseline'}: macro F1 "
            f"{b['macro_f1'] - a['macro_f1']:+.3f} ({a['macro_f1']:.3f} → {b['macro_f1']:.3f}), accuracy "
            f"{b['accuracy'] - a['accuracy']:+.3f}; per-class recall change: {rec}; parameters "
            f"{a['n_params']:,} → {b['n_params']:,}; training time {fmt_time(a['train_time_s'])} → {fmt_time(b['train_time_s'])}."]


def results_section():
    runs = [(p[0], p[0].lower()) for p in PLAN]
    rows = []
    for label, rid in runs:
        m = load_metrics(rid)
        if not m:
            continue
        rows.append({"Run": label, "Model": m["model"], "Input": m["variant"], "Loss": m["loss"],
                     "Accuracy": f"{m['accuracy']:.3f}", "Macro F1": f"{m['macro_f1']:.3f}",
                     **{f"Recall {NAME[c]}": f"{m['per_class'][c]['recall']:.3f}" for c in CLASSES},
                     "Train time": fmt_time(m["train_time_s"]), "Epochs (best)": f"{m['epochs_run']} ({m['best_epoch']})",
                     "#Params": f"{m['n_params']:,}", "Inference ms/img": f"{m['inference_ms_per_image_median']:.1f}"})
    if not rows:
        return "No run has finished yet.\n", []
    out = ["All numbers are on the **validation set** (n = "
           f"{load_metrics(runs[0][1])['n_val'] if load_metrics(runs[0][1]) else ''}"
           "), using the checkpoint with the best validation macro F1. The test set has not been used.\n",
           md_table(pd.DataFrame(rows)), "",
           "*Inference ms/img: median single-image latency on the RTX 2060 (batch 1, mixed precision, "
           "GPU preprocessing + forward pass, image already in memory).*", ""]
    pc = []
    for label, rid in runs:
        m = load_metrics(rid)
        if m:
            for c in CLASSES:
                pc.append({"Run": label, "Class": NAME[c], "Precision": f"{m['per_class'][c]['precision']:.3f}",
                           "Recall": f"{m['per_class'][c]['recall']:.3f}", "F1": f"{m['per_class'][c]['f1']:.3f}",
                           "Support": m["per_class"][c]["support"]})
    out += ["**Per-class precision / recall / F1 (validation)**\n", md_table(pd.DataFrame(pc)), ""]
    figs = []
    for label, rid in runs:
        if load_metrics(rid):
            for kind in ("curves", "confusion_matrix"):
                dst = FIG / f"{rid}_{kind}.png"
                shutil.copy(R / rid / f"{kind}.png", dst)
            out += [f"**{label}: learning curves and confusion matrix**\n",
                    f"![{label} learning curves](figures/{rid}_curves.png)\n",
                    f"![{label} confusion matrix](figures/{rid}_confusion_matrix.png){{ width=60% }}\n"]
            figs.append(rid)
    facts = []
    for label, rid in runs:
        m = load_metrics(rid)
        if m:
            facts += ["", f"**{label}**", ""] + [f"- {x}" for x in run_facts(rid, m)]
    comps = compare_facts("baseline", "e1") + compare_facts("e1", "e3") + compare_facts("e1", "e2") \
        + compare_facts("e1", "e4") + compare_facts("e1", "e5") + compare_facts("e1", "e6")
    if comps:
        facts += ["", "**Comparisons (each changes one variable)**", ""] + [f"- {x}" for x in comps]
    out += ["### Key facts (computed from the result files)\n", "\n".join(facts), ""]
    return "\n".join(out), figs


def data_section():
    audit = json.load(open(R / "data_audit/audit_summary.json"))
    dd = pd.read_csv(R / "data_audit/dedup_summary.csv").set_index("cls").reindex(CLASSES)
    sizes = pd.read_csv(R / "data_audit/image_size_mode.csv")
    src = pd.read_csv(R / "data_audit/class_by_source.csv", index_col=0)
    split = pd.read_csv(R / "split_counts.csv", index_col=0)
    sanity = json.load(open(R / "data_audit/batch_sanity.json"))
    tot = int(dd.original.sum())
    dist = pd.DataFrame({"Class": [NAME[c] for c in CLASSES],
                         "Images (original)": [f"{int(dd.original[c]):,}" for c in CLASSES],
                         "Share": [pct(dd.original[c] / tot) for c in CLASSES],
                         "Duplicates removed": [int(dd.removed[c]) for c in CLASSES],
                         "Images after dedup": [f"{int(dd.kept[c]):,}" for c in CLASSES]})
    dist = dist.astype(object)
    dist.loc[len(dist)] = ["**Total**", f"**{tot:,}**", "100%", f"**{int(dd.removed.sum())}**", f"**{int(dd.kept.sum()):,}**"]
    sz = "; ".join(f"{NAME[r.cls]}: {r['count']:,} × {r['size']} {r['mode']} (mask {r.mask_size})" for _, r in sizes.iterrows())
    src2 = src.drop(index="All").copy()
    src2.index = [re.sub(r"^https?://(www\.)?", "", i).split("#")[0].rstrip("/") for i in src2.index]
    src2 = src2[[c for c in CLASSES] + ["All"]].rename(columns=NAME)
    src2.insert(0, "Source (metadata URL)", src2.index)
    sp = split.copy()
    sp.index = [NAME.get(i, i) for i in sp.index]
    sp.insert(0, "Class", sp.index)
    for c in ("train", "val", "test", "total"):
        sp[c] = sp[c].map(lambda v: f"{int(v):,}")
    mooney_n = int(src.loc[[i for i in src.index if "paultimothymooney" in i][0], "Normal"])
    vp_total = int(src.loc["All", "Viral Pneumonia"])
    return dict(dist=md_table(dist), sizes=sz, src=md_table(src2), split=md_table(sp), audit=audit, sanity=sanity,
                n_tot=tot, n_kept=int(dd.kept.sum()), mooney_n=mooney_n, vp_total=vp_total,
                covid_removed=int(dd.removed["COVID"]))



def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for f in ("sample_grid.png", "augmentation_preview.png", "input_variants_preview.png", "near_duplicate_examples.png"):
        shutil.copy(R / "data_audit" / f, FIG / f)
    d = data_section()
    a = d["audit"]
    res, figs = results_section()
    analysis = open(REP / "analysis.md", encoding="utf-8").read() if (REP / "analysis.md").exists() else \
        "_Interpretation pending._"
    plan = pd.DataFrame([{"ID": i, "Change": c, "Reference": ref, "Why": w, "Status": run_status(i.lower())}
                         for i, c, ref, w in PLAN])
    b = load_metrics("baseline"); e1 = load_metrics("e1")
    cfg_b = json.load(open(R / "baseline/config.json")) if (R / "baseline/config.json").exists() else None
    cfg_e1 = json.load(open(R / "e1/config.json")) if (R / "e1/config.json").exists() else None
    cw = cfg_b["class_weights"] if cfg_b else None
    cw_txt = ", ".join(f"{NAME[c]} {w:.3f}" for c, w in cw.items()) if cw else "(computed at training time)"
    params_b = f"{b['n_params']:,}" if b else "see results"
    params_e1 = f"{e1['n_params']:,}" if e1 else "see results"
    sanity = d["sanity"]

    md = f"""---
title: "Progress Report – Initial Experiments"
subtitle: "Looking at the Lungs: Multiclass Chest X-Ray Classification with Transfer Learning and Grad-CAM Shortcut Auditing"
---

# 1. Group Members

| Name | Student ID |
|---|---|
| Jovin Amadeus Christovel | 2802424295 |
| Audi Joel Rahardja | 2802425921 |
| Criswincent Enrico Geraldy | 2802425474 |

# 2. Problem Summary

**Target users.** (1) Educators and students who want to learn how deep learning reads chest X-rays (CXRs), and where it fails;
(2) a research prototype for radiology triage support, meaning a tool that could one day help sort a reading queue, *not* make a diagnosis.

**Problem.** Given a frontal chest X-ray, classify it into one of four classes: **COVID-19, Lung Opacity (non-COVID lung infection),
Viral Pneumonia, Normal**. Just as important, we check *what the model looks at*. Several published COVID-19 CXR models
reached very high scores by learning dataset artefacts (hospital markers, text, patient positioning, image source) instead of
lung pathology (DeGrave et al., 2021; Roberts et al., 2021; Maguolo & Nanni, 2021). A triage tool that "works" for the wrong
reason is dangerous, so shortcut auditing is a core part of the project and not an add-on.

**How deep learning helps.** Convolutional neural networks learn visual features straight from pixels and, through transfer
learning, can reuse features learned on millions of natural images (ImageNet) even when medical datasets are small. Explanation
methods such as Grad-CAM (Selvaraju et al., 2017) and controlled input experiments (removing or isolating the lungs with
segmentation masks) let us test whether predictions come from the lungs. The result will be an **educational, non-diagnostic**
prototype.

# 3. Dataset and Data Preparation

**Source.** COVID-19 Radiography Database (Chowdhury et al., 2020; Rahman et al., 2021), Kaggle:
<https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database> (downloaded 2026-11-28 with the Kaggle CLI).
It contains **{d['n_tot']:,} PNG chest X-rays**, one lung segmentation mask per image, and per-class metadata files
listing each image's source repository. **Labels:** 4 classes, one label per image. The file counts per class match the counts
published for the dataset exactly.

**Class distribution and de-duplication**

{d['dist']}

The data are **imbalanced**: Viral Pneumonia is a small minority. We handle this with a class-weighted loss
(Section 4) and report **macro F1** and **per-class recall**, not just accuracy.

**Data quality and audit findings** (script `src/data_audit.py`, outputs in `results/data_audit/`)

- **Unreadable files:** {a['n_unreadable']}.
- **Image size / mode:** {d['sizes']}. Every image is converted to single-channel grayscale before any other step,
  so the small set of RGB files is handled the same way as the rest.
- **Near-duplicates.** Stage 1: perceptual hash (pHash, 64 bit) with Hamming distance ≤ {a['phash_threshold']} gives
  {a['n_candidate_pairs']} candidate pairs. On inspection, pHash alone wrongly matched *different patients*, because chest X-rays
  look very alike at the 8×8 frequency resolution of pHash. Stage 2 therefore confirms a pair only if the mean absolute pixel
  difference (64×64 grayscale, 0–255 scale) is ≤ {a['mad_threshold']:g}. We chose this threshold by looking at pairs on both sides of it
  (`near_duplicate_examples.png`): confirmed pairs were the same image re-encoded or slightly cropped, while rejected pairs were
  different images. Result: {a['n_confirmed_pairs']} confirmed pairs; one image per duplicate group is kept, so
  **{a['n_removed']} files are removed** (mostly COVID-19: {d['covid_removed']}). **No duplicate crosses class labels.**
  De-duplication happens *before* splitting, so the same image cannot end up in both train and validation/test.
- **Sample images** (4 per class, random, seed 42):

![Sample grid](figures/sample_grid.png){{ width=80% }}

![Hardest confirmed duplicates (top) and closest rejected candidates (bottom)](figures/near_duplicate_examples.png){{ width=45% }}

**Class × source (from the metadata files)**

{d['src']}

**Bias and limitations**

- **Source confounding.** Every class comes from a *different mix of source repositories*: all COVID-19 images come from
  COVID-specific collections (BIMCV, Eurorad, SIRM, GitHub collections), Lung Opacity comes only from the RSNA challenge, and
  Viral Pneumonia comes only from the Mooney pediatric pneumonia dataset. A model can therefore score well by recognising the
  *source* (scanner, exposure, text markers, cropping) instead of the disease. This is exactly the shortcut risk described by
  DeGrave et al. (2021) and Maguolo & Nanni (2021). The confound is strongest for COVID-19 (no other class shares its
  sources) and Viral Pneumonia; it is weaker for Lung Opacity vs Normal, because most Normal images also come from RSNA.
- **Age confounding (pediatric).** The Mooney dataset is a pediatric collection, so **all {d['vp_total']:,} Viral Pneumonia images
  are likely children**, while most other classes are adults. Child anatomy (body size, rib shape, proportions) is a strong
  non-disease cue; the sample grid shows this clearly. {d['mooney_n']:,} Normal images also come from Mooney, which helps a little
  (not every child is "Viral Pneumonia") but does not remove the confound.
- **Patient-level leakage.** There are no patient IDs, so repeat X-rays of the same patient (e.g., follow-up exams) can still
  appear in different splits. De-duplication only removes copies of the *same image*.
- **Label quality.** Labels come from the source repositories, not from a single standardised reading.
- **Not for diagnosis.** Results on this dataset say nothing about clinical performance in real hospital data.

**Preprocessing (each step and why)**

| Step | What | Why |
|---|---|---|
| 1 | De-duplicate (pHash + pixel check) before splitting | prevents leakage of identical images between train and validation/test |
| 2 | Stratified 70/15/15 train/val/test split, seed 42, one fixed set of split files for every run | same class ratios in every split; fair comparison between runs |
| 3 | Convert to grayscale, resize 299 → 224 × 224 (bilinear) | X-rays are grayscale; 224 px is the input size the ImageNet backbones were trained on |
| 4 | Replicate grayscale to 3 channels | pretrained ImageNet models expect RGB input |
| 5 | ImageNet mean/std normalisation | matches the input statistics the pretrained weights expect |
| 6 | Training-only augmentation, same for all classes: rotation ±10°, zoom (scale 0.9–1.1) and shift ±10%, brightness/contrast ±10% | realistic variation in positioning and exposure; less overfitting. **No horizontal flip**, because it would move the heart to the right side (not anatomically realistic) |
| 7 | Input variants for E3/E6: lung mask resized to 224 (nearest neighbour), lungs blacked out (E3) or everything except the lungs blacked out (E6) | controlled shortcut tests |

*Implementation note:* step 3 is computed once and cached as uint8 arrays (`src/build_cache.py`), because random reads of
small PNGs from the hard disk made the data loader the bottleneck. For full images the cached pipeline is pixel-identical to
reading the PNGs (checked in code). Augmentation still happens on the fly. Batch sanity check: shape {sanity['batch_shape']},
the 3 channels are identical: {sanity['channels_identical']}.

![Augmentation preview (training only)](figures/augmentation_preview.png){{ width=85% }}

![Input variants used in E3 (lungs removed) and E6 (lungs only)](figures/input_variants_preview.png){{ width=55% }}

**Split (exact counts after de-duplication)**

{d['split']}

# 4. Model Construction

**Input / output.** Input: one chest X-ray as a 3 × 224 × 224 tensor (grayscale replicated, ImageNet-normalised).
Output: 4 logits → softmax probabilities for COVID-19, Lung Opacity, Normal, Viral Pneumonia; the prediction is the argmax.

**Baseline CNN (trained from scratch, {params_b} parameters).** 4 blocks of
[Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2] with 32 → 64 → 128 → 256 filters, then global average pooling,
dropout 0.5, and a linear layer to 4 classes. This is the smallest reasonable reference: it shows what a CNN can learn from
this dataset *without* prior knowledge.

**E1: MobileNetV2 (Sandler et al., 2018), {params_e1} parameters.** A light ImageNet backbone built from inverted-residual blocks
with depthwise-separable convolutions, which suits a fast web/edge MVP. We keep the torchvision `features` backbone and replace
the final linear layer of the classifier (dropout 0.2 → Linear 1280 → 4).

**Pretrained details.** Weights are torchvision **ImageNet-1k** weights (`IMAGENET1K_V1`), learned on ~1.28 M natural
photographs in 1,000 object classes, so *not* medical images. Fine-tuning has two phases:

- *Phase 1 (epochs 1–2): backbone frozen.* Only the new classification head is trained (lr 1e-3). The frozen backbone's
  BatchNorm layers stay in inference mode, so the pretrained statistics are kept. Why: a randomly initialised head sends large,
  noisy gradients that would damage the pretrained features if everything were trained at once.
- *Phase 2 (epoch 3 onward): all layers unfrozen*, lr 1e-4 with cosine decay to 0 over the remaining epochs. Why: a 10× smaller
  learning rate adapts the generic ImageNet features to X-ray textures without forgetting them.

**Training setup (identical for all runs unless the experiment changes it)**

| Setting | Value | Why |
|---|---|---|
| Loss | class-weighted cross-entropy; weight = 1 / class frequency on train, normalised to mean 1 ({cw_txt}) | stops the model from ignoring minority classes (Viral Pneumonia, COVID-19) |
| Optimizer | AdamW, weight decay 1e-4 | adaptive steps + decoupled weight decay; a robust default for fine-tuning |
| Learning rate | Baseline 1e-3 (cosine decay over the run); pretrained: 1e-3 head-only, then 1e-4 (cosine) | from-scratch models need larger steps; pretrained weights need small ones |
| Batch size | 32 | fits comfortably in 6 GB VRAM; a common default |
| Mixed precision | yes (fp16 autocast + gradient scaling) | ~2× faster on the RTX 2060 tensor cores |
| Epochs | **max 10 for these initial runs**, early stopping on val macro F1 (patience 3); the best checkpoint by val macro F1 is kept | time budget for this report; **the final runs will use up to 30 epochs** |
| Model selection metric | validation macro F1 | treats all 4 classes equally, so it is not dominated by the large Normal class |
| Seed | 42 (Python, NumPy, PyTorch, data order) | reproducibility (cuDNN autotuning may cause tiny run-to-run differences) |
| Hardware | NVIDIA RTX 2060 6 GB, Ryzen 5 3600, 16 GB RAM, PyTorch {cfg_e1['torch'] if cfg_e1 else ''} | |

Each run's exact configuration is saved as `results/<run>/config.json`.

# 5. Experiment Plan

Each experiment changes **exactly one variable** compared with its reference run.

{md_table(plan)}

# 6. Initial Results

{res}

### Interpretation

{analysis}

# 7. Next Steps

1. **Remaining scenarios:** run the experiments still marked "planned" in Section 5 with the same split and settings, and
   compare each one against its reference.
2. **Final training:** re-run the chosen configurations with up to **30 epochs** (early stopping kept).
3. **Test-set evaluation (once, at the end):** the untouched test split will be used only for the final selected models.
   We will report accuracy, macro F1, per-class metrics and confusion matrices.
4. **Grad-CAM shortcut audit:** Grad-CAM heatmaps (Selvaraju et al., 2017) for correct and wrong predictions per class, plus
   an **in-lung ratio** (share of Grad-CAM energy inside the lung mask) for every model. Together with E3/E6 this measures how
   much each model relies on the lungs.
5. **Deployment:** export the selected model to **ONNX**, then build an MVP with either a **FastAPI back end + React/Next.js
   front end** or a **Streamlit/Gradio** app. It shows the prediction, the class probabilities and the Grad-CAM overlay, with a
   clearly visible **"educational, not diagnostic"** notice.
6. **User testing** with **12–15 computer-science students**. Targets: latency **< 3 s** per image end-to-end;
   **SUS ≥ 68** (Brooke, 1996); **comprehension ≥ 80%** on questions about what the output and heatmap mean; and **trust
   calibration** (do users trust the model less when it is wrong or looks outside the lungs?).

# References

Brooke, J. (1996). SUS: A "quick and dirty" usability scale. In P. W. Jordan, B. Thomas, B. A. Weerdmeester, & I. L. McClelland (Eds.), *Usability evaluation in industry* (pp. 189–194). Taylor & Francis.

Chowdhury, M. E. H., Rahman, T., Khandakar, A., Mazhar, R., Kadir, M. A., Mahbub, Z. B., Islam, K. R., Khan, M. S., Iqbal, A., Al Emadi, N., Reaz, M. B. I., & Islam, M. T. (2020). Can AI help in screening viral and COVID-19 pneumonia? *IEEE Access, 8*, 132665–132676. https://doi.org/10.1109/ACCESS.2020.3010287

DeGrave, A. J., Janizek, J. D., & Lee, S.-I. (2021). AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence, 3*(7), 610–619. https://doi.org/10.1038/s42256-021-00338-7

Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 4700–4708). https://doi.org/10.1109/CVPR.2017.243

Maguolo, G., & Nanni, L. (2021). A critic evaluation of methods for COVID-19 automatic detection from X-ray images. *Information Fusion, 76*, 1–7. https://doi.org/10.1016/j.inffus.2021.04.008

Rahman, T., Khandakar, A., Qiblawey, Y., Tahir, A., Kiranyaz, S., Abul Kashem, S. B., Islam, M. T., Al Maadeed, S., Zughaier, S. M., Khan, M. S., & Chowdhury, M. E. H. (2021). Exploring the effect of image enhancement techniques on COVID-19 detection using chest X-ray images. *Computers in Biology and Medicine, 132*, 104319. https://doi.org/10.1016/j.compbiomed.2021.104319

Roberts, M., Driggs, D., Thorpe, M., Gilbey, J., Yeung, M., Ursprung, S., Aviles-Rivero, A. I., Etmann, C., McCague, C., Beer, L., Weir-McCall, J. R., Teng, Z., Gkrania-Klotsas, E., AIX-COVNET, Rudd, J. H. F., Sala, E., & Schönlieb, C.-B. (2021). Common pitfalls and recommendations for using machine learning to detect and prognosticate for COVID-19 using chest radiographs and CT scans. *Nature Machine Intelligence, 3*(3), 199–217. https://doi.org/10.1038/s42256-021-00307-0

Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 4510–4520). https://doi.org/10.1109/CVPR.2018.00474

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (Vol. 97, pp. 6105–6114). PMLR.
"""
    (REP / "progress_report.md").write_text(md, encoding="utf-8")
    print("wrote docs/progress_report.md")
    try:
        import pypandoc
        pypandoc.convert_file(str(REP / "progress_report.md"), "docx", outputfile=str(REP / "progress_report.docx"),
                              extra_args=[f"--resource-path={REP}"])
        print("wrote docs/progress_report.docx")
    except Exception as e:  # noqa: BLE001
        print("docx export failed:", e)


if __name__ == "__main__":
    main()
