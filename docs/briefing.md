---
title: "Project Briefing – Pipeline, Process and Results of All Experiments"
subtitle: "Looking at the Lungs: Multiclass Chest X-Ray Classification with Transfer Learning and Grad-CAM Shortcut Auditing"
---

*Group: Jovin Amadeus Christovel (2802424295), Audi Joel Rahardja (2802425921), Criswincent Enrico Geraldy (2802425474).
Educational prototype — not a diagnostic tool. All numbers below are read from files produced by the project code; all
results are on the **validation set** (n = 3,135). The test set has not been used.*

# 1. Status at a glance

- **Runs finished and evaluated:** 7 of 7 (Baseline, E1, E2, E3, E4, E5, E6).
- **All planned scenarios are done** (Baseline + E1–E6).
- **Best full-image model on validation:** E5 (efficientnet_b0), macro F1 0.964.
- **Main finding:** with the lungs removed (E3) the model still reaches macro F1 0.938 — evidence of
  shortcut learning (source / patient-age cues), which the Grad-CAM audit will investigate next.
- **Still to do:** final runs with up to 30 epochs, repeated seeds, one-time test-set evaluation, Grad-CAM in-lung ratio,
  web MVP, user test.

# 2. Pipeline

```
Kaggle zip ──► data_audit.py ──► make_splits.py ──► build_cache.py ──► train.py ──► evaluate.py ──► make_report.py
 (PNG images    readability,      stratified         resize to 224,      config-driven    val metrics,     report .md/.docx
  + lung masks) size/mode, pHash   70/15/15, seed 42  uint8 cache in      training, best   confusion matrix, + this briefing
                + pixel dedup,    one split for      shared memory      ckpt by val      curves, latency
                source table      every run                             macro F1
```

| Stage | Script | What it does | Output |
|---|---|---|---|
| 1. Audit | `src/data_audit.py` | checks every file opens, image size/mode, finds near-duplicates (pHash Hamming ≤ 2, confirmed by mean pixel difference ≤ 10), class × source table | `results/data_audit/` |
| 2. Split | `src/make_splits.py` | removes 266 duplicates (20,899 images left), stratified 70/15/15 split, seed 42, asserts no overlap | `splits/{train,val,test}.csv` |
| 3. Cache | `src/build_cache.py` | resizes images (bilinear) and masks (nearest) to 224 once, stores uint8 arrays | `data/cache/` |
| 4. Data | `src/dataset.py` | loads the cache into shared memory; train-only augmentation (rotation ±10°, zoom/shift ±10%, brightness/contrast ±10%, **no flip**); input variants full / lungs removed / lungs only; grayscale → 3 channels + ImageNet normalisation on the GPU | – |
| 5. Models | `src/models.py` | Baseline CNN (4×Conv-BN-ReLU-MaxPool, 32-64-128-256, GAP, dropout 0.5); MobileNetV2, DenseNet121, EfficientNet-B0 with ImageNet-1k weights and a new 4-class head | – |
| 6. Train | `src/train.py` | class-weighted CE, AdamW (wd 1e-4), batch 32, AMP; pretrained: 2 epochs frozen backbone (lr 1e-3), then all layers (lr 1e-4, cosine); max 10 epochs, early stopping on val macro F1 (patience 3) | `results/<run>/{history.csv, config.json}`, `checkpoints/<run>/best.pt` |
| 7. Evaluate | `src/evaluate.py` | re-scores the best checkpoint on validation (asserts it matches training), per-class metrics, confusion matrix, curves, batch-1 GPU latency | `results/<run>/metrics.json`, `results/summary.csv` |
| 8. Report | `src/make_report.py`, `src/make_briefing.py` | builds every table from the result files | `docs/` |

**Data after cleaning:** train 14,629 / val 3,135 / test 3,135 images.
Class weights used by the weighted loss (from train frequencies): COVID-19 0.910, Lung Opacity 0.508, Normal 0.300, Viral Pneumonia 2.282.

# 3. Process — what we did and what we had to fix

1. **Set-up and hardware check.** Python 3.12 venv, PyTorch 2.11.0+cu128, GPU NVIDIA GeForce RTX 2060 (6 GB).
2. **Download** with the Kaggle CLI (token stays in `~/.kaggle`); file counts match the published counts.
3. **Audit + de-duplication.** pHash alone matched *different* patients (chest X-rays look alike at low resolution), so a
   second pixel-difference check was added and its threshold was chosen by looking at pairs on both sides of it.
   350 pairs confirmed, 266 files removed, no duplicate crossed class labels,
   de-duplication done *before* splitting.
4. **Source audit.** The metadata shows every class comes from different repositories: Viral Pneumonia only from a
   pediatric dataset, Lung Opacity only from RSNA, COVID-19 only from COVID collections. This shaped E3 and E6.
5. **Speed fixes** (each measured): `channels_last` slowed BatchNorm on the RTX 2060, so it was removed; the dataset sits
   on a hard disk, so images are pre-resized once into a uint8 cache in shared memory; normalisation was moved to the GPU.
   A Windows WMI hang that froze Python start-up was bypassed with a venv-local `sitecustomize.py`.
6. **Training** in the planned order: Baseline → E1 → E3 → E2 → E5 → E4 → E6, each with the same splits, seed and settings,
   changing exactly one variable vs its reference.
7. **Evaluation and reporting** fully scripted, so every table and number can be regenerated from the result files.

# 4. Results of all experiments

| Run | Change | vs | Accuracy | Macro F1 | Δ F1 vs ref | Params | Train time | Best epoch | ms/img |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | custom CNN from scratch | – | 0.843 | **0.855** | – | 0.39 M | 4 min 1 s | 10/10 | 1.3 |
| E1 | MobileNetV2, ImageNet-pretrained | Baseline | 0.951 | **0.959** | +0.104 | 2.23 M | 5 min 6 s | 8/10 | 8.1 |
| E2 | plain CE (no class weights) | E1 | 0.950 | **0.958** | -0.001 | 2.23 M | 5 min 3 s | 10/10 | 8.1 |
| E3 | lungs removed from the input | E1 | 0.925 | **0.938** | -0.021 | 2.23 M | 5 min 7 s | 8/10 | 8.2 |
| E4 | DenseNet121 | E1 | 0.955 | **0.963** | +0.004 | 6.96 M | 10 min 32 s | 10/10 | 23.7 |
| E5 | EfficientNet-B0 | E1 | 0.956 | **0.964** | +0.005 | 4.01 M | 7 min 22 s | 10/10 | 13.4 |
| E6 | lungs only (everything else blacked out) | E1 | 0.902 | **0.900** | -0.059 | 2.23 M | 5 min 3 s | 9/10 | 8.0 |

*Δ F1 vs ref = macro F1 difference to the reference run (Baseline for E1, E1 for all others). ms/img = median single-image
latency on the RTX 2060 (batch 1, mixed precision).*

**Recall per class (validation)**

| Run | COVID-19 | Lung Opacity | Normal | Viral Pneumonia |
|---|---|---|---|---|
| Baseline | 0.738 | 0.890 | 0.836 | 0.955 |
| E1 | 0.970 | 0.919 | 0.961 | 0.970 |
| E2 | 0.962 | 0.906 | 0.970 | 0.965 |
| E3 | 0.933 | 0.871 | 0.948 | 0.970 |
| E4 | 0.968 | 0.931 | 0.963 | 0.970 |
| E5 | 0.982 | 0.936 | 0.957 | 0.970 |
| E6 | 0.919 | 0.865 | 0.908 | 0.975 |

![Macro F1 and per-class recall for every run](figures/briefing_comparison.png)

**Most common errors**

| Run | Two largest errors (true → predicted, count) |
|---|---|
| Baseline | Normal → Lung Opacity (217); Lung Opacity → Normal (84) |
| E1 | Lung Opacity → Normal (71); Normal → Lung Opacity (55) |
| E2 | Lung Opacity → Normal (84); Normal → Lung Opacity (43) |
| E3 | Lung Opacity → Normal (116); Normal → Lung Opacity (71) |
| E4 | Lung Opacity → Normal (62); Normal → Lung Opacity (55) |
| E5 | Normal → Lung Opacity (59); Lung Opacity → Normal (58) |
| E6 | Normal → Lung Opacity (79); Lung Opacity → Normal (63) |

# 5. Analysis

**Baseline → E1: transfer learning is the biggest gain (+0.104 macro F1).** Every class improves; the largest
jump is COVID-19 recall (0.738 → 0.970). The Baseline's best epoch is its last
one, so it is under-trained rather than over-fitted, and would likely improve with the planned 30 epochs.

**E2: class weights barely matter (-0.001 macro F1).** Without weights, recall shifts slightly towards the majority
class (Normal +0.009, Lung Opacity -0.013). With one seed per run this is
within normal run-to-run variation. We keep the weighted loss as the default.

**E4 / E5: the backbone matters much less than pretraining.** DenseNet121 (+0.004) and EfficientNet-B0
(+0.005) are only slightly above MobileNetV2, mostly through Lung Opacity recall, while costing
3.1× / 1.8× the parameters and
2.9× / 1.6× the latency.
DenseNet121 shows the clearest over-fitting signal in its curves (training loss towards zero, validation loss flat);
EfficientNet-B0 was still improving at the last epoch. **MobileNetV2 is the speed/accuracy choice for the MVP;
EfficientNet-B0 is the accuracy choice.**

**E3: lungs removed — strong evidence of shortcut learning (-0.021 macro F1, still 0.938).** The model keeps most of its performance without seeing the lungs. Per-class recall change:
COVID-19 -0.038, Lung Opacity -0.048, Normal -0.013, Viral Pneumonia +0.000. Viral Pneumonia (all pediatric, one source) is not affected
at all, which points to age/source cues. Lung Opacity, the class that shares its source (RSNA) with Normal, loses the most —
where the source cannot give the answer away, the lungs matter.

**E6: lungs only (vs E1): -0.059 macro F1 (0.959 → 0.900).** Here the model sees *only* the
lung fields; everything outside the mask is black. Per-class recall change vs E1:
COVID-19 -0.052, Lung Opacity -0.054, Normal -0.053, Viral Pneumonia +0.005. Compared with E3 (lungs removed, macro F1
0.938), lungs-only is lower by 0.039.
So the region outside the lungs carries at least as much usable signal as the lungs themselves — a strong shortcut warning.
Viral Pneumonia recall is 0.975 with lungs only and 0.970 with lungs removed: the class is found either way, which fits a cue carried by the lung *shape/size* (small pediatric lungs) rather than by pneumonia texture.
Note that the lung *silhouette* (shape and size of the mask) is visible in both E3 and E6, so neither number is a pure
measure of lung texture.

**Errors.** The dominant confusion in almost every run is Lung Opacity ↔ Normal (same RSNA source, subtle opacities).
Viral Pneumonia errors go almost only to Normal, the only other class that also contains pediatric images.

# 6. Conclusions

1. Transfer learning clearly beats training from scratch on every class.
2. The three pretrained backbones are close; MobileNetV2 is the most efficient, EfficientNet-B0 the most accurate here.
3. Class weighting has little effect on this dataset (one seed).
4. **High validation scores are not proof that the model reads the lungs.** E3 (and E6) show that much of the signal sits
   outside the lung fields, consistent with source and age confounding (DeGrave et al., 2021; Maguolo & Nanni, 2021).
5. Limitations: one seed per run, max 10 epochs, validation set only, no patient IDs (follow-up images of the
   same patient may sit in different splits).

# 7. Next steps

1. Final runs of the selected configurations with up to **30 epochs** and **repeated seeds** (mean ± std).
2. **One-time test-set evaluation** of the final models.
3. **Grad-CAM audit** with an in-lung ratio (share of heat inside the lung mask) per model and class.
4. ONNX export and **web MVP** (prediction, probabilities, Grad-CAM overlay, "not diagnostic" notice).
5. **User test** with 12–15 CS students (latency < 3 s, SUS ≥ 68, comprehension ≥ 80%, trust calibration).

# 8. How to reproduce

```
.venv\Scripts\activate
python -m src.data_audit
python -m src.make_splits
python -m src.build_cache
python -m src.train --config configs/<run>.yaml     # baseline, e1 ... e6
python -m src.evaluate --run <run>
python -m src.make_report                            # full progress report (.md + .docx)
python -m src.make_briefing                          # this briefing (.md + .docx)
```

# References

DeGrave, A. J., Janizek, J. D., & Lee, S.-I. (2021). AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence, 3*(7), 610–619. https://doi.org/10.1038/s42256-021-00338-7

Maguolo, G., & Nanni, L. (2021). A critic evaluation of methods for COVID-19 automatic detection from X-ray images. *Information Fusion, 76*, 1–7. https://doi.org/10.1016/j.inffus.2021.04.008

*(Full reference list in `docs/progress_report.md`.)*
