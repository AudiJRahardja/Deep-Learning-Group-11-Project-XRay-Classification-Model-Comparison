---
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
It contains **21,165 PNG chest X-rays**, one lung segmentation mask per image, and per-class metadata files
listing each image's source repository. **Labels:** 4 classes, one label per image. The file counts per class match the counts
published for the dataset exactly.

**Class distribution and de-duplication**

| Class | Images (original) | Share | Duplicates removed | Images after dedup |
|---|---|---|---|---|
| COVID-19 | 3,616 | 17.1% | 258 | 3,358 |
| Lung Opacity | 6,012 | 28.4% | 0 | 6,012 |
| Normal | 10,192 | 48.2% | 1 | 10,191 |
| Viral Pneumonia | 1,345 | 6.4% | 7 | 1,338 |
| **Total** | **21,165** | 100% | **266** | **20,899** |

The data are **imbalanced**: Viral Pneumonia is a small minority. We handle this with a class-weighted loss
(Section 4) and report **macro F1** and **per-class recall**, not just accuracy.

**Data quality and audit findings** (script `src/data_audit.py`, outputs in `results/data_audit/`)

- **Unreadable files:** 0.
- **Image size / mode:** COVID-19: 3,616 × 299x299 L (mask 256x256); Lung Opacity: 6,012 × 299x299 L (mask 256x256); Normal: 10,192 × 299x299 L (mask 256x256); Viral Pneumonia: 1,205 × 299x299 L (mask 256x256); Viral Pneumonia: 140 × 299x299 RGB (mask 256x256). Every image is converted to single-channel grayscale before any other step,
  so the small set of RGB files is handled the same way as the rest.
- **Near-duplicates.** Stage 1: perceptual hash (pHash, 64 bit) with Hamming distance ≤ 2 gives
  426 candidate pairs. On inspection, pHash alone wrongly matched *different patients*, because chest X-rays
  look very alike at the 8×8 frequency resolution of pHash. Stage 2 therefore confirms a pair only if the mean absolute pixel
  difference (64×64 grayscale, 0–255 scale) is ≤ 10. We chose this threshold by looking at pairs on both sides of it
  (`near_duplicate_examples.png`): confirmed pairs were the same image re-encoded or slightly cropped, while rejected pairs were
  different images. Result: 350 confirmed pairs; one image per duplicate group is kept, so
  **266 files are removed** (mostly COVID-19: 258). **No duplicate crosses class labels.**
  De-duplication happens *before* splitting, so the same image cannot end up in both train and validation/test.
- **Sample images** (4 per class, random, seed 42):

![Sample grid](figures/sample_grid.png){ width=80% }

![Hardest confirmed duplicates (top) and closest rejected candidates (bottom)](figures/near_duplicate_examples.png){ width=45% }

**Class × source (from the metadata files)**

| Source (metadata URL) | COVID-19 | Lung Opacity | Normal | Viral Pneumonia | All |
|---|---|---|---|---|---|
| bimcv.cipf.es/bimcv-projects/bimcv-covid19 | 2474 | 0 | 0 | 0 | 2474 |
| eurorad.org | 258 | 0 | 0 | 0 | 258 |
| github.com/armiro/COVID-CXNet | 400 | 0 | 0 | 0 | 400 |
| github.com/ieee8023/covid-chestxray-dataset | 182 | 0 | 0 | 0 | 182 |
| github.com/ml-workgroup/covid-19-image-repository/tree/master/png | 183 | 0 | 0 | 0 | 183 |
| sirm.org/category/senza-categoria/covid-19 | 119 | 0 | 0 | 0 | 119 |
| kaggle.com/c/rsna-pneumonia-detection-challenge/data | 0 | 6012 | 8851 | 0 | 14863 |
| kaggle.com/paultimothymooney/chest-xray-pneumonia | 0 | 0 | 1341 | 1345 | 2686 |

**Bias and limitations**

- **Source confounding.** Every class comes from a *different mix of source repositories*: all COVID-19 images come from
  COVID-specific collections (BIMCV, Eurorad, SIRM, GitHub collections), Lung Opacity comes only from the RSNA challenge, and
  Viral Pneumonia comes only from the Mooney pediatric pneumonia dataset. A model can therefore score well by recognising the
  *source* (scanner, exposure, text markers, cropping) instead of the disease. This is exactly the shortcut risk described by
  DeGrave et al. (2021) and Maguolo & Nanni (2021). The confound is strongest for COVID-19 (no other class shares its
  sources) and Viral Pneumonia; it is weaker for Lung Opacity vs Normal, because most Normal images also come from RSNA.
- **Age confounding (pediatric).** The Mooney dataset is a pediatric collection, so **all 1,345 Viral Pneumonia images
  are likely children**, while most other classes are adults. Child anatomy (body size, rib shape, proportions) is a strong
  non-disease cue; the sample grid shows this clearly. 1,341 Normal images also come from Mooney, which helps a little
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
reading the PNGs (checked in code). Augmentation still happens on the fly. Batch sanity check: shape [32, 3, 224, 224],
the 3 channels are identical: True.

![Augmentation preview (training only)](figures/augmentation_preview.png){ width=85% }

![Input variants used in E3 (lungs removed) and E6 (lungs only)](figures/input_variants_preview.png){ width=55% }

**Split (exact counts after de-duplication)**

| Class | train | val | test | total |
|---|---|---|---|---|
| COVID-19 | 2,350 | 504 | 504 | 3,358 |
| Lung Opacity | 4,208 | 902 | 902 | 6,012 |
| Normal | 7,134 | 1,528 | 1,529 | 10,191 |
| Viral Pneumonia | 937 | 201 | 200 | 1,338 |
| Total | 14,629 | 3,135 | 3,135 | 20,899 |

# 4. Model Construction

**Input / output.** Input: one chest X-ray as a 3 × 224 × 224 tensor (grayscale replicated, ImageNet-normalised).
Output: 4 logits → softmax probabilities for COVID-19, Lung Opacity, Normal, Viral Pneumonia; the prediction is the argmax.

**Baseline CNN (trained from scratch, 389,924 parameters).** 4 blocks of
[Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2] with 32 → 64 → 128 → 256 filters, then global average pooling,
dropout 0.5, and a linear layer to 4 classes. This is the smallest reasonable reference: it shows what a CNN can learn from
this dataset *without* prior knowledge.

**E1: MobileNetV2 (Sandler et al., 2018), 2,228,996 parameters.** A light ImageNet backbone built from inverted-residual blocks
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
| Loss | class-weighted cross-entropy; weight = 1 / class frequency on train, normalised to mean 1 (COVID-19 0.910, Lung Opacity 0.508, Normal 0.300, Viral Pneumonia 2.282) | stops the model from ignoring minority classes (Viral Pneumonia, COVID-19) |
| Optimizer | AdamW, weight decay 1e-4 | adaptive steps + decoupled weight decay; a robust default for fine-tuning |
| Learning rate | Baseline 1e-3 (cosine decay over the run); pretrained: 1e-3 head-only, then 1e-4 (cosine) | from-scratch models need larger steps; pretrained weights need small ones |
| Batch size | 32 | fits comfortably in 6 GB VRAM; a common default |
| Mixed precision | yes (fp16 autocast + gradient scaling) | ~2× faster on the RTX 2060 tensor cores |
| Epochs | **max 10 for these initial runs**, early stopping on val macro F1 (patience 3); the best checkpoint by val macro F1 is kept | time budget for this report; **the final runs will use up to 30 epochs** |
| Model selection metric | validation macro F1 | treats all 4 classes equally, so it is not dominated by the large Normal class |
| Seed | 42 (Python, NumPy, PyTorch, data order) | reproducibility (cuDNN autotuning may cause tiny run-to-run differences) |
| Hardware | NVIDIA RTX 2060 6 GB, Ryzen 5 3600, 16 GB RAM, PyTorch 2.11.0+cu128 | |

Each run's exact configuration is saved as `results/<run>/config.json`.

# 5. Experiment Plan

Each experiment changes **exactly one variable** compared with its reference run.

| ID | Change | Reference | Why | Status |
|---|---|---|---|---|
| Baseline | custom 4-block CNN, trained from scratch | – | minimum reference | done |
| E1 | architecture: MobileNetV2, ImageNet-pretrained | Baseline | does transfer learning help? | done |
| E2 | loss: plain CE (no class weights) | E1 | effect of imbalance handling on minority classes | done |
| E3 | input: lungs removed (mask area blacked out) | E1 | shortcut test: a high score here means the model uses cues outside the lungs | done |
| E4 | architecture: DenseNet121 | E1 | heavier backbone with a CXR track record | done |
| E5 | architecture: EfficientNet-B0 | E1 | accuracy per parameter | done |
| E6 | input: lungs only | E1 | does restricting the input to the lungs keep performance? | done |

# 6. Initial Results

All numbers are on the **validation set** (n = 3135), using the checkpoint with the best validation macro F1. The test set has not been used.

| Run | Model | Input | Loss | Accuracy | Macro F1 | Recall COVID-19 | Recall Lung Opacity | Recall Normal | Recall Viral Pneumonia | Train time | Epochs (best) | #Params | Inference ms/img |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | baseline_cnn | full | weighted_ce | 0.843 | 0.855 | 0.738 | 0.890 | 0.836 | 0.955 | 4 min 1 s | 10 (10) | 389,924 | 1.3 |
| E1 | mobilenet_v2 | full | weighted_ce | 0.951 | 0.959 | 0.970 | 0.919 | 0.961 | 0.970 | 5 min 6 s | 10 (8) | 2,228,996 | 8.1 |
| E2 | mobilenet_v2 | full | plain_ce | 0.950 | 0.958 | 0.962 | 0.906 | 0.970 | 0.965 | 5 min 3 s | 10 (10) | 2,228,996 | 8.1 |
| E3 | mobilenet_v2 | lungs_removed | weighted_ce | 0.925 | 0.938 | 0.933 | 0.871 | 0.948 | 0.970 | 5 min 7 s | 10 (8) | 2,228,996 | 8.2 |
| E4 | densenet121 | full | weighted_ce | 0.955 | 0.963 | 0.968 | 0.931 | 0.963 | 0.970 | 10 min 32 s | 10 (10) | 6,957,956 | 23.7 |
| E5 | efficientnet_b0 | full | weighted_ce | 0.956 | 0.964 | 0.982 | 0.936 | 0.957 | 0.970 | 7 min 22 s | 10 (10) | 4,012,672 | 13.4 |
| E6 | mobilenet_v2 | lungs_only | weighted_ce | 0.902 | 0.900 | 0.919 | 0.865 | 0.908 | 0.975 | 5 min 3 s | 10 (9) | 2,228,996 | 8.0 |

*Inference ms/img: median single-image latency on the RTX 2060 (batch 1, mixed precision, GPU preprocessing + forward pass, image already in memory).*

**Per-class precision / recall / F1 (validation)**

| Run | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| Baseline | COVID-19 | 0.905 | 0.738 | 0.813 | 504 |
| Baseline | Lung Opacity | 0.726 | 0.890 | 0.800 | 902 |
| Baseline | Normal | 0.906 | 0.836 | 0.870 | 1528 |
| Baseline | Viral Pneumonia | 0.919 | 0.955 | 0.937 | 201 |
| E1 | COVID-19 | 0.994 | 0.970 | 0.982 | 504 |
| E1 | Lung Opacity | 0.934 | 0.919 | 0.926 | 902 |
| E1 | Normal | 0.944 | 0.961 | 0.953 | 1528 |
| E1 | Viral Pneumonia | 0.980 | 0.970 | 0.975 | 201 |
| E2 | COVID-19 | 0.992 | 0.962 | 0.977 | 504 |
| E2 | Lung Opacity | 0.943 | 0.906 | 0.924 | 902 |
| E2 | Normal | 0.935 | 0.970 | 0.952 | 1528 |
| E2 | Viral Pneumonia | 0.995 | 0.965 | 0.980 | 201 |
| E3 | COVID-19 | 0.985 | 0.933 | 0.958 | 504 |
| E3 | Lung Opacity | 0.904 | 0.871 | 0.888 | 902 |
| E3 | Normal | 0.911 | 0.948 | 0.929 | 1528 |
| E3 | Viral Pneumonia | 0.985 | 0.970 | 0.977 | 201 |
| E4 | COVID-19 | 1.000 | 0.968 | 0.984 | 504 |
| E4 | Lung Opacity | 0.930 | 0.931 | 0.931 | 902 |
| E4 | Normal | 0.952 | 0.963 | 0.957 | 1528 |
| E4 | Viral Pneumonia | 0.990 | 0.970 | 0.980 | 201 |
| E5 | COVID-19 | 0.992 | 0.982 | 0.987 | 504 |
| E5 | Lung Opacity | 0.932 | 0.936 | 0.934 | 902 |
| E5 | Normal | 0.955 | 0.957 | 0.956 | 1528 |
| E5 | Viral Pneumonia | 0.985 | 0.970 | 0.977 | 201 |
| E6 | COVID-19 | 0.822 | 0.919 | 0.868 | 504 |
| E6 | Lung Opacity | 0.889 | 0.865 | 0.877 | 902 |
| E6 | Normal | 0.942 | 0.908 | 0.925 | 1528 |
| E6 | Viral Pneumonia | 0.887 | 0.975 | 0.929 | 201 |

**Baseline: learning curves and confusion matrix**

![Baseline learning curves](figures/baseline_curves.png)

![Baseline confusion matrix](figures/baseline_confusion_matrix.png){ width=60% }

**E1: learning curves and confusion matrix**

![E1 learning curves](figures/e1_curves.png)

![E1 confusion matrix](figures/e1_confusion_matrix.png){ width=60% }

**E2: learning curves and confusion matrix**

![E2 learning curves](figures/e2_curves.png)

![E2 confusion matrix](figures/e2_confusion_matrix.png){ width=60% }

**E3: learning curves and confusion matrix**

![E3 learning curves](figures/e3_curves.png)

![E3 confusion matrix](figures/e3_confusion_matrix.png){ width=60% }

**E4: learning curves and confusion matrix**

![E4 learning curves](figures/e4_curves.png)

![E4 confusion matrix](figures/e4_confusion_matrix.png){ width=60% }

**E5: learning curves and confusion matrix**

![E5 learning curves](figures/e5_curves.png)

![E5 confusion matrix](figures/e5_confusion_matrix.png){ width=60% }

**E6: learning curves and confusion matrix**

![E6 learning curves](figures/e6_curves.png)

![E6 confusion matrix](figures/e6_confusion_matrix.png){ width=60% }

### Key facts (computed from the result files)


**Baseline**

- Ran 10 of max 10 epochs; best val macro F1 at epoch 10; training time 4 min 1 s.
- At the best epoch: train macro F1 0.818 vs val macro F1 0.855 (gap -0.037); train loss 0.412 vs val loss 0.413. (Train metrics are measured during training, with augmentation and dropout on.)
- Lowest val loss at epoch 10 (0.413); val loss at the last epoch 0.413; train loss went from 1.018 (epoch 1) to 0.412 (epoch 10).
- Largest confusions (true → predicted): Normal → Lung Opacity: 217 (14.2% of true Normal); Lung Opacity → Normal: 84 (9.3% of true Lung Opacity); COVID-19 → Lung Opacity: 84 (16.7% of true COVID-19).

**E1**

- Ran 10 of max 10 epochs; best val macro F1 at epoch 8; training time 5 min 6 s.
- At the best epoch: train macro F1 0.950 vs val macro F1 0.959 (gap -0.009); train loss 0.115 vs val loss 0.143. (Train metrics are measured during training, with augmentation and dropout on.)
- Lowest val loss at epoch 10 (0.141); val loss at the last epoch 0.141; train loss went from 0.644 (epoch 1) to 0.097 (epoch 10).
- Largest confusions (true → predicted): Lung Opacity → Normal: 71 (7.9% of true Lung Opacity); Normal → Lung Opacity: 55 (3.6% of true Normal); COVID-19 → Normal: 10 (2.0% of true COVID-19).

**E2**

- Ran 10 of max 10 epochs; best val macro F1 at epoch 10; training time 5 min 3 s.
- At the best epoch: train macro F1 0.968 vs val macro F1 0.958 (gap +0.009); train loss 0.104 vs val loss 0.142. (Train metrics are measured during training, with augmentation and dropout on.)
- Lowest val loss at epoch 10 (0.142); val loss at the last epoch 0.142; train loss went from 0.623 (epoch 1) to 0.104 (epoch 10).
- Largest confusions (true → predicted): Lung Opacity → Normal: 84 (9.3% of true Lung Opacity); Normal → Lung Opacity: 43 (2.8% of true Normal); COVID-19 → Normal: 12 (2.4% of true COVID-19).

**E3**

- Ran 10 of max 10 epochs; best val macro F1 at epoch 8; training time 5 min 7 s.
- At the best epoch: train macro F1 0.925 vs val macro F1 0.938 (gap -0.013); train loss 0.166 vs val loss 0.217. (Train metrics are measured during training, with augmentation and dropout on.)
- Lowest val loss at epoch 10 (0.210); val loss at the last epoch 0.210; train loss went from 0.796 (epoch 1) to 0.146 (epoch 10).
- Largest confusions (true → predicted): Lung Opacity → Normal: 116 (12.9% of true Lung Opacity); Normal → Lung Opacity: 71 (4.6% of true Normal); COVID-19 → Normal: 21 (4.2% of true COVID-19).

**E4**

- Ran 10 of max 10 epochs; best val macro F1 at epoch 10; training time 10 min 32 s.
- At the best epoch: train macro F1 0.982 vs val macro F1 0.963 (gap +0.019); train loss 0.046 vs val loss 0.138. (Train metrics are measured during training, with augmentation and dropout on.)
- Lowest val loss at epoch 10 (0.138); val loss at the last epoch 0.138; train loss went from 0.649 (epoch 1) to 0.046 (epoch 10).
- Largest confusions (true → predicted): Lung Opacity → Normal: 62 (6.9% of true Lung Opacity); Normal → Lung Opacity: 55 (3.6% of true Normal); COVID-19 → Normal: 9 (1.8% of true COVID-19).

**E5**

- Ran 10 of max 10 epochs; best val macro F1 at epoch 10; training time 7 min 22 s.
- At the best epoch: train macro F1 0.960 vs val macro F1 0.963 (gap -0.003); train loss 0.097 vs val loss 0.133. (Train metrics are measured during training, with augmentation and dropout on.)
- Lowest val loss at epoch 8 (0.133); val loss at the last epoch 0.133; train loss went from 0.586 (epoch 1) to 0.097 (epoch 10).
- Largest confusions (true → predicted): Normal → Lung Opacity: 59 (3.9% of true Normal); Lung Opacity → Normal: 58 (6.4% of true Lung Opacity); Viral Pneumonia → Normal: 6 (3.0% of true Viral Pneumonia).

**E6**

- Ran 10 of max 10 epochs; best val macro F1 at epoch 9; training time 5 min 3 s.
- At the best epoch: train macro F1 0.907 vs val macro F1 0.900 (gap +0.007); train loss 0.210 vs val loss 0.256. (Train metrics are measured during training, with augmentation and dropout on.)
- Lowest val loss at epoch 9 (0.256); val loss at the last epoch 0.266; train loss went from 0.753 (epoch 1) to 0.197 (epoch 10).
- Largest confusions (true → predicted): Normal → Lung Opacity: 79 (5.2% of true Normal); Lung Opacity → Normal: 63 (7.0% of true Lung Opacity); Lung Opacity → COVID-19: 57 (6.3% of true Lung Opacity).

**Comparisons (each changes one variable)**

- E1 vs Baseline: macro F1 +0.104 (0.855 → 0.959), accuracy +0.108; per-class recall change: COVID-19 +0.232, Lung Opacity +0.029, Normal +0.126, Viral Pneumonia +0.015; parameters 389,924 → 2,228,996; training time 4 min 1 s → 5 min 6 s.
- E3 vs E1: macro F1 -0.021 (0.959 → 0.938), accuracy -0.026; per-class recall change: COVID-19 -0.038, Lung Opacity -0.048, Normal -0.013, Viral Pneumonia +0.000; parameters 2,228,996 → 2,228,996; training time 5 min 6 s → 5 min 7 s.
- E2 vs E1: macro F1 -0.001 (0.959 → 0.958), accuracy -0.001; per-class recall change: COVID-19 -0.008, Lung Opacity -0.013, Normal +0.009, Viral Pneumonia -0.005; parameters 2,228,996 → 2,228,996; training time 5 min 6 s → 5 min 3 s.
- E4 vs E1: macro F1 +0.004 (0.959 → 0.963), accuracy +0.004; per-class recall change: COVID-19 -0.002, Lung Opacity +0.012, Normal +0.002, Viral Pneumonia +0.000; parameters 2,228,996 → 6,957,956; training time 5 min 6 s → 10 min 32 s.
- E5 vs E1: macro F1 +0.005 (0.959 → 0.964), accuracy +0.005; per-class recall change: COVID-19 +0.012, Lung Opacity +0.017, Normal -0.004, Viral Pneumonia +0.000; parameters 2,228,996 → 4,012,672; training time 5 min 6 s → 7 min 22 s.
- E6 vs E1: macro F1 -0.059 (0.959 → 0.900), accuracy -0.049; per-class recall change: COVID-19 -0.052, Lung Opacity -0.054, Normal -0.053, Viral Pneumonia +0.005; parameters 2,228,996 → 2,228,996; training time 5 min 6 s → 5 min 3 s.


### Interpretation

*This interpretation only uses the numbers shown in the tables and "Key facts" above, which are generated from the result files.*

**Baseline (custom CNN from scratch): stable but under-trained.** Training loss falls steadily over all 10 epochs. Validation
loss and macro F1 swing a lot in the first six epochs (the from-scratch network is still very sensitive to each update at
lr 1e-3), then settle and follow the training curve closely once the cosine schedule lowers the learning rate. The best epoch
is the *last* one, and validation F1 is still rising, so the Baseline is **under-fitting, not over-fitting**: it would probably
improve with more epochs (the final runs allow up to 30). Validation metrics are slightly *higher* than training metrics. This
is expected, because training metrics are measured with augmentation and dropout switched on, which makes the training task
harder than validation.

**E1 (MobileNetV2, ImageNet-pretrained): clearly better, and stable.** Even in the two frozen-backbone epochs, where only the
classification head learns, E1 already gets most of the way to the fully trained Baseline's score. Once the backbone is unfrozen, validation
macro F1 jumps and then improves slowly. After the best epoch, training loss keeps falling while validation loss flattens, so a
**small generalisation gap starts to open**. This is an early sign of over-fitting, not yet a problem: validation F1 does not drop,
and keeping the best checkpoint by validation macro F1 protects against it. Transfer learning improved **every class**, most of
all COVID-19 recall, which was the Baseline's weakest class (see the comparison line in Key facts), at the cost of more parameters
and higher (but still very low) single-image latency.

**Which classes get confused.** For both models, the dominant error is **Lung Opacity ↔ Normal**, in both directions. This is
plausible: both classes come from the same RSNA source, so the model cannot separate them by source, and early or faint opacities
look close to normal lungs. The Baseline also often confuses COVID-19 with Lung Opacity; E1 mostly fixes this. Viral Pneumonia is
almost never confused with anything, in either model.

**Are the scores "too good"? A shortcut-learning warning.** The near-perfect separation of **Viral Pneumonia** (pediatric
images, from a single source) and the very high COVID-19 recall (COVID images come *only* from COVID-specific repositories)
are exactly the pattern expected if the model partly recognises **image source or patient age** rather than lung disease
(DeGrave et al., 2021; Maguolo & Nanni, 2021). The harder pair that *shares* a source (Lung Opacity vs Normal, both RSNA) is
where most errors happen, which fits that explanation. These validation scores should therefore **not** be read as real
diagnostic ability. Experiment **E3** (lungs removed) tests this directly: if a model still scores far above chance without the
lungs, it must be using cues outside the lungs.

**E3 (lungs removed): strong evidence of shortcut learning.** With the lung area blacked out, MobileNetV2 still reaches a
validation macro F1 only slightly below E1, far above the chance level for 4 classes. So **most of the information the model
uses is available outside the lungs.** The per-class pattern supports the source/age explanation:

- **Viral Pneumonia** recall does not change at all without the lungs. The model recognises these images from non-lung cues
  (most likely pediatric body proportions and the look of the single source dataset), not from pneumonia in the lungs.
- **COVID-19** recall drops only a little: the COVID-only source repositories (markers, text, exposure, cropping) remain
  recognisable.
- **Lung Opacity** loses the most recall, mainly to Normal. This is the class that shares its source (RSNA) with most Normal
  images, so here the model actually *needs* the lungs. That is reassuring: where source cues are not available, the lung
  content matters.

*Caveat:* removing the lungs leaves a black lung-shaped silhouette, so the model can still see lung **shape and size**
(e.g., small pediatric lungs, or mask shapes changed by consolidation). E3 therefore measures "everything except lung texture",
which is an upper bound for pure outside-the-lungs cues. E6 (lungs only, below) and the Grad-CAM in-lung ratio (Next Steps)
complete the picture. **Conclusion so far:** the high scores of E1 cannot be taken as evidence that the model reads lung pathology.

**E6 (lungs only): the lungs alone carry *less* usable signal than everything outside them.** With everything outside the
lung mask blacked out, MobileNetV2 drops clearly below E1 and also scores *lower than E3* (lungs removed); see the E6 vs E1
comparison line. Taken together, E3 and E6 say that the model gets more out of the image *around* the lungs (source, markers,
body proportions) than out of the lungs themselves. Two details matter:

- **Viral Pneumonia** recall stays as high as in E1 even with lungs only. The only lung-related cue that survives in both E3
  and E6 is the lung **silhouette** (shape and size of the masked area), so this fits small pediatric lungs being recognised,
  not pneumonia texture.
- **COVID-19, Lung Opacity and Normal** all lose recall by a similar amount: without the source cues around the lungs, the
  three adult classes are harder to separate from the lung fields alone.

E6 was still slowly improving at the end (training and validation curves close together), so longer training may close part
of the gap. The lungs-only score is still far above chance, so the lungs *do* contain real signal; the shortcut cues just
make the task easier.

**E2 (plain cross-entropy, no class weights): almost no effect.** Removing the class weights leaves macro F1 and accuracy
practically unchanged. The per-class recalls move in the expected direction, *towards the majority class*: Normal recall rises
slightly, while all three minority classes (COVID-19, Lung Opacity, Viral Pneumonia) lose a little recall (see the E2 vs E1
comparison line). The changes are small, and with a single run per setting (one seed) they fall within normal run-to-run
variation, so we **cannot claim a real difference**. A likely reason: the imbalance here is moderate and the minority classes are
easy to separate (probably helped by the source cues seen in E3), so the network does not need re-weighting to learn them. We
keep class weighting as the default because it costs nothing and protects minority-class recall; repeated seeds in the final
runs will show whether the small differences are real.

**E4 (DenseNet121) and E5 (EfficientNet-B0): small gains over MobileNetV2, at a higher cost.** Both reach a slightly higher
validation macro F1 than E1, and both mainly improve Lung Opacity recall, the hardest class. The differences between the three
pretrained backbones are small, though, and come from one run each, so they may not be meaningful. The curves differ in a useful way:

- **DenseNet121 shows the clearest over-fitting signal.** From the middle of training onward, its training loss keeps
  falling towards zero while validation loss stays flat, and its training macro F1 ends clearly *above* validation, even though
  training metrics are measured with augmentation on. Its validation F1 hardly improves over the last epochs. It is also the
  largest and slowest model (about twice E1's training time and the highest latency). With 30 epochs it will need the early
  stopping and probably stronger regularisation.
- **EfficientNet-B0 is stable**: train and validation curves stay close, and validation F1 is still slowly rising at the last
  epoch, so it may gain a bit more from longer training. It has the highest validation macro F1 so far, with a size
  between MobileNetV2 and DenseNet121.
- **MobileNetV2 (E1)** stays the most efficient choice for the web MVP: the fewest parameters and the lowest latency of the
  pretrained models, with a macro F1 very close to the others.

**Viral Pneumonia errors.** All pretrained models make only a handful of Viral Pneumonia errors, and nearly all of them are
predicted as **Normal**. These are not exactly the same images in every run (only a few are missed by all of them). Normal is the
only other class that also contains pediatric images from the same Mooney dataset, so this pattern again fits an age/source cue
rather than a lung finding.

**Overall conclusions from the initial experiments**

1. **Transfer learning clearly helps** (E1 vs Baseline): better on every class, with stable training.
2. **Backbone choice matters much less than pretraining** (E1, E4, E5 are close). For the MVP, MobileNetV2 is the speed/accuracy
   choice; EfficientNet-B0 is a strong alternative.
3. **Class weighting has little effect** on this dataset (E2), at least with one seed.
4. **The high scores are not trustworthy as a measure of lung reading** (E3): most of the performance survives with the lungs
   removed, especially for the two classes whose images come from their own sources (COVID-19 and pediatric Viral Pneumonia).
   E6 confirms it from the other side: lungs-only input scores below lungs-removed input. This is the main result so far
   and the motivation for the Grad-CAM audit.
5. All results are on the validation set, from single 10-epoch runs with one seed. Test-set numbers, 30-epoch runs and repeated
   seeds are still to come.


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
