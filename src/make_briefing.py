"""Build docs/briefing.md (+ .docx): a short briefing on the pipeline, the process and ALL experiment results.
Every number is read from files produced by the pipeline (results/, splits/); none is typed by hand.
python -m src.make_briefing"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.dataset import CLASSES

R, REP = Path("results"), Path("docs")
FIG = REP / "figures"
NAME = {"COVID": "COVID-19", "Lung_Opacity": "Lung Opacity", "Normal": "Normal", "Viral Pneumonia": "Viral Pneumonia"}
RUNS = [("baseline", "Baseline", "custom CNN from scratch", "–"),
        ("e1", "E1", "MobileNetV2, ImageNet-pretrained", "Baseline"),
        ("e2", "E2", "plain CE (no class weights)", "E1"),
        ("e3", "E3", "lungs removed from the input", "E1"),
        ("e4", "E4", "DenseNet121", "E1"),
        ("e5", "E5", "EfficientNet-B0", "E1"),
        ("e6", "E6", "lungs only (everything else blacked out)", "E1")]
BLUE, GREY, INK, INK2 = "#257de0", "#9c9c9c", "#1f1f1f", "#5c5c5c"


def load(rid):
    p = R / rid / "metrics.json"
    return json.load(open(p)) if p.exists() else None


def tbl(rows):
    cols = list(rows[0])
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
                     + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows])


def mins(s):
    return f"{int(s // 60)} min {int(round(s % 60))} s"


def chart(M):
    """Small multiples: macro F1 + recall per class, one bar per finished run (single hue, E3/E6 input tests greyed)."""
    done = [(rid, lab) for rid, lab, *_ in RUNS if M[rid]]
    panels = [("Macro F1", lambda m: m["macro_f1"])] + \
             [(f"Recall: {NAME[c]}", (lambda c: lambda m: m["per_class"][c]["recall"])(c)) for c in CLASSES]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.6), sharey=True)
    for ax, (title, get) in zip(axes, panels):
        vals = [get(M[r]) for r, _ in done]
        cols = [GREY if r in ("e3", "e6") else BLUE for r, _ in done]
        y = range(len(done))
        ax.barh(y, vals, color=cols, height=0.62, edgecolor="white", linewidth=2)
        for yi, v in zip(y, vals):
            ax.text(v - 0.01, yi, f"{v:.3f}", va="center", ha="right", fontsize=8, color="white")
        ax.set_xlim(0.5, 1.0); ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.grid(axis="x", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#cfcfcf"); ax.tick_params(colors=INK2, labelsize=8, length=0)
    axes[0].set_yticks(range(len(done)), [lab for _, lab in done]); axes[0].invert_yaxis()
    fig.text(0.01, 0.01, "Validation set. Blue = full image; grey = input tests (E3 lungs removed, E6 lungs only). "
             "x-axis starts at 0.5.", fontsize=8, color=INK2)
    plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(FIG / "briefing_comparison.png", dpi=130); plt.close()


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    M = {rid: load(rid) for rid, *_ in RUNS}
    done = [r for r in M if M[r]]
    missing = [lab for rid, lab, *_ in RUNS if not M[rid]]
    audit = json.load(open(R / "data_audit/audit_summary.json"))
    split = pd.read_csv(R / "split_counts.csv", index_col=0)
    cfg = json.load(open(R / "e1/config.json"))
    chart(M)

    def f1(r): return M[r]["macro_f1"]
    def rec(r, c): return M[r]["per_class"][c]["recall"]
    def d(a, b): return f"{f1(b) - f1(a):+.3f}"
    def drec(a, b, c): return f"{rec(b, c) - rec(a, c):+.3f}"

    main_rows = [{"Run": lab, "Change": ch, "vs": ref, "Accuracy": f"{M[rid]['accuracy']:.3f}",
                  "Macro F1": f"**{M[rid]['macro_f1']:.3f}**",
                  "Δ F1 vs ref": (d("baseline" if ref == "Baseline" else "e1", rid) if ref != "–" else "–"),
                  "Params": f"{M[rid]['n_params'] / 1e6:.2f} M", "Train time": mins(M[rid]["train_time_s"]),
                  "Best epoch": f"{M[rid]['best_epoch']}/{M[rid]['epochs_run']}",
                  "ms/img": f"{M[rid]['inference_ms_per_image_median']:.1f}"}
                 for rid, lab, ch, ref in RUNS if M[rid]]
    rec_rows = [{"Run": lab, **{NAME[c]: f"{rec(rid, c):.3f}" for c in CLASSES}}
                for rid, lab, *_ in RUNS if M[rid]]

    def top_conf(rid):
        cm = pd.DataFrame(M[rid]["confusion_matrix"], index=CLASSES, columns=CLASSES)
        off = sorted(((cm.loc[t, p], t, p) for t in CLASSES for p in CLASSES if t != p), reverse=True)[:2]
        return "; ".join(f"{NAME[t]} → {NAME[p]} ({n})" for n, t, p in off)

    conf_rows = [{"Run": lab, "Two largest errors (true → predicted, count)": top_conf(rid)}
                 for rid, lab, *_ in RUNS if M[rid]]
    best = max((r for r in done if M[r]["variant"] == "full"), key=f1)
    best_lab = dict((r, l) for r, l, *_ in RUNS)[best]
    sp = split.loc["Total"]
    e6 = M.get("e6")

    e6_text = "E6 has not finished, so this comparison is still open." if not e6 else f"""\
**E6: lungs only (vs E1): {d('e1', 'e6')} macro F1 ({f1('e1'):.3f} → {f1('e6'):.3f}).** Here the model sees *only* the
lung fields; everything outside the mask is black. Per-class recall change vs E1:
{', '.join(f"{NAME[c]} {drec('e1', 'e6', c)}" for c in CLASSES)}. Compared with E3 (lungs removed, macro F1
{f1('e3'):.3f}), lungs-only is {"higher" if f1('e6') > f1('e3') else "lower"} by {abs(f1('e6') - f1('e3')):.3f}.
{"So the lungs alone carry more usable signal than everything outside them." if f1('e6') > f1('e3') else
 "So the region outside the lungs carries at least as much usable signal as the lungs themselves — a strong shortcut warning."}
Viral Pneumonia recall is {rec('e6', 'Viral Pneumonia'):.3f} with lungs only and {rec('e3', 'Viral Pneumonia'):.3f} with lungs removed: the class is found either way, which fits a cue carried by the lung *shape/size* (small pediatric lungs) rather than by pneumonia texture.
Note that the lung *silhouette* (shape and size of the mask) is visible in both E3 and E6, so neither number is a pure
measure of lung texture."""

    md = f"""---
title: "Project Briefing – Pipeline, Process and Results of All Experiments"
subtitle: "Looking at the Lungs: Multiclass Chest X-Ray Classification with Transfer Learning and Grad-CAM Shortcut Auditing"
---

*Group: Jovin Amadeus Christovel (2802424295), Audi Joel Rahardja (2802425921), Criswincent Enrico Geraldy (2802425474).
Educational prototype — not a diagnostic tool. All numbers below are read from files produced by the project code; all
results are on the **validation set** (n = {M['e1']['n_val']:,}). The test set has not been used.*

# 1. Status at a glance

- **Runs finished and evaluated:** {len(done)} of {len(RUNS)} ({', '.join(lab for rid, lab, *_ in RUNS if M[rid])}).
{"- **Not finished:** " + ", ".join(missing) + "." if missing else "- **All planned scenarios are done** (Baseline + E1–E6)."}
- **Best full-image model on validation:** {best_lab} ({M[best]['model']}), macro F1 {f1(best):.3f}.
- **Main finding:** with the lungs removed (E3) the model still reaches macro F1 {f1('e3'):.3f} — evidence of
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
| 1. Audit | `src/data_audit.py` | checks every file opens, image size/mode, finds near-duplicates (pHash Hamming ≤ {audit['phash_threshold']}, confirmed by mean pixel difference ≤ {audit['mad_threshold']:g}), class × source table | `results/data_audit/` |
| 2. Split | `src/make_splits.py` | removes {audit['n_removed']} duplicates ({audit['n_kept']:,} images left), stratified 70/15/15 split, seed 42, asserts no overlap | `splits/{{train,val,test}}.csv` |
| 3. Cache | `src/build_cache.py` | resizes images (bilinear) and masks (nearest) to 224 once, stores uint8 arrays | `data/cache/` |
| 4. Data | `src/dataset.py` | loads the cache into shared memory; train-only augmentation (rotation ±10°, zoom/shift ±10%, brightness/contrast ±10%, **no flip**); input variants full / lungs removed / lungs only; grayscale → 3 channels + ImageNet normalisation on the GPU | – |
| 5. Models | `src/models.py` | Baseline CNN (4×Conv-BN-ReLU-MaxPool, 32-64-128-256, GAP, dropout 0.5); MobileNetV2, DenseNet121, EfficientNet-B0 with ImageNet-1k weights and a new 4-class head | – |
| 6. Train | `src/train.py` | class-weighted CE, AdamW (wd 1e-4), batch 32, AMP; pretrained: 2 epochs frozen backbone (lr 1e-3), then all layers (lr 1e-4, cosine); max {cfg['epochs']} epochs, early stopping on val macro F1 (patience {cfg['patience']}) | `results/<run>/{{history.csv, config.json}}`, `checkpoints/<run>/best.pt` |
| 7. Evaluate | `src/evaluate.py` | re-scores the best checkpoint on validation (asserts it matches training), per-class metrics, confusion matrix, curves, batch-1 GPU latency | `results/<run>/metrics.json`, `results/summary.csv` |
| 8. Report | `src/make_report.py`, `src/make_briefing.py` | builds every table from the result files | `docs/` |

**Data after cleaning:** train {int(sp['train']):,} / val {int(sp['val']):,} / test {int(sp['test']):,} images.
Class weights used by the weighted loss (from train frequencies): {', '.join(f"{NAME[c]} {w:.3f}" for c, w in cfg['class_weights'].items())}.

# 3. Process — what we did and what we had to fix

1. **Set-up and hardware check.** Python 3.12 venv, PyTorch {cfg['torch']}, GPU {cfg['gpu']} (6 GB).
2. **Download** with the Kaggle CLI (token stays in `~/.kaggle`); file counts match the published counts.
3. **Audit + de-duplication.** pHash alone matched *different* patients (chest X-rays look alike at low resolution), so a
   second pixel-difference check was added and its threshold was chosen by looking at pairs on both sides of it.
   {audit['n_confirmed_pairs']} pairs confirmed, {audit['n_removed']} files removed, no duplicate crossed class labels,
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

{tbl(main_rows)}

*Δ F1 vs ref = macro F1 difference to the reference run (Baseline for E1, E1 for all others). ms/img = median single-image
latency on the RTX 2060 (batch 1, mixed precision).*

**Recall per class (validation)**

{tbl(rec_rows)}

![Macro F1 and per-class recall for every run](figures/briefing_comparison.png)

**Most common errors**

{tbl(conf_rows)}

# 5. Analysis

**Baseline → E1: transfer learning is the biggest gain ({d('baseline', 'e1')} macro F1).** Every class improves; the largest
jump is COVID-19 recall ({rec('baseline', 'COVID'):.3f} → {rec('e1', 'COVID'):.3f}). The Baseline's best epoch is its last
one, so it is under-trained rather than over-fitted, and would likely improve with the planned 30 epochs.

**E2: class weights barely matter ({d('e1', 'e2')} macro F1).** Without weights, recall shifts slightly towards the majority
class (Normal {drec('e1', 'e2', 'Normal')}, Lung Opacity {drec('e1', 'e2', 'Lung_Opacity')}). With one seed per run this is
within normal run-to-run variation. We keep the weighted loss as the default.

**E4 / E5: the backbone matters much less than pretraining.** DenseNet121 ({d('e1', 'e4')}) and EfficientNet-B0
({d('e1', 'e5')}) are only slightly above MobileNetV2, mostly through Lung Opacity recall, while costing
{M['e4']['n_params'] / M['e1']['n_params']:.1f}× / {M['e5']['n_params'] / M['e1']['n_params']:.1f}× the parameters and
{M['e4']['inference_ms_per_image_median'] / M['e1']['inference_ms_per_image_median']:.1f}× / {M['e5']['inference_ms_per_image_median'] / M['e1']['inference_ms_per_image_median']:.1f}× the latency.
DenseNet121 shows the clearest over-fitting signal in its curves (training loss towards zero, validation loss flat);
EfficientNet-B0 was still improving at the last epoch. **MobileNetV2 is the speed/accuracy choice for the MVP;
EfficientNet-B0 is the accuracy choice.**

**E3: lungs removed — strong evidence of shortcut learning ({d('e1', 'e3')} macro F1, still {f1('e3'):.3f}).** The model keeps most of its performance without seeing the lungs. Per-class recall change:
{', '.join(f"{NAME[c]} {drec('e1', 'e3', c)}" for c in CLASSES)}. Viral Pneumonia (all pediatric, one source) is not affected
at all, which points to age/source cues. Lung Opacity, the class that shares its source (RSNA) with Normal, loses the most —
where the source cannot give the answer away, the lungs matter.

{e6_text}

**Errors.** The dominant confusion in almost every run is Lung Opacity ↔ Normal (same RSNA source, subtle opacities).
Viral Pneumonia errors go almost only to Normal, the only other class that also contains pediatric images.

# 6. Conclusions

1. Transfer learning clearly beats training from scratch on every class.
2. The three pretrained backbones are close; MobileNetV2 is the most efficient, EfficientNet-B0 the most accurate here.
3. Class weighting has little effect on this dataset (one seed).
4. **High validation scores are not proof that the model reads the lungs.** E3 (and E6) show that much of the signal sits
   outside the lung fields, consistent with source and age confounding (DeGrave et al., 2021; Maguolo & Nanni, 2021).
5. Limitations: one seed per run, max {cfg['epochs']} epochs, validation set only, no patient IDs (follow-up images of the
   same patient may sit in different splits).

# 7. Next steps

1. Final runs of the selected configurations with up to **30 epochs** and **repeated seeds** (mean ± std).
2. **One-time test-set evaluation** of the final models.
3. **Grad-CAM audit** with an in-lung ratio (share of heat inside the lung mask) per model and class.
4. ONNX export and **web MVP** (prediction, probabilities, Grad-CAM overlay, "not diagnostic" notice).
5. **User test** with 12–15 CS students (latency < 3 s, SUS ≥ 68, comprehension ≥ 80%, trust calibration).

# 8. How to reproduce

```
.venv\\Scripts\\activate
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
"""
    (REP / "briefing.md").write_text(md, encoding="utf-8")
    print("wrote docs/briefing.md")
    import pypandoc
    pypandoc.convert_file(str(REP / "briefing.md"), "docx", outputfile=str(REP / "briefing.docx"),
                          extra_args=[f"--resource-path={REP}"])
    print("wrote docs/briefing.docx")


if __name__ == "__main__":
    main()
