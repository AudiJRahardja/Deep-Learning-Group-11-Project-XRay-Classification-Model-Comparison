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
