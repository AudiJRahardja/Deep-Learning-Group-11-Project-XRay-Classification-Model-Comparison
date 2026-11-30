# Looking at the Lungs

Our Deep Learning course project. We train models to sort chest X-rays into four groups (COVID-19, Lung Opacity,
Viral Pneumonia and Normal), and then check whether they actually look at the lungs or just pick up on other clues
in the image, such as which hospital the picture came from.

This is a school project for learning purposes. It is **not** a medical tool.

**Team:** Jovin Amadeus Christovel, Audi Joel Rahardja, Criswincent Enrico Geraldy

## What's in here

- `src/` – all the code (data checks, splitting, training, evaluation, report)
- `configs/` – one settings file per experiment
- `results/` – scores, charts and confusion matrices for every run
- `docs/` – the progress report and a short briefing (both as .md and .docx)

## Experiments so far

| Run | What we changed |
|---|---|
| Baseline | small CNN trained from scratch |
| E1 | MobileNetV2 with ImageNet weights |
| E2 | E1 without class weights in the loss |
| E3 | E1, but with the lungs blacked out |
| E4 | DenseNet121 |
| E5 | EfficientNet-B0 |
| E6 | E1, but showing only the lungs |

Results are in `docs/briefing.md` and `results/summary.csv`. All scores so far are on the validation set; the test set
is saved for the final report.

## Running it yourself

We used Windows, Python 3.12 and an NVIDIA GPU.

```
py -3.12 -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r requirements.txt
kaggle datasets download -d tawsifurrahman/covid19-radiography-database -p data/raw
```

Unzip the download into `data/` so you end up with `data/COVID-19_Radiography_Dataset/<class>/images` and `masks`.
Then:

```
python -m src.data_audit      # check the images and remove duplicates
python -m src.make_splits     # make the train / val / test split
python -m src.build_cache     # resize everything once so training loads faster
python -m src.train --config configs/e1.yaml
python -m src.evaluate --run e1
python -m src.make_report     # rebuild the progress report
python -m src.make_briefing   # rebuild the briefing
```

## Known issues

- If Python freezes every time it starts on Windows, the Windows Management Instrumentation service is probably stuck.
  Restarting that service (or the PC) fixes it.
- Don't turn on `channels_last` on older RTX 20-series cards; it made BatchNorm much slower for us.
