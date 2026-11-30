# Looking at the Lungs: Multiclass Chest X-Ray Classification with Transfer Learning and Grad-CAM Shortcut Auditing

Educational prototype (**not a diagnostic tool**). 4 classes: COVID-19, Lung Opacity, Normal, Viral Pneumonia.
Data: COVID-19 Radiography Database (Kaggle `tawsifurrahman/covid19-radiography-database`).

## Setup (Windows, Python 3.12, NVIDIA GPU)
```
py -3.12 -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r requirements.txt
kaggle datasets download -d tawsifurrahman/covid19-radiography-database -p data/raw
# unzip into data/ so that data/COVID-19_Radiography_Dataset/<class>/{images,masks} exists
```

## Pipeline
```
python -m src.data_audit      # results/data_audit/  (dedup manifest, class x source, sample grid)
python -m src.make_splits     # splits/{train,val,test}.csv, results/split_counts.csv
python -m src.build_cache     # data/cache/*.npy  (224x224 uint8; speeds up loading from HDD)
python -m src.preview         # batch sanity + augmentation / input-variant previews
python -m src.train --config configs/baseline.yaml [--smoke | --benchmark 50]
python -m src.evaluate --run baseline
python -m src.make_report     # docs/progress_report.md (+ .docx via pandoc)
```

## Troubleshooting
- If every `python` start freezes on Windows: the WMI service may be hung (Python 3.12's `platform` module queries it).
  This repo's venv ships a `sitecustomize.py` that bypasses WMI; or restart the "Windows Management Instrumentation" service / reboot.
- Do not use `channels_last` on Turing GPUs with this cuDNN: BatchNorm becomes ~12x slower.
