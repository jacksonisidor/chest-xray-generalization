# Chest X-ray Generalization

PHYS240 final project by Jackson Isidor and Ruhi Aggarwal.

Deep learning models that read chest X-rays often perform worse at hospitals they
weren't trained on. We compare ways of training a model for a new hospital when only
a small amount of its data is available: training on that data alone, training on
other hospitals' data, combining the two, and fine-tuning. We also look at how much
target data is needed, and how well each model's predicted probabilities hold up
when disease rates differ between hospitals.

We use three public datasets: NIH ChestX-ray14, CheXpert, and PadChest.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The images are in our Google Cloud bucket, already cropped and resized to 224x224
(see `docs/decisions/data.md`). Copy them to the machine you're running on (about 20 GB)
and point `XRAY_DATA_ROOT` at them:

```bash
gcloud storage rsync -r gs://phys240-xray-data/xray-224 data/
export XRAY_DATA_ROOT=data
```

This needs access to the `phys240-xray` Google Cloud project. Each of us must also accept
the CheXpert (Stanford AIMI) and PadChest (BIMCV) data use agreements ourselves. Neither
allows sharing the images outside our group, so don't upload them anywhere else (Kaggle,
public drives, etc.). The one exception is training on Kaggle: a notebook may copy images
from the bucket into its temporary session storage, which is deleted when the session ends
(see `docs/decisions/training.md`).

`scripts/prepare_data.py` is how the bucket's images were made from the original downloads.

## Layout

```
chest-xray-generalization/
├── README.md
├── requirements.txt
├── docs/decisions/ choices we've made and why
├── scripts/        one-off data preparation
├── src/            shared code (data loading, model, metrics)
├── experiments/    training scripts, run with `python -m experiments.<name>`
├── notebooks/      exploration and figures
└── results/        metrics tables, figures, and per-run predictions
```
