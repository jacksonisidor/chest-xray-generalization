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
export XRAY_DATA_ROOT=/path/to/data   # folder with the images (layout in src/data.py)
```

## Layout

```
chest-xray-generalization/
├── README.md
├── requirements.txt
├── docs/decisions/ choices we've made and why
├── src/            shared code (data loading, model, metrics)
├── experiments/    training scripts, run with `python -m experiments.<name>`
├── notebooks/      exploration and figures
└── results/        metrics tables, figures, and per-run predictions
```
