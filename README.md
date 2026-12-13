# Chest X-ray Generalization

PHYS240 final project by Jackson Isidor and Ruhi Aggarwal.

Deep learning models that read chest X-rays often perform worse at hospitals they
weren't trained on. We compare ways of training a model for a new hospital when only
a small amount of its data is available: training on that data alone, training on
other hospitals' data, combining the two, and fine-tuning. We also look at how much
target data is needed, whether the size or the diversity of the other hospitals' data
matters more, and how well each model's predicted probabilities hold up when disease
rates differ between hospitals, including whether a small correction can fix them.

We use three public datasets: NIH ChestX-ray14, CheXpert, and PadChest, and three
diseases: Effusion, Cardiomegaly, and Pneumonia.

## Experiments

| # | Question | Code | Results | Analysis |
|---|---|---|---|---|
| 1 | How well does a model trained at one hospital do at the others? | `experiments/cross_site.py` | `results/cross_site/` | `notebooks/cross_site.ipynb` |
| 2 | What's the best way to train for a new hospital with 1,000 of its images? | `experiments/strategies.py` | `results/strategies/` | `notebooks/strategies.ipynb` |
| 3 | How many images from the new hospital are needed? | `experiments/strategies.py` (with `--n`) | `results/data_needed/` | `notebooks/data_needed.ipynb` |
| 4 | Does the size or the diversity of the other hospitals' data matter more? | `experiments/strategies.py` (with `--sources`, `--source-size`) | `results/pretraining/` | `notebooks/pretraining.ipynb` |
| 5 | Can a small labeled sample correct a model's probabilities without retraining? | `experiments/calibration.py`, `experiments/calibration_bootstrap.py` | `results/calibration/` | `notebooks/calibration.ipynb` |

Each hospital takes a turn as the new hospital (the "target"), with the other two as the
sources. Why we made each choice is in `docs/decisions/`.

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

The bucket was on a Google Cloud free trial that ended December 10, 2026. If it's no longer
available, Experiments 1-4 can't be rerun from it: the images would have to be downloaded
from the original sources and shrunk with `scripts/prepare_data.py`. Everything else (the
notebooks and Experiment 5) works from the results committed here.

The labels ship with torchxrayvision, so only the images need to be downloaded. The images
aren't needed to look at the results or rerun Experiment 5 (see below).

## What each file does

```
chest-xray-generalization/
├── README.md
├── requirements.txt        pinned package versions
├── docs/decisions/         choices we made and why, with their costs
│   ├── data.md             which images and labels, splits, resizing, diseases
│   ├── training.md         how our models are trained (Experiments 2-4)
│   ├── evaluation.md       metrics, confidence intervals, caveats on scores
│   └── calibration.md      recalibration methods and samples (Experiment 5)
├── scripts/                one-off data preparation
│   ├── prepare_data.py     crops and resizes the original images to 224x224
│   └── fetch_images.py     copies the images the experiments use from the bucket
├── src/                    shared code, used by every experiment
│   ├── data.py             loads the three datasets with shared labels; patient-level
│   │                       splits; draws the target hospital's samples
│   ├── model.py            torchxrayvision's pretrained single-hospital models (Experiment 1)
│   ├── train.py            our model (ImageNet DenseNet121, one output per disease), the
│   │                       loss, and the training loop with early stopping
│   ├── metrics.py          AUROC, AUPRC, Brier, ECE, reliability curves, and
│   │                       patient-level bootstrap confidence intervals
│   └── calibration.py      the corrections: rate matching, shift, temperature, Platt,
│                           isotonic
├── experiments/            one script per experiment, run with `python -m experiments.<name>`
│   ├── cross_site.py       Experiment 1
│   ├── strategies.py       Experiments 2, 3, and 4 (the training strategies)
│   ├── calibration.py      Experiment 5
│   └── calibration_bootstrap.py
│                           Experiment 5's confidence intervals over the evaluation patients
├── notebooks/
│   ├── kaggle_run.ipynb    runs Experiments 2, 3, or 4 on Kaggle's free GPU
│   ├── cross_site.ipynb    Experiment 1 analysis and figures
│   ├── strategies.ipynb    Experiment 2 analysis and figures
│   ├── data_needed.ipynb   Experiment 3 analysis and figures
│   ├── pretraining.ipynb   Experiment 4 analysis and figures
│   └── calibration.ipynb   Experiment 5 analysis and figures, including corrections of
│                           Experiments 2-4's models
└── results/                written by the experiments; read by the notebooks
```

Every script and module starts with a docstring that says what it does, how to run it, and
what it writes. `python -m experiments.<name> --help` lists every option.

### Results

Each experiment's folder holds:

- `metrics.csv`: one row per model, test set, and disease (and, for Experiment 5, per
  correction method, sample size, and draw).
- `predictions/<model>_on_<test>.csv`: every test image's labels and predicted
  probabilities. These are what Experiment 5 corrects.
- `history/<run>.csv` (Experiments 2-4): validation loss at each check during training.
- `commit.txt` (Experiments 2-4): the commit of our code that made the results.
- `figures/`: the figures the notebook saves.

The layout under each folder:

```
results/
├── cross_site/                         Experiment 1
├── strategies/<target>/                Experiment 2, target = nih, chex, or pc
├── data_needed/<target>/n<size>/       Experiment 3, size = 100, 300, 3000, 10000, all
├── pretraining/<target>/<set>/         Experiment 4, set = nih_20k, chex_20k, pc_20k, both_20k
└── calibration/
    ├── cross_site/                     Experiment 5 on Experiment 1's models
    ├── strategies/<target>/            ... on Experiment 2's models
    ├── data_needed/<target>/n<size>/   ... on Experiment 3's models
    ├── pretraining/<target>/<set>/     ... on Experiment 4's models
    └── bootstrap/                      confidence intervals for the main comparisons
```

Trained model weights (`*.pt`) are too large to commit, so they're not in the repo.

## How to run

### Look at the results

The notebooks only read `results/`, so they need no images and no GPU:

```bash
jupyter notebook notebooks/
```

Open the notebook for an experiment (see the table above) and run all cells.

### Experiment 1: pretrained models at other hospitals

Needs the images. Runs torchxrayvision's three models on all three test sets (a GPU
helps but isn't required):

```bash
python -m experiments.cross_site
```

### Experiment 2: training strategies, 1,000 target images

Needs the images and a GPU. Run once per target:

```bash
python -m experiments.strategies --target pc
python -m experiments.strategies --target nih
python -m experiments.strategies --target chex
```

This trains all five strategies (3 seeds each for the ones that use target images) and saves
`results/strategies/<target>/models/source_only.pt`, which Experiment 3 fine-tunes from.

### Experiment 3: how many target images are needed

Needs the images, a GPU, and Experiment 2's `source_only.pt` for the target. Run once per
target and sample size, e.g. PadChest with 100 images:

```bash
python -m experiments.strategies --target pc --n 100 \
    --strategies target_only finetune finetune_mix \
    --source-model results/strategies/pc/models/source_only.pt \
    --out results/data_needed/pc/n100
```

Likewise `--n` 300, 3000, and 10000. For all of the target's images, use
`--n 10000000 --strategies target_only finetune --seeds 0 --out results/data_needed/pc/nall`
(every seed would get the same images, so one is enough).

### Experiment 4: size vs. diversity of pretraining data

Needs the images and a GPU. For each target, train `source_only` on 20,000 images from each
source hospital alone and from both, then fine-tune. E.g. PadChest as the target:

```bash
python -m experiments.strategies --target pc --strategies source_only finetune \
    --sources nih --source-size 20000 --out results/pretraining/pc/nih_20k
python -m experiments.strategies --target pc --strategies source_only finetune \
    --sources chex --source-size 20000 --out results/pretraining/pc/chex_20k
python -m experiments.strategies --target pc --strategies source_only finetune \
    --sources nih chex --source-size 20000 --out results/pretraining/pc/both_20k
```

For NIH as the target the sources are `chex` and `pc`; for CheXpert, `nih` and `pc`. The
full-size comparison is Experiment 2's `source_only`, so it isn't run again.

### Experiment 5: correcting probabilities

Needs no images or GPU: it works from the saved predictions and runs on a laptop in minutes.

```bash
# Experiment 1's pretrained models, on every test set
python -m experiments.calibration

# Experiment 2's models, on the target's test set (likewise nih and chex)
python -m experiments.calibration --predictions results/strategies/pc/predictions \
    --tests pc --out results/calibration/strategies/pc

# Experiment 3's models, for each target and size
python -m experiments.calibration --predictions results/data_needed/pc/n100/predictions \
    --tests pc --out results/calibration/data_needed/pc/n100

# Experiment 4's models, for each target and pretraining set
python -m experiments.calibration --predictions results/pretraining/pc/both_20k/predictions \
    --tests pc --out results/calibration/pretraining/pc/both_20k
```

Then the confidence intervals: this resamples each evaluation set's patients 1,000 times for the
main comparisons (under a minute), and writes `results/calibration/bootstrap/`:

```bash
python -m experiments.calibration_bootstrap
```

### Running on Kaggle

We trained Experiments 2-4 on Kaggle's free GPUs with `notebooks/kaggle_run.ipynb`. Set
`EXPERIMENT` and `TARGET` in its Settings cell; it copies the images from the bucket
(`scripts/fetch_images.py`), runs the commands above, and writes to `/kaggle/working/results/`.
Its first cell lists the one-time setup (GPU, internet, and two secrets).

### Quick checks

Every experiment that loads images takes `--limit N` to use only the first N images per
split, to check that everything runs before a long job (`experiments/strategies.py` also takes
a smaller `--batch-size` for a laptop). Don't write those results over the real ones: pass a
different `--out`.

### Saved work is reused

Experiments 1-4 skip models and predictions that already exist in their output folder, so an
interrupted run picks up where it stopped, and rerunning only recomputes the metrics.
