# Calibration decisions

Choices about Experiment 5: how well models' probabilities hold up at a new hospital, and
whether a small labeled sample from that hospital can correct them.

## What recalibration is

A model's probabilities are calibrated if, of the images where it says 20%, about 20% have
the disease. A model carries over the disease rate of the hospital it learned from, so at a
hospital where the disease is rarer it predicts too high, and where it's more common too low
(Experiment 1: off by 2x or more in 14 of 27 cases).

Recalibration leaves the model alone and corrects its outputs with a small function fit on
a sample of the new hospital's images. The methods (`src/calibration.py`) work on the
model's score `z` (the value before the sigmoid):

| Method | Correction | Fixes | Uses labels |
|---|---|---|---|
| none | `sigmoid(z)` | nothing (the baseline) | no |
| rate | `sigmoid(z + b)`, `b` sets the average prediction to the hospital's rate | baseline disease rate | no |
| shift | `sigmoid(z + b)` | baseline disease rate | yes |
| temperature | `sigmoid(a * z)` | over- or under-confidence | yes |
| platt | `sigmoid(a * z + b)` | both | yes |
| isotonic | any increasing curve | anything, given enough data | yes |

Every correction keeps the order of the predictions, so AUROC stays the same and only
calibration changes. This separates "can the model rank patients?" from "are its
probabilities right?". (Two exceptions in practice: see "Small samples" below.)

Each method is fit separately for each model, hospital, and disease.

## Calibration samples come from the test set

For the pretrained models, each test set is split by patient: 30% of patients form a
calibration pool, and the other 70% are the evaluation set. Calibration samples are drawn
from the pool, and every method is scored on the same evaluation set. No patient is in both.

Why the test set: the predictions are already saved from Experiment 1, so Experiment 5 runs
on a laptop in about two minutes with no images or GPU. Cohen et al. also recalibrated on
test data.

The cost: the evaluation set is 70% of each test set, so uncorrected scores differ slightly
from Experiment 1's (by about 0.001 in ECE). Always compare a method with `none` on the same
evaluation set (the `none` rows in each `metrics.csv` under `results/calibration/`), not with
Experiment 1's or Experiment 2's own numbers.

## Sample sizes 50 to 1,000, nested, 20 draws

Samples are 50, 100, 250, 500, and 1,000 images; 1,000 matches Experiment 2's target sample.
As in Experiment 2, samples are nested (the 50-image sample is inside the 100-image one) and
drawn as images rather than patients, using the same `sample_target()`. Each size is drawn 20
times with different seeds, since fitting takes seconds. The pool/evaluation split stays
fixed, so draws differ only in the sample.

The samples are saved in `samples.csv` (with the split in `split.csv`) next to each
`metrics.csv`, so exactly which images were used is on record.

## Rate matching uses the pool's disease rate

"rate" stands in for a hospital that knows how common a disease is from its records but has
no labeled images. We give it the disease rate of the whole calibration pool, and it uses
the sample's images (their predictions, not their labels).

## Small samples: no positives, perfect separation, isotonic

- **No positives.** A 50-image sample often has no Pneumonia cases (NIH's rate is 0.9%).
  Methods that fit to labels can't be fit then, so that row keeps the uncorrected
  predictions and is marked `fallback = True`. At 50 images this happens in 13% of rows,
  and none from 500 up.
- **Perfect separation.** With 1-3 positives that the model happens to rank above every
  negative, the best fit is an infinitely steep curve. We cap `a` at 1,000 and `b` at ±30.
  The resulting curve still pushes some probabilities to exactly 0 or 1, which creates ties
  and can change AUROC (7 rows of ~5,400 for temperature and Platt).
- **Isotonic** turns predictions into a step function with as many steps as the sample
  supports. With 1-2 positives that's one or two steps, so it throws away most of the
  ranking (AUROC down to 0.5 in the worst rows). That's a real weakness of isotonic on small
  samples, so we report it rather than drop it.

## Experiments 2, 3, and 4's models use the same split and samples

Experiments 2, 3, and 4 saved their models' predictions on the test sets only, not on their
target samples. So their models are recalibrated the same way as the pretrained ones: on the
target hospital's test set, with the same pool, evaluation set, and samples (the split
depends only on the test set's patients and the seed). Results are in
`results/calibration/strategies/<target>/` (Experiment 2),
`results/calibration/data_needed/<target>/<size>/` (Experiment 3), and
`results/calibration/pretraining/<target>/<set>/` (Experiment 4), all at all three targets,
and compare directly with `results/calibration/cross_site/` on the same test set. Each folder
keeps its own copy of `split.csv` and `samples.csv`, so it stands on its own.

Experiment 3 lets us ask how many target images each route needs: fine-tuning on n images,
or source only plus a correction fit on n images (`notebooks/calibration.ipynb`, section 5).
Experiment 4 lets us ask whether a correction removes the differences between pretraining
sets (section 6).

The main comparison this allows: source-only plus a correction fit on 1,000 target images,
against strategies that trained on 1,000 target images. Both use 1,000 target images.

The cost: recalibrating a strategy that already trained on its target sample gives it a
second 1,000 target images (2,000 in all), so "fine-tuning plus recalibration" isn't on
equal data with the other rows. Report it as what the best use of 2,000 images looks like,
not as a like-for-like comparison.

The alternative, recalibrating each model on its own target sample, would need the trained
weights (not committed) and the images, to predict on those samples.

## ECE: equal-width bins, with equal-count as a check

We report `ece` (15 equal-width bins), the version Experiments 1 and 2 report and most papers
use, so every experiment's calibration numbers mean the same thing. Each `metrics.csv` also
has `ece_quantile` (15 equal-count bins), and `notebooks/calibration.ipynb` (section 7)
repeats the main results with it.

The cost: for rare diseases almost every prediction lands in the lowest equal-width bin, so
`ece` can make a model that's already close look better than it is (NIH model on NIH
Pneumonia: 0.003 with equal-width bins, 0.008 with equal-count). The conclusions don't
depend on the choice: the medians move by 0.004 or less, and every comparison in the
notebook comes out the same way with either.

## Uncertainty: draws for the sample, a paired bootstrap for the evaluation patients

Two things could make a result come out differently: which images the correction was fit on,
and which patients are in the evaluation set.

- **The sample:** the spread across the 20 draws.
- **The evaluation patients:** `experiments/calibration_bootstrap.py` resamples each test set's
  evaluation patients 1,000 times (whole patients, as in Experiment 1's intervals) and recomputes
  each main statistic on every resample. The fitted corrections stay fixed. Intervals are the
  2.5th to 97.5th percentiles. Results are in `results/calibration/bootstrap/`, and
  `notebooks/calibration.ipynb`, section 8, reads them.

Every model and method at a hospital is scored on the same resamples, so a difference between
two of them is paired, and we judge comparisons by whether the interval of the difference
excludes 0. That's the right test here: both sides are scored on the same patients, so most of
the evaluation set's luck cancels out, and two separate intervals that overlap can still hide a
clear difference.

We bootstrap only the comparisons the notebook and slides quote, not every row of every
`metrics.csv`: Experiment 1's models (no correction, rate matching, and Platt, at 250 and 1,000
images), Experiment 2's source only plus a correction against fine-tuning, and Experiment 4's
spread between pretraining sets.

The costs:

- **ECE is biased upward on resamples.** It adds up absolute gaps, so the extra noise in a
  resample tends to raise it. For an ECE near 0 the interval sits mostly above the estimate,
  and in 9 of 207 cases it sits entirely above it. Differences are less affected, since both
  sides are raised alike.
- **Not every source of variation is covered.** The intervals leave out variation from
  retraining a model (each source model was trained once) and from the pool/evaluation split
  itself, which is fixed.
