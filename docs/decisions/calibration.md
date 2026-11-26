# Calibration decisions

Choices about Experiment 5: how well models' probabilities hold up at a new hospital, and
whether a small labeled sample from that hospital can correct them. Items marked **Open**
still need to be settled.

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
from Experiment 1's. Always compare a method with `none` on the same evaluation set (the
`none` rows in `results/calibration/metrics.csv`), not with Experiment 1's numbers.

## Sample sizes 50 to 1,000, nested, 20 draws

Samples are 50, 100, 250, 500, and 1,000 images; 1,000 matches Experiment 2's target sample.
As in Experiment 2, samples are nested (the 50-image sample is inside the 100-image one) and
drawn as images rather than patients, using the same `sample_target()`. Each size is drawn 20
times with different seeds, since fitting takes seconds. The pool/evaluation split stays
fixed, so draws differ only in the sample.

The samples are saved in `results/calibration/samples.csv` (with the split in `split.csv`),
so exactly which images were used is on record.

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
  The resulting curve still pushes some probabilities to exactly 0 or 1, which creates ties and can
  change AUROC (7 rows of ~5,400 for temperature and Platt).
- **Isotonic** turns predictions into a step function with as many steps as the sample
  supports. With 1-2 positives that's one or two steps, so it throws away most of the
  ranking (AUROC down to 0.5 in the worst rows). That's a real weakness of isotonic on small
  samples, so we report it rather than drop it.

## Using Experiment 2's models (Open)

The code that fits and scores (`fit_and_score()` in `experiments/calibration.py`) takes a
calibration sample and an evaluation set without caring where they came from. For
Experiment 2's models, the natural calibration sample is Experiment 2's own 1,000-image
target sample, so each strategy is compared with "source-only plus recalibration" on equal
data. That needs Experiment 2 to save each model's predictions on its target sample, not
just on the test set.

Open: models that trained on the target sample have already seen 80% of it, and their
predictions on images they trained on look better than they are. For those, recalibrate on
the 20% validation piece only (about 200 images), and for source-only use all 1,000?

## Which ECE to report (Open)

Both are saved: `ece` (15 equal-width bins) and `ece_quantile` (15 equal-count bins). For
rare diseases, almost every prediction lands in the lowest equal-width bin, so `ece` is small
even for a bad model. The summary uses `ece_quantile`. Also see `docs/decisions/evaluation.md`.

## Uncertainty: spread across draws, for now (Open)

The spread across the 20 draws shows how much results depend on which images were sampled.
It doesn't include uncertainty from the evaluation set itself. Patient-level bootstrap
intervals (as in Experiment 1) could be added for the main 1,000-image comparison.
