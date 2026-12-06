# Evaluation decisions

Choices about how we measure and compare models. Items marked **Open** still need to be
settled.

## Metrics we report

For every disease: AUROC, AUPRC, Brier score, calibration error (ECE), and the actual
disease rate next to the model's average prediction.

- **AUROC** measures how well the model ranks sick patients above healthy ones. It
  ignores whether the probabilities themselves are right.
- **AUPRC** is similar, but more informative when a disease is rare.
- **ECE** and **Brier** measure whether the probabilities are right: when the model says
  20%, is the disease present about 20% of the time?
- **Average prediction vs. actual rate** is the simplest calibration check. A model
  trained where a disease is common will predict too high at a site where it's rare.

AUROC and calibration can move independently, so we need both to compare strategies.
A model can rank patients well and still be badly calibrated for a new site.

Unknown labels are left out disease by disease.

## ECE uses equal-width bins by default

ECE sorts predictions into probability bins and compares each bin's average prediction
with how often the disease actually appears. The default uses 15 equal-width bins
(0–6.7%, 6.7–13.3%, ...), the version most papers report, so our numbers are comparable.

The downside: for rare diseases, almost every prediction falls in the lowest bin, so ECE
mostly reflects that one bin. The code also supports bins with equal numbers of images
(`strategy="quantile"`), which look across all predictions more evenly.

Settled after Experiment 5: every experiment reports equal-width ECE. With equal-count bins
the medians moved by 0.004 or less and no comparison changed, so it serves as a check
(`notebooks/calibration.ipynb`, section 7; details in `docs/decisions/calibration.md`).

## Confidence intervals resample patients, not images

Error bars come from bootstrapping: resample the test set 1,000 times and take the middle
95% of the results. We resample whole patients, because several images from the same
patient aren't independent. Resampling images makes the intervals look tighter than they
really are (about half as wide in a test with 4 images per patient).

## Pretrained models score optimistically on their own hospital

torchxrayvision trained each pretrained model on its own random split of that hospital's
data, which we can't recover. So when a model is tested on its own hospital, some of our
test images were probably in its training data. Those scores (`same_site` in the
Experiment 1 results) are best cases, and the drop when moving to another hospital is an
upper bound. Scores on other hospitals aren't affected, and models we train ourselves use
our split, so they don't have this problem.

## No accuracy, sensitivity, or specificity for now

These need a cutoff ("positive if above X"), and choosing it is its own decision. The
assignment's example (98% accuracy by always predicting "no pneumonia") shows how
misleading accuracy is for rare diseases. We'll add these if an experiment needs them.
