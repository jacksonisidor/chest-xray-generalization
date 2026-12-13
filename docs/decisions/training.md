# Training decisions

Choices about how we train our own models (Experiments 2, 3, and 4).

## PadChest is the first target site, and we rotate to the others

Experiment 2 treats one dataset as the "new hospital", with only a limited sample of its
training data, and the other two as the sources. We start with PadChest: it's a Spanish
hospital while both sources are American, which is the "different country" situation the
project asks about. It also has the largest test set and a physician-labeled subset.
Outside models do much worse there on Pneumonia (AUROC 0.65 vs 0.84 for its own model),
so there's room for target data to help.

The code takes the target as a setting, and we plan to repeat the main comparison with NIH
and CheXpert as targets. Experiment 1 showed the test hospital matters as much as the model,
so a strategy that wins only at PadChest might just be a PadChest quirk.

The cost: the runs that train on all the source data get bigger with each target (about
67k images for PadChest, 84k for NIH, 111k for CheXpert). Experiment 3 doesn't train on
all the source data again (see below), so its curves cover all three targets too.

## Training runs on Kaggle, with images copied from our bucket

Our Google Cloud free trial gets no GPUs, so we train on Kaggle's free GPUs (30 hours a
week). Each notebook session copies just the images it needs from our private bucket into
its own temporary storage, and they're deleted when the session ends. We never put the
images in a Kaggle dataset, which would be sharing them. Only model weights, predictions,
and metrics are saved.

The cost: this only works while the bucket is up. The free trial ends December 10, 2026,
so training has to finish by then or the images need a new home.

## Every strategy starts from the same ImageNet DenseNet121

All models are DenseNet121, the architecture of the Experiment 1 models, starting from
weights pretrained on ImageNet (everyday photos, no X-rays). Starting from random weights
would make target-only training on a few hundred images hopeless, and ImageNet is the
usual starting point. torchxrayvision's X-ray-trained weights are out: they've already
seen all three of our datasets, including the target.

Because every strategy starts from the same weights, differences between them come only
from the X-ray data each one trains on.

## One model predicts all three diseases, with no reweighting

Each model has three outputs, one per disease, trained together. Unknown labels are left
out of the loss disease by disease, just as they're left out of the metrics.

We don't upweight the rare positive cases, a common trick for imbalanced data. It pushes
the predicted probabilities up, so the model would over-predict by design, and calibration
is one of the things we're measuring.

## The target sample includes its own validation images

A strategy may only use data a real new hospital would have. If the target sample is
1,000 images, those 1,000 are all the target data there is: 80% for training and 20%
(split by patient) for deciding when to stop training. Using the target's full validation
split instead would quietly give every strategy about 9,000 more target images.

Strategies that use target data stop based on that small target validation piece.
Source-only has no target data, so it stops based on the sources' validation splits.

We stop based on validation loss, not AUROC: a validation piece of 20 images may have no
Pneumonia cases at all, which makes AUROC undefined. Loss is always defined, and it also
penalizes bad calibration.

## Main comparison: 1,000 target images, 3 samples

Experiment 2 compares the strategies at one target sample size, 1,000 images (about 1.5%
of PadChest's training images). Results with so few images depend on which images were
drawn, so we repeat every strategy that uses target data with 3 different samples.
Source-only uses no target images, so it's trained once per target. Experiments 3 and 4 use
the same 3 samples.

The cost: 3 samples give only a rough idea of how much results vary between samples, and
training each source model once means we don't measure how much a second training run would
change it. Small differences between strategies may be due to chance.

## Data-needed curves: 100 to all target images, without combined

Experiment 3 repeats the strategies that use target data at sample sizes of 100, 300, 1,000,
3,000, 10,000, and all of the target's training split, at all three targets. The 1,000
point is Experiment 2's. Sizes are evenly spaced on a log scale, since the interesting changes
happen at small sizes. Every size uses the same 3 seeds as Experiment 2, so each seed's
samples are nested and a curve shows the effect of adding images, not of drawing new ones.
"All" is run once: every seed would get the same images.

Fine-tuning starts from Experiment 2's source_only model for that target rather than training
a new one, which would cost about an hour per target and give the same kind of model.

At 100 and 300 images, fine-tuning sometimes stops before it starts: validation loss rose on
the first steps and didn't recover within the 5 checks early stopping allows, so the model
kept source_only's weights unchanged. At CheXpert this happened to plain fine-tuning for every
seed at both sizes. Elsewhere it happened to some seeds: at NIH, seed 1 at 100 images
(both fine-tuning strategies) and at 300 (plain fine-tuning); at PadChest, seeds 0 and 1 at
100 images (both). That's 13 of the 36 fine-tuning runs at those sizes, and none at 1,000 or
more. Those points show source_only, not a model fine-tuned on 100 or 300 images.

Combined is left out: each run trains on all the source data again, about an hour per point,
and at 1,000 images it beat fine-tuning only on Cardiomegaly at NIH and CheXpert, by about
0.01 AUROC. The cost is that we can't say
whether pooling catches up with fine-tuning at larger sizes.

We keep testing every model on all three test sets, as in Experiment 2. It's about a third
of the compute, but predictions can't be made after the bucket shuts down.

## Pretraining data: 20,000 images from one hospital or both

Experiment 4 asks whether the size or the diversity of the pretraining data matters, with
each of the three hospitals as the target in turn. Each pretraining set is used to train
source_only from ImageNet weights, which is then fine-tuned on Experiment 2's three
1,000-image target samples:

- **Each source hospital alone, and both, at 20,000 images each**: one hospital against two
  at the same size. 20,000 is about as many as CheXpert alone has (20,545 PA training images).
- **Both at 20,000 against both at full size** (Experiment 2's source_only: 67,904 images
  for PadChest, 84,296 for NIH, 111,110 for CheXpert): the same data at different sizes. The
  20,000 are drawn at random from the pooled sources, so they keep the full set's mix of
  hospitals (about 70% NIH for PadChest, 76% PadChest for NIH, 57% PadChest for CheXpert),
  and only the size changes.

Each model is scored on the target both before and after fine-tuning. Before, it shows what
pretraining alone gives; after, it shows what's left of the difference once target data is
used. We use plain fine-tuning only: fine-tuning with mixed batches would bring the
pretraining data back in.

The cost: the single-hospital sets also differ in disease rates (Effusion is 29% of
CheXpert's training images, 10% of NIH's, and 4% of PadChest's), so differences before
fine-tuning partly reflect calibration rather than diversity. Each pretraining set is also
trained only once, so the 3 seeds measure variation from the target sample, not from
pretraining. A single-hospital set is the same at both targets that use it, and training is
deterministic, so those two runs produced identical models: 6 distinct new pretrained
models in all.

Analysis: `notebooks/pretraining.ipynb`; calibration corrections in
`notebooks/calibration.ipynb`, section 6.

## Fine-tuning that never started in Experiment 4: reported, not rerun

8 of Experiment 4's 27 fine-tuning runs kept the pretrained weights unchanged: every seed
between CheXpert and PadChest in both directions (CheXpert 20k at PadChest, PadChest 20k at
CheXpert), plus PadChest 20k at NIH (seed 0) and both at 20k at CheXpert (seed 2). As in
Experiment 3, validation loss rose on the first check and didn't come back below its
starting point within the 5 checks early stopping allows. These runs started from a worse
fit than the others (median validation loss 0.25 against 0.18) and rose more on the first
check. None of Experiment 2's runs, which fine-tune from all of the sources, did this.

We report it as a limitation rather than rerunning with more patience or a fixed number of
steps. Those points show the pretrained model, not a fine-tuned one, and comparisons that
land on them partly reflect the stall. A rerun would need a change to the stopping rule that
the other experiments didn't use, and the images (the bucket closes December 10).
