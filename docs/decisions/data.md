# Data decisions

Choices about which images and labels we use, and how we split them.

## Front-on (PA) images only

X-rays are taken from different angles. PA (back to front, patient standing) is the
standard view. AP (front to back) is mostly taken with portable machines on patients in
bed, who tend to be sicker, so mixing the two views mixes in a difference unrelated to
the disease.

The cost is data: CheXpert is mostly AP, so PA-only leaves it with about 29k images
(vs. 67k for NIH and 91k for PadChest).

Settled: every experiment uses PA images only, with every hospital as a target in turn.

## Same random patient-level split for every dataset

Each dataset is split 70% train, 10% validation, 20% test, by patient, so the same
person never appears in two splits. Otherwise the model could recognize a patient
instead of the disease, and the test score would look better than it really is.

NIH comes with its own official split, but we don't use it, so all three datasets are
handled the same way.

## CheXpert: blank means negative, uncertain means unknown

CheXpert labels each disease positive, negative, uncertain, or blank. Blank means the
radiologist's report didn't mention it, which usually means the patient doesn't have it,
so we count it as negative. This is also what the CheXpert paper does.

torchxrayvision treats blank as unknown instead. That throws away most negative cases
and makes CheXpert look several times more diseased than it is (e.g. Pneumonia 17%
instead of 4%). Since we compare how models handle different disease rates between
sites, this would distort exactly what we're measuring.

Uncertain labels stay unknown and are left out of training and evaluation for that
disease.

## Keep every image per patient

torchxrayvision keeps only one image per patient by default. We keep them all, which
gives more training data. The patient-level split stops the same patient from leaking
across splits.

## Target-site samples are nested

For the "how much target data is needed" experiments, smaller samples are subsets of
larger ones (the 100-image sample is inside the 500-image sample). When results improve
as the sample grows, that comes from the extra data, not from drawing a luckier set of
images.

## Images are stored already resized to 224x224

Every model we use takes 224x224 images, and the full-size originals are about 1.5 TB
(PadChest alone is 1 TB). So we cropped and resized every image once
(`scripts/prepare_data.py`) and keep only the small versions, about 20 GB.

This is the same crop and resize the loader does, so a resized image gives the same model
input as the original, apart from rounding: at most half a gray level out of 255 for NIH,
far less for PadChest (16-bit), and about 1.5 for CheXpert (saved as JPEG at full quality).
One detail mattered: resizing blends padding into the edge pixels, and torchxrayvision pads
with mid-gray, so we do too. Padding with black visibly darkened the outermost pixels.

The cost: using a larger image size later would mean downloading everything again.

## CheXpert: the full version, resized by us

torchxrayvision's CheXpert label file is written for CheXpert-small (11 GB), which Stanford
no longer offers. We downloaded the full-size version (471 GB) and resized it ourselves.
The file names match the label file. Starting from the full-size originals is, if
anything, slightly better than starting from CheXpert-small's already-reduced images.

## 33 PadChest images are corrupt in the original files

33 of PadChest's 160,861 images can't be read in BIMCV's own files (truncated or broken
PNGs), so they're not in our bucket. torchxrayvision already skips 21 of them. The other
12 aren't PA images, so they don't affect us while we use PA only. If we add other views,
`src/data.py` needs to skip those 12 as well (they're listed in the bucket's
`logs/pc_pipeline.log`).

## Diseases: Effusion, Cardiomegaly, Pneumonia

Effusion and Cardiomegaly are labeled fairly consistently across all three datasets.
Pneumonia is rare (about 1% of NIH's PA images, 3-4% in the others) and labeled less
consistently, and in Experiment 1 models were close to chance on it at other hospitals.

We keep Pneumonia on purpose as the rare, hard case: rare diseases are where calibration
matters most, and inconsistent labels between hospitals are part of the generalization
problem we're studying. Its results are noisier, with wider confidence intervals.

## PadChest test set: all images, not only physician-labeled ones

About a quarter of PadChest's labels were assigned by physicians; the rest came from a
model trained on those. Testing only on the physician-labeled images would give cleaner
labels. The code supports this (`padchest_physician_test=True`), but every experiment kept
it off, so all PadChest results use the full test set, with the same patient-level split as
the other datasets.

The cost: most PadChest test labels come from a model, not a physician, so they're noisier,
and PadChest scores carry some label error that the physician-labeled subset wouldn't.
