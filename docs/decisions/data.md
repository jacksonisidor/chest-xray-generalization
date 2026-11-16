# Data decisions

Choices about which images and labels we use, and how we split them. Items marked
**Open** still need to be settled.

## Front-on (PA) images only, for now

X-rays are taken from different angles. PA (back to front, patient standing) is the
standard view. AP (front to back) is mostly taken with portable machines on patients in
bed, who tend to be sicker, so mixing the two views mixes in a difference unrelated to
the disease.

The cost is data: CheXpert is mostly AP, so PA-only leaves it with about 29k images
(vs. 67k for NIH and 91k for PadChest).

**Revisit** once we pick the target site.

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

## Diseases: Effusion, Cardiomegaly, Pneumonia (Open)

A placeholder so the code runs. Effusion and Cardiomegaly are labeled fairly
consistently across all three datasets. Pneumonia is the assignment's example but is
rare (under 1% of NIH's PA images), so its results will be noisy.

## PadChest test set: physician-labeled images only? (Open)

About a quarter of PadChest's labels were assigned by physicians; the rest came from a
model trained on those. If PadChest is our target site, testing only on the
physician-labeled images gives cleaner labels. The code supports this
(`padchest_physician_test=True`) but it's off for now.
