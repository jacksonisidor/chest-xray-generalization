"""Load the three chest X-ray datasets with a shared set of labels and patient-level splits.

Set XRAY_DATA_ROOT to the folder holding the images, laid out as:

    nih/images/     NIH ChestX-ray14 PNGs
    chex/           CheXpert JPGs (contains train/ and valid/)
    pc/images/      PadChest PNGs

This is the layout of our bucket (see the README), where the images are already resized to
224x224. Full-size originals in the same layout load the same way.

The label files for all three datasets ship with torchxrayvision, so only images are needed.
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import torchvision
import torchxrayvision as xrv

DATA_ROOT = Path(os.environ.get("XRAY_DATA_ROOT", "data"))

DATASETS = ["nih", "chex", "pc"]

# Why these three: docs/decisions/data.md
DISEASES = ["Effusion", "Cardiomegaly", "Pneumonia"]

# Crop to a square and resize to 224x224, the input size of torchxrayvision's models
TRANSFORM = torchvision.transforms.Compose([
    xrv.datasets.XRayCenterCrop(),
    xrv.datasets.XRayResizer(224),
])


def load_dataset(name, views=["PA"], transform=TRANSFORM, chexpert_blank_as_negative=True):
    """Load one dataset with labels for DISEASES, in that order.

    Each label is 1 (positive), 0 (negative), or NaN (unknown, e.g. CheXpert's "uncertain").

    CheXpert leaves a disease blank when the report doesn't mention it. torchxrayvision treats
    blank as unknown; by default we treat it as negative (see docs/decisions/data.md).
    """
    folder = image_folders().get(name)
    # torchxrayvision keeps one image per patient by default; we keep them all and split by patient
    options = dict(views=views, transform=transform, unique_patients=False)

    if name == "nih":
        dataset = xrv.datasets.NIH_Dataset(imgpath=folder, **options)
    elif name == "chex":
        dataset = xrv.datasets.CheX_Dataset(imgpath=folder, **options)
    elif name == "pc":
        dataset = xrv.datasets.PC_Dataset(imgpath=folder, **options)
    else:
        raise ValueError(f"Unknown dataset {name!r}, expected one of {DATASETS}")

    xrv.datasets.relabel_dataset(DISEASES, dataset, silent=True)
    if name == "chex" and chexpert_blank_as_negative:
        _chexpert_blank_as_negative(dataset)
    dataset.name = name
    return dataset


def image_files(dataset):
    """Each image's file path relative to DATA_ROOT, in the same order as dataset.labels.

    Matches how torchxrayvision finds the files, e.g. nih/images/00000001_000.png or
    chex/train/patient00001/study1/view1_frontal.jpg.
    """
    if dataset.name == "nih":
        return ("nih/images/" + dataset.csv["Image Index"]).to_numpy()
    if dataset.name == "pc":
        return ("pc/images/" + dataset.csv["ImageID"]).to_numpy()
    if dataset.name == "chex":
        # The label file's paths start with the name of the folder Stanford shipped
        paths = dataset.csv["Path"].str.replace("CheXpert-v1.0-small/", "").str.replace("CheXpert-v1.0/", "")
        return ("chex/" + paths).to_numpy()
    raise ValueError(f"Unknown dataset {dataset.name!r}, expected one of {DATASETS}")


def image_folders():
    """The folders torchxrayvision needs to exist before it will load a dataset."""
    return {"nih": DATA_ROOT / "nih" / "images", "chex": DATA_ROOT / "chex", "pc": DATA_ROOT / "pc" / "images"}


def _chexpert_blank_as_negative(dataset):
    """Rebuild CheXpert labels from its CSV: 1 -> 1, 0 -> 0, blank -> 0, -1 (uncertain) -> NaN."""
    columns = {"Effusion": "Pleural Effusion"}  # CheXpert's name, where it differs from ours
    for i, disease in enumerate(DISEASES):
        column = columns.get(disease, disease)
        if column not in dataset.csv.columns:
            continue  # disease not labeled in CheXpert; leave as unknown
        raw = dataset.csv[column].to_numpy(dtype=float)
        labels = np.where(np.isnan(raw), 0.0, raw)
        labels[labels == -1] = np.nan
        dataset.labels[:, i] = labels


def split_by_patient(dataset, fractions=(0.7, 0.1, 0.2), seed=0, padchest_physician_test=False):
    """Split image indices into train, val, and test with no patient in more than one split.

    If padchest_physician_test is True (PadChest only), the test set is the images whose
    labels were assigned by a physician, and train/val come from the remaining patients.
    """
    patients = dataset.csv["patientid"].to_numpy()
    rng = np.random.default_rng(seed)

    if padchest_physician_test:
        if dataset.name != "pc":
            raise ValueError("padchest_physician_test only applies to PadChest")
        is_physician = (dataset.csv["MethodLabel"] == "Physician").to_numpy()
        test_patients = np.unique(patients[is_physician])
        other_patients = np.setdiff1d(np.unique(patients), test_patients)
        rng.shuffle(other_patients)
        n_val = int(len(other_patients) * fractions[1] / (fractions[0] + fractions[1]))
        val_patients = other_patients[:n_val]
        train_patients = other_patients[n_val:]
        # Drop any non-physician images belonging to test patients
        test_mask = np.isin(patients, test_patients) & is_physician
    else:
        unique = np.unique(patients)
        rng.shuffle(unique)
        n_train = int(len(unique) * fractions[0])
        n_val = int(len(unique) * fractions[1])
        train_patients = unique[:n_train]
        val_patients = unique[n_train:n_train + n_val]
        test_mask = np.isin(patients, unique[n_train + n_val:])

    return {
        "train": np.flatnonzero(np.isin(patients, train_patients)),
        "val": np.flatnonzero(np.isin(patients, val_patients)),
        "test": np.flatnonzero(test_mask),
    }


def sample_target(train_indices, n, seed=0):
    """Pick n training images from the target site.

    Samples are nested: with the same seed, the n=100 sample is contained in the n=500 sample.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(train_indices)
    return np.sort(order[:n])


def split_sample(dataset, indices, val_fraction=0.2, seed=0):
    """Split a target sample into training and validation images, by patient.

    The target sample is all the target data a strategy gets, so its validation images come
    out of it (see docs/decisions/training.md). Each patient's side is fixed by their ID and
    the seed, not by who else is in the sample, so for nested samples the smaller sample's
    training and validation images stay inside the larger one's.
    """
    indices = np.asarray(indices)
    patients = dataset.csv["patientid"].to_numpy()[indices]
    to_val = np.array([_unit_hash(f"{seed}:{p}") < val_fraction for p in patients], dtype=bool)
    return {"train": indices[~to_val], "val": indices[to_val]}


def _unit_hash(text):
    """A number in [0, 1) fixed by `text`, the same in every run (unlike Python's hash())."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:15], 16) / 16**15


def prevalence(dataset, indices=None):
    """Fraction of positive labels for each disease, ignoring unknown labels."""
    labels = dataset.labels if indices is None else dataset.labels[indices]
    return {disease: float(np.nanmean(labels[:, i])) for i, disease in enumerate(DISEASES)}
