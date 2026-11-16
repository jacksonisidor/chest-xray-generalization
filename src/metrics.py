"""Evaluation metrics for multi-disease predictions, with unknown labels handled.

Inputs throughout:
    labels   (n_images, n_diseases) array of 1, 0, or NaN (unknown)
    probs    (n_images, n_diseases) array of predicted probabilities
    patients (n_images,) array of patient IDs, for bootstrapping by patient

Unknown labels are dropped disease by disease before computing anything.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def _known(y, p):
    """Keep only images whose label is known."""
    keep = ~np.isnan(y)
    return y[keep].astype(int), p[keep]


def _bin_index(p, n_bins, strategy):
    """Assign each prediction to a probability bin.

    "uniform": equal-width bins (0-0.1, 0.1-0.2, ...), the standard version.
    "quantile": bins holding roughly equal numbers of images.
    """
    if strategy == "uniform":
        return np.minimum((p * n_bins).astype(int), n_bins - 1)
    if strategy == "quantile":
        edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
        return np.searchsorted(edges[1:-1], p, side="right")
    raise ValueError(f"Unknown strategy {strategy!r}, expected 'uniform' or 'quantile'")


def reliability_curve(y, p, n_bins=15, strategy="uniform"):
    """Per bin: average predicted probability, actual positive rate, and number of images."""
    y, p = _known(y, p)
    bins = _bin_index(p, n_bins, strategy)
    rows = []
    for b in np.unique(bins):
        in_bin = bins == b
        rows.append({"mean_pred": p[in_bin].mean(), "observed": y[in_bin].mean(), "count": int(in_bin.sum())})
    return pd.DataFrame(rows)


def ece(y, p, n_bins=15, strategy="uniform"):
    """Expected calibration error: average gap between predicted and actual rates, weighted by bin size."""
    curve = reliability_curve(y, p, n_bins, strategy)
    weights = curve["count"] / curve["count"].sum()
    return float((weights * (curve["observed"] - curve["mean_pred"]).abs()).sum())


def _metrics(y, p, n_bins, strategy):
    """All metrics for one disease, on known labels only."""
    y, p = _known(y, p)
    row = {"n": len(y), "prevalence": y.mean() if len(y) else np.nan, "mean_pred": p.mean() if len(y) else np.nan}
    if len(np.unique(y)) < 2:
        # AUROC/AUPRC are undefined without both positives and negatives
        return {**row, "auroc": np.nan, "auprc": np.nan, "brier": np.nan, "ece": np.nan}
    return {
        **row,
        "auroc": roc_auc_score(y, p),
        "auprc": average_precision_score(y, p),
        "brier": np.mean((p - y) ** 2),
        "ece": ece(y, p, n_bins, strategy),
    }


def evaluate(labels, probs, diseases, n_bins=15, strategy="uniform"):
    """Table with one row per disease: n, prevalence, mean_pred, auroc, auprc, brier, ece."""
    rows = [{"disease": d, **_metrics(labels[:, i], probs[:, i], n_bins, strategy)} for i, d in enumerate(diseases)]
    return pd.DataFrame(rows)


def bootstrap_ci(labels, probs, patients, diseases, metric="auroc", n_boot=1000, seed=0,
                 n_bins=15, strategy="uniform"):
    """95% confidence interval for one metric per disease, resampling patients (not images).

    Images from the same patient aren't independent, so resampling whole patients gives
    more honest intervals.
    """
    rng = np.random.default_rng(seed)
    unique, inverse = np.unique(patients, return_inverse=True)
    images_of = [np.flatnonzero(inverse == k) for k in range(len(unique))]

    samples = np.full((n_boot, len(diseases)), np.nan)
    for b in range(n_boot):
        chosen = rng.integers(0, len(unique), len(unique))
        idx = np.concatenate([images_of[k] for k in chosen])
        for i in range(len(diseases)):
            samples[b, i] = _metrics(labels[idx, i], probs[idx, i], n_bins, strategy)[metric]

    point = evaluate(labels, probs, diseases, n_bins, strategy)[metric].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # diseases with no valid resamples stay NaN
        low, high = np.nanpercentile(samples, [2.5, 97.5], axis=0)
    return pd.DataFrame({"disease": diseases, metric: point, "low": low, "high": high})
