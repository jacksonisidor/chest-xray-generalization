"""Experiment 5: bootstrap intervals over the evaluation patients for the main calibration results.

experiments/calibration.py fits each correction on 20 different calibration samples, which shows
how much a result depends on the sample. This adds the other source of uncertainty: which patients
happen to be in the evaluation set. Each test set's evaluation patients are resampled with
replacement (whole patients, as in src/metrics.bootstrap_ci), and every statistic is recomputed on
each resample. The fitted corrections stay as they are; only the patients they're scored on change.

Every model and method on a test set is scored on the same resamples, so a difference between two
of them is a paired comparison: the luck of which patients were drawn affects both sides alike.

    python -m experiments.calibration_bootstrap

Needs only saved predictions (no images or GPU): Experiment 1's (results/cross_site), Experiment 2's
(results/strategies) and Experiment 4's (results/pretraining), with the split and samples in
results/calibration/cross_site/, which every calibration folder shares. Takes under a minute.

Writes to results/calibration/bootstrap/, one row per statistic, with `estimate` (the value on all
evaluation patients, as the notebook reports it) and `low`/`high` (the 2.5th and 97.5th percentiles
over resamples):

    cross_site.csv    Experiment 1's pretrained models, per model, test set, and disease: ECE with
                      no correction, rate matching, and Platt (250 and 1,000 images), and Platt
                      minus each of the other two
    strategies.csv    Experiment 2, per target and disease: source only plus a correction on 1,000
                      images, fine-tuning and fine-tune + mix uncorrected, and the differences
    pretraining.csv   Experiment 4, per target and disease: the spread in ECE between the 4
                      pretraining sets (largest minus smallest), before and after Platt on 250 images
    summary.csv       the medians over cases that the notebook and slides quote

Each ECE is the median over the 20 calibration samples (draws), and for fine-tuned models the mean
over the 3 seeds, as in notebooks/calibration.ipynb. Choices behind this:
docs/decisions/calibration.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import calibration, data

SITES = data.DATASETS
N_BINS = 15  # equal-width bins, as every experiment reports
PRETRAIN_SETS = ["nih_20k", "chex_20k", "pc_20k", "both_20k", "full"]


def resample_counts(n_patients, n_boot, seed):
    """(n_boot + 1, n_patients): how often each patient is drawn in each resample.

    Row 0 is all ones (every patient once), so the first value of every statistic is its estimate
    on the whole evaluation set.
    """
    rng = np.random.default_rng(seed)
    counts = np.ones((n_boot + 1, n_patients), dtype=np.float32)
    for b in range(1, n_boot + 1):
        counts[b] = np.bincount(rng.integers(0, n_patients, n_patients), minlength=n_patients)
    return counts


class TestSet:
    """One test set's evaluation patients and calibration samples, and its resamples."""

    def __init__(self, test, split, samples, n_boot, seed):
        self.test = test
        split = split[split.test == test]
        self.part = split.set_index("index")["part"]
        self.samples = samples[samples.test == test]
        evaluation = split[split.part == "eval"]
        self.patients = np.unique(evaluation.patient)
        self.counts = resample_counts(len(self.patients), n_boot, seed)
        self._order = None
        self._weights = {}

    def load(self, path):
        """One predictions file as a Predictions, checked against this test set's images."""
        table = pd.read_csv(path, dtype={"patient": str})
        order = table["index"].to_numpy()
        if self._order is None:
            self._order = order
        elif not np.array_equal(order, self._order):
            raise ValueError(f"{path} lists the test images in a different order")
        return Predictions(self, table)

    def weights(self, disease, patients, known):
        """(n_boot + 1, n_known) weight of each evaluation image with a known label, per resample."""
        if disease not in self._weights:
            codes = np.searchsorted(self.patients, patients[known])
            self._weights[disease] = (np.ascontiguousarray(self.counts[:, codes]), known)
        weights, cached = self._weights[disease]
        if not np.array_equal(cached, known):
            raise ValueError(f"{self.test}: models disagree on which {disease} labels are known")
        return weights


class Predictions:
    """One model's predictions on a test set: fit corrections on its samples, score them on every resample."""

    def __init__(self, test_set, table):
        self.test_set = test_set
        self.table = table
        part = test_set.part.loc[table["index"]].to_numpy()
        self.pool, self.evaluation = part == "pool", part == "eval"
        self.patients = table["patient"].to_numpy()[self.evaluation]

    def ece(self, disease, method="none", n=0):
        """ECE per resample (first value: all patients), median over the draws for a correction."""
        labels = self.table[f"label_{disease}"].to_numpy()
        scores = calibration.to_score(self.table[f"prob_{disease}"].to_numpy())
        y = labels[self.evaluation]
        known = ~np.isnan(y)
        weights = self.test_set.weights(disease, self.patients, known)
        if method == "none":
            return weighted_ece(weights, y[known], calibration.fit("none", scores)(scores[self.evaluation])[known])

        rate = float(np.nanmean(labels[self.pool]))
        samples = self.test_set.samples
        per_draw = []
        for draw in sorted(samples.draw.unique()):
            chosen = samples[(samples.draw == draw) & (samples.first_size <= n)]["index"]
            in_sample = self.table["index"].isin(chosen).to_numpy()
            try:
                fitted = calibration.fit(method, scores[in_sample], labels[in_sample], rate=rate)
            except ValueError:  # no positives (or negatives) in the sample: keep the predictions
                if method not in calibration.NEEDS_LABELS:
                    raise
                fitted = calibration.fit("none", scores)
            per_draw.append(weighted_ece(weights, y[known], fitted(scores[self.evaluation])[known]))
        return np.median(per_draw, axis=0)


def weighted_ece(weights, y, p):
    """Equal-width ECE for each row of image weights; with all weights 1 it equals src/metrics.ece."""
    bins = np.minimum((p * N_BINS).astype(int), N_BINS - 1)
    gaps = np.zeros((len(p), N_BINS), dtype=np.float32)
    gaps[np.arange(len(p)), bins] = p - y
    return np.abs(weights @ gaps).sum(axis=1) / weights.sum(axis=1)


def summarize(values, **case):
    """A row with the estimate (first value) and the 95% interval over the resamples."""
    low, high = np.percentile(values[1:], [2.5, 97.5])
    return {**case, "estimate": float(values[0]), "low": float(low), "high": float(high)}


def cross_site(test_set, folder):
    """Experiment 1's three models on one test set: {(model, disease): {quantity: values}}."""
    out = {}
    for model in SITES:
        preds = test_set.load(Path(folder) / f"{model}_on_{test_set.test}.csv")
        for disease in data.DISEASES:
            q = {"none": preds.ece(disease)}
            for n in [250, 1000]:
                for method in ["rate", "platt"]:
                    q[f"{method} {n}"] = preds.ece(disease, method, n)
                q[f"platt {n} - none"] = q[f"platt {n}"] - q["none"]
                q[f"platt {n} - rate {n}"] = q[f"platt {n}"] - q[f"rate {n}"]
            out[model, disease] = q
    return out


def strategies(test_set, folder, seeds=(0, 1, 2)):
    """Experiment 2 at one target: {disease: {quantity: values}}."""
    load = lambda run: test_set.load(Path(folder) / f"{run}_on_{test_set.test}.csv")
    source = load("source_only")
    tuned = {s: [load(f"{s}_s{k}") for k in seeds] for s in ["finetune", "finetune_mix"]}
    out = {}
    for disease in data.DISEASES:
        q = {"source only + platt 1000": source.ece(disease, "platt", 1000),
             "source only + rate 1000": source.ece(disease, "rate", 1000)}
        for s, runs in tuned.items():
            q[s] = np.mean([r.ece(disease) for r in runs], axis=0)
        q["source only + platt 1000 - finetune"] = q["source only + platt 1000"] - q["finetune"]
        q["source only + platt 1000 - finetune_mix"] = q["source only + platt 1000"] - q["finetune_mix"]
        q["source only + rate 1000 - finetune"] = q["source only + rate 1000"] - q["finetune"]
        out[disease] = q
    return out


def pretraining(test_set, root, seeds=(0, 1, 2)):
    """Experiment 4 at one target: {disease: {quantity: values}}, spreads over the 4 pretraining sets."""
    target = test_set.test
    sets = [s for s in PRETRAIN_SETS if s != f"{target}_20k"]
    folder = {s: Path(root) / ("strategies" if s == "full" else "pretraining") / target
              / ("" if s == "full" else s) / "predictions" for s in sets}
    load = lambda s, run: test_set.load(folder[s] / f"{run}_on_{target}.csv")
    runs = {s: {"source_only": [load(s, "source_only")], "finetune": [load(s, f"finetune_s{k}") for k in seeds]}
            for s in sets}
    out = {}
    for disease in data.DISEASES:
        q = {}
        for strategy in ["source_only", "finetune"]:
            for label, method, n in [("none", "none", 0), ("platt 250", "platt", 250)]:
                per_set = np.array([np.mean([r.ece(disease, method, n) for r in runs[s][strategy]], axis=0)
                                    for s in sets])
                q[f"{strategy} spread, {label}"] = per_set.max(axis=0) - per_set.min(axis=0)
            q[f"{strategy} spread, platt 250 - none"] = (q[f"{strategy} spread, platt 250"]
                                                        - q[f"{strategy} spread, none"])
        out[disease] = q
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"), help="the results folder")
    parser.add_argument("--n-boot", type=int, default=1000, help="resamples of each evaluation set")
    parser.add_argument("--seed", type=int, default=0, help="seed for the resamples")
    args = parser.parse_args()
    cal = args.results / "calibration"
    split = pd.read_csv(cal / "cross_site" / "split.csv", dtype={"patient": str})
    samples = pd.read_csv(cal / "cross_site" / "samples.csv", dtype={"patient": str})

    cs, st, pt = {}, {}, {}
    for i, test in enumerate(SITES):
        print(f"{test}: resampling {args.n_boot} times", flush=True)
        test_set = TestSet(test, split, samples, args.n_boot, args.seed + i)
        cs.update({(m, test, d): q for (m, d), q in cross_site(test_set, args.results / "cross_site" / "predictions").items()})
        st.update({(test, d): q for d, q in strategies(test_set, args.results / "strategies" / test / "predictions").items()})
        pt.update({(test, d): q for d, q in pretraining(test_set, args.results).items()})

    out = cal / "bootstrap"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summarize(v, model=m, test=t, disease=d, quantity=k)
                  for (m, t, d), q in cs.items() for k, v in q.items()]).to_csv(out / "cross_site.csv", index=False)
    for name, table in [("strategies", st), ("pretraining", pt)]:
        pd.DataFrame([summarize(v, test=t, disease=d, quantity=k)
                      for (t, d), q in table.items() for k, v in q.items()]).to_csv(out / f"{name}.csv", index=False)

    # Medians over cases, recomputed on every resample (each test set's resamples are independent)
    summary = []
    for experiment, table in [("cross_site", cs), ("strategies", st), ("pretraining", pt)]:
        for quantity in next(iter(table.values())):
            values = np.median([q[quantity] for q in table.values()], axis=0)
            summary.append(summarize(values, experiment=experiment, quantity=quantity, cases=len(table)))
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(f"\nWrote {out}/cross_site.csv, strategies.csv, pretraining.csv, summary.csv")


if __name__ == "__main__":
    main()
