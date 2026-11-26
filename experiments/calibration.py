"""Experiment 5: can a small labeled sample from a new hospital fix a model's probabilities there?

Uses Experiment 1's saved predictions (each pretrained model on every test set), so it needs
no images or GPU. Each test set is split by patient into a calibration pool (30% of its
patients) and an evaluation set (the other 70%). From the pool we draw nested calibration
samples (50 to 1,000 images, 20 draws), fit every method in src/calibration.py on each
sample, and score the corrected probabilities on the evaluation set.

    python -m experiments.calibration

Run python -m experiments.cross_site first if results/cross_site/predictions/ is missing.

Writes to results/calibration/:
    split.csv     every test image and the part it's in: "pool" or "eval"
    samples.csv   the calibration samples: one row per image and draw, with first_size, the
                  smallest sample size it's in. The sample of size n for a draw is the rows
                  with first_size <= n.
    metrics.csv   one row per model, test set, disease, method, sample size, and draw

"none" (no correction) doesn't depend on the sample, so it has one row per model, test
set, and disease, with n_cal = 0. When a sample has no positives (or no negatives) for a
disease, methods that fit to labels can't be fit; those rows keep the uncorrected
predictions and have fallback = True.

Choices behind this design: docs/decisions/calibration.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import calibration, data, metrics


def load_predictions(folder, model, test):
    """Experiment 1's predictions for one model on one test set."""
    path = Path(folder) / f"{model}_on_{test}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run python -m experiments.cross_site first")
    return pd.read_csv(path, dtype={"patient": str})  # keep IDs as text: some are too long for numbers


def split_pool(patients, fraction=0.3, seed=0):
    """True for images in the calibration pool: a random `fraction` of patients, all their images."""
    unique = np.unique(patients)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    return np.isin(patients, unique[:int(len(unique) * fraction)])


def draw_samples(pool, sizes, draws):
    """{draw: {n: row positions}} with nested samples: for each draw, size n is inside every larger size."""
    return {draw: {n: data.sample_target(pool, n, seed=draw) for n in sizes} for draw in range(draws)}


def score(labels, probs, disease):
    """Metrics for one disease on the evaluation set, with ECE from both kinds of bins."""
    row = metrics.evaluate(labels[:, None], probs[:, None], [disease]).iloc[0].to_dict()
    known = ~np.isnan(labels)
    row["ece_quantile"] = (metrics.ece(labels, probs, strategy="quantile")
                           if len(np.unique(labels[known])) == 2 else np.nan)
    del row["disease"]
    return row


def fit_and_score(cal_scores, cal_labels, eval_scores, eval_labels, disease, rate, methods):
    """Fit each method on one calibration sample, apply it to the evaluation set, and score it.

    This is the part that doesn't care where the predictions came from: the calibration sample
    can be part of the test set (as here) or, later, Experiment 2's target sample.
    """
    rows = []
    for method in methods:
        fallback = False
        try:
            fitted = calibration.fit(method, cal_scores, cal_labels, rate=rate)
        except ValueError:
            if method not in calibration.NEEDS_LABELS:
                raise
            fitted, fallback = calibration.fit("none", cal_scores), True
        rows.append({"method": method, "fallback": fallback, "a": fitted.a, "b": fitted.b,
                     **score(eval_labels, fitted(eval_scores), disease)})
    return rows


def run_test_set(test, folder, sizes, draws, pool_fraction, seed):
    """All models and diseases on one test set. Returns (split, samples, metrics) tables."""
    tables = {model: load_predictions(folder, model, test) for model in data.DATASETS}
    first = tables[data.DATASETS[0]]
    for model, table in tables.items():
        if not (table["index"].to_numpy() == first["index"].to_numpy()).all():
            raise ValueError(f"{model}_on_{test}.csv lists different images from the other models")

    patients = first["patient"].to_numpy()
    in_pool = split_pool(patients, pool_fraction, seed)
    pool, evaluation = np.flatnonzero(in_pool), np.flatnonzero(~in_pool)
    samples = draw_samples(pool, sizes, draws)

    split = pd.DataFrame({"test": test, "index": first["index"], "patient": patients,
                          "part": np.where(in_pool, "pool", "eval")})
    sample_rows = []
    for draw, by_size in samples.items():
        first_size = {}
        for n in sorted(by_size, reverse=True):  # smaller sizes overwrite: each image ends with its smallest
            first_size.update(dict.fromkeys(by_size[n].tolist(), n))
        sample_rows += [{"test": test, "draw": draw, "index": first["index"].iat[pos],
                         "patient": patients[pos], "first_size": n} for pos, n in sorted(first_size.items())]
    sample_rows = pd.DataFrame(sample_rows)

    rows = []
    for model, table in tables.items():
        for disease in data.DISEASES:
            labels = table[f"label_{disease}"].to_numpy()
            scores = calibration.to_score(table[f"prob_{disease}"].to_numpy())
            # "rate" stands in for a hospital that knows how common the disease is from its
            # records, without labeled images: we use the whole pool's rate
            rate = float(np.nanmean(labels[pool]))
            case = {"model": model, "test": test, "same_site": model == test, "disease": disease}

            for row in fit_and_score(scores[pool], labels[pool], scores[evaluation], labels[evaluation],
                                     disease, rate, ["none"]):
                rows.append({**case, "n_cal": 0, "draw": 0, "n_cal_pos": 0, **row})

            for draw, by_size in samples.items():
                for n, chosen in by_size.items():
                    cal_labels = labels[chosen]
                    for row in fit_and_score(scores[chosen], cal_labels, scores[evaluation], labels[evaluation],
                                             disease, rate, calibration.METHODS[1:]):
                        rows.append({**case, "n_cal": n, "draw": draw,
                                     "n_cal_pos": int(np.nansum(cal_labels)), **row})
    return split, sample_rows, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, default=Path("results/cross_site/predictions"),
                        help="Experiment 1's predictions")
    parser.add_argument("--out", type=Path, default=Path("results/calibration"), help="where to write results")
    parser.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 250, 500, 1000],
                        help="calibration sample sizes, in images")
    parser.add_argument("--draws", type=int, default=20, help="random samples per size")
    parser.add_argument("--pool-fraction", type=float, default=0.3,
                        help="share of each test set's patients set aside for calibration samples")
    parser.add_argument("--seed", type=int, default=0, help="seed for the pool/evaluation split")
    args = parser.parse_args()
    sizes = sorted(args.sizes)

    splits, samples, results = [], [], []
    for test in data.DATASETS:
        split, sample_rows, result = run_test_set(test, args.predictions, sizes, args.draws,
                                                  args.pool_fraction, args.seed)
        n_pool = (split["part"] == "pool").sum()
        if n_pool < sizes[-1]:
            raise ValueError(f"{test}: pool has {n_pool} images, fewer than the largest sample ({sizes[-1]})")
        print(f"{test}: {n_pool} pool images, {len(split) - n_pool} evaluation images")
        splits.append(split)
        samples.append(sample_rows)
        results.append(result)

    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(splits).to_csv(args.out / "split.csv", index=False)
    pd.concat(samples).to_csv(args.out / "samples.csv", index=False)
    results = pd.concat(results, ignore_index=True)
    results.to_csv(args.out / "metrics.csv", index=False)

    # Median over draws, then over the 27 model/test/disease cases
    per_case = results.groupby(["model", "test", "disease", "method", "n_cal"])["ece_quantile"].median()
    summary = per_case.groupby(["method", "n_cal"]).median().unstack("n_cal")
    print("\nECE (equal-count bins), median across cases and draws; columns: calibration images")
    print(summary.reindex(calibration.METHODS).round(3).to_string())
    print(f"\nWrote {args.out}/metrics.csv, split.csv, samples.csv")


if __name__ == "__main__":
    main()
