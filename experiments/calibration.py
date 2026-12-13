"""Experiment 5: can a small labeled sample from a new hospital fix a model's probabilities there?

Works from saved test-set predictions, so it needs no images or GPU. Each test set is split
by patient into a calibration pool (30% of its patients) and an evaluation set (the other
70%). From the pool we draw nested calibration samples (50 to 1,000 images, 20 draws), fit
every method in src/calibration.py on each sample, and score the corrected probabilities on
the evaluation set.

Experiment 1's pretrained models, on every test set:

    python -m experiments.calibration

Experiment 2's models, on the target hospital's test set (PadChest here):

    python -m experiments.calibration --predictions results/strategies/pc/predictions \\
        --tests pc --out results/calibration/strategies/pc

(likewise nih and chex), and Experiment 3's models at each target and sample size, e.g.
PadChest at n100:

    python -m experiments.calibration --predictions results/data_needed/pc/n100/predictions \\
        --tests pc --out results/calibration/data_needed/pc/n100

(likewise the other sizes, and nih and chex).

Experiment 4's models, for each target and pretraining set, e.g. PadChest pretrained on 20,000
images from both sources:

    python -m experiments.calibration --predictions results/pretraining/pc/both_20k/predictions \\
        --tests pc --out results/calibration/pretraining/pc/both_20k

(likewise nih_20k and chex_20k for PadChest, and the sets for nih and chex).

notebooks/calibration.ipynb reads all of these. experiments/calibration_bootstrap.py then adds
bootstrap intervals over the evaluation patients for the main comparisons.

Every predictions file for a test set, <model>_on_<test>.csv, is used unless --models picks
some. The split and samples depend only on the test set and the seeds, so both commands use
the same evaluation set and the same samples for a test set, and their results compare
directly.

Writes to --out (default results/calibration/cross_site/):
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


def find_models(folder, test):
    """Names of the models with predictions on `test` in `folder`, from files named <model>_on_<test>.csv."""
    suffix = f"_on_{test}.csv"
    return sorted(path.name[:-len(suffix)] for path in Path(folder).glob(f"*{suffix}"))


def load_predictions(folder, model, test):
    """One model's saved predictions on one test set."""
    path = Path(folder) / f"{model}_on_{test}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the experiment that makes it first")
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

    This is the part that doesn't care where the predictions came from, so a calibration
    sample from somewhere else (e.g. a model's own target training sample) can be swapped in.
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


def run_test_set(test, folder, models, sizes, draws, pool_fraction, seed):
    """All models and diseases on one test set. Returns (split, samples, metrics) tables."""
    tables = {model: load_predictions(folder, model, test) for model in models}
    first = tables[models[0]]
    for model, table in tables.items():
        if not (table["index"].to_numpy() == first["index"].to_numpy()).all():
            raise ValueError(f"{model}_on_{test}.csv lists different images from {models[0]}_on_{test}.csv")

    patients = first["patient"].to_numpy()
    in_pool = split_pool(patients, pool_fraction, seed)
    pool, evaluation = np.flatnonzero(in_pool), np.flatnonzero(~in_pool)
    if len(pool) < max(sizes):
        raise ValueError(f"{test}: pool has {len(pool)} images, fewer than the largest sample ({max(sizes)})")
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
                        help="folder of <model>_on_<test>.csv prediction files")
    parser.add_argument("--models", nargs="+", help="models to use (default: every one with predictions)")
    parser.add_argument("--tests", nargs="+", default=data.DATASETS, choices=data.DATASETS,
                        help="test sets to recalibrate on")
    parser.add_argument("--out", type=Path, default=Path("results/calibration/cross_site"),
                        help="where to write results")
    parser.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 250, 500, 1000],
                        help="calibration sample sizes, in images")
    parser.add_argument("--draws", type=int, default=20, help="random samples per size")
    parser.add_argument("--pool-fraction", type=float, default=0.3,
                        help="share of each test set's patients set aside for calibration samples")
    parser.add_argument("--seed", type=int, default=0, help="seed for the pool/evaluation split")
    args = parser.parse_args()
    sizes = sorted(args.sizes)

    splits, samples, results = [], [], []
    for test in args.tests:
        models = args.models or find_models(args.predictions, test)
        if not models:
            raise FileNotFoundError(f"No *_on_{test}.csv files in {args.predictions}")
        split, sample_rows, result = run_test_set(test, args.predictions, models, sizes, args.draws,
                                                  args.pool_fraction, args.seed)
        n_pool = (split["part"] == "pool").sum()
        print(f"{test}: {len(models)} models, {n_pool} pool images, {len(split) - n_pool} evaluation images")
        splits.append(split)
        samples.append(sample_rows)
        results.append(result)

    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(splits).to_csv(args.out / "split.csv", index=False)
    pd.concat(samples).to_csv(args.out / "samples.csv", index=False)
    results = pd.concat(results, ignore_index=True)
    results.to_csv(args.out / "metrics.csv", index=False)

    # Equal-width ECE (as in Experiments 1 and 2), median over draws: each method at the largest sample
    largest = results[results["n_cal"].isin([0, sizes[-1]])]
    per_case = largest.groupby(["disease", "test", "model", "method"], sort=False)["ece"].median()
    for disease, table in per_case.groupby(level="disease", sort=False):
        print(f"\n{disease}: ECE (equal-width bins), median over draws; {sizes[-1]} calibration images")
        print(table.droplevel("disease").unstack("method")[calibration.METHODS].round(3).to_string())
    print(f"\nWrote {args.out}/metrics.csv, split.csv, samples.csv")


if __name__ == "__main__":
    main()
