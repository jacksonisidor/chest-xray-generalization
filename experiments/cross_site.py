"""Experiment 1: how well does a model trained at one hospital do at the others?

Runs torchxrayvision's three single-hospital models (NIH, CheXpert, PadChest) on each
dataset's test set, saves every prediction, and computes metrics for all 9 pairs.

    python -m experiments.cross_site

Writes to results/cross_site/:
    predictions/<model>_on_<test>.csv   one row per test image: patient, labels, probabilities
    metrics.csv                         one row per model, test set, and disease

When a model is tested on its own hospital (same_site is True), some test images may have
been in its training data (see src/model.py), so treat those scores as optimistic.

Saved predictions are reused, so rerunning only recomputes the metrics.
"""
import argparse
from pathlib import Path

import pandas as pd

from src import data, metrics, model


def test_set(name, limit=None):
    """A dataset and the indices of its test images (the first `limit` of them, if given)."""
    dataset = data.load_dataset(name)
    test = data.split_by_patient(dataset)["test"]
    return dataset, test[:limit]


def predictions(site, name, dataset, test, path, workers):
    """Table of labels and predicted probabilities for `site`'s model on `name`'s test images.

    Computed once and saved to `path`. Metrics always use the saved file, so a rerun gives
    exactly the same results as the first run.
    """
    def read():
        return pd.read_csv(path, dtype={"patient": str})  # keep IDs as text: some are too long for numbers

    if path.exists():
        saved = read()
        if len(saved) == len(test) and (saved["index"].to_numpy() == test).all():
            return saved

    probs = model.predict(model.load_pretrained(site), dataset, test, data.DISEASES, num_workers=workers)
    table = pd.DataFrame({"index": test, "patient": dataset.csv["patientid"].to_numpy()[test]})
    for i, disease in enumerate(data.DISEASES):
        table[f"label_{disease}"] = dataset.labels[test, i]
        table[f"prob_{disease}"] = probs[:, i]
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return read()


def score(table, n_boot):
    """Metrics for one model on one test set, with a 95% confidence interval for AUROC."""
    labels = table[[f"label_{d}" for d in data.DISEASES]].to_numpy()
    probs = table[[f"prob_{d}" for d in data.DISEASES]].to_numpy()
    result = metrics.evaluate(labels, probs, data.DISEASES)
    ci = metrics.bootstrap_ci(labels, probs, table["patient"].to_numpy(), data.DISEASES, "auroc", n_boot)
    result["auroc_low"] = ci["low"].to_numpy()
    result["auroc_high"] = ci["high"].to_numpy()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("results/cross_site"), help="where to write results")
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for confidence intervals")
    parser.add_argument("--limit", type=int, help="use only the first N test images per dataset (quick checks)")
    parser.add_argument("--workers", type=int, default=4, help="processes loading images")
    args = parser.parse_args()

    tables = []
    for name in data.DATASETS:
        dataset, test = test_set(name, args.limit)
        print(f"{name}: {len(test)} test images")
        for site in model.WEIGHTS:
            path = args.out / "predictions" / f"{site}_on_{name}.csv"
            result = score(predictions(site, name, dataset, test, path, args.workers), args.n_boot)
            result.insert(0, "model", site)
            result.insert(1, "test", name)
            result.insert(2, "same_site", site == name)
            tables.append(result)
            print(f"  {site} model done")

    results = pd.concat(tables, ignore_index=True)
    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "metrics.csv", index=False)

    # AUROC grid for each disease: rows are the model's hospital, columns the test hospital
    for disease, rows in results.groupby("disease", sort=False):
        print(f"\n{disease} AUROC (rows: trained on, columns: tested on)")
        print(rows.pivot(index="model", columns="test", values="auroc").round(3).to_string())
    print(f"\nWrote {args.out / 'metrics.csv'}")


if __name__ == "__main__":
    main()
