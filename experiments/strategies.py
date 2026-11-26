"""Experiment 2: what's the best way to train a model for a new hospital with little data?

One dataset plays the new hospital (the target), with a sample of n of its training images;
the other two are the sources. Every model starts from the same ImageNet weights
(src/train.py). The strategies differ in which X-rays they train on, and in what order:

    target_only    the target sample alone
    source_only    the sources alone (trained once, no target sample)
    combined       sources and target sample pooled together
    finetune       source_only, then further training on the target sample
    finetune_mix   source_only, then further training with half of every batch from the
                   target sample and half from the sources

Strategies that use the target sample run once per seed, each seed drawing a different
sample. Every model is tested on all three test sets: the target's, and the sources' to see
how much of what it learned there it keeps. Choices behind all this:
docs/decisions/training.md.

    python -m experiments.strategies --target pc

Writes to results/strategies/<target>/:
    models/<run>.pt                       trained weights (not committed)
    history/<run>.csv                     validation loss at each check during training
    predictions/<run>_on_<test>.csv       one row per test image: patient, labels, probabilities
    metrics.csv                           one row per run, test set, and disease

Experiment 3 (how much target data is needed) runs this once per sample size with --n, and
with --source-model pointing at this experiment's source_only weights, so they aren't
trained again.

Experiment 4 (does the pretraining data's size or diversity matter) narrows what source_only
trains on with --sources and --source-size, then fine-tunes from it as usual.

A run is a strategy and seed, e.g. finetune_s0 (source_only has no seed). Saved models and
predictions are reused, so an interrupted run picks up where it stopped, and rerunning only
recomputes the metrics.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.cross_site import score
from src import data, metrics, model, train

STRATEGIES = ["target_only", "source_only", "combined", "finetune", "finetune_mix"]

# Fine-tuning starts from weights that are already good for X-rays, so it takes smaller
# steps than training from ImageNet weights; full-size steps would quickly overfit a few
# hundred target images.
FINETUNE_LR = 1e-5


def run_name(strategy, seed):
    return "source_only" if strategy == "source_only" else f"{strategy}_s{seed}"


def load_data(limit=None):
    """Each dataset and its train/val/test indices (the first `limit` of each, if given)."""
    datasets, splits = {}, {}
    for name in data.DATASETS:
        datasets[name] = data.load_dataset(name)
        splits[name] = {k: v[:limit] for k, v in data.split_by_patient(datasets[name]).items()}
    return datasets, splits


def fit(strategy, seed, target, sources, args, source_model_path):
    """Train one strategy and return the model and its history of validation checks."""
    tgt_train, tgt_val, src_train, src_val = target["train"], target["val"], sources["train"], sources["val"]
    options = dict(seed=seed, workers=args.workers, max_checks=args.max_checks, batch_size=args.batch_size)

    if strategy == "source_only":
        return train.train(train.build_model(seed=0), src_train, src_val, **options)
    if strategy == "target_only":
        return train.train(train.build_model(seed), [tgt_train], [tgt_val], **options)
    if strategy == "combined":
        return train.train(train.build_model(seed), src_train + [tgt_train], [tgt_val], **options)

    start = load_model(source_model_path)
    if strategy == "finetune":
        return train.train(start, [tgt_train], [tgt_val], lr=FINETUNE_LR, **options)
    if strategy == "finetune_mix":
        # Half of each batch from the target sample, the other half from the sources in
        # proportion to their size. A check comes after every pass over the target images.
        sizes = np.array([len(i) for _, i in src_train])
        mix = [0.5] + list(0.5 * sizes / sizes.sum())
        check_every = max(10, int(np.ceil(len(tgt_train[1]) / (args.batch_size * 0.5))))
        return train.train(start, [tgt_train] + src_train, [tgt_val], mix=mix, lr=FINETUNE_LR,
                           check_every=check_every, **options)
    raise ValueError(f"Unknown strategy {strategy!r}, expected one of {STRATEGIES}")


def sample_sources(train_sets, size, seed=0):
    """A random `size` images from the pooled (dataset, indices) pairs, kept as such pairs.

    Images are drawn from the pool as a whole, so each source keeps about its share and the
    mix of hospitals matches the full sources.
    """
    owner = np.concatenate([np.full(len(i), k) for k, (_, i) in enumerate(train_sets)])
    position = np.concatenate([np.arange(len(i)) for _, i in train_sets])
    chosen = np.random.default_rng(seed).permutation(len(owner))[:size]
    return [(d, np.sort(np.asarray(i)[position[chosen][owner[chosen] == k]]))
            for k, (d, i) in enumerate(train_sets)]


def load_model(path):
    net = train.build_model(pretrained=False)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.eval()


def predictions(net, dataset, test, path, workers):
    """Table of labels and predicted probabilities on dataset[test], saved to `path`."""
    probs = model.predict(net, dataset, test, data.DISEASES, num_workers=workers)
    table = pd.DataFrame({"index": test, "patient": dataset.csv["patientid"].to_numpy()[test]})
    for i, disease in enumerate(data.DISEASES):
        table[f"label_{disease}"] = dataset.labels[test, i]
        table[f"prob_{disease}"] = probs[:, i]
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def read_predictions(path):
    return pd.read_csv(path, dtype={"patient": str})  # keep IDs as text: some are too long for numbers


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", default="pc", choices=data.DATASETS, help="dataset playing the new hospital")
    parser.add_argument("--n", type=int, default=1000, help="target images available (training + validation)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="one target sample per seed")
    parser.add_argument("--strategies", nargs="+", default=STRATEGIES, choices=STRATEGIES)
    parser.add_argument("--out", type=Path, help="where to write results (default results/strategies/<target>)")
    parser.add_argument("--source-model", type=Path,
                        help="fine-tune from these source_only weights instead of training source_only here")
    parser.add_argument("--sources", nargs="+", choices=data.DATASETS,
                        help="hospitals source_only trains on (default: every one except the target)")
    parser.add_argument("--source-size", type=int,
                        help="train source_only on a random sample of this many of the sources' pooled training images")
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for target-test confidence intervals")
    parser.add_argument("--workers", type=int, default=4, help="processes loading images")
    parser.add_argument("--limit", type=int, help="use only the first N images of every split (quick checks)")
    parser.add_argument("--max-checks", type=int, default=100, help="most validation checks per training run")
    parser.add_argument("--batch-size", type=int, default=train.BATCH_SIZE,
                        help="images per training batch (smaller for quick checks on a laptop)")
    args = parser.parse_args()
    out = args.out or Path("results/strategies") / args.target

    datasets, splits = load_data(args.limit)
    target_ds = datasets[args.target]
    source_names = args.sources or [d for d in data.DATASETS if d != args.target]
    if args.target in source_names:
        parser.error("the target can't also be a source")
    sources = {
        "train": [(datasets[s], splits[s]["train"]) for s in source_names],
        "val": [(datasets[s], splits[s]["val"]) for s in source_names],
    }
    if args.source_size:
        sources["train"] = sample_sources(sources["train"], args.source_size)
    counts = ", ".join(f"{s} {len(i)}" for s, (_, i) in zip(source_names, sources["train"]))
    print(f"target {args.target}, source training images: {counts}")

    # source_only first: both fine-tuning strategies start from it
    order = sorted(args.strategies, key=lambda s: s != "source_only")
    if args.source_model:
        if "source_only" in order:
            parser.error("--source-model replaces training source_only, so leave it out of --strategies")
        source_model_path = args.source_model
    else:
        needs_source = {"finetune", "finetune_mix"} & set(order)
        if needs_source and "source_only" not in order:
            order.insert(0, "source_only")
        source_model_path = out / "models" / "source_only.pt"

    runs = []
    for strategy in order:
        for seed in ([0] if strategy == "source_only" else args.seeds):
            name = run_name(strategy, seed)
            runs.append((name, strategy, seed))
            model_path = out / "models" / f"{name}.pt"
            if model_path.exists():
                net = None  # trained earlier; loaded below only if predictions are missing
            else:
                sample = data.split_sample(target_ds, data.sample_target(splits[args.target]["train"], args.n, seed), seed=seed)
                target = {"train": (target_ds, sample["train"]), "val": (target_ds, sample["val"])}
                uses = "sources only" if strategy == "source_only" else \
                    f"target sample: {len(sample['train'])} train, {len(sample['val'])} val"
                print(f"\n{name}: training ({uses})")
                net, history = fit(strategy, seed, target, sources, args, source_model_path)
                model_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(net.state_dict(), model_path)
                (out / "history").mkdir(parents=True, exist_ok=True)
                history.to_csv(out / "history" / f"{name}.csv", index=False)

            for test_name in data.DATASETS:
                path = out / "predictions" / f"{name}_on_{test_name}.csv"
                if not path.exists():
                    net = net or load_model(model_path)
                    predictions(net, datasets[test_name], splits[test_name]["test"], path, args.workers)
            print(f"{name}: predictions saved")

    # Metrics from the saved predictions; confidence intervals on the target test set only
    tables = []
    for name, strategy, seed in runs:
        for test_name in data.DATASETS:
            table = read_predictions(out / "predictions" / f"{name}_on_{test_name}.csv")
            if test_name == args.target:
                result = score(table, args.n_boot)
            else:
                labels = table[[f"label_{d}" for d in data.DISEASES]].to_numpy()
                probs = table[[f"prob_{d}" for d in data.DISEASES]].to_numpy()
                result = metrics.evaluate(labels, probs, data.DISEASES)
            result.insert(0, "strategy", strategy)
            result.insert(1, "seed", np.nan if strategy == "source_only" else seed)
            result.insert(2, "test", test_name)
            result.insert(3, "is_target", test_name == args.target)
            tables.append(result)

    results = pd.concat(tables, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "metrics.csv", index=False)

    on_target = results[results["is_target"]]
    print(f"\nAUROC on the {args.target} test set (mean over seeds)")
    print(on_target.pivot_table(index="strategy", columns="disease", values="auroc", sort=False).round(3).to_string())
    print(f"\nWrote {out / 'metrics.csv'}")


if __name__ == "__main__":
    main()
