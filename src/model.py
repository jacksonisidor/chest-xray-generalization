"""Pretrained chest X-ray models from torchxrayvision, with predictions in our disease order.

Each model was trained by torchxrayvision on one hospital's data, using its own random
train/test split rather than ours. So when a model is tested on its own hospital, some of
our test images may have been in its training data, and the score may be too optimistic.
Testing on the other hospitals isn't affected.
"""
import numpy as np
import torch
import torchxrayvision as xrv
from torch.utils.data import DataLoader, Subset

# Models trained on a single hospital each. torchxrayvision's "all" model is left out on
# purpose: it was trained on all three of our datasets.
WEIGHTS = {
    "nih": "densenet121-res224-nih",
    "chex": "densenet121-res224-chex",
    "pc": "densenet121-res224-pc",
}


def device():
    """The fastest available device: an NVIDIA GPU, Apple's GPU, or the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_pretrained(site):
    """torchxrayvision's DenseNet trained only on `site` ("nih", "chex", or "pc").

    By default these models rescale each output so that a preset threshold lands at 0.5,
    so the outputs aren't probabilities. We turn that off, and predict() converts the raw
    outputs to probabilities instead.
    """
    if site not in WEIGHTS:
        raise ValueError(f"Unknown site {site!r}, expected one of {list(WEIGHTS)}")
    model = xrv.models.DenseNet(weights=WEIGHTS[site])
    model.op_threshs = None
    return model.eval()


@torch.no_grad()
def predict(model, dataset, indices, diseases, batch_size=64, num_workers=4):
    """Predicted probability of each disease for the images dataset[indices].

    Returns an (n_images, n_diseases) array in the same row order as dataset.labels[indices]
    and the same column order as `diseases`. Outputs are picked by disease name, since each
    model has its own set and order of outputs.
    """
    pathologies = list(model.pathologies)
    missing = [d for d in diseases if d not in pathologies]
    if missing:
        raise ValueError(f"Model has no output for {missing}")
    columns = [pathologies.index(d) for d in diseases]

    dev = device()
    model = model.to(dev).eval()
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, num_workers=num_workers)
    probs = [torch.sigmoid(model(batch["img"].to(dev))[:, columns]).cpu().numpy() for batch in loader]
    return np.concatenate(probs) if probs else np.empty((0, len(diseases)), dtype=np.float32)
