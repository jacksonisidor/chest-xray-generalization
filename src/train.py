"""Training code shared by every strategy: the model, the loss, and the training loop.

The choices behind it are in docs/decisions/training.md. The strategies themselves (which
data to train on, and in what order) live in the experiment scripts.
"""
import copy
import time

import numpy as np
import pandas as pd
import torch
import torchvision
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

from src.data import DISEASES
from src.model import device

# Starting settings. These follow torchxrayvision's own training script, except the learning
# rate: it trained from random weights with 1e-3, and we start from ImageNet weights, which
# usually calls for a smaller step.
LR = 1e-4
WEIGHT_DECAY = 1e-5
BATCH_SIZE = 64

# Random rotations, shifts, and zooms, the same amounts torchxrayvision trained with. Areas
# moved into view are filled with 0, which is mid-gray in torchxrayvision's pixel scale
# (-1024 to 1024), the same gray the images are padded with.
AUGMENT = torchvision.transforms.RandomAffine(
    degrees=45, translate=(0.15, 0.15), scale=(0.85, 1.15),
    interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
)

# ImageNet models expect color images normalized with these per-channel values
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ImageNetDenseNet(nn.Module):
    """DenseNet121 pretrained on ImageNet, with one output per disease.

    Takes images the way torchxrayvision makes them (1 channel, pixel values from -1024 to
    1024) and converts them to what an ImageNet model expects: values from 0 to 1, copied
    into 3 color channels, then normalized. Outputs are logits; apply a sigmoid for
    probabilities. `pathologies` names the outputs, so src.model.predict() works on it.
    """

    def __init__(self, diseases=DISEASES, pretrained=True):
        super().__init__()
        weights = torchvision.models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = torchvision.models.densenet121(weights=weights)
        self.net.classifier = nn.Linear(self.net.classifier.in_features, len(diseases))
        self.pathologies = list(diseases)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x + 1024) / 2048
        x = x.expand(-1, 3, -1, -1)
        return self.net((x - self.mean) / self.std)


def build_model(seed=0, pretrained=True):
    """A fresh ImageNet DenseNet121 with one output per disease in DISEASES.

    The seed sets the random starting weights of the new output layer, so the same seed
    gives every strategy the same starting model.
    """
    torch.manual_seed(seed)
    return ImageNetDenseNet(DISEASES, pretrained=pretrained)


def masked_loss(logits, labels):
    """Binary cross-entropy averaged over the known labels only.

    labels holds 1, 0, or NaN (unknown). Unknown labels add nothing to the loss. Returns the
    sum of the losses and the number of known labels, so averages can be pooled exactly
    across batches; divide one by the other for the mean.
    """
    known = ~torch.isnan(labels)
    losses = nn.functional.binary_cross_entropy_with_logits(
        logits.float(), torch.nan_to_num(labels), reduction="none")
    return (losses * known).sum(), known.sum()


class _Images(Dataset):
    """dataset[indices] as plain image and label tensors, optionally augmented."""

    def __init__(self, dataset, indices, augment=None):
        self.dataset = dataset
        self.indices = np.asarray(indices)
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        sample = self.dataset[int(self.indices[i])]
        img = torch.as_tensor(sample["img"], dtype=torch.float32)
        if self.augment is not None:
            img = self.augment(img)
        return {"img": img, "lab": torch.as_tensor(sample["lab"], dtype=torch.float32)}


@torch.no_grad()
def validation_loss(model, sets, batch_size=BATCH_SIZE, workers=4):
    """Mean masked loss over every image in `sets`, a list of (dataset, indices) pairs."""
    dev = next(model.parameters()).device
    model.eval()
    loader = DataLoader(ConcatDataset([_Images(d, i) for d, i in sets]),
                        batch_size=batch_size, num_workers=workers)
    total, count = 0.0, 0
    for batch in loader:
        loss_sum, n = masked_loss(model(batch["img"].to(dev)), batch["lab"].to(dev))
        total += loss_sum.item()
        count += n.item()
    return total / count


def train(model, train_sets, val_sets, mix=None, lr=LR, batch_size=BATCH_SIZE, augment=AUGMENT,
          check_every=None, patience=5, max_checks=100, seed=0, workers=4, log=print):
    """Train `model`, keep the weights with the lowest validation loss, and return them.

    train_sets: list of (dataset, indices) pairs to train on together.
    val_sets:   list of (dataset, indices) pairs; validation loss is over all of them.
    mix:        share of each batch that comes from each training set, e.g. [0.5, 0.5].
                None pools them, so each set contributes in proportion to its size.

    Images are drawn at random with replacement, which is what lets a small target set
    take a fixed share of every batch next to a large source set.

    Validation loss is checked before training and then every `check_every` steps (by
    default, about one pass over the training images). Training stops after `patience`
    checks without improvement, or after `max_checks` checks (not counting the one before
    training). A check whose loss is NaN, from training gone wrong, counts as no
    improvement. Checking before training
    means fine-tuning can't end up worse on validation than the model it started from.

    Returns the model with its best weights loaded, and a table of the checks.
    """
    sizes = np.array([len(indices) for _, indices in train_sets])
    mix = sizes / sizes.sum() if mix is None else np.asarray(mix, dtype=float)
    if len(mix) != len(train_sets) or not np.isclose(mix.sum(), 1):
        raise ValueError("mix needs one share per training set, adding up to 1")
    if check_every is None:
        check_every = max(10, int(np.ceil(sizes.sum() / batch_size)))

    # Each image's chance of being drawn is its set's share, spread over the set's images
    weights = np.concatenate([np.full(n, share / n) for n, share in zip(sizes, mix)])
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double), num_samples=max_checks * check_every * batch_size,
        replacement=True, generator=torch.Generator().manual_seed(seed))
    loader = DataLoader(ConcatDataset([_Images(d, i, augment) for d, i in train_sets]),
                        batch_size=batch_size, sampler=sampler, num_workers=workers, drop_last=True)

    dev = device()
    model = model.to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY, amsgrad=True)
    # Half-precision math on NVIDIA GPUs, for speed; full precision elsewhere
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start = time.time()
    history = []

    def check(step, train_loss):
        val = validation_loss(model, val_sets, batch_size, workers)
        history.append({"step": step, "train_loss": train_loss, "val_loss": val,
                        "minutes": (time.time() - start) / 60})
        log(f"step {step}: train loss {train_loss:.4f}, validation loss {val:.4f}")
        return val

    best_loss = check(0, np.nan)
    best_weights = copy.deepcopy(model.state_dict())
    bad_checks = 0
    running, running_count = 0.0, 0

    model.train()
    for step, batch in enumerate(loader, start=1):
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            logits = model(batch["img"].to(dev))
        loss_sum, n = masked_loss(logits, batch["lab"].to(dev))
        if n == 0:
            continue  # every label in this batch is unknown
        optimizer.zero_grad()
        scaler.scale(loss_sum / n).backward()
        scaler.step(optimizer)
        scaler.update()
        running += loss_sum.item()
        running_count += n.item()

        if step % check_every == 0:
            val = check(step, running / max(running_count, 1))
            running, running_count = 0.0, 0
            model.train()
            if val < best_loss:
                best_loss, bad_checks = val, 0
                best_weights = copy.deepcopy(model.state_dict())
            else:
                bad_checks += 1
                if bad_checks >= patience:
                    log(f"stopping: no improvement in {patience} checks")
                    break

    model.load_state_dict(best_weights)
    model.eval()
    return model, pd.DataFrame(history)
