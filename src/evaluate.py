"""Shared evaluation: AUROC, accuracy, ECE and the ID -> OOD performance drop.
Every setup must use these functions so the numbers are comparable."""
import numpy as np  # fast array math
import torch  # PyTorch: running the model on the GPU
from sklearn.metrics import roc_auc_score  # standard, well-tested AUROC implementation


@torch.no_grad()  # turn off gradient tracking: we only predict here, so this saves memory and time
def predict(model, loader, device, amp=True):
    """Returns (tumor probabilities, true labels) as numpy arrays."""
    model.eval()  # evaluation mode: BatchNorm uses its stored statistics, nothing is updated
    probs, ys = [], []  # lists that collect the predictions and the true labels of every batch
    use_amp = amp and device.type == "cuda"  # use mixed precision (faster) only when running on a GPU
    for x, y, _ in loader:  # each batch gives images x, labels y, and metadata (hospital etc., unused here)
        x = x.to(device, non_blocking=True)  # move the images to the GPU
        with torch.autocast(device_type=device.type, enabled=use_amp):  # run in float16 where safe
            logits = model(x)  # raw model outputs: one score per class (normal, tumor)
        # softmax turns the 2 scores into probabilities that sum to 1; column 1 = P(tumor)
        probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
        ys.append(y)  # keep the true labels of this batch
    # glue all batches together into two long numpy arrays
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def expected_calibration_error(p, y, n_bins=15):
    """ECE on the predicted class: |accuracy - confidence| averaged over bins."""
    pred = (p >= 0.5).astype(int)  # predicted class: tumor (1) if P(tumor) >= 0.5, else normal (0)
    conf = np.where(pred == 1, p, 1 - p)  # confidence = probability the model gave to the class it chose
    correct = (pred == y).astype(float)  # 1 where the prediction was right, 0 where wrong
    edges = np.linspace(0.0, 1.0, n_bins + 1)  # split confidence 0..1 into 15 equal-width bins
    ece = 0.0  # running total
    for lo, hi in zip(edges[:-1], edges[1:]):  # loop over each bin (lo, hi]
        in_bin = (conf > lo) & (conf <= hi)  # which predictions fall in this bin
        if in_bin.any():  # skip empty bins
            # gap between how confident the model was and how often it was right in this bin,
            # weighted by the fraction of all images that are in the bin
            ece += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(ece)  # 0 = perfectly calibrated; larger = over- or under-confident


def compute_metrics(p, y):
    # AUROC needs both classes present; if only one class exists, it is undefined (NaN)
    auroc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan")
    return {
        "auroc": float(auroc),  # ranking quality: how well tumor patches score above normal ones
        "acc": float(((p >= 0.5).astype(int) == y).mean()),  # fraction correct at threshold 0.5
        "ece": expected_calibration_error(p, y),  # calibration error (see function above)
        "n": int(len(y)),  # number of images evaluated
    }


def evaluate_splits(model, loaders, device, splits=("id", "ood")):
    # For each requested split (e.g. "id" = training hospitals, "ood" = unseen hospital):
    # predict on it, then compute the metrics. Returns {split_name: metrics_dict}.
    return {s: compute_metrics(*predict(model, loaders[s], device)) for s in splits}


def performance_drop(id_m, ood_m):
    """Main metric: how much is lost going from training hospitals to the unseen one."""
    return {
        "auroc_drop": id_m["auroc"] - ood_m["auroc"],  # AUROC on training hospitals minus unseen hospital
        "acc_drop": id_m["acc"] - ood_m["acc"],  # same for accuracy
    }
"""Shared evaluation: AUROC, accuracy, ECE and the ID -> OOD performance drop.
Every setup must use these functions so the numbers are comparable."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score


@torch.no_grad()
def predict(model, loader, device, amp=True):
    """Returns (tumor probabilities, true labels) as numpy arrays."""
    model.eval()
    probs, ys = [], []
    use_amp = amp and device.type == "cuda"
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
        probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def expected_calibration_error(p, y, n_bins=15):
    """ECE on the predicted class: |accuracy - confidence| averaged over bins."""
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(ece)


def compute_metrics(p, y):
    auroc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan")
    return {
        "auroc": float(auroc),
        "acc": float(((p >= 0.5).astype(int) == y).mean()),
        "ece": expected_calibration_error(p, y),
        "n": int(len(y)),
    }


def evaluate_splits(model, loaders, device, splits=("id", "ood")):
    return {s: compute_metrics(*predict(model, loaders[s], device)) for s in splits}


def performance_drop(id_m, ood_m):
    """Main metric: how much is lost going from training hospitals to the unseen one."""
    return {
        "auroc_drop": id_m["auroc"] - ood_m["auroc"],
        "acc_drop": id_m["acc"] - ood_m["acc"],
    }
