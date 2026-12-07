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
