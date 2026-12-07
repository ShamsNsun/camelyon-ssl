"""
Shared data module for Camelyon17-WILDS (used by ALL setups a-d).

Run once as a script to create the shared splits:
    python src/data.py --root /content/data

This will:
  1. Download Camelyon17-WILDS (labeled, ~10 GB) if needed
  2. Print image counts per split / hospital / label
  3. Build a fixed ~100k training subset, stratified by hospital AND label
  4. Build the 10% label subset (stratified, taken from the 100k subset)
  5. Save both index files + normalization stats into data/splits/
  6. Print an MD5 fingerprint of each index file so teammates can check
     they have the exact same images
  7. Save a grid of patches per hospital (shows the staining shift)

Splits (official WILDS):
  train  : hospitals 0, 3, 4  -> training (we use the 100k subset)
  id_val : hospitals 0, 3, 4  -> in-distribution TEST. Never use for tuning.
  val    : hospital 1         -> tuning / model selection
  test   : hospital 2         -> unseen-hospital TEST
"""

import os
import json
import hashlib
import argparse

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T

SPLITS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "splits")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_dataset(root):
    from wilds import get_dataset
    return get_dataset(dataset="camelyon17", root_dir=root, download=True)


def metadata_frame(dataset):
    """One row per image: global index, hospital, slide, label, split name."""
    meta = dataset.metadata_array.numpy()
    inv_split = {v: k for k, v in dataset.split_dict.items()}
    return pd.DataFrame({
        "idx": np.arange(len(dataset)),
        "hospital": meta[:, 0],
        "slide": meta[:, 1],
        "y": dataset.y_array.numpy(),
        "split": pd.Series(np.asarray(dataset.split_array)).map(inv_split).values,
    })


def indices_md5(idx):
    return hashlib.md5(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Subsets
# ---------------------------------------------------------------------------
def stratified_sample(df, n_total, rng):
    """Take ~n_total rows, the same number from each (hospital, label) group."""
    groups = df.groupby(["hospital", "y"])
    per_group = n_total // groups.ngroups
    chosen = []
    for _, g in groups:
        k = min(per_group, len(g))
        chosen.append(rng.choice(g.idx.values, size=k, replace=False))
    return np.sort(np.concatenate(chosen))


def compute_norm_stats(dataset, idx, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    sample = rng.choice(idx, size=min(n, len(idx)), replace=False)
    to_tensor = T.ToTensor()
    pix = torch.stack([to_tensor(dataset[int(i)][0]) for i in sample])
    return pix.mean(dim=(0, 2, 3)).tolist(), pix.std(dim=(0, 2, 3)).tolist()


def make_splits(dataset, size=100_000, low_frac=0.10, seed=0, out_dir=SPLITS_DIR):
    os.makedirs(out_dir, exist_ok=True)
    df = metadata_frame(dataset)
    rng = np.random.default_rng(seed)

    train_df = df[df.split == "train"]
    full_idx = stratified_sample(train_df, size, rng)
    low_idx = stratified_sample(df.loc[full_idx], int(len(full_idx) * low_frac), rng)

    np.save(os.path.join(out_dir, f"train_subset_100pct_seed{seed}.npy"), full_idx)
    np.save(os.path.join(out_dir, f"train_subset_10pct_seed{seed}.npy"), low_idx)

    mean, std = compute_norm_stats(dataset, full_idx, seed=seed)
    info = {
        "seed": seed,
        "n_100pct": int(len(full_idx)), "md5_100pct": indices_md5(full_idx),
        "n_10pct": int(len(low_idx)), "md5_10pct": indices_md5(low_idx),
        "mean": mean, "std": std,
    }
    with open(os.path.join(out_dir, "splits_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    return df, full_idx, low_idx, info


# ---------------------------------------------------------------------------
# Loaders (imported by the training scripts)
# ---------------------------------------------------------------------------
def get_transforms(mean, std):
    # Tissue has no "up" direction, so flips are safe augmentations.
    train_tf = T.Compose([
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.ToTensor(), T.Normalize(mean, std),
    ])
    eval_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    return train_tf, eval_tf


def build_loaders(dataset, label_frac=1.0, batch_size=128, num_workers=2,
                  splits_dir=SPLITS_DIR, split_seed=0, eval_limit=None):
    """Returns dict of DataLoaders: train, val (hospital 1), id (id_val), ood (test)."""
    from wilds.datasets.wilds_dataset import WILDSSubset

    tag = "100pct" if label_frac >= 1.0 else "10pct"
    train_idx = np.load(os.path.join(splits_dir, f"train_subset_{tag}_seed{split_seed}.npy"))
    with open(os.path.join(splits_dir, "splits_info.json")) as f:
        info = json.load(f)
    train_tf, eval_tf = get_transforms(info["mean"], info["std"])

    def eval_subset(split):
        sub = dataset.get_subset(split, transform=eval_tf)
        if eval_limit:  # only for quick smoke tests
            rng = np.random.default_rng(0)
            keep = rng.choice(sub.indices, size=min(eval_limit, len(sub.indices)), replace=False)
            sub = WILDSSubset(dataset, np.sort(keep), eval_tf)
        return sub

    sets = {
        "train": WILDSSubset(dataset, train_idx, train_tf),
        "val": eval_subset("val"),
        "id": eval_subset("id_val"),
        "ood": eval_subset("test"),
    }
    loaders = {}
    for name, ds in sets.items():
        is_train = name == "train"
        loaders[name] = torch.utils.data.DataLoader(
            ds, batch_size=batch_size if is_train else batch_size * 2,
            shuffle=is_train, drop_last=is_train, num_workers=num_workers,
            pin_memory=True, persistent_workers=num_workers > 0,
        )
    return loaders


# ---------------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------------
def save_grid(dataset, df, path, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(5, 8, figsize=(12, 8))
    for h in range(5):
        idxs = rng.choice(df[df.hospital == h].idx.values, 8, replace=False)
        for j, i in enumerate(idxs):
            x, y, _ = dataset[int(i)]
            axes[h, j].imshow(x)
            axes[h, j].axis("off")
            axes[h, j].set_title(f"H{h} y={int(y)}", fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--size", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args()

    dataset = load_dataset(args.root)
    df, full_idx, low_idx, info = make_splits(dataset, size=args.size, seed=args.seed)

    table = df.groupby(["split", "hospital", "y"]).size().unstack("y", fill_value=0)
    table.columns = ["normal (0)", "tumor (1)"]
    print("\nImages per split / hospital / label:\n", table)
    print("\n100% subset per (hospital, label):\n",
          df.loc[full_idx].groupby(["hospital", "y"]).size().unstack())
    print("\nSplit info:", json.dumps(info, indent=2))

    os.makedirs(args.figures, exist_ok=True)
    save_grid(dataset, df, os.path.join(args.figures, "patches_by_hospital.png"), args.seed)
    print(f"\nSaved {args.figures}/patches_by_hospital.png")
    print("Data setup done.")
