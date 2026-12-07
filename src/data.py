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

import os  # file paths and folders
import json  # saving/loading small settings files
import hashlib  # MD5 fingerprints of the index files
import argparse  # reading command-line options like --root

import numpy as np  # arrays and random sampling
import pandas as pd  # tables (one row per image) for grouping and counting
import torch  # tensors and the DataLoader
import torchvision.transforms as T  # image transforms: flips, to-tensor, normalization

# Folder where the shared split files are saved: <repo>/data/splits
SPLITS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "splits")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_dataset(root):
    from wilds import get_dataset  # WILDS package provides the official Camelyon17 dataset
    # Download (only the first time) and open the dataset stored under `root`
    return get_dataset(dataset="camelyon17", root_dir=root, download=True)


def metadata_frame(dataset):
    """One row per image: global index, hospital, slide, label, split name."""
    meta = dataset.metadata_array.numpy()  # metadata columns are [hospital, slide, label]
    inv_split = {v: k for k, v in dataset.split_dict.items()}  # map split number -> name, e.g. 0 -> "train"
    return pd.DataFrame({
        "idx": np.arange(len(dataset)),  # position of the image in the full dataset
        "hospital": meta[:, 0],  # which hospital (0-4) the patch came from
        "slide": meta[:, 1],  # which whole-slide image it was cut from
        "y": dataset.y_array.numpy(),  # label: 0 = normal, 1 = tumor
        "split": pd.Series(np.asarray(dataset.split_array)).map(inv_split).values,  # split name
    })


def indices_md5(idx):
    # Fingerprint of a list of image indices: identical lists always give the identical code
    return hashlib.md5(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Subsets
# ---------------------------------------------------------------------------
def stratified_sample(df, n_total, rng):
    """Take ~n_total rows, the same number from each (hospital, label) group."""
    groups = df.groupby(["hospital", "y"])  # e.g. (hospital 0, normal), (hospital 0, tumor), ...
    per_group = n_total // groups.ngroups  # equal share for every group (6 groups -> 16,666 each)
    chosen = []  # collects the sampled indices of each group
    for _, g in groups:  # go through the groups one by one
        k = min(per_group, len(g))  # can't take more images than the group has
        chosen.append(rng.choice(g.idx.values, size=k, replace=False))  # random pick, no duplicates
    return np.sort(np.concatenate(chosen))  # merge all groups and sort (sorting makes the file stable)


def compute_norm_stats(dataset, idx, n=5000, seed=0):
    rng = np.random.default_rng(seed)  # seeded random generator -> same sample every time
    sample = rng.choice(idx, size=min(n, len(idx)), replace=False)  # 5,000 random training images
    to_tensor = T.ToTensor()  # converts an image to a tensor with values in [0, 1]
    pix = torch.stack([to_tensor(dataset[int(i)][0]) for i in sample])  # shape (5000, 3, 96, 96)
    # Average and spread of each color channel (R, G, B) over all sampled pixels
    return pix.mean(dim=(0, 2, 3)).tolist(), pix.std(dim=(0, 2, 3)).tolist()


def make_splits(dataset, size=100_000, low_frac=0.10, seed=0, out_dir=SPLITS_DIR):
    os.makedirs(out_dir, exist_ok=True)  # create data/splits if it doesn't exist
    df = metadata_frame(dataset)  # table with one row per image
    rng = np.random.default_rng(seed)  # one seeded generator for all sampling -> reproducible

    train_df = df[df.split == "train"]  # only images from the official training split (hospitals 0, 3, 4)
    full_idx = stratified_sample(train_df, size, rng)  # ~100k balanced training images (the 100% set)
    # The 10% set is drawn FROM the 100% set, also balanced, so it is a true subset
    low_idx = stratified_sample(df.loc[full_idx], int(len(full_idx) * low_frac), rng)

    # Save both index lists so every teammate trains on exactly the same images
    np.save(os.path.join(out_dir, f"train_subset_100pct_seed{seed}.npy"), full_idx)
    np.save(os.path.join(out_dir, f"train_subset_10pct_seed{seed}.npy"), low_idx)

    # Normalization statistics come from training images only (never the test hospital: no leakage)
    mean, std = compute_norm_stats(dataset, full_idx, seed=seed)
    info = {  # everything another teammate needs to check and reuse the splits
        "seed": seed,
        "n_100pct": int(len(full_idx)), "md5_100pct": indices_md5(full_idx),
        "n_10pct": int(len(low_idx)), "md5_10pct": indices_md5(low_idx),
        "mean": mean, "std": std,
    }
    with open(os.path.join(out_dir, "splits_info.json"), "w") as f:  # write it to splits_info.json
        json.dump(info, f, indent=2)
    return df, full_idx, low_idx, info


# ---------------------------------------------------------------------------
# Loaders (imported by the training scripts)
# ---------------------------------------------------------------------------
def get_transforms(mean, std):
    # Tissue has no "up" direction, so flips are safe augmentations.
    train_tf = T.Compose([  # applied to training images, in this order:
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),  # random left-right and up-down flips
        T.ToTensor(), T.Normalize(mean, std),  # to tensor, then (pixel - mean) / std per channel
    ])
    eval_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])  # test images: no random changes
    return train_tf, eval_tf


def build_loaders(dataset, label_frac=1.0, batch_size=128, num_workers=2,
                  splits_dir=SPLITS_DIR, split_seed=0, eval_limit=None):
    """Returns dict of DataLoaders: train, val (hospital 1), id (id_val), ood (test)."""
    from wilds.datasets.wilds_dataset import WILDSSubset  # a view on chosen images of the dataset

    tag = "100pct" if label_frac >= 1.0 else "10pct"  # which index file to use
    train_idx = np.load(os.path.join(splits_dir, f"train_subset_{tag}_seed{split_seed}.npy"))  # load it
    with open(os.path.join(splits_dir, "splits_info.json")) as f:  # load the saved mean/std
        info = json.load(f)
    train_tf, eval_tf = get_transforms(info["mean"], info["std"])  # build the transforms

    def eval_subset(split):
        sub = dataset.get_subset(split, transform=eval_tf)  # whole official split, test-time transform
        if eval_limit:  # only for quick smoke tests
            rng = np.random.default_rng(0)  # fixed seed so the small sample is always the same
            # keep a random sample of `eval_limit` images to make evaluation fast
            keep = rng.choice(sub.indices, size=min(eval_limit, len(sub.indices)), replace=False)
            sub = WILDSSubset(dataset, np.sort(keep), eval_tf)
        return sub

    sets = {
        "train": WILDSSubset(dataset, train_idx, train_tf),  # our fixed training subset, with flips
        "val": eval_subset("val"),  # hospital 1: used ONLY to pick the best epoch
        "id": eval_subset("id_val"),  # held-out images from training hospitals: in-distribution test
        "ood": eval_subset("test"),  # hospital 2: the unseen-hospital test
    }
    loaders = {}  # one DataLoader per split
    for name, ds in sets.items():
        is_train = name == "train"
        loaders[name] = torch.utils.data.DataLoader(
            ds, batch_size=batch_size if is_train else batch_size * 2,  # bigger batches for eval (no gradients)
            shuffle=is_train, drop_last=is_train,  # shuffle training order; drop a last incomplete batch
            num_workers=num_workers,  # background processes that read images from disk
            pin_memory=True, persistent_workers=num_workers > 0,  # faster CPU->GPU copies, keep workers alive
        )
    return loaders


# ---------------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------------
def save_grid(dataset, df, path, seed=0):
    import matplotlib
    matplotlib.use("Agg")  # draw to a file, no screen needed
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)  # seeded -> same patches every time
    fig, axes = plt.subplots(5, 8, figsize=(12, 8))  # 5 rows (one per hospital) x 8 patches
    for h in range(5):  # each hospital
        idxs = rng.choice(df[df.hospital == h].idx.values, 8, replace=False)  # 8 random patches from it
        for j, i in enumerate(idxs):
            x, y, _ = dataset[int(i)]  # image and its label
            axes[h, j].imshow(x)  # draw the patch
            axes[h, j].axis("off")  # hide axis ticks
            axes[h, j].set_title(f"H{h} y={int(y)}", fontsize=7)  # caption: hospital and label
    plt.tight_layout()  # remove extra white space
    plt.savefig(path, dpi=120)  # save the figure


if __name__ == "__main__":  # this part runs only when the file is run directly (python src/data.py)
    ap = argparse.ArgumentParser()  # read the command-line options
    ap.add_argument("--root", default="data")  # where the dataset is (or will be downloaded)
    ap.add_argument("--size", type=int, default=100_000)  # size of the training subset
    ap.add_argument("--seed", type=int, default=0)  # random seed for the subsets
    ap.add_argument("--figures", default="figures")  # where to save the patch grid
    args = ap.parse_args()

    dataset = load_dataset(args.root)  # download/open the dataset
    df, full_idx, low_idx, info = make_splits(dataset, size=args.size, seed=args.seed)  # make + save splits

    # Count images per split, hospital and label, and print it as a table
    table = df.groupby(["split", "hospital", "y"]).size().unstack("y", fill_value=0)
    table.columns = ["normal (0)", "tumor (1)"]
    print("\nImages per split / hospital / label:\n", table)
    # Show that the 100% subset is balanced across hospitals and labels
    print("\n100% subset per (hospital, label):\n",
          df.loc[full_idx].groupby(["hospital", "y"]).size().unstack())
    print("\nSplit info:", json.dumps(info, indent=2))  # sizes, fingerprints, mean/std

    os.makedirs(args.figures, exist_ok=True)  # make the figures folder
    save_grid(dataset, df, os.path.join(args.figures, "patches_by_hospital.png"), args.seed)  # stain-shift figure
    print(f"\nSaved {args.figures}/patches_by_hospital.png")
    print("Data setup done.")
