"""
Step 1 — Data setup for Camelyon17-WILDS
Project: SSL pretraining for cross-hospital generalization

What this script does (run the parts one at a time the first time):
  1. Downloads Camelyon17-WILDS (labeled version, ~10 GB)
  2. Prints how many images each split / hospital / label has
  3. Builds a fixed ~100k training subset, balanced across hospitals and labels
  4. Saves the subset indices so your partner uses the EXACT same data
  5. Saves a picture grid of patches from each hospital (shows the stain shift)
  6. Checks that the dataloaders work and gives the normalization stats

Install first:
    pip install wilds torch torchvision matplotlib pandas
"""

import os
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
import matplotlib.pyplot as plt
from wilds import get_dataset
from wilds.common.data_loaders import get_train_loader, get_eval_loader

ROOT = "data"                 # where the dataset will be stored
OUT = "step1_outputs"         # where results of this step go
SUBSET_SIZE = 100_000
SEED = 0
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Download
# ---------------------------------------------------------------------------
dataset = get_dataset(dataset="camelyon17", root_dir=ROOT, download=True)

# metadata_array columns are ['hospital', 'slide', 'y']
meta = dataset.metadata_array.numpy()
df = pd.DataFrame({
    "idx": np.arange(len(dataset)),
    "hospital": meta[:, 0],
    "slide": meta[:, 1],
    "y": dataset.y_array.numpy(),
    "split": dataset.split_array,
})
inv_split = {v: k for k, v in dataset.split_dict.items()}
df["split"] = df["split"].map(inv_split)

# ---------------------------------------------------------------------------
# 2. Explore: counts per split x hospital x label
# ---------------------------------------------------------------------------
table = df.groupby(["split", "hospital", "y"]).size().unstack("y", fill_value=0)
table.columns = ["normal (0)", "tumor (1)"]
print("\nImages per split / hospital / label:\n", table)
table.to_csv(f"{OUT}/split_counts.csv")

# ---------------------------------------------------------------------------
# 3. Fixed training subset (~100k), stratified by hospital AND label
#    Only the TRAIN split is reduced. Evaluation splits stay complete.
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
train_df = df[df.split == "train"]
groups = train_df.groupby(["hospital", "y"])
per_group = SUBSET_SIZE // groups.ngroups
chosen = []
for _, g in groups:
    n = min(per_group, len(g))
    chosen.append(rng.choice(g.idx.values, size=n, replace=False))
train_idx = np.sort(np.concatenate(chosen))
np.save(f"{OUT}/train_subset_idx_seed{SEED}.npy", train_idx)
print(f"\nTraining subset: {len(train_idx)} images")
print(df.loc[train_idx].groupby(["hospital", "y"]).size().unstack())

# ---------------------------------------------------------------------------
# 4. Picture grid: 8 patches from each hospital
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(5, 8, figsize=(12, 8))
for h in range(5):
    idxs = rng.choice(df[df.hospital == h].idx.values, 8, replace=False)
    for j, i in enumerate(idxs):
        x, y, _ = dataset[i]
        axes[h, j].imshow(x)
        axes[h, j].axis("off")
        axes[h, j].set_title(f"H{h} y={int(y)}", fontsize=7)
plt.tight_layout()
plt.savefig(f"{OUT}/patches_by_hospital.png", dpi=120)
print(f"\nSaved {OUT}/patches_by_hospital.png")

# ---------------------------------------------------------------------------
# 5. Normalization stats (mean/std per channel) from the training subset
# ---------------------------------------------------------------------------
to_tensor = T.ToTensor()
sample = rng.choice(train_idx, 5000, replace=False)
pix = torch.stack([to_tensor(dataset[i][0]) for i in sample])  # (N,3,96,96)
mean = pix.mean(dim=(0, 2, 3)).tolist()
std = pix.std(dim=(0, 2, 3)).tolist()
print(f"\nTrain mean: {mean}\nTrain std:  {std}")
np.save(f"{OUT}/norm_stats.npy", np.array([mean, std]))

# ---------------------------------------------------------------------------
# 6. Dataloaders — the ones setups (a)-(d) will reuse
# ---------------------------------------------------------------------------
train_tf = T.Compose([
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    T.ToTensor(), T.Normalize(mean, std),
])
eval_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

train_full = dataset.get_subset("train", transform=train_tf)
# keep only our 100k subset (train_full.indices are global indices)
pos = np.where(np.isin(train_full.indices, train_idx))[0]
train_set = torch.utils.data.Subset(train_full, pos)

id_set = dataset.get_subset("id_val", transform=eval_tf)   # training hospitals
val_set = dataset.get_subset("val", transform=eval_tf)     # hospital 1 (tuning)
test_set = dataset.get_subset("test", transform=eval_tf)   # hospital 2 (unseen)

train_loader = torch.utils.data.DataLoader(train_set, batch_size=128, shuffle=True, num_workers=4)
test_loader = get_eval_loader("standard", test_set, batch_size=256, num_workers=4)

x, y, m = next(iter(train_loader))
print(f"\nBatch check: x {tuple(x.shape)}, y {tuple(y.shape)}, metadata {tuple(m.shape)}")
print("Sizes -> train:", len(train_set), "| id_val:", len(id_set),
      "| val:", len(val_set), "| test:", len(test_set))
print("\nStep 1 done.")
