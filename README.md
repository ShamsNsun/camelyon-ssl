# camelyon-ssl

Medical Informatics course project: **Self-Supervised Pretraining for Cross-Hospital Generalization in Histopathology: A Domain Shift Study on Camelyon17-WILDS**

Team: Shams Hussein Jawad Nasrullah, Mohamed Ayham Jelassi

## Setups (ResNet-50, 3 seeds, 100% and 10% labels)
| Setup | Description | Owner |
|---|---|---|
| (a) | Supervised training from scratch | Shams |
| (b) | SSL pretraining (SimCLR / MoCo v2) + fine-tuning | Ayham |
| (c) | (b) + unlabeled images from the unseen hospital | Ayham |
| (d) | ImageNet-pretrained reference | TBD |

## Data splits (Camelyon17-WILDS official)
| Split | Hospitals | Use |
|---|---|---|
| `train` | 0, 3, 4 | training (fixed ~100k stratified subset) |
| `id_val` | 0, 3, 4 | in-distribution test - never used for tuning |
| `val` | 1 | hyperparameter tuning / model selection |
| `test` | 2 | unseen-hospital test |

## Repo layout
```
configs/        one config per run (setup, label %, seed, lr, epochs)
data/splits/    subset indices + splits_info.json (made by src/data.py)
src/data.py     shared: download, subset, transforms, loaders
src/models.py   shared: ResNet-50 builder
src/evaluate.py shared: AUROC, accuracy, ECE, performance drop
results/        one CSV row per run
```

## Getting started
```bash
pip install -r requirements.txt
python src/data.py --root <data dir>   # downloads ~10 GB, writes data/splits/ (indices, stats, fingerprints)
python src/train_supervised.py --root <data dir> --label_frac 1.0 --seed 0
```

## Rules
- Dataset, checkpoints and logs are NOT committed (see .gitignore).
- Work on your own branch (`setup-a`, `ssl`), merge to `main` once it runs.
- Shared files (`data.py`, `models.py`, `evaluate.py`) change only after both agree.
## Data splits created (Colab, seed 0)
Run `python src/data.py --root <data dir>` - it regenerates the same files. Check your fingerprints match:

| File | Images | MD5 of indices |
|---|---|---|
| train_subset_100pct_seed0.npy | 99,996 (16,666 per hospital x label) | `d87c778faade297a26820a2ee35362e8` |
| train_subset_10pct_seed0.npy | 9,996 | `ca3d5e03f2060934bb20c5aa495dd291` |

Normalization (from the 100% subset): mean `[0.7403, 0.5899, 0.7146]`, std `[0.1807, 0.2159, 0.1722]`

## Setup (a) run settings
ResNet-50 from scratch, SGD (momentum 0.9, Nesterov), lr 0.01 one-cycle, weight decay 1e-4, batch 128, flips only, AMP.
- 100% labels: 10 epochs (~7,800 steps)
- 10% labels: 30 epochs (~2,300 steps) - more epochs so the small set still gets enough updates
- Best epoch chosen by AUROC on `val` (hospital 1); then tested once on `id_val` and `test` (hospital 2)
- Seeds 0, 1, 2. Results: `results/results.csv`
