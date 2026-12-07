# camelyon-ssl

Medical Informatics course project: **Self-Supervised Pretraining for Cross-Hospital Generalization in Histopathology: A Domain Shift Study on Camelyon17-WILDS**

Team: Shams Hussein Jawad Nasrullah, Mohamed Ayham Jelassi

## Setups (ResNet-50, 3 seeds, 100% and 10% labels)
| Setup | Description | Owner |
|---|---|---|
| (a) | Supervised training from scratch | Shams |
| (b) | SSL pretraining (SimCLR / MoCo v2) + fine-tuning | Mohamed |
| (c) | (b) + unlabeled images from the unseen hospital | Mohamed |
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
data/splits/    shared subset indices (train_subset_idx_seed0.npy) - commit these
src/data.py     shared: download, subset, transforms, loaders
src/models.py   shared: ResNet-50 builder
src/evaluate.py shared: AUROC, accuracy, ECE, performance drop
results/        one CSV row per run
```

## Getting started
```bash
pip install -r requirements.txt
python src/data.py   # downloads ~10 GB, creates the subset + stats
```
Then copy `step1_outputs/train_subset_idx_seed0.npy` into `data/splits/` and commit it.

## Rules
- Dataset, checkpoints and logs are NOT committed (see .gitignore).
- Work on your own branch (`setup-a`, `ssl`), merge to `main` once it runs.
- Shared files (`data.py`, `models.py`, `evaluate.py`) change only after both agree.
