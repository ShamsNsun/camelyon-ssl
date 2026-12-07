# Setup (a) results: supervised ResNet-50 from scratch

3 seeds (0, 1, 2) per label fraction. Values are mean ± standard deviation over seeds.
ID = `id_val` (training hospitals 0, 3, 4). OOD = `test` (unseen hospital 2).
Best epoch is chosen on `val` (hospital 1) only. Raw rows: `results.csv`.

| labels   | id_auroc      | ood_auroc     | auroc_drop    | id_acc        | ood_acc       | acc_drop      | id_ece        | ood_ece       | best_epoch   |
|:---------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:-------------|
| 100%     | 0.993 ± 0.005 | 0.766 ± 0.068 | 0.227 ± 0.073 | 0.963 ± 0.013 | 0.677 ± 0.075 | 0.286 ± 0.088 | 0.006 ± 0.006 | 0.220 ± 0.068 | 2.0 ± 1.0    |
| 10%      | 0.988 ± 0.004 | 0.794 ± 0.030 | 0.194 ± 0.026 | 0.952 ± 0.011 | 0.714 ± 0.017 | 0.238 ± 0.008 | 0.009 ± 0.006 | 0.188 ± 0.004 | 13.0 ± 6.2   |

Drop = ID minus OOD. ECE uses 15 bins.

## Run settings
- 100% labels: 99,996 images, 10 epochs. 10% labels: 9,996 images, 30 epochs.
- SGD (Nesterov, momentum 0.9), peak lr 0.01 one-cycle, weight decay 1e-4, batch 128, flips only, mixed precision.
- Seed 0 / 100% was also started on a free T4 and abandoned; all numbers here come from one L4 run of each configuration.
