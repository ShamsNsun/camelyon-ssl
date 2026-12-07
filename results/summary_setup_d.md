# Setup (d) results: ImageNet-pretrained ResNet-50

Same splits, code, epochs and model selection as setup (a); only `--pretrained` differs.
3 seeds per label fraction, mean ± std. ID = `id_val` (hospitals 0, 3, 4), OOD = `test` (hospital 2).

| labels   | id_auroc      | ood_auroc     | auroc_drop    | id_acc        | ood_acc       | acc_drop      | id_ece        | ood_ece       | best_epoch   |
|:---------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:-------------|
| 100%     | 0.999 ± 0.000 | 0.915 ± 0.042 | 0.084 ± 0.042 | 0.988 ± 0.003 | 0.831 ± 0.041 | 0.157 ± 0.044 | 0.003 ± 0.001 | 0.116 ± 0.066 | 4.7 ± 4.6    |
| 10%      | 0.997 ± 0.000 | 0.946 ± 0.012 | 0.051 ± 0.012 | 0.979 ± 0.002 | 0.852 ± 0.038 | 0.127 ± 0.039 | 0.011 ± 0.002 | 0.101 ± 0.036 | 13.3 ± 5.0   |

## Setup (a) vs (d)

| labels   | metric     | (a) scratch   | (d) ImageNet   |   difference (d−a) |   Welch p (n=3) |
|:---------|:-----------|:--------------|:---------------|-------------------:|----------------:|
| 100%     | ood_auroc  | 0.766 ± 0.068 | 0.915 ± 0.042  |              0.149 |           0.042 |
| 100%     | auroc_drop | 0.227 ± 0.073 | 0.084 ± 0.042  |             -0.143 |           0.057 |
| 100%     | ood_ece    | 0.220 ± 0.068 | 0.116 ± 0.066  |             -0.104 |           0.13  |
| 10%      | ood_auroc  | 0.794 ± 0.030 | 0.946 ± 0.012  |              0.152 |           0.006 |
| 10%      | auroc_drop | 0.194 ± 0.026 | 0.051 ± 0.012  |             -0.143 |           0.004 |
| 10%      | ood_ece    | 0.188 ± 0.004 | 0.101 ± 0.036  |             -0.087 |           0.052 |

Welch t-test on 3 vs 3 runs: low power, treat p-values as indicative only.

## Notes
- Seed 0 runs ran on a T4 runtime that later crashed; seeds 1-2 ran on an L4. Same code and data (fingerprints match).
- Normalization uses our dataset's mean/std, not ImageNet's, for both (a) and (d), so the only difference is the initial weights.
