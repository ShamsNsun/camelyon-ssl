# Cross-Hospital Generalization in Histopathology

**Self-Supervised Pretraining for Cross-Hospital Generalization in Histopathology: A Domain Shift Study on Camelyon17-WILDS**

Medical Informatics Course Project  
M.Sc. in Computer Science — Istanbul Technical University

**Authors:** Shams Hussein Jawad Nasrullah and Mohamed Ayham Jelassi

## Overview

Histopathology classifiers can achieve high performance on images from familiar hospitals while struggling to generalize to new clinical environments. Differences in staining procedures, imaging equipment and tissue preparation can introduce distribution shifts that affect model performance.

This project investigates whether self-supervised learning (SSL) can improve cross-hospital generalization in binary tumor classification using the Camelyon17-WILDS dataset.

We compare four training strategies under two labeled-data regimes and three random seeds, conducting 24 classification experiments and six self-supervised pretraining runs.

## Research Questions

- Does self-supervised pretraining reduce the performance drop between source and target hospitals?
- Does incorporating unlabeled target-hospital images during pretraining improve generalization?
- How does reducing labeled training data affect each training strategy?
- How does hospital distribution shift affect model calibration?

## Experimental Design

All experiments use ResNet-50 as the backbone.

| Setup | Method | Pretraining Data | Owner |
|---|---|---|---|
| A | Supervised from scratch | None | Shams |
| B | SimCLR | Source hospitals | Ayham |
| C | SimCLR + Target | Source and unlabeled target hospital | Ayham |
| D | ImageNet transfer learning | ImageNet | Shams |

Each setup is evaluated using:

- 100% and 10% of the selected labeled training subset
- Three random seeds (0, 1, 2)
- Identical downstream training and evaluation protocols
- A shared ResNet-50 architecture
- Fixed training subsets across all experiments

## Dataset

[Camelyon17-WILDS](https://wilds.stanford.edu/) contains 96 × 96 RGB histopathology patches extracted from lymph node tissue across five hospitals.

The objective is binary classification of tumor presence.

### Official Data Splits

| Split | Hospitals | Patches | Purpose |
|---|---|---:|---|
| `train` | 0, 3, 4 | 302,436 | Source training pool |
| `id_val` | 0, 3, 4 | 33,560 | In-distribution evaluation |
| `val` | 1 | 34,904 | Model selection |
| `test` | 2 | 85,054 | Out-of-distribution evaluation |

Hospital 2 labels are never used for training, hyperparameter tuning or checkpoint selection.

Setup C additionally uses a separate collection of unlabeled hospital 2 images with no slide overlap with the labeled evaluation data.

### Training Subsets

A fixed stratified subset was constructed to balance hospitals and tumor classes.

| Label Budget | Training Images | MD5 Fingerprint |
|---|---:|---|
| 100% | 99,996 | `d87c778faade297a26820a2ee35362e8` |
| 10% | 9,996 | `ca3d5e03f2060934bb20c5aa495dd291` |

The 100% subset contains 16,666 patches per hospital and class combination.

The 10% subset is nested within the 100% subset.

The split seed remains fixed at 0 across all experiments, independently of the training seed.

### Normalization

Normalization statistics were estimated from the source training subset.

| Statistic | Red | Green | Blue |
|---|---:|---:|---:|
| Mean | 0.7403 | 0.5899 | 0.7146 |
| Standard deviation | 0.1807 | 0.2159 | 0.1722 |

## Methodology

### Setup A — Supervised Training from Scratch

A randomly initialized ResNet-50 is trained directly on labeled histopathology patches.

This setup serves as the supervised baseline for evaluating the contribution of pretraining.

### Setup B — Self-Supervised Pretraining

SimCLR is used to learn feature representations from source-hospital images through contrastive learning.

Two independently augmented views are generated from each image. The model learns to increase agreement between representations of the same image while distinguishing representations of different images.

Tumor labels are excluded from the contrastive learning objective.

Following pretraining, the projection head is discarded and the pretrained backbone is fine-tuned using labeled source-hospital images.

### Setup C — Self-Supervised Pretraining with Target Exposure

Setup C extends Setup B by incorporating unlabeled images from hospital 2 during self-supervised pretraining.

A total of 33,332 unlabeled target patches were sampled across 90 slides, with no slide overlap with the labeled evaluation data.

This setup investigates whether exposure to the target distribution without access to target labels improves cross-hospital performance.

### Setup D — ImageNet Transfer Learning

A ResNet-50 initialized with pretrained ImageNet weights is fine-tuned on the labeled source-hospital images.

This setup provides a transfer learning reference for comparison with domain-specific self-supervised pretraining.

### Self-Supervised Pretraining Configuration

Setups B and C use the same architecture, augmentation pipeline, optimizer and computational budget.

| Hyperparameter | Value |
|---|---|
| Backbone | ResNet-50 |
| Framework | Lightly |
| Input size | 96 × 96 |
| Feature dimension | 2048 |
| Projection head | 2048 → 512 → 128 |
| Loss | NT-Xent |
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Weight decay | 0.0001 |
| Batch size | 64 |
| Pretraining epochs | 3 |
| Steps per epoch | 1,562 |
| Total optimization steps | 4,686 |
| Seeds | 0, 1, 2 |

### Pretraining Data Comparison

| Property | Setup B | Setup C |
|---|---:|---:|
| Source images available | 99,996 | 99,996 |
| Target images available | 0 | 33,332 |
| Total pretraining pool | 99,996 | 133,328 |
| Samples drawn per epoch | 99,996 | 99,996 |
| Optimization steps per epoch | 1,562 | 1,562 |
| Target labels used | No | No |

Setup C samples from the combined source and target pool without replacement within each epoch.

The optimization budget is matched between both setups. Consequently, Setup C replaces some source-image exposure with target-image exposure during each epoch.

For both SSL setups, each pretrained checkpoint is reused across the two downstream label budgets.

### Supervised Training and Fine-Tuning

All four setups follow a shared downstream training protocol.

All backbone parameters are trainable during fine-tuning.

| Hyperparameter | Value |
|---|---|
| Architecture | ResNet-50 |
| Output classes | 2 |
| Loss | Cross-Entropy |
| Optimizer | SGD |
| Momentum | 0.9 |
| Nesterov | Enabled |
| Maximum learning rate | 0.01 |
| Scheduler | OneCycleLR |
| Weight decay | 0.0001 |
| Batch size | 128 |
| Augmentation | Horizontal and vertical flips |
| Mixed precision | AMP |
| Epochs — 100% labels | 10 |
| Epochs — 10% labels | 30 |
| Seeds | 0, 1, 2 |

The reduced-label regime uses additional epochs to compensate partially for the smaller number of optimization steps per epoch.

The checkpoint with the highest validation AUROC on hospital 1 is selected for final evaluation.

## Evaluation Metrics

| Metric | Description | Preferred Direction |
|---|---|---|
| AUROC | Ability to distinguish tumor and normal patches | Higher |
| Accuracy | Proportion of correctly classified patches | Higher |
| ECE | Expected Calibration Error | Lower |
| AUROC Drop | Difference between ID and OOD AUROC | Lower |
| Accuracy Drop | Difference between ID and OOD accuracy | Lower |

### Generalization Drop

The primary evaluation metric measures the performance difference between in-distribution (ID) and out-of-distribution (OOD) evaluation.

$$
\Delta_{\mathrm{AUROC}} =
\mathrm{AUROC}_{ID} - \mathrm{AUROC}_{OOD}
$$

Similarly, the accuracy drop is defined as:

$$
\Delta_{\mathrm{Acc}} =
\mathrm{Acc}_{ID} - \mathrm{Acc}_{OOD}
$$

A smaller positive drop indicates better preservation of performance across hospitals. Absolute OOD performance is also reported to account for differences in ID performance.

## Results

Results are reported as mean ± sample standard deviation across three random seeds.

### 100% Labeled Data

| Method | ID AUROC ↑ | OOD AUROC ↑ | AUROC Drop ↓ |
|---|---|---|---|
| Supervised Scratch | 0.9926 ± 0.0049 | 0.7658 ± 0.0683 | 0.2268 ± 0.0732 |
| SimCLR | 0.9928 ± 0.0040 | 0.8252 ± 0.0290 | 0.1676 ± 0.0280 |
| SimCLR + Target | 0.9905 ± 0.0058 | 0.8164 ± 0.0748 | 0.1741 ± 0.0805 |
| **ImageNet** | **0.9989 ± 0.0004** | **0.9148 ± 0.0417** | **0.0841 ± 0.0421** |

### 10% Labeled Data

| Method | ID AUROC ↑ | OOD AUROC ↑ | AUROC Drop ↓ |
|---|---|---|---|
| Supervised Scratch | 0.9880 ± 0.0041 | 0.7942 ± 0.0300 | 0.1938 ± 0.0262 |
| SimCLR | 0.9889 ± 0.0060 | 0.7474 ± 0.1241 | 0.2415 ± 0.1228 |
| SimCLR + Target | 0.9924 ± 0.0017 | 0.6740 ± 0.1013 | 0.3185 ± 0.1005 |
| **ImageNet** | **0.9969 ± 0.0005** | **0.9462 ± 0.0120** | **0.0507 ± 0.0124** |

### OOD Accuracy and Calibration

| Method | Labels | OOD Accuracy ↑ | OOD ECE ↓ |
|---|---|---|---|
| Supervised Scratch | 100% | 0.6771 ± 0.0750 | 0.2203 ± 0.0681 |
| SimCLR | 100% | 0.7189 ± 0.0533 | 0.2293 ± 0.0607 |
| SimCLR + Target | 100% | 0.6570 ± 0.0888 | 0.3032 ± 0.0978 |
| **ImageNet** | **100%** | **0.8312 ± 0.0409** | **0.1164 ± 0.0657** |
| Supervised Scratch | 10% | 0.7142 ± 0.0168 | 0.1876 ± 0.0041 |
| SimCLR | 10% | 0.6595 ± 0.1048 | 0.2814 ± 0.1084 |
| SimCLR + Target | 10% | 0.6094 ± 0.0569 | 0.3190 ± 0.0583 |
| **ImageNet** | **10%** | **0.8521 ± 0.0378** | **0.1009 ± 0.0362** |

Complete experimental results are available in [results.csv](results/results.csv).

## Results Analysis

### Cross-Hospital Generalization

![AUROC Drop](figures/fig1_auroc_drop.png)

With the full labeled subset, SimCLR reduced the mean AUROC drop from 0.2268 to 0.1676, representing a relative reduction of approximately 26.1% compared with supervised training from scratch.

This improvement was not maintained under the reduced-label regime.

Error bars represent one sample standard deviation across three random seeds.

### In-Distribution vs Out-of-Distribution Performance

![ID vs OOD](figures/fig2_id_vs_ood.png)

All methods achieved high in-distribution AUROC. However, substantial performance differences emerged when evaluating on the target hospital.

ImageNet initialization achieved the highest mean OOD AUROC under both label budgets.

### Effect of Reducing Labeled Training Data

![Label Efficiency](figures/fig3_label_efficiency.png)

Reducing the labeled training subset produced different outcomes across the four training strategies.

Both SimCLR configurations experienced a reduction in mean OOD AUROC, while supervised training from scratch and ImageNet initialization achieved slightly higher mean OOD performance under the reduced-label protocol.

These comparisons reflect changes in both label availability and training schedules.

### Performance Across Random Seeds

![Seed Stability](figures/fig4_seed_stability.png)

Both SimCLR configurations exhibited substantial variability across random seeds when using 10% of the labeled training subset.

This variability highlights the importance of evaluating multiple independent training runs.

### Model Calibration

![Calibration](figures/fig5_calibration.png)

All four approaches exhibited increased calibration error under hospital distribution shift.

ImageNet initialization achieved the lowest mean OOD calibration error under both label budgets.

## Feature Representation Analysis

To complement the quantitative evaluation, we investigate the feature representations learned by each training strategy.

Features were extracted from the 2,048-dimensional penultimate layer of ResNet-50 using a balanced collection of 2,500 histopathology patches across all five hospitals.

The analysis covers eight fine-tuned checkpoints, one per method and label budget, using seed 0.

| Property | Value |
|---|---|
| Total patches | 2,500 |
| Hospitals | 5 |
| Patches per hospital | 500 |
| Normal patches per hospital | 250 |
| Tumor patches per hospital | 250 |
| Feature dimension | 2,048 |
| Models analyzed | 8 |

### UMAP Visualization by Hospital

![UMAP Hospitals](figures/fig7_umap_hospitals.png)

The embeddings illustrate how patches from different hospitals are organized within the learned feature space.

### UMAP Visualization by Tumor Status

![UMAP Tumor](figures/fig8_umap_tumor.png)

The same embeddings are colored according to tumor status to explore class-specific representation structure.

Additional quantitative feature analysis, including PCA, effective rank and silhouette scores, is available in the feature visualization notebook.

These visualizations are exploratory and complement the classification results.

## Key Findings

- SimCLR reduced the mean cross-hospital AUROC drop by approximately 26.1% relative to supervised training from scratch when using 100% of the selected labeled subset.
- Incorporating unlabeled target-hospital images did not consistently improve generalization.
- Both SSL configurations exhibited greater variability across random seeds under limited labeled data.
- ImageNet initialization achieved the strongest average OOD performance across both label budgets.
- High in-distribution performance did not guarantee strong cross-hospital generalization.
- All approaches exhibited increased calibration error under hospital distribution shift.

## Repository Structure

```text
camelyon-ssl/
├── configs/                       # Experiment configurations
├── data/
│   └── splits/                    # Generated training subset indices
├── src/
│   ├── data.py                    # Dataset preparation and loaders
│   ├── models.py                  # Shared ResNet-50 architecture
│   ├── evaluate.py                # Shared evaluation metrics
│   └── train_supervised.py        # Supervised and ImageNet training
├── notebooks/                     # SSL training and analysis notebooks
├── results/                       # Experimental results and analysis tables
├── figures/                       # Generated visualizations
├── requirements.txt               # Python dependencies
└── README.md
```

## Reproducibility

### 1. Clone the Repository

```bash
git clone https://github.com/ShamsNsun/camelyon-ssl.git
cd camelyon-ssl
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the Dataset

```bash
python src/data.py --root ./data
```

This downloads the dataset and generates the training subsets, normalization statistics and split fingerprints.

Verify that the generated fingerprints match those reported in the Training Subsets section.

### 4. Run the Supervised Baseline

```bash
python src/train_supervised.py --root ./data --label_frac 1.0 --seed 0
```

### 5. Run SSL Experiments

1. Prepare the fixed source training subset.
2. Prepare the unlabeled target-hospital subset for Setup C.
3. Execute the corresponding SimCLR pretraining notebook.
4. Save the pretrained backbone for each seed.
5. Fine-tune each pretrained backbone using both label budgets.
6. Select the best checkpoint using validation AUROC.
7. Evaluate the selected checkpoint on the ID and OOD splits.
8. Aggregate experimental results.

### 6. Run the Analysis Notebooks

The analysis notebooks generate:

- Aggregated experimental results
- Cross-hospital performance comparisons
- Label efficiency analysis
- Random seed variability analysis
- Calibration analysis
- Feature representation visualizations

The SSL experiments were conducted using Google Colab and Kaggle GPU environments. Notebook paths may require adjustment when running in a different environment.

Datasets, model checkpoints and training logs are excluded from version control.

## Technologies

- Python
- PyTorch
- Torchvision
- Lightly
- WILDS
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Seaborn
- UMAP
- Google Colab
- Kaggle

## Limitations

- Three random seeds were evaluated per configuration.
- Cross-hospital testing was conducted on a single target hospital.
- SimCLR pretraining was limited to three epochs due to computational constraints.
- ImageNet and SimCLR pretraining differ considerably in training scale and computational budget.
- The two label budgets use different fine-tuning schedules.
- The matched optimization budget in Setup C reduces source-image exposure per epoch.
- Feature representation analysis was conducted using a single seed per configuration.

The reported differences are descriptive and should be interpreted within these experimental constraints.

## Future Work

- Investigate longer self-supervised pretraining schedules.
- Evaluate alternative SSL approaches such as MoCo and DINO.
- Explore different proportions of unlabeled target-domain data.
- Evaluate generalization across multiple held-out hospitals.
- Increase the number of random seeds to improve statistical reliability.
- Investigate histopathology-specific data augmentation strategies.

## References

- [WILDS: A Benchmark of in-the-Wild Distribution Shifts](https://proceedings.mlr.press/v139/koh21a.html)
- [WILDS 2.0: A Benchmark of In-the-Wild Distribution Shift with Unlabeled Data](https://arxiv.org/abs/2112.05090)
- [SimCLR: A Simple Framework for Contrastive Learning of Visual Representations](https://proceedings.mlr.press/v119/chen20j.html)
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction](https://arxiv.org/abs/1802.03426)
- [RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank](https://proceedings.mlr.press/v202/garrido23a.html)

## Disclaimer

This project was developed for academic research and educational purposes. The trained models have not been validated for clinical deployment.
