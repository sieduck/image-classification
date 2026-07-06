# Coarse-to-Fine Image Classification

**Comparing handcrafted features against pretrained deep feature extractors (ViT & RegNet) for coarse-grained animal recognition and fine-grained bird species identification.**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline%20%2B%20CV-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-torchvision-red)
![Task 1](https://img.shields.io/badge/Task%201%20Test%20Accuracy-97.58%25-brightgreen)
![Task 2](https://img.shields.io/badge/Task%202%20Test%20Accuracy-94.44%25-brightgreen)

---

## Overview

Image classification gets dramatically harder as classes become visually similar. This project investigates that effect head-on by benchmarking the same set of classifiers and feature representations across two levels of granularity:

| | Task 1 - Coarse-Grained | Task 2 - Fine-Grained |
|---|---|---|
| **Goal** | Classify 10 animal categories | Classify 10 bird species |
| **Classes** | bird, butterfly, cat, deer, dog, elephant, frog, horse, sheep, spider | Cardinal, Blue Jay, American Goldfinch, Red-Winged Blackbird, House Sparrow, Song Sparrow, Herring Gull, Ring-Billed Gull, Yellow Warbler, Wilson's Warbler |
| **Source** | CIFAR-10 + public animal datasets (64×64 px) | CUB-200-2011 subset (128×128 px) |
| **Training set** | ~4,000 labelled images | ~350–400 labelled images |
| **Test set** | ~1,500 images (held-out, evaluated via Kaggle) | ~150–200 images (held-out, evaluated via Kaggle) |

The central question: **when classes share the same body plan and differ only in beak shape, wing markings, or head colouring - what actually matters more, the model or the features?**

**Answer: the features.** Swapping handcrafted features (HOG, colour histograms) for pretrained ViT embeddings lifted accuracy from ~54% to ~96% on Task 1 and from ~27% to ~95% on Task 2 - a far bigger jump than any classifier choice or hyperparameter tuning produced.

---

## Key Results

Held-out test accuracy (Kaggle private leaderboard):

| Task | Best Model | Test Accuracy |
|---|---|---|
| Task 1 (coarse) | Neural Network + ViT features | **97.58%** |
| Task 2 (fine) | Linear SVM + RegNet features | **94.44%** |

Cross-validated accuracy by feature representation (best model per cell):

| Feature Set | Task 1 (coarse) | Task 2 (fine) |
|---|---|---|
| Handcrafted (HOG-PCA + colour hist. + extras) | 0.547 | 0.273 |
| ViT-B/16 embeddings | 0.963 | 0.957 |
| RegNet-Y-16GF embeddings | - | **0.971** |

Two findings stand out:

1. **Learned representations generalise across granularity; handcrafted features collapse.** Handcrafted features lose half their (already low) accuracy moving from coarse to fine classes (0.55 → 0.27), while deep features barely dip (0.96 → 0.96).
2. **A classic CNN beat the transformer on the small fine-grained dataset.** RegNet embeddings outperformed ViT embeddings on Task 2 (0.971 vs 0.957 CV; 94.4% vs 93.3% on test), showing transformer backbones are not automatically superior when data is scarce.

Full tables, confusion matrices, t-SNE visualisations, and error analysis in **[EVALUATION.md](EVALUATION.md)**.

---

## Approach

### Feature Representations

Three representations were benchmarked:

1. **Handcrafted baseline** - HOG (PCA-reduced), RGB colour histograms, and low-level statistics (edge density, texture variance, mean colour channels), individually and concatenated (~221 dims).
2. **ViT embeddings** - `ViT-B/16` with `IMAGENET1K_SWAG` weights (pretrained on 3.6B weakly-labelled images, fine-tuned on ImageNet-1k). Classification head removed; 768-dim embeddings extracted per image.
3. **RegNet embeddings** (Task 2) - `RegNet-Y-16GF` with the *same* `IMAGENET1K_SWAG` pretraining, chosen deliberately so the transformer-vs-CNN comparison isolates architecture rather than pretraining data.

### Classifiers

Three model families spanning distinct inductive biases:

- **Linear SVM** (one-vs-rest) - margin-based, weighs features by importance
- **MLP Neural Network** - learned representations, automatic feature interaction
- **K-Nearest Neighbours** - geometric, distance-based (a deliberate probe for the curse of dimensionality)

### Evaluation Protocol

- **Stratified 5-fold cross-validation** on training data for all model selection - the held-out test set is never touched during development, ruling out selection-driven overfitting ("p-hacking").
- **Leakage-safe scaling**: `StandardScaler` fitted inside an sklearn `Pipeline`, so the scaler never sees the validation fold's statistics.
- **Randomized search** over hyperparameters (SVM `C`; kNN `k`; MLP hidden-layer sizes + L2 `α`) - chosen over grid search for compute efficiency.

---

## Repository Structure

```
.
├── task1.ipynb                  # Coarse-grained pipeline: baselines → ViT features → tuning → test predictions
├── task2.ipynb                  # Fine-grained pipeline: same protocol + RegNet extension + SVM C-sensitivity analysis
├── kaggle_test_predictions/     # Final test-set predictions per model
│   ├── TASK1_VIT_SVM.csv
│   ├── TASK1_VIT_NEURALNET.csv
│   ├── TASK1_VIT_KNN.csv
│   ├── TASK2_VIT_SVM.csv
│   ├── TASK2_VIT_NEURALNET.csv
│   ├── TASK2_VIT_KNN.csv
│   ├── TASK2_REGNET_SVM.csv
│   └── TASK2_REGNET_NEURALNET.csv
├── EVALUATION.md                # Full results, error analysis, t-SNE study, discussion
├── requirements.txt
└── README.md
```

---

## Setup & Usage

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place data
#    task1_data/  - train_metadata.csv, test_metadata.csv, feature CSVs, images
#    task2_data/  - same layout for the bird dataset

# 3. Run the notebooks
jupyter notebook task1.ipynb   # coarse-grained
jupyter notebook task2.ipynb   # fine-grained
```

> **Note:** ViT/RegNet feature extraction runs images through pretrained torchvision backbones - a GPU helps but is not required (extraction is batched to stay within memory).

---

## Highlights from the Analysis

- **Why handcrafted features fail fine-grained tasks**: HOG and colour histograms discard *spatial* information - where a feature sits relative to the rest of the image. Distinguishing a Herring Gull from a Ring-Billed Gull comes down to subtle bill markings; without spatial structure that signal simply isn't in the representation. ([EVALUATION.md → Feature Analysis](EVALUATION.md#feature-analysis))
- **Feature quality can override the curse of dimensionality**: kNN *improved* from 0.26 to 0.95 while the feature space grew from 221 to 768 dimensions - semantically coherent embeddings matter more than raw dimensionality. ([EVALUATION.md → Model Analysis](EVALUATION.md#model-analysis))
- **t-SNE tells the whole story visually**: baseline features form one undifferentiated cloud; ViT/RegNet features form cleanly separated class clusters - which is exactly why a *linear* SVM suddenly works. ([EVALUATION.md → Linear Separability](EVALUATION.md#linear-separability-t-sne))
- **The remaining errors are the hard pairs you'd expect**: Herring Gull ↔ Ring-Billed Gull and Yellow Warbler ↔ Wilson's Warbler account for nearly all Task 2 confusion. ([EVALUATION.md → Error Analysis](EVALUATION.md#error-analysis))

---

## Tech Stack

- **Python** - pandas, NumPy
- **scikit-learn** - `LinearSVC`, `MLPClassifier`, `KNeighborsClassifier`, `Pipeline`, `StratifiedKFold`, `RandomizedSearchCV`, `TSNE`
- **PyTorch / torchvision** - pretrained `ViT-B/16` and `RegNet-Y-16GF` (SWAG weights) as frozen feature extractors
- **matplotlib** - confusion matrices, t-SNE plots, hyperparameter sensitivity curves
