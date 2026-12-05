# PneumoniaMNIST CNN: Pneumonia vs. Normal Chest X-Ray Classification

A compact convolutional neural network (CNN) in PyTorch that classifies 28×28 pediatric chest X-rays from [PneumoniaMNIST](https://medmnist.com/) as **normal** or **pneumonia**. Built for RBIF-125 (Week 5: Deep Learning Architectures & GitHub) at Brandeis University.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/10M_hutIjSm0PQFhn0EU_XUAyxSQ5dxeP?usp=sharing)

## Dataset

| Split | Images | Normal | Pneumonia | Used for |
|---|---|---|---|---|
| Train | 4,708 | ~26% | ~74% | fitting weights |
| Validation | 524 | ~26% | ~74% | early stopping, LR schedule, decision threshold |
| Test | 624 | ~37% | ~63% | one final, unbiased evaluation |

PneumoniaMNIST is derived from 5,856 pediatric chest X-rays (Kermany et al., 2018), center-cropped and resized to 1×28×28. The official MedMNIST splits are used: the source training set split 9:1 into train/validation, and the source validation set as test.

## Model

```
Input 1×28×28
 → [Conv3×3-BN-ReLU ×2, MaxPool]  32 ch   → 14×14
 → [Conv3×3-BN-ReLU ×2, MaxPool]  64 ch   → 7×7
 → [Conv3×3-BN-ReLU ×2, MaxPool] 128 ch   → 3×3
 → Global average pool → Dropout → Linear(128 → 1) → sigmoid
```

- ~287k trainable parameters
- Loss: `BCEWithLogitsLoss` (optionally class-weighted for the 3:1 imbalance)
- Optimizer: AdamW, lr 1e-3, weight decay 1e-4; LR halved when validation AUC plateaus
- Early stopping on validation ROC-AUC (patience 7); the best-validation checkpoint is restored
- Decision threshold chosen on the **validation** set (Youden's J), then applied once to the test set

Two experiment presets, set by `EXPERIMENT` in the notebook:

| Preset | Augmentation (±10° rotation, ±5% shift/scale) | Dropout | Class-weighted loss |
|---|---|---|---|
| `baseline` | off | 0.0 | off |
| `improved` | on | 0.3 | on |

Horizontal flips are intentionally **not** used: the heart sits on the left, so a mirrored chest X-ray is anatomically unrealistic.

## Results (test set, n = 624)

| Experiment | ROC-AUC | Accuracy | Sensitivity | Specificity | F1 |
|---|---|---|---|---|---|
| baseline | 0.964 | 0.891 | 0.995 | 0.718 | 0.919 |
| improved | **0.979** | **0.936** | 0.987 | **0.850** | **0.951** |
| *Reference: ResNet-18 (28), MedMNIST v2 paper* | *0.944* | *0.854* | | | |

Metrics use the decision threshold chosen on the validation set (baseline 0.875, improved 0.335). The improved preset raises specificity by 13 points (0.718 → 0.850) while giving up less than 1 point of sensitivity, and both models beat the ResNet-18 reference on AUC and accuracy with about 1/40th of its parameters.

The main remaining error is false positives: normal X-rays called pneumonia. On the test set, the default 0.5 threshold scored slightly better than the validation-selected one (accuracy 0.939 vs 0.936). This reflects the known distribution shift between PneumoniaMNIST's validation and test splits; the validation-selected threshold is still reported because tuning on the test set would leak information.

## How to run

**Google Colab (recommended):** open the notebook with the badge above, choose Runtime → Change runtime type → **T4 GPU**, then Runtime → Run all. Training takes about a minute on a T4. Set `EXPERIMENT = "baseline"` or `"improved"` in the Configuration cell to switch presets.

**Locally:**

```bash
git clone https://github.com/dandreconaway/pneumoniamnist-cnn.git
cd pneumoniamnist-cnn
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook PneumoniaMNIST_CNN.ipynb
```

The dataset (~4 MB) downloads automatically to `~/.medmnist/` on first run.

## Repository structure

```
.
├── PneumoniaMNIST_CNN.ipynb   # full pipeline: data → model → training → evaluation
├── requirements.txt
├── .gitignore                 # excludes datasets, checkpoints, caches
└── README.md
```

## Version-control workflow

| Branch | Purpose | Outcome |
|---|---|---|
| `main` | stable code | baseline CNN, then merged experiments |
| `experiment/augmentation-dropout` | add augmentation, dropout and class-weighted loss | merged via [pull request #1](https://github.com/dandreconaway/pneumoniamnist-cnn/pull/1) |
| `experiment/high-learning-rate` | test lr = 0.1 | merged via pull request, then **reverted** with `git revert` |

`git revert` was used instead of `git reset` because the commit had already been pushed: revert adds a new commit that undoes the change, so the shared history stays intact and the failed experiment stays documented.

## References

- Yang J. et al. *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data 10, 41 (2023).
- Kermany D. S. et al. *Identifying medical diagnoses and treatable diseases by image-based deep learning.* Cell 172(5), 1122–1131 (2018).
