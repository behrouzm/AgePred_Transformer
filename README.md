# MethylAge

**MethylAge** is a deep-learning framework for predicting chronological age from DNA methylation (CpG) data. It supports three model architectures — **TabTransformer**, **FT-Transformer**, and a standard **Neural Network** — and provides a principled pipeline for handling missing values, training, evaluation, and inference on new samples.

This codebase was developed as part of a Master's thesis.

---

## Table of Contents

- [MethylAge](#methylage)
  - [Table of Contents](#table-of-contents)
  - [Project Structure](#project-structure)
  - [Overview](#overview)
  - [Models](#models)
  - [Input Format](#input-format)
  - [Missing Value Handling](#missing-value-handling)
  - [Installation](#installation)
  - [Usage](#usage)
    - [Training](#training)
    - [Inference](#inference)
  - [Output Files](#output-files)
  - [Key Parameters](#key-parameters)

---

## Project Structure

```
methylage/
│
├── methylage.py                   # Main training script
│
├── models/
│   ├── tab_transformer.py         # TabTransformer architecture
│   └── ft_transformer.py          # FT-Transformer architecture
│
└── scripts/
    ├── model_loader.py            # Inference script with optional MCAR missingness sweep
    └── model_loader_noMCAR.py     # Simplified inference script (no missingness sweep)
```

---

## Overview

MethylAge takes a DNA methylation matrix (samples × CpG sites) as input and predicts the chronological age of each sample. The framework is designed to handle real-world methylation data, which often contains missing values (NaNs) across CpG sites.

The pipeline consists of:

1. **Data loading** — reads one or more CSV files for training and testing
2. **Preprocessing** — removes duplicate samples, excludes test samples from training, standardizes features using a `StandardScaler` fitted on the training set
3. **Missing value encoding** — missing values are encoded as a binary flag matrix and replaced with a constant in the continuous input
4. **Training** — trains a chosen model with early stopping or full-epoch selection based on best validation performance
5. **Evaluation** — reports MAE, RMSE, and Pearson correlation on train/val/test splits
6. **Saving** — stores predictions as CSVs and saves a portable model bundle (`.pth`) that includes weights, scaler, CpG list, and hyperparameters

---

## Models

| Model | Key | Architecture |
|-------|-----|-------------|
| TabTransformer | `TT` | Transformer on categorical (NA-flag) embeddings + MLP on continuous features |
| FT-Transformer | `FTT` | Feature tokenizer + Transformer on all features jointly |
| Neural Network | `NN` | Fully connected feedforward network (continuous input only) |

Both transformer models use **HyperConnections** for residual stream management. All models output a single non-negative scalar (age prediction) via a final ReLU layer.

---

## Input Format

Each input CSV must be formatted as follows:

- **Rows**: CpG site identifiers + one special row named `age`
- **Columns**: Sample identifiers
- All values must be numeric (floats); missing values should be `NaN`

```
         sample_1   sample_2   sample_3
age        45.0       62.0       38.0
cg00000029  0.83       0.79        NaN
cg00000108  0.12       0.15       0.11
...
```

Multiple CSV files can be provided for both training and testing; they will be concatenated automatically. The CpG order in test files must match the training files exactly.

---

## Missing Value Handling

Missing values are handled in two steps:

1. **Flag matrix**: A binary matrix of the same shape is created, where `1` indicates a missing value and `0` indicates a present value.
2. **Replacement**: Missing values in the continuous matrix are replaced with a constant (`--na_mask`, default `0.0`). Since standardization is applied first, `0.0` after standardization corresponds to the column mean.

By default, the flag matrix is passed as **categorical input** to the transformer (one binary category per CpG site). With `--nocategory`, the flag matrix is instead concatenated to the continuous input, and a single binary column ("does this row have any missing value?") is used as the categorical input.

The Neural Network (`NN`) ignores categorical inputs entirely. With `--nocategory`, it receives the concatenated continuous + flag matrix; without it, only the continuous methylation values.

> **Note on `--na_mask`**: Because methylation values of `0.0` have biological meaning, it may be worth testing other replacement constants (e.g., large integers unlikely to appear after standardization). See the comments in `methylage.py` for guidance.

---

## Installation

**Python ≥ 3.8** is required. Install dependencies with:

```bash
pip install torch einops pandas numpy scikit-learn hyper-connections
```

---

## Usage

### Training

```bash
python methylage.py \
  --train data/train1.csv data/train2.csv \
  --test  data/test.csv \
  --out   runs/experiment1 \
  --model_type TT \
  --epochs 500 \
  --batch_size 25 \
  --learning_rate 0.001 \
  --dim 4 \
  --depth 4 \
  --heads 4 \
  --attn_dropout 0.1 \
  --ff_dropout 0.1
```

Multiple `--train` and `--test` files are accepted. It is safe to pass the same dataset to both: overlapping sample IDs are automatically removed from the training set.

To augment training data with artificial missing values:

```bash
  --dup_factor 3 \
  --na_perc 0.10
```

This duplicates each training sample 3 times, randomly masking 10% of CpG values in each copy.

---

### Inference

Use a saved `_model.pth` bundle to run predictions on new data.

**With optional MCAR missingness sweep** (`model_loader.py`):

```bash
python scripts/model_loader.py \
  --model runs/experiment1_model.pth \
  --data  data/new_samples.csv \
  --out   results/experiment1 \
  --compare_ref \
  --mask_perc 0 0.05 0.10 0.20 0.30 0.40 0.50 \
  --mask_seed 42
```

The `--mask_perc` flag runs the same loaded model repeatedly on versions of the test data with increasing levels of randomly introduced missingness (MCAR — Missing Completely At Random), producing a performance sweep across missingness levels.

**Without missingness sweep** (`model_loader_noMCAR.py`):

```bash
python scripts/model_loader_noMCAR.py \
  --model runs/experiment1_model.pth \
  --data  data/new_samples.csv \
  --out   results/experiment1
```

Both scripts automatically reconstruct the model architecture from the saved bundle — no need to specify hyperparameters again.

---

## Output Files

| File | Description |
|------|-------------|
| `<out>_train.csv` | Predictions on training samples |
| `<out>_val.csv` | Predictions on validation samples |
| `<out>_test.csv` | Predictions on test samples |
| `<out>_model.pth` | Full model bundle (weights, scaler, CpG list, hyperparameters) |

Each prediction CSV contains three columns: `SampleID`, `TrueAge`, `PredAge`.

---

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model_type` | `TT` | Model architecture: `TT`, `FTT`, or `NN` |
| `--epochs` | `1000` | Maximum training epochs |
| `--batch_size` | `25` | Samples per training batch |
| `--learning_rate` | `0.001` | Adam optimizer learning rate |
| `--patience` | `None` | Early stopping patience (if unset, trains full epochs and picks best val model) |
| `--val_perc` | `0.2` | Fraction of training data held out for validation |
| `--dim` | `4` | Embedding dimension for transformer models |
| `--depth` | `4` | Number of transformer layers / NN depth |
| `--heads` | `4` | Number of attention heads |
| `--attn_dropout` | `0.1` | Post-attention dropout |
| `--ff_dropout` | `0.1` | Feed-forward dropout |
| `--hidden_layer` | `512` | Hidden layer size for `NN` model |
| `--na_mask` | `0.0` | Replacement value for missing entries (applied post-standardization) |
| `--nocategory` | `False` | Treat NA flags as continuous instead of categorical |
| `--dup_factor` | `0` | Number of augmented copies per training sample |
| `--na_perc` | `0.0` | Fraction of values to randomly mask in augmented copies |
| `--seed` | `42` | Global random seed for reproducibility |
| `--device` | auto | `cpu` or `cuda` |
