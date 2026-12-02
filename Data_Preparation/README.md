# Data Preparation & Reusable PyTorch Pipeline — Handover Guide

## 1. Project Overview
* **Project:** Cracked vs. Non-Cracked Surface Classification (Binary Image Classification)
* **Institution:** New Ismailia National University, Egypt — Artificial Intelligence Engineering
* **Dataset Source:** Kaggle — Cracked and Non-Cracked Surface Datasets (`geadalfa/cracked-non-cracked-surface-datasets`)
* **Target Classes:** `Cracked`, `Non Cracked` (Official PyTorch `class_to_idx`: `{'Cracked': 0, 'Non Cracked': 1}`)
* **Official Split:** Stratified **70% Train / 15% Validation / 15% Test** (`RANDOM_SEED = 42`)

This directory contains the complete data preparation notebook, traceable cleaning/split reports, and reusable PyTorch modules shared by all four model teams (**FFNN, LSTM, Custom CNN, Pretrained CNN**).

---

## 2. Project Directory Structure
```text
NN_Project/
├── Dataset/
│   ├── Original/                  # READ-ONLY raw dataset (never modified)
│   │   ├── Cracked/
│   │   └── Non Cracked/
│   └── Processed/                 # Official clean 70/15/15 split (original resolution)
│       ├── train/
│       │   ├── Cracked/
│       │   └── Non Cracked/
│       ├── val/
│       │   ├── Cracked/
│       │   └── Non Cracked/
│       └── test/
│           ├── Cracked/
│           └── Non Cracked/
└── Data_Preparation/
    ├── 01_Data_Preparation_and_EDA.ipynb
    ├── preprocessing.py
    ├── data_loader.py
    ├── dataset_statistics.csv
    ├── cleaning_report.csv
    ├── split_manifest.csv
    ├── train_norm_stats.json
    └── README.md
```

---

## 3. Dataset Requirements
* Place the downloaded Kaggle folders `Cracked/` and `Non Cracked/` inside `NN_Project/Dataset/Original/`.
* Never delete, rename, move, or overwrite files inside `Dataset/Original/`.
* Do **not** create separate train/val/test splits for individual models — every team must load from `Dataset/Processed/`.

### Verified Dataset Counts (Last Execution)
| Stage / Split | Count |
| :--- | ---: |
| Candidate Original Images Inspected | 96,092 |
| Valid Images | 96,092 |
| Corrupted Images Excluded | 0 |
| Within-Class Duplicate Copies Excluded | 1,609 |
| Cross-Class Conflict Images Excluded | 4 |
| **Final Retained Clean Images** | **94,479** |
| Training Split (70%) | 66,135 |
| Validation Split (15%) | 14,172 |
| Test Split (15%) | 14,172 |

---

## 4. Notebook Execution Instructions
1. Open `NN_Project/` in **Visual Studio Code**.
2. Open `Data_Preparation/01_Data_Preparation_and_EDA.ipynb`.
3. Click **Select Kernel** (top-right) and choose the project's `.venv` Python interpreter.
4. Click **Run All** to execute Sections 01 through 12 sequentially.
5. Re-running the notebook is safe: it deterministically rebuilds only `Dataset/Processed/{train,val,test}` and refreshes all CSV/Python/README deliverables without modifying `Dataset/Original/`.

---

## 5. Generated File Descriptions
* **`preprocessing.py`**: Reusable PyTorch transform builder (`get_transforms`), Windows-safe RGB converter (`ConvertToRGB`), Training-set statistics estimator, and `denormalize_tensor`.
* **`data_loader.py`**: Official `get_dataloaders(...)` factory returning `(train_loader, val_loader, test_loader)` with consistent `class_to_idx` mapping and reproducible seeding.
* **`dataset_statistics.csv`**: Image-level metadata (dimensions, aspect ratio, format, color mode, file size, readability) for every inspected candidate file.
* **`cleaning_report.csv`**: Full audit trail of image verification, SHA-256 hashes, duplicate groups, cross-class conflicts, and retention/exclusion reasons.
* **`split_manifest.csv`**: Exact mapping of every clean image to `train`, `val`, or `test` with its SHA-256 hash and dimensions.
* **`train_norm_stats.json`**: Cached channel-wise RGB mean (`[0.659475, 0.650341, 0.633563]`) and std (`[0.121851, 0.118776, 0.120162]`) computed strictly from the Training split (without augmentation).
* **`README.md`**: This handover guide.

---

## 6. How to Import `preprocessing.py`
From any model notebook or script located in `NN_Project/Models/<Team>/`:
```python
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().resolve().parents[1]  # Adjust if running from a different depth
sys.path.insert(0, str(PROJECT_ROOT / "Data_Preparation"))

from preprocessing import get_transforms, denormalize_tensor

train_tf, eval_tf = get_transforms(img_size=224, normalization="imagenet", augment=True)
```

---

## 7. How to Import `data_loader.py`
```python
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "Data_Preparation"))

from data_loader import get_dataloaders

DATA_DIR = PROJECT_ROOT / "Dataset" / "Processed"
train_loader, val_loader, test_loader = get_dataloaders(
    data_dir=DATA_DIR,
    img_size=224,
    batch_size=32,
    normalization="imagenet",
    augment=True,
    num_workers=0,
    seed=42,
)
```

---

## 8. DataLoader Usage Examples
```python
for images, labels in train_loader:
    # images: torch.Tensor of shape (B, 3, H, W)
    # labels: torch.Tensor of shape (B,) with class_to_idx = {'Cracked': 0, 'Non Cracked': 1}
    pass
```

---

## 9. Recommended Configuration for the Four Model Teams
| Team | Architecture | Recommended `img_size` | Recommended `normalization` | Input Tensor Adaptation |
| :--- | :--- | :--- | :--- | :--- |
| **Team 1** | **FFNN** | `64` or `128` | `"standard"` or `"minus_one_to_one"` | `x = images.view(images.size(0), -1)` -> `(B, 3*H*W)` |
| **Team 2** | **RNN (LSTM)** | `64` or `128` | `"standard"` or `"minus_one_to_one"` | `x = images.permute(0, 2, 1, 3).reshape(B, H, C*W)` (`batch_first=True`) |
| **Team 3** | **Custom CNN** | `128` or `224` | `"standard"` or `"minus_one_to_one"` | Keep `(B, 3, H, W)` directly |
| **Team 4** | **Pretrained CNN** | `224` | `"imagenet"` | Keep `(B, 3, 224, 224)` with ImageNet mean/std |

---

## 10. Data Leakage Precautions
1. **Never** compute normalization statistics (`mean`, `std`) on Validation or Test images.
2. **Never** apply random data augmentation to Validation or Test loaders.
3. **Never** tune hyperparameters (learning rate, dropout, batch size, layer count) using Test set accuracy — use the **Validation** split for model selection and evaluate on **Test** only once at the end.
4. **Never** mix images from `Dataset/Original/` back into your training loop.

---

## 11. Common Windows & VS Code Troubleshooting
* **Wrong Python Environment / `ModuleNotFoundError`:** Ensure VS Code's selected Jupyter Kernel points to `NN_Project/.venv/Scripts/python.exe`.
* **`DataLoader` Multiprocessing Hang or Pickling Error on Windows:** Keep `num_workers=0` (the default). If you increase `num_workers > 0` in a `.py` script, wrap execution inside `if __name__ == "__main__":`.
* **Relative Path Errors:** Always resolve paths using `pathlib.Path` rather than hardcoded `C:\...` or `D:\...` strings.
* **CUDA Out of Memory (OOM):** Reduce `batch_size` (e.g., from `32` to `16`) or reduce `img_size` (for FFNN/LSTM/Custom CNN).
