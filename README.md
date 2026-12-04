# Cracked vs. Non-Cracked Surface Classification (`NN_Project`)

Shared leakage-free data preparation pipeline, Pretrained CNN (`ResNet18`) baseline, and SDNET `256x256` improvement study for the four course model teams (**FFNN, LSTM, Custom CNN, Pretrained CNN**).

## 1. Repository Structure
```text
NN_Project/
├── Dataset/
│   └── Original/                     # Read-only raw images (Cracked/ & Non Cracked/)
├── Data_Preparation/
│   ├── split_manifest.csv            # Official group-aware 70/15/15 split (94,479 images, 31,485 groups)
│   ├── dataset_statistics.csv        # Image metadata, BPP, and intensity statistics
│   ├── cleaning_report.csv           # Integrity & SHA-256 duplicate audit
│   ├── near_duplicates_audit.csv     # dHash + dihedral symmetry near-duplicate audit
│   └── train_norm_stats.json         # Train-only RGB mean/std with manifest fingerprint
├── 01_Data_Preparation_and_EDA.ipynb # Shared data preparation & team handover notebook
├── 02_Pretrained_CNN_Model.ipynb     # Historical 224x224 ResNet18 baseline & 16-run screening
├── 03_Improve_256.ipynb              # SDNET 256x256 improvements, calibration & bootstrap CIs
├── 03_Data_Preparation_Report.pdf    # Arabic Data Preparation technical report
├── 04_Pretrained_CNN_Report.pdf      # Arabic Pretrained CNN & SDNET 256x256 report
├── checkpoints/                      # Saved checkpoints & experiment logs (excluded from Git)
├── report_figures/                   # Generated plots for reports (excluded from Git)
├── requirements.txt
└── .gitignore
```

## 2. Official Dataset & Shared Rules (All 4 Teams)
* **Direct Manifest Loading (No `Dataset/Processed/`):** Do **not** copy images into `Dataset/Processed/`. Read image paths directly from `Data_Preparation/split_manifest.csv` pointing to `Dataset/Original/`.
* **Fixed Class Mapping:** `CLASS_TO_IDX = {"Non Cracked": 0, "Cracked": 1}` (`Cracked = 1` is the positive class).
* **Official Split (`sha256=749bcfa63b9626c9`):** `train = 66,114` (`70.0%`), `val = 14,055` (`14.9%`), `test = 14,310` (`15.1%`). Never create new random splits or tune hyperparameters/thresholds on `test`.
* **Resolution-Aware Reporting:** Always report metrics overall and separately for `227x227` (METU-style) and `256x256` (SDNET-style) so high accuracy on `227x227` does not mask lower crack recall on `256x256`.

| Team | Model | Recommended `img_size` | Normalization | Input Tensor Shape |
|---|---|---|---|---|
| **Team 1** | **FFNN** | `64x64` | `standard` | `(B, 12288)` flattened vector |
| **Team 2** | **LSTM** | `64x64` | `standard` | `(B, 64, 192)` spatial rows (experimental) |
| **Team 3** | **Custom CNN** | `128x128` | `standard` | `(B, 3, 128, 128)` |
| **Team 4** | **Pretrained CNN** | `256x256` (improved) or `224x224` (baseline) | `imagenet` | `(B, 3, 256, 256)` |

## 3. Verified Pretrained CNN (`ResNet18`) Official Test Summary
| Model | Overall Acc | Macro-Domain F1 | 227x227 F1 | 256x256 Prec | 256x256 Rec | 256x256 F1 | 256x256 AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline `ResNet18` (`224x224`, `th=0.50`) | 95.49% | 86.48% | 99.71% | 86.43% | 63.56% | 73.25% | 81.12% |
| Improved `ResNet18` (`256x256`, `th=0.50`) | 95.63% | 88.22% | 99.71% | 79.43% | **74.21%** | 76.73% | **85.21%** |
| **Improved `ResNet18` (`256x256`, `th=0.670`)** | **96.03%** | **88.65%** | **99.76%** | 85.89% | 70.66% | **77.53%** | **85.21%** |
