# Cracked vs. Non-Cracked Surface Classification (`NN_Project`)

Shared leakage-audited data preparation pipeline and unified Pretrained CNN (`ResNet18`) study for the four course model teams (**FFNN, LSTM, Custom CNN, Pretrained CNN**).

## 1. Repository Structure
```text
NN_Project/
├── Dataset/
│   └── Original/                       # Read-only raw images (Cracked/ & Non Cracked/, ignored by Git)
├── Data_Preparation/
│   ├── split_manifest.csv              # Official group-aware 70/15/15 split (94,479 images, 31,485 groups)
│   ├── dataset_statistics.csv          # Image metadata, BPP, and RGB/luma intensity statistics
│   ├── cleaning_report.csv             # Integrity & SHA-256 duplicate/conflict audit
│   ├── near_duplicates_audit.csv       # dHash + dihedral symmetry near-duplicate audit
│   └── train_norm_stats.json           # Train-only RGB mean/std with manifest fingerprint
├── 01_Data_Prep.ipynb                  # Shared data inspection, cleaning, grouping, EDA & PyTorch Dataset
├── 02_ResNet18_Model.ipynb             # Unified ResNet18 baseline, SDNET 256x256 study & final test evaluation
├── checkpoints/                        # Standardized checkpoints & experiment logs (ignored by Git)
│   ├── resnet18_baseline_224.pt        # Historical 224x224 baseline checkpoint
│   ├── resnet18_final_256.pt           # Winning SDNET 256x256 checkpoint (IMP_05_FinalCombined_s2026)
│   ├── experiment_log_baseline.csv     # 16-run historical baseline screening log
│   ├── experiment_log_256.csv          # SDNET 256x256 controlled experiments + 3-seed log
│   ├── threshold_config.json           # Val-only calibrated 256x256 decision threshold (th=0.6704)
│   └── final_evaluation.json           # Locked Official Test metrics, confusion matrices & Bootstrap CIs
├── report_figures/                     # Final EDA and model evaluation figures (ignored by Git)
├── requirements.txt
└── .gitignore
```

*(Full Arabic technical documentation is generated locally in `Report.pdf` and excluded from Git via `.gitignore`.)*

## 2. Official Dataset & Team Handover Rules (All 4 Teams)
* **Direct Manifest Loading (No `Dataset/Processed/`):** Read image paths directly from `Data_Preparation/split_manifest.csv` pointing to `Dataset/Original/`.
* **Fixed Class Mapping:** `CLASS_TO_IDX = {"Non Cracked": 0, "Cracked": 1}` (`Cracked = 1` is the positive class).
* **Official Split (`sha256=749bcfa63b9626c9`):** `train = 66,114` (`70.0%`), `val = 14,055` (`14.9%`), `test = 14,310` (`15.1%`). Never create new random splits, train on `val`/`test`, or tune thresholds/hyperparameters on `test`.
* **Resolution-Aware Reporting:** Always report metrics overall and separately for `227x227` (METU-style) and `256x256` (SDNET-style). Performance near `99.7%` on `227x227` alone is insufficient evidence of crack generalization because METU lacks parent-surface IDs and is partially separable via simple color/contrast statistics (`Logistic Regression` Test `ROC-AUC = 0.9594`, `AP = 97.05%`, `F1 = 82.04%` vs `256x256` `ROC-AUC = 0.5658`, `AP = 18.70%`, `F1 = 15.44%`).

| Team | Model | Recommended `img_size` | Normalization | Input Tensor Shape | Key Guidance |
|---|---|---|---|---|---|
| **Team 1** | **FFNN** | `64x64` | `standard` (`train_norm_stats.json`) | `(B, 12288)` | Flatten `(B, 3, 64, 64)`; avoid `128x128` (`49,152` features) initially; use Dropout + Weight Decay |
| **Team 2** | **LSTM** | `64x64` | `standard` (`train_norm_stats.json`) | `(B, 64, 192)` | Treat spatial rows as sequential steps (experimental); apply gradient clipping |
| **Team 3** | **Custom CNN** | `128x128` | `standard` (`train_norm_stats.json`) | `(B, 3, 128, 128)` | Standard Conv/BatchNorm/Pooling blocks with moderate train augmentation |
| **Team 4** | **Pretrained CNN** | `256x256` (or `224x224`) | `imagenet` | `(B, 3, 256, 256)` | Use `ResNet18` (`IMAGENET1K_V1`), keep frozen `BatchNorm2d` in `eval()`, select by `Val 256 AP` |

## 3. Verified Pretrained CNN (`ResNet18`) Official Test Summary (`n = 14,310`)
All metrics were verified directly in `02_ResNet18_Model.ipynb` (`checkpoints/final_evaluation.json`). The gain over the historical `224x224` baseline (`resnet18_baseline_224.pt`, trained prior to the frozen-BN fix) reflects a combined effect of native `256x256` resolution, frozen `BatchNorm2d` evaluation, `batch_size=16`, longer training (`10/12` epochs), `layer3_4` unfreezing, discriminative `AdamW`, and `Weighted CE`.

| Model & Checkpoint | Overall Acc | Macro-Domain F1 | 227 F1 | 227 AP | 227 ROC-AUC | 256 Prec | 256 Rec | 256 F1 | 256 AP | 256 ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `resnet18_baseline_224.pt` (`th=0.50`) | 95.49% | 86.48% | 99.71% | **99.99%** | **0.9999** | **86.43%** | 63.56% | 73.25% | 81.12% | 0.9144 |
| `resnet18_final_256.pt` (`th=0.50`) | 95.63% | 88.22% | 99.71% | 99.96% | 0.9998 | 79.43% | **74.21%** | 76.73% | **85.21%** | **0.9388** |
| **`resnet18_final_256.pt` (`th=0.6704`)** | **96.03%** | **88.65%** | **99.76%** | 99.96% | 0.9998 | 85.89% | 70.66% | **77.53%** | **85.21%** | **0.9388** |

* **Paired Group-Level Bootstrap 95% CIs (`256x256` Official Test, `35` parent groups, `2,000` resamples, `Final 256 th=0.6704` minus `Baseline 224 th=0.50`):**
  * `Delta 256 Recall`: **+7.01%** (`95% CI: [+3.34%, +10.49%]`, `P(Delta > 0) = 1.0000`) — note single-model `256 Recall` CI is `[63.77%, 76.78%]` due to `35` test boards.
  * `Delta 256 F1`: **+4.22%** (`95% CI: [+1.73%, +6.62%]`, `P(Delta > 0) = 0.9995`).
  * `Delta 256 AP`: **+4.05%** (`95% CI: [+2.32%, +5.83%]`, `P(Delta > 0) = 1.0000`).
