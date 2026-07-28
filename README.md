# Network Traffic Analysis for Real-Time Detection of Cyber Attacks

Internship project: a deep learning-based system for detecting cyber attacks from network traffic, built incrementally with CICIDS2017.

## Status

🚧 In progress — data pipeline, baseline model, and class-imbalance experiments complete. Real-time detection and dashboard not yet started.

**Completed:**
- Environment, project structure, centralized config, and logging
- Data loading, EDA, and a leakage-free preprocessing pipeline (CICIDS2017, all 8 days combined)
- PyTorch `Dataset`/`DataLoader` wrapper and a baseline MLP classifier
- Full per-class evaluation (precision, recall, F1, confusion matrix)
- Class-imbalance experiments: unweighted baseline → full class-weighted loss → square-root dampened weighting

**Current best model:** `dampened_weighted_mlp.pt` — macro F1 0.674, accuracy 99.09%

**Not yet started:** real-time packet capture (Scapy), live feature extraction, real-time inference, Streamlit dashboard, alerting, deployment.

## Setup

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

# PyTorch (CUDA 12.4 build, if you have an NVIDIA GPU):
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## Dataset

Download the CICIDS2017 `MachineLearningCVE` folder (8 daily CSVs) and place all CSVs directly in `data/raw/`:

```
data/raw/Monday-WorkingHours.pcap_ISCX.csv
data/raw/Tuesday-WorkingHours.pcap_ISCX.csv
data/raw/Wednesday-workingHours.pcap_ISCX.csv
data/raw/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
data/raw/Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
data/raw/Friday-WorkingHours-Morning.pcap_ISCX.csv
data/raw/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

## Usage

Run each stage from the project root, with the virtual environment activated.

**1. Sanity-check the raw data**
```bash
python -m src.dataset
```

**2. Exploratory data analysis** (saves plots to `reports/figures/`)
```bash
python -m src.eda
```

**3. Build the processed train/test datasets**
```bash
python -m src.preprocessing
```
Outputs `data/processed/train.csv`, `data/processed/test.csv`, and the fitted `LabelEncoder`/`StandardScaler` in `models/encoders/`.

**4. Verify the PyTorch pipeline end-to-end**
```bash
python -m src.pipeline_check
```

**5. Train a model**
```bash
python -m src.train                    # unweighted baseline -> baseline_mlp.pt
python -m src.train_weighted balanced  # full balanced weighting -> weighted_mlp.pt
python -m src.train_weighted           # sqrt-dampened weighting (default) -> dampened_weighted_mlp.pt
```

**6. Evaluate a trained model**
```bash
python -m src.evaluate baseline_mlp.pt
python -m src.evaluate weighted_mlp.pt
python -m src.evaluate dampened_weighted_mlp.pt
```

All three models share identical architecture, batch size, epochs, learning rate, and random seed — only the loss-weighting scheme differs, by design, so results are directly comparable.

## Results summary

| Metric | Baseline | Weighted | Dampened |
|---|---|---|---|
| Accuracy | 0.9913 | 0.9496 | 0.9909 |
| Macro Precision | 0.7562 | 0.4920 | 0.6360 |
| Macro Recall | 0.6348 | 0.8486 | 0.8197 |
| Macro F1 | 0.6369 | 0.5589 | **0.6742** |
| Weighted F1 | 0.9909 | 0.9599 | **0.9923** |

The unweighted baseline has the highest raw accuracy but 0% recall on 3 of 15 classes (Heartbleed, Infiltration, Web Attack – Sql Injection). Full balanced weighting fixes recall but causes a false-positive explosion (e.g. Bot precision drops to 4%). Square-root dampened weighting is the best overall trade-off and is the current default model.

## Project structure

```
src/
├── config.py, logger.py           # paths, seeds, logging
├── dataset.py                     # raw CSV loading, cleaning
├── eda.py                         # data quality checks + plots
├── preprocessing.py               # cleaning, split, encode, scale
├── dataset_torch.py                # PyTorch Dataset wrapper
├── model.py                       # BaselineMLP architecture
├── pipeline_check.py               # end-to-end integration check
├── train.py                       # baseline training loop
├── train_weighted.py               # weighted + dampened training
└── evaluate.py                    # per-class evaluation

data/
├── raw/                           # CICIDS2017 CSVs (not tracked)
└── processed/                     # train.csv, test.csv (not tracked)

models/
├── encoders/                      # label_encoder.joblib, scaler.joblib
└── checkpoints/                   # baseline_mlp.pt, weighted_mlp.pt, dampened_weighted_mlp.pt

reports/figures/                   # EDA plots
logs/                              # project.log
```

## Tech stack

Python 3.10, PyTorch (CUDA), scikit-learn, pandas, NumPy, matplotlib, joblib.

## Next milestone

Address the remaining data-scarcity classes (Heartbleed, Infiltration, Web Attack – Sql Injection) via oversampling, and evaluate targeted architecture additions (CNN block) against the Bot class's still-weak precision — then move to real-time packet capture and the Streamlit dashboard.
