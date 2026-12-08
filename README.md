# ExoDetect — Deep Learning-Based Exoplanet Candidate Detection Using Kepler Light Curves

**Course:** AIC380 — Artificial Neural Networks & Deep Learning  
**Institution:** COMSATS University Islamabad, Attock Campus (Department of Computer Science)  
**Instructor:** Maryam Bibi  
**Current Phase:** Week 1 — Lab Assignment 3 (`v1.0-lab3`, in progress)

> **Scientific Scope Note:** ExoDetect classifies phase-folded Kepler Threshold Crossing Events (TCEs) as likely **Planet Candidates (PC)** versus **Non-Planet / False Positives (AFP / NTP)**. Predictions identify likely candidates for follow-up analysis and do **not** independently confirm an astronomical discovery.

## Overview

ExoDetect uses NASA Kepler DR24 Threshold Crossing Events and Google's precomputed [AstroNet](https://github.com/google-research/exoplanet-ml/blob/master/exoplanet-ml/astronet/README.md) 201-point `local_view` light curves (`shape: (201, 1)`) to benchmark four baseline deep-learning sequence/convolutional architectures (1D CNN, LSTM, GRU, BiLSTM) in TensorFlow/Keras.

## Setup Instructions

### 1. Environment Setup (Windows PowerShell / Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Download & Verify Dataset

Download the 10 precomputed AstroNet TFRecord shards (~140 MB total) into `data/raw/` and verify record integrity:

```powershell
python scripts/download_dataset.py
python scripts/verify_dataset.py
```

### 3. Run Tests

```powershell
pytest
```

## Planned Week 1 Structure

- `configs/config.yaml` — Centralized seed, split ratios, hyperparameters, and paths.
- `scripts/download_dataset.py`, `scripts/verify_dataset.py` — Dataset acquisition and TFRecord verification.
- `src/data_pipeline.py` — Leakage-free group-aware data loading and preprocessing *(Stage 2)*.
- `src/baselines/` — 1D CNN, LSTM, GRU, BiLSTM architectures and training *(Stages 3–4)*.
- `src/metrics.py` — Shared multi-metric evaluation and plots *(Stage 5)*.
- `reports/` — 2024–2026 literature review, gap analysis, and Lab 3 report *(Stages 5–6)*.
