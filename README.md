# ExoDetect

ExoDetect is a lightweight desktop and web application for screening normalized 201-point stellar light curves for exoplanet-like transit dips. It pairs a 1D Residual Squeeze-and-Excitation Convolutional Neural Network with strict input validation and optional on-demand DeepSHAP signal explanations.

## Overview

Modern space telescope surveys continuously monitor hundreds of thousands of stars, producing more candidate transit events than astronomers can inspect manually. ExoDetect helps researchers, educators, and citizen scientists triage normalized phase-folded light curves by assigning each observation window a pattern-similarity score and highlighting the time steps that drove the score.

## Screenshots

### Home Overview

![ExoDetect Home Page](assets/screenshots/home_overview.png)

### Transit Signal Analysis

![ExoDetect Light Curve Analysis](assets/screenshots/signal_analysis.png)

### On-Demand Signal Explanation

![ExoDetect DeepSHAP Attribution Profile](assets/screenshots/signal_explanation.png)

## Key Features

- **Built-in example curve**: Load and screen a sample normalized transit curve immediately from the browser interface.
- **Strict CSV validation**: Accepts `1 row x 201 columns` or `201 rows x 1 column` CSV tables and rejects wrong lengths, non-numeric entries, NaN/infinite values, or unnormalized telescope fluxes with clear corrective guidance.
- **CPU-friendly neural screening**: Evaluates inputs with a compact 36,825-parameter Residual SE-Attention 1D CNN using a fixed `0.50` decision cutoff.
- **On-demand signal attribution**: Optionally computes DeepSHAP region attributions across all 201 time steps to inspect which parts of the curve supported or opposed a transit flag.
- **Standalone CLI**: Run batch or single-curve inference directly from the terminal without launching the web interface.

## Installation & Quick Start

Requires Python 3.11 or newer.

### Windows (PowerShell)

```powershell
git clone https://github.com/msulemandanish-beep/ExoDetect-Deep-Learning-Based-Exoplanet-Detection-System.git
cd ExoDetect-Deep-Learning-Based-Exoplanet-Detection-System
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux

```bash
git clone https://github.com/msulemandanish-beep/ExoDetect-Deep-Learning-Based-Exoplanet-Detection-System.git
cd ExoDetect-Deep-Learning-Based-Exoplanet-Detection-System
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser if Streamlit does not open it automatically.

## Command-Line Inference

You can screen `.npy` or `.json` arrays directly from the terminal without starting the web app:

```powershell
python -m src.inference --input assets/sample_light_curve.npy --json
```

Available CLI options:

- `--input`: Path to a `.npy` or `.json` file containing a `(201,)`, `(N, 201)`, or `(N, 201, 1)` array.
- `--checkpoint`: Optional `.keras` checkpoint path (defaults to `saved_models/exodetect_cnn.keras`).
- `--threshold`: Optional decision cutoff (defaults to `0.5`).
- `--json`: Print structured JSON predictions.

## Input CSV Format & Normalization

ExoDetect evaluates phase-folded local transit windows rather than raw telescope light curves. Uploaded CSV files must follow this contract:

- **File encoding & layout**: UTF-8 plain-text `.csv` formatted either as `1 row x 201 columns` or `201 rows x 1 column`, with at most one optional text header row.
- **Length & values**: Exactly 201 finite numeric brightness values per curve (no blanks, `NaN`, `Inf`, or boolean/string tokens).
- **Centering & scale**: Observations must already be phase-folded around the candidate transit midpoint (`steps 80` to `120`) and normalized per curve so the out-of-transit continuum median is near `0.0` and the deepest dip reaches near `-1.0`.

Raw unnormalized fluxes are rejected explicitly instead of being rescaled automatically, because safe folding and normalization require orbital period, transit epoch, and duration metadata that raw 1D flux columns do not supply.

## Model & Data Heritage

- **Architecture**: ExoDetect Residual SE-Attention 1D CNN (`36,825` total parameters: `36,249` trainable, `576` non-trainable), taking input shape `(201, 1)` with no secondary feature scaling.
- **Data reference**: Trained on phase-folded local transit view representations (`local_view`) derived from public NASA Kepler Q1-Q17 DR24 Threshold Crossing Event (TCE) catalogs, following Shallue & Vanderburg (2018), *The Astronomical Journal*, 155(2), 94.
- **Independence notice**: ExoDetect is independent scientific screening software and is not affiliated with or endorsed by NASA.

## Scientific Scope & Limitations

- **Candidate triage only**: Verdicts classify patterns as `Possible Planet Signal` (`score >= 0.50`) or `Other Signal` (`score < 0.50`). A positive result does not confirm a physical exoplanet discovery.
- **Uncalibrated score**: Displayed percentages represent the model's raw sigmoid pattern-similarity score mapped to `0%`–`100%`, not a calibrated physical probability.
- **False positives & false negatives**: Eclipsing binary stars and stellar variability can mimic planetary dips, while noisy or sloped curves may fall below the cutoff.
- **Local explanations**: DeepSHAP attributions reflect local model sensitivity relative to reference transit curves (`assets/shap_background.npy`) and do not establish astrophysical causation.

## Repository Structure

```text
.
├── .streamlit/config.toml        # Light theme and UI preferences
├── app.py                          # Streamlit multipage entrypoint
├── assets/
│   ├── sample_light_curve.npy      # Built-in 201-point example light curve
│   ├── shap_background.npy         # Reference background set for DeepSHAP
│   └── screenshots/                # Application screenshots
├── components/
│   ├── charts.py                   # Light-curve and attribution plots
│   ├── results_view.py             # Verdict cards, notices, and explanation tables
│   └── theme.py                    # Shared CSS styling and status sidebar
├── configs/config.yaml             # Runtime model and validation defaults
├── pages/
│   ├── 1_Home.py                   # Overview and quick-start guidance
│   ├── 2_Analyze_Light_Curve.py    # Interactive upload, screening, and attribution
│   └── 3_About.py                  # Input contract, model scope, and citations
├── saved_models/
│   ├── exodetect_cnn.keras         # Trained Residual SE-Attention 1D CNN weights
│   └── model_metadata.json         # Verified checkpoint metadata and checksum
├── services/
│   ├── inference_service.py        # Screening and attribution orchestration
│   ├── input_validator.py          # Strict array and CSV validation
│   ├── logging_utils.py            # Runtime file/stream logger setup
│   └── model_loader.py             # Thread-safe cached model and metadata access
├── src/
│   ├── explainability.py           # DeepSHAP attribution computation
│   ├── inference.py                # Standalone predictor and CLI entrypoint
│   ├── model.py                    # Model loading and custom layer/loss registration
│   └── preprocessing.py            # Shape normalization and finiteness checks
├── tests/                          # Automated unit and Streamlit UI tests
├── LICENSE                         # MIT License
├── requirements.txt                # Runtime dependencies
└── requirements-dev.txt            # Development and test dependencies
```

## Development & Testing

Install development dependencies and run the automated test suite:

```powershell
pip install -r requirements-dev.txt
pytest -v
```

## License

Released under the MIT License. See [`LICENSE`](LICENSE) for details.
