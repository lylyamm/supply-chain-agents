# Data sources

## M5 Forecasting - Accuracy (Walmart)

- **Source:** Kaggle competition "M5 Forecasting - Accuracy", https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
- **Provider:** Walmart, via the University of Nicosia (MOFC) and Kaggle
- **Downloaded:** 2026-12-07, file `m5-forecasting-accuracy.zip` (48,009,163 bytes)
- **sha256:** `0349ba38a2efd30d0f5acc6394c1110e140e1a990c650d7b5ca44c5b25dd12f5` (checked by `data/load_m5.py`)
- **Files used:** `calendar.csv`, `sales_train_evaluation.csv` (d_1 to d_1941), `sell_prices.csv`
- **Files not used:** `sales_train_validation.csv` (same series truncated at d_1913), `sample_submission.csv` (competition format only)

### License and terms of use

The data is governed by the Kaggle competition rules, which allow use for the competition,
academic research and non-commercial purposes, and forbid redistributing the data to people
who have not accepted the rules. This project is a non-commercial portfolio, so:

- the raw archive is **never committed**: `data/raw/` is listed in `.gitignore`;
- each user downloads the archive themselves after accepting the rules on Kaggle;
- only code and aggregated results derived from the data are published.

Third-party mirrors (for example a CC-BY-4.0 copy on Zenodo) were not used, because they are
not the official distribution and their license may not reflect the original terms.

### How to get the data

1. Sign in to Kaggle, open the competition page and accept the rules ("Join competition").
2. Download the archive ("Download All") and place it at `data/raw/m5-forecasting-accuracy.zip`.
3. Run `uv run data/load_m5.py`.
