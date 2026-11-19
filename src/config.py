"""Project-wide paths and modeling settings (single source of truth)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Data
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"

# Results
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

for _d in (INTERIM, PROCESSED, TABLES, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

PANEL_FILE = PROCESSED / "analysis_panel_1999_2020.csv"

# ---------------------------------------------------------------------------
# Modeling
# ---------------------------------------------------------------------------
TARGET = "crc_early_rate"  # state-year crude CRC rate, ages 20-49, per 100,000

MEAT_FEATURES = ["red_meat_lb_pc", "poultry_lb_pc"]
NUMERIC = [
    "year",
    "crc_early_rate_baseline",  # state's first observed rate (usually 1999)
    *MEAT_FEATURES,
    "smoking_pct",
    "obesity_pct",
    "uninsured_pct",
    "log_population",
]
CATEGORICAL = ["region"]

# Temporal validation designs: (label, train condition, test condition)
TEMPORAL_SPLITS = [
    ("Temporal holdout 2017-2019", lambda y: y <= 2016, lambda y: (y >= 2017) & (y <= 2019)),
    ("Temporal holdout 2020", lambda y: y <= 2019, lambda y: y == 2020),
    ("Temporal holdout 2017-2020", lambda y: y <= 2016, lambda y: y >= 2017),
]
GROUP_CV_LABEL = "5-fold GroupKFold (by state)"
N_FOLDS = 5
SEED = 42

FEATURE_LABELS = {
    "crc_early_rate_baseline": "State baseline rate",
    "year": "Year",
    "obesity_pct": "Adult obesity (%)",
    "log_population": "Population (log)",
    "smoking_pct": "Adult smoking (%)",
    "region": "Census region",
    "uninsured_pct": "Uninsured (%)",
    "poultry_lb_pc": "Poultry availability",
    "red_meat_lb_pc": "Red meat availability",
    "hospitals_per100k": "Hospitals per 100k",
}
