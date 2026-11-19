# Meat, Hospitals, and Colorectal Cancer in the U.S., 1999–2020

DS 5003 · Healthcare Data Science · Group project — reproducible analysis package

**Research question.** How did U.S. red meat availability and colorectal cancer (CRC) incidence change together from 1999 to 2020? Can state-level factors predict the rising rate of **early-onset CRC (ages 20–49)**, and do meat availability or hospital supply add predictive value?

**Target audience.** Director, Division of Cancer Prevention and Control, CDC.

---

## Quick start (about 3 minutes)

```bash
# 1. From this folder, create an environment (any Python 3.10–3.12)
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Rebuild everything from the raw data
bash run_all.sh                        # or: bash run_all.sh --no-notebooks
```

Already using conda? `conda activate <env>` and `pip install -r requirements.txt` work the same way.
On macOS, if `import xgboost` fails with a `libomp` error, run `brew install libomp`.

**Optional:** Ghostscript (`brew install ghostscript`) re-extracts the HCUP PDF text from the raw PDFs. Without it, the pipeline uses the included copies in `data/interim/hcup_text/` (identical output).

### Or run step by step

| Step | Command | Reads | Writes |
|---|---|---|---|
| 1. Clean and merge data | `python src/data_prep.py` | `data/raw/` | `data/processed/` (panel, tidy CSVs, data dictionary) |
| 2. Fit and validate models | `python src/models.py` | `data/processed/` | `results/tables/` |
| 3. Make figures | `python src/figures.py` | `data/processed/`, `results/tables/` | `results/figures/` |
| 4. Collect report numbers | `python src/summarize.py` | everything above | `results/key_numbers.md`, `.json` |
| 5. Notebooks (narrative) | open `notebooks/01…05` in Jupyter, run top to bottom | same as above | displays results |

Run steps 1–4 in order; the notebooks need step 1 to have run, and notebooks 04–05 also read the step 2 tables.

---

## Folder layout

```
DS-5003-group-4-Project/
├── README.md                 ← you are here
├── requirements.txt
├── run_all.sh                ← one command rebuilds everything
├── data/
│   ├── README.md             ← sources, provenance, caveats
│   ├── raw/                  ← original downloads (read-only) + SHA256SUMS.txt
│   ├── interim/hcup_text/    ← text extracted from HCUP PDFs
│   └── processed/            ← analysis panel + tidy CSVs + data_dictionary.csv
├── src/                      ← all logic lives here (single source of truth)
│   ├── config.py             ← paths, outcome, feature list, validation splits
│   ├── data_prep.py          ← step 1
│   ├── models.py             ← step 2: 6 models, validation, importance, ablations
│   ├── figures.py            ← step 3
│   └── summarize.py          ← step 4
├── notebooks/                ← narrative walkthroughs that call src/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_modeling.ipynb     ← 6-model comparison, importance, ablations
│   ├── 04_gam_model.ipynb    ← GAM deep-dive (adapted from Paul)
│   ├── 05_xgboost_model.ipynb← tuned XGBoost deep-dive (adapted from Paul)
│   └── 06_linear_regression_model.ipynb ← OLS deep-dive + coefficients (adapted from Michael)
├── results/
│   ├── key_numbers.md        ← START HERE when writing the report
│   ├── tables/               ← metrics, predictions, importance, ablations
│   └── figures/              ← fig1–fig7 (300 dpi PNG)
├── references/               ← background papers cited in the report
├── latex/                    ← final report: report.tex + figures/ (upload to Overleaf)
├── original_datasets/, SOURCES/, OTHER/   ← earlier project files (not used by the pipeline)
└── Instructions.pdf
```

`data/` also keeps the group's earlier spreadsheets (e.g. `Meat-Statistics.xlsx`, `analysis_merged.csv`); the pipeline reads only `data/raw/`.

**Report.** `latex/report.tex` is the 6-page final report. Its figures are copies of `results/figures/fig1`–`fig4` and `fig6`. If you rebuild the pipeline, refresh them with
`cp results/figures/fig{1_national_trends,2_age_specific,3_states_hospitals,4_model,6_ablation}.png latex/figures/`
and copy any changed numbers from `results/key_numbers.md`.

---

## Writing the report: where to find each result

| Report section | Figure | Table / file |
|---|---|---|
| National trends: overall CRC down, early-onset up, meat roughly flat | `fig1_national_trends.png` | `key_numbers.md` §1 |
| Age pattern | `fig2_age_specific.png` | `data/processed/crc_national_ageband_1999_2020.csv` |
| States and hospital supply | `fig3_states_hospitals.png` | `data/processed/state_early_change_ranking.csv`, `key_numbers.md` §2–3 |
| Model results (primary model) | `fig4_model.png` | `results/tables/model_metrics.csv`, `importance_groupcv.csv` |
| Model comparison (6 models) | `fig5_model_comparison.png` | `results/tables/model_metrics_r2_wide.csv` |
| Does meat or hospital supply add value? | `fig6_ablation.png` | `results/tables/ablation_results.csv` |
| GAM response curves (supplementary) | `fig7_gam_responses.png` | `results/tables/gam_response_curves.csv` |

### Headline results (from `results/key_numbers.md`)

- Age-adjusted CRC fell **40%** (56.0 → 33.8 per 100,000, 1999–2020). Early-onset CRC (20–49) rose **35%** (9.6 → 12.9), and rose in **48 of 51** states.
- Red meat availability fell only **9%** (165.9 → 151.2 lb/person/yr); poultry rose 21%.
- All six models explain about half of the variation in early-onset CRC across states they have not seen (R² 0.48–0.51). The primary model, **tuned XGBoost**, reaches R² **0.51** on unseen states, **0.47** forecasting 2017–2019, and **0.27** in 2020 (pandemic year).
- **Obesity**, the state's **baseline rate**, and the **year trend** carry about 80% of the predictive signal. **Red meat availability adds roughly nothing**: removing both meat variables lowers R² by at most 0.015.
- **Hospital supply** is nearly flat within states (median −5%). Its changes are unrelated to changes in early-onset CRC (ρ = 0.22, p = 0.22). Adding it to the model changes R² by at most 0.024.

---

## Methods summary

- **Unit of analysis:** state-year (50 states + DC). Models use 2000–2020 (1,061 rows).
- **Outcome:** crude CRC incidence per 100,000 among adults aged 20–49.
- **Features:** year, state baseline rate, red meat and poultry availability (national), adult smoking, obesity, uninsured (BRFSS), log population, Census region.
- **Models:** OLS linear regression, Ridge, GAM (penalized cubic splines), random forest, histogram gradient boosting, tuned XGBoost.
- **Validation:** 5-fold GroupKFold by state (unseen states), plus temporal holdouts: train ≤2016 → test 2017–2019; train ≤2019 → test 2020; train ≤2016 → test 2017–2020.
- **Preprocessing:** imputation, scaling, and splines are fit inside each training fold. XGBoost hyperparameters are tuned with nested CV, using training data only.
- **Primary model rule:** best mean R² across GroupKFold and the 2017–2019 holdout. 2020 is excluded from the rule because of pandemic disruption.
- **Interpretation:** out-of-sample permutation importance on held-out states, plus with/without ablations for meat, baseline, and hospitals.

## Changes from the earlier analysis (previous version of this repo)

1. **Leakage fix.** The baseline feature equals the outcome in each state's first year, so that row is now excluded. Cross-state R² went from about 0.53 to about 0.50; the earlier figure was slightly optimistic.
2. **One metric table.** The old Figure 4b showed R² = 0.35 for a 2017–2020 holdout that wasn't in the metrics table. Every R² now comes from `model_metrics.csv`, which includes that design.
3. **Honest importance.** Importance used to be computed in-sample on a model trained on all data. It is now computed out-of-sample on held-out states.
4. **Hospitals tested.** Hospital supply was in the research question but not in any model. It is now tested with correlations and a model ablation on the 36 states with HCUP data.
5. **Paul's GAM and XGBoost and Michael's OLS** are built into the same pipeline, so all six models share data, features, and validation designs. On the corrected panel, OLS scores R² 0.50 on unseen states (0.535 in the original notebook, which still had the baseline leak) and 0.29 for 2017–2019. Its state-clustered coefficients are in `results/tables/ols_coefficients.csv`.
6. **HCUP PDF extraction is reproducible** from the raw PDFs (Ghostscript), with output identical to the earlier text files.
7. **Figures** use a consistent, colorblind-checked palette, and counts are computed rather than hard-coded.
8. **Automatic checks:** data validation runs on every build; `summarize.py` regenerates every quoted number.

## Limitations

- **Ecological design:** state-year aggregates cannot link individual diet to individual cancer.
- **National exposure:** meat availability doesn't vary across states, so its effect can't be separated from the year trend. Its "near-zero importance" means it adds no predictive value, *not* that meat is harmless.
- **No screening variable**, although screening is a major driver of overall CRC trends.
- **Unbalanced HCUP panel**: 15 states never appear.
- **2020** is pandemic-affected and reported separately.

## References (background)

- Zeng L, et al. Trends in processed meat, unprocessed red meat, poultry, and fish consumption in the United States, 1999–2016. *J Acad Nutr Diet.* 2019. (`references/Zeng_2019_NHANES_meat_trends.pdf`)
- Bouvard V, et al. Carcinogenicity of consumption of red and processed meat. *Lancet Oncol.* 2015;16(16):1599–1600. (`references/IARC_2015_Lancet_Oncology_red_processed_meat.zip`)
- Data sources: see `data/README.md`.
