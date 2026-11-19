"""Step 2 - Modeling early-onset (ages 20-49) colorectal cancer incidence.

Question: can state-level structural and modifiable factors predict the
state-year CRC rate among adults aged 20-49, and do national meat
availability or hospital supply add predictive value?

Six models are compared with identical features and validation designs:
  * Linear regression (OLS)         (unpenalized baseline; from Michael's notebook 07)
  * Ridge regression                (penalized linear)
  * GAM (penalized cubic splines)   (non-linear but additive; from Paul's notebook 04)
  * Random forest
  * Histogram gradient boosting     (HGB)
  * XGBoost (tuned, nested)         (from Paul's notebook 06)

Validation
  * 5-fold GroupKFold by state       -> generalization to states the model has not seen
  * Temporal holdouts (train on earlier years only):
      - 2017-2019 (train <= 2016)
      - 2020      (train <= 2019; pandemic year)
      - 2017-2020 (train <= 2016; the holdout shown in Figure 4b)

Leakage control: ``crc_early_rate_baseline`` is each state's first observed
rate (usually 1999).  The baseline year row is excluded from every model so
that the baseline is always a strictly *earlier* observation.

Run:  python src/models.py        (writes results/tables/*.csv)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    CATEGORICAL,
    GROUP_CV_LABEL,
    MEAT_FEATURES,
    N_FOLDS,
    NUMERIC,
    PANEL_FILE,
    SEED,
    TABLES,
    TARGET,
    TEMPORAL_SPLITS,
)

try:
    from xgboost import XGBRegressor

    HAVE_XGB = True
except ImportError:  # pragma: no cover
    HAVE_XGB = False

MODEL_NAMES = ["Linear regression (OLS)", "Ridge regression", "GAM (penalized splines)", "Random forest",
               "Histogram gradient boosting", "XGBoost (tuned)"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_model_data(require_hospitals: bool = False) -> pd.DataFrame:
    """Modeling rows: non-missing outcome, baseline year excluded."""
    df = pd.read_csv(PANEL_FILE)
    df = df.dropna(subset=[TARGET])
    df = df[~df.is_baseline_year].copy()
    df["region"] = df["region"].fillna("Unknown")
    if require_hospitals:
        df = df.dropna(subset=["hospitals_per100k"])
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------
def _onehot() -> OneHotEncoder:
    return OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)


def _linear_prep(numeric, categorical) -> ColumnTransformer:
    return ColumnTransformer(
        [("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                           ("scale", StandardScaler())]), list(numeric)),
         ("cat", _onehot(), list(categorical))],
        remainder="drop",
    )


def _gam_prep(numeric, categorical) -> ColumnTransformer:
    """One cubic-spline basis per numeric predictor (additive model)."""
    blocks = [
        (f"s_{f}", Pipeline([("impute", SimpleImputer(strategy="median")),
                             ("spline", SplineTransformer(n_knots=6, degree=3, include_bias=False,
                                                          extrapolation="constant"))]), [f])
        for f in numeric
    ]
    return ColumnTransformer(blocks + [("cat", _onehot(), list(categorical))],
                             remainder="drop", sparse_threshold=0)


XGB_CANDIDATES = [  # small grid from Paul's notebook 06
    dict(max_depth=2, n_estimators=180, learning_rate=0.03, min_child_weight=5,
         subsample=0.85, colsample_bytree=0.85, reg_lambda=5),
    dict(max_depth=2, n_estimators=300, learning_rate=0.03, min_child_weight=5,
         subsample=0.90, colsample_bytree=0.90, reg_lambda=10),
    dict(max_depth=3, n_estimators=180, learning_rate=0.05, min_child_weight=3,
         subsample=0.85, colsample_bytree=0.85, reg_lambda=5),
    dict(max_depth=3, n_estimators=300, learning_rate=0.03, min_child_weight=3,
         subsample=0.90, colsample_bytree=0.90, reg_lambda=10),
    dict(max_depth=4, n_estimators=160, learning_rate=0.05, min_child_weight=5,
         subsample=0.85, colsample_bytree=0.85, reg_lambda=10),
]


class TunedXGB(BaseEstimator, RegressorMixin):
    """XGBoost whose hyperparameters are chosen using training data only.

    tuning="group": inner 3-fold GroupKFold by state (used inside the outer
                    state-grouped CV, i.e. nested CV).
    tuning="time":  train on years < (last_year - 3), validate on the last
                    four training years (used for temporal holdouts).
    """

    def __init__(self, numeric=None, categorical=None, tuning="time", n_jobs=2):
        self.numeric = numeric
        self.categorical = categorical
        self.tuning = tuning
        self.n_jobs = n_jobs

    def _make(self, params):
        prep = ColumnTransformer(
            [("num", SimpleImputer(strategy="median"), list(self.numeric)),
             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(self.categorical))],
            remainder="drop",
        )
        model = XGBRegressor(objective="reg:squarederror", tree_method="hist",
                             random_state=SEED, n_jobs=self.n_jobs, verbosity=0, **params)
        return Pipeline([("prep", prep), ("model", model)])

    def _score(self, params, X, y, splits):
        errs = []
        for tr, va in splits:
            m = self._make(params).fit(X.iloc[tr], y.iloc[tr])
            errs.append(mean_absolute_error(y.iloc[va], m.predict(X.iloc[va])))
        return float(np.mean(errs))

    def fit(self, X, y, groups=None):
        X = X.reset_index(drop=True)
        y = pd.Series(np.asarray(y))
        if self.tuning == "group":
            splits = list(GroupKFold(n_splits=3).split(X, y, groups=np.asarray(groups)))
            self.tuned_on_ = "inner 3-fold GroupKFold"
        else:
            years = X["year"].to_numpy()
            start = int(years.max()) - 3
            splits = [(np.where(years < start)[0], np.where(years >= start)[0])]
            self.tuned_on_ = f"train <{start}, validate {start}-{int(years.max())}"
        self.scores_ = [self._score(p, X, y, splits) for p in XGB_CANDIDATES]
        self.best_index_ = int(np.argmin(self.scores_))
        self.pipeline_ = self._make(XGB_CANDIDATES[self.best_index_]).fit(X, y)
        return self

    def predict(self, X):
        return self.pipeline_.predict(X)


def make_model(name: str, numeric=NUMERIC, categorical=CATEGORICAL, tuning: str = "time"):
    if name == "Linear regression (OLS)":
        return Pipeline([("prep", _linear_prep(numeric, categorical)), ("model", LinearRegression())])
    if name == "Ridge regression":
        return Pipeline([("prep", _linear_prep(numeric, categorical)),
                         ("model", RidgeCV(alphas=np.logspace(-2, 3, 30)))])
    if name == "GAM (penalized splines)":
        return Pipeline([("prep", _gam_prep(numeric, categorical)), ("model", Ridge(alpha=10.0))])
    if name == "Random forest":
        return Pipeline([("prep", _linear_prep(numeric, categorical)),
                         ("model", RandomForestRegressor(n_estimators=500, min_samples_leaf=5,
                                                         random_state=SEED, n_jobs=-1))])
    if name == "Histogram gradient boosting":
        return Pipeline([("prep", _linear_prep(numeric, categorical)),
                         ("model", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                                 max_depth=3, min_samples_leaf=20,
                                                                 random_state=SEED))])
    if name == "XGBoost (tuned)":
        if not HAVE_XGB:
            raise ImportError("xgboost is not installed: pip install xgboost")
        return TunedXGB(numeric=numeric, categorical=categorical, tuning=tuning)
    raise ValueError(name)


def available_models() -> list[str]:
    return [m for m in MODEL_NAMES if HAVE_XGB or m != "XGBoost (tuned)"]


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _fit(model, X, y, groups=None):
    if isinstance(model, TunedXGB):
        return model.fit(X, y, groups=groups)
    return model.fit(X, y)


def _row(model, validation, y, pred, **extra):
    return {"model": model, "validation": validation, "r2": r2_score(y, pred),
            "mae": mean_absolute_error(y, pred), "n": len(y), **extra}


def group_cv(name, df, numeric=NUMERIC, categorical=CATEGORICAL):
    """Out-of-fold predictions from 5-fold GroupKFold by state."""
    X, y, g = df[numeric + categorical], df[TARGET], df.state_abbr
    pred = np.full(len(df), np.nan)
    tuning = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=N_FOLDS).split(X, y, g), start=1):
        m = _fit(make_model(name, numeric, categorical, tuning="group"),
                 X.iloc[tr], y.iloc[tr], g.iloc[tr])
        pred[te] = m.predict(X.iloc[te])
        if isinstance(m, TunedXGB):
            tuning.append({"evaluation": f"GroupKFold fold {fold}", "candidate": m.best_index_,
                           "tuned_on": m.tuned_on_, "inner_mae": min(m.scores_)})
    return pred, tuning


def temporal(name, df, train_rule, test_rule, numeric=NUMERIC, categorical=CATEGORICAL):
    X, y = df[numeric + categorical], df[TARGET]
    tr, te = train_rule(df.year), test_rule(df.year)
    m = _fit(make_model(name, numeric, categorical, tuning="time"), X[tr], y[tr])
    return m, te, m.predict(X[te])


def evaluate_all(df: pd.DataFrame, numeric=NUMERIC, categorical=CATEGORICAL, models=None):
    """Metrics, predictions and tuning log for every model and validation design."""
    rows, preds, tuning_log, fitted = [], [], [], {}
    for name in models or available_models():
        print(f"  {name} ...", flush=True)
        oof, tun = group_cv(name, df, numeric, categorical)
        rows.append(_row(name, GROUP_CV_LABEL, df[TARGET], oof))
        preds.append(df[["state_abbr", "year", TARGET]].assign(model=name, validation=GROUP_CV_LABEL,
                                                               prediction=oof))
        tuning_log += [dict(t, model=name) for t in tun]
        for label, train_rule, test_rule in TEMPORAL_SPLITS:
            m, te, p = temporal(name, df, train_rule, test_rule, numeric, categorical)
            rows.append(_row(name, label, df.loc[te, TARGET], p))
            preds.append(df.loc[te, ["state_abbr", "year", TARGET]].assign(model=name, validation=label,
                                                                           prediction=p))
            if isinstance(m, TunedXGB):
                tuning_log.append({"evaluation": label, "candidate": m.best_index_,
                                   "tuned_on": m.tuned_on_, "inner_mae": min(m.scores_), "model": name})
            fitted[(name, label)] = m
    metrics = pd.DataFrame(rows)
    predictions = pd.concat(preds, ignore_index=True)
    predictions["residual"] = predictions[TARGET] - predictions["prediction"]
    return metrics, predictions, pd.DataFrame(tuning_log), fitted


def select_primary(metrics: pd.DataFrame) -> str:
    """Selection rule (stated in advance): best mean R² across the state-grouped
    CV and the 2017-2019 temporal holdout.  2020 is excluded because pandemic
    disruption makes it unrepresentative."""
    keep = metrics[metrics.validation.isin([GROUP_CV_LABEL, "Temporal holdout 2017-2019"])]
    return keep.groupby("model").r2.mean().idxmax()


# ---------------------------------------------------------------------------
# Interpretation: permutation importance, ablations, GAM response curves
# ---------------------------------------------------------------------------
def importance_group_cv(name, df, numeric=NUMERIC, categorical=CATEGORICAL, n_repeats=10):
    """Out-of-sample permutation importance averaged over GroupKFold test folds.

    Each fold's model is scored only on states it never saw, so importance
    reflects generalizable signal (and, unlike the temporal holdout, year is
    inside the training range so its importance is not forced to zero)."""
    X, y, g = df[numeric + categorical], df[TARGET], df.state_abbr
    res, weights = [], []
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(X, y, g):
        m = _fit(make_model(name, numeric, categorical, tuning="group"), X.iloc[tr], y.iloc[tr], g.iloc[tr])
        pi = permutation_importance(m, X.iloc[te], y.iloc[te], scoring="r2",
                                    n_repeats=n_repeats, random_state=SEED, n_jobs=1)
        res.append(pi.importances)  # (features, repeats)
        weights.append(len(te))
    allimp = np.concatenate(res, axis=1)
    w = np.repeat(np.array(weights, float), n_repeats)
    mean = (allimp * w).sum(axis=1) / w.sum()
    std = np.sqrt(((allimp - mean[:, None]) ** 2 * w).sum(axis=1) / w.sum())
    return (pd.DataFrame({"feature": X.columns, "importance_mean": mean, "importance_std": std})
            .sort_values("importance_mean", ascending=False).reset_index(drop=True))


def importance_holdout(model, df, test_rule, numeric=NUMERIC, categorical=CATEGORICAL, n_repeats=30):
    te = test_rule(df.year)
    X, y = df.loc[te, numeric + categorical], df.loc[te, TARGET]
    pi = permutation_importance(model, X, y, scoring="r2", n_repeats=n_repeats,
                                random_state=SEED, n_jobs=1)
    return (pd.DataFrame({"feature": X.columns, "importance_mean": pi.importances_mean,
                          "importance_std": pi.importances_std})
            .sort_values("importance_mean", ascending=False).reset_index(drop=True))


def ablations(name: str) -> pd.DataFrame:
    """Does a feature group add predictive value?  Refit with/without it."""
    full = load_model_data()
    hosp = load_model_data(require_hospitals=True)
    no_meat = [f for f in NUMERIC if f not in MEAT_FEATURES]
    no_base = [f for f in NUMERIC if f != "crc_early_rate_baseline"]
    specs = [
        ("All states", "Full feature set", full, NUMERIC),
        ("All states", "Without meat availability", full, no_meat),
        ("All states", "Without state baseline rate", full, no_base),
        ("HCUP SID states only", "Full feature set", hosp, NUMERIC),
        ("HCUP SID states only", "Full feature set + hospitals per 100k", hosp, NUMERIC + ["hospitals_per100k"]),
    ]
    rows = []
    for sample, spec, data, numeric in specs:
        print(f"  ablation: {sample} | {spec}", flush=True)
        oof, _ = group_cv(name, data, numeric)
        rows.append(_row(name, GROUP_CV_LABEL, data[TARGET], oof, sample=sample, spec=spec,
                         states=data.state_abbr.nunique()))
        for label, train_rule, test_rule in TEMPORAL_SPLITS:
            if label == "Temporal holdout 2020":
                continue
            _, te, p = temporal(name, data, train_rule, test_rule, numeric)
            rows.append(_row(name, label, data.loc[te, TARGET], p, sample=sample, spec=spec,
                             states=data.state_abbr.nunique()))
    return pd.DataFrame(rows)


def gam_response_curves(df: pd.DataFrame, features=("obesity_pct", "smoking_pct", "red_meat_lb_pc")):
    """Fitted GAM response for one predictor with all others held at training medians
    (trained through 2016, as in Paul's notebook 04).  Associations, not causal effects."""
    train = df[df.year <= 2016]
    X = train[NUMERIC + CATEGORICAL]
    gam = make_model("GAM (penalized splines)").fit(X, train[TARGET])
    base = {f: float(X[f].median()) for f in NUMERIC}
    base["region"] = X["region"].mode().iloc[0]
    out = []
    for f in features:
        grid = np.linspace(X[f].quantile(0.05), X[f].quantile(0.95), 60)
        sample = pd.DataFrame([base] * len(grid))[NUMERIC + CATEGORICAL]
        sample[f] = grid
        out.append(pd.DataFrame({"feature": f, "value": grid, "predicted_rate": gam.predict(sample)}))
    return pd.concat(out, ignore_index=True)


def ols_coefficients(df: pd.DataFrame) -> pd.DataFrame:
    """OLS refit on all modeling rows (Michael's notebook 07): standardized
    coefficients, standard errors clustered by state, and VIFs for numeric terms.
    Associations in a prediction model, not causal effects."""
    import statsmodels.api as sm

    X = df[NUMERIC + CATEGORICAL]
    prep = _linear_prep(NUMERIC, CATEGORICAL).fit(X)
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    Z = pd.DataFrame(prep.transform(X), columns=names, index=df.index)
    fit = sm.OLS(df[TARGET], sm.add_constant(Z)).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df.state_abbr)[0]})
    ci = fit.conf_int()
    out = pd.DataFrame({"term": names, "coef_per_sd": fit.params[names].values,
                        "cluster_se": fit.bse[names].values, "ci_low": ci.loc[names, 0].values,
                        "ci_high": ci.loc[names, 1].values, "p_value": fit.pvalues[names].values})
    num = [c for c in names if c in NUMERIC]
    vif = {}
    for c in num:
        others = [o for o in num if o != c]
        r2 = LinearRegression().fit(Z[others], Z[c]).score(Z[others], Z[c])
        vif[c] = np.inf if r2 >= 1 else 1 / (1 - r2)
    out["vif"] = out.term.map(vif)
    return out.sort_values("coef_per_sd", key=np.abs, ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
def main() -> None:
    df = load_model_data()
    print(f"Modeling rows: {len(df):,} state-years, {df.state_abbr.nunique()} states, "
          f"{df.year.min()}-{df.year.max()} (baseline-year rows excluded)")

    print("Evaluating models:")
    metrics, predictions, tuning_log, fitted = evaluate_all(df)
    primary = select_primary(metrics)
    print(f"Primary model (best mean R², GroupKFold + 2017-2019): {primary}")

    print("Permutation importance ...")
    imp_cv = importance_group_cv(primary, df)
    holdout_label, _, holdout_test = TEMPORAL_SPLITS[2]
    imp_ho = importance_holdout(fitted[(primary, holdout_label)], df, holdout_test)

    print("Ablations ...")
    abl = ablations(primary)
    curves = gam_response_curves(df)
    ols_coef = ols_coefficients(df)

    metrics.round(4).to_csv(TABLES / "model_metrics.csv", index=False)
    wide = metrics.pivot(index="model", columns="validation", values="r2").reindex(available_models())
    wide.round(3).to_csv(TABLES / "model_metrics_r2_wide.csv")
    predictions.to_csv(TABLES / "model_predictions.csv", index=False)
    tuning_log.to_csv(TABLES / "xgboost_tuning_log.csv", index=False)
    imp_cv.to_csv(TABLES / "importance_groupcv.csv", index=False)
    imp_ho.to_csv(TABLES / "importance_holdout_2017_2020.csv", index=False)
    abl.round(4).to_csv(TABLES / "ablation_results.csv", index=False)
    curves.to_csv(TABLES / "gam_response_curves.csv", index=False)
    ols_coef.round(4).to_csv(TABLES / "ols_coefficients.csv", index=False)
    (TABLES / "primary_model.json").write_text(json.dumps({
        "primary_model": primary,
        "rule": "best mean R2 across 5-fold GroupKFold (by state) and temporal holdout 2017-2019",
        "n_rows": len(df), "n_states": int(df.state_abbr.nunique()),
        "years": [int(df.year.min()), int(df.year.max())],
    }, indent=2))

    pd.set_option("display.width", 160)
    print("\nR² by model and validation design:")
    print(wide.round(3).to_string())
    print("\nAblations:")
    print(abl.pivot_table(index=["sample", "spec"], columns="validation", values="r2").round(3).to_string())
    print(f"\nImportance (GroupKFold, {primary}):")
    print(imp_cv.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
