"""Step 4 - Collect every number cited in the report into one file.

Writes results/key_numbers.md (human-readable) and results/key_numbers.json.
Re-run after any change so the report text never drifts from the code.

Run:  python src/summarize.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURE_LABELS, GROUP_CV_LABEL, PROCESSED, RESULTS, TABLES  # noqa: E402


def md_table(df: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    """Minimal DataFrame -> Markdown table (avoids a tabulate dependency)."""
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        out.append("| " + " | ".join([str(idx)] + [fmt.format(v) for v in row]) + " |")
    return "\n".join(out)


def pct(a, b):
    return b / a - 1


def main() -> None:
    panel = pd.read_csv(PROCESSED / "analysis_panel_1999_2020.csv")
    nat = pd.read_csv(PROCESSED / "crc_national_1999_2020.csv").set_index("year")
    age = pd.read_csv(PROCESSED / "crc_national_ageband_1999_2020.csv")
    meat = pd.read_csv(PROCESSED / "usda_meat_per_capita_1909_2021.csv").set_index("year")
    ranking = pd.read_csv(PROCESSED / "state_early_change_ranking.csv")
    metrics = pd.read_csv(TABLES / "model_metrics.csv")
    imp = pd.read_csv(TABLES / "importance_groupcv.csv")
    imp_ho = pd.read_csv(TABLES / "importance_holdout_2017_2020.csv")
    abl = pd.read_csv(TABLES / "ablation_results.csv")
    ols = pd.read_csv(TABLES / "ols_coefficients.csv")
    primary_info = json.loads((TABLES / "primary_model.json").read_text())
    primary = primary_info["primary_model"]

    k: dict = {}
    # --- National trends ------------------------------------------------------
    g = panel.groupby("year")[["crc_early_cases", "crc_early_population"]].sum()
    early = g.crc_early_cases / g.crc_early_population * 1e5
    k["crc_age_adj"] = {y: round(nat.loc[y, "crc_age_adj_rate"], 1) for y in (1999, 2019, 2020)}
    k["crc_age_adj_change_1999_2020"] = round(pct(nat.loc[1999, "crc_age_adj_rate"], nat.loc[2020, "crc_age_adj_rate"]), 3)
    k["crc_age_adj_change_1999_2019"] = round(pct(nat.loc[1999, "crc_age_adj_rate"], nat.loc[2019, "crc_age_adj_rate"]), 3)
    k["early_rate"] = {y: round(early.loc[y], 1) for y in (1999, 2019, 2020)}
    k["early_change_1999_2020"] = round(pct(early.loc[1999], early.loc[2020]), 3)
    k["early_change_1999_2019"] = round(pct(early.loc[1999], early.loc[2019]), 3)
    k["early_cases"] = {y: int(g.loc[y, "crc_early_cases"]) for y in (1999, 2019, 2020)}
    piv = age.pivot(index="year", columns="age_band", values="crc_crude_rate")
    k["age_band_change_1999_2020"] = {b: round(pct(piv.loc[1999, b], piv.loc[2020, b]), 3) for b in piv.columns}
    k["red_meat_lb"] = {y: round(meat.loc[y, "red_meat_lb_pc"], 1) for y in (1999, 2014, 2020)}
    k["red_meat_change_1999_2020"] = round(pct(meat.loc[1999, "red_meat_lb_pc"], meat.loc[2020, "red_meat_lb_pc"]), 3)
    k["poultry_lb"] = {y: round(meat.loc[y, "poultry_lb_pc"], 1) for y in (1999, 2020)}
    k["poultry_change_1999_2020"] = round(pct(meat.loc[1999, "poultry_lb_pc"], meat.loc[2020, "poultry_lb_pc"]), 3)

    series = nat[["crc_age_adj_rate"]].join(early.rename("early")).join(meat[["red_meat_lb_pc"]]).loc[1999:2020]
    k["corr_levels_redmeat_vs_crc"] = round(series.crc_age_adj_rate.corr(series.red_meat_lb_pc), 2)
    k["corr_levels_redmeat_vs_early"] = round(series.early.corr(series.red_meat_lb_pc), 2)
    d = series.diff().dropna()
    k["corr_diff_redmeat_vs_crc"] = round(d.crc_age_adj_rate.corr(d.red_meat_lb_pc), 2)
    k["corr_diff_redmeat_vs_early"] = round(d.early.corr(d.red_meat_lb_pc), 2)

    # --- States ---------------------------------------------------------------
    k["states_increased"] = int((ranking.early_change > 0).sum())
    k["states_total"] = len(ranking)
    k["mean_state_change"] = round(ranking.early_change.mean(), 2)
    k["top5_states"] = ranking.head(5)[["state_abbr", "early_change"]].round(2).values.tolist()
    k["declining_states"] = ranking[ranking.early_change <= 0][["state_abbr", "early_change"]].round(2).values.tolist()

    # --- Hospitals ------------------------------------------------------------
    h = panel.dropna(subset=["hospitals_per100k"])
    k["hcup_states"] = int(h.state_abbr.nunique())
    k["hcup_state_years"] = len(h)
    k["hcup_states_never"] = 51 - k["hcup_states"]
    by = (h.sort_values("year").groupby("state_abbr")
          .agg(n=("year", "size"), h0=("hospitals_per100k", "first"), h1=("hospitals_per100k", "last"),
               e0=("crc_early_rate", "first"), e1=("crc_early_rate", "last")))
    by = by[by.n >= 5]
    by["h_chg"] = by.h1 / by.h0 - 1
    by["e_chg"] = by.e1 - by.e0
    rho, p = spearmanr(by.h_chg, by.e_chg)
    k["hosp_within_state_median_change"] = round(by.h_chg.median(), 3)
    k["hosp_change_vs_early_change_spearman"] = {"rho": round(rho, 2), "p": round(p, 2), "states": len(by)}
    y20 = h[h.year == 2020].dropna(subset=["crc_early_rate"])
    rho2, p2 = spearmanr(y20.hospitals_per100k, y20.crc_early_rate)
    k["hosp_level_vs_early_2020_spearman"] = {"rho": round(rho2, 2), "p": round(p2, 2), "states": len(y20)}

    # --- Models ---------------------------------------------------------------
    k["model_rows"] = primary_info["n_rows"]
    k["primary_model"] = primary
    k["selection_rule"] = primary_info["rule"]

    def r(model, val, col="r2"):
        return round(float(metrics[(metrics.model == model) & (metrics.validation == val)][col].iloc[0]), 3)

    k["primary_metrics"] = {v: {"r2": r(primary, v), "mae": r(primary, v, "mae")} for v in metrics.validation.unique()}

    def ab(sample, spec, val):
        return float(abl[(abl["sample"] == sample) & (abl.spec == spec) & (abl.validation == val)].r2.iloc[0])

    k["ablation_delta_r2"] = {}
    for val in [GROUP_CV_LABEL, "Temporal holdout 2017-2019", "Temporal holdout 2017-2020"]:
        k["ablation_delta_r2"][val] = {
            "remove_meat": round(ab("All states", "Without meat availability", val) - ab("All states", "Full feature set", val), 3),
            "remove_baseline": round(ab("All states", "Without state baseline rate", val) - ab("All states", "Full feature set", val), 3),
            "add_hospitals_SID_only": round(ab("HCUP SID states only", "Full feature set + hospitals per 100k", val)
                                            - ab("HCUP SID states only", "Full feature set", val), 3),
        }
    total = imp.importance_mean.clip(lower=0).sum()
    k["importance_share_groupcv"] = {r_.feature: round(max(r_.importance_mean, 0) / total, 3) for r_ in imp.itertuples()}

    (RESULTS / "key_numbers.json").write_text(json.dumps(k, indent=2))

    # --- Markdown -------------------------------------------------------------
    wide = metrics.pivot(index="model", columns="validation", values="r2")
    wide = wide[[GROUP_CV_LABEL, "Temporal holdout 2017-2019", "Temporal holdout 2020", "Temporal holdout 2017-2020"]]
    mae = metrics.pivot(index="model", columns="validation", values="mae")[wide.columns]
    ka = k["ablation_delta_r2"]
    lines = [
        "# Key numbers for the report",
        "",
        "_Auto-generated by `src/summarize.py`. Do not edit by hand; re-run `bash run_all.sh`._",
        "",
        "## 1. National trends (1999 → 2020)",
        f"- Age-adjusted CRC incidence, all ages: **{k['crc_age_adj'][1999]} → {k['crc_age_adj'][2020]}** per 100,000 "
        f"(**{k['crc_age_adj_change_1999_2020']:+.0%}**); 1999 → 2019 (pre-pandemic): {k['crc_age_adj'][2019]} "
        f"({k['crc_age_adj_change_1999_2019']:+.0%}).",
        f"- Early-onset CRC (ages 20–49, crude): **{k['early_rate'][1999]} → {k['early_rate'][2020]}** per 100,000 "
        f"(**{k['early_change_1999_2020']:+.0%}**); 2019 peak {k['early_rate'][2019]} ({k['early_change_1999_2019']:+.0%}). "
        f"Cases: {k['early_cases'][1999]:,} → {k['early_cases'][2020]:,}.",
        f"- By age band (1999 → 2020): " + ", ".join(f"{b}: {v:+.0%}" for b, v in k["age_band_change_1999_2020"].items()) + ".",
        f"- Red meat availability: **{k['red_meat_lb'][1999]} → {k['red_meat_lb'][2020]}** lb/person/yr "
        f"(**{k['red_meat_change_1999_2020']:+.0%}**; low of {k['red_meat_lb'][2014]} in 2014). "
        f"Poultry: {k['poultry_lb'][1999]} → {k['poultry_lb'][2020]} ({k['poultry_change_1999_2020']:+.0%}).",
        f"- Correlation, red meat vs. all-ages CRC: levels r = {k['corr_levels_redmeat_vs_crc']}, "
        f"year-over-year changes r = {k['corr_diff_redmeat_vs_crc']}. Red meat vs. early-onset CRC: levels "
        f"r = {k['corr_levels_redmeat_vs_early']}, changes r = {k['corr_diff_redmeat_vs_early']}. "
        "(Level correlations are driven by shared time trends.)",
        "",
        "## 2. States",
        f"- Early-onset CRC rose in **{k['states_increased']} of {k['states_total']}** states; mean state change "
        f"**+{k['mean_state_change']}** per 100,000.",
        "- Largest increases: " + ", ".join(f"{s} (+{v})" for s, v in k["top5_states"]) + ".",
        "- Flat or declining: " + ", ".join(f"{s} ({v:+})" for s, v in k["declining_states"]) + ".",
        "",
        "## 3. Hospital supply (HCUP SID)",
        f"- Coverage: {k['hcup_states']} states, {k['hcup_state_years']} state-years; "
        f"{k['hcup_states_never']} states never appear (unbalanced panel).",
        f"- Median within-state change in SID hospitals per 100k (first → last year, states with ≥5 years): "
        f"**{k['hosp_within_state_median_change']:+.1%}**.",
        f"- Within-state change in hospital density vs. change in early-onset CRC: Spearman ρ = "
        f"{k['hosp_change_vs_early_change_spearman']['rho']} (p = {k['hosp_change_vs_early_change_spearman']['p']}, "
        f"{k['hosp_change_vs_early_change_spearman']['states']} states).",
        f"- 2020 hospital density vs. 2020 early-onset rate: Spearman ρ = {k['hosp_level_vs_early_2020_spearman']['rho']} "
        f"(p = {k['hosp_level_vs_early_2020_spearman']['p']}, {k['hosp_level_vs_early_2020_spearman']['states']} states).",
        f"- Adding hospitals per 100k to the model (SID states only) changes R² by "
        f"{ka[GROUP_CV_LABEL]['add_hospitals_SID_only']:+.3f} (unseen states) and "
        f"{ka['Temporal holdout 2017-2020']['add_hospitals_SID_only']:+.3f} (2017–2020 forecast).",
        "",
        "## 4. Prediction model (outcome: state-year early-onset CRC rate)",
        f"- Modeling rows: {k['model_rows']:,} state-years (2000–2020; each state's baseline year excluded to avoid leakage).",
        f"- **Primary model: {primary}** — selection rule: {k['selection_rule']}.",
        "",
        "R² by model and validation design:",
        "",
        md_table(wide),
        "",
        "MAE (cases per 100,000):",
        "",
        md_table(mae, "{:.2f}"),
        "",
        f"Permutation importance ({primary}, out-of-sample across GroupKFold folds; share of total positive importance):",
        "",
        "| Feature | Drop in R² | Share |",
        "|---|---|---|",
        *[f"| {FEATURE_LABELS.get(x.feature, x.feature)} | {x.importance_mean:.3f} ± {x.importance_std:.3f} | "
          f"{k['importance_share_groupcv'][x.feature]:.0%} |" for x in imp.itertuples()],
        "",
        f"Permutation importance on the 2017–2020 holdout (year ≈ 0 because tree models cannot extrapolate time): "
        + ", ".join(f"{FEATURE_LABELS.get(x.feature, x.feature)} {x.importance_mean:.3f}" for x in imp_ho.itertuples()) + ".",
        "",
        "Ablations (change in R² vs. full model):",
        "",
        "| Change | Unseen states | 2017–2019 | 2017–2020 |",
        "|---|---|---|---|",
        *[f"| {lab} | {ka[GROUP_CV_LABEL][key]:+.3f} | {ka['Temporal holdout 2017-2019'][key]:+.3f} | "
          f"{ka['Temporal holdout 2017-2020'][key]:+.3f} |"
          for key, lab in [("remove_meat", "Remove meat availability"), ("remove_baseline", "Remove state baseline rate"),
                           ("add_hospitals_SID_only", "Add hospitals per 100k (SID states only)")]],
        "",
        "OLS coefficients (all modeling rows; per 1 SD of each numeric predictor, region vs. Midwest; "
        "95% CI clustered by state; associations, not causal effects):",
        "",
        "| Term | Coef. | 95% CI | p | VIF |",
        "|---|---|---|---|---|",
        *[f"| {FEATURE_LABELS.get(x.term, x.term)} | {x.coef_per_sd:+.2f} | {x.ci_low:+.2f} to {x.ci_high:+.2f} | "
          f"{x.p_value:.3f} | {'' if pd.isna(x.vif) else f'{x.vif:.1f}'} |" for x in ols.itertuples()],
        "",
    ]
    (RESULTS / "key_numbers.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
