"""Step 3 - Figures for the report and presentation.

Main report figures
  fig1_national_trends.png    meat availability and CRC trends (indexed)
  fig2_age_specific.png       CRC incidence by age band
  fig3_states_hospitals.png   state change in early-onset CRC; hospital supply
  fig4_model.png              primary model: importance + 2017-2020 holdout
Supplementary / presentation figures
  fig5_model_comparison.png   R² for all six models x three validation designs
  fig6_ablation.png           do meat availability / hospitals add predictive value?
  fig7_gam_responses.png      fitted GAM response curves (Paul's notebook 04)

Colour roles (validated for colour-vision deficiency):
  blue   = early-onset CRC / the primary model (the story)
  orange = meat availability
  grey   = context series
  red/blue diverging = increase / decrease

Run:  python src/figures.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURE_LABELS, FIGURES, GROUP_CV_LABEL, MEAT_FEATURES, PROCESSED, TABLES  # noqa: E402

BLUE = "#2a78d6"
ORANGE = "#eb6834"
RED = "#e34948"
INK = "#0b0b0b"
INK2 = "#52514e"
GREY = "#8a8985"
GREY_LIGHT = "#b9b8b3"
GRID = "#e4e3df"
BLUE_LIGHT = "#cfe0f5"
YEAR_CMAP = LinearSegmentedColormap.from_list("years", ["#a9c8ee", "#0d3d7a"])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GREY,
    "axes.linewidth": 0.6,
    "figure.facecolor": "white",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def _save(fig, name) -> Path:
    path = FIGURES / name
    fig.savefig(path)
    plt.close(fig)
    return path


def _end_label(ax, x, y, text, color, dx=0.4):
    ax.annotate(text, xy=(x, y), xytext=(x + dx, y), fontsize=6.5, color=color, va="center",
                fontweight="bold")


def load():
    panel = pd.read_csv(PROCESSED / "analysis_panel_1999_2020.csv")
    nat = pd.read_csv(PROCESSED / "crc_national_1999_2020.csv")
    age = pd.read_csv(PROCESSED / "crc_national_ageband_1999_2020.csv")
    meat = pd.read_csv(PROCESSED / "usda_meat_per_capita_1909_2021.csv")
    return panel, nat, age, meat


def national_early(panel: pd.DataFrame) -> pd.Series:
    g = panel.groupby("year")[["crc_early_cases", "crc_early_population"]].sum()
    return (g.crc_early_cases / g.crc_early_population * 100_000).rename("crc_early_rate")


def _years(ax, ticks=(1999, 2005, 2010, 2015, 2020)):
    ax.set_xticks(list(ticks))
    ax.set_xlim(1999, 2020)


# ---------------------------------------------------------------------------
def fig1_national_trends(panel, nat, meat) -> Path:
    m = meat[meat.year.between(1999, 2020)].reset_index(drop=True)
    early = national_early(panel)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))

    ax = axes[0]
    ax.plot(m.year, m.red_meat_lb_pc, color=ORANGE, lw=2)
    ax.plot(m.year, m.poultry_lb_pc, color=GREY, lw=2)
    for col, color, name in [("red_meat_lb_pc", ORANGE, "Red meat"), ("poultry_lb_pc", GREY, "Poultry")]:
        v0, v1 = m[col].iloc[0], m[col].iloc[-1]
        ax.text(2000, v0 + (4 if col == "red_meat_lb_pc" else -9), name, color=color, fontsize=7,
                fontweight="bold")
        _end_label(ax, 2020, v1, f"{v1:.0f} lb ({v1 / v0 - 1:+.0%})", color)
    ax.set_ylabel("Pounds per person per year")
    ax.set_title("a. Per capita meat availability")
    _years(ax)
    ax.set_ylim(90, 178)
    _grid(ax)

    ax = axes[1]
    idx_red = m.red_meat_lb_pc / m.red_meat_lb_pc.iloc[0] * 100
    idx_crc = nat.crc_age_adj_rate / nat.crc_age_adj_rate.iloc[0] * 100
    idx_early = early / early.iloc[0] * 100
    ax.axhline(100, color=GREY, lw=0.6, ls=":")
    ax.plot(m.year, idx_red, color=ORANGE, lw=1.6, ls="--")
    ax.plot(nat.year, idx_crc, color=GREY, lw=2)
    ax.plot(early.index, idx_early, color=BLUE, lw=2.4)
    _end_label(ax, 2020, idx_early.iloc[-1], f"{idx_early.iloc[-1]:.0f}  CRC ages 20-49", BLUE)
    _end_label(ax, 2020, idx_red.iloc[-1], f"{idx_red.iloc[-1]:.0f}  Red meat", ORANGE)
    _end_label(ax, 2020, idx_crc.iloc[-1], f"{idx_crc.iloc[-1]:.0f}  CRC all ages\n      (age-adjusted)", GREY)
    ax.set_ylabel("Index (1999 = 100)")
    ax.set_title("b. Early-onset CRC rose while meat and overall CRC fell")
    _years(ax)
    ax.set_ylim(55, 145)
    _grid(ax)
    fig.tight_layout(w_pad=3)
    return _save(fig, "fig1_national_trends.png")


def fig2_age_specific(age) -> Path:
    pivot = age.pivot(index="year", columns="age_band", values="crc_crude_rate")
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    styles = {"20-49": (BLUE, 2.4), "50-64": (GREY, 1.8), "65+": (GREY_LIGHT, 1.8)}
    for band, (color, lw) in styles.items():
        ax.plot(pivot.index, pivot[band], color=color, lw=lw)
        chg = pivot[band].iloc[-1] / pivot[band].iloc[0] - 1
        _end_label(ax, 2020, pivot[band].iloc[-1], f"Ages {band}  {chg:+.0%}",
                   color if band == "20-49" else INK2)
    ax.set_yscale("log")
    ax.set_yticks([5, 10, 20, 50, 100, 200, 400])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("New cases per 100,000 (log scale)")
    _years(ax, (1999, 2004, 2009, 2014, 2020))
    _grid(ax)
    ax.axvspan(2019.5, 2020, color=GRID, alpha=0.8, lw=0)
    ax.text(2019.75, 6, "COVID-19\n2020", ha="center", fontsize=5.5, color=INK2)
    ax.set_title("CRC incidence by age group, 1999-2020")
    fig.tight_layout()
    return _save(fig, "fig2_age_specific.png")


def fig3_states_hospitals(panel) -> Path:
    s = (panel.sort_values("year").groupby("state_abbr")
         .agg(first=("crc_early_rate", "first"), last=("crc_early_rate", "last")).dropna())
    s["change"] = s["last"] - s["first"]
    s = s.sort_values("change")
    n_up, n_all = int((s.change > 0).sum()), len(s)
    selected = pd.concat([s.head(5), s.tail(12)]).drop_duplicates().sort_values("change")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.5, 1.0]})
    ax = axes[0]
    colors = [BLUE if v < 0 else RED for v in selected["change"]]
    ax.barh(selected.index, selected["change"], color=colors, height=0.7, edgecolor="white", lw=0.6)
    ax.axvline(0, color=INK, lw=0.6)
    mean = s["change"].mean()
    ax.axvline(mean, color=INK2, lw=0.8, ls="--")
    ax.text(mean + 0.1, 3.6, f"mean state\nchange +{mean:.1f}", fontsize=5.8, color=INK2, va="center")
    ax.set_xlabel("Change in rate per 100,000, ages 20-49 (first to last year)")
    ax.set_title(f"a. Early-onset CRC rose in {n_up} of {n_all} states")
    ax.tick_params(axis="y", labelsize=6.8, length=0)
    _grid(ax, "x")
    ax.text(0.98, 0.03, "12 largest increases and\n5 smallest changes shown;\nfull ranking in data file",
            transform=ax.transAxes, fontsize=5.6, ha="right", va="bottom", color=INK2)

    ax = axes[1]
    years = [1999, 2004, 2009, 2014, 2020]
    data = [panel.loc[panel.year == y, "hospitals_per100k"].dropna().values for y in years]
    bp = ax.boxplot(data, positions=range(len(years)), widths=0.55, patch_artist=True,
                    flierprops=dict(marker="o", markersize=2.5, markerfacecolor=GREY, markeredgewidth=0),
                    medianprops=dict(color=INK, lw=1.2),
                    whiskerprops=dict(color=GREY, lw=0.7), capprops=dict(color=GREY, lw=0.7))
    for patch in bp["boxes"]:
        patch.set(facecolor=BLUE_LIGHT, edgecolor=BLUE, linewidth=0.7)
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels([f"{y}\n(n={len(d)})" for y, d in zip(years, data)], fontsize=6.5)
    ax.set_ylabel("SID hospitals per 100,000 residents")
    ax.set_xlabel("Year (n = states reporting)", fontsize=6.5)
    ax.set_title("b. Hospital supply, HCUP SID states")
    _grid(ax)
    fig.tight_layout(w_pad=1.5)
    return _save(fig, "fig3_states_hospitals.png")


def fig4_model(importance, preds, primary, metrics) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    imp = importance.iloc[::-1]
    colors = [ORANGE if f in MEAT_FEATURES else GREY for f in imp.feature]
    ax.barh([FEATURE_LABELS.get(f, f) for f in imp.feature], imp.importance_mean, xerr=imp.importance_std,
            color=colors, height=0.66, error_kw=dict(ecolor=INK2, lw=0.6, capsize=1.5))
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_xlabel("Drop in R² when shuffled (held-out states)")
    ax.set_title("a. Obesity, baseline and year drive predictions;\n    meat adds little")
    ax.tick_params(axis="y", labelsize=6.6, length=0)
    _grid(ax, "x")

    ax = axes[1]
    sc = ax.scatter(preds.crc_early_rate, preds.prediction, c=preds.year, cmap=YEAR_CMAP, s=16,
                    alpha=0.9, edgecolor="white", linewidth=0.4)
    lo = min(preds.crc_early_rate.min(), preds.prediction.min()) - 0.5
    hi = max(preds.crc_early_rate.max(), preds.prediction.max()) + 0.5
    ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.8, ls="--")
    ax.set(xlim=(lo, hi), ylim=(lo, hi))
    ax.set_xlabel("Observed rate per 100,000 (ages 20-49)")
    ax.set_ylabel("Predicted rate per 100,000")
    ax.set_title("b. Forecast 2017-2020 (trained 2000-2016)")
    _grid(ax, "both")
    row = metrics[(metrics.model == primary) & (metrics.validation == "Temporal holdout 2017-2020")].iloc[0]
    ax.text(0.04, 0.96, f"{primary}\nR² = {row.r2:.2f}   MAE = {row.mae:.2f}", transform=ax.transAxes,
            va="top", fontsize=6.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID, lw=0.6))
    cbar = fig.colorbar(sc, ax=ax, ticks=[2017, 2018, 2019, 2020], pad=0.02, fraction=0.05)
    cbar.ax.tick_params(labelsize=6)
    cbar.outline.set_linewidth(0)
    fig.tight_layout(w_pad=1.2)
    return _save(fig, "fig4_model.png")


def fig5_model_comparison(metrics, primary) -> Path:
    designs = [(GROUP_CV_LABEL, "Unseen states\n(5-fold GroupKFold)"),
               ("Temporal holdout 2017-2019", "Future years\n2017-2019"),
               ("Temporal holdout 2020", "Pandemic year\n2020")]
    order = (metrics[metrics.validation == GROUP_CV_LABEL].sort_values("r2").model.tolist())
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, (val, title) in zip(axes, designs):
        d = metrics[metrics.validation == val].set_index("model").loc[order]
        colors = [BLUE if m == primary else GREY_LIGHT for m in d.index]
        ax.barh(d.index, d.r2, color=colors, height=0.66)
        for i, v in enumerate(d.r2):
            ax.text(max(v, 0) + 0.01, i, f"{v:.2f}", va="center", fontsize=6.3, color=INK)
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_title(title, fontsize=8)
        ax.set_xlim(min(-0.1, d.r2.min() - 0.05), 0.68)
        ax.set_xlabel("R²")
        ax.tick_params(axis="y", length=0, labelsize=6.8)
        _grid(ax, "x")
    fig.suptitle("Six models perform similarly on unseen states; boosted trees forecast future years best",
                 x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout(w_pad=0.8)
    return _save(fig, "fig5_model_comparison.png")


def fig6_ablation(abl) -> Path:
    vals = [(GROUP_CV_LABEL, "Unseen states (GroupKFold)"), ("Temporal holdout 2017-2020", "Future years 2017-2020")]
    comps = [("All states", "Without meat availability", "Remove meat availability", ORANGE),
             ("All states", "Without state baseline rate", "Remove state baseline rate", GREY),
             ("HCUP SID states only", "Full feature set + hospitals per 100k", "Add hospitals per 100k\n(SID states only)", GREY)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.0), sharey=True)
    for ax, (val, title) in zip(axes, vals):
        labels, deltas, colors = [], [], []
        for sample, spec, label, color in comps:
            ref = abl[(abl["sample"] == sample) & (abl.spec == "Full feature set") & (abl.validation == val)].r2.iloc[0]
            alt = abl[(abl["sample"] == sample) & (abl.spec == spec) & (abl.validation == val)].r2.iloc[0]
            labels.append(label)
            deltas.append(alt - ref)
            colors.append(color)
        ax.barh(labels[::-1], deltas[::-1], color=colors[::-1], height=0.6)
        for i, v in enumerate(deltas[::-1]):
            ax.text(v + (0.002 if v >= 0 else -0.002), i, f"{v:+.3f}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=6.5)
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_xlim(-0.08, 0.05)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Change in R² vs. full model")
        ax.tick_params(axis="y", length=0, labelsize=6.8)
        _grid(ax, "x")
    fig.suptitle("Meat and hospital supply change predictive accuracy by < 0.03 R²",
                 x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout(w_pad=1.0)
    return _save(fig, "fig6_ablation.png")


def fig7_gam_responses(curves) -> Path:
    spec = [("obesity_pct", "Adult obesity (%)", GREY), ("smoking_pct", "Adult smoking (%)", GREY),
            ("red_meat_lb_pc", "Red meat availability (lb/person)", ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True)
    for ax, (f, label, color) in zip(axes, spec):
        d = curves[curves.feature == f]
        ax.plot(d.value, d.predicted_rate, color=BLUE if color == GREY else color, lw=2)
        ax.set_xlabel(label)
        _grid(ax, "both")
    axes[0].set_ylabel("Predicted rate per 100,000\n(ages 20-49)")
    fig.suptitle("GAM fitted responses (other predictors held at median; associations, not causal effects)",
                 x=0.01, ha="left", fontsize=8.5, fontweight="bold")
    fig.tight_layout(w_pad=0.8)
    return _save(fig, "fig7_gam_responses.png")


def main() -> None:
    panel, nat, age, meat = load()
    primary = json.loads((TABLES / "primary_model.json").read_text())["primary_model"]
    metrics = pd.read_csv(TABLES / "model_metrics.csv")
    preds = pd.read_csv(TABLES / "model_predictions.csv")
    preds = preds[(preds.model == primary) & (preds.validation == "Temporal holdout 2017-2020")]
    importance = pd.read_csv(TABLES / "importance_groupcv.csv")
    abl = pd.read_csv(TABLES / "ablation_results.csv")
    curves = pd.read_csv(TABLES / "gam_response_curves.csv")

    for p in [fig1_national_trends(panel, nat, meat), fig2_age_specific(age), fig3_states_hospitals(panel),
              fig4_model(importance, preds, primary, metrics), fig5_model_comparison(metrics, primary),
              fig6_ablation(abl), fig7_gam_responses(curves)]:
        print("Wrote", p.relative_to(FIGURES.parents[1]))


if __name__ == "__main__":
    main()
