"""Thesis figures for the energy-aware code recommendation project.

Run from the repository root (needs pandas, numpy, matplotlib, pyarrow):

    python scripts/make_thesis_figures.py

Writes PNG files to Results/figures/ and one CSV with the numbers behind
Figure 2. Figures 1 and 3 only need CSV files. Figure 2 needs the
out-of-fold prediction files (parquet) of the validated dataset.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
RES = ROOT / "Results"
OUT = RES / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Colours: fixed categorical order (blue, orange, aqua, yellow), one per model.
MODELS = [
    ("logistic_regression", "Logistic Regression", "#257de0", "o"),
    ("random_forest", "Random Forest", "#f47230", "s"),
    ("xgboost", "XGBoost", "#00b894", "^"),
    ("codebert", "CodeBERT + LR head", "#f2a600", "D"),
]
INK, MUTED, GRID = "#191919", "#666666", "#efefef"
CONFIG = "config_B"  # feature configuration used for the headline numbers (the one Notebook 04 selected)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 100,
})


def key_of(model_name: str) -> str:
    return "codebert" if "codebert" in model_name else model_name


def load_summary() -> pd.DataFrame:
    """One row per model: ROC-AUC mean/std, accuracy, training energy."""
    perf = pd.read_csv(RES / "validated" / "model_performance.csv")
    perf = perf[perf.feature_config == CONFIG]
    cb = pd.read_csv(RES / "validated" / "codebert_performance.csv")
    perf = pd.concat([perf, cb], ignore_index=True)
    perf["key"] = perf.model.map(key_of)
    be = pd.read_csv(RES / "break_even_analysis.csv")
    be = be[(be.dataset == "validated") & (be.pair_scope == "all_non_tied_pairs")]
    be = be[be.feature_config.isin([CONFIG, "codebert_embeddings"])]
    be["key"] = be.model.map(key_of)
    cols = ["key", "training_energy_j_per_full_fit", "inference_energy_j_per_pair"]
    return perf.merge(be[cols], on="key", how="left")


# ---------------------------------------------------------------- Figure 1
def figure_tradeoff():
    df = load_summary()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.axhline(0.5, color=MUTED, lw=1, ls="--")
    # Derive the x-range from the data. Hard-coding it clipped Logistic
    # Regression off the left edge as soon as the headline configuration
    # changed and its training energy dropped below 10 J.
    energies = df.training_energy_j_per_full_fit.dropna()
    x_lo, x_hi = energies.min() / 3.0, energies.max() * 8.0
    ax.text(x_hi / 1.08, 0.503, "majority baseline (0.50)", color=MUTED, fontsize=8.5, ha="right")
    for key, label, colour, marker in MODELS:
        row = df[df.key == key]
        if row.empty:
            continue
        r = row.iloc[0]
        ax.errorbar(r.training_energy_j_per_full_fit, r.roc_auc_mean,
                    yerr=r.roc_auc_std, fmt=marker, color=colour, ms=9,
                    mec=INK, mew=0.8, capsize=3, elinewidth=1.2, zorder=3)
        x, y = r.training_energy_j_per_full_fit, r.roc_auc_mean
        off = {"logistic_regression": (1.0, 0.015, "center"),
               "random_forest": (1.5, -0.016, "left"),
               "xgboost": (1.0, -0.017, "center"),
               "codebert": (0.55, 0.004, "right")}[key]
        ax.text(x * off[0], y + off[1], label, color=INK, fontsize=9, ha=off[2])
    ax.set_xscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(0.48, 0.68)
    ax.set_xlabel("Training energy (J, log scale)")
    ax.set_ylabel("ROC-AUC (5-fold, grouped by problem)")
    ax.set_title("ROC-AUC against training energy, validated dataset", loc="left",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_quality_vs_energy.png", dpi=200)
    plt.close(fig)
    df.to_csv(OUT / "fig1_data.csv", index=False)


# ---------------------------------------------------------------- Figure 3
def figure_executions():
    """Recommendations needed to break even when the chosen code runs k times.

    One recommendation saves k * s (correct) or loses k * l (wrong); the model
    cost E_train and e_inf are paid once. So
        n(k) = E / (k*s - e_inf)
        N(k) = E / (k*(p*s - (1-p)*l) - e_inf)
    """
    be = pd.read_csv(RES / "break_even_analysis.csv")
    be = be[(be.dataset == "validated") & (be.model.str.contains("codebert"))]
    ks = np.logspace(0, 3, 200)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    styles = {"all_non_tied_pairs": ("All pairs", "#257de0"),
              "large_difference_over_50j": ("Pairs with difference over 50 J", "#f47230")}
    for scope, (label, colour) in styles.items():
        r = be[be.pair_scope == scope].iloc[0]
        E, e = r.training_energy_j_per_full_fit, r.inference_energy_j_per_pair
        s, l, p = (r.s_mean_saving_when_correct_j, r.l_mean_loss_when_incorrect_j,
                   r.p_accuracy_in_scope)
        n = np.where(ks * s - e > 0, E / (ks * s - e), np.nan)
        d = ks * (p * s - (1 - p) * l) - e
        N = np.where(d > 0, E / d, np.nan)
        ax.plot(ks, np.maximum(n, 1), color=colour, lw=2, ls="--")
        ax.plot(ks, np.maximum(N, 1), color=colour, lw=2,
                label=f"{label}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Times the recommended code runs (per recommendation)")
    ax.set_ylabel("Recommendations needed to break even")
    ax.set_title("Break-even recommendations by executions per recommendation",
                 loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, loc="upper right", title="Solid: N (conservative)  Dashed: n (optimistic)",
              title_fontsize=8.5, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_breakeven_vs_executions.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2
BINS = [0, 5, 20, 50, 200, 1000, np.inf]
LABELS = ["<5", "5-20", "20-50", "50-200", "200-1000", ">1000"]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def accuracy_by_gap(pred: pd.DataFrame) -> pd.DataFrame:
    pred = pred.copy()
    pred["gap"] = (pred.result_energy_v1 - pred.result_energy_v0).abs()
    pred["bin"] = pd.cut(pred.gap, BINS, labels=LABELS, right=False)
    pred["correct"] = (pred.y_true == pred.y_pred).astype(int)
    rows = []
    for (key, b), g in pred.groupby(["key", "bin"], observed=True):
        lo, hi = wilson(g.correct.sum(), len(g))
        rows.append({"key": key, "bin": b, "n_pairs": len(g),
                     "accuracy": g.correct.mean(), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def figure_accuracy_by_gap():
    f1, f2 = RES / "validated" / "model_oof_predictions.parquet", \
        RES / "validated" / "codebert_oof_predictions.parquet"
    try:
        tab = pd.read_parquet(f1)
        cb = pd.read_parquet(f2)
    except Exception as exc:  # pyarrow missing or file missing
        print("Figure 2 skipped:", exc)
        return
    tab = tab[tab.feature_config == CONFIG]
    pred = pd.concat([tab, cb], ignore_index=True)
    pred["key"] = pred.model.map(key_of)
    table = accuracy_by_gap(pred)
    table.to_csv(OUT / "fig2_data.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    x = np.arange(len(LABELS))
    ax.axhline(0.5, color=MUTED, lw=1, ls="--")
    for i, (key, label, colour, marker) in enumerate(MODELS):
        t = table[table.key == key].set_index("bin").reindex(LABELS)
        off = (i - 1.5) * 0.09
        ax.errorbar(x + off, t.accuracy,
                    yerr=[t.accuracy - t.ci_low, t.ci_high - t.accuracy],
                    fmt=marker + "-", color=colour, ms=6, mec=INK, mew=0.6,
                    lw=1.4, capsize=2, label=label)
    counts = table[table.key == MODELS[0][0]].set_index("bin").reindex(LABELS).n_pairs
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n(n={int(c):,})" for l, c in zip(LABELS, counts)])
    ax.set_xlabel("Absolute energy difference between the two versions (J)")
    ax.set_ylabel("Accuracy (out-of-fold, 95% interval)")
    ax.set_title("Out-of-fold accuracy by energy gap, validated dataset", loc="left",
                 color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_accuracy_by_energy_gap.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    figure_tradeoff()
    figure_executions()
    figure_accuracy_by_gap()
    print("Figures written to", OUT)
