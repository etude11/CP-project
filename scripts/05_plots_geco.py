"""
GECO Pipeline Step 5: Plots
Generates GECO-specific plots and a cross-corpus comparison figure
(Natural Stories vs. GECO) for the three scaling models (M1, M2, M3)
and the entropy models (M4, M_ent_medium, M5).
"""

import logging
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT      = Path(__file__).resolve().parent.parent
LOG_DIR   = ROOT / "logs"
LME_DIR   = ROOT / "outputs" / "lme"
PLOTS_DIR = ROOT / "outputs" / "plots"
LOG_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "05_plots_geco.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)

COLORS = {
    "gpt2_small":  "#4C72B0",
    "gpt2_medium": "#DD8452",
    "gpt2_xl":     "#55A868",
}
LABELS = {
    "gpt2_small":  "GPT-2 Small",
    "gpt2_medium": "GPT-2 Medium",
    "gpt2_xl":     "GPT-2 XL",
}

def save_fig(fig, name):
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", path)

# ---------------------------------------------------------------------------
# Load results
# ---------------------------------------------------------------------------
log.info("=== Load model results ===")

ns_path   = LME_DIR / "model_results.csv"
geco_path = LME_DIR / "geco_model_results.csv"

ns_results   = pd.read_csv(ns_path)   if ns_path.exists()   else pd.DataFrame()
geco_results = pd.read_csv(geco_path) if geco_path.exists() else pd.DataFrame()

if ns_results.empty:
    log.warning("model_results.csv not found -- NS bars will be empty")
if geco_results.empty:
    log.warning("geco_model_results.csv not found -- GECO bars will be empty")

def get_dll(results_df, model_name):
    row = results_df[results_df["model"] == model_name]
    return float(row["delta_loglik"].values[0]) if len(row) else np.nan

def get_stats(results_df, model_name):
    row = results_df[results_df["model"] == model_name]
    if not len(row):
        return np.nan, np.nan, np.nan
    return (float(row["beta"].values[0]),
            float(row["se"].values[0]),
            float(row["pvalue"].values[0]))

# ---------------------------------------------------------------------------
# Plot A: Cross-corpus scaling comparison (NS vs. GECO)
# ---------------------------------------------------------------------------
log.info("=== Plot A: Cross-corpus scaling ΔLL ===")
try:
    fig, ax = plt.subplots(figsize=(8, 4.5))

    model_order  = ["M1", "M2", "M3"]
    model_labels = [LABELS["gpt2_small"], LABELS["gpt2_medium"], LABELS["gpt2_xl"]]
    colors       = [COLORS["gpt2_small"], COLORS["gpt2_medium"], COLORS["gpt2_xl"]]

    ns_dlls   = [get_dll(ns_results,   m) for m in model_order]
    geco_dlls = [get_dll(geco_results, m) for m in model_order]

    x     = np.arange(len(model_order))
    width = 0.35

    bars_ns = ax.bar(x - width / 2, [v if not np.isnan(v) else 0 for v in ns_dlls],
                     width, label="Natural Stories (SPR)", color=colors,
                     edgecolor="black", linewidth=0.7, alpha=0.9)
    bars_geco = ax.bar(x + width / 2, [v if not np.isnan(v) else 0 for v in geco_dlls],
                       width, label="GECO (Eye-tracking)", color=colors,
                       edgecolor="black", linewidth=0.7, alpha=0.45, hatch="///")

    # Value labels
    for bar, val in zip(bars_ns, ns_dlls):
        if not np.isnan(val):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f"{val:.0f}", ha="center", va="bottom", fontsize=9)
    for bar, val in zip(bars_geco, geco_dlls):
        if not np.isnan(val):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f"{val:.0f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(model_labels, fontsize=11)
    ax.set_ylabel(r"$\Delta$ Log-Likelihood vs Baseline", fontsize=11)
    ax.set_title("Cross-Corpus Replication: Non-Monotonic Scaling Effect",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    save_fig(fig, "cross_corpus_scaling.png")
except Exception as e:
    log.error("Plot A failed: %s", e)
    log.debug(traceback.format_exc())

# ---------------------------------------------------------------------------
# Plot B: Cross-corpus entropy comparison
# ---------------------------------------------------------------------------
log.info("=== Plot B: Cross-corpus entropy coefficients ===")
try:
    entropy_models  = ["M4", "M_ent_medium", "M5"]
    scale_labels    = ["Small", "Medium", "XL"]
    ent_colors      = [COLORS["gpt2_small"], COLORS["gpt2_medium"], COLORS["gpt2_xl"]]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    fig.suptitle("Entropy as Over-and-Above Predictor: Cross-Corpus Comparison",
                 fontsize=12, fontweight="bold")

    for ax, (results_df, corpus_name) in zip(axes, [
        (ns_results,   "Natural Stories\n(self-paced reading)"),
        (geco_results, "GECO\n(eye-tracking)"),
    ]):
        y_pos = np.arange(len(entropy_models))
        for i, (model, label, color) in enumerate(
                zip(entropy_models, scale_labels, ent_colors)):
            beta, se, pval = get_stats(results_df, model)
            if np.isnan(beta) or np.isnan(se):
                ax.plot(0, i, "x", color="gray", markersize=8)
                continue
            ci  = 1.96 * se
            sig = (beta - ci > 0) or (beta + ci < 0)
            c   = color if sig else "#9E9E9E"
            ax.errorbar(beta, i, xerr=ci, fmt="o", color=c,
                        markersize=7, capsize=5, linewidth=2,
                        label=f"p={pval:.3f}" if not np.isnan(pval) else "")
            ax.text(beta + ci + abs(beta) * 0.05, i,
                    f"p={pval:.3f}" if not np.isnan(pval) else "",
                    va="center", fontsize=8, color=c)

        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(scale_labels, fontsize=11)
        ax.set_xlabel("Entropy β (95% CI)", fontsize=11)
        ax.set_title(corpus_name, fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_fig(fig, "cross_corpus_entropy.png")
except Exception as e:
    log.error("Plot B failed: %s", e)
    log.debug(traceback.format_exc())

log.info("=== GECO plots complete. Log: %s ===", LOG_DIR / "05_plots_geco.log")
