"""
Phase 4: Plots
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
from tqdm import tqdm

ROOT      = Path(__file__).resolve().parent.parent
LOG_DIR   = ROOT / "logs"
LME_DIR   = ROOT / "outputs" / "lme"
MERGED_DIR= ROOT / "outputs" / "merged"
PLOTS_DIR = ROOT / "outputs" / "plots"
LOG_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "05_plots.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)

def die(msg, exc=None):
    log.error(msg)
    if exc:
        log.debug(traceback.format_exc())
    sys.exit(1)

COLORS = {
    "gpt2_small":  "#4C72B0",
    "gpt2_medium": "#DD8452",
    "gpt2_xl":     "#55A868",
}
LABELS = {
    "gpt2_small": "GPT-2 Small",
    "gpt2_medium": "GPT-2 Medium",
    "gpt2_xl": "GPT-2 XL",
}

# ---------------------------------------------------------------------------
# Load inputs
# ---------------------------------------------------------------------------
log.info("=== Step 1/7: Load model_results.csv ===")
res_path = LME_DIR / "model_results.csv"
if not res_path.exists():
    die(f"model_results.csv not found at {res_path}. Run 04_lme_analysis.py first.")
try:
    results = pd.read_csv(res_path)
    log.info("Loaded model results: %d rows", len(results))
    log.debug("Models present: %s", results["model"].tolist())
except Exception as e:
    die("Failed to load model_results.csv", e)

log.info("=== Step 2/7: Load full_dataset.csv ===")
ds_path = MERGED_DIR / "full_dataset.csv"
if not ds_path.exists():
    die(f"full_dataset.csv not found at {ds_path}. Run 03_merge_outputs.py first.")
try:
    dataset = pd.read_csv(ds_path)
    log.info("Loaded dataset: %d rows", len(dataset))
except Exception as e:
    die("Failed to load full_dataset.csv", e)

def get_dll(model_name):
    row = results[results["model"] == model_name]
    return float(row["delta_loglik"].values[0]) if len(row) else np.nan

def save_fig(fig, name):
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", path)

plots = [
    "Plot 1: Scaling delta-loglik bar chart",
    "Plot 2: Surprisal vs RT binned scatter",
    "Plot 3: Entropy coefficient plot",
    "Plot 4: Spillover bar chart",
    "Plot 5: Linearity residual scatter",
]

pbar = tqdm(plots, desc="Generating plots", unit="plot")

# ---------------------------------------------------------------------------
# Plot 1 -- Scaling Effect
# ---------------------------------------------------------------------------
pbar.set_description("Plot 1: Scaling delta-loglik")
log.info("=== Step 3/7: Plot 1 -- Scaling Effect ===")
try:
    fig, ax = plt.subplots(figsize=(6, 4))
    model_order  = ["M1", "M2", "M3"]
    model_labels = [LABELS["gpt2_small"], LABELS["gpt2_medium"], LABELS["gpt2_xl"]]
    colors       = [COLORS["gpt2_small"], COLORS["gpt2_medium"], COLORS["gpt2_xl"]]
    delta_lls    = [get_dll(m) for m in model_order]

    log.debug("Plot 1 delta-lls: %s", dict(zip(model_order, delta_lls)))
    if all(np.isnan(v) for v in delta_lls):
        log.warning("All delta-LL values are NaN for Plot 1 -- plot will be empty")

    x    = np.arange(len(model_order))
    bars = ax.bar(x, [v if not np.isnan(v) else 0 for v in delta_lls],
                  color=colors, width=0.5, edgecolor="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels, fontsize=11)
    ax.set_ylabel(r"$\Delta$ Log-Likelihood vs Baseline", fontsize=11)
    ax.set_title("Scaling Effect: Surprisal Fit to Reading Times",
                 fontsize=12, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    valid = [v for v in delta_lls if not np.isnan(v)]
    for bar, val in zip(bars, delta_lls):
        if not np.isnan(val):
            offset = max(valid) * 0.02 if valid else 1
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + offset,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    save_fig(fig, "scaling_deltaloglik.png")
except Exception as e:
    log.error("Plot 1 failed: %s", e)
    log.debug(traceback.format_exc())
pbar.update(1)

# ---------------------------------------------------------------------------
# Plot 2 -- Surprisal vs RT binned scatter
# ---------------------------------------------------------------------------
pbar.set_description("Plot 2: Surprisal vs RT scatter")
log.info("=== Step 4/7: Plot 2 -- Surprisal vs RT ===")
try:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    plotted = 0
    for model_key in ["gpt2_small", "gpt2_medium", "gpt2_xl"]:
        surp_col = f"surprisal_{model_key}"
        if surp_col not in dataset.columns:
            log.warning("Plot 2: %s not in dataset -- skipping %s", surp_col, model_key)
            continue
        tmp = dataset[["log_rt", surp_col]].dropna()
        if len(tmp) < 20:
            log.warning("Plot 2: too few rows for %s (%d) -- skipping", model_key, len(tmp))
            continue
        log.debug("Plot 2: %s has %d non-null rows", model_key, len(tmp))
        tmp["decile"] = pd.qcut(tmp[surp_col], q=10, labels=False, duplicates="drop")
        binned = tmp.groupby("decile").agg(
            mean_surp=(surp_col, "mean"),
            mean_log_rt=("log_rt", "mean"),
            sem_log_rt=("log_rt", lambda x: x.sem()),
        ).reset_index()
        ax.errorbar(binned["mean_surp"], binned["mean_log_rt"],
                    yerr=1.96 * binned["sem_log_rt"],
                    label=LABELS[model_key], color=COLORS[model_key],
                    marker="o", markersize=5, linewidth=1.5, capsize=3)
        plotted += 1

    if plotted == 0:
        log.warning("Plot 2: no models had data -- plot will be blank")
    ax.set_xlabel("Surprisal (nats)", fontsize=11)
    ax.set_ylabel("Mean log(RT)", fontsize=11)
    ax.set_title("Surprisal vs Reading Time (Binned by Decile)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    save_fig(fig, "surprisal_rt_scatter.png")
except Exception as e:
    log.error("Plot 2 failed: %s", e)
    log.debug(traceback.format_exc())
pbar.update(1)

# ---------------------------------------------------------------------------
# Plot 3 -- Entropy coefficient plot
# ---------------------------------------------------------------------------
pbar.set_description("Plot 3: Entropy coefficients")
log.info("=== Step 5/7: Plot 3 -- Entropy Coefficients ===")
try:
    fig, ax = plt.subplots(figsize=(5, 4))
    entropy_rows = results[results["model"].isin(["M4", "M_ent_medium", "M5"])].copy()
    # Enforce display order: Small, Medium, XL
    order_map = {"M4": 0, "M_ent_medium": 1, "M5": 2}
    entropy_rows["_order"] = entropy_rows["model"].map(order_map)
    entropy_rows = entropy_rows.sort_values("_order").reset_index(drop=True)
    if len(entropy_rows) == 0:
        log.warning("Plot 3: entropy models not found in results -- plot will be empty")

    labels = {
        "M4":           "Small\n(M4)",
        "M_ent_medium": "Medium\n(M_ent_medium)",
        "M5":           "XL\n(M5)",
    }
    model_colors = {
        "M4":           COLORS["gpt2_small"],
        "M_ent_medium": COLORS["gpt2_medium"],
        "M5":           COLORS["gpt2_xl"],
    }
    y_pos = np.arange(len(entropy_rows))
    for i, (_, row) in enumerate(entropy_rows.iterrows()):
        beta = row["beta"]
        se   = row["se"]
        if np.isnan(beta) or np.isnan(se):
            log.warning("Plot 3: %s has NaN beta/se", row["model"])
            ax.plot(0, i, "x", color="gray", markersize=8)
            continue
        ci    = 1.96 * se
        sig   = (beta - ci > 0) or (beta + ci < 0)
        color = model_colors.get(row["model"], "#2196F3") if sig else "#9E9E9E"
        log.debug("Plot 3: %s beta=%.4f se=%.4f significant=%s",
                  row["model"], beta, se, sig)
        ax.errorbar(beta, i, xerr=ci, fmt="o", color=color,
                    markersize=7, capsize=5, linewidth=2)

    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([labels.get(m, m) for m in entropy_rows["model"]], fontsize=10)
    ax.set_xlabel("Entropy coefficient β (95% CI)", fontsize=11)
    ax.set_title("Entropy as Over-and-Above Predictor\n(by Model Scale)",
                 fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    save_fig(fig, "entropy_coefficient.png")
except Exception as e:
    log.error("Plot 3 failed: %s", e)
    log.debug(traceback.format_exc())
pbar.update(1)

# ---------------------------------------------------------------------------
# Plot 4 -- Spillover Effect
# ---------------------------------------------------------------------------
pbar.set_description("Plot 4: Spillover effect")
log.info("=== Step 6/7: Plot 4 -- Spillover Effect ===")
try:
    fig, ax = plt.subplots(figsize=(6, 4))
    m1_dll = get_dll("M1"); m3_dll = get_dll("M3")
    m6_dll = get_dll("M6"); m7_dll = get_dll("M7")
    log.debug("Plot 4: M1=%.2f M3=%.2f M6=%.2f M7=%.2f",
              *[v if not np.isnan(v) else -999 for v in [m1_dll, m3_dll, m6_dll, m7_dll]])

    def safe_diff(a, b):
        return a - b if not (np.isnan(a) or np.isnan(b)) else np.nan

    spillover_gains = [safe_diff(m6_dll, m1_dll), safe_diff(m7_dll, m3_dll)]
    bar_labels      = ["GPT-2 Small\n(M6 vs M1)", "GPT-2 XL\n(M7 vs M3)"]
    bar_colors      = [COLORS["gpt2_small"], COLORS["gpt2_xl"]]

    x    = np.arange(2)
    vals = [v if not np.isnan(v) else 0 for v in spillover_gains]
    bars = ax.bar(x, vals, color=bar_colors, width=0.45,
                  edgecolor="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels, fontsize=11)
    ax.set_ylabel(r"Spillover $\Delta\Delta$ Log-Likelihood", fontsize=11)
    ax.set_title("Spillover Effect of Surprisal on Reading Time",
                 fontsize=12, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    valid = [v for v in spillover_gains if not np.isnan(v)]
    offset = max(abs(v) for v in valid) * 0.03 if valid else 0.1
    for bar, val in zip(bars, spillover_gains):
        if not np.isnan(val):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (offset if bar.get_height() >= 0 else -offset * 4),
                    f"{val:.2f}", ha="center", va="bottom", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    save_fig(fig, "spillover_effect.png")
except Exception as e:
    log.error("Plot 4 failed: %s", e)
    log.debug(traceback.format_exc())
pbar.update(1)

# ---------------------------------------------------------------------------
# Plot 5 -- Linearity Check
# ---------------------------------------------------------------------------
pbar.set_description("Plot 5: Linearity check")
log.info("=== Step 7/7: Plot 5 -- Linearity Check ===")
try:
    fig, ax = plt.subplots(figsize=(6, 4))
    surp_col = "surprisal_gpt2_small"
    if surp_col not in dataset.columns:
        log.warning("Plot 5: %s not in dataset -- plot will be blank", surp_col)
        ax.text(0.5, 0.5, f"{surp_col} not found in dataset",
                ha="center", va="center", transform=ax.transAxes)
    else:
        ctrl_cols = ["log_rt", "word_length", "log_freq", "prev_log_rt", surp_col]
        tmp = dataset[ctrl_cols].dropna()
        log.debug("Plot 5: %d rows for linearity check", len(tmp))

        if len(tmp) < 50:
            log.warning("Plot 5: very few rows (%d) for linearity check", len(tmp))

        X_ctrl = np.column_stack([
            np.ones(len(tmp)),
            tmp["word_length"].values,
            tmp["log_freq"].values,
            tmp["prev_log_rt"].values,
        ])
        coef, _, _, _ = np.linalg.lstsq(X_ctrl, tmp["log_rt"].values, rcond=None)
        residuals = tmp["log_rt"].values - X_ctrl @ coef
        surp_vals = tmp[surp_col].values

        n_bins    = 20
        bin_labels = pd.qcut(surp_vals, q=n_bins, labels=False, duplicates="drop")
        bin_df     = pd.DataFrame({"surp": surp_vals, "resid": residuals, "bin": bin_labels})
        binned     = bin_df.groupby("bin").agg(
            mean_surp =("surp",  "mean"),
            mean_resid=("resid", "mean"),
            sem_resid =("resid", "sem"),
        ).reset_index()

        sample_step = max(1, len(tmp) // 5000)
        ax.scatter(surp_vals[::sample_step], residuals[::sample_step],
                   alpha=0.05, s=2, color="#888888",
                   label=f"Data (1/{sample_step} sample)")
        ax.errorbar(binned["mean_surp"], binned["mean_resid"],
                    yerr=1.96 * binned["sem_resid"],
                    color=COLORS["gpt2_small"], linewidth=2,
                    marker="o", markersize=5, capsize=3,
                    label="Bin mean +/- 95% CI", zorder=5)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        log.debug("Plot 5: residual range [%.3f, %.3f]",
                  residuals.min(), residuals.max())

    ax.set_xlabel("Surprisal -- GPT-2 Small (nats)", fontsize=11)
    ax.set_ylabel("Residual log(RT) | controls", fontsize=11)
    ax.set_title("Linearity Check: Surprisal-RT Relationship",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    save_fig(fig, "linearity_check.png")
except Exception as e:
    log.error("Plot 5 failed: %s", e)
    log.debug(traceback.format_exc())
pbar.update(1)
pbar.close()

log.info("=== Phase 4 complete. All plots in %s. Log: %s ===",
         PLOTS_DIR, LOG_DIR / "05_plots.log")
