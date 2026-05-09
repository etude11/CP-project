"""
Phase 4 Extra: Surprisal and Entropy Distribution Statistics
Computes per-model distributional properties and generates a comparison figure.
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
SURP_DIR  = ROOT / "outputs" / "surprisal"
ENT_DIR   = ROOT / "outputs" / "entropy"
PLOTS_DIR = ROOT / "outputs" / "plots"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LME_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "10_distribution_stats.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)

MODELS = [
    ("gpt2_small",  "GPT-2 Small",  "#4C72B0"),
    ("gpt2_medium", "GPT-2 Medium", "#DD8452"),
    ("gpt2_xl",     "GPT-2 XL",     "#55A868"),
]

# ---------------------------------------------------------------------------
# 1. Load per-word surprisal and entropy CSVs
# ---------------------------------------------------------------------------
log.info("=== Step 1/3: Load surprisal and entropy CSVs ===")

surp_data = {}
ent_data  = {}

for key, label, _ in MODELS:
    surp_path = SURP_DIR / f"{key}_surprisal.csv"
    ent_path  = ENT_DIR  / f"{key}_entropy.csv"

    if not surp_path.exists():
        log.warning("Surprisal file not found: %s -- skipping %s", surp_path, key)
    else:
        df_s = pd.read_csv(surp_path)
        surp_col = [c for c in df_s.columns if "surprisal" in c.lower() or c == "surprisal"]
        if not surp_col:
            log.warning("%s: no surprisal column found. Columns: %s", key, list(df_s.columns))
        else:
            vals = df_s[surp_col[0]].dropna().values
            surp_data[key] = vals
            log.info("%s surprisal: n=%d  mean=%.3f  std=%.3f  var=%.3f  p5=%.3f  p95=%.3f",
                     label, len(vals), vals.mean(), vals.std(), vals.var(),
                     np.percentile(vals, 5), np.percentile(vals, 95))

    if not ent_path.exists():
        log.warning("Entropy file not found: %s -- skipping %s", ent_path, key)
    else:
        df_e = pd.read_csv(ent_path)
        ent_col = [c for c in df_e.columns if "entropy" in c.lower() or c == "entropy"]
        if not ent_col:
            log.warning("%s: no entropy column found. Columns: %s", key, list(df_e.columns))
        else:
            vals = df_e[ent_col[0]].dropna().values
            ent_data[key] = vals
            log.info("%s entropy:   n=%d  mean=%.3f  std=%.3f  var=%.3f  p5=%.3f  p95=%.3f",
                     label, len(vals), vals.mean(), vals.std(), vals.var(),
                     np.percentile(vals, 5), np.percentile(vals, 95))

# ---------------------------------------------------------------------------
# 2. Save stats CSV
# ---------------------------------------------------------------------------
log.info("=== Step 2/3: Save distribution_stats.csv ===")

records = []
for key, label, _ in MODELS:
    for metric, data_dict in [("surprisal", surp_data), ("entropy", ent_data)]:
        if key not in data_dict:
            continue
        vals = data_dict[key]
        records.append({
            "model":  label,
            "metric": metric,
            "n":      len(vals),
            "mean":   vals.mean(),
            "std":    vals.std(),
            "var":    vals.var(),
            "p5":     np.percentile(vals, 5),
            "p25":    np.percentile(vals, 25),
            "median": np.median(vals),
            "p75":    np.percentile(vals, 75),
            "p95":    np.percentile(vals, 95),
        })

stats_df = pd.DataFrame(records)
out_path = LME_DIR / "distribution_stats.csv"
stats_df.to_csv(out_path, index=False)
log.info("Saved %s", out_path)
log.info("\n%s", stats_df.to_string(index=False))

# ---------------------------------------------------------------------------
# 3. Figure: side-by-side violin plots (surprisal | entropy)
# ---------------------------------------------------------------------------
log.info("=== Step 3/3: Generate distribution_comparison.png ===")

try:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.suptitle("Surprisal and Entropy Distributions by Model Scale",
                 fontsize=13, fontweight="bold", y=1.01)

    for ax, (metric, data_dict, xlabel) in zip(axes, [
        ("Surprisal", surp_data, "Surprisal (bits)"),
        ("Entropy",   ent_data,  "Contextual Entropy (bits)"),
    ]):
        plot_data   = []
        plot_labels = []
        plot_colors = []

        for key, label, color in MODELS:
            if key not in data_dict:
                log.warning("No %s data for %s -- skipping violin", metric, key)
                continue
            vals = data_dict[key]
            # Cap extreme values at 99.5th percentile for visual clarity
            cap = np.percentile(vals, 99.5)
            plot_data.append(vals[vals <= cap])
            plot_labels.append(label.replace("GPT-2 ", ""))
            plot_colors.append(color)

        if not plot_data:
            log.warning("No data for %s violin -- skipping", metric)
            ax.text(0.5, 0.5, f"No {metric} data", ha="center", va="center",
                    transform=ax.transAxes)
            continue

        parts = ax.violinplot(plot_data, positions=range(len(plot_data)),
                              showmedians=True, showextrema=False)

        for pc, color in zip(parts["bodies"], plot_colors):
            pc.set_facecolor(color)
            pc.set_alpha(0.75)
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(1.5)

        # Overlay individual std annotation
        for i, (vals, color) in enumerate(zip(plot_data, plot_colors)):
            ax.text(i, np.percentile(vals, 99.5) * 1.03,
                    f"σ={vals.std():.2f}", ha="center", va="bottom",
                    fontsize=8.5, color=color, fontweight="bold")

        ax.set_xticks(range(len(plot_labels)))
        ax.set_xticklabels(plot_labels, fontsize=11)
        ax.set_ylabel(xlabel, fontsize=11)
        ax.set_title(metric, fontsize=12, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_fig = PLOTS_DIR / "distribution_comparison.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", out_fig)

except Exception as e:
    log.error("Distribution figure failed: %s", e)
    log.debug(traceback.format_exc())

log.info("=== Distribution stats complete. Log: %s ===", LOG_DIR / "10_distribution_stats.log")
