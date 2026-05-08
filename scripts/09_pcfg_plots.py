"""
Phase 3.4: PCFG Comparison Plots.

Plot 6 – Structural vs. Neural Surprisal (ΔLogLik):
    Bar chart comparing ΔLogLik of PCFG (M8) against GPT-2 Small/Medium/XL
    (M1, M2, M3 from Phase 2) and the joint model (M9).

Plot 7 – Construction-Dependent Advantage:
    Grouped bar chart of ΔLogLik for PCFG (M8) vs. GPT-2 Medium (M2) on
    complex vs. common constructions.
"""

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT    = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
PLT_DIR = ROOT / "outputs" / "plots"
LOG_DIR.mkdir(parents=True, exist_ok=True)
PLT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "09_pcfg_plots.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
STEEL   = "#526D82"
ICE     = "#DDE6ED"
NAVY    = "#16263A"
GREEN   = "#27805E"
RED     = "#B93C30"
NEUTRAL = "#7A94A8"
AMBER   = "#C8882A"

plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "font.size":          11,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.edgecolor":     NAVY,
    "axes.labelcolor":    NAVY,
    "xtick.color":        NAVY,
    "ytick.color":        NAVY,
    "figure.facecolor":   "white",
    "axes.facecolor":     "white",
})

# ---------------------------------------------------------------------------
# Load results
# ---------------------------------------------------------------------------
phase2_path = ROOT / "outputs" / "lme" / "model_results.csv"
phase3_path = ROOT / "outputs" / "lme" / "pcfg_model_results.csv"

for p in (phase2_path, phase3_path):
    if not p.exists():
        log.error("Missing: %s – run earlier pipeline steps first.", p)
        sys.exit(1)

df2 = pd.read_csv(phase2_path)
df3 = pd.read_csv(phase3_path)

log.info("Phase-2 models: %s", df2["model"].tolist())
log.info("Phase-3 models: %s", df3["model"].tolist())


def get_dll(df: pd.DataFrame, model: str, subset: str = "all") -> float:
    """Retrieve delta_loglik for a specific model + subset; returns NaN if absent."""
    if "subset" in df.columns:
        row = df[(df["model"] == model) & (df["subset"] == subset)]
    else:
        row = df[df["model"] == model]
    if row.empty or pd.isna(row["delta_loglik"].iloc[0]):
        return np.nan
    return float(row["delta_loglik"].iloc[0])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Plot 6 – Structural vs. Neural: ΔLogLik bar chart
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
log.info("Drawing Plot 6 – Structural vs. Neural ΔLogLik …")

labels   = ["GPT-2\nSmall", "GPT-2\nMedium", "GPT-2\nXL", "PCFG\n(M8)", "PCFG+GPT-2M\n(M9)"]
dll_vals = [
    get_dll(df2, "M1"),
    get_dll(df2, "M2"),
    get_dll(df2, "M3"),
    get_dll(df3, "M8"),
    get_dll(df3, "M9"),
]
colors = [NEUTRAL, STEEL, NEUTRAL, AMBER, GREEN]

fig, ax = plt.subplots(figsize=(7, 4.5))
x     = np.arange(len(labels))
bars  = ax.bar(x, dll_vals, color=colors, edgecolor="white", linewidth=0.8, width=0.55)

for bar, val in zip(bars, dll_vals):
    if np.isfinite(val):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 3,
            f"{val:.0f}",
            ha="center", va="bottom", fontsize=9, color=NAVY, fontweight="bold",
        )

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel("ΔLogLik vs. M0 baseline", fontsize=11, color=NAVY)
ax.set_title("Model fit improvement over baseline\n(higher = better fit to reading times)",
             fontsize=11, color=NAVY, pad=10)
ax.axhline(0, color=NAVY, linewidth=0.8)
ax.set_ylim(0, max(v for v in dll_vals if np.isfinite(v)) * 1.25)

neural_patch = mpatches.Patch(facecolor=STEEL,   label="GPT-2 neural LM")
pcfg_patch   = mpatches.Patch(facecolor=AMBER,   label="PCFG grammar (M8)")
joint_patch  = mpatches.Patch(facecolor=GREEN,   label="Joint: PCFG + GPT-2M (M9)")
ax.legend(handles=[neural_patch, pcfg_patch, joint_patch], fontsize=9, frameon=False)

fig.tight_layout()
out6 = PLT_DIR / "pcfg_deltaloglik.png"
fig.savefig(out6, dpi=150, bbox_inches="tight")
plt.close(fig)
log.info("Saved %s", out6)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Plot 7 – Construction-dependent advantage
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
log.info("Drawing Plot 7 – Construction-dependent ΔLogLik …")

subsets       = ["complex", "common"]
model_pairs   = [("GPT-2 Medium (M2)", "M2"), ("PCFG (M8)", "M8")]
bar_colors    = [STEEL, AMBER]
x_labels      = ["Complex / Rare", "Common / Frequent"]

fig, ax = plt.subplots(figsize=(6.5, 4.5))

n_groups = len(subsets)
n_bars   = len(model_pairs)
width    = 0.32
offsets  = np.linspace(-(n_bars - 1) * width / 2, (n_bars - 1) * width / 2, n_bars)

x = np.arange(n_groups)
all_vals = []

for i, (model_label, model_key) in enumerate(model_pairs):
    vals = []
    for subset in subsets:
        v = get_dll(df3, f"{model_key}_{subset}", subset=subset)
        vals.append(v)

    all_vals.extend(v for v in vals if np.isfinite(v))
    bars = ax.bar(x + offsets[i], vals, width=width,
                  color=bar_colors[i], edgecolor="white", linewidth=0.8,
                  label=model_label)

    for bar, val in zip(bars, vals):
        if np.isfinite(val):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + (max(all_vals) * 0.02 if all_vals else 1),
                f"{val:.0f}",
                ha="center", va="bottom", fontsize=9, color=NAVY,
            )

ax.set_xticks(x)
ax.set_xticklabels(x_labels, fontsize=11)
ax.set_ylabel("ΔLogLik vs. subset M0 baseline", fontsize=11)
ax.set_title("PCFG vs. GPT-2 fit by construction type\n(tests complementarity hypothesis)",
             fontsize=11, color=NAVY, pad=10)
ax.axhline(0, color=NAVY, linewidth=0.8)
if all_vals:
    ax.set_ylim(0, max(all_vals) * 1.3)

ax.legend(fontsize=10, frameon=False)
fig.tight_layout()
out7 = PLT_DIR / "construction_advantage.png"
fig.savefig(out7, dpi=150, bbox_inches="tight")
plt.close(fig)
log.info("Saved %s", out7)

log.info("=== Phase 3.4 (PCFG plots) complete ===")
