"""
New visualizations for ACL paper final submission.
Generates:
  1. surprisal_variance_bar.png  -- predictor variance comparison across scales
  2. cross_corpus_spillover.png  -- lag-1 vs lag-2 reversal across corpora
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT      = Path(__file__).resolve().parent.parent
PLOTS_DIR = ROOT / "outputs" / "plots"
LME_DIR   = ROOT / "outputs" / "lme"
MERGED_DIR= ROOT / "outputs" / "merged"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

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

# ─────────────────────────────────────────────────────────────────────────────
# Plot 1 — Surprisal Variance Bar Chart
# ─────────────────────────────────────────────────────────────────────────────
print("Generating Plot 1: surprisal_variance_bar.png")

# Values from distribution_stats in paper
models   = ["GPT-2 Small", "GPT-2 Medium", "GPT-2 XL"]
variance = [13.97, 20.23, 16.83]
colors   = [COLORS["gpt2_small"], COLORS["gpt2_medium"], COLORS["gpt2_xl"]]

fig, ax = plt.subplots(figsize=(5, 4))
x    = np.arange(len(models))
bars = ax.bar(x, variance, color=colors, width=0.5, edgecolor="black", linewidth=0.8)

# Annotate values
for bar, val in zip(bars, variance):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            f"{val:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11)
ax.set_ylabel("Surprisal Variance (bits²)", fontsize=11)
ax.set_ylim(0, 24)
ax.axhline(0, color="black", linewidth=0.8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Annotation arrow: Medium is highest
ax.annotate("Highest spread\n→ best predictor",
            xy=(1, 20.23), xytext=(1.55, 22.0),
            fontsize=9, color="#DD8452",
            arrowprops=dict(arrowstyle="->", color="#DD8452", lw=1.2))

plt.tight_layout()
fig.savefig(PLOTS_DIR / "surprisal_variance_bar.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  Saved surprisal_variance_bar.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2 — Cross-Corpus Spillover (z-score comparison)
# ─────────────────────────────────────────────────────────────────────────────
print("Generating Plot 2: cross_corpus_spillover.png")

# z = beta / SE; |z| > 1.96 significant
# NS:   lag-1 Small  β=-0.005563, SE=0.019106 → z=-0.29  (null)
#       lag-2 Medium β=+0.000900, SE=0.000120 → z=+7.50  (sig)
# GECO: lag-1 Small  β=+0.002569, SE=0.000185 → z=+13.89 (sig)
#       lag-2 Medium β=-0.000165, SE=0.000185 → z=-0.89  (null)

z_ns_lag1   = -0.005563 / 0.019106   # -0.29
z_ns_lag2   =  0.000900 / 0.000120   #  7.50
z_geco_lag1 =  0.002569 / 0.000185   # 13.89
z_geco_lag2 = -0.000165 / 0.000185   # -0.89

sig_threshold = 1.96   # two-tailed 5%
sig_color_ns   = "#2166AC"
sig_color_geco = "#D6604D"
null_alpha     = 0.35

fig, axes = plt.subplots(1, 2, figsize=(7, 4), sharey=False)

def spillover_panel(ax, corpus_label, z_lag1, z_lag2, sig_color):
    xs   = [0, 1]
    zs   = [z_lag1, z_lag2]
    sigs = [abs(z) >= sig_threshold for z in zs]
    xlabels = ["Lag-1", "Lag-2"]

    for xi, (z, is_sig, xl) in enumerate(zip(zs, sigs, xlabels)):
        col   = sig_color if is_sig else "#AAAAAA"
        alpha = 1.0       if is_sig else null_alpha
        hatch = None      if is_sig else "//"
        bar = ax.bar(xi, z, color=col, alpha=alpha,
                     width=0.5, edgecolor="black", linewidth=0.8,
                     hatch=hatch, label=xl)
        # label
        offset = 0.4 if z >= 0 else -0.8
        va     = "bottom" if z >= 0 else "top"
        ax.text(xi, z + offset, f"z={z:.1f}", ha="center", va=va,
                fontsize=9, fontweight="bold" if is_sig else "normal",
                color=sig_color if is_sig else "#666666")

    # significance threshold lines
    ax.axhline( sig_threshold, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.axhline(-sig_threshold, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.axhline(0, color="black", linewidth=0.8)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(xlabels, fontsize=11)
    ax.set_title(corpus_label, fontsize=12, fontweight="bold")
    ax.set_ylabel("z-score (β / SE)", fontsize=10) if corpus_label == "Natural Stories (SPR)" else None
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(-0.5, 1.5)

spillover_panel(axes[0], "Natural Stories (SPR)",   z_ns_lag1,   z_ns_lag2,   sig_color_ns)
spillover_panel(axes[1], "GECO (Eye-tracking)",     z_geco_lag1, z_geco_lag2, sig_color_geco)

# Sync y-limits across panels for easy comparison
all_z    = [z_ns_lag1, z_ns_lag2, z_geco_lag1, z_geco_lag2]
y_lo     = min(all_z) - 2
y_hi     = max(all_z) + 2
for ax in axes:
    ax.set_ylim(y_lo, y_hi)

# Legend
sig_patch  = mpatches.Patch(color="#555555", label="Significant (|z| > 1.96)")
null_patch  = mpatches.Patch(facecolor="#AAAAAA", alpha=null_alpha,
                              edgecolor="black", hatch="//", label="Null (|z| ≤ 1.96)")
fig.legend(handles=[sig_patch, null_patch], loc="lower center",
           ncol=2, fontsize=9, frameon=False,
           bbox_to_anchor=(0.5, -0.04))

plt.suptitle("Spillover Lag Reversal Across Reading Paradigms", fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(PLOTS_DIR / "cross_corpus_spillover.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  Saved cross_corpus_spillover.png")

print("Done. All new plots saved to", PLOTS_DIR)
