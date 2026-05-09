"""
GECO Pipeline Step 4: LME Analysis
Same model sequence as 04_lme_analysis.py (M0-M7 + M_ent_medium + M_spill2_med)
applied to GECO eye-tracking fixation durations.
DV: log(gaze_duration) = log_rt column from geco_reading_times.csv
"""

import logging
import sys
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from tqdm import tqdm

warnings.filterwarnings("ignore")

ROOT    = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
LME_DIR = ROOT / "outputs" / "lme"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LME_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "04_lme_analysis_geco.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)

def die(msg, exc=None):
    log.error(msg)
    if exc:
        log.debug(traceback.format_exc())
    sys.exit(1)

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
log.info("=== Step 1/3: Load geco_full_dataset.csv ===")
ds_path = ROOT / "outputs" / "merged" / "geco_full_dataset.csv"
if not ds_path.exists():
    die(f"geco_full_dataset.csv not found. Run 03_merge_outputs_geco.py first.")
try:
    df = pd.read_csv(ds_path)
    log.info("Loaded: %d rows, %d columns", len(df), len(df.columns))
    log.debug("Columns: %s", list(df.columns))
except Exception as e:
    die("Failed to load geco_full_dataset.csv", e)

# Rename columns to match formula strings used in NS analysis
rename = {
    "surprisal_gpt2_small":    "surp_small",
    "surprisal_gpt2_medium":   "surp_medium",
    "surprisal_gpt2_xl":       "surp_xl",
    "entropy_gpt2_small":      "ent_small",
    "entropy_gpt2_medium":     "ent_medium",
    "entropy_gpt2_xl":         "ent_xl",
    "spillover_gpt2_small":    "spill_small",
    "spillover_gpt2_xl":       "spill_xl",
    "spill2_gpt2_medium":      "spill2_medium",
}
df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

base_required = ["log_rt", "word_length", "log_freq", "prev_log_rt", "subject"]
missing_base = [c for c in base_required if c not in df.columns]
if missing_base:
    die(f"Base predictor columns missing: {missing_base}")

n_before = len(df)
df = df.dropna(subset=base_required).copy()
log.info("Rows after dropping NaN: %d (dropped %d)", len(df), n_before - len(df))
log.info("Participants (full): %d", df["subject"].nunique())

# GECO has 14 English monolinguals — use all subjects (no subsampling needed)
# For comparability with NS (60-subject subsample), use all available
N_SUBJECTS = min(df["subject"].nunique(), 14)
log.info("Using all %d GECO participants", N_SUBJECTS)

# ---------------------------------------------------------------------------
# 2. Model specifications (identical to NS analysis)
# ---------------------------------------------------------------------------
BASE = "log_rt ~ word_length + log_freq + prev_log_rt"

MODEL_SPECS = [
    ("M0",            BASE,                                           None),
    ("M1",            BASE + " + surp_small",                        "surp_small"),
    ("M2",            BASE + " + surp_medium",                       "surp_medium"),
    ("M3",            BASE + " + surp_xl",                           "surp_xl"),
    ("M4",            BASE + " + surp_small + ent_small",            "ent_small"),
    ("M_ent_medium",  BASE + " + surp_medium + ent_medium",          "ent_medium"),
    ("M5",            BASE + " + surp_xl + ent_xl",                  "ent_xl"),
    ("M6",            BASE + " + surp_small + spill_small",          "spill_small"),
    ("M7",            BASE + " + surp_xl + spill_xl",                "spill_xl"),
    ("M_spill2_med",  BASE + " + surp_medium + spill2_medium",       "spill2_medium"),
]

# ---------------------------------------------------------------------------
# 3. Fit models
# ---------------------------------------------------------------------------
log.info("=== Step 2/3: Fit mixed-effects models ===")

def _extract_stats(result, predictor):
    if predictor is None or predictor not in result.params:
        return np.nan, np.nan, np.nan
    return result.params[predictor], result.bse[predictor], result.pvalues[predictor]

records = []
m0_ll   = None

model_bar = tqdm(MODEL_SPECS, desc="LME models", unit="model")
for name, formula, key_pred in model_bar:
    model_bar.set_description(f"Fitting {name}")

    extra_cols = [t.strip() for t in formula.split("~")[1].split("+")]
    extra_cols = [c for c in extra_cols
                  if c not in ("word_length", "log_freq", "prev_log_rt")]
    missing = [c for c in extra_cols if c and c not in df.columns]
    if missing:
        log.warning("%s SKIPPED -- missing columns: %s", name, missing)
        records.append({"model": name, "formula": formula,
                         "loglik": np.nan, "delta_loglik": np.nan,
                         "key_predictor": key_pred,
                         "beta": np.nan, "se": np.nan, "pvalue": np.nan,
                         "status": "skipped"})
        continue

    cols_needed = base_required + [c for c in extra_cols if c]
    model_df = df.dropna(subset=[c for c in cols_needed if c in df.columns]).copy()
    log.debug("%s: fitting on %d rows", name, len(model_df))

    try:
        result = smf.mixedlm(formula, model_df, groups=model_df["subject"]).fit(
            reml=False, method="lbfgs", maxiter=200
        )
        ll = result.llf
        if not np.isfinite(ll):
            log.warning("  %s lbfgs non-finite -- retrying with cg", name)
            result = smf.mixedlm(formula, model_df, groups=model_df["subject"]).fit(
                reml=False, method="cg", maxiter=300
            )
            ll = result.llf
        if m0_ll is None:
            m0_ll = ll
        delta_ll = ll - m0_ll
        beta, se, pval = _extract_stats(result, key_pred)
        log.info("  %s  ll=%.2f  Dll=%.2f  b=%s  p=%s",
                 name, ll, delta_ll,
                 f"{beta:.4f}" if not np.isnan(beta) else "n/a",
                 f"{pval:.4g}" if not np.isnan(pval) else "n/a")
        records.append({"model": name, "formula": formula,
                         "loglik": ll, "delta_loglik": delta_ll,
                         "key_predictor": key_pred,
                         "beta": beta, "se": se, "pvalue": pval,
                         "status": "ok"})
    except Exception as exc:
        log.error("%s FAILED: %s", name, exc)
        log.debug(traceback.format_exc())
        records.append({"model": name, "formula": formula,
                         "loglik": np.nan, "delta_loglik": np.nan,
                         "key_predictor": key_pred,
                         "beta": np.nan, "se": np.nan, "pvalue": np.nan,
                         "status": f"error: {exc}"})

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
log.info("=== Step 3/3: Save geco_model_results.csv ===")
try:
    results_df = pd.DataFrame(records)
    out_path = LME_DIR / "geco_model_results.csv"
    results_df.to_csv(out_path, index=False)
    log.info("Saved %s", out_path)
    log.info("\n%s", results_df[["model", "delta_loglik", "key_predictor",
                                  "beta", "pvalue", "status"]].to_string(index=False))
except Exception as e:
    die("Failed to save geco_model_results.csv", e)

log.info("=== GECO LME complete. Log: %s ===", LOG_DIR / "04_lme_analysis_geco.log")
