"""
Phase 3.3: LME Analysis – PCFG vs. Neural Surprisal.

Fits Linear Mixed-Effects models on the PCFG-annotated dataset and saves
results to outputs/lme/pcfg_model_results.csv.

Full-dataset models (60-subject subsample, seed 42):
  M0_p  – baseline (word_length, log_freq, prev_log_rt)
  M2_p  – M0_p + surp_medium  (GPT-2 Medium, refitted on PCFG-available rows)
  M8    – M0_p + pcfg_surp
  M9    – M0_p + pcfg_surp + surp_medium

Sub-group models (same 60 subjects, rows split by construction_type):
  For each subset ∈ {complex, common}:
    M0_<subset>, M2_<subset>, M8_<subset>
  Δ log-lik is computed relative to M0_<subset> within each group.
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
        logging.FileHandler(LOG_DIR / "08_pcfg_lme_analysis.log", mode="w"),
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
log.info("=== Step 1/4: Load full_dataset_with_pcfg.csv ===")
ds_path = ROOT / "outputs" / "merged" / "full_dataset_with_pcfg.csv"
if not ds_path.exists():
    die(f"Not found: {ds_path}.  Run 07_merge_pcfg_outputs.py first.")

try:
    df = pd.read_csv(ds_path)
    log.info("Loaded: %d rows, %d cols", len(df), len(df.columns))
except Exception as exc:
    die("Failed to load dataset", exc)

# Rename for clean formula strings
rename = {
    "surprisal_gpt2_medium": "surp_medium",
    "pcfg_surprisal":        "pcfg_surp",
}
df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

# Drop rows without base predictors
BASE_COLS = ["log_rt", "word_length", "log_freq", "prev_log_rt", "subject"]
missing   = [c for c in BASE_COLS if c not in df.columns]
if missing:
    die(f"Base predictor columns missing: {missing}")

n_before = len(df)
df       = df.dropna(subset=BASE_COLS).copy()
log.info("After dropping NaN in base cols: %d rows (dropped %d)", len(df), n_before - len(df))

# Keep only rows with PCFG surprisal
n_before = len(df)
df       = df.dropna(subset=["pcfg_surp"]).copy()
log.info("After dropping NaN PCFG surprisal: %d rows (dropped %d)", len(df), n_before - len(df))
log.info("Subjects: %d", df["subject"].nunique())

# Subsample 60 subjects (same seed as Phase 2 for reproducibility)
N_SUBJECTS   = 60
rng          = np.random.default_rng(42)
sampled_subj = rng.choice(df["subject"].unique(), size=min(N_SUBJECTS, df["subject"].nunique()), replace=False)
df           = df[df["subject"].isin(sampled_subj)].copy()
log.info("Subsampled to %d subjects: %d rows", df["subject"].nunique(), len(df))

# ---------------------------------------------------------------------------
# 2. Model helper
# ---------------------------------------------------------------------------
BASE = "log_rt ~ word_length + log_freq + prev_log_rt"


def fit_model(formula: str, data: pd.DataFrame, name: str):
    """Fit a MixedLM model, falling back from lbfgs to cg if ll is non-finite."""
    try:
        res = smf.mixedlm(formula, data, groups=data["subject"]).fit(
            reml=False, method="lbfgs", maxiter=200
        )
        ll = res.llf
        if not np.isfinite(ll):
            log.warning("  %s lbfgs non-finite ll – retrying with cg", name)
            res = smf.mixedlm(formula, data, groups=data["subject"]).fit(
                reml=False, method="cg", maxiter=300
            )
            ll = res.llf
        return res, ll
    except Exception as exc:
        log.error("%s FAILED: %s", name, exc)
        log.debug(traceback.format_exc())
        return None, np.nan


def extract_stats(result, predictor: str):
    if result is None or predictor is None or predictor not in result.params:
        return np.nan, np.nan, np.nan
    return result.params[predictor], result.bse[predictor], result.pvalues[predictor]


# ---------------------------------------------------------------------------
# 3. Full-dataset models
# ---------------------------------------------------------------------------
log.info("=== Step 2/4: Fit full-dataset models (M0_p, M2_p, M8, M9) ===")

FULL_MODELS = [
    ("M0_p", BASE,                            None),
    ("M2_p", BASE + " + surp_medium",         "surp_medium"),
    ("M8",   BASE + " + pcfg_surp",           "pcfg_surp"),
    ("M9",   BASE + " + pcfg_surp + surp_medium", "pcfg_surp"),
]

records = []
m0p_ll  = None

for name, formula, key_pred in tqdm(FULL_MODELS, desc="Full models"):
    # Check required columns present
    extra = [t.strip() for t in formula.split("~")[1].split("+")]
    extra = [c for c in extra if c not in ("word_length", "log_freq", "prev_log_rt")]
    missing = [c for c in extra if c and c not in df.columns]
    if missing:
        log.warning("%s SKIPPED – missing: %s", name, missing)
        records.append({
            "model": name, "subset": "all", "formula": formula,
            "loglik": np.nan, "delta_loglik": np.nan,
            "key_predictor": key_pred,
            "beta": np.nan, "se": np.nan, "pvalue": np.nan,
            "status": "skipped",
        })
        continue

    cols_needed = BASE_COLS + [c for c in extra if c]
    model_df    = df.dropna(subset=[c for c in cols_needed if c in df.columns]).copy()
    log.debug("%s: %d rows", name, len(model_df))

    result, ll = fit_model(formula, model_df, name)
    if m0p_ll is None and name == "M0_p" and np.isfinite(ll):
        m0p_ll = ll

    delta_ll        = (ll - m0p_ll) if (np.isfinite(ll) and m0p_ll is not None) else np.nan
    beta, se, pval  = extract_stats(result, key_pred)
    log.info("  %s  ll=%.2f  Dll=%.2f  b=%s  p=%s",
             name, ll, delta_ll if np.isfinite(delta_ll) else float("nan"),
             f"{beta:.4f}" if np.isfinite(beta) else "n/a",
             f"{pval:.4g}" if np.isfinite(pval) else "n/a")

    records.append({
        "model": name, "subset": "all", "formula": formula,
        "loglik": ll, "delta_loglik": delta_ll,
        "key_predictor": key_pred,
        "beta": beta, "se": se, "pvalue": pval,
        "status": "ok" if result is not None else "error",
    })

# ---------------------------------------------------------------------------
# 4. Sub-group analysis: complex vs. common constructions
# ---------------------------------------------------------------------------
log.info("=== Step 3/4: Sub-group analysis by construction_type ===")

if "construction_type" not in df.columns:
    log.warning("construction_type column not found – skipping sub-group analysis")
else:
    SUBGROUP_MODELS = [
        ("M0", BASE,                    None),
        ("M2", BASE + " + surp_medium", "surp_medium"),
        ("M8", BASE + " + pcfg_surp",   "pcfg_surp"),
    ]

    for subset_label in ("complex", "common"):
        subset_df = df[df["construction_type"] == subset_label].copy()
        log.info("Subset '%s': %d rows", subset_label, len(subset_df))

        if len(subset_df) < 1000:
            log.warning("Too few rows for sub-group '%s' – skipping", subset_label)
            continue

        m0_sub_ll = None

        for mname, formula, key_pred in SUBGROUP_MODELS:
            full_name = f"{mname}_{subset_label}"

            extra   = [t.strip() for t in formula.split("~")[1].split("+")]
            extra   = [c for c in extra if c not in ("word_length", "log_freq", "prev_log_rt")]
            missing = [c for c in extra if c and c not in subset_df.columns]
            if missing:
                log.warning("%s SKIPPED – missing: %s", full_name, missing)
                continue

            cols_needed = BASE_COLS + [c for c in extra if c]
            model_df    = subset_df.dropna(subset=[c for c in cols_needed if c in subset_df.columns]).copy()
            log.debug("%s: %d rows", full_name, len(model_df))

            result, ll = fit_model(formula, model_df, full_name)
            if mname == "M0" and np.isfinite(ll):
                m0_sub_ll = ll

            delta_ll       = (ll - m0_sub_ll) if (np.isfinite(ll) and m0_sub_ll is not None) else np.nan
            beta, se, pval = extract_stats(result, key_pred)
            log.info("  %s  ll=%.2f  Dll=%.2f  b=%s  p=%s",
                     full_name, ll, delta_ll if np.isfinite(delta_ll) else float("nan"),
                     f"{beta:.4f}" if np.isfinite(beta) else "n/a",
                     f"{pval:.4g}" if np.isfinite(pval) else "n/a")

            records.append({
                "model": full_name, "subset": subset_label, "formula": formula,
                "loglik": ll, "delta_loglik": delta_ll,
                "key_predictor": key_pred,
                "beta": beta, "se": se, "pvalue": pval,
                "status": "ok" if result is not None else "error",
            })

# ---------------------------------------------------------------------------
# 5. Save
# ---------------------------------------------------------------------------
log.info("=== Step 4/4: Save pcfg_model_results.csv ===")
out_df   = pd.DataFrame(records)
out_path = LME_DIR / "pcfg_model_results.csv"
out_df.to_csv(out_path, index=False)
log.info("Saved %s", out_path)
log.info("\n%s",
         out_df[["model", "subset", "delta_loglik", "key_predictor", "beta", "pvalue", "status"]]
         .to_string(index=False))
log.info("=== Phase 3.3 (PCFG LME) complete ===")
