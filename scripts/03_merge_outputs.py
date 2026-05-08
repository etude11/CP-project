"""
Phase 3: Merge Outputs
Run locally after rsync of HPC outputs.
"""

import logging
import sys
import traceback
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT       = Path(__file__).resolve().parent.parent
LOG_DIR    = ROOT / "logs"
DATA_PROC  = ROOT / "data" / "processed"
SURP_DIR   = ROOT / "outputs" / "surprisal"
ENT_DIR    = ROOT / "outputs" / "entropy"
MERGED_DIR = ROOT / "outputs" / "merged"
LOG_DIR.mkdir(parents=True, exist_ok=True)
MERGED_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "03_merge_outputs.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)

def die(msg, exc=None):
    log.error(msg)
    if exc:
        log.debug(traceback.format_exc())
    sys.exit(1)

MODELS = ["gpt2_small", "gpt2_medium", "gpt2_xl"]

# ---------------------------------------------------------------------------
# 1. Load reading times
# ---------------------------------------------------------------------------
log.info("=== Step 1/4: Load reading_times.csv ===")
rt_path = DATA_PROC / "reading_times.csv"
if not rt_path.exists():
    die(f"reading_times.csv not found at {rt_path}. Run 00_prepare_data.py first.")
try:
    rt = pd.read_csv(rt_path)
    log.info("Loaded reading_times.csv: %d rows, %d subjects, %d stories",
             len(rt), rt["subject"].nunique(), rt["story_id"].nunique())
except Exception as e:
    die("Failed to load reading_times.csv", e)

# ---------------------------------------------------------------------------
# 2. Merge surprisals
# ---------------------------------------------------------------------------
log.info("=== Step 2/4: Merge surprisal files ===")
for model in tqdm(MODELS, desc="Surprisal files", unit="model"):
    surp_path = SURP_DIR / f"{model}_surprisal.csv"
    if not surp_path.exists():
        log.warning("MISSING: %s -- skipping. Run 01_extract_surprisal.py for %s.", surp_path, model)
        continue
    try:
        surp = pd.read_csv(surp_path)[["story_id", "word_position", "surprisal"]]
        surp = surp.rename(columns={"surprisal": f"surprisal_{model}"})
        before = len(rt)
        rt = rt.merge(surp, on=["story_id", "word_position"], how="left")
        nan_new = rt[f"surprisal_{model}"].isna().sum()
        log.info("  Merged surprisal_%s: %d rows in file  |  %d NaN after merge",
                 model, len(surp), nan_new)
        if nan_new > 0:
            log.warning("  %d RT rows had no matching surprisal for %s", nan_new, model)
    except Exception as e:
        log.error("Failed to merge surprisal for %s: %s", model, e)
        log.debug(traceback.format_exc())

# ---------------------------------------------------------------------------
# 3. Merge entropies
# ---------------------------------------------------------------------------
log.info("=== Step 3/4: Merge entropy files ===")
for model in tqdm(MODELS, desc="Entropy files", unit="model"):
    ent_path = ENT_DIR / f"{model}_entropy.csv"
    if not ent_path.exists():
        log.warning("MISSING: %s -- skipping. Run 02_extract_entropy.py for %s.", ent_path, model)
        continue
    try:
        ent = pd.read_csv(ent_path)[["story_id", "word_position", "entropy"]]
        ent = ent.rename(columns={"entropy": f"entropy_{model}"})
        rt = rt.merge(ent, on=["story_id", "word_position"], how="left")
        nan_new = rt[f"entropy_{model}"].isna().sum()
        log.info("  Merged entropy_%s: %d rows in file  |  %d NaN after merge",
                 model, len(ent), nan_new)
        if nan_new > 0:
            log.warning("  %d RT rows had no matching entropy for %s", nan_new, model)
    except Exception as e:
        log.error("Failed to merge entropy for %s: %s", model, e)
        log.debug(traceback.format_exc())

# ---------------------------------------------------------------------------
# 4. Add spillover columns + save
# ---------------------------------------------------------------------------
log.info("=== Step 4/4: Add spillover columns and save ===")
rt = rt.sort_values(["story_id", "word_position"]).reset_index(drop=True)

for model in tqdm(MODELS, desc="Spillover columns", unit="model"):
    col = f"surprisal_{model}"
    if col not in rt.columns:
        log.warning("Cannot compute spillover for %s: %s column missing", model, col)
        continue
    spill_col = f"spillover_surprisal_{model}"
    rt[spill_col] = rt.groupby("story_id")[col].shift(1)
    nan_spill = rt[spill_col].isna().sum()
    log.info("  Added %s  (%d NaN -- expected at story boundaries)", spill_col, nan_spill)

out_path = MERGED_DIR / "full_dataset.csv"
try:
    rt.to_csv(out_path, index=False)
    log.info("Saved %s  (%d rows, %d columns)", out_path, len(rt), len(rt.columns))
    log.info("Columns: %s", list(rt.columns))
except Exception as e:
    die("Failed to save full_dataset.csv", e)

log.info("=== Phase 3 complete. Log: %s ===", LOG_DIR / "03_merge_outputs.log")
