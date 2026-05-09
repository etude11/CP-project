"""
GECO Pipeline Step 3: Merge surprisal, entropy, and fixation data.
Reads geco_reading_times.csv + per-model surprisal/entropy CSVs,
joins on WORD_ID, and outputs geco_full_dataset.csv.
"""

import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT      = Path(__file__).resolve().parent.parent
LOG_DIR   = ROOT / "logs"
SURP_DIR  = ROOT / "outputs" / "surprisal"
ENT_DIR   = ROOT / "outputs" / "entropy"
MERGED_DIR= ROOT / "outputs" / "merged"
LOG_DIR.mkdir(parents=True, exist_ok=True)
MERGED_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "03_merge_geco.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)

def die(msg, exc=None):
    log.error(msg)
    if exc:
        log.debug(traceback.format_exc())
    sys.exit(1)

# ---------------------------------------------------------------------------
# 1. Load base reading times
# ---------------------------------------------------------------------------
log.info("=== Step 1/4: Load geco_reading_times.csv ===")
rt_path = ROOT / "data" / "processed" / "geco_reading_times.csv"
if not rt_path.exists():
    die(f"geco_reading_times.csv not found. Run 00_prepare_data_geco.py first.")
try:
    df = pd.read_csv(rt_path)
    log.info("Base RT: %d rows  |  %d participants", len(df), df["subject"].nunique())
except Exception as e:
    die("Failed to load geco_reading_times.csv", e)

words_path = ROOT / "data" / "processed" / "geco_words.csv"
words_df = pd.read_csv(words_path) if words_path.exists() else None

# ---------------------------------------------------------------------------
# 2. Merge surprisal + entropy for each model
# ---------------------------------------------------------------------------
MODELS = [
    ("gpt2_small",  "gpt2_small"),
    ("gpt2_medium", "gpt2_medium"),
    ("gpt2_xl",     "gpt2_xl"),
]

log.info("=== Step 2/4: Merge surprisal and entropy ===")

# GECO words are identified by (story_id, sentence_id, word_position).
# The extraction scripts output (story_id, word_position, word, surprisal).
# We merge on (story_id, word_position) which is unique per word token in GECO.

for model_key, tag in MODELS:
    surp_path = SURP_DIR / f"geco_{tag}_surprisal.csv"
    ent_path  = ENT_DIR  / f"geco_{tag}_entropy.csv"

    if surp_path.exists():
        try:
            surp_df = pd.read_csv(surp_path)
            surp_col = [c for c in surp_df.columns if "surprisal" in c.lower() or c == "surprisal"]
            if surp_col:
                surp_df = surp_df.rename(columns={surp_col[0]: f"surprisal_{model_key}"})
                merge_cols = [c for c in ["story_id", "word_position"] if c in surp_df.columns]
                df = df.merge(
                    surp_df[merge_cols + [f"surprisal_{model_key}"]],
                    on=merge_cols, how="left"
                )
                log.info("Merged surprisal_%s: %d non-null",
                         model_key, df[f"surprisal_{model_key}"].notna().sum())
            else:
                log.warning("No surprisal column in %s", surp_path)
        except Exception as e:
            log.error("Failed to merge surprisal for %s: %s", model_key, e)
    else:
        log.warning("Surprisal file not found: %s -- skipping %s", surp_path, model_key)

    if ent_path.exists():
        try:
            ent_df = pd.read_csv(ent_path)
            ent_col = [c for c in ent_df.columns if "entropy" in c.lower() or c == "entropy"]
            if ent_col:
                ent_df = ent_df.rename(columns={ent_col[0]: f"entropy_{model_key}"})
                merge_cols = [c for c in ["story_id", "word_position"] if c in ent_df.columns]
                df = df.merge(
                    ent_df[merge_cols + [f"entropy_{model_key}"]],
                    on=merge_cols, how="left"
                )
                log.info("Merged entropy_%s: %d non-null",
                         model_key, df[f"entropy_{model_key}"].notna().sum())
            else:
                log.warning("No entropy column in %s", ent_path)
        except Exception as e:
            log.error("Failed to merge entropy for %s: %s", model_key, e)
    else:
        log.warning("Entropy file not found: %s -- skipping %s", ent_path, model_key)

# ---------------------------------------------------------------------------
# 3. Add lag-2 spillover for medium (computed inline)
# ---------------------------------------------------------------------------
log.info("=== Step 3/4: Compute spillover columns ===")
df = df.sort_values(["subject", "story_id", "word_position"])
for model_key, tag in MODELS:
    surp_col = f"surprisal_{model_key}"
    if surp_col in df.columns:
        spill_col = f"spillover_{model_key}"
        df[spill_col] = df.groupby(["subject", "story_id"])[surp_col].shift(1)
        log.info("Added %s: %d non-null", spill_col, df[spill_col].notna().sum())

if "surprisal_gpt2_medium" in df.columns:
    df["spill2_gpt2_medium"] = df.groupby(
        ["subject", "story_id"])["surprisal_gpt2_medium"].shift(2)
    log.info("Added spill2_gpt2_medium (lag-2)")

# ---------------------------------------------------------------------------
# 4. Save
# ---------------------------------------------------------------------------
log.info("=== Step 4/4: Save geco_full_dataset.csv ===")
try:
    out_path = MERGED_DIR / "geco_full_dataset.csv"
    df.to_csv(out_path, index=False)
    log.info("Saved %s  (%d rows, %d columns)", out_path, len(df), len(df.columns))
    log.debug("Columns: %s", list(df.columns))
except Exception as e:
    die("Failed to save geco_full_dataset.csv", e)

log.info("=== GECO merge complete. Log: %s ===", LOG_DIR / "03_merge_geco.log")
