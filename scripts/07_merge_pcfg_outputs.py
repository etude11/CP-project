"""
Phase 3.2: Merge PCFG surprisal into full dataset.

Left-joins pcfg_surprisal.csv onto full_dataset.csv on (story_id, word_position),
adding pcfg_surprisal and construction_type columns.  Words not covered by the
parse file receive NaN (they are dropped in the LME step).
"""

import logging
import sys
import traceback
from pathlib import Path

import pandas as pd

ROOT    = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
MRG_DIR = ROOT / "outputs" / "merged"
LOG_DIR.mkdir(parents=True, exist_ok=True)
MRG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "07_merge_pcfg_outputs.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)


def die(msg, exc=None):
    log.error(msg)
    if exc:
        log.debug(traceback.format_exc())
    sys.exit(1)


# ---------------------------------------------------------------------------
# Step 1 – Load datasets
# ---------------------------------------------------------------------------
log.info("=== Step 1/3: Load datasets ===")

full_path = ROOT / "outputs" / "merged" / "full_dataset.csv"
pcfg_path = ROOT / "outputs" / "surprisal" / "pcfg_surprisal.csv"

for p in (full_path, pcfg_path):
    if not p.exists():
        die(f"Required file not found: {p}")

try:
    df_full = pd.read_csv(full_path)
    log.info("full_dataset.csv: %d rows, %d cols", len(df_full), len(df_full.columns))
except Exception as exc:
    die("Failed to load full_dataset.csv", exc)

try:
    df_pcfg = pd.read_csv(pcfg_path)
    log.info("pcfg_surprisal.csv: %d rows, %d cols", len(df_pcfg), len(df_pcfg.columns))
    log.info("Construction type distribution:\n%s",
             df_pcfg["construction_type"].value_counts().to_string())
except Exception as exc:
    die("Failed to load pcfg_surprisal.csv", exc)

# ---------------------------------------------------------------------------
# Step 2 – Left join
# ---------------------------------------------------------------------------
log.info("=== Step 2/3: Left-join PCFG surprisal onto full dataset ===")

try:
    df_merged = df_full.merge(
        df_pcfg[["story_id", "word_position", "pcfg_surprisal", "construction_type"]],
        on=["story_id", "word_position"],
        how="left",
    )
    n_covered = df_merged["pcfg_surprisal"].notna().sum()
    pct       = 100.0 * n_covered / len(df_merged)
    log.info("Merged: %d rows, %d cols", len(df_merged), len(df_merged.columns))
    log.info("PCFG coverage: %d / %d rows (%.1f%%)", n_covered, len(df_merged), pct)
    log.info("Construction type (merged):\n%s",
             df_merged["construction_type"].value_counts().to_string())
except Exception as exc:
    die("Merge failed", exc)

# ---------------------------------------------------------------------------
# Step 3 – Save
# ---------------------------------------------------------------------------
log.info("=== Step 3/3: Save full_dataset_with_pcfg.csv ===")
out_path = MRG_DIR / "full_dataset_with_pcfg.csv"
try:
    df_merged.to_csv(out_path, index=False)
    log.info("Saved %s", out_path)
except Exception as exc:
    die("Failed to save", exc)

log.info("=== Phase 3.2 (PCFG merge) complete ===")
