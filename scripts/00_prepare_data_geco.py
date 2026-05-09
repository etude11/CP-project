"""
GECO Pipeline Step 0: Data Preparation
Ghent Eye-Tracking Corpus (English monolingual data).

Input files (data/raw/geco/):
  EnglishMaterial.xlsx        -- 54,362 word tokens, columns:
      WORD_ID, SENTENCE_ID, CHRON_ID, WORD, PART_OF_SPEECH,
      CONTENT_WORD, WORD_LENGTH, IA_AREA, IA_TOP/BOTTOM/LEFT/RIGHT
  MonolingualReadingData.xlsx -- 774,015 rows (14 participants x 55K words):
      PP_NR, WORD_ID, WORD, WORD_GAZE_DURATION (first-pass RT in ms),
      WORD_SKIP (0=fixated, 1=skipped), WORD_FIRST_FIXATION_DURATION,
      WORD_TOTAL_READING_TIME, WORD_FIXATION_COUNT, ...

Design choices:
  DV  = WORD_GAZE_DURATION (first-pass reading time, analogous to self-paced RT)
  Filter: exclude WORD_SKIP==1 (skipped words have no valid gaze duration)
  story_id  = first element of WORD_ID split on '-'  (parts 1-4 of the novel)
  sentence_id = SENTENCE_ID from EnglishMaterial
  word_position = CHRON_ID (global chronological position, used for merge)
"""

import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from wordfreq import word_frequency

ROOT      = Path(__file__).resolve().parent.parent
GECO_DIR  = ROOT / "data" / "raw" / "geco"
DATA_PROC = ROOT / "data" / "processed"
LOG_DIR   = ROOT / "logs"
DATA_PROC.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "00_prepare_data_geco.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)

def die(msg, exc=None):
    log.error(msg)
    if exc: log.debug(traceback.format_exc())
    sys.exit(1)

# ---------------------------------------------------------------------------
# 1. Load EnglishMaterial
# ---------------------------------------------------------------------------
log.info("=== Step 1/7: Load EnglishMaterial.xlsx ===")
mat_path = GECO_DIR / "EnglishMaterial.xlsx"
if not mat_path.exists():
    die(f"EnglishMaterial.xlsx not found in {GECO_DIR}")
try:
    mat = pd.read_excel(mat_path, engine="openpyxl")
    log.info("EnglishMaterial: %d rows, %d cols", len(mat), len(mat.columns))
    log.debug("Columns: %s", list(mat.columns))
except Exception as e:
    die("Failed to load EnglishMaterial.xlsx", e)

# WORD_ID format: "part-trial-pos", e.g. "1-5-1"
# SENTENCE_ID format: "part-sent", e.g. "1-1"
mat["story_id"]      = mat["WORD_ID"].str.split("-").str[0].astype(int)
mat["sentence_id"]   = mat["SENTENCE_ID"]
mat["word_position"] = mat["CHRON_ID"].astype(int)   # global chronological order
mat["word"]          = mat["WORD"].astype(str)

words_df = mat[["WORD_ID", "story_id", "sentence_id", "word_position",
                "word", "WORD_LENGTH"]].copy()
words_df = words_df.sort_values("word_position").reset_index(drop=True)
log.info("Word tokens: %d  |  sentences: %d  |  stories (parts): %d",
         len(words_df), words_df["sentence_id"].nunique(),
         words_df["story_id"].nunique())

# ---------------------------------------------------------------------------
# 2. Load MonolingualReadingData (230 MB — load only needed columns)
# ---------------------------------------------------------------------------
log.info("=== Step 2/7: Load MonolingualReadingData.xlsx (230 MB, ~1-2 min) ===")
rt_path = GECO_DIR / "MonolingualReadingData.xlsx"
if not rt_path.exists():
    die(f"MonolingualReadingData.xlsx not found in {GECO_DIR}")
try:
    cols = ["PP_NR", "WORD_ID", "WORD_GAZE_DURATION", "WORD_SKIP"]
    mrd = pd.read_excel(rt_path, engine="openpyxl", usecols=cols)
    log.info("MonolingualReadingData: %d rows, %d participants",
             len(mrd), mrd["PP_NR"].nunique())
except Exception as e:
    die("Failed to load MonolingualReadingData.xlsx", e)

# Coerce numeric (some cells may be strings)
for col in ["WORD_GAZE_DURATION", "WORD_SKIP"]:
    mrd[col] = pd.to_numeric(mrd[col], errors="coerce")
mrd = mrd.rename(columns={"PP_NR": "subject", "WORD_GAZE_DURATION": "RT"})
log.info("Subjects: %s", sorted(mrd["subject"].unique().tolist()))

# ---------------------------------------------------------------------------
# 3. Join fixation data with word properties
# ---------------------------------------------------------------------------
log.info("=== Step 3/7: Join on WORD_ID ===")
merged = mrd.merge(words_df, on="WORD_ID", how="inner")
log.info("After join: %d rows", len(merged))

# ---------------------------------------------------------------------------
# 4. Filter: exclude skipped words (WORD_SKIP==1 or RT is NaN/zero)
# ---------------------------------------------------------------------------
log.info("=== Step 4/7: Filter skipped words and outliers ===")
n0 = len(merged)
merged = merged[merged["WORD_SKIP"] == 0].copy()
log.info("After skip filter (WORD_SKIP==0): %d rows (dropped %d)", len(merged), n0 - len(merged))

n1 = len(merged)
merged = merged[merged["RT"].notna() & (merged["RT"] > 0)].copy()
log.info("After NaN/zero RT filter: %d rows (dropped %d)", len(merged), n1 - len(merged))

# Standard gaze duration trim: 80–1200 ms (consistent with literature)
n2 = len(merged)
merged = merged[(merged["RT"] >= 80) & (merged["RT"] <= 1200)].copy()
log.info("After 80-1200 ms trim: %d rows (dropped %d)", len(merged), n2 - len(merged))

merged["log_rt"] = np.log(merged["RT"])

# ---------------------------------------------------------------------------
# 5. Predictors
# ---------------------------------------------------------------------------
log.info("=== Step 5/7: Add predictors ===")

# Word length already in EnglishMaterial as WORD_LENGTH
merged["word_length"] = merged["WORD_LENGTH"].astype(int)

log.info("  Computing log_freq (wordfreq) ...")
unique_words = merged["word"].dropna().unique()
freq_cache = {}
for w in tqdm(unique_words, desc="log_freq", unit="word"):
    cleaned = str(w).lower().strip(".,!?;:\"'()-")
    try:
        freq_cache[w] = np.log(word_frequency(cleaned, "en") + 1e-9)
    except Exception:
        freq_cache[w] = np.nan
merged["log_freq"] = merged["word"].map(freq_cache)

log.info("  Computing prev_log_rt (lagged within subject-sentence) ...")
merged = merged.sort_values(["subject", "story_id", "sentence_id", "word_position"])
merged["prev_log_rt"] = merged.groupby(
    ["subject", "story_id", "sentence_id"])["log_rt"].shift(1)

n3 = len(merged)
merged = merged.dropna(subset=["prev_log_rt", "log_freq"]).copy()
log.info("After NaN predictor drop: %d rows (dropped %d)", len(merged), n3 - len(merged))

log.info("Final GECO dataset: %d rows  |  %d subjects",
         len(merged), merged["subject"].nunique())

# ---------------------------------------------------------------------------
# 6. Save word list for surprisal extraction
# ---------------------------------------------------------------------------
log.info("=== Step 6/7: Save geco_words.csv ===")
# Extraction script expects: story_id, sentence_id, word_position, word
geco_words = words_df[["WORD_ID", "story_id", "sentence_id",
                        "word_position", "word"]].copy()
out_words = DATA_PROC / "geco_words.csv"
geco_words.to_csv(out_words, index=False)
log.info("Saved %s  (%d rows)", out_words, len(geco_words))

# ---------------------------------------------------------------------------
# 7. Save reading times
# ---------------------------------------------------------------------------
log.info("=== Step 7/7: Save geco_reading_times.csv ===")
keep = ["subject", "WORD_ID", "story_id", "sentence_id", "word_position",
        "word", "RT", "log_rt", "word_length", "log_freq", "prev_log_rt"]
out_rt = DATA_PROC / "geco_reading_times.csv"
merged[keep].reset_index(drop=True).to_csv(out_rt, index=False)
log.info("Saved %s  (%d rows)", out_rt, len(merged))

log.info("=== GECO prep complete. Log: %s ===",
         LOG_DIR / "00_prepare_data_geco.log")
