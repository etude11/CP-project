"""
Phase 1: Data Preparation
"""

import subprocess
import sys
import logging
import traceback
from pathlib import Path

import pandas as pd
import numpy as np
from wordfreq import word_frequency
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW  = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
NS_DIR    = DATA_RAW / "natural_stories"
LOG_DIR   = ROOT / "logs"

DATA_PROC.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "00_prepare_data.log", mode="w"),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def die(msg, exc=None):
    log.error(msg)
    if exc:
        log.debug(traceback.format_exc())
    sys.exit(1)


# ---------------------------------------------------------------------------
# 1. Clone Natural Stories
# ---------------------------------------------------------------------------
log.info("=== Step 1/8: Clone Natural Stories Corpus ===")
if NS_DIR.exists():
    log.info("Already present at %s -- skipping clone", NS_DIR)
else:
    log.info("Cloning into %s ...", NS_DIR)
    try:
        proc = subprocess.run(
            ["git", "clone", "--progress",
             "https://github.com/languageMIT/naturalstories.git",
             str(NS_DIR)],
            capture_output=False,
            check=True,
        )
        log.info("Clone complete.")
    except subprocess.CalledProcessError as e:
        die("git clone failed", e)

# ---------------------------------------------------------------------------
# 2. Locate words file
# ---------------------------------------------------------------------------
log.info("=== Step 2/8: Locate word tokens file ===")
candidates = [
    NS_DIR / "naturalstories_RTS" / "processed_wordinfo.tsv",
    NS_DIR / "corpus" / "natural_stories_words.tsv",
]
words_path = next((p for p in candidates if p.exists()), None)
if words_path is None:
    die(f"Could not find natural_stories_words.tsv. Tried: {candidates}")
log.info("Words file: %s", words_path)

# ---------------------------------------------------------------------------
# 3. Load words file
# ---------------------------------------------------------------------------
log.info("=== Step 3/8: Load word tokens ===")
try:
    words_df = pd.read_csv(words_path, sep="\t")
    log.info("Raw words shape: %s", words_df.shape)
except Exception as e:
    die("Failed to read words file", e)

words_df.columns = [c.strip().lower() for c in words_df.columns]
log.debug("Columns: %s", list(words_df.columns))

rename_map = {}
for col in words_df.columns:
    if col in ("item", "story", "story_id"):           rename_map[col] = "story_id"
    elif col in ("zone", "word_pos", "word_position",
                 "position"):                          rename_map[col] = "word_position"
    elif col in ("word", "token"):                     rename_map[col] = "word"
words_df = words_df.rename(columns=rename_map)

missing = [c for c in ("story_id", "word_position", "word") if c not in words_df.columns]
if missing:
    die(f"Words file missing expected columns after rename: {missing}. "
        f"Actual columns: {list(words_df.columns)}")

words_df = words_df[["story_id", "word_position", "word"]].drop_duplicates()
log.info("Words after dedup: %s rows", len(words_df))

# ---------------------------------------------------------------------------
# 4. Assign sentence IDs
# ---------------------------------------------------------------------------
log.info("=== Step 4/8: Assign sentence IDs ===")

def assign_sentence_ids(df):
    df = df.sort_values("word_position").reset_index(drop=True)
    sid, sids = 1, []
    for _, row in df.iterrows():
        sids.append(sid)
        if str(row["word"]).rstrip().endswith((".", "!", "?")):
            sid += 1
    df["sentence_id"] = sids
    return df

story_groups = list(words_df.groupby("story_id"))
chunks = []
for story_id, grp in tqdm(story_groups, desc="Assigning sentence IDs", unit="story"):
    try:
        chunks.append(assign_sentence_ids(grp))
    except Exception as e:
        log.warning("sentence ID assignment failed for story %s: %s", story_id, e)
        log.debug(traceback.format_exc())
        chunks.append(grp)

words_df = pd.concat(chunks, ignore_index=True)
log.info("Sentence ID assignment done. Unique sentences: %d",
         words_df["sentence_id"].nunique())

# ---------------------------------------------------------------------------
# 5. Locate and load reading times
# ---------------------------------------------------------------------------
log.info("=== Step 5/8: Load reading times ===")
rt_candidates = [
    NS_DIR / "naturalstories_RTS" / "processed_RTs.tsv",
    NS_DIR / "corpus" / "processed_RTs.tsv",
]
rt_path = next((p for p in rt_candidates if p.exists()), None)
if rt_path is None:
    die(f"Could not find processed_RTs.tsv. Tried: {rt_candidates}")
log.info("RT file: %s", rt_path)

try:
    rt_df = pd.read_csv(rt_path, sep="\t")
    log.info("Raw RT shape: %s", rt_df.shape)
except Exception as e:
    die("Failed to read RT file", e)

rt_df.columns = [c.strip().lower() for c in rt_df.columns]
log.debug("RT columns: %s", list(rt_df.columns))

rename_rt = {}
for col in rt_df.columns:
    if col in ("worker", "subject", "workerid", "subj",
               "subject_id"):                          rename_rt[col] = "subject"
    elif col in ("item", "story", "story_id"):         rename_rt[col] = "story_id"
    elif col in ("zone", "word_pos", "word_position",
                 "position"):                          rename_rt[col] = "word_position"
    elif col in ("rt", "reading_time", "time"):        rename_rt[col] = "RT"
rt_df = rt_df.rename(columns=rename_rt)

missing_rt = [c for c in ("subject", "story_id", "word_position", "RT")
              if c not in rt_df.columns]
if missing_rt:
    die(f"RT file missing columns after rename: {missing_rt}. "
        f"Actual: {list(rt_df.columns)}")

rt_df = rt_df[["subject", "story_id", "word_position", "RT"]]
log.info("RT rows: %d  |  subjects: %d", len(rt_df), rt_df["subject"].nunique())

# ---------------------------------------------------------------------------
# 6. Join
# ---------------------------------------------------------------------------
log.info("=== Step 6/8: Join RTs with word tokens ===")
n_before = len(rt_df)
merged = rt_df.merge(words_df, on=["story_id", "word_position"], how="left")
n_unmatched = merged["word"].isna().sum()
log.info("Merged: %d rows  |  unmatched (no word token): %d", len(merged), n_unmatched)
if n_unmatched > 0:
    log.warning("%d RT rows had no matching word token -- they will be NaN in 'word'", n_unmatched)

# ---------------------------------------------------------------------------
# 7. Add control predictors
# ---------------------------------------------------------------------------
log.info("=== Step 7/8: Add predictors + filter outliers ===")

log.info("  Computing log_rt ...")
merged["log_rt"] = np.log(merged["RT"])

log.info("  Computing word_length ...")
merged["word_length"] = merged["word"].astype(str).apply(
    lambda w: len(w.strip(".,!?;:\"'()-"))
)

log.info("  Computing log_freq (wordfreq) ...")
unique_words = merged["word"].dropna().unique()
freq_cache = {}
for w in tqdm(unique_words, desc="log_freq lookup", unit="word"):
    cleaned = str(w).lower().strip(".,!?;:\"'()-")
    try:
        freq_cache[w] = np.log(word_frequency(cleaned, "en") + 1e-9)
    except Exception as e:
        log.warning("wordfreq failed for '%s': %s", w, e)
        freq_cache[w] = np.nan
merged["log_freq"] = merged["word"].map(freq_cache)

log.info("  Computing prev_log_rt (lagged within subject-story) ...")
merged = merged.sort_values(["subject", "story_id", "word_position"])
merged["prev_log_rt"] = (
    merged.groupby(["subject", "story_id"])["log_rt"].shift(1)
)

log.info("  Excluding boundary words (first/last of each sentence) ...")
sentence_sizes = merged.groupby(
    ["story_id", "sentence_id"])["word_position"].transform("count")
sentence_rank = merged.groupby(
    ["story_id", "sentence_id"])["word_position"].rank(method="first")
n_before_boundary = len(merged)
merged = merged[(sentence_rank > 1) & (sentence_rank < sentence_sizes)].copy()
log.info("  Dropped %d boundary-word rows", n_before_boundary - len(merged))

log.info("  Trimming RT outliers (100 ms -- 3000 ms) ...")
n_before_trim = len(merged)
merged = merged[(merged["RT"] >= 100) & (merged["RT"] <= 3000)].copy()
log.info("  Dropped %d outlier RT rows", n_before_trim - len(merged))

log.info("  Dropping rows with NaN prev_log_rt ...")
n_before_nan = len(merged)
merged = merged.dropna(subset=["prev_log_rt"])
log.info("  Dropped %d NaN-prev_log_rt rows", n_before_nan - len(merged))

log.info("Final dataset: %d rows", len(merged))

# ---------------------------------------------------------------------------
# 8. Save
# ---------------------------------------------------------------------------
log.info("=== Step 8/8: Save processed files ===")

try:
    stories_words = words_df.copy()
    out = DATA_PROC / "stories_words.csv"
    stories_words.to_csv(out, index=False)
    log.info("Saved stories_words.csv  (%d rows)  -->  %s", len(stories_words), out)
except Exception as e:
    die("Failed to save stories_words.csv", e)

try:
    reading_times = merged[[
        "subject", "story_id", "word_position", "sentence_id",
        "word", "RT", "log_rt", "word_length", "log_freq", "prev_log_rt"
    ]].reset_index(drop=True)
    out = DATA_PROC / "reading_times.csv"
    reading_times.to_csv(out, index=False)
    log.info("Saved reading_times.csv  (%d rows)  -->  %s", len(reading_times), out)
except Exception as e:
    die("Failed to save reading_times.csv", e)

log.info("=== Phase 1 complete. Log saved to %s ===", LOG_DIR / "00_prepare_data.log")
